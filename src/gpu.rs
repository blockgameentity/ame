//! Vulkan core: one device, shared pipelines, and per-output render targets.
//!
//! Each frame runs these fragment passes (full-screen triangles):
//!   roses      the roses alive this frame (scene.frag ROSE_PASS), 10x12
//!              texels, copied into a uniform block the scene reads
//!   fields     slow fields at 1/8 resolution (scene.frag FIELD_PASS): the
//!              warp, the composite's hue drift and snow clusters
//!   scene      the line-art scene and its HPPD distortions, drawn whole
//!              every frame with hardware ray queries against the sea
//!              (rt.rs: a BLAS of sea tiles, a TLAS per target rebuilt
//!              each frame) into an RGBA16F image whose mip chain is then
//!              built with blits (the halo/bloom source). Without ray
//!              tracing (laptops) the same shader built with NO_RT marches
//!              the heightfield directly: no extensions, no BVH.
//!   trail      full-resolution feedback buffer: tracers (folded into the
//!              composite as a second target when both are the same size)
//!   composite  halos, the moon's faint starburst, trails, hue drift, visual snow, safety
//!              limiter, dither, sRGB encode -> the swapchain or headless image
use anyhow::{Context, Result, anyhow, bail};
use ash::vk::{self, TaggedStructure};
use std::ffi::CStr;

use crate::scene::{FrameUniform, MAX_ROSES, ROSE_STRIDE};

/// Slow fields (warp, hue drift, snow clusters), one texel per FIELD_CELL²
/// output pixels (shaders/scene.frag FIELD_PASS).
const FIELD_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const FIELD_CELL: u32 = 16;

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}

pub struct Gpu {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub adapter: String,
    mem: vk::PhysicalDeviceMemoryProperties,
    #[allow(dead_code)]
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    #[allow(dead_code)]
    mip_set_layout: vk::DescriptorSetLayout,
    mip_layout: vk::PipelineLayout,
    mip_pipe: Option<vk::Pipeline>,
    #[allow(dead_code)]
    sea_set_layout: vk::DescriptorSetLayout,
    sea_layout: vk::PipelineLayout,
    sea_height_pipe: vk::Pipeline,
    sea_shadow_pipe: Option<vk::Pipeline>,
    sea_sweep_pipe: vk::Pipeline,
    pipe_cache: vk::PipelineCache,
    sampler: vk::Sampler,
    hdr_format: vk::Format,
    sky_pipe: vk::Pipeline,
    sea_pipe: vk::Pipeline,
    rose_pipe: vk::Pipeline,
    trail_pipe: vk::Pipeline,
    field_pipe: vk::Pipeline,
    composite: Vec<(vk::Format, bool, vk::Pipeline)>,
    /// Full-quality waves (shadows + reflections) vs laptop NO_RT path.
    pub rt: bool,
    /// Nanoseconds per timestamp tick.
    ts_period: f64,
}

pub struct Buffer {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// mapped pointer for host-visible buffers, else null
    pub ptr: *mut u8,
    pub size: u64,
    /// device address when created with SHADER_DEVICE_ADDRESS, else 0
    #[allow(dead_code)]
    pub address: u64,
}

pub struct Image {
    pub image: vk::Image,
    memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub mip_views: Vec<vk::ImageView>,
    pub extent: vk::Extent2D,
    pub mips: u32,
}

/// Everything one output needs to render a frame, independent of where the
/// result goes (swapchain image or headless image).
pub struct Target {
    pub scene: Image,
    /// Active roses + petal frames written directly from CPU each frame.
    rose_buf: Buffer,
    pub fields: Image,
    sea_height: Image,
    sea_shadow: Image,
    sea_vis: Image,
    pub trails: [Image; 2],
    trail_idx: usize,
    ubo: Buffer,
    pub cmd_pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
    pub fence: vk::Fence,
    pub frame: u64,
    fresh: bool,
    /// GPU timestamps around each pass (PASS_NAMES).
    queries: vk::QueryPool,
}

/// Passes timed per frame (timestamps before the first and after each).
pub const PASS_NAMES: [&str; 5] = ["pre", "scene", "mips", "trail", "composite"];
const QUERIES: u32 = PASS_NAMES.len() as u32 + 1;

impl Gpu {
    /// `want` filters adapters by name substring (case-insensitive), "discrete",
    /// "integrated" or "auto"; `extensions` are instance extensions (surface);
    /// `rt`: ray-trace the waves (falls back to the plain march when no GPU can).
    /// A CPU device (llvmpipe) is used only when asked for by name or with
    /// "cpu": drawn on the CPU this costs seconds a frame, so no GPU is an
    /// error rather than a silent fallback.
    pub fn new(want: &str, extensions: &[&CStr], drm: Option<(i64, i64)>, rt: bool) -> Result<Self> {
        let mismatch = nvidia_mismatch();
        if let Some(NvidiaMismatch { kernel, icd: Some(icd) }) = &mismatch {
            eprintln!(
                "ame: the NVIDIA driver in /run/opengl-driver is not {kernel} (the kernel's, until a reboot): adding {}",
                icd.display()
            );
            // SAFETY: called at startup, before any thread is spawned.
            unsafe { std::env::set_var("VK_ADD_DRIVER_FILES", icd) };
        }
        let wants_named = !matches!(want, "auto" | "" | "discrete" | "integrated");
        let mut saw_cpu = false;
        let entry = unsafe { ash::Entry::load() }.context("loading libvulkan")?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"ame")
            .api_version(vk::API_VERSION_1_4);
        let ext: Vec<_> = extensions.iter().map(|e| e.as_ptr()).collect();
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app)
                    .enabled_extension_names(&ext),
                None,
            )
        }
        .context("creating the Vulkan instance")?;

        let pdevs = unsafe { instance.enumerate_physical_devices()? };
        let mut best: Option<(i32, vk::PhysicalDevice, u32, String)> = None;
        for pd in pdevs {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            if props.api_version < vk::API_VERSION_1_4 {
                continue;
            }
            let name = props
                .device_name_as_c_str()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            if props.device_type == vk::PhysicalDeviceType::CPU
                && !(want == "cpu" || wants_named && name.to_lowercase().contains(&want.to_lowercase()))
            {
                saw_cpu = true;
                continue;
            }
            let Some(qf) = unsafe { instance.get_physical_device_queue_family_properties(pd) }
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            let mut score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 30,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 20,
                vk::PhysicalDeviceType::CPU => 1,
                _ => 10,
            };
            match want {
                "auto" | "" => {}
                "discrete" if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU => score += 100,
                "integrated" if props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU => score += 100,
                "cpu" if props.device_type == vk::PhysicalDeviceType::CPU => score += 100,
                w if name.to_lowercase().contains(&w.to_lowercase()) => score += 100,
                _ => {}
            }
            if let Some((major, minor)) = drm {
                if drm_matches(&instance, pd, major, minor) {
                    score += 1000;
                }
            }
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, pd, qf as u32, name));
            }
        }
        let (pdev, queue_family, adapter) = match best {
            Some((_, pdev, qf, name)) => (pdev, qf, name),
            None => {
                unsafe { instance.destroy_instance(None) };
                let mut msg = String::from("no Vulkan 1.4 GPU");
                if let Some(m) = &mismatch {
                    msg += &format!(
                        "; the kernel has NVIDIA {} loaded but /run/opengl-driver holds another version \
                         (rebuilt since boot?), which sees no GPU: reboot",
                        m.kernel
                    );
                    if m.icd.is_none() {
                        msg += &format!(" (no nvidia-x11 {} left in /nix/store to use meanwhile)", m.kernel);
                    }
                }
                if saw_cpu {
                    msg += "; a CPU device (llvmpipe) is there, but ame draws on it only with gpu = \"cpu\" (--gpu cpu)";
                }
                bail!(msg);
            }
        };

        let avail_feat = unsafe { instance.get_physical_device_features(pdev) };
        let write_no_fmt = avail_feat.shader_storage_image_write_without_format == vk::TRUE;
        let core_feat = vk::PhysicalDeviceFeatures::default()
            .shader_storage_image_write_without_format(write_no_fmt);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let mut f14 = vk::PhysicalDeviceVulkan14Features::default().push_descriptor(true);
        let prio = [1.0];
        let qinfo = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&prio)];
        let swapchain_ok = unsafe { instance.enumerate_device_extension_properties(pdev)? }
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::swapchain::NAME));
        let mut exts: Vec<*const i8> = Vec::new();
        if swapchain_ok {
            exts.push(ash::khr::swapchain::NAME.as_ptr());
        }
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qinfo)
            .enabled_extension_names(&exts)
            .enabled_features(&core_feat)
            .push(&mut f13)
            .push(&mut f14);
        let device = unsafe { instance.create_device(pdev, &info, None) }
            .context("creating the Vulkan device")?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let mem = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let ts_period = unsafe { instance.get_physical_device_properties(pdev) }.limits.timestamp_period as f64;

        // Prefer 4-byte R11G11B10F for scene + trail buffers (half VRAM & bandwidth).
        let r11_props = unsafe { instance.get_physical_device_format_properties(pdev, vk::Format::B10G11R11_UFLOAT_PACK32) };
        let want_feats = vk::FormatFeatureFlags::COLOR_ATTACHMENT
            | vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
            | if write_no_fmt { vk::FormatFeatureFlags::STORAGE_IMAGE } else { vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST };
        let hdr_format = if r11_props.optimal_tiling_features.contains(want_feats) {
            vk::Format::B10G11R11_UFLOAT_PACK32
        } else {
            vk::Format::R16G16B16A16_SFLOAT
        };

        // Load persistent Vulkan pipeline cache for fast startup.
        let cache_bytes = pipeline_cache_path().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
        let pipe_cache = unsafe {
            device.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(&cache_bytes),
                None,
            )?
        };

        let bindings: Vec<_> = [0u32, 3, 4, 5, 6, 7, 8, 9, 10]
            .into_iter()
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .descriptor_type(match b {
                        0 => vk::DescriptorType::UNIFORM_BUFFER,
                        6 => vk::DescriptorType::STORAGE_BUFFER,
                        _ => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    })
            })
            .collect();
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR)
                    .bindings(&bindings),
                None,
            )?
        };
        let set_layouts = [set_layout];
        let frag_pc = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(4)];
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&frag_pc),
                None,
            )?
        };

        // Sea heightfield + column sweep compute descriptor & pipeline layout.
        let sea_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(8)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
        ];
        let sea_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR)
                    .bindings(&sea_bindings),
                None,
            )?
        };
        let sea_layouts = [sea_set_layout];
        let sea_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&sea_layouts),
                None,
            )?
        };

        // Compute mipmap downsample descriptor & pipeline layout.
        let mip_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE),
        ];
        let mip_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR)
                    .bindings(&mip_bindings),
                None,
            )?
        };
        let mip_pc = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(16)];
        let mip_layouts = [mip_set_layout];
        let mip_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&mip_layouts)
                    .push_constant_ranges(&mip_pc),
                None,
            )?
        };

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(vk::LOD_CLAMP_NONE),
                None,
            )?
        };
        let mut gpu = Gpu {
            entry,
            instance,
            pdev,
            device,
            queue,
            queue_family,
            adapter,
            mem,
            set_layout,
            layout,
            mip_set_layout,
            mip_layout,
            mip_pipe: None,
            sea_set_layout,
            sea_layout,
            sea_height_pipe: vk::Pipeline::null(),
            sea_shadow_pipe: None,
            sea_sweep_pipe: vk::Pipeline::null(),
            pipe_cache,
            sampler,
            hdr_format,
            sky_pipe: vk::Pipeline::null(),
            sea_pipe: vk::Pipeline::null(),
            rose_pipe: vk::Pipeline::null(),
            trail_pipe: vk::Pipeline::null(),
            field_pipe: vk::Pipeline::null(),
            composite: Vec::new(),
            rt,
            ts_period,
        };
        gpu.sky_pipe = gpu.pipeline(spv!("scene_sky.frag"), &[hdr_format], false)?;
        let sea_spv = if rt { &spv!("scene_sea.frag")[..] } else { &spv!("scene_sea_nort.frag")[..] };
        gpu.sea_pipe = gpu.pipeline(sea_spv, &[hdr_format], false)?;
        gpu.rose_pipe = gpu.pipeline(spv!("scene_roses.frag"), &[hdr_format], true)?;
        gpu.trail_pipe = gpu.pipeline(spv!("trail.frag"), &[hdr_format], false)?;
        gpu.field_pipe = gpu.pipeline(spv!("fields.frag"), &[FIELD_FORMAT], false)?;
        gpu.sea_height_pipe = gpu.compute_pipeline(spv!("sea_height.comp"), sea_layout)?;
        if rt {
            gpu.sea_shadow_pipe = Some(gpu.compute_pipeline(spv!("sea_shadow.comp"), sea_layout)?);
        }
        gpu.sea_sweep_pipe = gpu.compute_pipeline(spv!("sea_sweep.comp"), sea_layout)?;
        if write_no_fmt {
            gpu.mip_pipe = Some(gpu.compute_pipeline(spv!("mip_down.comp"), mip_layout)?);
        }
        gpu.save_pipeline_cache();
        Ok(gpu)
    }

    fn save_pipeline_cache(&self) {
        let Some(path) = pipeline_cache_path() else { return };
        if let Ok(data) = unsafe { self.device.get_pipeline_cache_data(self.pipe_cache) } {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(path, data);
        }
    }

    fn compute_pipeline(&self, spv_bytes: &[u8], layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(spv_bytes))?;
        let cs = unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?
        };
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(cs)
                    .name(c"main"),
            )
            .layout(layout);
        let pipe = unsafe {
            self.device
                .create_compute_pipelines(self.pipe_cache, &[info], None)
                .map_err(|(_, e)| e)?[0]
        };
        unsafe { self.device.destroy_shader_module(cs, None) };
        Ok(pipe)
    }

    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32> {
        (0..self.mem.memory_type_count)
            .find(|&i| {
                bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(flags)
            })
            .ok_or_else(|| anyhow!("no memory type {flags:?}"))
    }

    pub fn host_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<Buffer> {
        self.buffer(size, usage, true)
    }

    /// A buffer bound to its own allocation: host-visible and mapped, or
    /// device-local. SHADER_DEVICE_ADDRESS in `usage` also fills `address`.
    pub fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Result<Buffer> {
        let want_address = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        unsafe {
            let buffer = self.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size.max(4)).usage(usage),
                None,
            )?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let flags = if host {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            // What the CPU reads back (frames for PNGs) wants cached memory:
            // reading write-combined memory crawls (seconds for one frame).
            let ty = match host && usage.contains(vk::BufferUsageFlags::TRANSFER_DST) {
                true => self.memory_type(req.memory_type_bits, flags | vk::MemoryPropertyFlags::HOST_CACHED)
                    .or_else(|_| self.memory_type(req.memory_type_bits, flags))?,
                false => self.memory_type(req.memory_type_bits, flags)?,
            };
            let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty);
            if want_address {
                info = info.push(&mut alloc_flags);
            }
            let memory = self.device.allocate_memory(&info, None)?;
            self.device.bind_buffer_memory(buffer, memory, 0)?;
            let ptr = if host {
                self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?.cast()
            } else {
                std::ptr::null_mut()
            };
            let address = if want_address {
                self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
            } else {
                0
            };
            Ok(Buffer { buffer, memory, ptr, size, address })
        }
    }

    pub fn destroy_buffer(&self, b: &Buffer) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    pub fn image(
        &self,
        extent: vk::Extent2D,
        format: vk::Format,
        mips: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<Image> {
        unsafe {
            let image = self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                    .mip_levels(mips)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage),
                None,
            )?;
            let req = self.device.get_image_memory_requirements(image);
            let memory = self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(
                        self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
                    ),
                None,
            )?;
            self.device.bind_image_memory(image, memory, 0)?;
            let view = |base: u32, count: u32| {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(range(base, count)),
                    None,
                )
            };
            let full = view(0, mips)?;
            let mip_views = (0..mips).map(|m| view(m, 1)).collect::<Result<Vec<_>, _>>()?;
            Ok(Image { image, memory, view: full, mip_views, extent, mips })
        }
    }

    pub fn destroy_image(&self, img: &Image) {
        unsafe {
            for v in &img.mip_views {
                self.device.destroy_image_view(*v, None);
            }
            self.device.destroy_image_view(img.view, None);
            self.device.destroy_image(img.image, None);
            self.device.free_memory(img.memory, None);
        }
    }

    fn pipeline(&self, frag: &[u8], formats: &[vk::Format], premul_blend: bool) -> Result<vk::Pipeline> {
        let module = |bytes: &[u8]| -> Result<vk::ShaderModule> {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
            Ok(unsafe {
                self.device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?
            })
        };
        let vs = module(spv!("fullscreen.vert"))?;
        let fs = module(frag)?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(c"main"),
        ];
        let vertex = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att: Vec<_> = formats
            .iter()
            .map(|_| {
                let mut a = vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA);
                if premul_blend {
                    a = a
                        .blend_enable(true)
                        .src_color_blend_factor(vk::BlendFactor::ONE)
                        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                        .color_blend_op(vk::BlendOp::ADD)
                        .src_alpha_blend_factor(vk::BlendFactor::ONE)
                        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                        .alpha_blend_op(vk::BlendOp::ADD);
                }
                a
            })
            .collect();
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(formats);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&ms)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .push(&mut rendering);
        let pipe = unsafe {
            self.device
                .create_graphics_pipelines(self.pipe_cache, &[info], None)
                .map_err(|(_, e)| e)?[0]
        };
        unsafe {
            self.device.destroy_shader_module(vs, None);
            self.device.destroy_shader_module(fs, None);
        }
        Ok(pipe)
    }

    /// The composite for `format`; `mrt`: it also writes the trail (second
    /// attachment) in place of the trail pass.
    fn composite_pipe(&mut self, format: vk::Format, mrt: bool) -> Result<vk::Pipeline> {
        if let Some((_, _, p)) = self.composite.iter().find(|(f, m, _)| *f == format && *m == mrt) {
            return Ok(*p);
        }
        let p = if mrt {
            self.pipeline(spv!("composite_mrt.frag"), &[format, self.hdr_format], false)?
        } else {
            self.pipeline(spv!("composite.frag"), &[format], false)?
        };
        self.composite.push((format, mrt, p));
        self.save_pipeline_cache();
        Ok(p)
    }

    /// Render targets for an output of `extent` pixels; `scale` is the internal
    /// resolution of the scene pass (1.0 = native).
    pub fn target(&self, extent: vk::Extent2D, scale: f32) -> Result<Target> {
        let scaled = |s: f32| vk::Extent2D {
            width: crate::scaled(extent.width, s),
            height: crate::scaled(extent.height, s),
        };
        let se = scaled(scale);
        let mips = (32 - (se.width.max(se.height)).leading_zeros()).min(7);
        let mut scene_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        if self.mip_pipe.is_some() {
            scene_usage |= vk::ImageUsageFlags::STORAGE;
        }
        let scene = self.image(se, self.hdr_format, mips, scene_usage)?;
        let te = scaled(scale);
        let tu = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST;
        let trails = [
            self.image(te, self.hdr_format, 1, tu)?,
            self.image(te, self.hdr_format, 1, tu)?,
        ];
        let rose_buf = self.host_buffer(
            (MAX_ROSES * ROSE_STRIDE * 16) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let fe = vk::Extent2D {
            width: extent.width.div_ceil(FIELD_CELL).max(1),
            height: extent.height.div_ceil(FIELD_CELL).max(1),
        };
        let fields = self.image(fe, FIELD_FORMAT, 1, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)?;
        let he = vk::Extent2D {
            width: (se.width / 2).clamp(256, 1024),
            height: (se.height / 3).clamp(160, 320),
        };
        let sea_height = self.image(
            he,
            vk::Format::R16G16B16A16_SFLOAT,
            1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        let sea_shadow = self.image(
            if self.rt {
                vk::Extent2D { width: (he.width / 2).max(1), height: (he.height / 2).max(1) }
            } else {
                vk::Extent2D { width: 1, height: 1 }
            },
            vk::Format::R8G8_UNORM,
            1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        let ve = vk::Extent2D {
            width: se.width + 48,
            height: ((se.height * 65 / 100) + 64).min(se.height + 48).max(64),
        };
        let sea_vis = self.image(
            ve,
            vk::Format::R16G16_SFLOAT,
            1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        let ubo = self.host_buffer(
            std::mem::size_of::<FrameUniform>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        unsafe {
            let cmd_pool = self.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(self.queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let cmd = self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            let fence = self.device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )?;
            let queries = self.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(QUERIES),
                None,
            )?;
            Ok(Target {
                queries,
                rose_buf,
                fields,
                sea_height,
                sea_shadow,
                sea_vis,
                scene,
                trails,
                trail_idx: 0,
                ubo,
                cmd_pool,
                cmd,
                fence,
                frame: 0,
                fresh: true,
            })
        }
    }

    pub fn destroy_target(&self, t: &Target) {
        unsafe {
            let _ = self.device.wait_for_fences(&[t.fence], true, u64::MAX);
            self.device.destroy_fence(t.fence, None);
            self.device.destroy_query_pool(t.queries, None);
            self.device.destroy_command_pool(t.cmd_pool, None);
        }
        self.destroy_buffer(&t.ubo);
        self.destroy_image(&t.scene);
        self.destroy_buffer(&t.rose_buf);
        self.destroy_image(&t.fields);
        self.destroy_image(&t.sea_height);
        self.destroy_image(&t.sea_shadow);
        self.destroy_image(&t.sea_vis);
        for i in &t.trails {
            self.destroy_image(i);
        }
    }

    /// Forget the trail history (after a pause or a jump in time).
    pub fn reset_history(t: &mut Target) {
        t.fresh = true;
    }

    /// Waits for the target's previous frame, then records this one into
    /// `t.cmd`: fields, split sky+sea scene, compute mip chain, optional trail,
    /// and composite into `out` (whose layout goes to `out_final`).
    pub fn record(
        &mut self,
        t: &mut Target,
        frame: &FrameUniform,
        roses: &[[f32; 4]],
        visible: Option<&[[f32; 4]]>,
        out: vk::Image,
        out_view: vk::ImageView,
        out_format: vk::Format,
        out_extent: vk::Extent2D,
        out_final: vk::ImageLayout,
    ) -> Result<()> {
        let catch_frame = (frame.time[2] as u64) % 3 == 0 || t.fresh;
        // Trail and output the same size: on catch frames the composite writes the trail too;
        // on non-catch frames (2 of 3) the trail buffer is unchanged, so skip writing it!
        let mrt = catch_frame && t.trails[0].extent == out_extent;
        let composite = self.composite_pipe(out_format, mrt)?;
        let d = &self.device;
        unsafe {
            d.wait_for_fences(&[t.fence], true, u64::MAX)?;
            d.reset_fences(&[t.fence])?;
            std::ptr::copy_nonoverlapping(
                (frame as *const FrameUniform).cast::<u8>(),
                t.ubo.ptr,
                std::mem::size_of::<FrameUniform>(),
            );
            let rbytes = (roses.len() * 16).min(t.rose_buf.size as usize);
            if rbytes > 0 {
                std::ptr::copy_nonoverlapping(roses.as_ptr().cast::<u8>(), t.rose_buf.ptr, rbytes);
            }
            let cmd = t.cmd;
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_reset_query_pool(cmd, t.queries, 0, QUERIES);
            let stamp = |q: u32| d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, t.queries, q);
            stamp(0);
            let prev_idx = t.trail_idx;
            let cur_idx = if catch_frame { 1 - prev_idx } else { prev_idx };
            let set = Bindings {
                ubo: t.ubo.buffer,
                ubo_size: t.ubo.size,
                scene: t.scene.view,
                prev: t.trails[prev_idx].view,
                cur: t.trails[cur_idx].view,
                roses: (t.rose_buf.buffer, t.rose_buf.size),
                fields: t.fields.view,
                sea_height: t.sea_height.view,
                sea_vis: t.sea_vis.view,
                sea_shadow: t.sea_shadow.view,
            };
            // 0. Pre-passes: slow fields (1/16 res), polar wave heightfield, and 1D column horizon sweep.
            barrier(d, cmd, t.fields.image, range(0, 1), vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
            self.pass(cmd, self.field_pipe, &set, t.fields.view, t.fields.extent);
            barrier(d, cmd, t.fields.image, range(0, 1), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));

            // 0b. Polar wave heightfield (sea_height.comp) -> L2-cached R16F texture.
            barrier(d, cmd, t.sea_height.image, range(0, 1), vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                (vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE));
            let ubo_info = [vk::DescriptorBufferInfo { buffer: t.ubo.buffer, offset: 0, range: t.ubo.size }];
            let h_out = [vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: t.sea_height.view,
                image_layout: vk::ImageLayout::GENERAL,
            }];
            let h_writes = [
                vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&ubo_info),
                vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&h_out),
            ];
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.sea_height_pipe);
            d.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, self.sea_layout, 0, &h_writes);
            d.cmd_dispatch(cmd, t.sea_height.extent.width.div_ceil(16), t.sea_height.extent.height.div_ceil(16), 1);
            barrier(d, cmd, t.sea_height.image, range(0, 1), vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                (vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));

            // 0c. Precomputed soft crest shadows on the polar grid (only when RT is on).
            let h_in = [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: t.sea_height.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            if let Some(sh_pipe) = self.sea_shadow_pipe {
                barrier(d, cmd, t.sea_shadow.image, range(0, 1), vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                    (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE));
                let sh_out = [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: t.sea_shadow.view,
                    image_layout: vk::ImageLayout::GENERAL,
                }];
                let sh_writes = [
                    vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&ubo_info),
                    vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&sh_out),
                    vk::WriteDescriptorSet::default().dst_binding(8).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&h_in),
                ];
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, sh_pipe);
                d.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, self.sea_layout, 0, &sh_writes);
                d.cmd_dispatch(cmd, t.sea_shadow.extent.width.div_ceil(16), t.sea_shadow.extent.height.div_ceil(16), 1);
                barrier(d, cmd, t.sea_shadow.image, range(0, 1), vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
            } else if t.fresh {
                barrier(d, cmd, t.sea_shadow.image, range(0, 1), vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE),
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
            }

            // 0d. 1D front-to-back column horizon sweep (sea_sweep.comp) -> exact tWave + crestInk.
            barrier(d, cmd, t.sea_vis.image, range(0, 1), vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE));
            let v_out = [vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: t.sea_vis.view,
                image_layout: vk::ImageLayout::GENERAL,
            }];
            let v_writes = [
                vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&ubo_info),
                vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&v_out),
                vk::WriteDescriptorSet::default().dst_binding(8).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&h_in),
            ];
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.sea_sweep_pipe);
            d.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, self.sea_layout, 0, &v_writes);
            d.cmd_dispatch(cmd, t.sea_vis.extent.width.div_ceil(64), 1, 1);
            barrier(d, cmd, t.sea_vis.image, range(0, 1), vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
            stamp(1);

            let fresh = t.fresh;
            if t.fresh {
                for img in &t.trails {
                    barrier(d, cmd, img.image, range(0, 1), vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE),
                        (vk::PipelineStageFlags2::CLEAR, vk::AccessFlags2::TRANSFER_WRITE));
                    d.cmd_clear_color_image(cmd, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue { float32: [0.0; 4] }, &[range(0, 1)]);
                    barrier(d, cmd, img.image, range(0, 1), vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        (vk::PipelineStageFlags2::CLEAR, vk::AccessFlags2::TRANSFER_WRITE),
                        (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
                }
                t.fresh = false;
            }

            // 1. The scene into mip 0: split Sky (above horizon) + Sea (below horizon)
            // inside one render pass for lean register counts and high GPU occupancy.
            let se = t.scene.extent;
            let to_rect = |v: &[f32; 4]| {
                let x0 = (v[0] * se.width as f32).floor() as i32;
                let y0 = (v[1] * se.height as f32).floor() as i32;
                let x1 = ((v[2] * se.width as f32).ceil() as u32).min(se.width);
                let y1 = ((v[3] * se.height as f32).ceil() as u32).min(se.height);
                vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D { width: (x1 - x0 as u32).max(1), height: (y1 - y0 as u32).max(1) },
                }
            };
            let areas: Option<Vec<vk::Rect2D>> = visible.filter(|_| !fresh).map(|vs| vs.iter().map(to_rect).collect());
            let keep = areas.is_some();
            barrier(d, cmd, t.scene.image, range(0, 1),
                if keep { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL } else { vk::ImageLayout::UNDEFINED },
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                (vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ));
            let mm_per_spx = frame.view[3] * frame.res[1] * frame.sres[3];
            let hz_y = (frame.pano[2] - frame.view[1]) / mm_per_spx.max(1e-6);
            let margin = 32;
            let sky_y1 = (hz_y.ceil() as i32 + margin).clamp(0, se.height as i32);
            let sea_y0 = (hz_y.floor() as i32 - margin).clamp(0, se.height as i32);
            self.scene_pass_split(cmd, &set, frame, t.scene.mip_views[0], se, areas.as_deref(), sky_y1, sea_y0);
            stamp(2);

            // 2. Mip chain (levels 1..mips): compute downsample (2 dispatches) or blit fallback.
            if let Some(mip_pipe) = self.mip_pipe {
                self.build_mips_compute(cmd, mip_pipe, &t.scene);
            } else {
                self.build_mips_blit(cmd, &t.scene);
            }
            stamp(3);

            // 3. Trail feedback (only on catch frames: 1 of every 3 frames!).
            if catch_frame && !mrt {
                let tr = &t.trails[cur_idx];
                barrier(d, cmd, tr.image, range(0, 1), vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                    (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
                self.pass(cmd, self.trail_pipe, &set, tr.view, tr.extent);
                barrier(d, cmd, tr.image, range(0, 1), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
            }
            stamp(4);

            // 4. Composite into the output image.
            barrier(d, cmd, out, range(0, 1), vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::NONE),
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
            if mrt {
                let tr = &t.trails[cur_idx];
                barrier(d, cmd, tr.image, range(0, 1), vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                    (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
                self.pass_area(cmd, composite, &set, &[out_view, tr.view], out_extent, None);
                barrier(d, cmd, tr.image, range(0, 1), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
            } else {
                self.pass(cmd, composite, &set, out_view, out_extent);
            }
            stamp(5);
            let (dst_stage, dst_access) = if out_final == vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
                (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ)
            } else {
                (vk::PipelineStageFlags2::BOTTOM_OF_PIPE, vk::AccessFlags2::NONE)
            };
            barrier(d, cmd, out, range(0, 1), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, out_final,
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                (dst_stage, dst_access));
            t.trail_idx = cur_idx;
            t.frame += 1;
        }
        Ok(())
    }

    /// Sky pass (y < sky_y1) + Sea pass (y >= sea_y0) + scissor-culled Roses overlay in one render pass.
    #[allow(clippy::too_many_arguments)]
    fn scene_pass_split(
        &self,
        cmd: vk::CommandBuffer,
        set: &Bindings,
        frame: &FrameUniform,
        view: vk::ImageView,
        e: vk::Extent2D,
        areas: Option<&[vk::Rect2D]>,
        sky_y1: i32,
        sea_y0: i32,
    ) {
        let d = &self.device;
        let att = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(if areas.is_some() { vk::AttachmentLoadOp::LOAD } else { vk::AttachmentLoadOp::DONT_CARE })
            .store_op(vk::AttachmentStoreOp::STORE)];
        let full = [vk::Rect2D { offset: vk::Offset2D::default(), extent: e }];
        let areas = areas.unwrap_or(&full);
        let area = areas.iter().fold(None::<(i32, i32, i32, i32)>, |b, r| {
            let (x0, y0) = (r.offset.x, r.offset.y);
            let (x1, y1) = (x0 + r.extent.width as i32, y0 + r.extent.height as i32);
            Some(b.map_or((x0, y0, x1, y1), |b| (b.0.min(x0), b.1.min(y0), b.2.max(x1), b.3.max(y1))))
        });
        let (x0, y0, x1, y1) = area.unwrap_or((0, 0, 1, 1));
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: x0, y: y0 },
            extent: vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 },
        };
        unsafe {
            d.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default().render_area(render_area).layer_count(1).color_attachments(&att),
            );
            self.push_bindings(cmd, set);
            d.cmd_set_viewport(cmd, 0, &[vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: e.width as f32,
                height: e.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }]);
            // Sky pass: clipped to y in [0, sky_y1).
            if sky_y1 > 0 {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.sky_pipe);
                for r in areas {
                    let ry0 = r.offset.y;
                    let ry1 = (ry0 + r.extent.height as i32).min(sky_y1);
                    if ry1 > ry0 {
                        let sc = vk::Rect2D {
                            offset: vk::Offset2D { x: r.offset.x, y: ry0 },
                            extent: vk::Extent2D { width: r.extent.width, height: (ry1 - ry0) as u32 },
                        };
                        d.cmd_set_scissor(cmd, 0, &[sc]);
                        d.cmd_draw(cmd, 3, 1, 0, 0);
                    }
                }
            }
            // Sea pass: clipped to y in [sea_y0, e.height).
            if sea_y0 < e.height as i32 {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.sea_pipe);
                for r in areas {
                    let ry0 = r.offset.y.max(sea_y0);
                    let ry1 = r.offset.y + r.extent.height as i32;
                    if ry1 > ry0 {
                        let sc = vk::Rect2D {
                            offset: vk::Offset2D { x: r.offset.x, y: ry0 },
                            extent: vk::Extent2D { width: r.extent.width, height: (ry1 - ry0) as u32 },
                        };
                        d.cmd_set_scissor(cmd, 0, &[sc]);
                        d.cmd_draw(cmd, 3, 1, 0, 0);
                    }
                }
            }
            // Rose overlay pass: scissor-culled to each active rose's tiny screen-space rect!
            let n_roses = frame.rose_info[0] as usize;
            if n_roses > 0 && frame.info[1] != 2 {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.rose_pipe);
                let sx = frame.sres[0] * frame.res[2];
                let sy = frame.sres[1] * frame.res[3];
                for j in 0..n_roses {
                    let bb = frame.rose_bbox[j];
                    // Convert pano bbox (min_x, min_y, max_x, max_y) -> scene pixels.
                    // Note: desk.x = p.x / rad + yaw0, desk.y = horizon - p.y / rad (y inverted).
                    let dx0 = bb[0] / frame.pano[0] + frame.pano[1];
                    let dx1 = bb[2] / frame.pano[0] + frame.pano[1];
                    let dy0 = frame.pano[2] - bb[3] / frame.pano[0];
                    let dy1 = frame.pano[2] - bb[1] / frame.pano[0];
                    let px0 = (((dx0 - frame.view[0]) / frame.view[2] * sx).floor() as i32 - 4).clamp(0, e.width as i32);
                    let px1 = (((dx1 - frame.view[0]) / frame.view[2] * sx).ceil() as i32 + 4).clamp(0, e.width as i32);
                    let py0 = (((dy0 - frame.view[1]) / frame.view[3] * sy).floor() as i32 - 4).clamp(0, e.height as i32);
                    let py1 = (((dy1 - frame.view[1]) / frame.view[3] * sy).ceil() as i32 + 4).clamp(0, e.height as i32);
                    if px1 <= px0 || py1 <= py0 {
                        continue;
                    }
                    for r in areas {
                        let rx0 = r.offset.x.max(px0);
                        let ry0 = r.offset.y.max(py0);
                        let rx1 = (r.offset.x + r.extent.width as i32).min(px1);
                        let ry1 = (r.offset.y + r.extent.height as i32).min(py1);
                        if rx1 > rx0 && ry1 > ry0 {
                            let sc = vk::Rect2D {
                                offset: vk::Offset2D { x: rx0, y: ry0 },
                                extent: vk::Extent2D { width: (rx1 - rx0) as u32, height: (ry1 - ry0) as u32 },
                            };
                            let idx = (j as u32).to_ne_bytes();
                            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::FRAGMENT, 0, &idx);
                            d.cmd_set_scissor(cmd, 0, &[sc]);
                            d.cmd_draw(cmd, 3, 1, 0, 0);
                        }
                    }
                }
            }
            d.cmd_end_rendering(cmd);
        }
    }

    /// 2-pass compute mipmap downsample (levels 1..mips in 2 dispatches).
    unsafe fn build_mips_compute(&self, cmd: vk::CommandBuffer, pipe: vk::Pipeline, img: &Image) {
        let d = &self.device;
        barrier(d, cmd, img.image, range(0, 1), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
            (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
        if img.mips <= 1 {
            return;
        }
        barrier(d, cmd, img.image, range(1, img.mips - 1), vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::NONE),
            (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE));

        unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe) };

        let mut src_mip = 0u32;
        let mut sw = img.extent.width;
        let mut sh = img.extent.height;
        while src_mip + 1 < img.mips {
            let n = (img.mips - 1 - src_mip).min(4);
            let src_info = [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: img.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let dst = |k: u32| {
                let m = (src_mip + k).min(img.mips - 1) as usize;
                [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: img.mip_views[m],
                    image_layout: vk::ImageLayout::GENERAL,
                }]
            };
            let (d1, d2, d3, d4) = (dst(1), dst(2), dst(3), dst(4));
            let writes = [
                vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&src_info),
                vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&d1),
                vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&d2),
                vk::WriteDescriptorSet::default().dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&d3),
                vk::WriteDescriptorSet::default().dst_binding(4).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&d4),
            ];
            let pc: [u32; 4] = [
                (1.0f32 / sw.max(1) as f32).to_bits(),
                (1.0f32 / sh.max(1) as f32).to_bits(),
                src_mip,
                n,
            ];
            let pc_bytes = unsafe { std::slice::from_raw_parts(pc.as_ptr().cast::<u8>(), 16) };
            let mw = (sw / 2).max(1);
            let mh = (sh / 2).max(1);
            unsafe {
                d.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, self.mip_layout, 0, &writes);
                d.cmd_push_constants(cmd, self.mip_layout, vk::ShaderStageFlags::COMPUTE, 0, pc_bytes);
                d.cmd_dispatch(cmd, mw.div_ceil(16), mh.div_ceil(16), 1);
            }
            let next_src = src_mip + n;
            if next_src + 1 < img.mips {
                barrier(d, cmd, img.image, range(next_src, 1), vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                    (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
                for _ in 0..n {
                    sw = (sw / 2).max(1);
                    sh = (sh / 2).max(1);
                }
            }
            src_mip = next_src;
        }
        // Transition remaining mips from GENERAL to SHADER_READ_ONLY_OPTIMAL.
        // Note: mip 4 (if mips > 5) was already transitioned to SHADER_READ_ONLY_OPTIMAL above.
        if img.mips > 5 {
            barrier(d, cmd, img.image, range(1, 3), vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
            barrier(d, cmd, img.image, range(5, img.mips - 5), vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
        } else {
            barrier(d, cmd, img.image, range(1, img.mips - 1), vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
        }
    }

    unsafe fn build_mips_blit(&self, cmd: vk::CommandBuffer, img: &Image) {
        let d = &self.device;
        barrier(d, cmd, img.image, range(0, 1), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
            (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_READ));
        if img.mips > 1 {
            barrier(d, cmd, img.image, range(1, img.mips - 1), vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::NONE),
                (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_WRITE));
        }
        let (mut w, mut h) = (img.extent.width as i32, img.extent.height as i32);
        for m in 1..img.mips {
            let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
            let sub = |mip| vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: mip,
                base_array_layer: 0,
                layer_count: 1,
            };
            unsafe {
                d.cmd_blit_image(cmd, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::ImageBlit {
                        src_subresource: sub(m - 1),
                        src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: w, y: h, z: 1 }],
                        dst_subresource: sub(m),
                        dst_offsets: [vk::Offset3D::default(), vk::Offset3D { x: nw, y: nh, z: 1 }],
                    }],
                    vk::Filter::LINEAR);
            }
            barrier(d, cmd, img.image, range(m, 1), vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_WRITE),
                (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_READ));
            (w, h) = (nw, nh);
        }
        barrier(d, cmd, img.image, range(0, img.mips), vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::TRANSFER_READ),
            (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
    }

    /// One full-screen draw into `view`.
    fn pass(&self, cmd: vk::CommandBuffer, pipe: vk::Pipeline, set: &Bindings, view: vk::ImageView, e: vk::Extent2D) {
        self.pass_area(cmd, pipe, set, &[view], e, None);
    }

    /// The same, limited to `areas` when given: one draw per rectangle, and
    /// pixels outside them keep their contents (load), so only they cost.
    fn pass_area(&self, cmd: vk::CommandBuffer, pipe: vk::Pipeline, set: &Bindings, views: &[vk::ImageView], e: vk::Extent2D, areas: Option<&[vk::Rect2D]>) {
        let d = &self.device;
        let load_op = if areas.is_some() { vk::AttachmentLoadOp::LOAD } else { vk::AttachmentLoadOp::DONT_CARE };
        let mut att_buf = [vk::RenderingAttachmentInfo::default(); 2];
        for (slot, &view) in att_buf.iter_mut().zip(views) {
            *slot = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(load_op)
                .store_op(vk::AttachmentStoreOp::STORE);
        }
        let att = &att_buf[..views.len()];
        let full = [vk::Rect2D { offset: vk::Offset2D::default(), extent: e }];
        let areas = areas.unwrap_or(&full);
        let area = areas.iter().fold(None::<(i32, i32, i32, i32)>, |b, r| {
            let (x0, y0) = (r.offset.x, r.offset.y);
            let (x1, y1) = (x0 + r.extent.width as i32, y0 + r.extent.height as i32);
            Some(b.map_or((x0, y0, x1, y1), |b| (b.0.min(x0), b.1.min(y0), b.2.max(x1), b.3.max(y1))))
        });
        let (x0, y0, x1, y1) = area.unwrap_or((0, 0, 1, 1));
        let area = vk::Rect2D { offset: vk::Offset2D { x: x0, y: y0 }, extent: vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 } };
        unsafe {
            d.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(att),
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            self.push_bindings(cmd, set);
            d.cmd_set_viewport(cmd, 0, &[vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: e.width as f32,
                height: e.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }]);
            for r in areas {
                d.cmd_set_scissor(cmd, 0, std::slice::from_ref(r));
                d.cmd_draw(cmd, 3, 1, 0, 0);
            }
            d.cmd_end_rendering(cmd);
        }
    }

    /// Binds the frame's resources (Vulkan 1.4 push descriptors, stack-allocated).
    fn push_bindings(&self, cmd: vk::CommandBuffer, b: &Bindings) {
        let ubo = [vk::DescriptorBufferInfo { buffer: b.ubo, offset: 0, range: b.ubo_size }];
        let img = |v: vk::ImageView| {
            [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: v,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }]
        };
        let (scene, prev, cur, fields, sea_h, sea_v, sea_sh) = (
            img(b.scene), img(b.prev), img(b.cur), img(b.fields), img(b.sea_height), img(b.sea_vis), img(b.sea_shadow),
        );
        let roses = [vk::DescriptorBufferInfo { buffer: b.roses.0, offset: 0, range: b.roses.1 }];
        let w = |binding: u32| vk::WriteDescriptorSet::default().dst_binding(binding);
        let writes = [
            w(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&ubo),
            w(3).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&scene),
            w(4).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&prev),
            w(5).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&cur),
            w(6).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&roses),
            w(7).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&fields),
            w(8).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&sea_h),
            w(9).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&sea_v),
            w(10).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&sea_sh),
        ];
        unsafe {
            self.device.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &writes);
        }
    }

    /// GPU milliseconds of each pass (PASS_NAMES) of the target's last
    /// finished frame.
    pub fn pass_times(&self, t: &Target) -> Option<[f64; 5]> {
        let mut ts = [0u64; QUERIES as usize];
        unsafe {
            self.device.get_query_pool_results(t.queries, 0, &mut ts, vk::QueryResultFlags::TYPE_64).ok()?;
        }
        Some(std::array::from_fn(|i| ts[i + 1].wrapping_sub(ts[i]) as f64 * self.ts_period * 1e-6))
    }

    /// Submits `t.cmd`, signalling the target's fence.
    pub fn submit(&self, t: &Target, wait: Option<vk::Semaphore>, signal: Option<vk::Semaphore>) -> Result<()> {
        let cbi = [vk::CommandBufferSubmitInfo::default().command_buffer(t.cmd)];
        let w = wait.map(|s| {
            [vk::SemaphoreSubmitInfo::default()
                .semaphore(s)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)]
        });
        let s = signal.map(|s| {
            [vk::SemaphoreSubmitInfo::default()
                .semaphore(s)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)]
        });
        let mut info = vk::SubmitInfo2::default().command_buffer_infos(&cbi);
        if let Some(w) = &w {
            info = info.wait_semaphore_infos(w);
        }
        if let Some(s) = &s {
            info = info.signal_semaphore_infos(s);
        }
        unsafe {
            self.device.end_command_buffer(t.cmd)?;
            self.device.queue_submit2(self.queue, &[info], t.fence)?;
        }
        Ok(())
    }

    /// Renders `frames` consecutive frames offscreen and returns the last one
    /// as tightly packed RGBA8 (sRGB-encoded by the composite shader).
    pub fn render_headless(
        &mut self,
        extent: vk::Extent2D,
        scale: f32,
        mut frame_at: impl FnMut(u64) -> (FrameUniform, Vec<[f32; 4]>),
        frames: u64,
        wanted: impl Fn(u64) -> bool,
        mut each: impl FnMut(u64, &[u8]) -> Result<()>,
        mut passes: impl FnMut(u64, [f64; 5]),
    ) -> Result<()> {
        let mut t = self.target(extent, scale)?;
        let out = self.image(
            extent,
            vk::Format::R8G8B8A8_UNORM,
            1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let bytes = extent.width as u64 * extent.height as u64 * 4;
        let rb = self.host_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
        for i in 0..frames {
            let (f, roses) = frame_at(i);
            self.record(&mut t, &f, &roses, None, out.image, out.view, vk::Format::R8G8B8A8_UNORM, extent,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            if wanted(i) { unsafe {
                self.device.cmd_copy_image_to_buffer(t.cmd, out.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    rb.buffer, &[vk::BufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D::default(),
                        image_extent: vk::Extent3D { width: extent.width, height: extent.height, depth: 1 },
                    }]);
            } }
            self.submit(&t, None, None)?;
            unsafe { self.device.wait_for_fences(&[t.fence], true, u64::MAX)? };
            if let Some(p) = self.pass_times(&t) {
                passes(i, p);
            }
            if wanted(i) {
                let data = unsafe { std::slice::from_raw_parts(rb.ptr, bytes as usize) };
                each(i, data)?;
            }
        }
        self.destroy_buffer(&rb);
        self.destroy_image(&out);
        self.destroy_target(&t);
        Ok(())
    }

    /// Analytic heightfield ray tracing needs no BLAS upload.
    #[allow(dead_code)]
    pub fn upload_world(&mut self, _sea: &crate::scene::Sea) -> Result<()> {
        Ok(())
    }

    pub fn wait_idle(&self) {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
    }
}

fn pipeline_cache_path() -> Option<std::path::PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))?;
    Some(base.join("ame/pipeline.cache"))
}

fn drm_matches(instance: &ash::Instance, pd: vk::PhysicalDevice, major: i64, minor: i64) -> bool {
    let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
    if !exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::physical_device_drm::NAME))
    {
        return false;
    }
    let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push(&mut drm);
    unsafe { instance.get_physical_device_properties2(pd, &mut props) };
    (drm.has_primary == vk::TRUE && drm.primary_major == major && drm.primary_minor == minor)
        || (drm.has_render == vk::TRUE && drm.render_major == major && drm.render_minor == minor)
}

/// What one frame binds: set 0 of every pass.
struct Bindings {
    ubo: vk::Buffer,
    ubo_size: u64,
    scene: vk::ImageView,
    prev: vk::ImageView,
    cur: vk::ImageView,
    roses: (vk::Buffer, u64),
    fields: vk::ImageView,
    sea_height: vk::ImageView,
    sea_vis: vk::ImageView,
    sea_shadow: vk::ImageView,
}

pub fn range(base: u32, count: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: base,
        level_count: count,
        base_array_layer: 0,
        layer_count: 1,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn barrier(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)
        .old_layout(old)
        .new_layout(new)
        .image(image)
        .subresource_range(range)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

/// The NVIDIA kernel module and the user-space driver the Vulkan loader would
/// use disagree: after a NixOS rebuild, /run/opengl-driver moves to the new
/// driver while the old module stays loaded until a reboot, and the new
/// driver then reports no GPU at all.
struct NvidiaMismatch {
    /// The loaded kernel module's version.
    kernel: String,
    /// The Vulkan manifest of a driver of that version still in the store.
    icd: Option<std::path::PathBuf>,
}

fn nvidia_mismatch() -> Option<NvidiaMismatch> {
    let ver = std::fs::read_to_string("/proc/driver/nvidia/version").ok()?;
    let kernel = kernel_module_version(&ver)?;
    let dir = std::path::Path::new("/run/opengl-driver/share/vulkan/icd.d");
    let manifests: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("nvidia"))
        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
        .collect();
    // No NVIDIA manifest there (not NixOS, or no NVIDIA user space): nothing
    // to say. One naming the kernel's version: they agree.
    if manifests.is_empty() || manifests.iter().any(|m| m.contains(&format!("-{kernel}/"))) {
        return None;
    }
    let suffix = format!("-{kernel}");
    let icd = std::fs::read_dir("/nix/store").ok().and_then(|d| {
        d.flatten().find_map(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            if !(n.contains("-nvidia-x11-") && n.ends_with(&suffix)) {
                return None;
            }
            let p = e.path().join("share/vulkan/icd.d/nvidia_icd.json");
            p.is_file().then_some(p)
        })
    });
    Some(NvidiaMismatch { kernel, icd })
}

/// "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.73.04  Release Build ..."
fn kernel_module_version(s: &str) -> Option<String> {
    let line = s.lines().find(|l| l.starts_with("NVRM version"))?;
    line.split_whitespace()
        .find(|w| w.split('.').count() >= 2 && w.split('.').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())))
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    #[test]
    fn reads_the_kernel_module_version() {
        let open = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.73.04  Release Build  (nixbld@)  \nGCC version: x\n";
        assert_eq!(super::kernel_module_version(open).as_deref(), Some("620.73.04"));
        let closed = "NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.120  Fri Sep 13 10:10:01 UTC 2024\n";
        assert_eq!(super::kernel_module_version(closed).as_deref(), Some("550.120"));
    }
}
