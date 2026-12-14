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

use crate::scene::FrameUniform;

const SCENE_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const TRAIL_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
/// The roses alive this frame, worked out once (shaders/scene.frag ROSE_PASS):
/// one row per rose: its state (10 vec4s), then its petals seen directly and
/// in the water (4 each, shaders/scene.frag petalFrame).
const ROSE_FORMAT: vk::Format = vk::Format::R32G32B32A32_SFLOAT;
const ROSE_EXTENT: vk::Extent2D = vk::Extent2D { width: 10 + 8 * 18, height: 12 };
/// Slow fields (warp, hue drift, snow clusters), one texel per FIELD_CELL²
/// output pixels (shaders/scene.frag FIELD_PASS).
const FIELD_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const FIELD_CELL: u32 = 8;
/// What the scene pass needs from a device besides Vulkan 1.4.
const RT_EXTENSIONS: [&CStr; 3] = [
    ash::khr::acceleration_structure::NAME,
    ash::khr::ray_query::NAME,
    ash::khr::deferred_host_operations::NAME,
];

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
    sampler: vk::Sampler,
    scene_pipe: vk::Pipeline,
    trail_pipe: vk::Pipeline,
    rose_pipe: vk::Pipeline,
    field_pipe: vk::Pipeline,
    composite: Vec<(vk::Format, bool, vk::Pipeline)>,
    as_fn: Option<ash::khr::acceleration_structure::Device>,
    /// Ray-traced waves (else the NO_RT scene shader).
    pub rt: bool,
    /// Nanoseconds per timestamp tick.
    ts_period: f64,
    pub(crate) scratch_align: u64,
    pub(crate) world: Option<crate::rt::World>,
}

pub struct Buffer {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// mapped pointer for host-visible buffers, else null
    pub ptr: *mut u8,
    pub size: u64,
    /// device address when created with SHADER_DEVICE_ADDRESS, else 0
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
    pub roses: Image,
    /// The same, copied where a uniform block reads it.
    rose_buf: Buffer,
    pub fields: Image,
    pub trails: [Image; 2],
    ubo: Buffer,
    tlas: Option<crate::rt::Tlas>,
    pub cmd_pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
    pub fence: vk::Fence,
    pub frame: u64,
    fresh: bool,
    /// GPU timestamps around each pass (PASS_NAMES).
    queries: vk::QueryPool,
}

/// Passes timed per frame (timestamps before the first and after each).
pub const PASS_NAMES: [&str; 5] = ["tlas+pre", "scene", "mips", "trail", "composite"];
const QUERIES: u32 = PASS_NAMES.len() as u32 + 1;

impl Gpu {
    /// `want` filters adapters by name substring (case-insensitive), "discrete",
    /// "integrated" or "auto"; `extensions` are instance extensions (surface);
    /// `rt`: ray-trace the waves (falls back to the plain march when no GPU can).
    /// A CPU device (llvmpipe) is used only when asked for by name or with
    /// "cpu": drawn on the CPU this costs seconds a frame, so no GPU is an
    /// error rather than a silent fallback.
    pub fn new(want: &str, extensions: &[&CStr], drm: Option<(i64, i64)>, mut rt: bool) -> Result<Self> {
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
        let mut attempt = 0;
        let (instance, pdev, queue_family, adapter) = loop {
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
            let dev_exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
            let has = |n: &CStr| dev_exts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
            if rt && !RT_EXTENSIONS.iter().all(|n| has(n)) {
                continue;
            }
            let Some(qf) = unsafe { instance.get_physical_device_queue_family_properties(pd) }
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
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
            // The compositor's own GPU beats every other rule: presenting from
            // another one costs a copy across PCIe every frame.
            if let Some((major, minor)) = drm {
                if drm_matches(&instance, pd, major, minor) {
                    score += 1000;
                }
            }
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, pd, qf as u32, name));
            }
        }
        if let Some((_, pdev, qf, name)) = best {
            break (instance, pdev, qf, name);
        }
        unsafe { instance.destroy_instance(None) };
        // GPUs without ray-tracing hardware (the laptop's Vega): Mesa's RADV
        // emulates ray queries in shaders when asked, before the instance.
        if rt && attempt == 0 && std::env::var_os("RADV_PERFTEST").is_none() {
            // SAFETY: called at startup, before any thread is spawned.
            unsafe { std::env::set_var("RADV_PERFTEST", "emulate_rt") };
            attempt += 1;
            continue;
        }
        if rt {
            eprintln!("ame: no GPU with ray queries: drawing the waves without ray tracing");
            rt = false;
            continue;
        }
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
        };

        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let mut f14 = vk::PhysicalDeviceVulkan14Features::default().push_descriptor(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut f_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
        let mut f_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let prio = [1.0];
        let qinfo = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&prio)];
        let swapchain_ok = unsafe { instance.enumerate_device_extension_properties(pdev)? }
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::swapchain::NAME));
        let mut exts: Vec<*const i8> = if rt { RT_EXTENSIONS.iter().map(|n| n.as_ptr()).collect() } else { Vec::new() };
        if swapchain_ok {
            exts.push(ash::khr::swapchain::NAME.as_ptr());
        }
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qinfo)
            .enabled_extension_names(&exts)
            .push(&mut f12)
            .push(&mut f13)
            .push(&mut f14);
        if rt {
            info = info.push(&mut f_as).push(&mut f_rq);
        }
        let device = unsafe { instance.create_device(pdev, &info, None) }
        .context("creating the Vulkan device")?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let mem = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let ts_period = unsafe { instance.get_physical_device_properties(pdev) }.limits.timestamp_period as f64;

        let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        if rt {
            let mut props2 = vk::PhysicalDeviceProperties2::default().push(&mut as_props);
            unsafe { instance.get_physical_device_properties2(pdev, &mut props2) };
        }
        let scratch_align = (as_props.min_acceleration_structure_scratch_offset_alignment as u64).max(1);
        let as_fn = rt.then(|| ash::khr::acceleration_structure::Device::load(&instance, &device));

        // Without ray tracing there is no BVH: bindings 1 (tiles) and 2 (TLAS)
        // do not exist (the NO_RT shader declares neither).
        let bindings: Vec<_> = (0..8)
            .filter(|&b| rt || !matches!(b, 1 | 2))
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .descriptor_type(match b {
                        0 => vk::DescriptorType::UNIFORM_BUFFER,
                        1 | 6 => vk::DescriptorType::STORAGE_BUFFER,
                        2 => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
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
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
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
            sampler,
            scene_pipe: vk::Pipeline::null(),
            trail_pipe: vk::Pipeline::null(),
            rose_pipe: vk::Pipeline::null(),
            field_pipe: vk::Pipeline::null(),
            composite: Vec::new(),
            as_fn,
            rt,
            ts_period,
            scratch_align,
            world: None,
        };
        let scene = if rt { &spv!("scene.frag")[..] } else { &spv!("scene_nort.frag")[..] };
        gpu.scene_pipe = gpu.pipeline(scene, &[SCENE_FORMAT])?;
        gpu.trail_pipe = gpu.pipeline(spv!("trail.frag"), &[TRAIL_FORMAT])?;
        gpu.rose_pipe = gpu.pipeline(spv!("roses.frag"), &[ROSE_FORMAT])?;
        gpu.field_pipe = gpu.pipeline(spv!("fields.frag"), &[FIELD_FORMAT])?;
        Ok(gpu)
    }

    /// The acceleration-structure functions (only with ray tracing).
    pub(crate) fn as_fn(&self) -> &ash::khr::acceleration_structure::Device {
        self.as_fn.as_ref().expect("ray tracing is off")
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

    fn pipeline(&self, frag: &[u8], formats: &[vk::Format]) -> Result<vk::Pipeline> {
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
            .map(|_| vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA))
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
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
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
            self.pipeline(spv!("composite_mrt.frag"), &[format, TRAIL_FORMAT])?
        } else {
            self.pipeline(spv!("composite.frag"), &[format])?
        };
        self.composite.push((format, mrt, p));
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
        let mips = 32 - (se.width.max(se.height)).leading_zeros();
        let mips = mips.min(8);
        let scene = self.image(
            se,
            SCENE_FORMAT,
            mips,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        )?;
        let te = scaled(scale);
        let tu = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST;
        let trails = [
            self.image(te, TRAIL_FORMAT, 1, tu)?,
            self.image(te, TRAIL_FORMAT, 1, tu)?,
        ];
        let roses = self.image(ROSE_EXTENT, ROSE_FORMAT, 1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)?;
        let rose_buf = self.buffer((ROSE_EXTENT.width * ROSE_EXTENT.height * 16) as u64,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        let fe = vk::Extent2D { width: extent.width.div_ceil(FIELD_CELL), height: extent.height.div_ceil(FIELD_CELL) };
        let fields = self.image(fe, FIELD_FORMAT, 1, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)?;
        let ubo = self.host_buffer(
            std::mem::size_of::<FrameUniform>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let tlas = if self.rt { Some(crate::rt::Tlas::new(self)?) } else { None };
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
                roses,
                rose_buf,
                fields,
                scene,
                trails,
                ubo,
                tlas,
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
        if let Some(tl) = &t.tlas {
            tl.destroy(self);
        }
        self.destroy_image(&t.scene);
        self.destroy_image(&t.roses);
        self.destroy_buffer(&t.rose_buf);
        self.destroy_image(&t.fields);
        for i in &t.trails {
            self.destroy_image(i);
        }
    }

    /// Forget the trail history (after a pause or a jump in time).
    pub fn reset_history(t: &mut Target) {
        t.fresh = true;
    }

    /// Waits for the target's previous frame, then records this one into
    /// `t.cmd`: the TLAS for the rings at `angles` (scene::Sea::angles),
    /// scene, mips, trail, and composite into `out` (whose layout goes
    /// from `out_old` to `out_final`). The caller submits.
    pub fn record(
        &mut self,
        t: &mut Target,
        frame: &FrameUniform,
        angles: &[f32],
        visible: Option<&[[f32; 4]]>,
        out: vk::Image,
        out_view: vk::ImageView,
        out_format: vk::Format,
        out_extent: vk::Extent2D,
        out_final: vk::ImageLayout,
    ) -> Result<()> {
        // Trail and output the same size: the composite writes the trail too.
        let mrt = t.trails[0].extent == out_extent;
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
            let parity = (t.frame % 2) as usize;
            let set = Bindings {
                ubo: t.ubo.buffer,
                ubo_size: t.ubo.size,
                scene: t.scene.view,
                prev: t.trails[1 - parity].view,
                cur: t.trails[parity].view,
                roses: (t.rose_buf.buffer, t.rose_buf.size),
                fields: t.fields.view,
                tlas: t.tlas.as_ref().map(|tl| tl.handle()),
                prims: if self.rt {
                    Some(self.world.as_ref().map(|w| (w.prims.buffer, w.prims.size)).context("no world uploaded")?)
                } else {
                    None
                },
            };
            if let Some(tl) = &t.tlas {
                tl.build(self, cmd, angles);
            }
            // 0. Once a frame, not per pixel: the roses alive now, and the slow
            // fields at 1/8 resolution.
            for (img, pipe) in [(&t.roses, self.rose_pipe), (&t.fields, self.field_pipe)] {
                barrier(d, cmd, img.image, range(0, 1), vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COPY, vk::AccessFlags2::SHADER_SAMPLED_READ),
                    (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
                self.pass(cmd, pipe, &set, img.view, img.extent);
                barrier(d, cmd, img.image, range(0, 1), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
            }
            // Every pixel reads the same roses: from a uniform block that is a
            // scalar load, where a texel fetch costs every lane.
            barrier(d, cmd, t.roses.image, range(0, 1), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::NONE),
                (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ));
            d.cmd_copy_image_to_buffer(cmd, t.roses.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, t.rose_buf.buffer,
                &[vk::BufferImageCopy {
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
                    image_extent: vk::Extent3D { width: ROSE_EXTENT.width, height: ROSE_EXTENT.height, depth: 1 },
                }]);
            let bb = [vk::BufferMemoryBarrier2::default()
                .buffer(t.rose_buf.buffer)
                .size(vk::WHOLE_SIZE)
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&bb));
            stamp(1);

            // Only part of the output visible (scene pass culling): ray-trace
            // that box and keep last frame's pixels elsewhere, hidden anyway.
            let fresh = t.fresh;
            // First frame: give the "previous" trail defined, black contents.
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

            // 1. The scene into mip 0.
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
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ));
            if t.scene.mips > 1 {
                barrier(d, cmd, t.scene.image, range(1, t.scene.mips - 1), vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::NONE),
                    (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::NONE));
            }
            self.pass_area(cmd, self.scene_pipe, &set, &[t.scene.mip_views[0]], se, areas.as_deref());
            stamp(2);

            // 2. Mip chain by blits: the halo source.
            barrier(d, cmd, t.scene.image, range(0, 1), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_READ));
            barrier(d, cmd, t.scene.image, range(1, t.scene.mips - 1), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::NONE),
                (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_WRITE));
            let (mut w, mut h) = (se.width as i32, se.height as i32);
            for m in 1..t.scene.mips {
                let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
                let sub = |mip| vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                d.cmd_blit_image(cmd, t.scene.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    t.scene.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::ImageBlit {
                        src_subresource: sub(m - 1),
                        src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: w, y: h, z: 1 }],
                        dst_subresource: sub(m),
                        dst_offsets: [vk::Offset3D::default(), vk::Offset3D { x: nw, y: nh, z: 1 }],
                    }],
                    vk::Filter::LINEAR);
                barrier(d, cmd, t.scene.image, range(m, 1), vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_WRITE),
                    (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_READ));
                (w, h) = (nw, nh);
            }
            barrier(d, cmd, t.scene.image, range(0, t.scene.mips), vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::BLIT, vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::TRANSFER_READ),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));

            stamp(3);
            // 3. Trail feedback: trails[parity] from trails[1 - parity] + scene.
            let tr = &t.trails[parity];
            barrier(d, cmd, tr.image, range(0, 1), vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
            let trail_done = |d: &ash::Device| barrier(d, cmd, tr.image, range(0, 1), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
            if !mrt {
                self.pass(cmd, self.trail_pipe, &set, tr.view, tr.extent);
                trail_done(d);
            }
            stamp(4);

            // 4. Composite into the output image.
            barrier(d, cmd, out, range(0, 1), vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::NONE),
                (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
            if mrt {
                self.pass_area(cmd, composite, &set, &[out_view, tr.view], out_extent, None);
                trail_done(d);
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
            t.frame += 1;
        }
        Ok(())
    }

    /// One full-screen draw into `view`.
    fn pass(&self, cmd: vk::CommandBuffer, pipe: vk::Pipeline, set: &Bindings, view: vk::ImageView, e: vk::Extent2D) {
        self.pass_area(cmd, pipe, set, &[view], e, None);
    }

    /// The same, limited to `areas` when given: one draw per rectangle, and
    /// pixels outside them keep their contents (load), so only they cost.
    fn pass_area(&self, cmd: vk::CommandBuffer, pipe: vk::Pipeline, set: &Bindings, views: &[vk::ImageView], e: vk::Extent2D, areas: Option<&[vk::Rect2D]>) {
        let d = &self.device;
        let att: Vec<_> = views.iter().map(|&view| vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(if areas.is_some() { vk::AttachmentLoadOp::LOAD } else { vk::AttachmentLoadOp::DONT_CARE })
            .store_op(vk::AttachmentStoreOp::STORE)).collect();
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
                &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&att),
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

    /// Binds the frame's resources (Vulkan 1.4 push descriptors: no pools, no
    /// sets to keep in step with the ping-pong trail images).
    fn push_bindings(&self, cmd: vk::CommandBuffer, b: &Bindings) {
        let ubo = [vk::DescriptorBufferInfo { buffer: b.ubo, offset: 0, range: b.ubo_size }];
        let img = |v: vk::ImageView| {
            [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: v,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }]
        };
        let (scene, prev, cur, fields) = (img(b.scene), img(b.prev), img(b.cur), img(b.fields));
        let roses = [vk::DescriptorBufferInfo { buffer: b.roses.0, offset: 0, range: b.roses.1 }];
        let prims = b.prims.map(|p| [vk::DescriptorBufferInfo { buffer: p.0, offset: 0, range: p.1 }]);
        let tlas = b.tlas.map(|t| [t]);
        let mut as_write = tlas.as_ref().map(|t| vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(t));
        let w = |binding: u32| vk::WriteDescriptorSet::default().dst_binding(binding);
        let mut writes = vec![
            w(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&ubo),
            w(3).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&scene),
            w(4).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&prev),
            w(5).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&cur),
            w(6).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&roses),
            w(7).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&fields),
        ];
        if let (Some(prims), Some(as_write)) = (&prims, &mut as_write) {
            writes.push(w(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(prims));
            writes.push(
                w(2).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1)
                    .push(as_write),
            );
        }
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
        mut frame_at: impl FnMut(u64) -> (FrameUniform, Vec<f32>),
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
            let (f, angles) = frame_at(i);
            self.record(&mut t, &f, &angles, None, out.image, out.view, vk::Format::R8G8B8A8_UNORM, extent,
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

    /// Uploads the sea tiles and builds the BLAS (once, at startup).
    pub fn upload_world(&mut self, sea: &crate::scene::Sea) -> Result<()> {
        let world = crate::rt::World::build(self, sea)?;
        self.world = Some(world);
        Ok(())
    }

    pub fn wait_idle(&self) {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
    }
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
    tlas: Option<vk::AccelerationStructureKHR>,
    prims: Option<(vk::Buffer, u64)>,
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
