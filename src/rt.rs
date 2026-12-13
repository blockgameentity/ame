//! Hardware ray tracing for the clouds.
//!
//! Every puff is a procedural primitive: an AABB in a bottom-level
//! acceleration structure, one BLAS per ring (scene.rs), built once on the
//! GPU at startup. The shader's ray queries get AABB candidates and test the
//! sphere themselves (shaders/scene.frag). Each render target owns a small
//! top-level structure, one instance per ring, rebuilt at the start of every
//! frame with the rings' current rotations: that is the whole animation of
//! the clouds, a few dozen bytes per frame.
use anyhow::{Context, Result};
use ash::vk;

use crate::gpu::{Buffer, Gpu};
use crate::scene::{Clouds, Puff};

pub struct Accel {
    handle: vk::AccelerationStructureKHR,
    buffer: Buffer,
    address: u64,
}

/// The clouds on the GPU: puff spheres for the shader, and the ring BLASes.
pub struct World {
    pub puffs: Buffer,
    blas: Vec<Accel>,
    bases: Vec<u32>,
}

/// Device-local scratch with an address rounded up to the device's alignment.
struct Scratch {
    buffer: Buffer,
    address: u64,
}

fn scratch(gpu: &Gpu, size: u64) -> Result<Scratch> {
    let a = gpu.scratch_align;
    let buffer = gpu.buffer(
        size + a,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        false,
    )?;
    let address = buffer.address.div_ceil(a) * a;
    Ok(Scratch { buffer, address })
}

fn accel(gpu: &Gpu, ty: vk::AccelerationStructureTypeKHR, size: u64) -> Result<Accel> {
    let buffer = gpu.buffer(
        size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        false,
    )?;
    let handle = unsafe {
        gpu.as_fn.create_acceleration_structure(
            &vk::AccelerationStructureCreateInfoKHR::default().buffer(buffer.buffer).size(size).ty(ty),
            None,
        )?
    };
    let address = unsafe {
        gpu.as_fn.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle),
        )
    };
    Ok(Accel { handle, buffer, address })
}

fn destroy_accel(gpu: &Gpu, a: &Accel) {
    unsafe { gpu.as_fn.destroy_acceleration_structure(a.handle, None) };
    gpu.destroy_buffer(&a.buffer);
}

impl World {
    pub fn build(gpu: &Gpu, clouds: &Clouds) -> Result<World> {
        let n = clouds.puffs.len();
        let puffs = gpu.host_buffer((n * size_of::<Puff>()) as u64, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let aabbs = gpu.host_buffer(
            (n * size_of::<vk::AabbPositionsKHR>()) as u64,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        unsafe {
            std::ptr::copy_nonoverlapping(clouds.puffs.as_ptr().cast::<u8>(), puffs.ptr, n * size_of::<Puff>());
            let boxes = std::slice::from_raw_parts_mut(aabbs.ptr.cast::<vk::AabbPositionsKHR>(), n);
            for (b, p) in boxes.iter_mut().zip(&clouds.puffs) {
                let [x, y, z, r] = p.c;
                *b = vk::AabbPositionsKHR { min_x: x - r, min_y: y - r, min_z: z - r, max_x: x + r, max_y: y + r, max_z: z + r };
            }
        }

        let stride = size_of::<vk::AabbPositionsKHR>() as u64;
        let geometries: Vec<_> = clouds
            .rings
            .iter()
            .map(|ring| {
                [vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                    .flags(vk::GeometryFlagsKHR::OPAQUE)
                    .geometry(vk::AccelerationStructureGeometryDataKHR {
                        aabbs: vk::AccelerationStructureGeometryAabbsDataKHR::default()
                            .data(vk::DeviceOrHostAddressConstKHR {
                                device_address: aabbs.address + ring.base as u64 * stride,
                            })
                            .stride(stride),
                    })]
            })
            .collect();
        let mut blas = Vec::new();
        let mut scratches = Vec::new();
        let mut infos = Vec::new();
        for (ring, geom) in clouds.rings.iter().zip(&geometries) {
            let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(geom);
            let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            unsafe {
                gpu.as_fn.get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &info,
                    Some(&[ring.count]),
                    &mut sizes,
                )
            };
            let a = accel(gpu, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, sizes.acceleration_structure_size)?;
            let s = scratch(gpu, sizes.build_scratch_size)?;
            infos.push(
                info.dst_acceleration_structure(a.handle)
                    .scratch_data(vk::DeviceOrHostAddressKHR { device_address: s.address }),
            );
            blas.push(a);
            scratches.push(s);
        }
        let ranges: Vec<[vk::AccelerationStructureBuildRangeInfoKHR; 1]> = clouds
            .rings
            .iter()
            .map(|r| [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(r.count)])
            .collect();
        let range_refs: Vec<Option<&[vk::AccelerationStructureBuildRangeInfoKHR]>> =
            ranges.iter().map(|r| Some(&r[..])).collect();
        one_shot(gpu, |cmd| unsafe { gpu.as_fn.cmd_build_acceleration_structures(cmd, &infos, &range_refs) })
            .context("building the cloud BLASes")?;
        for s in &scratches {
            gpu.destroy_buffer(&s.buffer);
        }
        gpu.destroy_buffer(&aabbs);
        Ok(World { puffs, blas, bases: clouds.rings.iter().map(|r| r.base).collect() })
    }

    pub fn rings(&self) -> usize {
        self.blas.len()
    }

    #[allow(dead_code)]
    pub fn destroy(&self, gpu: &Gpu) {
        for a in &self.blas {
            destroy_accel(gpu, a);
        }
        gpu.destroy_buffer(&self.puffs);
    }
}

/// Records with `f` into a throwaway command buffer, submits, and waits.
fn one_shot(gpu: &Gpu, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
    let d = &gpu.device;
    unsafe {
        let pool = d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.queue_family),
            None,
        )?;
        let cmd = d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0];
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        f(cmd);
        d.end_command_buffer(cmd)?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let cbi = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cbi)], fence)?;
        d.wait_for_fences(&[fence], true, u64::MAX)?;
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
    }
    Ok(())
}

/// One target's top-level structure: an instance per ring.
pub struct Tlas {
    accel: Accel,
    instances: Buffer,
    scratch: Scratch,
    count: u32,
}

impl Tlas {
    pub fn new(gpu: &Gpu) -> Result<Tlas> {
        let world = gpu.world.as_ref().context("upload the world before creating targets")?;
        let count = world.rings() as u32;
        let instances = gpu.host_buffer(
            count as u64 * size_of::<vk::AccelerationStructureInstanceKHR>() as u64,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        let geom = [Self::geometry(&instances)];
        let info = Self::info(&geom);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            gpu.as_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                Some(&[count]),
                &mut sizes,
            )
        };
        let accel = accel(gpu, vk::AccelerationStructureTypeKHR::TOP_LEVEL, sizes.acceleration_structure_size)?;
        let scratch = scratch(gpu, sizes.build_scratch_size)?;
        Ok(Tlas { accel, instances, scratch, count })
    }

    fn geometry(instances: &Buffer) -> vk::AccelerationStructureGeometryKHR<'static> {
        vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false)
                    .data(vk::DeviceOrHostAddressConstKHR { device_address: instances.address }),
            })
    }

    fn info<'a>(geom: &'a [vk::AccelerationStructureGeometryKHR<'a>]) -> vk::AccelerationStructureBuildGeometryInfoKHR<'a> {
        vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(geom)
    }

    pub fn handle(&self) -> vk::AccelerationStructureKHR {
        self.accel.handle
    }

    /// Writes this frame's ring rotations and records the TLAS build, then a
    /// barrier so the scene pass's ray queries see it. The target's fence has
    /// been waited on, so the previous frame no longer reads any of this.
    pub fn build(&self, gpu: &Gpu, cmd: vk::CommandBuffer, angles: &[f32]) {
        let Some(world) = gpu.world.as_ref() else { return };
        let inst = unsafe {
            std::slice::from_raw_parts_mut(
                self.instances.ptr.cast::<vk::AccelerationStructureInstanceKHR>(),
                self.count as usize,
            )
        };
        for (k, slot) in inst.iter_mut().enumerate() {
            let a = angles.get(k).copied().unwrap_or(0.0);
            let (s, c) = a.sin_cos();
            // Rotation about +y: a point straight ahead moves toward +x (right).
            *slot = vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix: [c, 0.0, s, 0.0, 0.0, 1.0, 0.0, 0.0, -s, 0.0, c, 0.0] },
                instance_custom_index_and_mask: vk::Packed24_8::new(world.bases[k], 0xff),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    0,
                    vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                    device_handle: world.blas[k].address,
                },
            };
        }
        let geom = [Self::geometry(&self.instances)];
        let info = Self::info(&geom)
            .dst_acceleration_structure(self.accel.handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: self.scratch.address });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(self.count)];
        unsafe {
            gpu.as_fn.cmd_build_acceleration_structures(cmd, &[info], &[Some(&range[..])]);
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
            gpu.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
        }
    }

    pub fn destroy(&self, gpu: &Gpu) {
        destroy_accel(gpu, &self.accel);
        gpu.destroy_buffer(&self.instances);
        gpu.destroy_buffer(&self.scratch.buffer);
    }
}
