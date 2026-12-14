//! Wayland side: one wlr-layer-shell background surface per output, each with
//! its own Vulkan swapchain and render target on the shared device.
//!
//! The outputs are slices of one panorama laid out on the desk in mm
//! (scene::layout), recomputed whenever an output appears, moves or changes.
//!
//! Pacing: strict wall-clock frames. At every multiple of 1/fps s since the
//! epoch each output draws the scene at exactly that time (so all monitors
//! change drawings together), but only after the compositor has shown the previous frame (frame
//! callback). Culling: an output that stops sending callbacks (switched off),
//! that windows cover completely, or that the lock screen hides is not drawn
//! at all; one that windows cover in part ray-traces only the bounding box of
//! what is still visible (Wayfire IPC, covered_outputs). The same poll
//! notices windows closing, minimising or being moved away: each leaves
//! ripples on the sea where it was (window_events).
use anyhow::{Context, Result, anyhow};
use ash::vk;
use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState},
    delegate_compositor, delegate_layer, delegate_output, delegate_registry,
    output::{OutputHandler, OutputState},
    reexports::{
        calloop::{
            EventLoop, Interest, Mode, PostAction,
            generic::Generic,
            timer::{TimeoutAction, Timer},
        },
        calloop_wayland_source::WaylandSource,
    },
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    shell::{
        WaylandSurface,
        wlr_layer::{Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface, LayerSurfaceConfigure},
    },
};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use wayland_client::{
    Connection, Dispatch, Proxy, QueueHandle,
    backend::ObjectId,
    globals::registry_queue_init,
    protocol::{wl_output, wl_surface},
};
use wayland_protocols::wp::{
    fractional_scale::v1::client::{
        wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1,
        wp_fractional_scale_v1::{self, WpFractionalScaleV1},
    },
    viewporter::client::{wp_viewport::WpViewport, wp_viewporter::WpViewporter},
};

use crate::config::Config;
use crate::gpu::{Gpu, Target};
use crate::scene::{Sea, OutputGeom, Pano, Slice};
use crate::{FrameInput, frame_uniform};

struct Swap {
    chain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    format: vk::Format,
    extent: vk::Extent2D,
    acquire: Vec<vk::Semaphore>,
    next_acquire: usize,
    done: Vec<vk::Semaphore>,
}

struct View {
    output: wl_output::WlOutput,
    name: String,
    layer: LayerSurface,
    viewport: Option<WpViewport>,
    fractional: Option<WpFractionalScaleV1>,
    /// Preferred scale in 120ths (fractional-scale), or 120 x integer scale.
    scale120: u32,
    logical: (u32, u32),
    refresh_mhz: i32,
    surface: vk::SurfaceKHR,
    swap: Option<Swap>,
    target: Option<Target>,
    configured: bool,
    /// A frame was presented and its callback has not arrived yet.
    waiting: bool,
    waiting_since: Instant,
    /// The wall-clock frame (t x fps) last drawn.
    drawn: i64,
    slice: Slice,
    rebuild: bool,
    covered: bool,
    /// What of the output is visible (uv rects), None when all of it is.
    visible: Option<Vec<[f32; 4]>>,
    /// When to refresh this output's lock-screen image (see snapshot).
    lock_due: Instant,
}

struct App {
    registry: RegistryState,
    outputs: OutputState,
    compositor: CompositorState,
    layer_shell: LayerShell,
    fractional: Option<WpFractionalScaleManagerV1>,
    viewporter: Option<WpViewporter>,
    conn: Connection,
    gpu: Gpu,
    surface_fn: ash::khr::surface::Instance,
    wl_surface_fn: ash::khr::wayland_surface::Instance,
    swapchain_fn: ash::khr::swapchain::Device,
    cfg: Config,
    pal: [[f32; 4]; 16],
    sea: Sea,
    pano: Pano,
    views: Vec<View>,
    calm: f32,
    calm_target: f32,
    paused: bool,
    covered: Arc<Mutex<Coverage>>,
    /// Windows that closed or moved (from the IPC thread), and the ripples
    /// they left: desk x, y (mm), start (unix s), strength.
    events: Arc<Mutex<Vec<WinEvent>>>,
    ripples: Vec<[f64; 4]>,
    audio: Option<crate::audio::Levels>,
    loc: (f64, f64),
    on_battery: bool,
    battery_checked: Instant,
    last_tick: Instant,
    exit: bool,
}

/// How often each output's lock-screen image is refreshed.
const LOCK_EVERY: Duration = Duration::from_secs(300);

fn now_t() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn socket_path() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("ame.sock")
}

pub fn run(cfg: Config) -> Result<()> {
    if !cfg.vulkan_drivers.is_empty() {
        // Before the loader starts: keeps a sleeping dGPU asleep on PRIME laptops.
        unsafe { std::env::set_var("VK_LOADER_DRIVERS_SELECT", &cfg.vulkan_drivers) };
    }
    let conn = Connection::connect_to_env().context("connecting to Wayland")?;
    let (globals, event_queue) = registry_queue_init::<App>(&conn)?;
    let qh = event_queue.handle();
    QH.with(|q| *q.borrow_mut() = Some(qh.clone()));
    let mut event_loop: EventLoop<App> = EventLoop::try_new()?;
    WaylandSource::new(conn.clone(), event_queue)
        .insert(event_loop.handle())
        .map_err(|e| anyhow!("wayland source: {e}"))?;

    let compositor = CompositorState::bind(&globals, &qh).context("wl_compositor")?;
    let layer_shell = LayerShell::bind(&globals, &qh).context("wlr-layer-shell")?;
    let fractional = globals.bind::<WpFractionalScaleManagerV1, _, _>(&qh, 1..=1, ()).ok();
    let viewporter = globals.bind::<WpViewporter, _, _>(&qh, 1..=1, ()).ok();

    let mut gpu = Gpu::new(
        &cfg.gpu,
        &[ash::khr::surface::NAME, ash::khr::wayland_surface::NAME],
        None,
        cfg.ray_tracing(),
    )?;
    eprintln!("ame: rendering on {}{}", gpu.adapter, if gpu.rt { "" } else { ", without ray tracing" });
    let surface_fn = ash::khr::surface::Instance::load(&gpu.entry, &gpu.instance);
    let wl_surface_fn = ash::khr::wayland_surface::Instance::load(&gpu.entry, &gpu.instance);
    let swapchain_fn = ash::khr::swapchain::Device::load(&gpu.instance, &gpu.device);
    let sea = Sea::build();
    if gpu.rt {
        gpu.upload_world(&sea)?;
        eprintln!("ame: {} sea tiles in the BVH", sea.tiles.len());
    }
    let loc = cfg.location();
    eprintln!("ame: the moon as seen from {:.1}, {:.1}", loc.0, loc.1);
    let audio = cfg.music.then(crate::audio::spawn);

    let covered = Arc::new(Mutex::new(Coverage::default()));
    let events = Arc::new(Mutex::new(Vec::new()));
    spawn_coverage_watch(covered.clone(), events.clone());

    let pal = cfg.palette_linear()?;
    let mut app = App {
        registry: RegistryState::new(&globals),
        outputs: OutputState::new(&globals, &qh),
        compositor,
        layer_shell,
        fractional,
        viewporter,
        conn,
        gpu,
        surface_fn,
        wl_surface_fn,
        swapchain_fn,
        cfg,
        pal,
        sea,
        pano: crate::scene::layout(&[]).0,
        views: Vec::new(),
        calm: 0.0,
        calm_target: 0.0,
        paused: false,
        covered,
        events,
        ripples: Vec::new(),
        audio,
        loc,
        on_battery: on_battery(),
        battery_checked: Instant::now(),
        last_tick: Instant::now(),
        exit: false,
    };

    // Control socket.
    let path = socket_path();
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path).with_context(|| format!("{}", path.display()))?;
    listener.set_nonblocking(true)?;
    event_loop
        .handle()
        .insert_source(Generic::new(listener, Interest::READ, Mode::Level), |_, l, app| {
            while let Ok((stream, _)) = l.accept() {
                app.serve(stream);
            }
            Ok(PostAction::Continue)
        })
        .map_err(|e| anyhow!("ctl socket: {e}"))?;

    event_loop
        .handle()
        .insert_source(Timer::immediate(), |_, _, app| {
            app.tick(&qh_of(app));
            TimeoutAction::ToDuration(app.next_wake())
        })
        .map_err(|e| anyhow!("timer: {e}"))?;

    while !app.exit {
        event_loop.dispatch(None, &mut app)?;
    }
    app.gpu.wait_idle();
    let _ = std::fs::remove_file(&path);
    Ok(())
}

// The timer callback has no QueueHandle; the views keep their own surfaces,
// and frame callbacks need a handle of the right type: keep one around.
thread_local! {
    static QH: std::cell::RefCell<Option<QueueHandle<App>>> = const { std::cell::RefCell::new(None) };
}
fn qh_of(_: &App) -> QueueHandle<App> {
    QH.with(|q| q.borrow().clone()).expect("queue handle")
}

impl App {
    fn view_index(&self, surface: &wl_surface::WlSurface) -> Option<usize> {
        self.views.iter().position(|v| v.layer.wl_surface() == surface)
    }

    fn fps(&self) -> f64 {
        self.cfg.fps.clamp(1.0, 240.0)
    }

    /// Lays the outputs out on the desk again (scene::layout).
    fn relayout(&mut self) {
        let geoms: Vec<OutputGeom> = self
            .views
            .iter()
            .map(|v| {
                let info = self.outputs.info(&v.output);
                let oc = self.cfg.output.get(&v.name);
                let pos = info.as_ref().and_then(|i| i.logical_position).unwrap_or((0, 0));
                let size = info
                    .as_ref()
                    .and_then(|i| i.logical_size)
                    .map(|(w, h)| (w.max(1) as u32, h.max(1) as u32))
                    .unwrap_or((v.logical.0.max(1), v.logical.1.max(1)));
                // wl_output reports the panel's size before rotation.
                let mm = oc.and_then(|o| o.size_mm).map(|m| (m[0], m[1])).or_else(|| {
                    info.as_ref().map(|i| {
                        let (w, h) = (i.physical_size.0 as f32, i.physical_size.1 as f32);
                        let turned = matches!(
                            i.transform,
                            wl_output::Transform::_90
                                | wl_output::Transform::_270
                                | wl_output::Transform::Flipped90
                                | wl_output::Transform::Flipped270
                        );
                        if turned { (h, w) } else { (w, h) }
                    })
                });
                OutputGeom {
                    name: v.name.clone(),
                    pos,
                    size,
                    mm: mm.unwrap_or((0.0, 0.0)),
                    offset_mm: oc.map(|o| (o.offset_mm[0], o.offset_mm[1])).unwrap_or((0.0, 0.0)),
                }
            })
            .collect();
        let (pano, slices) = crate::scene::layout(&geoms);
        for (g, o) in geoms.iter().zip(&slices) {
            eprintln!(
                "ame: {} at {:?} {:?} px, {:?} mm -> desk origin {:?} mm",
                g.name, g.pos, g.size, g.mm, o.origin_mm
            );
        }
        eprintln!("ame: {} output rects for the roses: {:?}", pano.n_outs, &pano.outs[..pano.n_outs as usize]);
        self.pano = pano;
        for (v, s) in self.views.iter_mut().zip(slices) {
            v.slice = s;
        }
    }

    /// The slice in mm per *buffer* pixel of `extent` (layout works in logical px).
    fn slice_for(&self, v: &View, extent: vk::Extent2D) -> Slice {
        let (lw, lh) = (v.logical.0.max(1) as f32, v.logical.1.max(1) as f32);
        Slice {
            origin_mm: v.slice.origin_mm,
            mm_per_px: [
                v.slice.mm_per_px[0] * lw / extent.width.max(1) as f32,
                v.slice.mm_per_px[1] * lh / extent.height.max(1) as f32,
            ],
        }
    }

    fn quality(&self) -> u32 {
        if !self.gpu.rt {
            0
        } else if self.on_battery {
            1
        } else {
            2
        }
    }

    /// Music levels now.
    fn audio(&self) -> [f32; 4] {
        self.audio.as_ref().and_then(|a| a.lock().ok().map(|l| *l)).unwrap_or([0.0; 4])
    }

    /// Up to four live ripples, newest first: desk x, y, age, strength.
    fn ripples_at(&self, t: f64) -> [[f32; 4]; 4] {
        let mut out = [[0.0f32; 4]; 4];
        for (o, r) in out.iter_mut().zip(self.ripples.iter().rev().filter(|r| t - r[2] < RIPPLE_LIFE)) {
            *o = [r[0] as f32, r[1] as f32, (t - r[2]).max(0.0) as f32, r[3] as f32];
        }
        out
    }

    /// Windows that went away since the last tick become ripples on the desk.
    fn take_events(&mut self) {
        let evs = self.events.lock().map(|mut e| std::mem::take(&mut *e)).unwrap_or_default();
        for e in evs {
            let Some(v) = self.views.iter().find(|v| v.name == e.output) else { continue };
            let x = v.slice.origin_mm[0] as f64 + e.x * v.slice.mm_per_px[0] as f64;
            let y = v.slice.origin_mm[1] as f64 + e.y * v.slice.mm_per_px[1] as f64;
            let strength = (e.size / 900.0).clamp(0.5, 1.4);
            self.ripples.push([x, y, e.at, strength]);
        }
        let t = now_t();
        self.ripples.retain(|r| t - r[2] < RIPPLE_LIFE);
        if self.ripples.len() > 4 {
            self.ripples.drain(..self.ripples.len() - 4);
        }
    }

    /// Until the next wall-clock frame.
    fn next_wake(&self) -> Duration {
        let fps = self.fps();
        let t = now_t();
        let next = ((t * fps).floor() + 1.0) / fps;
        Duration::from_secs_f64((next - t).max(0.0) + 0.0005).clamp(Duration::from_millis(1), Duration::from_millis(250))
    }

    fn tick(&mut self, qh: &QueueHandle<App>) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f32();
        self.last_tick = now;
        // Calm eases in and out over 3 s.
        let step = (dt / 3.0).min(1.0);
        self.calm += (self.calm_target - self.calm).clamp(-step, step);

        if now.duration_since(self.battery_checked) > Duration::from_secs(30) {
            self.battery_checked = now;
            let b = on_battery();
            if b != self.on_battery {
                self.on_battery = b;
                for v in &mut self.views {
                    v.rebuild = true;
                }
            }
        }
        self.take_events();
        let fps = self.fps();
        let tick = (now_t() * fps).floor() as i64;
        let covered = self.covered.lock().map(|c| c.clone()).unwrap_or_default();
        for i in 0..self.views.len() {
            let was = self.views[i].covered;
            let vis = covered.get(&self.views[i].name).cloned();
            let is = matches!(vis, Some(None));
            self.views[i].covered = is;
            self.views[i].visible = vis.flatten();
            if was && !is {
                if let Some(t) = &mut self.views[i].target {
                    Gpu::reset_history(t);
                }
                self.views[i].drawn = i64::MIN;
            }
            let v = &self.views[i];
            if self.paused || !v.configured || v.covered || v.drawn >= tick {
                continue;
            }
            if v.waiting {
                // The last drawing is not on screen yet (or the output is off
                // or hidden): skip this one rather than queue behind it.
                continue;
            }
            self.views[i].drawn = tick;
            if let Err(e) = self.render(i, qh, tick as f64 / fps) {
                eprintln!("ame: {}: {e:#}", self.views[i].name);
                self.views[i].rebuild = true;
            }
            if self.views[i].swap.is_some() && now >= self.views[i].lock_due {
                self.views[i].lock_due = now + LOCK_EVERY;
                if let Err(e) = self.snapshot(i) {
                    eprintln!("ame: {}: lock image: {e:#}", self.views[i].name);
                }
            }
        }
    }

    fn scale(&self) -> f32 {
        if self.on_battery { self.cfg.battery_scale } else { self.cfg.scale }
    }

    fn buffer_size(v: &View) -> (u32, u32) {
        let s = v.scale120.max(120);
        (
            ((v.logical.0 * s + 60) / 120).max(1),
            ((v.logical.1 * s + 60) / 120).max(1),
        )
    }

    fn destroy_swap(&self, swap: Swap) {
        let d = &self.gpu.device;
        unsafe {
            for v in swap.views {
                d.destroy_image_view(v, None);
            }
            for s in swap.acquire.into_iter().chain(swap.done) {
                d.destroy_semaphore(s, None);
            }
            self.swapchain_fn.destroy_swapchain(swap.chain, None);
        }
    }

    fn build(&mut self, i: usize) -> Result<()> {
        self.gpu.wait_idle();
        let scale = self.scale();
        let (w, h) = Self::buffer_size(&self.views[i]);
        if let Some(t) = self.views[i].target.take() {
            self.gpu.destroy_target(&t);
        }
        let old = self.views[i].swap.take();
        let surface = self.views[i].surface;
        let caps = unsafe {
            self.surface_fn
                .get_physical_device_surface_capabilities(self.gpu.pdev, surface)?
        };
        let formats = unsafe {
            self.surface_fn
                .get_physical_device_surface_formats(self.gpu.pdev, surface)?
        };
        // UNORM: the composite pass encodes sRGB itself (and dithers after).
        let format = [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM, vk::Format::A2B10G10R10_UNORM_PACK32]
            .into_iter()
            .find_map(|f| formats.iter().find(|s| s.format == f).copied())
            .unwrap_or(formats[0]);
        let modes = unsafe {
            self.surface_fn
                .get_physical_device_surface_present_modes(self.gpu.pdev, surface)?
        };
        let mode = [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE]
            .into_iter()
            .find(|m| modes.contains(m))
            .unwrap_or(vk::PresentModeKHR::FIFO);
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D { width: w, height: h }
        };
        let mut count = (caps.min_image_count + 1).max(3);
        if caps.max_image_count > 0 {
            count = count.min(caps.max_image_count);
        }
        let alpha = [vk::CompositeAlphaFlagsKHR::OPAQUE, vk::CompositeAlphaFlagsKHR::INHERIT]
            .into_iter()
            .find(|a| caps.supported_composite_alpha.contains(*a))
            .unwrap_or(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED);
        let chain = unsafe {
            self.swapchain_fn.create_swapchain(
                &vk::SwapchainCreateInfoKHR::default()
                    .surface(surface)
                    .min_image_count(count)
                    .image_format(format.format)
                    .image_color_space(format.color_space)
                    .image_extent(extent)
                    .image_array_layers(1)
                    .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                    .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
                    .composite_alpha(alpha)
                    .present_mode(mode)
                    .clipped(true)
                    .old_swapchain(old.as_ref().map(|s| s.chain).unwrap_or_default()),
                None,
            )?
        };
        if let Some(old) = old {
            self.destroy_swap(old);
        }
        let images = unsafe { self.swapchain_fn.get_swapchain_images(chain)? };
        let d = &self.gpu.device;
        let views = images
            .iter()
            .map(|&img| unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format.format)
                        .subresource_range(crate::gpu::range(0, 1)),
                    None,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let sem = || unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) };
        let acquire = (0..=images.len()).map(|_| sem()).collect::<Result<Vec<_>, _>>()?;
        let done = (0..images.len()).map(|_| sem()).collect::<Result<Vec<_>, _>>()?;
        let target = self.gpu.target(extent, scale)?;
        let v = &mut self.views[i];
        if let Some(vp) = &v.viewport {
            vp.set_destination(v.logical.0 as i32, v.logical.1 as i32);
        } else {
            v.layer.wl_surface().set_buffer_scale((v.scale120 / 120).max(1) as i32);
        }
        eprintln!(
            "ame: {} {}x{} ({}x{} logical) {:?} {:?}",
            v.name, extent.width, extent.height, v.logical.0, v.logical.1, mode, format.format
        );
        v.swap = Some(Swap { chain, images, views, format: format.format, extent, acquire, next_acquire: 0, done });
        v.target = Some(target);
        v.rebuild = false;
        Ok(())
    }

    /// Writes this output's lock-screen image: the same view right now, calm
    /// (no HPPD), at half size and dimmed, as /ame/<output>.png,
    /// and points lock.sh's /wayfire-wallpaper/<output> at it
    /// (the slideshow keeps the same links). One small offscreen frame every
    /// few minutes.
    fn snapshot(&mut self, i: usize) -> Result<()> {
        let v = &self.views[i];
        let full = v.swap.as_ref().unwrap().extent;
        let extent = vk::Extent2D { width: (full.width / 2).max(1), height: (full.height / 2).max(1) };
        let input = FrameInput {
            pano: self.pano,
            slice: self.slice_for(v, extent),
            width: extent.width,
            height: extent.height,
            scale: 1.0,
            t: now_t(),
            dt: (1.0 / self.fps()) as f32,
            frame: 0,
            calm: 1.0,
            intensity: Some(0.0),
            debug: 0,
            quality: self.quality(),
            loc: self.loc,
            audio: [0.0; 4],
            ripples: [[0.0; 4]; 4],
        };
        let name = v.name.clone();
        let (cfg, pal, sea) = (&self.cfg, &self.pal, &self.sea);
        let mut rgba = Vec::new();
        self.gpu.render_headless(
            extent,
            1.0,
            |f| {
                let t = input.t + f as f64 / 24.0;
                (frame_uniform(cfg, pal, &FrameInput { frame: f, t, ..input }), sea.angles(t))
            },
            4,
            |f| f == 3,
            |_, data| {
                rgba = data.to_vec();
                Ok(())
            },
            |_, _| {},
        )?;
        // Dimmed so the lock indicator reads over it.
        for px in rgba.chunks_exact_mut(4) {
            for c in &mut px[..3] {
                *c = (*c as f32 * 0.6) as u8;
            }
        }
        let run = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let dir = run.join("ame");
        let links = run.join("wayfire-wallpaper");
        std::fs::create_dir_all(&dir)?;
        std::fs::create_dir_all(&links)?;
        let png = dir.join(format!("{name}.png"));
        let tmp = dir.join(format!(".{name}.png"));
        crate::write_png(&tmp, extent.width, extent.height, &rgba)?;
        std::fs::rename(&tmp, &png)?;
        let link = links.join(&name);
        let tmp_link = links.join(format!(".{name}.ame"));
        let _ = std::fs::remove_file(&tmp_link);
        std::os::unix::fs::symlink(&png, &tmp_link)?;
        std::fs::rename(&tmp_link, &link)?;
        Ok(())
    }

    fn render(&mut self, i: usize, qh: &QueueHandle<App>, t: f64) -> Result<()> {
        if self.views[i].rebuild || self.views[i].swap.is_none() {
            self.build(i)?;
        }
        let v = &self.views[i];
        let swap = v.swap.as_ref().unwrap();
        let sem = swap.acquire[swap.next_acquire];
        let acquired = unsafe { self.swapchain_fn.acquire_next_image(swap.chain, 0, sem, vk::Fence::null()) };
        let (idx, suboptimal) = match acquired {
            Ok(r) => r,
            Err(vk::Result::NOT_READY | vk::Result::TIMEOUT) => return Ok(()),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.views[i].rebuild = true;
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
        let (w, h) = (swap.extent.width, swap.extent.height);
        let frame = self.views[i].target.as_ref().unwrap().frame;
        let input = FrameInput {
            pano: self.pano,
            slice: self.slice_for(v, swap.extent),
            width: w,
            height: h,
            scale: self.scale(),
            t,
            dt: (1.0 / self.fps()) as f32,
            frame,
            calm: self.calm,
            intensity: None,
            debug: 0,
            quality: self.quality(),
            loc: self.loc,
            audio: self.audio(),
            ripples: self.ripples_at(t),
        };
        let uniform = frame_uniform(&self.cfg, &self.pal, &input);
        let angles = self.sea.angles(t);
        let (image, view, format, extent, done) = (
            swap.images[idx as usize],
            swap.views[idx as usize],
            swap.format,
            swap.extent,
            swap.done[idx as usize],
        );
        let surface = v.layer.wl_surface().clone();
        let chain = swap.chain;
        let mut target = self.views[i].target.take().unwrap();
        let rec = self.gpu.record(&mut target, &uniform, &angles, self.views[i].visible.as_deref(), image, view, format, extent, vk::ImageLayout::PRESENT_SRC_KHR);
        let sub = rec.and_then(|_| self.gpu.submit(&target, Some(sem), Some(done)));
        self.views[i].target = Some(target);
        sub?;
        // Ask to be told when this frame is on screen; the present's commit
        // carries the request (same connection, requests stay in order).
        surface.frame(qh, surface.clone());
        let waits = [done];
        let chains = [chain];
        let indices = [idx];
        let present = unsafe {
            self.swapchain_fn.queue_present(
                self.gpu.queue,
                &vk::PresentInfoKHR::default().wait_semaphores(&waits).swapchains(&chains).image_indices(&indices),
            )
        };
        let v = &mut self.views[i];
        let swap = v.swap.as_mut().unwrap();
        swap.next_acquire = (swap.next_acquire + 1) % swap.acquire.len();
        v.waiting = true;
        v.waiting_since = Instant::now();
        match present {
            Ok(sub) if sub || suboptimal => v.rebuild = true,
            Ok(_) => {}
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => v.rebuild = true,
            Err(e) => return Err(e.into()),
        }
        let _ = self.conn.flush();
        Ok(())
    }

    fn add_output(&mut self, qh: &QueueHandle<App>, output: wl_output::WlOutput) {
        let info = self.outputs.info(&output);
        let name = info.as_ref().and_then(|i| i.name.clone()).unwrap_or_else(|| "unknown".into());
        let refresh_mhz = info
            .as_ref()
            .and_then(|i| i.modes.iter().find(|m| m.current).map(|m| m.refresh_rate))
            .unwrap_or(60_000);
        let int_scale = info.as_ref().map(|i| i.scale_factor).unwrap_or(1).max(1) as u32;
        let surface = self.compositor.create_surface(qh);
        let layer = self.layer_shell.create_layer_surface(qh, surface, Layer::Background, Some("ame"), Some(&output));
        layer.set_anchor(Anchor::TOP | Anchor::BOTTOM | Anchor::LEFT | Anchor::RIGHT);
        layer.set_exclusive_zone(-1);
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        let wl = layer.wl_surface().clone();
        let fractional = self.fractional.as_ref().map(|m| m.get_fractional_scale(&wl, qh, wl.id()));
        let viewport = self.viewporter.as_ref().map(|vp| vp.get_viewport(&wl, qh, ()));
        // Opaque: the compositor need not draw anything below us.
        if let Ok(region) = smithay_client_toolkit::compositor::Region::new(&self.compositor) {
            region.add(0, 0, i32::MAX, i32::MAX);
            wl.set_opaque_region(Some(region.wl_region()));
        }
        layer.commit();
        let vk_surface = unsafe {
            self.wl_surface_fn.create_wayland_surface(
                &vk::WaylandSurfaceCreateInfoKHR::default()
                    .display(self.conn.backend().display_ptr().cast())
                    .surface(wl.id().as_ptr().cast()),
                None,
            )
        };
        let Ok(vk_surface) = vk_surface else {
            eprintln!("ame: {name}: could not create a Vulkan surface");
            return;
        };
        self.views.push(View {
            output,
            name,
            layer,
            viewport,
            fractional,
            scale120: int_scale * 120,
            logical: (0, 0),
            refresh_mhz,
            surface: vk_surface,
            swap: None,
            target: None,
            configured: false,
            waiting: false,
            waiting_since: Instant::now(),
            drawn: i64::MIN,
            slice: Slice { origin_mm: [0.0; 2], mm_per_px: [0.25; 2] },
            rebuild: true,
            covered: false,
            visible: None,
            lock_due: Instant::now() + Duration::from_secs(5),
        });
    }

    fn remove_view(&mut self, i: usize) {
        self.gpu.wait_idle();
        let mut v = self.views.remove(i);
        if let Some(t) = v.target.take() {
            self.gpu.destroy_target(&t);
        }
        if let Some(s) = v.swap.take() {
            self.destroy_swap(s);
        }
        unsafe { self.surface_fn.destroy_surface(v.surface, None) };
        if let Some(f) = v.fractional {
            f.destroy();
        }
        if let Some(vp) = v.viewport {
            vp.destroy();
        }
        self.relayout();
    }

    fn status(&self) -> String {
        let views: Vec<_> = self
            .views
            .iter()
            .map(|v| {
                let (w, h) = v.swap.as_ref().map(|s| (s.extent.width, s.extent.height)).unwrap_or((0, 0));
                serde_json::json!({
                    "output": v.name,
                    "size": format!("{w}x{h}"),
                    "logical": format!("{}x{}", v.logical.0, v.logical.1),
                    "scale": v.scale120 as f64 / 120.0,
                    "fps": self.fps(),
                    "desk_mm": [v.slice.origin_mm[0].round(), v.slice.origin_mm[1].round()],
                    "covered": v.covered,
                    "visible_uv": v.visible,
                    "hidden": v.waiting && v.waiting_since.elapsed() > Duration::from_secs(1),
                })
            })
            .collect();
        let t = now_t();
        serde_json::json!({
            "adapter": self.gpu.adapter,
            "paused": self.paused,
            "calm": self.calm_target > 0.5,
            "battery": self.on_battery,
            "intensity": crate::schedule::intensity(t) * self.cfg.intensity as f64,
            "ray_tracing": self.gpu.rt,
            "music": self.audio(),
            "ripples": self.ripples.len(),
            "outputs": views,
        })
        .to_string()
    }

    fn command(&mut self, line: &str) -> String {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["ping"] => "pong".into(),
            ["status"] => self.status(),
            ["calm"] | ["calm", "toggle"] => {
                self.calm_target = if self.calm_target > 0.5 { 0.0 } else { 1.0 };
                format!("calm {}", if self.calm_target > 0.5 { "on" } else { "off" })
            }
            ["calm", "on"] => {
                self.calm_target = 1.0;
                "calm on".into()
            }
            ["calm", "off"] => {
                self.calm_target = 0.0;
                "calm off".into()
            }
            ["pause"] => {
                self.paused = true;
                "paused".into()
            }
            ["resume"] => {
                self.paused = false;
                for v in &mut self.views {
                    if let Some(t) = &mut v.target {
                        Gpu::reset_history(t);
                    }
                }
                "resumed".into()
            }
            ["reload"] => match Config::load(None) {
                Ok(c) => {
                    match c.palette_linear() {
                        Ok(p) => self.pal = p,
                        Err(e) => return format!("error: {e:#}"),
                    }
                    self.cfg = c;
                    for v in &mut self.views {
                        v.rebuild = true;
                    }
                    "reloaded".into()
                }
                Err(e) => format!("error: {e:#}"),
            },
            ["quit"] => {
                self.exit = true;
                "bye".into()
            }
            _ => "error: unknown command".into(),
        }
    }

    fn serve(&mut self, mut stream: UnixStream) {
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
        let mut line = String::new();
        if BufReader::new(&stream).read_line(&mut line).is_ok() {
            let reply = self.command(line.trim());
            let _ = writeln!(stream, "{reply}");
        }
    }
}

pub fn ctl(args: &[String]) -> Result<()> {
    if args.is_empty() {
        anyhow::bail!("usage: ame ctl ping|status|calm [on|off|toggle]|pause|resume|reload|quit");
    }
    let mut s = UnixStream::connect(socket_path()).context("is ame running?")?;
    writeln!(s, "{}", args.join(" "))?;
    let mut reply = String::new();
    s.read_to_string(&mut reply)?;
    print!("{reply}");
    if reply.starts_with("error") {
        std::process::exit(1);
    }
    Ok(())
}

fn on_battery() -> bool {
    let Ok(dir) = std::fs::read_dir("/sys/class/power_supply") else { return false };
    let mut battery = false;
    for e in dir.flatten() {
        let p = e.path();
        let kind = std::fs::read_to_string(p.join("type")).unwrap_or_default();
        match kind.trim() {
            "Mains" | "USB" => {
                if std::fs::read_to_string(p.join("online")).unwrap_or_default().trim() == "1" {
                    return false;
                }
            }
            "Battery" => battery = true,
            _ => {}
        }
    }
    battery
}

// ---------------------------------------------------------------- Wayfire IPC
// Polls Wayfire's window list three times a second (see covered_outputs).
/// Per output name: absent = all visible, Some(None) = nothing visible,
/// Some(Some(rects)) = only these uv rects can be seen.
type Coverage = std::collections::HashMap<String, Option<Vec<[f32; 4]>>>;
/// More visible pieces than this are drawn as their bounding box.
const MAX_RECTS: usize = 16;

fn spawn_coverage_watch(covered: Arc<Mutex<Coverage>>, events: Arc<Mutex<Vec<WinEvent>>>) {
    let Some(sock) = std::env::var_os("WAYFIRE_SOCKET") else { return };
    std::thread::spawn(move || {
        let mut last_err: Option<String> = None;
        loop {
            let mut tracker = Tracker::default();
            match UnixStream::connect(&sock) {
                Ok(mut s) => loop {
                    match covered_outputs(&mut s, &mut tracker) {
                        Ok((set, evs)) => {
                            if let Ok(mut c) = covered.lock() {
                                *c = set;
                            }
                            if !evs.is_empty() {
                                if let Ok(mut e) = events.lock() {
                                    e.extend(evs);
                                }
                            }
                        }
                        Err(e) => {
                            if last_err.as_deref() != Some(e.to_string().as_str()) {
                                eprintln!("ame: wayfire ipc: {e:#}");
                                last_err = Some(e.to_string());
                            }
                            break;
                        }
                    }
                    std::thread::sleep(Duration::from_millis(300));
                },
                Err(_) => std::thread::sleep(Duration::from_secs(5)),
            }
            if let Ok(mut c) = covered.lock() {
                c.clear();
            }
            std::thread::sleep(Duration::from_secs(2));
        }
    });
}

fn ipc(s: &mut UnixStream, method: &str) -> Result<serde_json::Value> {
    let msg = serde_json::json!({ "method": method, "data": {} }).to_string();
    s.write_all(&(msg.len() as u32).to_le_bytes())?;
    s.write_all(msg.as_bytes())?;
    let mut len = [0u8; 4];
    s.read_exact(&mut len)?;
    let mut buf = vec![0u8; u32::from_le_bytes(len) as usize];
    s.read_exact(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}

/// What each output shows of the desktop: the windows on its current
/// workspace (opaque toplevels; panels are glass and do not count) are
/// rasterised on a coarse grid, and the cells no window covers are merged
/// into a few rectangles: what is visible. While the screen is locked nothing is.
/// Also returns the windows that went away since the last poll.
fn covered_outputs(s: &mut UnixStream, tracker: &mut Tracker) -> Result<(Coverage, Vec<WinEvent>)> {
    let outputs = ipc(s, "window-rules/list-outputs")?;
    let views = ipc(s, "window-rules/list-views")?;
    let locked = tracker.lock.locked();
    let events = if locked { Vec::new() } else { window_events(tracker, &outputs, &views, now_t()) };
    let mut out = Coverage::new();
    for o in outputs.as_array().into_iter().flatten() {
        let Some(name) = o["name"].as_str() else { continue };
        let Some([_, _, ow, oh]) = geo(&o["geometry"]) else { continue };
        if locked {
            out.insert(name.to_string(), None);
            continue;
        }
        let rects: Vec<[f64; 4]> = views
            .as_array()
            .into_iter()
            .flatten()
            .filter(|v| {
                v["output-name"].as_str() == Some(name)
                    && v["mapped"].as_bool() == Some(true)
                    && v["minimized"].as_bool() != Some(true)
                    && v["role"].as_str() == Some("toplevel")
            })
            .filter_map(|v| geo(&v["geometry"]))
            .collect();
        if rects.is_empty() {
            continue;
        }
        const GX: usize = 64;
        const GY: usize = 36;
        let (cw, ch) = (ow / GX as f64, oh / GY as f64);
        let mut open = vec![false; GX * GY];
        for gy in 0..GY {
            for gx in 0..GX {
                let (x0, y0) = (gx as f64 * cw, gy as f64 * ch);
                open[gy * GX + gx] = !rects
                    .iter()
                    .any(|r| r[0] <= x0 && r[1] <= y0 && r[0] + r[2] >= x0 + cw && r[1] + r[3] >= y0 + ch);
            }
        }
        if open.iter().all(|&o| o) {
            continue;
        }
        let cells = merge_cells(&open, GX, GY);
        let vis = if cells.is_empty() {
            None
        } else {
            let uv = |c: [usize; 4]| [c[0] as f32 / GX as f32, c[1] as f32 / GY as f32, c[2] as f32 / GX as f32, c[3] as f32 / GY as f32];
            if cells.len() <= MAX_RECTS {
                Some(cells.into_iter().map(uv).collect())
            } else {
                let bb = cells.iter().fold([GX, GY, 0, 0], |b, c| [b[0].min(c[0]), b[1].min(c[1]), b[2].max(c[2]), b[3].max(c[3])]);
                Some(vec![uv(bb)])
            }
        };
        out.insert(name.to_string(), vis);
    }
    Ok((out, events))
}

fn geo(v: &serde_json::Value) -> Option<[f64; 4]> {
    Some([v["x"].as_f64()?, v["y"].as_f64()?, v["width"].as_f64()?, v["height"].as_f64()?])
}

/// How long a window's ripples last (s).
const RIPPLE_LIFE: f64 = 12.0;

/// A window gone from where it was: output-local centre (logical px), size.
#[derive(Clone, Debug)]
pub struct WinEvent {
    output: String,
    x: f64,
    y: f64,
    /// sqrt(width x height), px
    size: f64,
    /// unix time
    at: f64,
}

#[derive(Default)]
struct Tracker {
    started: bool,
    windows: std::collections::HashMap<u64, Tracked>,
    lock: LockWatch,
}

struct Tracked {
    /// output, centre and size as last seen
    now: (String, f64, f64, f64),
    /// where it last stood still on screen (None: off screen, e.g. another
    /// workspace)
    settled: Option<(String, f64, f64, f64)>,
    moving: bool,
}

/// Windows that closed, were minimised, or were moved and came to rest
/// somewhere visibly different: each is an event where it used to be.
/// Workspace switches carry windows off screen and back without events.
fn window_events(tr: &mut Tracker, outputs: &serde_json::Value, views: &serde_json::Value, now: f64) -> Vec<WinEvent> {
    let size_of: std::collections::HashMap<&str, (f64, f64)> = outputs
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|o| Some((o["name"].as_str()?, geo(&o["geometry"]).map(|g| (g[2], g[3]))?)))
        .collect();
    let mut events = Vec::new();
    let mut emit = |p: &(String, f64, f64, f64)| {
        events.push(WinEvent { output: p.0.clone(), x: p.1, y: p.2, size: p.3, at: now });
    };
    let mut seen = std::collections::HashSet::new();
    for v in views.as_array().into_iter().flatten() {
        if v["role"].as_str() != Some("toplevel") || v["mapped"].as_bool() != Some(true) || v["minimized"].as_bool() == Some(true) {
            continue;
        }
        let (Some(id), Some(out), Some(g)) = (v["id"].as_u64(), v["output-name"].as_str(), geo(&v["geometry"])) else { continue };
        let Some(&(ow, oh)) = size_of.get(out) else { continue };
        let p = (out.to_string(), g[0] + g[2] / 2.0, g[1] + g[3] / 2.0, (g[2] * g[3]).sqrt());
        let on_screen = (0.0..=ow).contains(&p.1) && (0.0..=oh).contains(&p.2);
        seen.insert(id);
        match tr.windows.get_mut(&id) {
            None => {
                tr.windows.insert(id, Tracked { settled: on_screen.then(|| p.clone()), now: p, moving: false });
            }
            Some(w) => {
                let moved = w.now.0 != p.0 || (w.now.1 - p.1).hypot(w.now.2 - p.2) > 30.0;
                if moved {
                    w.moving = true;
                } else if w.moving {
                    // Came to rest: ripples where it stood, if it now stands
                    // somewhere visibly else on screen (not another workspace).
                    w.moving = false;
                    if let Some(s) = &w.settled {
                        if on_screen && (s.0 != p.0 || (s.1 - p.1).hypot(s.2 - p.2) > 120.0) && tr.started {
                            emit(s);
                        }
                    }
                    w.settled = on_screen.then(|| p.clone());
                } else if w.settled.is_none() && on_screen {
                    w.settled = Some(p.clone());
                }
                w.now = p;
            }
        }
    }
    let started = tr.started;
    tr.windows.retain(|id, w| {
        let keep = seen.contains(id);
        if !keep && !w.moving {
            if let Some(s) = &w.settled {
                if started {
                    emit(s);
                }
            }
        }
        keep
    });
    tr.started = true;
    events
}

/// Open grid cells -> rectangles [x0, y0, x1, y1): runs along each row,
/// stacked while the next row has the same run.
fn merge_cells(open: &[bool], gx: usize, gy: usize) -> Vec<[usize; 4]> {
    let mut done = Vec::new();
    let mut active: Vec<[usize; 4]> = Vec::new();
    for y in 0..gy {
        let mut runs = Vec::new();
        let mut x = 0;
        while x < gx {
            if open[y * gx + x] {
                let s = x;
                while x < gx && open[y * gx + x] {
                    x += 1;
                }
                runs.push((s, x));
            } else {
                x += 1;
            }
        }
        let mut next = Vec::new();
        for (s, e) in runs {
            if let Some(i) = active.iter().position(|r| r[0] == s && r[2] == e) {
                let mut r = active.swap_remove(i);
                r[3] = y + 1;
                next.push(r);
            } else {
                next.push([s, y, e, y + 1]);
            }
        }
        done.append(&mut active);
        active = next;
    }
    done.append(&mut active);
    done
}

/// swaylock (lock.sh) covers every output while it runs. Finding it means
/// reading every process's name (a few ms: most of what a poll costs), so
/// while unlocked that scan runs every LOCK_SCAN (drawing a moment longer
/// under a fresh lock costs nothing anyone sees); while locked only
/// swaylock's own pid is read, so the wallpaper is back as soon as it exits.
#[derive(Default)]
struct LockWatch {
    pid: Option<u32>,
    scanned: Option<Instant>,
}

const LOCK_SCAN: Duration = Duration::from_millis(1500);

impl LockWatch {
    fn locked(&mut self) -> bool {
        if let Some(pid) = self.pid {
            if is_swaylock(pid) {
                return true;
            }
            self.pid = None;
        }
        if self.scanned.is_some_and(|t| t.elapsed() < LOCK_SCAN) {
            return false;
        }
        self.scanned = Some(Instant::now());
        self.pid = session_lock_pid();
        self.pid.is_some()
    }
}

fn is_swaylock(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/comm")).is_ok_and(|c| c.trim_end() == "swaylock")
}

fn session_lock_pid() -> Option<u32> {
    let dir = std::fs::read_dir("/proc").ok()?;
    dir.flatten().filter_map(|e| e.file_name().to_str()?.parse().ok()).find(|&p| is_swaylock(p))
}

// ---------------------------------------------------------------- handlers
impl CompositorHandler for App {
    fn scale_factor_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, surface: &wl_surface::WlSurface, f: i32) {
        if self.fractional.is_none() {
            if let Some(i) = self.view_index(surface) {
                self.views[i].scale120 = f.max(1) as u32 * 120;
                self.views[i].rebuild = true;
            }
        }
    }
    fn transform_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: wl_output::Transform) {}
    fn frame(&mut self, _: &Connection, _: &QueueHandle<Self>, surface: &wl_surface::WlSurface, _: u32) {
        if let Some(i) = self.view_index(surface) {
            let v = &mut self.views[i];
            if v.waiting_since.elapsed() > Duration::from_secs(1) {
                // Back from being hidden or switched off: old trails are stale.
                if let Some(t) = &mut v.target {
                    Gpu::reset_history(t);
                }
                v.drawn = i64::MIN;
            }
            v.waiting = false;
        }
    }
    fn surface_enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
    fn surface_leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
}

impl OutputHandler for App {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.outputs
    }
    fn new_output(&mut self, _: &Connection, qh: &QueueHandle<Self>, output: wl_output::WlOutput) {
        QH.with(|q| *q.borrow_mut() = Some(qh.clone()));
        self.add_output(qh, output);
    }
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, output: wl_output::WlOutput) {
        let info = self.outputs.info(&output);
        if let Some(v) = self.views.iter_mut().find(|v| v.output == output) {
            if let Some(info) = info {
                if let Some(n) = info.name {
                    v.name = n;
                }
                if let Some(m) = info.modes.iter().find(|m| m.current) {
                    v.refresh_mhz = m.refresh_rate;
                }
            }
        }
        self.relayout();
    }
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, output: wl_output::WlOutput) {
        if let Some(i) = self.views.iter().position(|v| v.output == output) {
            self.remove_view(i);
        }
    }
}

impl LayerShellHandler for App {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, layer: &LayerSurface) {
        if let Some(i) = self.views.iter().position(|v| &v.layer == layer) {
            self.remove_view(i);
        }
    }
    fn configure(&mut self, _: &Connection, qh: &QueueHandle<Self>, layer: &LayerSurface, c: LayerSurfaceConfigure, _: u32) {
        QH.with(|q| *q.borrow_mut() = Some(qh.clone()));
        let Some(i) = self.views.iter().position(|v| &v.layer == layer) else { return };
        let mut size = c.new_size;
        if size.0 == 0 || size.1 == 0 {
            let info = self.outputs.info(&self.views[i].output);
            if let Some((w, h)) = info.and_then(|i| i.logical_size) {
                size = (w as u32, h as u32);
            }
        }
        let v = &mut self.views[i];
        if v.logical != size {
            v.logical = size;
            v.rebuild = true;
        }
        v.configured = true;
        self.relayout();
    }
}

impl Dispatch<WpFractionalScaleManagerV1, ()> for App {
    fn event(_: &mut Self, _: &WpFractionalScaleManagerV1, _: <WpFractionalScaleManagerV1 as Proxy>::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}
impl Dispatch<WpViewporter, ()> for App {
    fn event(_: &mut Self, _: &WpViewporter, _: <WpViewporter as Proxy>::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}
impl Dispatch<WpViewport, ()> for App {
    fn event(_: &mut Self, _: &WpViewport, _: <WpViewport as Proxy>::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}
impl Dispatch<WpFractionalScaleV1, ObjectId> for App {
    fn event(state: &mut Self, _: &WpFractionalScaleV1, event: wp_fractional_scale_v1::Event, surface: &ObjectId, _: &Connection, _: &QueueHandle<Self>) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            if let Some(v) = state.views.iter_mut().find(|v| v.layer.wl_surface().id() == *surface) {
                if v.scale120 != scale {
                    v.scale120 = scale;
                    v.rebuild = true;
                }
            }
        }
    }
}

impl ProvidesRegistryState for App {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry
    }
    registry_handlers![OutputState];
}

delegate_compositor!(App);
delegate_output!(App);
delegate_layer!(App);
delegate_registry!(App);

#[cfg(test)]
mod tests {
    use super::merge_cells;

    #[test]
    fn a_window_in_the_middle_leaves_a_frame() {
        // 6x4 grid, a window over the middle 4x2 cells.
        let mut open = vec![true; 24];
        for y in 1..3 {
            for x in 1..5 {
                open[y * 6 + x] = false;
            }
        }
        let rects = merge_cells(&open, 6, 4);
        let area: usize = rects.iter().map(|r| (r[2] - r[0]) * (r[3] - r[1])).sum();
        assert_eq!(area, 24 - 8);
        assert!(rects.len() <= 4, "{rects:?}");
        for r in &rects {
            for y in r[1]..r[3] {
                for x in r[0]..r[2] {
                    assert!(open[y * 6 + x]);
                }
            }
        }
    }

    #[test]
    fn fully_covered_is_empty() {
        assert!(merge_cells(&[false; 12], 4, 3).is_empty());
    }
}

