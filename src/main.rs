//! ame: live wallpaper. A moon over the night sea, drawn as anime line art
//! over hardware ray-traced waves, one panorama across every monitor, seen
//! the way someone with HPPD (type 2: steady, no episodes) sees: visual snow,
//! breathing surfaces, trails, halos, drifting hue. The real moon, music and
//! the windows you close move it. See README.md.
//!
//!   ame [daemon]                     draw the wallpaper on every output
//!   ame render [options]             render frames offscreen to PNG
//!   ame ctl <command>                talk to the running daemon

mod audio;
mod config;
mod gpu;
mod scene;
mod schedule;
mod sky;
mod wl;

use anyhow::{Context, Result, bail};
use ash::vk;
use std::path::PathBuf;

use config::Config;
use scene::{FrameUniform, OutputGeom, Pano, Slice};

/// Everything a frame needs that is not the scene itself.
#[derive(Clone, Copy)]
pub struct FrameInput {
    pub pano: Pano,
    pub slice: Slice,
    pub width: u32,
    pub height: u32,
    /// Scene-pass resolution relative to the output.
    pub scale: f32,
    pub t: f64,
    pub dt: f32,
    pub frame: u64,
    /// 0 = full effects, 1 = calm.
    pub calm: f32,
    /// None = follow the schedule.
    pub intensity: Option<f32>,
    pub debug: u32,
    /// 0 flat, 1 + crest shadows from the moon, 2 + wave-to-wave reflections
    pub quality: u32,
    /// Where the real moon is seen from (lat, lon, degrees).
    pub loc: (f64, f64),
    /// Music: bass, mids, highs, beat.
    pub audio: [f32; 4],
    /// Window ripples: desk x, y (mm), age (s), strength.
    pub ripples: [[f32; 4]; 4],
}

pub fn frame_uniform(cfg: &Config, pal: &[[f32; 4]; 16], f: &FrameInput) -> (FrameUniform, Vec<[f32; 4]>) {
    let sched = schedule::intensity(f.t) as f32;
    let i = f.intensity.unwrap_or(sched * cfg.intensity) * (1.0 - f.calm * 0.85);
    let slow = schedule::slow(f.t);
    let (moon, moonx) = scene::moon(&f.pano, f.t, f.loc, cfg.moon);
    let (sun, sunx) = scene::sun(&f.pano, f.t, f.loc, cfg.sun);
    let still = 1.0 - f.calm;
    let mut u = FrameUniform {
        res: [f.width as f32, f.height as f32, 1.0 / f.width as f32, 1.0 / f.height as f32],
        sres: {
            let (w, h) = (scaled(f.width, f.scale), scaled(f.height, f.scale));
            [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32]
        },
        time: [(f.t % 1024.0) as f32, f.dt, f.frame as f32, i],
        view: [f.slice.origin_mm[0], f.slice.origin_mm[1], f.slice.mm_per_px[0], f.slice.mm_per_px[1]],
        pano: [f.pano.rad_per_mm, f.pano.yaw0_mm, f.pano.horizon_mm, scene::EYE_HEIGHT],
        canvas: f.pano.bounds,
        moon,
        slow: [slow.breath, slow.drift, slow.hue, 0.0],
        knobs: [
            f.calm,
            0.75 + 0.25 * i,
            smooth(0.35, 0.85, i),
            // Which 1024 s cycle time.x is in: seeds what repeats per cycle.
            (f.t / 1024.0).floor() as f32,
        ],
        pal: *pal,
        hues: hues(pal),
        info: [f.quality, f.debug, cfg.seed as u32, f.pano.n_outs],
        outs: f.pano.outs,
        moonx,
        audio: f.audio.map(|a| a * still),
        ripples: f.ripples,
        sun,
        sunx,
        geow: [[0.0; 4]; 5],
        rip_k: [[0.0; 4]; 14],
        rip_a: [[0.0; 4]; 14],
        sky_rot: [[0.0; 4]; 3],
        moon_p: [0.0; 4],
        sun_p: [0.0; 4],
        shoot: [[0.0; 4]; 2],
        misc: [0.0; 4],
        hue_cs: [[0.0; 4]; 4],
        rose_info: [0; 4],
        rose_bbox: [[0.0; 4]; scene::MAX_ROSES],
        rose_ring: [[0.0; 4]; scene::MAX_ROSES],
        sea_grid0: [0.0; 4],
        sea_grid1: [0.0; 4],
    };
    let roses = scene::finalize_frame(&mut u);
    (u, roses)
}

/// Same rounding as gpu::Gpu::target.
pub fn scaled(v: u32, s: f32) -> u32 {
    ((v as f32 * s).round() as u32).max(8)
}

/// OKLab hue angle of the eight accent slots.
fn hues(pal: &[[f32; 4]; 16]) -> [[f32; 4]; 2] {
    let mut out = [[0.0; 4]; 2];
    for k in 0..8 {
        let [r, g, b, _] = pal[8 + k];
        let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
        let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
        let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
        let a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
        let bb = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;
        out[k / 4][k % 4] = bb.atan2(a);
    }
    out
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn usage() -> ! {
    eprintln!(
        "usage:
  ame [daemon] [--config FILE]
  ame render [--output NAME | --size WxH] [--t SECONDS] [--frames N]
             [--fps F] [--warmup SECONDS] [--intensity 0..1] [--calm] [--scale S]
             [--debug N] [--quality 0..2] [--every] [--out FILE.png] [--config FILE]
             [--rt on|off] [--gpu NAME|cpu] [--moon real|always] [--sun on|off]
             [--audio BASS,MIDS,HIGHS,BEAT]
             [--ripple X_MM,Y_MM,AGE_S]
  ame ctl ping|status|calm [on|off|toggle]|pause|resume|reload|quit"
    );
    std::process::exit(2)
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = if args.first().is_some_and(|a| !a.starts_with('-')) { args.remove(0) } else { "daemon".into() };
    let mut config_path = None;
    if let Some(i) = args.iter().position(|a| a == "--config") {
        config_path = Some(PathBuf::from(args.get(i + 1).cloned().unwrap_or_else(|| usage())));
        args.drain(i..i + 2);
    }
    match cmd.as_str() {
        "daemon" => wl::run(Config::load(config_path)?),
        "render" => render(Config::load(config_path)?, &args),
        "ctl" => wl::ctl(&args),
        "help" | "-h" | "--help" => usage(),
        _ => usage(),
    }
}

fn render(mut cfg: Config, args: &[String]) -> Result<()> {
    let mut output = None;
    let mut quality = 2;
    let (mut w, mut h) = (3440u32, 1440u32);
    let (mut t0, mut frames, mut fps, mut warmup) = (0.0f64, 1u64, 30.0f64, 2.0f64);
    let mut intensity = None;
    let mut calm = 0.0;
    let mut scale = cfg.scale;
    let mut debug = 0;
    let mut every = false;
    let mut out = PathBuf::from("ame.png");
    let mut rt = cfg.ray_tracing();
    let mut audio = [0.0f32; 4];
    let mut ripples = [[0.0f32; 4]; 4];
    let mut n_ripples = 0;
    let list = |v: &str| -> Result<Vec<f32>> { Ok(v.split(',').map(str::parse).collect::<Result<_, _>>()?) };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().unwrap_or_else(|| usage());
        match a.as_str() {
            "--output" => output = Some(val()),
            "--quality" => quality = val().parse()?,
            "--size" => {
                let v = val();
                let (a, b) = v.split_once('x').context("--size WxH")?;
                (w, h) = (a.parse()?, b.parse()?);
            }
            "--t" => t0 = val().parse()?,
            "--frames" => frames = val().parse()?,
            "--fps" => fps = val().parse()?,
            "--warmup" => warmup = val().parse()?,
            "--intensity" => intensity = Some(val().parse()?),
            "--calm" => calm = 1.0,
            "--scale" => scale = val().parse()?,
            "--debug" => debug = val().parse()?,
            "--every" => every = true,
            "--out" => out = PathBuf::from(val()),
            "--rt" => rt = val() == "on",
            "--gpu" => cfg.gpu = val(),
            "--sun" => cfg.sun = val() == "on",
            "--moon" => cfg.moon = match val().as_str() {
                "always" => config::MoonMode::Always,
                "real" => config::MoonMode::Real,
                _ => usage(),
            },
            "--audio" => {
                let v = list(&val())?;
                anyhow::ensure!(v.len() == 4, "--audio BASS,MIDS,HIGHS,BEAT");
                audio.copy_from_slice(&v);
            }
            "--ripple" => {
                let v = list(&val())?;
                anyhow::ensure!(v.len() == 3 && n_ripples < 4, "--ripple X_MM,Y_MM,AGE_S (up to 4)");
                ripples[n_ripples] = [v[0], v[1], v[2], 1.0];
                n_ripples += 1;
            }
            _ => usage(),
        }
    }
    // One monitor of the configured desk, or a lone screen of --size.
    let (pano, slice) = match &output {
        Some(name) => {
            let outs = config_desk(&cfg);
            let i = outs.iter().position(|o| &o.name == name)
                .with_context(|| format!("{name}: no [output.{name}] with position and size in the config"))?;
            (w, h) = outs[i].size;
            let (p, s) = scene::layout(&outs);
            (p, s[i])
        }
        None => {
            let lone = OutputGeom { name: "screen".into(), pos: (0, 0), size: (w, h), mm: (0.0, 0.0), offset_mm: (0.0, 0.0) };
            let (p, s) = scene::layout(&[lone]);
            (p, s[0])
        }
    };
    let pal = cfg.palette_linear()?;
    let mut gpu = gpu::Gpu::new(&cfg.gpu, &[], None, rt)?;
    eprintln!("ame: {} {} {w}x{h}, {}", gpu.adapter, output.as_deref().unwrap_or("screen"),
        if rt { "ray-traced waves (heightfield)" } else { "no ray tracing" });
    let loc = cfg.location();
    {
        let m = sky::moon(t0, loc.0, loc.1);
        eprintln!("ame: the moon from {:.1}, {:.1}: {:.0}% lit, altitude {:.1}°, azimuth {:.0}°", loc.0, loc.1,
            m.lit * 100.0, m.alt.to_degrees(), m.az.to_degrees());
    }
    // Warm up the trail buffers before the frames that are written.
    let warm = (warmup * fps).round() as u64;
    let total = warm + frames;
    let dt = (1.0 / fps) as f32;
    let start = std::time::Instant::now();
    let mut times = Vec::new();
    let mut last = std::time::Instant::now();
    let mut pass_ms: Vec<[f64; 5]> = Vec::new();
    gpu.render_headless(
        vk::Extent2D { width: w, height: h },
        scale,
        |i| {
            let now = std::time::Instant::now();
            times.push(now.duration_since(last).as_secs_f64());
            last = now;
            let t = t0 - warm as f64 / fps + i as f64 / fps;
            let t = t.max(0.0);
            frame_uniform(&cfg, &pal, &FrameInput {
                pano,
                slice,
                width: w,
                height: h,
                scale,
                t,
                dt,
                frame: i,
                calm,
                intensity,
                debug,
                quality: if rt { quality } else { 0 },
                loc,
                audio,
                ripples: ripples.map(|r| if r[3] > 0.0 { [r[0], r[1], r[2] + (t - t0) as f32, r[3]] } else { r }),
            })
        },
        total,
        |i| i >= warm && (every || i + 1 == total),
        |i, rgba| {
            let path = if every {
                let stem = out.file_stem().and_then(|s| s.to_str()).unwrap_or("ame");
                out.with_file_name(format!("{stem}-{:04}.png", i - warm))
            } else {
                out.clone()
            };
            write_png(&path, w, h, rgba)
        },
        |i, p| if i >= warm { pass_ms.push(p) },
    )?;
    eprintln!("ame: {total} frames in {:.2}s", start.elapsed().as_secs_f64());
    if times.len() > 20 {
        let mut steady: Vec<f64> = times[10..times.len() - 1].to_vec();
        steady.sort_by(f64::total_cmp);
        eprintln!("ame: per frame (submit to fence, no readback): median {:.2} ms, p95 {:.2} ms",
            steady[steady.len() / 2] * 1e3, steady[steady.len() * 95 / 100] * 1e3);
    }
    if !pass_ms.is_empty() {
        let med = |k: usize| {
            let mut v: Vec<f64> = pass_ms.iter().map(|p| p[k]).collect();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let parts: Vec<String> = gpu::PASS_NAMES.iter().enumerate().map(|(k, n)| format!("{n} {:.3}", med(k))).collect();
        eprintln!("ame: GPU ms (median): {}; sum {:.3}", parts.join(", "), (0..5).map(med).sum::<f64>());
    }
    Ok(())
}

/// The desk as the config describes it (outputs with position and size).
pub fn config_desk(cfg: &Config) -> Vec<OutputGeom> {
    cfg.output
        .iter()
        .filter_map(|(name, o)| {
            Some(OutputGeom {
                name: name.clone(),
                pos: (o.position?[0], o.position?[1]),
                size: (o.size?[0], o.size?[1]),
                mm: o.size_mm.map(|m| (m[0], m[1])).unwrap_or((0.0, 0.0)),
                offset_mm: (o.offset_mm[0], o.offset_mm[1]),
            })
        })
        .collect()
}

pub fn write_png(path: &std::path::Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    // fdeflate: several times faster than the default on grainy frames (the
    // snow barely compresses anyway), same pixels.
    enc.set_compression(png::Compression::Fast);
    let mut wr = enc.write_header()?;
    wr.write_image_data(rgba)?;
    if w == 0 {
        bail!("empty image");
    }
    Ok(())
}
