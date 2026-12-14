//! The world: a night sea under a big moon. One panorama spans every
//! monitor (`layout`).
//!
//! The near sea is real geometry for the ray tracer: a ring of tiles around
//! the eye, each an AABB in a bottom-level acceleration structure that bounds
//! its patch of water at full wave height. The waves themselves are an
//! analytic heightfield in the shader (shaders/scene.frag, `seaH`): on each
//! candidate tile a ray marches the heightfield, so the geometry moves every
//! frame while the BVH never changes. Past the tiles the sea is a plane with
//! filtered wave normals.

use crate::config::MoonMode;

/// The moon's angular radius (anime-sized: about ten times the real one).
/// Degrees. Where it stands and how much is lit is the real moon (sky.rs).
pub const MOON_RADIUS: f32 = 2.6;
/// The main (largest) monitor spans this much of the panorama (degrees).
pub const MAIN_HFOV: f32 = 72.0;
/// The horizon sits this far down the main monitor.
pub const HORIZON: f32 = 0.6;
/// Height of the eye above the mean sea level (world units).
pub const EYE_HEIGHT: f32 = 3.0;
/// Largest |height| the shader's wave sum can reach (sum of the geometric
/// waves' amplitudes, shaders/scene.frag `GEO`), with a margin.
#[allow(dead_code)]
pub const WAVE_BOUND: f32 = 1.0;
/// Tiles reach this far; the geometric waves have faded out by then.
pub const SEA_RADIUS: f32 = 700.0;

/// One tile of sea: its box (xyz + pad, twice), as the shader reads it.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Tile {
    pub lo: [f32; 4],
    pub hi: [f32; 4],
}

/// A group of tiles that the TLAS places as one instance. The sea does not
/// move as a whole, so there is one group, still; the machinery rotates
/// groups about +y (`omega`) for anything that drifts round the eye.
#[allow(dead_code)]
pub struct Ring {
    pub base: u32,
    pub count: u32,
    /// rad/s about +y
    pub omega: f32,
}

#[allow(dead_code)]
pub struct Sea {
    pub tiles: Vec<Tile>,
    pub rings: Vec<Ring>,
}

impl Sea {
    /// Polar tiles: rings whose width grows with distance (each tile about as
    /// deep as it is wide, a few pixels to a few hundred across on screen).
    #[allow(dead_code)]
    pub fn build() -> Sea {
        let mut tiles = Vec::new();
        let mut r0 = 0.0f32;
        let mut r1 = 2.0f32;
        while r0 < SEA_RADIUS {
            let n = if r0 < 1.0 { 8 } else { ((std::f32::consts::TAU * r0 / (r1 - r0)).ceil() as usize).clamp(8, 96) };
            for k in 0..n {
                let a0 = k as f32 / n as f32 * std::f32::consts::TAU;
                let a1 = (k + 1) as f32 / n as f32 * std::f32::consts::TAU;
                // Bounding box of the annular sector: its corners plus any
                // axis direction it spans.
                let mut lo = [f32::MAX; 2];
                let mut hi = [f32::MIN; 2];
                let mut add = |x: f32, z: f32| {
                    lo = [lo[0].min(x), lo[1].min(z)];
                    hi = [hi[0].max(x), hi[1].max(z)];
                };
                for a in [a0, a1] {
                    for r in [r0, r1] {
                        add(r * a.sin(), r * a.cos());
                    }
                }
                for q in 0..4 {
                    let a = q as f32 * std::f32::consts::FRAC_PI_2;
                    if (a0..=a1).contains(&a) || (a0..=a1).contains(&(a + std::f32::consts::TAU)) {
                        add(r1 * a.sin(), r1 * a.cos());
                    }
                }
                tiles.push(Tile {
                    lo: [lo[0], -WAVE_BOUND, lo[1], 0.0],
                    hi: [hi[0], WAVE_BOUND, hi[1], 0.0],
                });
            }
            r0 = r1;
            r1 = (r1 * 1.12).max(r1 + 1.0);
        }
        let count = tiles.len() as u32;
        Sea { tiles, rings: vec![Ring { base: 0, count, omega: 0.0 }] }
    }

    /// Each group's rotation (rad) at time t.
    #[allow(dead_code)]
    pub fn angles(&self, t: f64) -> Vec<f32> {
        self.rings
            .iter()
            .map(|r| ((t * r.omega as f64) % std::f64::consts::TAU) as f32)
            .collect()
    }
}

/// One output as the compositor places it.
#[derive(Clone, Debug)]
pub struct OutputGeom {
    pub name: String,
    /// logical position and size (px)
    pub pos: (i32, i32),
    pub size: (u32, u32),
    /// physical size of the visible area (mm) as it stands on the desk; 0 if unknown
    pub mm: (f32, f32),
    /// nudge on the desk (mm), from the config
    pub offset_mm: (f32, f32),
}

/// The panorama every output is a slice of.
#[derive(Clone, Copy, Debug)]
pub struct Pano {
    pub rad_per_mm: f32,
    /// desk x (mm) that looks straight ahead
    pub yaw0_mm: f32,
    /// desk y (mm) of the horizon
    pub horizon_mm: f32,
    /// desk bounds of all outputs (mm): min x, min y, max x, max y
    pub bounds: [f32; 4],
    /// each output's desk rect (mm, x0 y0 x1 y1), left to right; `n_outs` used
    pub outs: [[f32; 4]; 4],
    pub n_outs: u32,
}

/// Where one output sits on the desk.
#[derive(Clone, Copy, Debug)]
pub struct Slice {
    pub origin_mm: [f32; 2],
    pub mm_per_px: [f32; 2],
}

/// Desk geometry: outputs are laid out left to right in millimetres, so the
/// horizon and the sea line up across monitors of different density.
pub fn layout(outputs: &[OutputGeom]) -> (Pano, Vec<Slice>) {
    let density = |o: &OutputGeom| {
        let (w, h) = (o.size.0.max(1) as f32, o.size.1.max(1) as f32);
        if o.mm.0 > 10.0 && o.mm.1 > 10.0 { [o.mm.0 / w, o.mm.1 / h] } else { [0.25, 0.25] }
    };
    let mut order: Vec<usize> = (0..outputs.len()).collect();
    order.sort_by_key(|&i| (outputs[i].pos.0, outputs[i].pos.1));
    let mut slices = vec![Slice { origin_mm: [0.0; 2], mm_per_px: [0.25; 2] }; outputs.len()];
    let mut placed: Vec<usize> = Vec::new();
    for &i in &order {
        let o = &outputs[i];
        let d = density(o);
        // Continue from the placed output that reaches furthest right while
        // starting left of this one.
        let x = placed
            .iter()
            .filter(|&&j| outputs[j].pos.0 <= o.pos.0)
            .max_by_key(|&&j| outputs[j].pos.0 + outputs[j].size.0 as i32)
            .map(|&j| {
                let p = &outputs[j];
                let end = p.pos.0 + p.size.0 as i32;
                if o.pos.0 >= end {
                    slices[j].origin_mm[0] + p.size.0 as f32 * slices[j].mm_per_px[0] + (o.pos.0 - end) as f32 * d[0]
                } else {
                    slices[j].origin_mm[0] + (o.pos.0 - p.pos.0) as f32 * slices[j].mm_per_px[0]
                }
            })
            .unwrap_or(0.0);
        slices[i] = Slice { origin_mm: [x + o.offset_mm.0, o.pos.1 as f32 * d[1] + o.offset_mm.1], mm_per_px: d };
        placed.push(i);
    }
    let main = (0..outputs.len())
        .max_by_key(|&i| outputs[i].size.0 as u64 * outputs[i].size.1 as u64)
        .unwrap_or(0);
    let (mw, mh) = match outputs.get(main) {
        Some(o) => (o.size.0 as f32 * slices[main].mm_per_px[0], o.size.1 as f32 * slices[main].mm_per_px[1]),
        None => (500.0, 300.0),
    };
    let m = slices.get(main).map(|s| s.origin_mm).unwrap_or([0.0; 2]);
    let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for (o, s) in outputs.iter().zip(&slices) {
        bounds[0] = bounds[0].min(s.origin_mm[0]);
        bounds[1] = bounds[1].min(s.origin_mm[1]);
        bounds[2] = bounds[2].max(s.origin_mm[0] + o.size.0 as f32 * s.mm_per_px[0]);
        bounds[3] = bounds[3].max(s.origin_mm[1] + o.size.1 as f32 * s.mm_per_px[1]);
    }
    let pano = Pano {
        rad_per_mm: MAIN_HFOV.to_radians() / mw,
        yaw0_mm: m[0] + 0.5 * mw,
        horizon_mm: m[1] + HORIZON * mh,
        bounds,
        outs: {
            let mut r = [[0.0; 4]; 4];
            for (k, &i) in order.iter().take(4).enumerate() {
                let (o, s) = (&outputs[i], &slices[i]);
                r[k] = [s.origin_mm[0], s.origin_mm[1], s.origin_mm[0] + o.size.0 as f32 * s.mm_per_px[0], s.origin_mm[1] + o.size.1 as f32 * s.mm_per_px[1]];
            }
            r
        },
        n_outs: order.len().min(4) as u32,
    };
    (pano, slices)
}

/// The real moon at unix time `t` seen from `loc` (lat, lon), placed in the
/// panorama: (direction x right, y up, z ahead, angular radius) and (lit
/// fraction, bright-limb angle, above the horizon 0..1, 0).
pub fn moon(p: &Pano, t: f64, loc: (f64, f64), mode: MoonMode) -> ([f32; 4], [f32; 4]) {
    let m = crate::sky::moon(t, loc.0, loc.1);
    let rad = p.rad_per_mm as f64;
    let radius = (MOON_RADIUS as f64).to_radians();
    let left = (p.bounds[0] - p.yaw0_mm) as f64 * rad;
    let right = (p.bounds[2] - p.yaw0_mm) as f64 * rad;
    let v_top = (p.horizon_mm - p.bounds[1]) as f64 * rad;
    let (mut yaw, mut v) = crate::sky::place(&m, loc.0, left, right, v_top, radius);
    if mode == MoonMode::Always && v < -SUNK * radius {
        (yaw, v) = stand_in(t, loc, left, right, v_top, radius);
    }
    let l = (1.0 + v * v).sqrt();
    let dir = [yaw.sin() / l, v / l, yaw.cos() / l];
    let s = ((v + radius) / (1.3 * radius)).clamp(0.0, 1.0);
    let up = s * s * (3.0 - 2.0 * s);
    (
        [dir[0] as f32, dir[1] as f32, dir[2] as f32, radius as f32],
        [m.lit as f32, m.limb as f32, up as f32, 0.0],
    )
}

/// The night sun's angular radius (degrees): a little smaller than the moon,
/// its rays reach past it.
pub const SUN_RADIUS: f32 = 2.2;

/// The real sun (`sun = true`), placed like the moon: direction and angular
/// radius, and x how far above the horizon it is (0..1). Off, it is put far
/// below the sea, where nothing sees it.
pub fn sun(p: &Pano, t: f64, loc: (f64, f64), on: bool) -> ([f32; 4], [f32; 4]) {
    let radius = (SUN_RADIUS as f64).to_radians();
    let rad = p.rad_per_mm as f64;
    let left = (p.bounds[0] - p.yaw0_mm) as f64 * rad;
    let right = (p.bounds[2] - p.yaw0_mm) as f64 * rad;
    let v_top = (p.horizon_mm - p.bounds[1]) as f64 * rad;
    let s = crate::sky::sun(t, loc.0, loc.1);
    let (yaw, v) = crate::sky::place(&s, loc.0, left, right, v_top, radius);
    let v = if on { v } else { -1.0 };
    let l = (1.0 + v * v).sqrt();
    let k = ((v + radius) / (1.3 * radius)).clamp(0.0, 1.0);
    (
        [(yaw.sin() / l) as f32, (v / l) as f32, (yaw.cos() / l) as f32, radius as f32],
        [(k * k * (3.0 - 2.0 * k)) as f32, 0.0, 0.0, 0.0],
    )
}

/// Below this many radii under the horizon the drawn moon is wholly under
/// the sea, and nothing it lights is lit any more (moonx.z is 0).
const SUNK: f64 = 1.1;

/// `moon = "always"`: where the stand-in moon is while the real one is out
/// of sight. Over the time the real one is sunk it takes its own path: up
/// out of the sea at the left end of the desk, an arc to half the height of
/// the sky, down into the sea at the right end. Both ends are sunk, so the
/// real moon and the stand-in only ever trade places under water.
fn stand_in(t: f64, loc: (f64, f64), left: f64, right: f64, v_top: f64, radius: f64) -> (f64, f64) {
    use std::cell::Cell;
    thread_local! {
        // (lat, lon, altitude limit, start, end): one span lasts hours.
        static SPAN: Cell<Option<[f64; 5]>> = const { Cell::new(None) };
    }
    let v_max = crate::sky::v_max(v_top, radius);
    let sunk_alt = -SUNK * radius / v_max * 70f64.to_radians();
    let (a, b) = SPAN.with(|c| match c.get() {
        Some([la, lo, al, a, b]) if la == loc.0 && lo == loc.1 && al == sunk_alt && a <= t && t <= b => (a, b),
        _ => {
            let (a, b) = crate::sky::below_span(t, loc.0, loc.1, sunk_alt);
            c.set(Some([loc.0, loc.1, sunk_alt, a, b]));
            (a, b)
        }
    });
    let s = ((t - a) / (b - a).max(1.0)).clamp(0.0, 1.0);
    let margin = 1.6 * radius;
    let yaw = (left + margin) + s * ((right - margin) - (left + margin));
    let low = -SUNK * radius;
    let v = low + (0.5 * v_max - low) * (std::f64::consts::PI * s).sin();
    (yaw, v)
}

/// Maximum number of active roses packed for the shader.
pub const MAX_ROSES: usize = 12;
/// Number of petals per rose (17 round the cup + 1 leaf).
pub const PETALS: usize = 18;
/// Vec4s per rose in the Roses SSBO: 10 state + 8 * 18 petals = 154.
pub const ROSE_STRIDE: usize = 10 + 8 * PETALS;

/// One frame's uniforms; layout matches shaders/common.glsl (std140, vec4s).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FrameUniform {
    /// output width, height, 1/width, 1/height
    pub res: [f32; 4],
    /// the scene pass's own resolution (output x scale)
    pub sres: [f32; 4],
    /// x fast time (s, wraps every 1024 s), y dt, z frame number, w intensity
    pub time: [f32; 4],
    /// this output on the desk: origin (mm), mm per output pixel
    pub view: [f32; 4],
    /// rad per mm, desk x straight ahead, desk y of the horizon, eye height
    pub pano: [f32; 4],
    /// desk bounds of all outputs (mm)
    pub canvas: [f32; 4],
    /// moon direction, angular radius
    pub moon: [f32; 4],
    /// x breathing phase (rad), y slow noise time, z hue phase (anchors), w unused
    pub slow: [f32; 4],
    /// x calm (0..1), y snow gain, z form-constant gate, w cycle
    pub knobs: [f32; 4],
    /// linear-light palette
    pub pal: [[f32; 4]; 16],
    /// OKLCh hue (radians) of palette slots 8..15, for the hue drift and snow
    pub hues: [[f32; 4]; 2],
    /// x quality (0 flat, 1 shadows, 2 shadows + occlusion), y debug view, z seed, w n_outs
    pub info: [u32; 4],
    /// every output's desk rect (mm), info.w of them: roses land well inside one
    pub outs: [[f32; 4]; 4],
    /// the real moon: x lit fraction, y bright-limb angle (rad, from right
    /// toward up), z above the horizon (0..1), w unused
    pub moonx: [f32; 4],
    /// music: bass, mids, highs, beat (0..1)
    pub audio: [f32; 4],
    /// window ripples on the sea: desk x, y (mm), age (s), strength (0 = none)
    pub ripples: [[f32; 4]; 4],
    /// the night sun: direction, angular radius
    pub sun: [f32; 4],
    /// x above the horizon (0..1), yzw unused
    pub sunx: [f32; 4],
    // --- Precomputed per-frame constants (eliminates millions of per-pixel trig/pow/div) ---
    /// Geometric waves: (k*dir.x, k*dir.y, -waveOm(k)*T + phase, amp)
    pub geow: [[f32; 4]; 5],
    /// Ripples wave vectors: (k*dir.x, k*dir.y, -waveOm(k)*T + fi*1.9, wl)
    pub rip_k: [[f32; 4]; 14],
    /// Ripples amplitudes: (dir.x*steep, dir.y*steep, 0.5*steep*steep, suffix_var)
    pub rip_a: [[f32; 4]; 14],
    /// Sky rotation matrix rows (xyz) + milkyNormal (w of rows 0..2)
    pub sky_rot: [[f32; 4]; 3],
    /// Moon precomputed: (desk.x, desk.y, pano.x, pano.y)
    pub moon_p: [f32; 4],
    /// Sun precomputed: (desk.x, desk.y, pano.x, pano.y)
    pub sun_p: [f32; 4],
    /// Shooting star: [head.x, head.y, dir.x, dir.y], [len, fade, active, 0]
    pub shoot: [[f32; 4]; 2],
    /// Misc: (cos(3*T*0.004), sin(3*T*0.004), moonLight, sunLight)
    pub misc: [f32; 4],
    /// Precomputed (cos(h), sin(h)) for the 8 accent hues (2 per vec4)
    pub hue_cs: [[f32; 4]; 4],
    /// Active rose count on this output (x), yzw unused
    pub rose_info: [u32; 4],
    /// Active rose pano bounding boxes: (min_x, min_y, max_x, max_y)
    pub rose_bbox: [[f32; 4]; MAX_ROSES],
    /// Active rose sea ring center: (W.x, W.z, landed, slot_j)
    pub rose_ring: [[f32; 4]; MAX_ROSES],
    /// Polar heightfield domain: (yawMin, invYawSpan, logRMin, invLogRSpan)
    pub sea_grid0: [f32; 4],
    /// Screen-space sea visibility domain: (visYawMin, invVisYawSpan, visVTop, invVisVSpan)
    pub sea_grid1: [f32; 4],
}

pub const GEOW: [[f32; 4]; 5] = [
    [23.0, 0.30, 0.20, 0.0],
    [14.0, 0.17, -0.35, 1.7],
    [9.0, 0.11, 0.55, 4.1],
    [5.5, 0.065, -0.10, 2.3],
    [3.4, 0.04, 0.85, 5.2],
];

fn wave_om(k: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let om = (9.8 * k).sqrt() * 0.55;
    (om * 1024.0 / tau).round() * tau / 1024.0
}

fn pcg3d(mut v: [u32; 3]) -> [u32; 3] {
    for x in &mut v {
        *x = x.wrapping_mul(1664525).wrapping_add(1013904223);
    }
    v[0] = v[0].wrapping_add(v[1].wrapping_mul(v[2]));
    v[1] = v[1].wrapping_add(v[2].wrapping_mul(v[0]));
    v[2] = v[2].wrapping_add(v[0].wrapping_mul(v[1]));
    for x in &mut v {
        *x ^= *x >> 16;
    }
    v[0] = v[0].wrapping_add(v[1].wrapping_mul(v[2]));
    v[1] = v[1].wrapping_add(v[2].wrapping_mul(v[0]));
    v[2] = v[2].wrapping_add(v[0].wrapping_mul(v[1]));
    v
}

fn hash33(p: [f32; 3]) -> [f32; 3] {
    let u = pcg3d([p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]);
    let inv = 1.0 / 4294967295.0f32;
    [u[0] as f32 * inv, u[1] as f32 * inv, u[2] as f32 * inv]
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn pano_of_dir(d: [f32; 3]) -> [f32; 2] {
    let xz = (d[0] * d[0] + d[2] * d[2]).sqrt().max(1e-5);
    [d[0].atan2(d[2]), d[1] / xz]
}

fn desk_of_pano(p: [f32; 2], pano: [f32; 4]) -> [f32; 2] {
    [p[0] / pano[0] + pano[1], pano[2] - p[1] / pano[0]]
}

fn pano_of_desk(d: [f32; 2], pano: [f32; 4]) -> [f32; 2] {
    [(d[0] - pano[1]) * pano[0], (pano[2] - d[1]) * pano[0]]
}

fn dir_of(p: [f32; 2]) -> [f32; 3] {
    let v = [p[0].sin(), p[1], p[0].cos()];
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Fills the precomputed fields of `FrameUniform` and returns the packed SSBO
/// data for all active roses visible on this output.
pub fn finalize_frame(f: &mut FrameUniform) -> Vec<[f32; 4]> {
    let tau = std::f32::consts::TAU;
    let t = f.time[0];

    // 1. Geometric waves.
    for (i, w) in GEOW.iter().enumerate() {
        let k = tau / w[0];
        let dir = [-w[2].sin(), -w[2].cos()];
        let ph0 = -wave_om(k) * t + w[3];
        f.geow[i] = [k * dir[0], k * dir[1], ph0, w[1]];
    }

    // 2. Ripples (14 waves) + suffix variance sums.
    let audio_gain = 1.0 + 0.4 * f.audio[1];
    let mut vars = [0.0f32; 14];
    for i in 0..14 {
        let fi = i as f32;
        let wl = 14.0 * 0.74f32.powf(fi);
        let k = tau / wl;
        let th = 0.25 + 1.3 * ((fi * 0.618).fract() - 0.5);
        let dir = [-th.sin(), -th.cos()];
        let steep = 0.09 * (1.0 - 0.4 * (fi * 0.37).fract()) * audio_gain;
        let ph0 = -wave_om(k) * t + fi * 1.9;
        let var_i = 0.5 * steep * steep;
        vars[i] = var_i;
        f.rip_k[i] = [k * dir[0], k * dir[1], ph0, wl];
        f.rip_a[i] = [dir[0] * steep, dir[1] * steep, var_i, 0.0];
    }
    let mut suf = 0.0f32;
    for i in (0..14).rev() {
        suf += vars[i];
        f.rip_a[i][3] = suf;
    }

    // 3. Sky rotation matrix + Milky Way normal.
    let axis = norm3([-0.75, 0.45, 0.48]);
    let th = f.slow[1] * tau * 3.0 / 1024.0;
    let (s, c) = th.sin_cos();
    let omc = 1.0 - c;
    let (ax, ay, az) = (axis[0], axis[1], axis[2]);
    let mn = norm3(cross(dir_of([-0.75, 0.0]), dir_of([0.95, 0.52])));
    f.sky_rot = [
        [c + ax * ax * omc, ax * ay * omc - az * s, ax * az * omc + ay * s, mn[0]],
        [ay * ax * omc + az * s, c + ay * ay * omc, ay * az * omc - ax * s, mn[1]],
        [az * ax * omc - ay * s, az * ay * omc + ax * s, c + az * az * omc, mn[2]],
    ];

    // 4. Moon & sun desk/pano coords + starburst + lights.
    let mp = pano_of_dir([f.moon[0], f.moon[1], f.moon[2]]);
    let md = desk_of_pano(mp, f.pano);
    f.moon_p = [md[0], md[1], mp[0], mp[1]];
    let sp = pano_of_dir([f.sun[0], f.sun[1], f.sun[2]]);
    let sd = desk_of_pano(sp, f.pano);
    f.sun_p = [sd[0], sd[1], sp[0], sp[1]];

    let moon_light = f.moonx[2] * (0.06 + (1.0 - 0.06) * f.moonx[0]);
    let sun_light = f.sunx[0];
    let sb_a = 3.0 * t * 0.004;
    f.misc = [sb_a.cos(), sb_a.sin(), moon_light, sun_light];

    // 5. Shooting star (constant per frame).
    let slot = (t / 16.0).floor();
    let h = hash33([slot, 11.0, f.info[2] as f32]);
    let u = (t - (slot * 16.0 + 2.0 + h[1] * 11.0)) / 0.9;
    if h[0] <= 0.5 && (0.0..=1.6).contains(&u) {
        let side = if h[2] > 0.5 { 1.0 } else { -1.0 };
        let ang = 0.22 + (0.5 - 0.22) * (h[0] * 9.3).fract();
        let dir = [side * ang.cos(), -ang.sin()];
        let start = [-1.3 + 2.3 * h[2], 0.2 + 0.13 * h[1]];
        let mu = u.min(1.0);
        let head = [start[0] + dir[0] * mu * 0.24, start[1] + dir[1] * mu * 0.24];
        let len = 0.13 * (u * 2.0).min(1.0);
        let fade = if u < 1.0 { 1.0 } else { 1.0 - (u - 1.0) / 0.6 };
        f.shoot = [[head[0], head[1], dir[0], dir[1]], [len, fade, 1.0, 0.0]];
    } else {
        f.shoot = [[0.0; 4]; 2];
    }

    // 6. Accent hue unit vectors.
    for k in 0..4 {
        let h0 = f.hues[(2 * k) / 4][(2 * k) % 4];
        let h1 = f.hues[(2 * k + 1) / 4][(2 * k + 1) % 4];
        f.hue_cs[k] = [h0.cos(), h0.sin(), h1.cos(), h1.sin()];
    }

    // 6b. Polar heightfield + screen-space sea visibility domains.
    let p_tl = pano_of_desk([f.view[0], f.view[1]], f.pano);
    let p_br = pano_of_desk(
        [f.view[0] + f.res[0] * f.view[2], f.view[1] + f.res[1] * f.view[3]],
        f.pano,
    );
    let out_min_x = p_tl[0].min(p_br[0]);
    let out_max_x = p_tl[0].max(p_br[0]);
    let out_min_y = p_tl[1].min(p_br[1]);
    let yaw_min = out_min_x - 0.35;
    let yaw_max = out_max_x + 0.35;
    let log_r_min = 1.0f32.ln();
    let log_r_max = SEA_RADIUS.ln();
    f.sea_grid0 = [yaw_min, 1.0 / (yaw_max - yaw_min).max(1e-4), log_r_min, 1.0 / (log_r_max - log_r_min)];

    let opx_s = f.pano[0] * f.view[3] * f.res[1] * f.sres[3];
    let pad = 24.0 * opx_s;
    let vis_yaw_min = out_min_x - pad;
    let vis_yaw_max = out_max_x + pad;
    let vis_v_top = 0.025f32;
    let vis_v_bot = (out_min_y - pad).min(-0.01);
    f.sea_grid1 = [
        vis_yaw_min,
        1.0 / (vis_yaw_max - vis_yaw_min).max(1e-4),
        vis_v_top,
        1.0 / (vis_v_top - vis_v_bot).max(1e-4),
    ];

    // 7. Active roses on CPU (filtered to this output's pano bounds).
    compute_roses(f)
}

fn sea_hg_cpu(x: [f32; 2], geow: &[[f32; 4]; 5]) -> [f32; 3] {
    let d = (x[0] * x[0] + x[1] * x[1]).sqrt();
    let far_fade = 1.0 - smoothstep(0.6 * SEA_RADIUS, 0.95 * SEA_RADIUS, d);
    let mut r = [0.0f32; 3];
    for (i, w) in geow.iter().enumerate() {
        let wl = GEOW[i][0];
        let fade = (1.0 - smoothstep(12.0 * wl, 30.0 * wl, d)) * far_fade;
        let a = w[3] * fade;
        let ph = w[0] * x[0] + w[1] * x[1] + w[2];
        let u = 0.5 + 0.5 * ph.sin();
        let pu = u.powf(0.8);
        r[0] += a * (2.0 * pu * u - 1.0);
        let c = a * 1.8 * pu * ph.cos();
        r[1] += w[0] * c;
        r[2] += w[1] * c;
    }
    r
}

fn mat3_mul(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    // Column-major like GLSL: a[col][row]
    let mut out = [[0.0; 3]; 3];
    for col in 0..3 {
        for row in 0..3 {
            out[col][row] = a[0][row] * b[col][0] + a[1][row] * b[col][1] + a[2][row] * b[col][2];
        }
    }
    out
}

fn rot_x(a: f32) -> [[f32; 3]; 3] {
    let (s, c) = a.sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]
}
fn rot_y(a: f32) -> [[f32; 3]; 3] {
    let (s, c) = a.sin_cos();
    [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]
}
fn rot_z(a: f32) -> [[f32; 3]; 3] {
    let (s, c) = a.sin_cos();
    [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn mat3_transpose(m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    [[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]]
}

fn mat3_vec(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

fn petal_frames(r: [[f32; 3]; 3], open: f32, lv: [f32; 3], out: &mut Vec<[f32; 4]>) {
    const COUNT: [usize; 4] = [5, 5, 4, 3];
    const FIRST: [usize; 5] = [0, 5, 10, 14, 17];
    const PR: [f32; 4] = [0.5, 0.42, 0.34, 0.26];
    const CD: [f32; 4] = [0.36, 0.26, 0.16, 0.07];
    const BY: [f32; 4] = [0.0, 0.07, 0.14, 0.2];
    const LEAN: [f32; 4] = [1.2, 0.85, 0.52, 0.25];
    let tau = std::f32::consts::TAU;
    let rt = mat3_transpose(r);
    let dl = mat3_vec(rt, [0.0, 0.0, -1.0]);
    let ez = [-dl[0], -dl[1], -dl[2]];
    let ex = mat3_vec(rt, [1.0, 0.0, 0.0]);
    let ey = mat3_vec(rt, [0.0, 1.0, 0.0]);
    let ll = mat3_vec(rt, lv);

    for n in 0..PETALS {
        let i = if n < 5 { 0 } else if n < 10 { 1 } else if n < 14 { 2 } else if n < 17 { 3 } else { 4 };
        let j = n - FIRST[i];
        let (c, tng, u, a, b) = if i < 4 {
            let phi = (j as f32 + 0.5 * i as f32) * tau / COUNT[i] as f32 + 0.37 * i as f32;
            let radial = [phi.cos(), 0.0, phi.sin()];
            let tng = [-phi.sin(), 0.0, phi.cos()];
            let lean = LEAN[i] * (0.2 + 0.8 * open);
            let u = [radial[0] * lean.sin(), lean.cos(), radial[2] * lean.sin()];
            let pr = PR[i] * (0.6 + 0.4 * open);
            let cd = CD[i] * (0.35 + 0.65 * open);
            let c = [radial[0] * cd + u[0] * pr * 0.85, BY[i] + u[1] * pr * 0.85, radial[2] * cd + u[2] * pr * 0.85];
            (c, tng, u, pr * 1.05, pr)
        } else {
            let tng = norm3([0.3, 0.0, 1.0]);
            let u = norm3([0.8, 0.5, -0.24]);
            let c = [0.05 + u[0] * 0.32, -0.75 + u[1] * 0.32, 0.04 + u[2] * 0.32];
            (c, tng, u, 0.13, 0.34)
        };
        let np = cross(tng, u);
        let dn = dot3(dl, np);
        if dn.abs() < 1e-4 {
            out.extend_from_slice(&[[0.0; 4]; 4]);
            continue;
        }
        let tv = [
            (dot3(c, np) - 4.0 * dot3(ez, np)) / dn,
            -dot3(ex, np) / dn,
            -dot3(ey, np) / dn,
        ];
        let dtng = dot3(dl, tng);
        let du = dot3(dl, u);
        let sv = [
            4.0 * dot3(ez, tng) - dot3(c, tng) + tv[0] * dtng,
            dot3(ex, tng) + tv[1] * dtng,
            dot3(ey, tng) + tv[2] * dtng,
        ];
        let wv = [
            4.0 * dot3(ez, u) - dot3(c, u) + tv[0] * du,
            dot3(ex, u) + tv[1] * du,
            dot3(ey, u) + tv[2] * du,
        ];
        let ex_np = dot3(ex, np) / dn;
        let ey_np = dot3(ey, np) / dn;
        let px = [ex[0] - dl[0] * ex_np, ex[1] - dl[1] * ex_np, ex[2] - dl[2] * ex_np];
        let py = [ey[0] - dl[0] * ey_np, ey[1] - dl[1] * ey_np, ey[2] - dl[2] * ey_np];
        let nf = if dn < 0.0 { np } else { [-np[0], -np[1], -np[2]] };
        out.push([tv[0], tv[1], tv[2], a]);
        out.push([sv[0], sv[1], sv[2], b]);
        out.push([wv[0], wv[1], wv[2], dot3(nf, ll)]);
        out.push([dot3(px, tng), dot3(px, u), dot3(py, tng), dot3(py, u)]);
    }
}

fn compute_roses(f: &mut FrameUniform) -> Vec<[f32; 4]> {
    const ROSE_SLOT: f32 = 10.24;
    const ROSE_LIFE: f32 = 110.0;
    const ROSE_LAND: f32 = 23.0;
    const ROSE_SCALE: f32 = 0.55;
    let tau = std::f32::consts::TAU;
    let pi = std::f32::consts::PI;
    let t = f.time[0];
    let opx = f.pano[0] * f.view[3];
    let slack = 10.0 * f.pano[0] + 2.0 * opx;

    // This output's pano bounds (for culling roses that live on other monitors).
    let p_tl = pano_of_desk([f.view[0], f.view[1]], f.pano);
    let p_br = pano_of_desk(
        [f.view[0] + f.res[0] * f.view[2], f.view[1] + f.res[1] * f.view[3]],
        f.pano,
    );
    let out_min_x = p_tl[0].min(p_br[0]);
    let out_max_x = p_tl[0].max(p_br[0]);
    let out_min_y = p_tl[1].min(p_br[1]);
    let out_max_y = p_tl[1].max(p_br[1]);

    let ml = f.misc[2];
    let sl = f.misc[3];
    let sun_blend = smoothstep(0.35, 0.65, sl / (sl + ml).max(1e-4));
    let light_pano = [
        f.moon_p[2] + (f.sun_p[2] - f.moon_p[2]) * sun_blend,
        f.moon_p[3] + (f.sun_p[3] - f.moon_p[3]) * sun_blend,
    ];

    let mut buf = Vec::with_capacity(MAX_ROSES * ROSE_STRIDE);
    let mut count = 0usize;
    f.rose_bbox = [[0.0; 4]; MAX_ROSES];
    f.rose_ring = [[0.0; 4]; MAX_ROSES];

    let n_outs = f.info[3].max(1) as usize;
    let mut total_w = 0.0f32;
    for i in 0..n_outs {
        let w = f.outs[i][2] - f.outs[i][0];
        total_w += w * (1.0 - if i > 0 { 0.18 } else { 0.06 } - if i + 1 < n_outs { 0.18 } else { 0.06 });
    }

    for j in 0..MAX_ROSES {
        let k = (t / ROSE_SLOT).floor() - j as f32;
        let slot = k.rem_euclid(100.0);
        let cycle = f.knobs[3] + (k / 100.0).floor();
        let h = hash33([slot, cycle, 41.0 + f.info[2] as f32]);
        if h[0] > 0.9 {
            continue;
        }
        let h2 = hash33([h[0] * 91.7 + 3.0, h[1] * 91.7 + 3.0, h[2] * 91.7 + 3.0]);
        let age = t - (k * ROSE_SLOT + h[1] * 8.0);
        if age < 0.0 || age > ROSE_LIFE {
            continue;
        }
        let mut pick = (slot * 0.6180339887 + hash33([cycle, 7.0, f.info[2] as f32])[0]).fract() * total_w;
        let mut o = f.outs[0];
        let (mut x0, mut x1) = (0.0f32, 1.0f32);
        for i in 0..n_outs {
            let oi = f.outs[i];
            let w = oi[2] - oi[0];
            let a = oi[0] + w * if i > 0 { 0.18 } else { 0.06 };
            let b = oi[2] - w * if i + 1 < n_outs { 0.18 } else { 0.06 };
            o = oi;
            x0 = a;
            x1 = b;
            if pick <= b - a {
                break;
            }
            pick -= b - a;
        }
        let sz = [o[2] - o[0], o[3] - o[1]];
        let hz = f.pano[2];
        let y_near = (o[3] - 0.04 * sz[1]).min(hz + f.pano[3] / 16.0 / f.pano[0]);
        let y_far = (hz + f.pano[3] / 55.0 / f.pano[0]).min(y_near);
        let land = [x0 + pick.clamp(0.0, x1 - x0), y_far + (y_near - y_far) * h2[0]];
        let pl = pano_of_desk(land, f.pano);
        let d_dist = f.pano[3] / (-pl[1]).max(1e-3);
        let w0 = [d_dist * pl[0].sin(), d_dist * pl[0].cos()];
        let mut sky = [
            (land[0] + (h2[2] - 0.5) * 0.3 * sz[0]).clamp(x0, x1),
            (o[1] + 0.15 * sz[1]) + ((hz - 0.1 * sz[1]).min(o[3] - 0.25 * sz[1]) - (o[1] + 0.15 * sz[1])) * h[1],
        ];
        let md = [f.moon_p[0], f.moon_p[1]];
        let mr = f.moon[3] / f.pano[0];
        let dist2 = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        if dist2(sky, md) < 2.5 * mr {
            let side = if sky[0] < md[0] { -1.0 } else { 1.0 };
            sky[0] = (md[0] + side * 2.5 * mr).clamp(x0, x1);
            if dist2(sky, md) < 2.5 * mr {
                sky[1] = (o[1] + 0.1 * sz[1]).max(md[1] - 2.5 * mr);
            }
        }
        if sl > 0.0 {
            let sd = [f.sun_p[0], f.sun_p[1]];
            let sr = 3.0 * f.sun[3] / f.pano[0];
            if dist2(sky, sd) < sr {
                let side = if sky[0] < sd[0] { -1.0 } else { 1.0 };
                sky[0] = (sd[0] + side * sr).clamp(x0, x1);
                if dist2(sky, sd) < sr {
                    sky[1] = (o[1] + 0.1 * sz[1]).max(sd[1] - sr);
                }
            }
        }
        let sky_p = pano_of_desk(sky, f.pano);

        let sway = ((age - ROSE_LAND).max(0.0) * 0.12).sin() * 0.4 / d_dist;
        let w = [w0[0] + w0[1] * sway, w0[1] - w0[0] * sway];
        let hg = sea_hg_cpu(w, &f.geow);
        let sink = smoothstep(ROSE_LIFE - 14.0, ROSE_LIFE, age);
        let w_pos = [w[0], hg[0] - 0.06 - 0.7 * sink, w[1]];
        let ro = [0.0, f.pano[3], 0.0];
        let rel = [w_pos[0] - ro[0], w_pos[1] - ro[1], w_pos[2] - ro[2]];
        let dist = dot3(rel, rel).sqrt();
        let pw = pano_of_dir([rel[0] / dist, rel[1] / dist, rel[2] / dist]);

        let u = ((age - 7.0) / (ROSE_LAND - 7.0)).clamp(0.0, 1.0);
        let ux = u * u * (3.0 - 2.0 * u);
        let uy = u.powf(1.5);
        let at = [
            sky_p[0] + (pw[0] - sky_p[0]) * ux + 0.035 * (u * tau * 1.3 + h[2] * 6.0).sin() * (pi * u).sin(),
            sky_p[1] + (pw[1] - sky_p[1]) * uy,
        ];
        let open = smoothstep(3.0, 7.0, age);
        let size = (0.016 + (ROSE_SCALE / dist - 0.016) * ux) * (0.3 + 0.7 * open);
        let landed = smoothstep(ROSE_LAND - 0.2, ROSE_LAND + 0.2, age);
        let alpha = 1.0 - smoothstep(ROSE_LIFE - 8.0, ROSE_LIFE, age);

        // Compute conservative pano bounding box covering body + star + rings.
        let mut bx0 = f32::MAX;
        let mut by0 = f32::MAX;
        let mut bx1 = f32::MIN;
        let mut by1 = f32::MIN;
        if open > 0.0 {
            let r = (if landed >= 1.0 { 1.8 } else { 2.7 }) * size + slack;
            bx0 = bx0.min(at[0] - r);
            bx1 = bx1.max(at[0] + r);
            by0 = by0.min(at[1] - r);
            by1 = by1.max(at[1] + r);
        }
        if age < 6.5 {
            let r = 60.0 * opx + slack;
            bx0 = bx0.min(sky_p[0] - r);
            bx1 = bx1.max(sky_p[0] + r);
            by0 = by0.min(sky_p[1] - r);
            by1 = by1.max(sky_p[1] + r);
        }
        if landed > 0.0 {
            // World ring radius 2.2 projected tightly into pano space:
            // horizontally ~ 2.2 / (dist - 2.2), vertically foreshortened on the sea plane!
            let r_near = (dist - 2.2).max(2.0);
            let r_far = dist + 2.2;
            let ang_x = (2.2 / r_near) + slack;
            let v_bot = (-f.pano[3] - 0.7) / r_near - slack;
            let v_top = (-f.pano[3] + 0.7) / r_far + slack;
            bx0 = bx0.min(pw[0] - ang_x);
            bx1 = bx1.max(pw[0] + ang_x);
            by0 = by0.min(v_bot);
            by1 = by1.max(v_top);
        }
        if bx1 < out_min_x || bx0 > out_max_x || by1 < out_min_y || by0 > out_max_y {
            continue;
        }

        let spin_a = h[1] * tau + age * 0.5;
        let pitch_a = 0.5 + 0.45 * (age * 0.7 + h[2] * 5.0).sin();
        let roll_a = 0.45 * (age * 0.9 + h[0] * 7.0).sin();
        let wl = (w[0] * w[0] + w[1] * w[1]).sqrt().max(1e-6);
        let fwd = [w[0] / wl, w[1] / wl];
        let right = [fwd[1], -fwd[0]];
        let spin_w = h[1] * tau + 0.03 * age;
        let pitch_w = 0.42 - 1.6 * (hg[1] * fwd[0] + hg[2] * fwd[1]).atan();
        let roll_w = -1.6 * (hg[1] * right[0] + hg[2] * right[1]).atan();
        let spin = spin_a + (spin_w - spin_a) * landed;
        let pitch = pitch_a + (pitch_w - pitch_a) * landed;
        let roll = roll_a + (roll_w - roll_a) * landed;
        let r_mat = mat3_mul(mat3_mul(rot_x(pitch), rot_z(roll)), rot_y(spin));
        let rm_mat = mat3_mul(mat3_mul(rot_x(-pitch), rot_z(roll)), rot_y(spin));

        let dy = light_pano[0] - at[0];
        let lv = norm3([dy.sin(), 0.3 + (light_pano[1] - at[1]), -dy.cos()]);

        f.rose_bbox[count] = [bx0, by0, bx1, by1];
        f.rose_ring[count] = [w_pos[0], w_pos[2], landed, j as f32];
        // Pack 10 state vec4s (exact same layout as roseTexel).
        buf.push([1.0, age, sky_p[0], sky_p[1]]);
        buf.push([at[0], at[1], size, open]);
        buf.push([alpha, landed, dist, w_pos[0]]);
        buf.push([w_pos[1], w_pos[2], w0[0], w0[1]]);
        buf.push([r_mat[0][0], r_mat[0][1], r_mat[0][2], lv[0]]);
        buf.push([r_mat[1][0], r_mat[1][1], r_mat[1][2], lv[1]]);
        buf.push([r_mat[2][0], r_mat[2][1], r_mat[2][2], lv[2]]);
        buf.push([rm_mat[0][0], rm_mat[0][1], rm_mat[0][2], 0.0]);
        buf.push([rm_mat[1][0], rm_mat[1][1], rm_mat[1][2], 0.0]);
        buf.push([rm_mat[2][0], rm_mat[2][1], rm_mat[2][2], 0.0]);
        petal_frames(r_mat, open, lv, &mut buf);
        petal_frames(rm_mat, open, lv, &mut buf);
        count += 1;
    }
    f.rose_info = [count as u32, 0, 0, 0];
    if buf.is_empty() {
        buf.push([0.0; 4]);
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desk() -> Vec<OutputGeom> {
        let o = |name: &str, x, w, h, mw, mh| OutputGeom {
            name: name.into(),
            pos: (x, 0),
            size: (w, h),
            mm: (mw, mh),
            offset_mm: (0.0, 0.0),
        };
        vec![
            o("DP-3", 0, 1920, 1080, 543.0, 302.0),
            o("DP-2", 1920, 3440, 1440, 800.0, 335.0),
            o("HDMI-A-2", 5360, 1080, 1920, 302.0, 543.0),
        ]
    }

    #[test]
    fn monitors_touch_on_the_desk() {
        let outs = desk();
        let (pano, s) = layout(&outs);
        assert!((s[1].origin_mm[0] - 543.0).abs() < 0.5);
        assert!((s[2].origin_mm[0] - 1343.0).abs() < 0.5);
        // Straight ahead is the middle of the ultrawide.
        assert!((pano.yaw0_mm - 943.0).abs() < 0.5);
        assert!((pano.bounds[2] - 1645.0).abs() < 0.5);
    }

    #[test]
    fn always_a_moon_and_it_never_jumps_in_sight() {
        let (pano, _) = layout(&desk());
        let loc = (55.7, 12.6);
        // 2026-12-14 06:44 UTC: the real moon is well down.
        let t = 1797230640.0;
        let (real, _) = moon(&pano, t, loc, MoonMode::Real);
        let (always, x) = moon(&pano, t, loc, MoonMode::Always);
        assert!(real[1] < 0.0, "the real moon is down");
        assert!(always[1] > 0.0 && x[2] > 0.99, "a moon is up: {always:?} {x:?}");
        // Over a day, in steps of a minute: wherever the drawn moon moves by
        // more than a real minute's worth, it is under the sea on both sides.
        let mut last = moon(&pano, t - 43200.0, loc, MoonMode::Always);
        for k in 1..1440 {
            let now = moon(&pano, t - 43200.0 + k as f64 * 60.0, loc, MoonMode::Always);
            let step = (0..3).map(|i| (now.0[i] - last.0[i]).abs()).fold(0.0, f32::max);
            if step > 0.01 {
                assert!(last.1[2] == 0.0 && now.1[2] == 0.0, "a jump in sight at minute {k}: {step}");
            }
            last = now;
        }
    }

    #[test]
    fn the_sea_is_tiled_without_gaps() {
        let s = Sea::build();
        assert!(s.tiles.len() > 1000 && s.tiles.len() < 10_000, "{}", s.tiles.len());
        // Points on a spiral out to the radius each fall in some tile.
        for i in 0..2000 {
            let r = SEA_RADIUS * 0.999 * (i as f32 / 2000.0);
            let a = i as f32 * 2.399;
            let (x, z) = (r * a.sin(), r * a.cos());
            assert!(
                s.tiles.iter().any(|t| t.lo[0] <= x && x <= t.hi[0] && t.lo[2] <= z && z <= t.hi[2]),
                "({x}, {z}) is in no tile"
            );
        }
    }
}
