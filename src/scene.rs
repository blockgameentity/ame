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
pub struct Ring {
    pub base: u32,
    pub count: u32,
    /// rad/s about +y
    pub omega: f32,
}

pub struct Sea {
    pub tiles: Vec<Tile>,
    pub rings: Vec<Ring>,
}

impl Sea {
    /// Polar tiles: rings whose width grows with distance (each tile about as
    /// deep as it is wide, a few pixels to a few hundred across on screen).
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
    /// x calm (0..1), y snow gain, z form-constant gate, w (unused)
    pub knobs: [f32; 4],
    /// linear-light palette
    pub pal: [[f32; 4]; 16],
    /// OKLCh hue (radians) of palette slots 8..15, for the hue drift and snow
    pub hues: [[f32; 4]; 2],
    /// x quality (0 flat, 1 shadows, 2 shadows + occlusion), y debug view, z seed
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
