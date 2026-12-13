//! The world: a night sea under a big moon, with a bank of cumulus floating
//! over the water toward the horizon. One panorama spans every monitor
//! (`layout`).
//!
//! Clouds are spheres ("puffs") in cauliflower clumps. They live in rings
//! around the eye; each ring is one bottom-level acceleration structure and
//! one instance that turns slowly about the vertical axis, nearer rings
//! faster. Seen from the centre that is the clouds drifting rightward with
//! parallax, with no seam and no repeat for half an hour or more.

/// The moon: azimuth right of the main monitor's centre, elevation, angular
/// radius (anime-sized: about ten times the real one). Degrees.
pub const MOON: [f32; 3] = [12.0, 10.0, 2.6];
/// The main (largest) monitor spans this much of the panorama (degrees).
pub const MAIN_HFOV: f32 = 72.0;
/// The horizon sits this far down the main monitor.
pub const HORIZON: f32 = 0.6;
/// Height of the eye above the sea (world units).
pub const EYE_HEIGHT: f32 = 3.0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Puff {
    /// centre xyz (ring space), radius
    pub c: [f32; 4],
}

pub struct Ring {
    /// first puff and count in `Clouds::puffs`
    pub base: u32,
    pub count: u32,
    /// rad/s about +y; positive drifts to the right
    pub omega: f32,
}

pub struct Clouds {
    pub puffs: Vec<Puff>,
    pub rings: Vec<Ring>,
}

/// One ring of cloud over the sea.
struct RingSpec {
    /// inner, outer radius
    r: (f32, f32),
    /// clump base radius (each clump varies 0.7-1.3x)
    size: f32,
    /// height of the clump centres above the sea
    alt: f32,
    /// fraction of the ring covered (1 = packed)
    cover: f32,
    /// towering cumulus, evenly spread round the ring
    towers: u32,
    /// generations of cauliflower puffs (sub-pixel detail far out is left out)
    depth: u32,
}

/// A few loose clouds nearer, a broken bank in the middle distance, a packed
/// low bank on the horizon that the sea mirrors.
const RINGS: [RingSpec; 5] = [
    RingSpec { r: (70.0, 140.0), size: 3.2, alt: 9.0, cover: 0.05, towers: 0, depth: 2 },
    RingSpec { r: (140.0, 260.0), size: 5.0, alt: 11.0, cover: 0.12, towers: 0, depth: 2 },
    RingSpec { r: (260.0, 480.0), size: 7.5, alt: 12.0, cover: 0.3, towers: 2, depth: 2 },
    RingSpec { r: (480.0, 850.0), size: 10.0, alt: 9.0, cover: 0.55, towers: 0, depth: 1 },
    RingSpec { r: (850.0, 1500.0), size: 15.0, alt: 6.0, cover: 0.8, towers: 0, depth: 1 },
];

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
}

impl Clouds {
    pub fn build(seed: u64) -> Clouds {
        let mut rng = Rng::new(seed);
        let mut puffs = Vec::new();
        let mut rings = Vec::new();
        for spec in &RINGS {
            let (r0, r1) = spec.r;
            let base = puffs.len() as u32;
            let mid = 0.5 * (r0 + r1);
            let spacing = 2.3 * spec.size;
            let area = std::f32::consts::PI * (r1 * r1 - r0 * r0);
            let n = (spec.cover * area / (spacing * spacing)) as usize;
            for _ in 0..n {
                let phi = rng.range(0.0, std::f32::consts::TAU);
                // Uniform over the annulus.
                let rho = rng.range(r0 * r0, r1 * r1).sqrt();
                let r = spec.size * rng.range(0.7, 1.3);
                let alt = spec.alt * rng.range(0.7, 1.6);
                clump(&mut rng, &mut puffs, phi, rho, alt, r, spec.depth);
            }
            for k in 0..spec.towers {
                let towers = spec.towers;
                let phi = (k as f32 + rng.range(-0.2, 0.2)) * std::f32::consts::TAU / towers as f32;
                let rho = rng.range(r0 + 0.2 * (r1 - r0), r1 - 0.2 * (r1 - r0));
                cumulonimbus(&mut rng, &mut puffs, phi, rho, spec.alt);
            }
            let count = puffs.len() as u32 - base;
            // Angular drift: nearer rings faster (parallax); about 0.2 deg/s
            // for the nearest, a few degrees a minute far out.
            let omega = 0.0035 * (12.0 / mid).sqrt();
            rings.push(Ring { base, count, omega });
        }
        Clouds { puffs, rings }
    }

    /// Each ring's rotation (rad) at time t.
    pub fn angles(&self, t: f64) -> Vec<f32> {
        self.rings
            .iter()
            .enumerate()
            .map(|(k, r)| ((t * r.omega as f64 + k as f64 * 1.7) % std::f64::consts::TAU) as f32)
            .collect()
    }
}

/// One cumulus: a wide base of three puffs with cauliflower children on top.
fn clump(rng: &mut Rng, out: &mut Vec<Puff>, phi: f32, rho: f32, alt: f32, r: f32, depth: u32) {
    let (s, c) = phi.sin_cos();
    let centre = [rho * s, alt, rho * c];
    // Along the ring, so clumps are wide as seen from the eye.
    let tan = [c, 0.0, -s];
    let mut tops = Vec::new();
    for i in -1i32..=1 {
        let rr = r * if i == 0 { 1.0 } else { rng.range(0.7, 0.85) };
        let off = i as f32 * r * rng.range(0.8, 1.0);
        let p = [
            centre[0] + tan[0] * off + rng.range(-0.2, 0.2) * r,
            centre[1] - (r - rr) * 0.5,
            centre[2] + tan[2] * off + rng.range(-0.2, 0.2) * r,
        ];
        out.push(Puff { c: [p[0], p[1], p[2], rr] });
        tops.push((p, rr));
    }
    for (p, rr) in tops {
        children(rng, out, p, rr, depth);
    }
}

/// A towering cumulus far out: a broad base, then floors of two or three
/// puffs that climb, lean and narrow a little, under a cauliflower crown.
/// Modest: a landmark on the horizon, not a wall.
fn cumulonimbus(rng: &mut Rng, out: &mut Vec<Puff>, phi: f32, rho: f32, alt: f32) {
    let (s, c) = phi.sin_cos();
    let tan = [c, 0.0, -s];
    let base = rng.range(7.0, 9.0);
    let at = |off: f32, y: f32, depth: f32| [rho * s + tan[0] * off - s * depth, y, rho * c + tan[2] * off - c * depth];
    let mut parts = Vec::new();
    for i in -2i32..=2 {
        parts.push((at(i as f32 * base * 0.75, alt, rng.range(-0.3, 0.3) * base), base * rng.range(0.75, 1.0)));
    }
    let floors = 3 + (rng.f() * 2.0) as usize;
    let (mut y, mut r, mut x) = (alt, base * 0.9, 0.0);
    let lean = rng.range(-0.2, 0.2);
    for _ in 0..floors {
        y += r * 0.75;
        r *= rng.range(0.8, 0.9);
        x += (lean + rng.range(-0.2, 0.2)) * r;
        let n = 2 + (rng.f() * 2.0) as usize;
        for j in 0..n {
            let off = x + (j as f32 - (n - 1) as f32 * 0.5) * r * 0.7 + rng.range(-0.15, 0.15) * r;
            parts.push((at(off, y + rng.range(-0.15, 0.15) * r, rng.range(-0.3, 0.3) * r), r * rng.range(0.75, 1.0)));
        }
    }
    // Crown: a few swelling heads around the top.
    for j in -1i32..=1 {
        parts.push((at(x + j as f32 * r * 0.8, y + r * rng.range(0.4, 0.8), 0.0), r * rng.range(0.7, 0.9)));
    }
    for (p, rr) in parts {
        out.push(Puff { c: [p[0], p[1], p[2], rr] });
        children(rng, out, p, rr, 2);
    }
}

fn children(rng: &mut Rng, out: &mut Vec<Puff>, p: [f32; 3], r: f32, depth: u32) {
    if depth == 0 {
        return;
    }
    let n = 2 + (rng.f() * 3.0) as usize;
    for _ in 0..n {
        let az = rng.range(0.0, std::f32::consts::TAU);
        let el = rng.range(0.35, 1.25);
        let d = [el.cos() * az.cos(), el.sin(), el.cos() * az.sin()];
        let cr = r * rng.range(0.42, 0.6);
        let q = [p[0] + d[0] * r * 0.72, p[1] + d[1] * r * 0.72, p[2] + d[2] * r * 0.72];
        out.push(Puff { c: [q[0], q[1], q[2], cr] });
        children(rng, out, q, cr, depth - 1);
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
}

/// Where one output sits on the desk.
#[derive(Clone, Copy, Debug)]
pub struct Slice {
    pub origin_mm: [f32; 2],
    pub mm_per_px: [f32; 2],
}

/// Desk geometry: outputs are laid out left to right in millimetres, so the
/// horizon and the clouds line up across monitors of different density.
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
    };
    (pano, slices)
}

/// The moon's direction (x right, y up, z ahead) and angular radius (rad).
pub fn moon() -> [f32; 4] {
    let (a, e) = (MOON[0].to_radians(), MOON[1].to_radians());
    [a.sin() * e.cos(), e.sin(), a.cos() * e.cos(), MOON[2].to_radians()]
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
    /// x breathing phase (rad), y slow noise time, z hue phase (anchors), w episode envelope
    pub slow: [f32; 4],
    /// x calm (0..1), y snow gain, z form-constant gate, w (unused)
    pub knobs: [f32; 4],
    /// gaze (uv) now and one frame ago, for afterimages
    pub gaze: [f32; 4],
    /// linear-light palette
    pub pal: [[f32; 4]; 16],
    /// OKLCh hue (radians) of palette slots 8..15, for the hue drift and snow
    pub hues: [[f32; 4]; 2],
    /// x quality (0 flat, 1 shadows, 2 shadows + occlusion), y debug view, z seed
    pub info: [u32; 4],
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
    fn clouds_fit_the_budget() {
        let c = Clouds::build(1);
        assert_eq!(c.rings.len(), RINGS.len());
        assert!(c.puffs.len() > 20_000 && c.puffs.len() < 200_000, "{}", c.puffs.len());
        assert!(c.puffs.iter().all(|p| p.c[3] > 0.0));
    }
}
