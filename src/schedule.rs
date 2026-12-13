//! Everything that changes slowly over time, as pure functions of t (seconds,
//! f64), so a frame at any t can be rendered on its own (`ame render --t`).

use std::f64::consts::TAU;

/// Episodes: in each slot of this many seconds, one may build up. 1080 s puts
/// them 15-20 minutes apart (only most slots get one, at a random offset).
pub const EPISODE_SLOT: f64 = 1080.0;
const EPISODE_CHANCE: f64 = 0.85;
const RISE: f64 = 90.0;
const FALL: f64 = 180.0;

fn hash(k: u64, salt: u64) -> f64 {
    let mut z = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt.wrapping_mul(0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Episode envelope E(t) in [0, ~0.65]: a slow build, a hold, a long ebb.
pub fn episode(t: f64, seed: u64) -> f64 {
    let slot = (t / EPISODE_SLOT).floor();
    // The previous slot's episode can still be ebbing.
    [slot - 1.0, slot]
        .into_iter()
        .filter(|s| *s >= 0.0)
        .map(|s| {
            let k = s as u64;
            if hash(k, seed) > EPISODE_CHANCE {
                return 0.0;
            }
            let hold = 60.0 + 90.0 * hash(k, seed + 1);
            let span = RISE + hold + FALL;
            let start = s * EPISODE_SLOT + (EPISODE_SLOT - span) * hash(k, seed + 2);
            let peak = 0.45 + 0.2 * hash(k, seed + 3);
            let u = t - start;
            let e = if u < 0.0 {
                0.0
            } else if u < RISE {
                smooth(u / RISE)
            } else if u < RISE + hold {
                1.0
            } else {
                1.0 - smooth((u - RISE - hold) / FALL)
            };
            e * peak
        })
        .fold(0.0, f64::max)
}

/// Global intensity I in [0.12, 1]: a slow wander plus episodes.
pub fn intensity(t: f64, seed: u64) -> f64 {
    let base = 0.32 + 0.1 * (TAU * t / 1380.0 + 0.7).sin() + 0.06 * (TAU * t / 437.0 + 2.1).sin();
    (base + episode(t, seed)).clamp(0.12, 1.0)
}

/// Phases that would lose precision as f32 seconds, folded on the CPU.
/// The virtual eye's gaze offset on the desk (mm): it rests, then jumps
/// (a saccade, 60 ms) every 1.5-4.5 s to somewhere within a few cm, further
/// at higher intensity. Afterimages stay where they were on the retina, so
/// at each jump the trails slide across the picture (palinopsia).
pub fn gaze_mm(t: f64, seed: u64) -> [f64; 2] {
    const SLOT: f64 = 3.0;
    const MOVE: f64 = 0.06;
    let target = |k: i64| -> [f64; 2] {
        let k = k as u64;
        let i = intensity(k as f64 * SLOT, seed);
        let r = (6.0 + 34.0 * i) * hash(k, seed + 11).sqrt();
        let a = TAU * hash(k, seed + 12);
        [r * a.cos(), 0.45 * r * a.sin()]
    };
    let slot = (t / SLOT).floor();
    let k = slot as i64;
    // Each slot's jump happens at a hashed moment in it.
    let at = slot * SLOT + SLOT * hash(k as u64, seed + 13);
    let (from, to, u) = if t < at { (target(k - 2), target(k - 1), 1.0) } else { (target(k - 1), target(k), (t - at) / MOVE) };
    let s = smooth(u);
    // Fixational drift on top.
    let d = [0.8 * (t * 0.9).sin(), 0.6 * (t * 1.3 + 1.0).sin()];
    [from[0] + (to[0] - from[0]) * s + d[0], from[1] + (to[1] - from[1]) * s + d[1]]
}

pub struct Slow {
    pub breath: f32,
    pub drift: f32,
    pub hue: f32,
}

pub fn slow(t: f64) -> Slow {
    Slow {
        // Walls "inhale" every 7.5 s.
        breath: ((t / 7.5).fract() * TAU) as f32,
        // Noise time for the drifting warp and crawling textures.
        drift: ((t * 0.045) % 1024.0) as f32,
        // Hue drift: one palette anchor per 150 s, over 10 anchors.
        hue: ((t / 150.0) % 10.0) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intensity_stays_in_range_and_moves_slowly() {
        let mut prev = intensity(0.0, 1);
        let mut episodes = 0;
        let mut was_high = false;
        for i in 1..(4 * 3600) {
            let t = i as f64;
            let v = intensity(t, 1);
            assert!((0.12..=1.0).contains(&v));
            // Never faster than 1/60 per second upward.
            assert!(v - prev <= 1.0 / 60.0, "t={t} jump {}", v - prev);
            let high = episode(t, 1) > 0.3;
            if high && !was_high {
                episodes += 1;
            }
            was_high = high;
            prev = v;
        }
        // About every 15-20 minutes over 4 hours.
        assert!((9..=16).contains(&episodes), "{episodes} episodes in 4 h");
    }
}
