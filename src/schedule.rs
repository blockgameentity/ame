//! Everything that changes slowly over time, as pure functions of t (seconds,
//! f64), so a frame at any t can be rendered on its own (`ame render --t`).

use std::f64::consts::TAU;

/// Global intensity I: HPPD type 2 is persistent, with no episodes or
/// flashbacks, so the effects hold steady, with only a faint slow wander so
/// the picture is never quite static.
pub const BASE_INTENSITY: f64 = 0.5;

pub fn intensity(t: f64) -> f64 {
    BASE_INTENSITY + 0.03 * (TAU * t / 1380.0 + 0.7).sin() + 0.02 * (TAU * t / 437.0 + 2.1).sin()
}

/// Phases that would lose precision as f32 seconds, folded on the CPU.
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
    fn intensity_holds_steady() {
        // Type 2: no episodes, only a faint wander.
        for i in 0..(4 * 3600) {
            let v = intensity(i as f64);
            assert!((v - BASE_INTENSITY).abs() <= 0.05, "t={i} {v}");
        }
    }
}
