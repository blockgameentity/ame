//! Music: what the default output is playing, captured from its monitor
//! through PipeWire (`pw-record`, 16 kHz mono f32 on stdout as a Sun AU
//! stream: a header, then big-endian samples), reduced to
//! three band levels and a beat pulse for the shader.
//!
//! Levels are relative to the music's own recent loudness (one slowly
//! adapting peak, each band against its usual share of it), so quiet and
//! loud music both move the picture, a bass line moves the bass and not the
//! rest; silence decays to zero. Everything rises in
//! about 80 ms and falls over half a second or more: the picture pulses with
//! the music, it never flickers with it.

use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const RATE: f32 = 16000.0;
const BLOCK: usize = 256; // 16 ms

/// [bass, mids, highs, beat], each 0..1.
pub type Levels = Arc<Mutex<[f32; 4]>>;

/// The capture program: the package bakes in its store path.
fn pw_record() -> &'static str {
    option_env!("AME_PW_RECORD").unwrap_or("pw-record")
}

pub fn spawn() -> Levels {
    let levels: Levels = Arc::new(Mutex::new([0.0; 4]));
    let out = levels.clone();
    std::thread::spawn(move || {
        let mut warned = false;
        loop {
            let child = Command::new(pw_record())
                .args(["--rate", "16000", "--channels", "1", "--format", "f32", "--latency", "16ms"])
                .args(["-P", "{ stream.capture.sink = true node.name = ame node.description = \"ame (music)\" }"])
                .arg("-")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn();
            match child {
                Ok(mut child) => {
                    let mut stdout = child.stdout.take().unwrap();
                    let mut a = Analyser::default();
                    let mut buf = vec![0u8; BLOCK * 4];
                    // AU: ".snd", data offset, size, encoding (6 = f32), rate,
                    // channels, all big-endian; samples big-endian too.
                    let mut head = [0u8; 8];
                    let big = stdout.read_exact(&mut head).is_ok() && &head[..4] == b".snd";
                    if big {
                        let offset = u32::from_be_bytes([head[4], head[5], head[6], head[7]]) as usize;
                        let mut skip = vec![0u8; offset.saturating_sub(8)];
                        let _ = stdout.read_exact(&mut skip);
                    }
                    let mut samples = [0.0f32; BLOCK];
                    while stdout.read_exact(&mut buf).is_ok() {
                        for (dst, b) in samples.iter_mut().zip(buf.chunks_exact(4)) {
                            let b = [b[0], b[1], b[2], b[3]];
                            *dst = if big { f32::from_be_bytes(b) } else { f32::from_le_bytes(b) };
                        }
                        let l = a.block(&samples);
                        if let Ok(mut o) = out.lock() {
                            *o = l;
                        }
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                }
                Err(e) if !warned => {
                    eprintln!("ame: no music input ({}: {e})", pw_record());
                    warned = true;
                }
                Err(_) => {}
            }
            if let Ok(mut o) = out.lock() {
                *o = [0.0; 4];
            }
            std::thread::sleep(Duration::from_secs(5));
        }
    });
    levels
}

#[derive(Default)]
pub struct Analyser {
    lp_bass: f32,
    lp_mid: f32,
    peak: f32,
    env: [f32; 3],
    bass_avg: f32,
    beat: f32,
}

impl Analyser {
    /// One block of samples in, smoothed [bass, mids, highs, beat] out.
    pub fn block(&mut self, x: &[f32]) -> [f32; 4] {
        // Precomputed one-pole coefficients for 150 Hz and 2000 Hz at 16 kHz.
        const KB: f32 = 0.05719843; // 1 - exp(-2*pi*150/16000)
        const KM: f32 = 0.5440619;  // 1 - exp(-2*pi*2000/16000)
        let (kb, km) = (KB, KM);
        let mut e = [0.0f32; 3];
        for &s in x {
            let s = if s.is_finite() { s.clamp(-4.0, 4.0) } else { 0.0 };
            self.lp_bass += kb * (s - self.lp_bass);
            self.lp_mid += km * (s - self.lp_mid);
            let bands = [self.lp_bass, self.lp_mid - self.lp_bass, s - self.lp_mid];
            for (acc, b) in e.iter_mut().zip(bands) {
                *acc += b * b;
            }
        }
        let dt = x.len() as f32 / RATE;
        let rms = e.map(|v| (v / x.len().max(1) as f32).sqrt());
        let attack = 1.0 - (-dt / 0.08).exp();
        let release = 1.0 - (-dt / 0.5).exp();
        // The loudness peak forgets over about 20 s; under FLOOR is silence.
        let total = (e.iter().sum::<f32>() / x.len().max(1) as f32).sqrt();
        let forget = (-dt / 20.0).exp();
        const FLOOR: f32 = 0.003;
        // How much of music's loudness each band usually carries.
        const SHARE: [f32; 3] = [0.7, 0.45, 0.2];
        self.peak = (self.peak * forget).max(total).max(FLOOR);
        let mut out = [0.0f32; 4];
        for k in 0..3 {
            let target = if total < FLOOR { 0.0 } else { (rms[k] / (self.peak * SHARE[k])).clamp(0.0, 1.0) };
            let rate = if target > self.env[k] { attack } else { release };
            self.env[k] += rate * (target - self.env[k]);
            out[k] = self.env[k];
        }
        // Beat: bass jumping well above its recent average; decays in 0.3 s.
        self.bass_avg += (1.0 - (-dt / 0.6).exp()) * (rms[0] - self.bass_avg);
        let onset = if total > FLOOR && rms[0] > 0.3 * self.peak && rms[0] > 1.5 * self.bass_avg { 1.0 } else { 0.0 };
        self.beat = (self.beat * (-dt / 0.3).exp()).max(onset);
        out[3] = self.beat;
        if !out.iter().all(|v| v.is_finite()) {
            *self = Analyser::default();
            return [0.0; 4];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, amp: f32, n: usize, phase0: usize) -> Vec<f32> {
        (0..n).map(|i| amp * (std::f32::consts::TAU * hz * (phase0 + i) as f32 / RATE).sin()).collect()
    }

    fn run(a: &mut Analyser, hz: f32, amp: f32, seconds: f32) -> [f32; 4] {
        let blocks = (seconds * RATE / BLOCK as f32) as usize;
        let mut l = [0.0; 4];
        for b in 0..blocks {
            l = a.block(&tone(hz, amp, BLOCK, b * BLOCK));
        }
        l
    }

    #[test]
    fn bands_follow_pitch_and_silence_decays() {
        let mut a = Analyser::default();
        let bass = run(&mut a, 60.0, 0.3, 2.0);
        assert!(bass[0] > 0.6 && bass[2] < 0.2, "{bass:?}");
        let mut a = Analyser::default();
        let high = run(&mut a, 5000.0, 0.3, 2.0);
        assert!(high[2] > 0.6 && high[0] < 0.2, "{high:?}");
        let quiet = run(&mut a, 5000.0, 0.0, 3.0);
        assert!(quiet.iter().all(|&v| v < 0.05), "{quiet:?}");
    }

    #[test]
    fn quiet_music_still_registers() {
        let mut a = Analyser::default();
        let l = run(&mut a, 80.0, 0.03, 3.0);
        assert!(l[0] > 0.6, "{l:?}");
    }
}
