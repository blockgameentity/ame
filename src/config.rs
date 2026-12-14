//! ~/.config/ame/config.toml (written by home-manager from palette.nix). Every
//! field has a default, so the program also runs without the file.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Frames per second, on the wall clock: every output shows the scene at
    /// exact multiples of 1/fps s, together (24: film and anime timing).
    pub fps: f64,
    /// Scene-pass resolution relative to the output (1 = native).
    pub scale: f32,
    /// The same, while running on battery.
    pub battery_scale: f32,
    /// Overall strength of the HPPD effects, 0..1.
    pub intensity: f32,
    pub seed: u64,
    /// "auto", "discrete", "integrated" or part of the adapter's name.
    pub gpu: String,
    /// Ray-traced waves: "auto" (off on a machine with a battery: a laptop
    /// gets the plain heightfield march instead, for its battery's sake),
    /// "on" or "off".
    pub ray_tracing: String,
    /// Latitude and longitude (degrees) for the real moon. Unset: the system
    /// time zone's principal city (tzdata), which is near enough.
    pub location: Option<[f64; 2]>,
    /// "real": the moon is drawn only while the real one is up. "always":
    /// while it is down, a stand-in with tonight's phase rises at the left
    /// end of the desk, crosses the sky and sets at the right end just as the
    /// real one comes back (they swap places only while under the sea).
    pub moon: MoonMode,
    /// The real sun, drawn into the night: a blush disc (Renai's soft companion
    /// to the red) in a corona of hairlines, with its own blush road on the
    /// water. The sky stays night.
    pub sun: bool,
    /// Let the music playing on the default output move the picture.
    pub music: bool,
    /// VK_LOADER_DRIVERS_SELECT for the daemon, e.g. "*radeon*" so a PRIME
    /// laptop never wakes its NVIDIA GPU just to enumerate it. Empty: all.
    pub vulkan_drivers: String,
    pub palette: Palette,
    pub output: BTreeMap<String, OutputConfig>,
}

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum MoonMode {
    #[default]
    Real,
    Always,
}

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct OutputConfig {
    /// Physical size of the visible area in mm, as the monitor stands (swap
    /// for portrait). Overrides what the monitor reports; the panorama is
    /// laid out in mm, so this is what lines the picture up across bezels.
    pub size_mm: Option<[f32; 2]>,
    /// Nudge this monitor's slice on the desk (mm, right and down), e.g. to
    /// match a monitor that stands higher than the others.
    pub offset_mm: [f32; 2],
    /// Logical position and size, only for `ame render --output`: the daemon
    /// takes them from the compositor.
    pub position: Option<[i32; 2]>,
    pub size: Option<[u32; 2]>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct Palette {
    pub bg: String,
    pub surface: String,
    pub surface_raised: String,
    pub overlay: String,
    pub border: String,
    pub border_strong: String,
    pub muted: String,
    pub fg: String,
    pub accent: String,
    pub info: String,
    pub ok: String,
    pub warn: String,
    pub keyword: String,
    pub attribute: String,
    pub constant: String,
    #[serde(rename = "type")]
    pub type_: String,
}

impl Default for Palette {
    fn default() -> Self {
        // palette.nix, for running without a config file.
        let s = |x: &str| x.to_string();
        Palette {
            bg: s("#0c0c0c"),
            surface: s("#141414"),
            surface_raised: s("#1b1b1b"),
            overlay: s("#222222"),
            border: s("#333333"),
            border_strong: s("#707070"),
            muted: s("#8f8f8f"),
            fg: s("#d4d4d4"),
            accent: s("#ff4d6d"),
            info: s("#6aa8ff"),
            ok: s("#5fd38d"),
            warn: s("#e8c547"),
            keyword: s("#c792ea"),
            attribute: s("#5ccfe0"),
            constant: s("#f7a8bc"),
            type_: s("#7fd4c1"),
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Config {
            fps: 24.0,
            scale: 1.0,
            battery_scale: 0.5,
            intensity: 0.8,
            seed: 1,
            gpu: "auto".into(),
            vulkan_drivers: String::new(),
            ray_tracing: "auto".into(),
            location: None,
            moon: MoonMode::Real,
            sun: false,
            music: true,
            palette: Palette::default(),
            output: BTreeMap::new(),
        }
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub fn hex_linear(hex: &str) -> Result<[f32; 4]> {
    let h = hex.trim_start_matches('#');
    anyhow::ensure!(h.len() == 6, "colour {hex:?} is not #rrggbb");
    let v = u32::from_str_radix(h, 16).with_context(|| format!("colour {hex:?}"))?;
    let ch = |s: u32| srgb_to_linear(((v >> s) & 0xff) as f32 / 255.0);
    Ok([ch(16), ch(8), ch(0), 1.0])
}

impl Config {
    /// Whether to ray-trace the waves (see `ray_tracing`).
    pub fn ray_tracing(&self) -> bool {
        match self.ray_tracing.as_str() {
            "on" => true,
            "off" => false,
            _ => !has_battery(),
        }
    }

    /// Where the real moon is seen from: the config, else the time zone,
    /// else somewhere mid-northern.
    pub fn location(&self) -> (f64, f64) {
        self.location.map(|l| (l[0], l[1])).or_else(crate::sky::zone_location).unwrap_or((50.0, 10.0))
    }

    pub fn path() -> PathBuf {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .unwrap_or_default()
            .join("ame/config.toml")
    }

    pub fn load(path: Option<PathBuf>) -> Result<Config> {
        let explicit = path.is_some();
        let path = path.unwrap_or_else(Self::path);
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).with_context(|| format!("{}", path.display())),
            Err(e) if !explicit && e.kind() == std::io::ErrorKind::NotFound => Ok(Config::default()),
            Err(e) => Err(e).with_context(|| format!("{}", path.display())),
        }
    }

    /// The palette in the order of scene::P_* (linear light).
    pub fn palette_linear(&self) -> Result<[[f32; 4]; 16]> {
        let p = &self.palette;
        let list = [
            &p.bg, &p.surface, &p.surface_raised, &p.overlay, &p.border, &p.border_strong, &p.muted, &p.fg,
            &p.accent, &p.info, &p.ok, &p.warn, &p.keyword, &p.attribute, &p.constant, &p.type_,
        ];
        let mut out = [[0.0; 4]; 16];
        for (o, hex) in out.iter_mut().zip(list) {
            *o = hex_linear(hex)?;
        }
        Ok(out)
    }
}

/// A system battery (not a mouse's or a headset's): this is a laptop.
pub fn has_battery() -> bool {
    let Ok(dir) = std::fs::read_dir("/sys/class/power_supply") else { return false };
    dir.flatten().any(|e| {
        let p = e.path();
        let read = |f: &str| std::fs::read_to_string(p.join(f)).unwrap_or_default();
        read("type").trim() == "Battery" && read("scope").trim() != "Device"
    })
}
