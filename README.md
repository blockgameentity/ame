# ame

A live wallpaper for Wayland: the real moon over the night sea, drawn as
anime line art, with the sea ray-traced on the GPU and glowing where it
breaks. Now and then a star blooms into a rose, falls, and floats on the
waves; windows you close leave ripples; music moves it all. Over it, the way
someone with HPPD type 2 (hallucinogen persisting perception disorder,
steady, no episodes) sees: visual snow, trails, a surface that breathes,
halos and a faint starburst on the moon, rings around it, drifting hue.

Every monitor is a slice of one panorama, laid out on the desk in
millimetres, so the horizon, the moon's road and a falling rose cross the
bezels unbroken. It draws at a strict 24 fps (anime timing) off the wall
clock, so all monitors show the same instant.

## The picture

- **Ink and one accent.** Grey and white ink on near-black; only the moon,
  its road, the roses and the light in the water are in the palette's accent.
- **The real moon** (sky.rs). Its phase and the side it is lit from are
  tonight's, and it is where the real moon is: it rises at the left end of
  the desk, crosses the monitors and sets at the right end (facing the
  equator), its height scaled into the strip of sky. When it is down, or new,
  there is no road and the sea is lit by the stars. The location is the
  config's, or the time zone's principal city from tzdata. With
  `moon = "always"`, while the real moon is down a stand-in with tonight's
  phase rises at the left end, arcs to half the sky's height and sets at the
  right end as the real one comes back; the two trade places only under the
  sea, so the moon never jumps in sight.
- **The night sun** (`sun = true`, off by default). The real sun, placed
  like the moon, but the sky stays night: a flat disc in blush (the
  palette's `constant`, Renai's soft companion to the red the moon wears)
  with an inked ring and limb, in a corona engraved in hairlines (seventy-odd
  rays of uneven length, thinning and fading outward, slowly breathing, the
  whole turning about once in an hour and a half), a faint band on the
  horizon beneath it and a blush road on the water. No phase and no craters,
  so it never reads as the moon; it is drawn behind the moon. Only the brighter of the two casts the
  crest shadows (one shadow ray a pixel, as before); while they are close a
  fixed per-pixel pattern hands the shadows over without a pop.
- **Glowing water.** Bioluminescent patches drift on the swell: a glow along
  their crests and slow sparks (they swell and fade, never blink; smaller
  than a pixel they dim instead of sparkling). Far crests in a patch are
  pink. A landing rose sets off a burst and keeps a faint pool round itself.
- **Window ripples.** A window that closes, is minimised or is moved away
  leaves ink rings on the sea below where it stood, their crests lit by the
  water (Wayfire IPC; workspace switches do not count).
- **Music.** Whatever the default output plays (PipeWire, `pw-record` on its
  monitor) is split into bass, mids and highs plus a beat: bass and beats
  feed the glowing water, the breathing and the rings; mids the glitter on
  the moon's road; highs the stars and the visual snow. Levels follow the
  music's own loudness and fall slowly: it pulses, it never flickers.
- **The sea** is geometry. The near water is about 2,300 tiles in a hardware
  BVH, each an AABB around its patch of an analytic, travelling heightfield
  (sharpened swells, deep-water speeds). A ray query hands each ray the tiles
  it crosses and the shader marches the waves inside them, so the waves move
  every frame while the BVH never changes. From that:
  - crests hide the water behind them;
  - the ink on a crest is where a ray a couple of pixels higher passes over
    it; bisecting finds the silhouette to a tenth of a pixel, so the line is
    antialiased;
  - a shadow ray toward the low moon (to one of two points across its disc,
    in a checkerboard: a soft penumbra) finds the crests that shade the water
    behind them, which breaks the moon's road into strokes;
  - reflection rays (three, fanned) can meet the back of the next wave.
  Beyond the tiles the sea is a plane whose ripples become roughness once
  they are smaller than a pixel, so the road widens toward the horizon on its
  own.
- **The sky** turns slowly (one turn in about two hours), with a grainy Milky
  Way, twinkling stars, shooting stars and soft wisps streaming past the moon.
- **Roses.** A star brightens, turns pink and blooms; the rose falls,
  tumbling, with its stem and a leaf, and lands with rings on the water. Each
  is a small 3D object: petals are tilted discs round a cup, traced per pixel,
  depth-sorted and cel-lit from the moon (glowing at the lip where it is
  backlit). Afloat it rocks with the slope of the real waves, sits partly
  under the surface, is hidden by crests passing in front, and its reflection
  is the rose seen from below, mirrored and pulled sideways in slow bands.
  It drifts and sinks. One can start every 10.24 s and nine in ten slots get
  one, spread along the whole desk (a golden-ratio sequence through the
  monitors' widths), away from the bezels and the near foreground.

## Steady

HPPD type 2 is persistent: no episodes, no flashbacks. The effects hold at
one level (with a faint slow wander so the picture is never static).

Brightness is capped in the composite pass (a soft limiter on luminance) and
changes slowly. Nothing strobes.

## Controls

```
ame [daemon] [--config FILE]   draw on every output (wlr-layer-shell, background)
ame ctl status                 JSON: outputs, fps, what is visible, intensity
ame ctl calm [on|off|toggle]   fade the effects to almost nothing over 3 s
ame ctl pause | resume | reload | quit
ame render [--output NAME | --size WxH] [--t S] [--intensity 0..1] ...
           [--rt on|off] [--gpu NAME|cpu] [--moon real|always] [--sun on|off]
           [--audio B,M,H,BEAT]
           [--ripple X_MM,Y_MM,AGE_S]
```

## Power

Nothing is drawn that nobody sees:

- an output that is off sends no frame callbacks, so it gets no frames;
- on Wayfire (IPC), windows on an output's current workspace are rasterised on
  a coarse grid: fully covered (tiled, maximised or fullscreen) means no
  frames; partly covered means the scene pass draws only the visible
  rectangles;
- while `swaylock` runs, nothing is drawn;
- on battery the scene renders at reduced resolution and quality;
- on a machine with a battery (a laptop) the waves are not ray-traced at
  all: the same shader built with `NO_RT` marches the heightfield directly,
  with no ray-tracing extensions, BVH or shadow rays (about a third of the
  cost); GPUs without ray queries get the same.

All three monitors of a 4090 desk (7.6 Mpx) cost about 15 ms of GPU per tick
at 24 fps when fully visible (about 5 ms without ray tracing).

## Configuration

`~/.config/ame/config.toml`:

```toml
fps = 24
scale = 1.0           # scene resolution vs the output
battery_scale = 0.5
intensity = 0.8       # scales the schedule
seed = 1
gpu = "auto"          # or "discrete", "integrated", a name substring; "cpu"
                      # (llvmpipe) only when asked: never a silent fallback
vulkan_drivers = ""   # loader ICD filter, e.g. "*radeon*" on a PRIME laptop
ray_tracing = "auto"  # "on", "off"; auto: off on a machine with a battery
music = true          # react to what the default output plays
# location = [55.7, 12.6]   # for the moon; default: the time zone's city
moon = "real"         # "always": a stand-in moon while the real one is down
sun = false           # the real sun, drawn into the night (blush, hairline corona)

[palette]             # bg, surface, surface_raised, overlay, border, ... accent
accent = "#ff4d6d"

[output.DP-2]         # optional per output
size_mm = [800.0, 335.0]      # overrides EDID (the panorama is in mm)
offset_mm = [0.0, 0.0]        # nudge on the desk
position = [1920, 0]          # for `ame render --output` (the daemon asks
size = [3440, 1440]           # the compositor)
```

Every 5 minutes the daemon writes each output's current view, calm and
dimmed, to `$XDG_RUNTIME_DIR/ame/<output>.png` and links it from
`$XDG_RUNTIME_DIR/wayfire-wallpaper/<output>`, for a lock screen to show.

## Building

Rust, Vulkan 1.4 through `ash` from git (crates.io's `ash` stops at 1.3):
push descriptors, dynamic rendering, synchronization2, acceleration
structures and ray queries. GPUs without ray-tracing hardware work through
Mesa RADV's emulation (`RADV_PERFTEST=emulate_rt`, set automatically).
Shaders are GLSL compiled to SPIR-V at build time by glslang; the binary
embeds them.

```sh
nix build                      # the package
nix flake check                # renders real frames on lavapipe (CPU Vulkan)
nix develop -c cargo build --release
ame render --size 3440x1440 --t 1000 --out sea.png
ame render --intensity 1 --frames 300 --every --out f.png
```

`render` draws offscreen on any Vulkan device: `--t` is seconds since the
Unix epoch (or small numbers), `--intensity` overrides the schedule,
`--calm`, `--debug 1` (no warp), `--debug 2` (depth), `--quality 0..2`.

Per frame and output: the TLAS is rebuilt; two tiny passes work out what is
the same for every pixel or changes over hundreds of them (the roses alive
now, copied into a uniform block; the warp, hue-drift and snow-cluster noise
at 1/8 resolution, filtered); then fragment passes for the scene
(`shaders/scene.frag`, ray queries), its mip chain by blits (the halo
source), a full-resolution trail feedback buffer (`trail.frag`; written by the
composite itself when it is the output's size), and the
composite (`composite.frag`: halos, starburst, trails, hue drift, visual snow,
vignette, limiter, dithered sRGB).
