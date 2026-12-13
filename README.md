# ame

A live wallpaper for Wayland: a big moon over the night sea, drawn as anime
line art, with the sea ray-traced on the GPU. Now and then a star blooms into
a rose, falls, and floats on the waves. Over it all, the way someone with HPPD
(hallucinogen persisting perception disorder) sees: visual snow, trails and
afterimages, echoing outlines, a surface that breathes, halos and a starburst
on the moon, rings around it, slowly drifting hue.

Every monitor is a slice of one panorama, laid out on the desk in
millimetres, so the horizon, the moon's road and a falling rose cross the
bezels unbroken. It draws at a strict 24 fps (anime timing) off the wall
clock, so all monitors show the same instant.

## The picture

- **Ink and one accent.** Grey and white ink on near-black; only the moon,
  its road and the roses are in the palette's accent.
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
  is what the sea's reflection rays meet, so the waves break it up. It drifts
  and sinks. One can start every 25.6 s; most slots get one, and they land
  well inside a monitor, away from the bezels and the near foreground.

## Episodes

Most of the time the effects are a low, slowly wandering background. Every
18-minute slot has an 85% chance of an episode: about 90 s to rise, 1 to 2.5
minutes held, 3 minutes to fade. The virtual eye also jumps (saccades) every
few seconds; afterimages stay where they were on the retina, so trails slide
across the picture, further at higher intensity.

Brightness is capped in the composite pass (a soft limiter on luminance) and
changes slowly. Nothing strobes.

## Controls

```
ame [daemon] [--config FILE]   draw on every output (wlr-layer-shell, background)
ame ctl status                 JSON: outputs, fps, what is visible, intensity
ame ctl calm [on|off|toggle]   fade the effects to almost nothing over 3 s
ame ctl pause | resume | reload | quit
ame render [--output NAME | --size WxH] [--t S] [--intensity 0..1] ...
```

## Power

Nothing is drawn that nobody sees:

- an output that is off sends no frame callbacks, so it gets no frames;
- on Wayfire (IPC), windows on an output's current workspace are rasterised on
  a coarse grid: fully covered (tiled, maximised or fullscreen) means no
  frames; partly covered means the scene pass draws only the visible
  rectangles;
- while `swaylock` runs, nothing is drawn;
- on battery the scene renders at reduced resolution and quality.

All three monitors of a 4090 desk (7.6 Mpx) cost about 10 ms of GPU per tick
at 24 fps when fully visible.

## Configuration

`~/.config/ame/config.toml`:

```toml
fps = 24
scale = 1.0           # scene resolution vs the output
battery_scale = 0.5
intensity = 0.8       # scales the schedule
seed = 1
gpu = "auto"          # or "discrete", "integrated", a name substring
vulkan_drivers = ""   # loader ICD filter, e.g. "*radeon*" on a PRIME laptop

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

Per frame and output: the TLAS is rebuilt, then fragment passes for the scene
(`shaders/scene.frag`, ray queries), its mip chain by blits (the halo
source), a full-resolution trail feedback buffer (`trail.frag`), and the
composite (`composite.frag`: halos, starburst, trails, hue drift, visual snow,
vignette, limiter, dithered sRGB).
