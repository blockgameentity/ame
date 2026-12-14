// Shared by every pass. The uniform matches src/scene.rs (FrameUniform).
//
// Coordinates: the desk is one panorama in millimetres (scene.rs layout);
// each output is a slice of it. Pano coordinates are (yaw, v): yaw in
// radians, right positive; v = tan(elevation). World: x right, y up, z ahead.

layout(std140, set = 0, binding = 0) uniform FrameU {
    vec4 res;       // output w, h, 1/w, 1/h
    vec4 sres;      // scene-pass w, h, 1/w, 1/h
    vec4 time;      // fast time (s, wraps at 1024), dt, frame, intensity I
    vec4 view;      // this output's desk origin (mm), mm per output px
    vec4 pano;      // rad per mm, desk x ahead, desk y of horizon, eye height
    vec4 canvas;    // desk bounds (mm): min x, min y, max x, max y
    vec4 moon;      // direction, angular radius
    vec4 slow;      // breath phase, slow noise time, hue phase, unused
    vec4 knobs;     // calm, snow gain, form-constant gate, cycle (floor(t / 1024))
    vec4 pal[16];   // linear palette (config.rs palette_linear)
    vec4 hues[2];   // OKLCh hue (radians) of palette slots 8..15
    uvec4 info;     // quality, debug view, seed, number of outputs
    vec4 outs[4];   // each output's desk rect (mm): x0, y0, x1, y1, left to right
    vec4 moonx;     // real moon: lit fraction, bright-limb angle, above the horizon (0..1), -
    vec4 audio;     // music: bass, mids, highs, beat (0..1)
    vec4 ripples[4]; // window ripples: desk x, y (mm), age (s), strength (0 = none)
    vec4 sun;       // night sun: direction, angular radius
    vec4 sunx;      // night sun: above the horizon (0..1), -, -, -
    vec4 geow[5];   // (k*dir.x, k*dir.y, -waveOm(k)*T + phase, amp)
    vec4 rip_k[14]; // (k*dir.x, k*dir.y, -waveOm(k)*T + fi*1.9, wl)
    vec4 rip_a[14]; // (dir.x*steep, dir.y*steep, 0.5*steep^2, suffix_var)
    vec4 sky_rot[3];// sky rotation matrix rows (xyz) + milkyNormal (w)
    vec4 moon_p;    // moon desk.xy, pano.xy
    vec4 sun_p;     // sun desk.xy, pano.xy
    vec4 shoot[2];  // [head.xy, dir.xy], [len, fade, active, 0]
    vec4 misc;      // cos(3*T*0.004), sin(3*T*0.004), moonLight, sunLight
    vec4 hue_cs[4]; // (cos(h), sin(h)) for accent slots 0..7
    uvec4 rose_info;// active rose count on this output
    vec4 rose_bbox[12]; // active rose pano bboxes (min_x, min_y, max_x, max_y)
    vec4 rose_ring[12]; // active rose sea ring centers (W.x, W.z, landed, slot_j)
    vec4 sea_grid0;     // polar heightfield: (yawMin, invYawSpan, logRMin, invLogRSpan)
    vec4 sea_grid1;     // sea vis sweep: (visYawMin, invVisYawSpan, visVTop, invVisVSpan)
} F;

layout(set = 0, binding = 3) uniform sampler2D sceneTex;
layout(set = 0, binding = 4) uniform sampler2D trailPrev;
layout(set = 0, binding = 5) uniform sampler2D trailTex;
// The slow fields at 1/16 resolution (scene.frag FIELD_PASS): warp displacement
// (desk mm), hue-drift noise, snow-cluster noise.
layout(set = 0, binding = 7) uniform sampler2D fieldTex;
// Polar wave heightfield (sea_height.comp), column-swept (tWave, crestInk) (sea_sweep.comp),
// and precomputed soft crest shadows (sea_shadow.comp).
layout(set = 0, binding = 8) uniform sampler2D seaHeightTex;
layout(set = 0, binding = 9) uniform sampler2D seaVisTex;
layout(set = 0, binding = 10) uniform sampler2D seaShadowTex;

// Palette slots.
#define BG 0
#define SURFACE 1
#define RAISED 2
#define OVERLAY 3
#define BORDER 4
#define BORDER_STRONG 5
#define MUTED 6
#define FG 7
#define ACCENT 8
#define BLUSH 14

#define PI 3.14159265
#define TAU 6.28318531

float T() { return F.time.x; }
float I() { return F.time.w; }
vec3 pal(int i) { return F.pal[i].rgb; }
float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// ---------------------------------------------------------------- hashing
uvec3 pcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
vec3 hash33(vec3 p) { return vec3(pcg3d(floatBitsToUint(p))) * (1.0 / 4294967295.0); }
vec3 hashu(uvec3 p) { return vec3(pcg3d(p)) * (1.0 / 4294967295.0); }
float hash12(vec2 p) { return hash33(vec3(p, 17.31)).x; }
float hash11(float p) { return hash33(vec3(p, 3.7, 91.1)).x; }
vec2 hash22(vec2 p) { return hash33(vec3(p, 5.13)).xy; }

// ---------------------------------------------------------------- noise
// 3D simplex noise (Stefan Gustavson / Ashima Arts, MIT).
vec4 permute(vec4 x) { return mod(((x * 34.0) + 10.0) * x, 289.0); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }
float snoise(vec3 v) {
    const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
    vec3 i = floor(v + dot(v, C.yyy));
    vec3 x0 = v - i + dot(i, C.xxx);
    vec3 g = step(x0.yzx, x0.xyz);
    vec3 l = 1.0 - g;
    vec3 i1 = min(g.xyz, l.zxy);
    vec3 i2 = max(g.xyz, l.zxy);
    vec3 x1 = x0 - i1 + C.xxx;
    vec3 x2 = x0 - i2 + C.yyy;
    vec3 x3 = x0 - 0.5;
    i = mod(i, 289.0);
    vec4 p = permute(permute(permute(i.z + vec4(0.0, i1.z, i2.z, 1.0)) + i.y + vec4(0.0, i1.y, i2.y, 1.0))
        + i.x + vec4(0.0, i1.x, i2.x, 1.0));
    vec4 j = p - 49.0 * floor(p * (1.0 / 49.0));
    vec4 x_ = floor(j * (1.0 / 7.0));
    vec4 y_ = floor(j - 7.0 * x_);
    vec4 x = (x_ * 2.0 + 0.5) / 7.0 - 1.0;
    vec4 y = (y_ * 2.0 + 0.5) / 7.0 - 1.0;
    vec4 h = 1.0 - abs(x) - abs(y);
    vec4 b0 = vec4(x.xy, y.xy);
    vec4 b1 = vec4(x.zw, y.zw);
    vec4 s0 = floor(b0) * 2.0 + 1.0;
    vec4 s1 = floor(b1) * 2.0 + 1.0;
    vec4 sh = -step(h, vec4(0.0));
    vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;
    vec3 p0 = vec3(a0.xy, h.x);
    vec3 p1 = vec3(a0.zw, h.y);
    vec3 p2 = vec3(a1.xy, h.z);
    vec3 p3 = vec3(a1.zw, h.w);
    vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
    p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
    vec4 m = max(0.5 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
    m = m * m;
    return 105.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

// Fast 2D hash for value noise (6 integer ops vs 21 for 3D pcg3d).
float hash12_fast(vec2 p) {
    uvec2 u = floatBitsToUint(p);
    uint h = (u.x * 374761393u) ^ (u.y * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float(h ^ (h >> 16u)) * (1.0 / 4294967295.0);
}

float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12_fast(i), hash12_fast(i + vec2(1.0, 0.0)), u.x),
               mix(hash12_fast(i + vec2(0.0, 1.0)), hash12_fast(i + vec2(1.0, 1.0)), u.x), u.y);
}

float fbm2(vec2 p, int oct) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < oct; i++) { s += a * vnoise(p); p = p * 2.03 + 17.1; a *= 0.5; }
    return s;
}

// Divergence-free 2D flow: the curl of a scalar noise field.
vec2 curl2(vec2 p, float t) {
    const float e = 0.05;
    float a = snoise(vec3(p + vec2(0, e), t)), b = snoise(vec3(p - vec2(0, e), t));
    float c = snoise(vec3(p + vec2(e, 0), t)), d = snoise(vec3(p - vec2(e, 0), t));
    return vec2(a - b, d - c) / (2.0 * e);
}

// Fast 1-step Newton-Raphson cube root (max rel err < 1.5e-4, 14 bits: exact for 8-bit sRGB).
float fastCbrt(float x) {
    if (x <= 0.0) return 0.0;
    float y = uintBitsToFloat(floatBitsToUint(x) / 3u + 0x2a517d47u);
    return (2.0 * y + x / (y * y)) * (1.0 / 3.0);
}

// Fast 3-output integer hash (10 ops vs 21 for pcg3d).
vec3 hashu_fast(uvec3 p) {
    uint h = (p.x * 374761393u) ^ (p.y * 668265263u) ^ (p.z * 2246822519u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= h >> 16u;
    uint h2 = h * 1664525u + 1013904223u;
    return vec3(
        float(h & 0xFFFFu) * (1.0 / 65535.0),
        float(h >> 16u) * (1.0 / 65535.0),
        float(h2 >> 16u) * (1.0 / 65535.0)
    );
}

// Fast pure-FMA cosine for ripples (max error < 0.001, zero SFU).
float fastCos(float x) {
    float v = abs(2.0 * fract(x * (1.0 / TAU)) - 1.0) - 0.5;
    float v2 = v * v;
    return v * (3.14159265 + v2 * (-5.1677128 + 2.4045 * v2));
}

// ---------------------------------------------------------------- colour
vec3 toOklab(vec3 c) {
    float l = 0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b;
    float m = 0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b;
    float s = 0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b;
    l = fastCbrt(l); m = fastCbrt(m); s = fastCbrt(s);
    return vec3(0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s);
}
vec3 fromOklab(vec3 c) {
    float l = c.x + 0.3963377774 * c.y + 0.2158037573 * c.z;
    float m = c.x - 0.1055613458 * c.y - 0.0638541728 * c.z;
    float s = c.x - 0.0894841775 * c.y - 1.2914855480 * c.z;
    l = l * l * l; m = m * m * m; s = s * s * s;
    return vec3(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
               -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
               -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s);
}

// ---------------------------------------------------------------- panorama
// Output pixel (y down) -> desk mm.
vec2 deskOf(vec2 outPx) { return F.view.xy + outPx * F.view.zw; }
vec2 outPxOf(vec2 desk) { return (desk - F.view.xy) / F.view.zw; }
vec2 panoOf(vec2 desk) { return vec2(desk.x - F.pano.y, F.pano.z - desk.y) * F.pano.x; }
vec2 deskOfPano(vec2 p) { return vec2(p.x / F.pano.x + F.pano.y, F.pano.z - p.y / F.pano.x); }
vec3 dirOf(vec2 p) { return normalize(vec3(sin(p.x), p.y, cos(p.x))); }
vec2 panoOfDir(vec3 d) { return vec2(atan(d.x, d.z), d.y / max(length(d.xz), 1e-5)); }
// Size of one output pixel in pano units (radians, near the horizon).
float panoPx() { return F.pano.x * F.view.w; }

// The real moon: how far it is above the horizon (0..1), and how much light
// it gives (a new moon or a set one gives almost none).
float moonUp() { return F.moonx.z; }
float moonLight() { return F.misc.z; }

// The night sun (config `sun`): above the horizon (0..1), which is also its
// light. Blush (the palette's constant: Renai's soft companion to the red)
// where the moon is the red accent.
float sunLight() { return F.misc.w; }
vec3 sunCol() { return pal(BLUSH); }
