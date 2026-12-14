#version 460
#extension GL_GOOGLE_include_directive : require
// The eye: halos, a faint starburst on the moon, trails, hue that drifts through
// the palette, visual snow. Then the safety limiter, dither and sRGB encode.
#include "common.glsl"

layout(location = 0) in vec2 vuv;
layout(location = 0) out vec4 outColor;
#ifdef TRAIL_MRT
// The trail pass folded in (same size as the output): this frame's trail,
// worked out here as trail.frag would and written to the second target.
layout(location = 1) out vec4 trailOut;

vec3 trailNow(vec2 uv, vec3 now) {
    vec3 bright = now * smoothstep(0.13, 0.2, lum(now));
    vec3 prev = texture(trailPrev, uv).rgb;
    float tau = mix(0.3 + 1.0 * I(), 0.06, F.knobs.x);
    bool catchFrame = uint(F.time.z) % 3u == 0u;
    float decay = catchFrame ? exp(-3.0 * F.time.y / tau) : 1.0;
    if (catchFrame) prev = mix(prev, pal(ACCENT) * lum(prev) * 1.6, 1.0 - exp(-3.0 * F.time.y / 0.8));
    return catchFrame ? max(prev * decay, bright) : prev * decay;
}
#endif

// Safety limits (docs/ame.md): linear relative luminance.
const float MAX_PIXEL_Y = 0.55;
const float KNEE_Y = 0.44;

float anchorHue(int k) { return F.hues[k / 4][k % 4]; }

float mixAngle(float a, float b, float t) {
    float d = mod(b - a + PI, TAU) - PI;
    return a + d * t;
}

vec3 encode(vec3 c) {
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}

void main() {
    vec2 uv = vuv;
    float Iv = I();
    float calm = F.knobs.x;
    bool raw = F.info.y == 1u;   // --debug 1 (info.z is the seed)
    vec2 desk = deskOf(uv * F.res.xy);
    vec3 c = textureLod(sceneTex, uv, 0.0).rgb;
#ifdef TRAIL_MRT
    vec3 trNew = trailNow(uv, c);
    trailOut = vec4(trNew, 1.0);
#endif
    vec4 fld = textureLod(fieldTex, uv, 0.0);

    // Halos: the mip chain is a cheap wide blur of everything bright.
    vec3 bloom = vec3(0);
    const float bw[5] = float[](0.30, 0.25, 0.20, 0.15, 0.10);
    for (int i = 0; i < 5; i++) {
        vec3 m = textureLod(sceneTex, uv, float(i + 2)).rgb;
        bloom += max(m - 0.05, 0.0) * bw[i];
    }
    c += bloom * (0.3 + 0.2 * Iv);

    if (!raw) {
        // Trails: only what lingers beyond the present frame.
#ifdef TRAIL_MRT
        vec3 tr = trNew;
#else
        vec3 tr = texture(trailTex, uv).rgb;
#endif
        vec3 nowc = textureLod(sceneTex, uv, 0.0).rgb;
        vec3 nowb = nowc * smoothstep(0.13, 0.2, lum(nowc));
        // Not right beside the light that left them: a slowly moving rose
        // would only get flickering slivers at its edges.
        vec3 near = textureLod(sceneTex, uv, 3.0).rgb;
        near *= smoothstep(0.02, 0.06, lum(near));
        c += max(tr - nowb - 2.5 * near, 0.0) * (0.55 + 0.65 * Iv) * (1.0 - calm);

        // The moon: six thin, faint rays.
        vec2 md = deskOfPano(panoOfDir(F.moon.xyz));
        float rmm = F.moon.w / F.pano.x;
        vec2 d = (desk - md) / rmm;
        float r = length(d);
        float g = (0.3 + 0.4 * Iv) * (1.0 - calm) * moonLight();
        if (r > 1.0) {
            // cos(3 th), th = atan(d) + T() * 0.004, by the triple angle (no
            // atan, no cos). Under 0.9 its 90th power is below 8e-5: the ray adds
            // under a hundredth of an 8-bit step there, so it is skipped.
            float cs = d.x / r, sn = d.y / r, a = 3.0 * T() * 0.004;
            float c3 = (4.0 * cs * cs - 3.0) * cs * cos(a) - (3.0 - 4.0 * sn * sn) * sn * sin(a);
            if (abs(c3) > 0.9) {
                float rays = pow(abs(c3), 90.0) * exp(-(r - 1.0) / 2.2);
                c += pal(ACCENT) * rays * 0.04 * g;
            }
        }
    }

    vec3 lab = toOklab(max(c, vec3(0)));
    if (!raw) {
        // Hue drift: mid-tones lean toward one palette accent after another.
        float ph = mod(F.slow.z, 8.0) + 0.35 * fld.z;
        ph = mod(ph + 8.0, 8.0);
        int k0 = int(floor(ph)) % 8, k1 = (k0 + 1) % 8;
        float h = mixAngle(anchorHue(k0), anchorHue(k1), smoothstep(0.0, 1.0, fract(ph)));
        float L = lab.x;
        float w = mix(0.35, 1.0, smoothstep(0.17, 0.30, L)) * (1.0 - smoothstep(0.55, 0.8, L));
        float ct = (0.012 + 0.036 * Iv) * w * (1.0 - calm);
        lab.yz += ct * vec2(cos(h), sin(h));

        // Visual snow: per-frame grain, stronger in the dark, in wandering
        // clusters; some grains coloured, a rare bright spark.
        uvec2 fc = uvec2(gl_FragCoord.xy);
        uint fr = uint(F.time.z);
        vec3 r1 = hashu(uvec3(fc, fr));
        vec3 r2 = hashu(uvec3(fc / 2u, fr * 7u + 3u));
        float n = mix(r1.x + r1.y - 1.0, r2.x + r2.y - 1.0, step(r1.z, 0.3));
        float cluster = 0.8 + 0.4 * fld.w;
        float sigma = mix(0.032, 0.012, smoothstep(0.15, 0.6, L)) * F.knobs.y * cluster * (1.0 - 0.7 * calm) * (1.0 + 0.6 * F.audio.z);
        lab.x += n * sigma * 2.45;
        if (r2.z < 0.06) {
            float hh = anchorHue(int(r1.z * 8.0) % 8);
            lab.yz += 0.042 * abs(n) * 2.0 * vec2(cos(hh), sin(hh)) * (1.0 - calm);
        }
        if (r1.z > 0.9999) lab.x += 0.05 * (1.0 - calm);
    }
    c = max(fromOklab(lab), vec3(0));

    // Gentle vignette over the whole desk, not per monitor.
    vec2 cc = 0.5 * (F.canvas.xy + F.canvas.zw), hs = 0.5 * (F.canvas.zw - F.canvas.xy);
    vec2 v = (desk - cc) / max(hs, vec2(1.0)) * vec2(1.0, 0.7);
    c *= 1.0 - 0.2 * smoothstep(0.6, 1.5, length(v));

    // Safety limiter: soft knee to MAX_PIXEL_Y, then into gamut.
    float y = lum(c);
    if (y > KNEE_Y) {
        float yn = KNEE_Y + (MAX_PIXEL_Y - KNEE_Y) * (1.0 - exp(-(y - KNEE_Y) / (MAX_PIXEL_Y - KNEE_Y)));
        c *= yn / y;
    }
    c /= max(1.0, max(c.r, max(c.g, c.b)));

    vec3 s = encode(c);
    vec3 dh = hashu(uvec3(uvec2(gl_FragCoord.xy), uint(F.time.z) + 911u));
    s += (dh.x + dh.y - 1.0) / 255.0;
    outColor = vec4(clamp(s, 0.0, 1.0), 1.0);
}
