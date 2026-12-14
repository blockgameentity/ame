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

vec2 anchorHueCS(int k) {
    vec4 v = F.hue_cs[k >> 1];
    return (k & 1) == 0 ? v.xy : v.zw;
}

float mixAngle(float a, float b, float t) {
    float d = mod(b - a + PI, TAU) - PI;
    return a + d * t;
}

// Fast sRGB transfer using sqrt basis (max error < 0.0007, zero pow/log2/exp2).
vec3 encode(vec3 c) {
    vec3 s1 = sqrt(c);
    vec3 s2 = sqrt(s1);
    vec3 s3 = sqrt(s2);
    vec3 hi = 0.585122381 * s1 + 0.783140355 * s2 - 0.368262736 * s3;
    return mix(c * 12.92, hi, step(0.0031308, c));
}

void main() {
    vec2 uv = vuv;
    float Iv = I();
    float calm = F.knobs.x;
    bool raw = F.info.y == 1u;   // --debug 1 (info.z is the seed)
    vec2 desk = deskOf(uv * F.res.xy);
    vec3 nowc = textureLod(sceneTex, uv, 0.0).rgb;
    vec3 c = nowc;
#ifdef TRAIL_MRT
    vec3 trNew = trailNow(uv, nowc);
    trailOut = vec4(trNew, 1.0);
#endif
    vec4 fld = textureLod(fieldTex, uv, 0.0);

    // Halos: the mip chain is a cheap wide blur of everything bright.
    // Reuse mip 3 for trail near-mask (eliminates duplicate texture fetch).
    vec3 m2 = textureLod(sceneTex, uv, 2.0).rgb;
    vec3 m3 = textureLod(sceneTex, uv, 3.0).rgb;
    vec3 m4 = textureLod(sceneTex, uv, 4.0).rgb;
    vec3 m5 = textureLod(sceneTex, uv, 5.0).rgb;
    vec3 m6 = textureLod(sceneTex, uv, 6.0).rgb;
    vec3 bloom = max(m2 - 0.05, 0.0) * 0.30
               + max(m3 - 0.05, 0.0) * 0.25
               + max(m4 - 0.05, 0.0) * 0.20
               + max(m5 - 0.05, 0.0) * 0.15
               + max(m6 - 0.05, 0.0) * 0.10;
    c += bloom * (0.3 + 0.2 * Iv);

    if (!raw) {
        // Trails: only what lingers beyond the present frame.
#ifdef TRAIL_MRT
        vec3 tr = trNew;
#else
        vec3 tr = textureLod(trailTex, uv, 0.0).rgb;
#endif
        vec3 nowb = nowc * smoothstep(0.13, 0.2, lum(nowc));
        // Not right beside the light that left them: a slowly moving rose
        // would only get flickering slivers at its edges.
        vec3 near = m3 * smoothstep(0.02, 0.06, lum(m3));
        c += max(tr - nowb - 2.5 * near, 0.0) * (0.55 + 0.65 * Iv) * (1.0 - calm);

        // The moon: six thin, faint rays.
        float g = (0.3 + 0.4 * Iv) * (1.0 - calm) * moonLight();
        if (g > 0.0) {
            vec2 md = F.moon_p.xy;
            float rmm = F.moon.w / F.pano.x;
            vec2 d = (desk - md) / rmm;
            float r2 = dot(d, d);
            if (r2 > 1.0 && r2 < 256.0) {
                float r = sqrt(r2);
                float invR = 1.0 / r;
                float cs = d.x * invR, sn = d.y * invR;
                float c3 = (4.0 * cs * cs - 3.0) * cs * F.misc.x - (3.0 - 4.0 * sn * sn) * sn * F.misc.y;
                if (abs(c3) > 0.9) {
                    float rays = pow(abs(c3), 90.0) * exp(-(r - 1.0) / 2.2);
                    c += pal(ACCENT) * rays * 0.04 * g;
                }
            }
        }
    }

    uvec2 fc = uvec2(gl_FragCoord.xy);
    uint fr = uint(F.time.z);
    if (!raw) {
        vec3 lab = toOklab(max(c, vec3(0)));
        // Hue drift: mid-tones lean toward one palette accent after another.
        float ph = mod(F.slow.z, 8.0) + 0.35 * fld.z;
        ph = mod(ph + 8.0, 8.0);
        int k0 = int(floor(ph)) & 7, k1 = (k0 + 1) & 7;
        float h = mixAngle(anchorHue(k0), anchorHue(k1), smoothstep(0.0, 1.0, fract(ph)));
        float L = lab.x;
        float w = mix(0.35, 1.0, smoothstep(0.17, 0.30, L)) * (1.0 - smoothstep(0.55, 0.8, L));
        float ct = (0.012 + 0.036 * Iv) * w * (1.0 - calm);
        lab.yz += ct * vec2(cos(h), sin(h));

        // Visual snow: per-frame grain, stronger in the dark, in wandering
        // clusters; some grains coloured, a rare bright spark.
        vec3 r1 = hashu_fast(uvec3(fc, fr));
        vec3 r2 = hashu_fast(uvec3(fc >> 1u, fr * 7u + 3u));
        float n = mix(r1.x + r1.y - 1.0, r2.x + r2.y - 1.0, step(r1.z, 0.3));
        float cluster = 0.8 + 0.4 * fld.w;
        float sigma = mix(0.032, 0.012, smoothstep(0.15, 0.6, L)) * F.knobs.y * cluster * (1.0 - 0.7 * calm) * (1.0 + 0.6 * F.audio.z);
        lab.x += n * sigma * 2.45;
        if (r2.z < 0.06) {
            lab.yz += 0.042 * abs(n) * 2.0 * anchorHueCS(int(r1.z * 8.0) & 7) * (1.0 - calm);
        }
        if (r1.z > 0.9999) lab.x += 0.05 * (1.0 - calm);
        c = max(fromOklab(lab), vec3(0));
    } else {
        c = max(c, vec3(0));
    }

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
    // Cheap independent dither from bit-mixed pixel+frame (avoids 3rd pcg3d).
    uint dh = (fc.x * 374761393u) ^ (fc.y * 668265263u) ^ ((fr + 911u) * 2246822519u);
    dh ^= dh >> 13u; dh *= 1274126177u; dh ^= dh >> 16u;
    float d0 = float(dh & 0xFFFFu) * (1.0 / 65535.0);
    float d1 = float(dh >> 16u) * (1.0 / 65535.0);
    s += (d0 + d1 - 1.0) / 255.0;
    outColor = vec4(clamp(s, 0.0, 1.0), 1.0);
}
