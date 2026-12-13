#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_ray_query : require
// A moon over a night sea, drawn as anime line art over ray-traced light.
// A bank of clouds sits on the horizon: thousands of spheres in a hardware
// BVH (scene.rs). One ray finds the visible puff, and its silhouette gives
// the ink outline exactly (no edge detection); a shadow ray toward the moon
// gives the cel light, three short rays the occlusion in the folds. The sea
// mirrors clouds, sky and moon with ray-traced reflections off travelling
// waves, so the moon's glitter road forms by itself. Sky, moon, stars and
// aurora are flat drawing in panorama coordinates: every monitor is a slice
// of one picture.
// Output: linear HDR; the composite pass adds halos, trails, snow, limits.
#include "common.glsl"

layout(std430, set = 0, binding = 1) readonly buffer Puffs { vec4 puff[]; };
layout(set = 0, binding = 2) uniform accelerationStructureEXT tlas;

layout(location = 0) in vec2 vuv;
layout(location = 0) out vec4 outColor;

// The sea surface.
const float SEA_Y = 0.0;

// ------------------------------------------------------------ ray tracing
float sphereT(vec3 o, vec3 d, vec4 s) {
    vec3 oc = o - s.xyz;
    float b = dot(oc, d);
    float h = b * b - (dot(oc, oc) - s.w * s.w);
    return h < 0.0 ? -1.0 : -b - sqrt(h);
}

struct Hit { float t; vec3 c; float r; uint id; };

bool trace(vec3 ro, vec3 rd, float tmax, out Hit h) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsOpaqueEXT, 0xFFu, ro, 0.0, rd, tmax);
    float best = tmax;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false)
               + rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
        // Ring instances only rotate, so object-space t is world t.
        float t = sphereT(rayQueryGetIntersectionObjectRayOriginEXT(rq, false),
                          rayQueryGetIntersectionObjectRayDirectionEXT(rq, false), puff[i]);
        if (t > 0.0 && t < best) {
            best = t;
            rayQueryGenerateIntersectionEXT(rq, t);
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) return false;
    uint i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true)
           + rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
    mat4x3 o2w = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
    h.t = rayQueryGetIntersectionTEXT(rq, true);
    h.c = o2w * vec4(puff[i].xyz, 1.0);
    h.r = puff[i].w;
    h.id = i;
    return true;
}

bool occluded(vec3 ro, vec3 rd, float tmax) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          0xFFu, ro, 0.0, rd, tmax);
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false)
               + rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
        float t = sphereT(rayQueryGetIntersectionObjectRayOriginEXT(rq, false),
                          rayQueryGetIntersectionObjectRayDirectionEXT(rq, false), puff[i]);
        if (t > 0.0 && t < tmax) rayQueryGenerateIntersectionEXT(rq, t);
    }
    return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

// ------------------------------------------------------------ helpers
float calm() { return F.knobs.x; }
float gate() { return F.knobs.z * (1.0 - F.knobs.x); }
// Anime timing: small things move on twos (12 drawings a second).
float onTwos() { return floor(T() * 12.0) / 12.0; }
float aaPx() { return 0.7 * F.res.y * F.sres.w; }
float line(float dPx, float w) { float a = aaPx(); return 1.0 - smoothstep(w - a, w + a, dPx); }
vec3 accentTint() { return pal(ACCENT) / max(lum(pal(ACCENT)), 1e-3); }

// Haze toward the horizon glow, by distance.
vec3 horizonColor(vec3 rd) {
    float a = acos(clamp(dot(rd, F.moon.xyz), -1.0, 1.0));
    return pal(OVERLAY) * 0.8 + pal(ACCENT) * 0.010 * exp(-a / 0.5);
}

// ------------------------------------------------------------ HPPD warp
// Breathing, drifting surfaces: a slow divergence-free flow over the whole
// desk (continuous across monitors) and a scale pulse about the moon.
vec2 warp(vec2 desk, vec2 focus) {
    float I = I();
    vec2 d = curl2(desk / 140.0, F.slow.y);
    float len = length(d);
    d *= min(len, 3.0) / max(len, 1e-4);
    float amp = (0.4 + 1.8 * I) * (1.0 - calm());
    float br = sin(F.slow.x) * (0.0015 + 0.006 * I) * (1.0 - calm());
    return desk + d * amp + (desk - focus) * br;
}

// ------------------------------------------------------------ sky
// The Milky Way: a great circle rising from the left horizon to upper right.
vec3 milkyNormal() {
    vec3 a = dirOf(vec2(-0.75, 0.0)), b = dirOf(vec2(0.95, 0.52));
    return normalize(cross(a, b));
}

float stars(vec2 P, float opx, float boost) {
    float s = 0.0;
    for (int layer = 0; layer < 2; layer++) {
        float cs = layer == 0 ? 0.02 : 0.007;
        vec2 id = floor(P / cs);
        vec3 h = hash33(vec3(id, float(layer) * 13.0 + float(F.info.z)));
        float density = layer == 0 ? 0.3 : 0.08 + 0.6 * boost;
        if (h.z > density) continue;
        vec2 c = (id + 0.25 + 0.5 * h.xy) * cs;
        vec2 q = (P - c) / opx;
        float d = length(q);
        float b = layer == 0 ? mix(0.12, 1.0, h.y * h.y) : mix(0.08, 0.25, h.x);
        float size = layer == 0 ? mix(0.7, 1.7, h.y) : 0.6;
        float tw = 0.8 + 0.2 * sin(onTwos() * (0.6 + 1.8 * h.x) + h.y * TAU);
        s += b * tw * (1.0 - smoothstep(size - 0.5, size + 0.8, d));
        if (layer == 0 && b > 0.7) {
            // A drawn glint: four thin spikes.
            vec2 a = abs(q);
            s += 0.3 * tw * (exp(-a.y * 1.5 - a.x / 6.0) + exp(-a.x * 1.5 - a.y / 6.0));
        }
    }
    return s;
}

vec3 shootingStar(vec2 P, float opx) {
    float slot = floor(T() / 16.0);
    vec3 h = hash33(vec3(slot, 11.0, float(F.info.z)));
    if (h.x > 0.5) return vec3(0);
    float u = (T() - (slot * 16.0 + 2.0 + h.y * 11.0)) / 0.9;
    if (u < 0.0 || u > 1.6) return vec3(0);
    float side = h.z > 0.5 ? 1.0 : -1.0;
    float ang = mix(0.22, 0.5, fract(h.x * 9.3));
    vec2 dir = vec2(side * cos(ang), -sin(ang));
    vec2 start = vec2(mix(-1.3, 1.0, h.z), mix(0.2, 0.33, h.y));
    vec2 head = start + dir * min(u, 1.0) * 0.24;
    float len = 0.13 * min(u * 2.0, 1.0);
    vec2 d = P - head;
    float along = clamp(-dot(d, dir) / len, 0.0, 1.0);
    float dist = length(d + dir * along * len) / opx;
    float fade = u < 1.0 ? 1.0 : 1.0 - (u - 1.0) / 0.6;
    return pal(FG) * 0.9 * (1.0 - along) * line(dist, 0.9) * fade;
}

// The moon: flat, glowing, drawn with ink craters and maria.
vec3 moonDisc(vec3 rd, float opx, out float cover) {
    vec3 L = F.moon.xyz;
    float R = F.moon.w;
    vec3 mx = normalize(cross(vec3(0, 1, 0), L)), my = cross(L, mx);
    vec2 q = vec2(dot(rd, mx), dot(rd, my)) / R;
    float r = length(q);
    float pq = opx / R;                // disc units per output pixel
    cover = 1.0 - smoothstep(1.0 - pq, 1.0 + pq, r);
    if (cover <= 0.0) return vec3(0);
    vec3 base = pal(ACCENT);
    // Maria: two tones with an inked contour (gradient by finite differences).
    float m = fbm2(q * 1.7 + 3.1, 4);
    float mdx = fbm2((q + vec2(pq, 0)) * 1.7 + 3.1, 4) - m;
    float mdy = fbm2((q + vec2(0, pq)) * 1.7 + 3.1, 4) - m;
    float mpx = abs(m - 0.52) / max(length(vec2(mdx, mdy)), 1e-5);
    vec3 c = base * mix(1.3, 0.78, smoothstep(0.51, 0.53, m));
    c = mix(c, base * 0.38, line(mpx, 1.0) * 0.85);
    for (int k = 0; k < 9; k++) {
        vec3 h = hash33(vec3(float(k), 3.3, 7.7));
        vec2 cc = (h.xy * 2.0 - 1.0) * 0.7;
        float cr = mix(0.05, 0.17, h.z * h.z);
        vec2 dq = q - cc;
        float d = abs(length(dq) - cr) / pq;
        c = mix(c, base * 0.38, line(d, 1.0) * 0.9);
        // A crescent of shade inside the rim, away from the light.
        float inside = 1.0 - smoothstep(cr * 0.7, cr, length(dq + vec2(0.25, 0.2) * cr));
        c = mix(c, base * 0.8, (1.0 - smoothstep(cr * 0.95, cr, length(dq))) * (1.0 - inside) * 0.6);
    }
    float limb = line(abs(r - (1.0 - 1.5 * pq)) / pq, 0.9);
    return mix(c, base * 0.4, limb * 0.8);
}

// Cirrus: long thin wisps drawn as a few parallel ink lines, drifting right.
// Across the moon they read as dark strokes over the disc.
// Cirrus: long soft ribbons streaming across the sky (no outlines), faintly
// lit pink near the moon; they move at a pace you can see.
vec3 wisps(vec3 c, vec2 P, float opx, float moonCover) {
    if (P.y < 0.03 || P.y > 0.5) return c;
    float near = exp(-length(P - panoOfDir(F.moon.xyz)) / 0.3);
    for (int k = 0; k < 3; k++) {
        float fk = float(k);
        float x = P.x - F.slow.y * 0.12 * (1.0 + 0.4 * fk);
        float y = 0.14 + 0.1 * fk + 0.02 * sin(x * 2.3 + fk * 1.7) + 0.008 * sin(x * 7.0 + fk);
        float d = (P.y - y) / (0.012 + 0.008 * fk);
        if (abs(d) > 2.0) continue;
        float n = fbm2(vec2(x * 3.0 + fk * 7.1, d * 0.6 + fk * 3.3), 4);
        float env = smoothstep(0.5, 0.72, n) * exp(-d * d);
        // Combed: fine streaks along the ribbon.
        env *= 0.7 + 0.3 * vnoise(vec2(x * 40.0, d * 3.0));
        vec3 lc = mix(pal(MUTED) * 0.22, pal(ACCENT) * 0.4, near);
        c = mix(c, moonCover > 0.5 ? pal(ACCENT) * 0.55 : c + lc, env * 0.8);
    }
    return c;
}

// Rotation of the star sphere: three turns per wrap of slow.y (6.3 h), so
// it never jumps.
vec3 turnSky(vec3 d) {
    vec3 a = normalize(vec3(-0.75, 0.45, 0.48));
    float th = F.slow.y * TAU * 3.0 / 1024.0;
    float c = cos(th), s = sin(th);
    return d * c + cross(a, d) * s + a * dot(a, d) * (1.0 - c);
}

// Aurora-like curtains low over the sea: drawn as fine vertical rays in the
// accent, drifting and folding slowly, brighter in episodes.
vec3 aurora(vec2 P, float opx) {
    float tt = F.slow.y;
    float x = P.x + tt * 0.02;
    float base = 0.11 + 0.04 * sin(x * 1.7 + tt * 0.05) + 0.025 * sin(x * 4.3 - tt * 0.08);
    float hgt = 0.12 + 0.06 * fbm2(vec2(x * 2.0, tt * 0.02), 2);
    float u = (P.y - base) / hgt;
    if (u < 0.0 || u > 1.0) return vec3(0);
    // Soft folds, no hard rays: the curtain is a few broad, slowly
    // shifting streaks.
    float fold = 3.0 * fbm2(vec2(x * 2.0, tt * 0.05), 3);
    float rays = smoothstep(0.35, 0.8, fbm2(vec2(x * 40.0 + fold, u * 0.4 + tt * 0.03), 3));
    float patchy = smoothstep(0.5, 0.78, fbm2(vec2(x * 0.9 + 4.0, tt * 0.025), 3));
    float fade = smoothstep(0.0, 0.06, u) * pow(1.0 - u, 1.6);
    vec3 col = mix(pal(ACCENT), pal(MUTED) * 0.6, smoothstep(0.2, 0.9, u));
    float edge = line(abs(u) * hgt / opx, 0.8) * 0.5;
    return col * (0.025 * rays * fade + 0.008 * edge) * patchy * (1.0 + 2.5 * I());
}

vec3 sky(vec3 rd, vec2 P, float opx) {
    float v = P.y;
    vec3 L = F.moon.xyz;
    float a = acos(clamp(dot(rd, L), -1.0, 1.0));
    vec3 c = pal(BG) * 0.9;
    c += pal(OVERLAY) * 0.6 * exp(-max(v, 0.0) / 0.09);
    c += pal(ACCENT) * (0.012 * exp(-a / 0.4) + 0.05 * exp(-max(a - F.moon.w, 0.0) / 0.035));

    // The sky turns: stars and Milky Way rotate about a pole low in the
    // north-west, one turn in about two hours (trails make them streak).
    vec3 rs = turnSky(rd);
    vec2 Ps = panoOfDir(rs);
    // Milky Way: a faint glow, fine grain and dark lanes, and many more small stars.
    float band = exp(-pow(dot(rs, milkyNormal()) / 0.08, 2.0));
    float lanes = smoothstep(0.48, 0.62, fbm2(Ps * 18.0 + 9.0, 3));
    float grain = vnoise(Ps / panoPx() * 0.5);
    c += pal(MUTED) * band * (1.0 - 0.8 * lanes) * (0.006 + 0.02 * grain * grain);
    float st = stars(Ps, opx, band * (1.0 - 0.6 * lanes));
    c += aurora(P, opx);
    c += pal(FG) * 0.55 * st * smoothstep(-0.01, 0.04, v);

    c += shootingStar(P, opx);

    float cover;
    vec3 md = moonDisc(rd, opx, cover);
    return wisps(mix(c, md, cover), P, opx, cover);
}

// ------------------------------------------------------------ clouds
// `cheap` (in reflections): no shadow or occlusion rays.
vec3 cloud(Hit h, vec3 ro, vec3 rd, vec2 desk, float opx, bool cheap) {
    vec3 L = F.moon.xyz;
    vec3 p = ro + rd * h.t;
    vec3 n = normalize(p - h.c);
    float eps = 1e-3 * h.t + 1e-3;
    float ndl = dot(n, L);

    float lit = 1.0;
    if (!cheap && F.info.x >= 1u && ndl > -0.35) lit = occluded(p + n * eps, L, 4000.0) ? 0.0 : 1.0;
    float ao = 0.0;
    if (!cheap && F.info.x >= 2u) {
        // Three fixed directions turned per puff: stable as clouds drift.
        vec3 ta = normalize(cross(n, abs(n.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0))), tb = cross(n, ta);
        float rot = hash11(float(h.id)) * TAU;
        for (int k = 0; k < 3; k++) {
            float a = rot + float(k) * TAU / 3.0;
            vec3 d = normalize(n * 0.8 + (ta * cos(a) + tb * sin(a)) * 0.6);
            ao += occluded(p + n * eps, d, h.r * 1.6) ? 1.0 / 3.0 : 0.0;
        }
    }

    // Light wraps around a little (clouds are soft), then cel bands.
    float wrap = clamp((ndl + 0.35) / 1.35, 0.0, 1.0) * lit;
    const float aa = 0.025;
    float lit1 = smoothstep(0.42 - aa, 0.42 + aa, wrap);
    float lit0 = smoothstep(0.15 - aa, 0.15 + aa, wrap);
    // Flat fills, like painted cels: no smooth gradients across a puff.
    vec3 shadowC = mix(pal(SURFACE), pal(RAISED), 0.6) * (ao > 0.5 ? 0.7 : 1.0);
    vec3 litC = mix(pal(BORDER), pal(BORDER_STRONG), 0.25) * mix(vec3(1), accentTint(), 0.15) * (ao > 0.5 ? 0.8 : 1.0);

    // Screentone in the half-light: dots on a 45-degree grid (desk mm).
    vec2 g = mat2(0.7071, -0.7071, 0.7071, 0.7071) * desk / 1.05;
    float dr = 0.42 * sqrt(clamp((wrap - 0.15) / 0.27, 0.0, 1.0));
    float dotm = 1.0 - smoothstep(dr - 0.18, dr + 0.18, length(fract(g) - 0.5));
    vec3 c = mix(shadowC, litC, max(lit1, dotm * lit0 * 0.85));

    // Moonlight caught on tops below the moon.
    c += pal(ACCENT) * 0.08 * pow(max(dot(reflect(rd, n), L), 0.0), 14.0) * lit;

    // Silhouette distance in output pixels: exact, from the sphere itself.
    vec3 oc = h.c - ro;
    float D = length(oc);
    float angR = asin(clamp(h.r / D, 0.0, 1.0));
    float angP = atan(length(cross(rd, oc)), dot(rd, oc));
    float edgePx = (angR - angP) / opx;
    float rPx = angR / opx;
    float haze = 1.0 - exp(-h.t / 1100.0);
    float w = mix(1.7, 1.1, smoothstep(15.0, 300.0, D));
    float show = smoothstep(4.0, 12.0, rPx) * (1.0 - 0.45 * haze);
    vec3 inkC = mix(pal(MUTED) * 0.6, pal(FG) * 0.6, lit1);
    float ink = cheap ? 0.0 : line(edgePx, w) * show;

    // Silver lining: a thin band inside the outline, on puffs against the moon.
    // Strong and wide right around the moon (clouds passing in front of it),
    // a thin pink edge anywhere facing it.
    float toward = max(dot(rd, L), 0.0);
    float halo = pow(toward, 300.0);
    // Backlit puffs glow at the silhouette, so the rim follows the edge even
    // where the face is in shadow.
    float back = (pow(toward, 4.0) * (0.55 + 0.45 * smoothstep(-0.3, 0.3, ndl)) + 2.5 * halo) * lit;
    float rim = (1.0 - smoothstep(w, w + mix(4.0, 11.0, halo), edgePx)) * back * max(show, halo);

    // HPPD: outlines echo inward, slowly, during episodes.
    float echo = 0.0;
    if (!cheap && F.info.y != 1u) {
        const float sp = 6.0;
        float e = edgePx - w - fract(-T() * 0.3) * sp;
        for (int k = 0; k < 4; k++) echo += line(abs(e - float(k) * sp), 0.6) * (1.0 - float(k) / 4.0);
        echo *= (0.12 + 0.8 * gate()) * show;
    }

    c = mix(c, inkC, ink);
    c += pal(ACCENT) * (cheap ? 0.12 : 0.75) * rim + inkC * echo;
    return mix(c, horizonColor(rd), haze * 0.8);
}

// ------------------------------------------------------------------- sea
// Travelling waves with deep-water dispersion (w = sqrt(g k)), summed for
// the surface slope. A wave finer than a few pixels of footprint is not
// drawn; its slope becomes roughness instead, so the far sea turns from
// waves into a sheen and the moon's glitter road widens on its own.
const int WAVES = 14;

struct Sea { vec2 slope; float var; float crest; };

Sea waves(vec2 x, float fp) {
    Sea s = Sea(vec2(0), 0.00015, 0.0);
    float t = T();
    for (int i = 0; i < WAVES; i++) {
        float fi = float(i);
        float wl = 14.0 * pow(0.74, fi);
        float k = TAU / wl;
        // Mostly rolling in toward the eye, from a little to the right.
        float th = 0.25 + 1.3 * (fract(fi * 0.618) - 0.5);
        vec2 dir = vec2(-sin(th), -cos(th));
        float steep = 0.11 * (1.0 - 0.4 * fract(fi * 0.37));
        float a = steep / k;
        float w = sqrt(9.8 * k) * 0.55;
        float ph = k * dot(dir, x) - w * t + fi * 1.9;
        float seen = smoothstep(1.5 * fp, 5.0 * fp, wl);
        s.slope += dir * (a * k * cos(ph) * seen);
        s.var += 0.5 * steep * steep * (1.0 - seen);
        // Crest lines only on the long swells.
        if (i < 4) s.crest += sin(ph) * seen * (1.0 - 0.2 * fi);
    }
    return s;
}

vec3 sea(vec3 ro, vec3 rd, float t, vec2 desk, vec2 P, float opx) {
    vec3 p = ro + rd * t;
    vec3 L = F.moon.xyz;
    // Footprint of a pixel on the water, along the view (stretched at grazing).
    float fp = t * opx / max(-rd.y, 0.015);
    Sea s = waves(p.xz, fp);
    vec3 n = normalize(vec3(-s.slope.x, 1.0, -s.slope.y));

    // Reflection: the clouds by ray tracing (bounded, cheap shading), the
    // sky and aurora by drawing; the moon comes from the glint below.
    vec3 r = reflect(rd, n);
    r.y = max(r.y, 0.004);
    r = normalize(r);
    vec3 refl;
    Hit h;
    if (trace(p + vec3(0, 0.02, 0), r, 4000.0, h)) {
        refl = cloud(h, p, r, desk, opx * 1.5, true);
    } else {
        vec2 Pr = panoOfDir(r);
        refl = horizonColor(r) + aurora(Pr, opx) * 0.7;
    }
    float cosv = max(dot(-rd, n), 0.0);
    float fres = 0.02 + 0.98 * pow(1.0 - cosv, 5.0);
    vec3 deep = pal(BG) * 0.75;
    vec3 c = mix(deep, refl, clamp(fres * 1.15, 0.0, 1.0));

    // The moon's road: facets that mirror the moon (half-vector slope vs the
    // resolved slope, spread by unresolved roughness and the disc's size).
    vec3 H = normalize(L - rd);
    vec2 hs = -H.xz / H.y;
    float rad = F.moon.w;
    float var = s.var + rad * rad * 0.25;
    vec2 dlt = hs - s.slope;
    float g = exp(-dot(dlt, dlt) / (2.0 * var));
    // Cel: a soft outer band, a bright core, both cut hard.
    float band = smoothstep(0.12, 0.17, g);
    float core = smoothstep(0.55, 0.62, g);
    // Glitter: horizontal dashes on a grid (desk mm), relit on twos.
    vec2 cell = desk / vec2(5.5, 1.1);
    vec3 hh = hash33(vec3(floor(cell), onTwos() * 12.0));
    vec2 f = fract(cell) - 0.5;
    float dash = (1.0 - smoothstep(0.25, 0.45, abs(f.x) + 0.1 * hh.y)) * (1.0 - smoothstep(0.15, 0.35, abs(f.y)));
    float glit = dash * step(1.0 - 0.6 * g, hh.x) * smoothstep(0.03, 0.2, g);
    vec3 acc = pal(ACCENT);
    c = mix(c, acc * 0.35, band * 0.6);
    c = mix(c, mix(acc, pal(FG), 0.35) * 0.9, core);
    c += mix(acc, pal(FG), 0.5) * glit * 0.8;

    // Ink on the long swells: one line along each crest, thinning far away.
    float th = 0.6;
    float dc = abs(s.crest - th) / max(fwidth(s.crest), 1e-4);
    float near = 1.0 - smoothstep(30.0, 220.0, t);
    c = mix(c, pal(MUTED) * 0.5, line(dc, 0.8) * near * 0.55);

    // HPPD: ripples of light out from the road during episodes.
    if (gate() > 0.01 && F.info.y != 1u) {
        float ring = sin(dot(p.xz, normalize(L.xz)) * 1.3 - T() * 1.7);
        c += acc * 0.05 * gate() * smoothstep(0.9, 1.0, ring) * band;
    }

    float haze = 1.0 - exp(-t / 1400.0);
    return mix(c, horizonColor(rd), haze * 0.85);
}

// ------------------------------------------------------------------ main
void main() {
    vec2 outPx = gl_FragCoord.xy * F.res.xy * F.sres.zw;
    vec2 desk = deskOf(outPx);
    vec3 L = F.moon.xyz;
    vec2 moonDesk = deskOfPano(panoOfDir(L));
    bool raw = F.info.y == 1u;
    if (!raw) desk = warp(desk, moonDesk);
    vec2 P = panoOf(desk);
    vec3 rd = dirOf(P);
    vec3 ro = vec3(0.0, F.pano.w, 0.0);
    float opx = panoPx();

    float tSea = rd.y < -1e-5 ? (SEA_Y - ro.y) / rd.y : 1e7;
    vec3 c;
    float depth;
    Hit h;
    if (trace(ro, rd, min(tSea, 6000.0), h)) {
        c = cloud(h, ro, rd, desk, opx, false);
        depth = h.t;
    } else if (tSea < 1e7) {
        c = sea(ro, rd, tSea, desk, P, opx);
        depth = tSea;
    } else {
        c = sky(rd, P, opx);
        depth = 6000.0;
    }
    // The horizon, one hairline across every monitor.
    c += pal(MUTED) * 0.06 * line(abs(P.y) / opx, 0.7);

    // Form constant: rings around the moon, flowing inward; a trace of them
    // always, strong in episodes.
    if (!raw) {
        float r = length(desk - moonDesk) / (F.moon.w / F.pano.x);
        float rings = cos(TAU * 4.0 * log(max(r, 1e-3)) + TAU * 0.2 * T());
        float mask = smoothstep(1.15, 1.6, r) * (1.0 - smoothstep(3.5, 11.0, r));
        c *= 1.0 + (0.02 + gate() * 0.22) * rings * mask;
    }

    if (F.info.y == 2u) c = vec3(depth / 600.0);
    outColor = vec4(max(c, vec3(0)), 1.0);
}
