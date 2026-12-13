#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_ray_query : require
// A moon over the night sea, drawn as anime line art over ray-traced waves.
//
// The near sea is real geometry: tiles in a hardware BVH (scene.rs) bound an
// analytic, travelling heightfield (seaH), and each ray marches it inside the
// tiles its ray query hands over. So crests hide the troughs behind them;
// the ink on a crest is where a ray a pixel higher passes over it; crests
// shade the water behind them from the low moon, breaking its road into
// strokes; a reflected ray can meet the next wave. Past the tiles the sea is
// a plane with filtered wave normals.
//
// Now and then a star blooms into a rose, falls, and floats on the waves
// (roses). Sky, moon, stars and roses are flat drawing in panorama
// coordinates: every monitor is a slice of one picture.
// Output: linear HDR; the composite pass adds halos, trails, snow, limits.
#include "common.glsl"

// Tile boxes, lo and hi per tile (scene.rs Tile).
layout(std430, set = 0, binding = 1) readonly buffer Tiles { vec4 tile[]; };
layout(set = 0, binding = 2) uniform accelerationStructureEXT tlas;

layout(location = 0) in vec2 vuv;
layout(location = 0) out vec4 outColor;

// --------------------------------------------------------------- waves
const float SEA_R = 700.0;   // scene.rs SEA_RADIUS
const int GEO = 5;
// The waves that are geometry: wavelength, amplitude, heading (rad, 0 =
// rolling straight at the eye), phase. Amplitudes stay under scene.rs
// WAVE_BOUND.
const vec4 GEOW[GEO] = vec4[](
    vec4(23.0, 0.30, 0.20, 0.0),
    vec4(14.0, 0.17, -0.35, 1.7),
    vec4(9.0, 0.11, 0.55, 4.1),
    vec4(5.5, 0.065, -0.10, 2.3),
    vec4(3.4, 0.04, 0.85, 5.2));

// Deep-water speed (w = sqrt(g k), slowed), rounded so the phase comes back
// exactly when T() wraps at 1024 s: the sea never jumps.
float waveOm(float k) {
    float om = sqrt(9.8 * k) * 0.55;
    return round(om * 1024.0 / TAU) * TAU / 1024.0;
}

// Far waves flatten before they would alias, and all are gone by SEA_R.
float geoFade(float wl, float d) {
    return (1.0 - smoothstep(12.0 * wl, 30.0 * wl, d)) * (1.0 - smoothstep(0.6 * SEA_R, 0.95 * SEA_R, d));
}

// Height of the geometric waves. Crests are sharpened (u^1.8): pointed
// tops, broad troughs, like drawn waves.
float seaH(vec2 x) {
    float d = length(x);
    float h = 0.0;
    for (int i = 0; i < GEO; i++) {
        vec4 w = GEOW[i];
        float k = TAU / w.x;
        vec2 dir = vec2(-sin(w.z), -cos(w.z));
        float u = 0.5 + 0.5 * sin(k * dot(dir, x) - waveOm(k) * T() + w.w);
        h += w.y * geoFade(w.x, d) * (2.0 * pow(u, 1.8) - 1.0);
    }
    return h;
}

// Height and slope (d/dx, d/dz).
vec3 seaHG(vec2 x) {
    float d = length(x);
    vec3 r = vec3(0);
    for (int i = 0; i < GEO; i++) {
        vec4 w = GEOW[i];
        float k = TAU / w.x;
        vec2 dir = vec2(-sin(w.z), -cos(w.z));
        float ph = k * dot(dir, x) - waveOm(k) * T() + w.w;
        float a = w.y * geoFade(w.x, d);
        float u = 0.5 + 0.5 * sin(ph);
        float pu = pow(u, 0.8);
        r.x += a * (2.0 * pu * u - 1.0);
        r.yz += dir * (a * k * 1.8 * pu * cos(ph));
    }
    return r;
}

// Ripples too small to be geometry: slope only. A ripple finer than a few
// pixels of footprint is not drawn; its slope becomes roughness instead, so
// the far sea turns into a sheen and the moon's road widens on its own.
struct Ripple { vec2 slope; float var; };

Ripple ripples(vec2 x, float fp, int i0) {
    Ripple s = Ripple(vec2(0), 0.00015);
    for (int i = i0; i < 14; i++) {
        float fi = float(i);
        float wl = 14.0 * pow(0.74, fi);
        float k = TAU / wl;
        float th = 0.25 + 1.3 * (fract(fi * 0.618) - 0.5);
        vec2 dir = vec2(-sin(th), -cos(th));
        float steep = 0.09 * (1.0 - 0.4 * fract(fi * 0.37));
        float a = steep / k;
        float ph = k * dot(dir, x) - waveOm(k) * T() + fi * 1.9;
        float seen = smoothstep(1.5 * fp, 5.0 * fp, wl);
        s.slope += dir * (a * k * cos(ph) * seen);
        s.var += 0.5 * steep * steep * (1.0 - seen);
    }
    return s;
}

// ---------------------------------------------------------- ray tracing
// The first point inside tile i where the ray dips below the waves: march
// the stretch of ray inside the box, then bisect.
float marchTile(vec3 o, vec3 d, uint i, float tmin, float tmax) {
    vec3 inv = 1.0 / d;
    vec3 ta = (tile[2u * i].xyz - o) * inv, tb = (tile[2u * i + 1u].xyz - o) * inv;
    vec3 tn = min(ta, tb), tf = max(ta, tb);
    float t0 = max(max(tn.x, tn.y), max(tn.z, tmin));
    float t1 = min(min(tf.x, tf.y), min(tf.z, tmax));
    if (!(t0 < t1)) return -1.0;
    vec3 p = o + d * t0;
    // Already under water where it enters: the tile it came from has it.
    if (p.y < seaH(p.xz)) return -1.0;
    const int N = 10;
    float dt = (t1 - t0) / float(N);
    float a = t0;
    for (int k = 1; k <= N; k++) {
        float b = t0 + dt * float(k);
        vec3 q = o + d * b;
        if (q.y < seaH(q.xz)) {
            for (int j = 0; j < 6; j++) {
                float m = 0.5 * (a + b);
                vec3 pm = o + d * m;
                if (pm.y < seaH(pm.xz)) b = m; else a = m;
            }
            return b;
        }
        a = b;
    }
    return -1.0;
}

// Distance to the waves along the ray, or -1.
float traceSea(vec3 ro, vec3 rd, float tmin, float tmax) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsOpaqueEXT, 0xFFu, ro, tmin, rd, tmax);
    float best = tmax;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false)
               + rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
        float t = marchTile(rayQueryGetIntersectionObjectRayOriginEXT(rq, false),
                            rayQueryGetIntersectionObjectRayDirectionEXT(rq, false), i, tmin, best);
        if (t > 0.0 && t < best) {
            best = t;
            rayQueryGenerateIntersectionEXT(rq, t);
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) return -1.0;
    return rayQueryGetIntersectionTEXT(rq, true);
}

bool seaOccluded(vec3 ro, vec3 rd, float tmax) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          0xFFu, ro, 0.0, rd, tmax);
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false)
               + rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
        float t = marchTile(rayQueryGetIntersectionObjectRayOriginEXT(rq, false),
                            rayQueryGetIntersectionObjectRayDirectionEXT(rq, false), i, 0.0, tmax);
        if (t > 0.0) rayQueryGenerateIntersectionEXT(rq, t);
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
    // The moon stays round: the flow goes around its disc.
    float dm = length(desk - focus) / (F.moon.w / F.pano.x);
    d *= smoothstep(1.25, 3.0, dm);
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
    c += pal(FG) * 0.55 * st * smoothstep(-0.01, 0.04, v);

    c += shootingStar(P, opx);

    float cover;
    vec3 md = moonDisc(rd, opx, cover);
    return wisps(mix(c, md, cover), P, opx, cover);
}

// ------------------------------------------------------------------- sea
vec3 skyRefl(vec3 r, float opx) {
    return horizonColor(r);
}

// The water's colour at one point: normal `n`, unresolved slope variance
// `var`, `lit` = 0 where a crest shades it from the moon, `refl` = what the
// reflected ray sees.
vec3 water(vec3 rd, float t, vec3 n, float var, float lit, vec3 refl) {
    vec3 L = F.moon.xyz;
    vec3 acc = pal(ACCENT);
    float cosv = max(dot(-rd, n), 0.0);
    float fres = 0.02 + 0.98 * pow(1.0 - cosv, 5.0);
    // Cel: faces turned to the moon a step lighter, unless a crest shades them.
    float face = smoothstep(0.22, 0.27, dot(n, L)) * lit;
    vec3 deep = mix(pal(BG) * 0.75, mix(pal(BG), pal(SURFACE), 0.8), face);
    vec3 c = mix(deep, refl, clamp(fres * 1.15, 0.0, 1.0));

    // The moon's road: facets that mirror the moon (their slope against the
    // half vector's), spread by the unresolved ripples and the disc's size,
    // cut into two hard cels. Shaded facets mirror nothing.
    vec3 H = normalize(L - rd);
    vec2 dlt = -H.xz / H.y + n.xz / n.y;
    float v = var + F.moon.w * F.moon.w * 0.25;
    float g = exp(-dot(dlt, dlt) / (2.0 * v)) * lit;
    float band = smoothstep(0.10, 0.15, g);
    float core = smoothstep(0.5, 0.58, g);
    c = mix(c, acc * 0.4, band * 0.65);
    c = mix(c, mix(acc, pal(FG), 0.35) * 0.95, core);

    float haze = 1.0 - exp(-t / 1400.0);
    return mix(c, horizonColor(rd), haze * 0.85);
}

// A ray that met the geometric sea at t.
vec3 nearSea(vec3 ro, vec3 rd, float t, vec2 P, float opx) {
    vec3 p = ro + rd * t;
    vec3 hg = seaHG(p.xz);
    float fp = t * opx / max(-rd.y, 0.02);
    Ripple rp = ripples(p.xz, fp, 5);
    vec2 slope = hg.yz + rp.slope;
    vec3 n = normalize(vec3(-slope.x, 1.0, -slope.y));
    vec3 ng = normalize(vec3(-hg.y, 1.0, -hg.z));
    vec3 L = F.moon.xyz;

    // Shadow: does a crest stand between this point and the moon?
    float lit = 1.0;
    if (F.info.x >= 1u) lit = seaOccluded(p + ng * 0.03, L, 300.0) ? 0.0 : 1.0;

    // Reflection: low rays can meet the back of the next wave.
    vec3 r = reflect(rd, n);
    vec3 refl;
    float t2 = (F.info.x >= 2u && r.y < 0.2) ? traceSea(p + ng * 0.03, r, 0.02, 60.0) : -1.0;
    if (t2 > 0.0) {
        vec3 hg2 = seaHG((p + r * t2).xz);
        vec3 n2 = normalize(vec3(-hg2.y, 1.0, -hg2.z));
        vec3 r2 = reflect(r, n2);
        r2.y = abs(r2.y);
        refl = mix(pal(BG) * 0.75, skyRefl(normalize(r2), opx), 0.25);
    } else {
        r.y = abs(r.y);
        refl = skyRefl(normalize(r), opx);
    }
    vec3 c = water(rd, t, n, rp.var, lit, refl);

    // Ink along the crests: rays one and two pixels higher pass over this
    // crest to water much further away (or past the tiles).
    if (t < 260.0) {
        float e = 0.0;
        for (int k = 1; k <= 2; k++) {
            vec3 rd2 = dirOf(P + vec2(0.0, float(k) * 0.9 * opx));
            float t3 = traceSea(ro, rd2, 0.0, t * 3.0 + 60.0);
            float tFlat = rd2.y < -1e-5 ? (p.y - ro.y) / rd2.y : 1e7;
            if (t3 < 0.0 || t3 > max(tFlat, t) * 1.12 + 0.15) e += 0.5;
        }
        float near = 1.0 - smoothstep(50.0, 260.0, t);
        c = mix(c, mix(pal(MUTED), pal(FG), 0.25) * 0.5, e * near * 0.85);
    }
    return c;
}

// A ray that missed the tiles and meets the plane past them.
vec3 farSea(vec3 ro, vec3 rd, float t, float opx) {
    vec3 p = ro + rd * t;
    float fp = t * opx / max(-rd.y, 0.015);
    Ripple rp = ripples(p.xz, fp, 0);
    vec3 n = normalize(vec3(-rp.slope.x, 1.0, -rp.slope.y));
    vec3 r = reflect(rd, n);
    r.y = max(r.y, 0.004);
    return water(rd, t, n, rp.var, 1.0, skyRefl(normalize(r), opx));
}

// ----------------------------------------------------------------- roses
// A star brightens and turns pink, blooms into a rose, falls, lands on the
// sea with a few rings, floats on the waves (bobbing, mirrored, hidden by
// nearer crests) drifting toward the eye, and sinks. One may start every
// slot; the pattern differs every 1024 s cycle.
const float ROSE_SLOT = 25.6;   // 40 slots per cycle
const float ROSE_LIFE = 110.0;
const float ROSE_LAND = 23.0;

struct Rose {
    bool on;
    float age;
    vec2 sky;     // where the star was (pano)
    vec2 at;      // centre of the head now (pano)
    float size;   // head radius (pano units)
    float squash; // vertical scale (seen from the side once on the water)
    float open;
    float spin;
    float alpha;
    float landed;
    float dist;   // eye to the rose, once on the water
    float line;   // its waterline (pano v)
    vec2 w0;      // where it landed (sea xz)
};

Rose rose(int j) {
    Rose s;
    s.on = false;
    float k = floor(T() / ROSE_SLOT) - float(j);
    vec3 h = hash33(vec3(mod(k, 40.0), F.knobs.w + floor(k / 40.0), 41.0 + float(F.info.z)));
    if (h.x > 0.7) return s;
    vec3 h2 = hash33(h * 91.7 + 3.0);
    s.age = T() - (k * ROSE_SLOT + h.y * 8.0);
    if (s.age < 0.0 || s.age > ROSE_LIFE) return s;
    s.on = true;

    // Lands somewhere in front of some monitor, 12-55 units out.
    vec2 yr = vec2(panoOf(F.canvas.xy).x, panoOf(F.canvas.zw).x);
    float yaw = mix(min(yr.x, yr.y) + 0.12, max(yr.x, yr.y) - 0.12, h.z);
    float D = mix(12.0, 55.0, h2.x * h2.x);
    s.w0 = D * vec2(sin(yaw), cos(yaw));
    s.sky = vec2(yaw + (h2.y - 0.5) * 0.3, mix(0.13, 0.33, h2.z));
    if (length(s.sky - panoOfDir(F.moon.xyz)) < 0.14) s.sky.y += 0.16;

    // Afloat: drifts with the swell, bobs on the real waves.
    vec2 w = s.w0 + vec2(0.035, -0.05) * max(s.age - ROSE_LAND, 0.0);
    vec3 hg = seaHG(w);
    vec3 W = vec3(w.x, hg.x, w.y);
    vec3 ro = vec3(0.0, F.pano.w, 0.0);
    s.dist = length(W - ro);
    vec2 Pw = panoOfDir(normalize(W - ro));
    float sizeW = 0.55 / s.dist;
    s.line = Pw.y;

    float u = clamp((s.age - 7.0) / (ROSE_LAND - 7.0), 0.0, 1.0);
    float ux = u * u * (3.0 - 2.0 * u);
    float uy = pow(u, 1.5);
    vec2 base = Pw + vec2(0.0, sizeW * 0.5);
    s.at = vec2(mix(s.sky.x, base.x, ux), mix(s.sky.y, base.y, uy));
    // Sways side to side as it falls.
    s.at.x += 0.035 * sin(u * TAU * 1.3 + h.z * 6.0) * sin(PI * u);
    s.size = mix(0.02, sizeW, ux) * mix(0.3, 1.0, smoothstep(3.0, 7.0, s.age));
    s.squash = mix(0.85, 0.6, ux);
    s.open = smoothstep(3.0, 7.0, s.age);
    s.landed = smoothstep(ROSE_LAND - 0.2, ROSE_LAND + 0.2, s.age);
    // Turns slowly while falling; rocks with the wave slope afloat.
    s.spin = h.y * TAU + 0.6 * sin(s.age * 0.5) * (1.0 - s.landed) + 4.0 * hg.y * s.landed;
    s.alpha = 1.0 - smoothstep(ROSE_LIFE - 14.0, ROSE_LIFE, s.age);
    // Sinking: lower into the water at the end.
    s.at.y -= sizeW * 0.6 * smoothstep(ROSE_LIFE - 14.0, ROSE_LIFE, s.age) * s.landed;
    return s;
}

// One rose in its own units (1 = outer petal radius, y up), drawn like the
// moon: layers of round petals laid over each other from the outside in
// (painter's order, so each tucks over the last), each lighter at its lip
// and inked with a rolled edge; a tight spiral at the heart. While it is in
// the air a stem with one leaf hangs below, in ink. Returns colour, cover.
vec4 roseHead(vec2 q, float open, float spin, float px, float stem) {
    vec3 acc = pal(ACCENT) * 0.72;
    vec3 ink = pal(BG) * 0.5;
    vec3 col = vec3(0);
    float alpha = 0.0;

    if (stem > 0.0 && q.y < -0.3 && q.y > -2.6 && abs(q.x) < 1.2) {
        float xs = 0.12 * (q.y + 0.5) * (q.y + 0.5);
        float l = line(abs(q.x - xs) / px, 1.1);
        // The leaf: an almond off the stem, with its midrib.
        vec2 lp = q - vec2(0.12 * 0.81, -1.4);
        vec2 lq = mat2(0.8, 0.6, -0.6, 0.8) * lp;
        float lw = 0.17 * sin(PI * clamp(lq.x / 0.7, 0.0, 1.0));
        float inLeaf = step(0.0, lq.x) * step(lq.x, 0.7);
        float leafEdge = line(abs(abs(lq.y) - lw) / px, 0.9) * inLeaf;
        float leafFill = (1.0 - smoothstep(lw - px, lw + px, abs(lq.y))) * inLeaf;
        float rib = line(abs(lq.y) / px, 0.5) * leafFill * smoothstep(0.65, 0.4, lq.x);
        vec3 lineC = pal(MUTED) * 0.7;
        col = mix(col, pal(BG) * 1.2, leafFill);
        alpha = max(alpha, leafFill);
        float lines = max(l, max(leafEdge, rib * 0.7)) * stem;
        col = mix(col, lineC, lines);
        alpha = max(alpha, lines);
        alpha *= stem;
    }

    if (length(q) > 1.1) return vec4(col, alpha);
    const int COUNT[4] = int[](5, 5, 4, 3);
    const float PR[4] = float[](0.5, 0.4, 0.3, 0.2);
    const float CD[4] = float[](0.5, 0.33, 0.2, 0.1);
    for (int i = 0; i < 4; i++) {
        int n = COUNT[i];
        for (int j = 0; j < n; j++) {
            float ang = spin + (float(j) + 0.5 * float(i)) * TAU / float(n) + 0.3 * float(i);
            vec2 rdir = vec2(cos(ang), sin(ang));
            vec2 dq = q - CD[i] * open * rdir;
            // A petal is a little wider than it is long.
            vec2 pq = vec2(dot(dq, rdir), dot(dq, vec2(-rdir.y, rdir.x)) / 1.15);
            float pr = PR[i] * mix(0.55, 1.0, open);
            float d = length(pq);
            if (d > pr + 2.0 * px) continue;
            float cov = 1.0 - smoothstep(pr - px, pr + px, d);
            float lip = smoothstep(0.25, 1.0, d / pr);
            vec3 f = acc * mix(0.42, 1.0, lip) * pow(0.82, float(i));
            float moonward = smoothstep(0.0, 0.8, dot(rdir, vec2(0.6, 0.8)));
            f = mix(f, mix(acc, pal(FG) * 0.75, 0.45), moonward * smoothstep(0.75, 1.0, d / pr) * 0.5);
            col = mix(col, f, cov);
            alpha = max(alpha, cov);
            float e = line(abs(d - pr) / px, 0.9);
            float roll = line(abs(d - pr * 0.84) / px, 0.6) * smoothstep(-0.1, 0.3, pq.x / pr) * 0.6;
            col = mix(col, ink, max(e, roll) * 0.9);
        }
    }
    float rr = length(q);
    float RH = 0.16 * mix(0.6, 1.0, open);
    if (rr < RH + px) {
        col = mix(col, acc * 0.38, 1.0 - smoothstep(RH - px, RH + px, rr));
        float s = rr / RH * 1.8 - (atan(q.y, q.x) - spin) / TAU;
        float dArm = min(fract(s), 1.0 - fract(s)) * RH / 1.8 / px;
        col = mix(col, ink, line(dArm, 0.8) * 0.9);
    }
    return vec4(col, alpha);
}

vec3 roses(vec3 c, vec2 P, float opx, float depth, bool onSea, vec3 hp) {
    vec3 ro = vec3(0.0, F.pano.w, 0.0);
    for (int j = 0; j < 6; j++) {
        Rose s = rose(j);
        if (!s.on) continue;

        // The star it was: brightens, turns pink, gives way to the bloom.
        float sb = smoothstep(0.0, 2.5, s.age) * (1.0 - smoothstep(4.0, 6.5, s.age));
        if (sb > 0.0) {
            vec2 d = (P - s.sky) / opx;
            float glow = exp(-dot(d, d) / 3.0) + 0.25 * exp(-length(d) / 5.0);
            float rays = exp(-abs(d.x) / 0.8) * exp(-abs(d.y) / 9.0) + exp(-abs(d.y) / 0.8) * exp(-abs(d.x) / 9.0);
            c += mix(pal(FG), pal(ACCENT), smoothstep(1.0, 4.0, s.age)) * sb * (glow + 0.4 * rays);
        }

        // Rings where it lands, on the water itself (so in perspective).
        float since = s.age - ROSE_LAND;
        if (onSea && since > 0.0 && since < 9.0) {
            float dd = length(hp.xz - s.w0);
            vec3 rdh = normalize(hp - ro);
            float fpw = length(hp - ro) * opx / max(-rdh.y, 0.02);
            for (int m = 0; m < 3; m++) {
                float R = 1.1 * (since - float(m) * 0.7);
                if (R <= 0.0) continue;
                float l = 1.0 - smoothstep(0.04, 0.04 + 1.2 * fpw, abs(dd - R));
                c = mix(c, pal(ACCENT) * 0.55, l * (1.0 - since / 9.0) * 0.7);
            }
        }

        if (s.open <= 0.0) continue;
        // Reflection first, below its waterline, broken by the swell.
        if (onSea && s.landed > 0.0 && P.y < s.line) {
            vec2 pr = vec2(P.x + 0.15 * s.size * sin((s.line - P.y) / s.size * 9.0 + T() * 2.0), 2.0 * s.line - P.y);
            vec2 q2 = (pr - s.at) / s.size;
            q2.y /= s.squash;
            vec4 rr = roseHead(q2, s.open, s.spin, opx / s.size, 0.0);
            c = mix(c, rr.rgb * 0.55, rr.a * 0.5 * s.landed * s.alpha);
        }
        // Afloat, a nearer crest hides it (the ray tracer's depth).
        if (s.landed > 0.5 && depth < s.dist - 0.7) continue;
        vec2 q = (P - s.at) / s.size;
        q.y /= s.squash;
        vec4 rh = roseHead(q, s.open, s.spin, opx / s.size, 1.0 - s.landed);
        c = mix(c, rh.rgb, rh.a * s.alpha);
    }
    return c;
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

    float tWave = rd.y < 0.05 ? traceSea(ro, rd, 0.0, SEA_R * 1.5) : -1.0;
    float tPlane = rd.y < -1e-5 ? -ro.y / rd.y : 1e7;
    vec3 c;
    float depth = 1e7;
    bool onSea = true;
    if (tWave > 0.0) {
        c = nearSea(ro, rd, tWave, P, opx);
        depth = tWave;
    } else if (tPlane < 1e7) {
        c = farSea(ro, rd, tPlane, opx);
        depth = tPlane;
    } else {
        c = sky(rd, P, opx);
        onSea = false;
    }
    // The horizon, one hairline across every monitor.
    c += pal(MUTED) * 0.06 * line(abs(P.y) / opx, 0.7);

    c = roses(c, P, opx, depth, onSea, ro + rd * min(depth, 1e5));

    // Form constant: rings around the moon, flowing inward; a trace of them
    // always, strong in episodes.
    if (!raw) {
        float r = length(desk - moonDesk) / (F.moon.w / F.pano.x);
        float rings = cos(TAU * 4.0 * log(max(r, 1e-3)) + TAU * 0.2 * T());
        float mask = smoothstep(1.15, 1.6, r) * (1.0 - smoothstep(3.5, 11.0, r));
        c *= 1.0 + (0.02 + gate() * 0.22) * rings * mask;
    }

    if (F.info.y == 2u) c = vec3(min(depth, 1e4) / 300.0);
    outColor = vec4(max(c, vec3(0)), 1.0);
}
