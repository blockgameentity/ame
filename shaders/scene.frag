#version 460
#extension GL_GOOGLE_include_directive : require
#ifndef NO_RT
#extension GL_EXT_ray_query : require
#endif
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

#ifndef NO_RT
// Tile boxes, lo and hi per tile (scene.rs Tile).
layout(std430, set = 0, binding = 1) readonly buffer Tiles { vec4 tile[]; };
layout(set = 0, binding = 2) uniform accelerationStructureEXT tlas;
#endif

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

// Is q under the waves? The same answer as q.y < seaH(q.xz), cheaper: the
// waves are summed largest first, and the sum stops as soon as the rest
// (each at most its amplitude) cannot change the answer. All the tracer
// asks.
bool underSea(vec3 q) {
    const float REST[GEO] = float[](0.385 + 1e-5, 0.215 + 1e-5, 0.105 + 1e-5, 0.04 + 1e-5, 0.0);
    float d = length(q.xz);
    float h = 0.0;
    for (int i = 0; i < GEO; i++) {
        vec4 w = GEOW[i];
        float k = TAU / w.x;
        vec2 dir = vec2(-sin(w.z), -cos(w.z));
        float u = 0.5 + 0.5 * sin(k * dot(dir, q.xz) - waveOm(k) * T() + w.w);
        h += w.y * geoFade(w.x, d) * (2.0 * pow(u, 1.8) - 1.0);
        if (abs(q.y - h) > REST[i]) break;
    }
    return q.y < h;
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
        float steep = 0.09 * (1.0 - 0.4 * fract(fi * 0.37)) * (1.0 + 0.4 * F.audio.y);
        float a = steep / k;
        float ph = k * dot(dir, x) - waveOm(k) * T() + fi * 1.9;
        float seen = smoothstep(1.5 * fp, 5.0 * fp, wl);
        s.slope += dir * (a * k * cos(ph) * seen);
        s.var += 0.5 * steep * steep * (1.0 - seen);
    }
    return s;
}

// ---------------------------------------------------------- ray tracing
#ifndef NO_RT
// The first point inside tile i where the ray dips below the waves: march
// the stretch of ray inside the box, then bisect (`refine`; without it,
// any positive answer only says that it does).
float marchTile(vec3 o, vec3 d, uint i, float tmin, float tmax, bool refine) {
    vec3 inv = 1.0 / d;
    vec3 ta = (tile[2u * i].xyz - o) * inv, tb = (tile[2u * i + 1u].xyz - o) * inv;
    vec3 tn = min(ta, tb), tf = max(ta, tb);
    float t0 = max(max(tn.x, tn.y), max(tn.z, tmin));
    float t1 = min(min(tf.x, tf.y), min(tf.z, tmax));
    if (!(t0 < t1)) return -1.0;
    vec3 p = o + d * t0;
    // Already under water where it enters: the tile it came from has it.
    if (underSea(p)) return -1.0;
    const int N = 10;
    float dt = (t1 - t0) / float(N);
    float a = t0;
    for (int k = 1; k <= N; k++) {
        float b = t0 + dt * float(k);
        vec3 q = o + d * b;
        if (underSea(q)) {
            if (!refine) return b;
            for (int j = 0; j < 6; j++) {
                float m = 0.5 * (a + b);
                vec3 pm = o + d * m;
                if (underSea(pm)) b = m; else a = m;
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
                            rayQueryGetIntersectionObjectRayDirectionEXT(rq, false), i, tmin, best, true);
        if (t > 0.0 && t < best) {
            best = t;
            rayQueryGenerateIntersectionEXT(rq, t);
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) return -1.0;
    return rayQueryGetIntersectionTEXT(rq, true);
}

// Does the ray meet the waves between tmin and tmax? (The same answer as
// traceSea, without working out where: the first tile with a hit settles it.)
bool seaHit(vec3 ro, vec3 rd, float tmin, float tmax) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
                          0xFFu, ro, tmin, rd, tmax);
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionAABBEXT) continue;
        uint i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false)
               + rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
        float t = marchTile(rayQueryGetIntersectionObjectRayOriginEXT(rq, false),
                            rayQueryGetIntersectionObjectRayDirectionEXT(rq, false), i, tmin, tmax, false);
        if (t > 0.0) rayQueryGenerateIntersectionEXT(rq, t);
    }
    return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}
bool seaOccluded(vec3 ro, vec3 rd, float tmax) { return seaHit(ro, rd, 0.0, tmax); }
#else
// Without ray tracing (laptops, NO_RT): march the heightfield along the ray
// through the slab the waves can reach, then bisect. No BVH and no shadow or
// reflection rays (quality 0); the far sea falls back to the plane as usual.
const float WAVE_TOP = 0.7;   // over the sum of GEOW amplitudes
float traceSea(vec3 ro, vec3 rd, float tmin, float tmax) {
    if (rd.y > -1e-4) return -1.0;
    float t0 = max(tmin, (WAVE_TOP - ro.y) / rd.y);
    float t1 = min(min(tmax, (-WAVE_TOP - ro.y) / rd.y), SEA_R);
    if (!(t0 < t1)) return -1.0;
    const int N = 14;
    float a = t0;
    for (int k = 1; k <= N; k++) {
        // Denser near the start of the stretch, where crests stand.
        float u = float(k) / float(N);
        float b = mix(t0, t1, u * u);
        vec3 q = ro + rd * b;
        if (underSea(q)) {
            for (int j = 0; j < 5; j++) {
                float m = 0.5 * (a + b);
                vec3 pm = ro + rd * m;
                if (underSea(pm)) b = m; else a = m;
            }
            return b;
        }
        a = b;
    }
    return -1.0;
}
// Does the ray meet the waves between tmin and tmax? (traceSea without the
// bisection: the same answer.)
bool seaHit(vec3 ro, vec3 rd, float tmin, float tmax) {
    if (rd.y > -1e-4) return false;
    float t0 = max(tmin, (WAVE_TOP - ro.y) / rd.y);
    float t1 = min(min(tmax, (-WAVE_TOP - ro.y) / rd.y), SEA_R);
    if (!(t0 < t1)) return false;
    const int N = 14;
    for (int k = 1; k <= N; k++) {
        float u = float(k) / float(N);
        if (underSea(ro + rd * mix(t0, t1, u * u))) return true;
    }
    return false;
}
bool seaOccluded(vec3 ro, vec3 rd, float tmax) { return false; }
#endif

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
    float as = acos(clamp(dot(rd, F.sun.xyz), -1.0, 1.0));
    return pal(OVERLAY) * 0.8 + pal(ACCENT) * 0.010 * exp(-a / 0.5) * moonLight()
         + sunCol() * 0.012 * exp(-as / 0.5) * sunLight();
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
    // So does the sun, rays and all.
    if (sunLight() > 0.0) {
        float ds = length(desk - deskOfPano(panoOfDir(F.sun.xyz))) / (F.sun.w / F.pano.x);
        d *= smoothstep(1.8, 3.5, ds);
    }
    float amp = (0.45 + 2.0 * I) * (1.0 - calm()) * (1.0 + 0.5 * F.audio.x);
    float br = sin(F.slow.x) * (0.0018 + 0.007 * I) * (1.0 - calm());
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
        float tw = (0.8 + 0.2 * sin(onTwos() * (0.6 + 1.8 * h.x) + h.y * TAU)) * (1.0 + 0.6 * F.audio.z * h.x);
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
    // Phase: the disc is a sphere lit from where the real sun is (sky.rs),
    // with an inked terminator; the dark part keeps a trace of earthshine.
    float ci = 2.0 * F.moonx.x - 1.0, si = sqrt(max(1.0 - ci * ci, 0.0));
    vec3 sd = vec3(si * cos(F.moonx.y), si * sin(F.moonx.y), ci);
    float ld = dot(vec3(q, sqrt(max(1.0 - r * r, 0.0))), sd);
    float lw = 1.5 * pq * max(si, 0.2);
    c = mix(base * 0.06 + pal(SURFACE) * 0.4, c, smoothstep(-lw, lw, ld));
    c = mix(c, base * 0.35, line(abs(ld) / max(si * pq, 1e-5), 0.8) * 0.5 * step(0.05, si) * step(0.03, F.moonx.x));
    float limb = line(abs(r - (1.0 - 1.5 * pq)) / pq, 0.9);
    return mix(c, base * 0.4, limb * 0.8);
}

// The night sun: a flat blush disc, lighter inside an inked ring, with an
// inked limb, and round it a corona engraved in hairlines: seventy-odd
// rays of uneven length, thinning and fading outward, each slowly
// breathing, the whole turning about once in an hour and a half. No phase,
// no craters: nothing like the moon.
vec3 sunDisc(vec3 rd, float opx, out float cover) {
    cover = 0.0;
    vec3 L = F.sun.xyz;
    float R = F.sun.w;
    if (sunLight() <= 0.0 || dot(rd, L) < cos(2.4 * R)) return vec3(0);
    vec3 mx = normalize(cross(vec3(0, 1, 0), L)), my = cross(L, mx);
    vec2 q = vec2(dot(rd, mx), dot(rd, my)) / R;
    float r = length(q);
    float pq = opx / R;
    vec3 col = sunCol();
    vec3 ink = pal(BG) * 0.5 + col * 0.12;
    if (r < 1.0 + pq) {
        cover = 1.0 - smoothstep(1.0 - pq, 1.0 + pq, r);
        vec3 c = mix(col * 0.8, col * 0.55, smoothstep(0.6, 0.64, r));
        c = mix(c, ink, line(abs(r - 0.62) / pq, 0.8) * 0.8);
        return mix(c, ink, line(abs(r - (1.0 - 1.5 * pq)) / pq, 0.9) * 0.85);
    }
    // Whole turns per wrap of slow.y (and whole breaths per wrap of T()):
    // nothing jumps when either wraps.
    const float N = 72.0;
    float th = atan(q.y, q.x) + F.slow.y * TAU * 4.0 / 1024.0;
    float kc = floor(th * N / TAU);
    float amt = 0.0;
    for (int j = -1; j <= 1; j++) {
        float k = kc + float(j);
        vec3 h = hash33(vec3(mod(k, N), 5.1, 9.3 + float(F.info.z)));
        float a = (k + 0.5 + (h.x - 0.5) * 0.7) * TAU / N;
        float len = mix(0.18, 0.75, h.y * h.y) * (mod(k, 6.0) < 0.5 ? 1.5 : 1.0);
        len *= 1.0 + 0.15 * sin(T() * TAU * 16.0 / 1024.0 + h.z * TAU);
        float f = (r - 1.08) / len;
        if (f < 0.0 || f > 1.0) continue;
        float off = abs(th - a) * r / pq;  // pixels off the ray's axis
        float l = line(off, mix(0.7, 0.35, f)) * smoothstep(0.0, 0.08, f) * pow(1.0 - f, 1.5);
        amt = max(amt, l);
    }
    cover = amt;
    return col * 0.7;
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

// `rdStars`: the view before the warp, so the stars hold still.
vec3 sky(vec3 rd, vec3 rdStars, vec2 P, float opx) {
    float v = P.y;
    vec3 L = F.moon.xyz;
    float a = acos(clamp(dot(rd, L), -1.0, 1.0));
    vec3 c = pal(BG) * 0.9;
    c += pal(OVERLAY) * 0.6 * exp(-max(v, 0.0) / 0.09);
    c += pal(ACCENT) * (0.012 * exp(-a / 0.4) + 0.05 * exp(-max(a - F.moon.w, 0.0) / 0.035)) * moonLight();
    // The night sun: a blush glow round it and a warm band low on the horizon
    // beneath it; the sky stays night.
    if (sunLight() > 0.0) {
        float as = acos(clamp(dot(rd, F.sun.xyz), -1.0, 1.0));
        float dyaw = abs(mod(P.x - panoOfDir(F.sun.xyz).x + PI, TAU) - PI);
        c += sunCol() * (0.006 * exp(-as / 0.3) + 0.04 * exp(-max(as - F.sun.w, 0.0) / 0.035)) * sunLight();
        c += sunCol() * 0.012 * exp(-max(v, 0.0) / 0.035) * exp(-dyaw / 0.35) * sunLight();
    }

    // The sky turns: stars and Milky Way rotate about a pole low in the
    // north-west, one turn in about two hours (trails make them streak).
    vec3 rs = turnSky(rdStars);
    vec2 Ps = panoOfDir(rs);
    // Milky Way: a faint glow, fine grain and dark lanes, and many more small stars.
    float band = exp(-pow(dot(rs, milkyNormal()) / 0.08, 2.0));
    float lanes = smoothstep(0.48, 0.62, fbm2(Ps * 18.0 + 9.0, 3));
    float grain = vnoise(Ps / panoPx() * 0.5);
    c += pal(MUTED) * band * (1.0 - 0.8 * lanes) * (0.006 + 0.02 * grain * grain);
    float st = stars(Ps, opx, band * (1.0 - 0.6 * lanes));
    c += pal(FG) * 0.55 * st * smoothstep(-0.01, 0.04, v);

    c += shootingStar(P, opx);

    // The sun behind the moon (near new moon the crescent can cross it).
    float sc;
    vec3 sd = sunDisc(rd, opx, sc);
    c = mix(c, sd, sc);
    float cover;
    vec3 md = moonDisc(rd, opx, cover);
    return wisps(mix(c, md, cover), P, opx, cover);
}

// ------------------------------------------------------------------- sea
vec3 skyRefl(vec3 r, float opx) {
    return horizonColor(r);
}

// ------------------------------------------------------- bioluminescence
// Pink light in the water itself: patches of it drift on the swell, glow
// along the crests and hold slow sparks that swell and fade (never blink).
// Bass and beats in the music feed it.
float bioPatch(vec2 x) { return smoothstep(0.2, 0.75, snoise(vec3(x * 0.05, T() * 0.03 + 3.0))); }

vec3 bioGlow(vec3 p, float t, float opx) {
    float patchy = bioPatch(p.xz);
    if (patchy <= 0.0) return vec3(0);
    float crest = smoothstep(0.12, 0.45, p.y);
    float boost = 1.0 + 1.2 * F.audio.x + 0.8 * F.audio.w;
    // One spark at most per half-unit cell; sparks smaller than a pixel
    // spread to one and dim (the same light), so the far sea never sparkles.
    vec2 cell = floor(p.xz / 0.5);
    vec3 h = hash33(vec3(cell, 77.0 + float(F.info.z)));
    float sp = 0.0;
    if (h.z < 0.3) {
        vec2 cc = (cell + 0.2 + 0.6 * h.xy) * 0.5;
        float rs = 0.035, s = max(rs, 0.7 * t * opx);
        vec2 dv = p.xz - cc;
        float tw = pow(0.5 + 0.5 * sin(T() * (0.35 + 0.5 * h.x) + h.y * TAU), 3.0);
        sp = exp(-dot(dv, dv) / (2.0 * s * s)) * (rs * rs) / (s * s) * tw;
    }
    return pal(ACCENT) * patchy * (0.04 * crest + 0.6 * sp * (0.4 + crest)) * boost * (1.0 - calm());
}

// A light's road on the water: facets that mirror it (their slope against
// the half vector's), spread by the unresolved ripples and the disc's size,
// cut into two hard cels. Shaded facets mirror nothing.
vec3 lightRoad(vec3 c, vec3 rd, vec3 n, float var, vec4 L, float lit, float light, vec3 col) {
    if (light <= 0.0) return c;
    vec3 H = normalize(L.xyz - rd);
    vec2 dlt = -H.xz / H.y + n.xz / n.y;
    float v = var + L.w * L.w * 0.25;
    float g = exp(-dot(dlt, dlt) / (2.0 * v)) * lit;
    float band = smoothstep(0.10, 0.15, g);
    float core = smoothstep(0.5, 0.58, g);
    c = mix(c, col * 0.4, band * 0.65 * light);
    return mix(c, mix(col, pal(FG), 0.35) * 0.95, core * smoothstep(0.2, 0.6, light));
}

// The water's colour at one point: normal `n`, unresolved slope variance
// `var`, `litM`, `litS` = 0 where a crest shades it from the moon, the sun,
// `refl` = what the reflected ray sees.
vec3 water(vec3 rd, float t, vec3 n, float var, float litM, float litS, vec3 refl) {
    float cosv = max(dot(-rd, n), 0.0);
    float fres = 0.02 + 0.98 * pow(1.0 - cosv, 5.0);
    // Cel: faces turned to the moon or the sun a step lighter, unless a
    // crest shades them.
    float ml = moonLight(), sl = sunLight();
    float face = max(smoothstep(0.22, 0.27, dot(n, F.moon.xyz)) * litM * smoothstep(0.1, 0.4, ml),
                     smoothstep(0.22, 0.27, dot(n, F.sun.xyz)) * litS * smoothstep(0.1, 0.4, sl));
    vec3 deep = mix(pal(BG) * 0.75, mix(pal(BG), pal(SURFACE), 0.8), face);
    vec3 c = mix(deep, refl, clamp(fres * 1.15, 0.0, 1.0));

    // A pink road under the moon, a blush one under the sun.
    c = lightRoad(c, rd, n, var, F.sun, litS, sl, sunCol());
    c = lightRoad(c, rd, n, var, F.moon, litM, ml, pal(ACCENT));

    float haze = 1.0 - exp(-t / 1400.0);
    return mix(c, horizonColor(rd), haze * 0.85);
}

// Does the ray `off` pixels above P pass over the crest at p (to water much
// further away, or past the tiles)? It cannot meet water nearer than this
// pixel's own hit (this lower ray would have met it first), so it is traced
// from just before t: a short ray.
bool overCrest(vec3 ro, vec2 P, float off, float opx, vec3 p, float t) {
    vec3 rd2 = dirOf(P + vec2(0.0, off * opx));
    float tFlat = rd2.y < -1e-5 ? (p.y - ro.y) / rd2.y : 1e7;
    float edge = min(max(tFlat, t) * 1.12 + 0.15, SEA_R * 1.5);
    return !seaHit(ro, rd2, t * 0.95, edge);
}

// Ink just under a crest's silhouette, `d` pixels below it: a line about
// 1.3 px wide whose top edge sits on the silhouette, both edges ramped by
// the sub-pixel distance (antialiased without a ray from the far side).
float crestInk(float d) { return smoothstep(0.0, 0.7, d) * (1.0 - smoothstep(1.3, 2.1, d)); }

// A ray that met the geometric sea at t.
vec3 nearSea(vec3 ro, vec3 rd, float t, vec2 P, float opx) {
    vec3 p = ro + rd * t;
    vec3 hg = seaHG(p.xz);
    float fp = t * opx / max(-rd.y, 0.02);
    Ripple rp = ripples(p.xz, fp, 5);
    vec2 slope = hg.yz + rp.slope;
    vec3 n = normalize(vec3(-slope.x, 1.0, -slope.y));
    vec3 ng = normalize(vec3(-hg.y, 1.0, -hg.z));
    // Only one light casts crest shadows: the brighter of the moon and the
    // sun. Where they are close, a fixed per-pixel pattern picks, so the
    // shadows pass from one to the other over minutes, without a pop.
    float ml = moonLight(), sl = sunLight();
    float wS = smoothstep(0.35, 0.65, sl / max(sl + ml, 1e-4));
    bool toSun = hash12(floor(gl_FragCoord.xy) + 0.5) < wS;
    vec4 K = toSun ? F.sun : F.moon;
    vec3 L = K.xyz;

    // Shadow: one ray per pixel to one of two points across the light's
    // disc, in a checkerboard: at this resolution it reads as a soft penumbra.
    float lit = 1.0;
    if (F.info.x >= 1u) {
        vec3 mx = normalize(cross(vec3(0, 1, 0), L)), my = cross(L, mx);
        float k = float((uint(gl_FragCoord.x) + uint(gl_FragCoord.y)) & 1u) * 2.0 - 1.0;
        vec2 o = 0.7 * K.w * vec2(0.6, 0.8) * k;
        lit = seaOccluded(p + ng * 0.03, normalize(L + mx * o.x + my * o.y), 120.0) ? 0.0 : 1.0;
    }
    float litM = toSun ? 1.0 : lit, litS = toSun ? lit : 1.0;

    // Reflection: low rays can meet the back of the next wave.
    vec3 r = reflect(rd, n);
    vec3 refl;
    // Three rays fanned a little up and down: where the next wave starts to
    // block the sky the edge comes out soft instead of stepped.
    float t2 = -1.0;
    vec3 rs = r;
    rs.y = abs(rs.y);
    vec3 skyR = skyRefl(normalize(rs), opx);
    refl = vec3(0);
    for (int k = -1; k <= 1; k++) {
        vec3 rk = normalize(r + vec3(0.0, float(k) * 0.012, 0.0));
        float tk = (F.info.x >= 2u && rk.y < 0.2) ? traceSea(p + ng * 0.03, rk, 0.02, 30.0) : -1.0;
        if (k == 0) t2 = tk;
        if (tk > 0.0) {
            vec3 hg2 = seaHG((p + rk * tk).xz);
            vec3 r2 = reflect(rk, normalize(vec3(-hg2.y, 1.0, -hg2.z)));
            r2.y = abs(r2.y);
            refl += mix(skyRefl(normalize(r2), opx), pal(BG) * 0.75, 0.5) / 3.0;
        } else {
            refl += skyR / 3.0;
        }
    }
    vec3 c = water(rd, t, n, rp.var, litM, litS, refl);
    c += bioGlow(p, t, opx);

    // Ink along the crests, antialiased: if a ray 2.2 px higher passes over
    // this crest, bisect for where its silhouette is (to a tenth of a pixel)
    // and ink by that distance.
    if (t < 270.0 && overCrest(ro, P, 2.2, opx, p, t)) {
        float lo = 0.0, hi = 2.2;
        for (int k = 0; k < 5; k++) {
            float m = 0.5 * (lo + hi);
            if (overCrest(ro, P, m, opx, p, t)) hi = m; else lo = m;
        }
        float near = 1.0 - smoothstep(120.0, 260.0, t);
        c = mix(c, mix(pal(MUTED), pal(FG), 0.25) * 0.5, crestInk(0.5 * (lo + hi)) * near * 0.85);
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
    return water(rd, t, n, rp.var, 1.0, 1.0, skyRefl(normalize(r), opx));
}

// ----------------------------------------------------------------- roses
// A star brightens and turns pink, blooms into a rose, falls, lands on the
// sea with a few rings, floats on the waves (bobbing, mirrored, hidden by
// nearer crests) drifting toward the eye, and sinks. One may start every
// slot; the pattern differs every 1024 s cycle.
const float ROSE_SLOT = 10.24;  // 100 slots per cycle
const float ROSE_LIFE = 110.0;
const float ROSE_LAND = 23.0;

// World units per rose unit (a rose is about a unit across).
const float ROSE_SCALE = 0.55;

struct Rose {
    bool on;
    float age;
    vec2 sky;     // where the star was (pano)
    vec2 at;      // where the rose's base is drawn now (pano)
    float size;   // pano units per rose unit
    float open;
    float alpha;
    float landed;
    float dist;   // eye to the rose (once on the water)
    vec3 W;       // its base in the world (once on the water)
    vec2 w0;      // where it landed (sea xz)
    mat3 R;       // rose -> view (x right, y up, z toward the eye)
    mat3 Rm;      // the same seen in the water (from below)
    vec2 wd;      // the warp's displacement at the rose (desk mm)
};

mat3 rotX(float a) { float c = cos(a), s = sin(a); return mat3(1, 0, 0, 0, c, s, 0, -s, c); }
mat3 rotY(float a) { float c = cos(a), s = sin(a); return mat3(c, 0, -s, 0, 1, 0, s, 0, c); }
mat3 rotZ(float a) { float c = cos(a), s = sin(a); return mat3(c, s, 0, -s, c, 0, 0, 0, 1); }

Rose rose(int j) {
    Rose s;
    s.on = false;
    float k = floor(T() / ROSE_SLOT) - float(j);
    float slot = mod(k, 100.0), cycle = F.knobs.w + floor(k / 100.0);
    vec3 h = hash33(vec3(slot, cycle, 41.0 + float(F.info.z)));
    if (h.x > 0.9) return s;
    vec3 h2 = hash33(h * 91.7 + 3.0);
    s.age = T() - (k * ROSE_SLOT + h.y * 8.0);
    if (s.age < 0.0 || s.age > ROSE_LIFE) return s;
    s.on = true;

    // Where it lands, spread evenly along the whole desk: consecutive roses
    // step by the golden ratio through the monitors' usable widths laid end
    // to end (so the wide monitor gets the most). A side that meets another
    // monitor keeps 18% clear (the bezel is a blind spot), an outer side 6%.
    // Depth: 16-55 units out (never right under the eye), down to just
    // above the monitor's bottom edge.
    int n = max(int(F.info.w), 1);
    float total = 0.0;
    for (int i = 0; i < n; i++) {
        float w = F.outs[i].z - F.outs[i].x;
        total += w * (1.0 - (i > 0 ? 0.18 : 0.06) - (i < n - 1 ? 0.18 : 0.06));
    }
    // (Each cycle starts the sequence at a hashed offset: the cycle number
    // itself is far too big to multiply in 32-bit floats on a real clock.)
    float pick = fract(slot * 0.6180339887 + hash33(vec3(cycle, 7.0, float(F.info.z))).x) * total;
    vec4 o = F.outs[0];
    float x0 = 0.0, x1 = 1.0;
    for (int i = 0; i < n; i++) {
        vec4 oi = F.outs[i];
        float w = oi.z - oi.x;
        float a = oi.x + w * (i > 0 ? 0.18 : 0.06), b = oi.z - w * (i < n - 1 ? 0.18 : 0.06);
        o = oi; x0 = a; x1 = b;
        if (pick <= b - a) break;
        pick -= b - a;
    }
    vec2 sz = o.zw - o.xy;
    float hz = F.pano.z;
    float yNear = min(o.w - 0.04 * sz.y, hz + F.pano.w / 16.0 / F.pano.x);
    float yFar = min(hz + F.pano.w / 55.0 / F.pano.x, yNear);
    vec2 land = vec2(x0 + clamp(pick, 0.0, x1 - x0), mix(yFar, yNear, h2.x));
    vec2 Pl = panoOf(land);
    float D = F.pano.w / max(-Pl.y, 1e-3);
    s.w0 = D * vec2(sin(Pl.x), cos(Pl.x));
    vec2 sky = vec2(
        clamp(land.x + (h2.z - 0.5) * 0.3 * sz.x, x0, x1),
        mix(o.y + 0.15 * sz.y, min(hz - 0.1 * sz.y, o.w - 0.25 * sz.y), h.y));
    // Not on the moon: step aside, still inside the band.
    vec2 md = deskOfPano(panoOfDir(F.moon.xyz));
    float mr = F.moon.w / F.pano.x;
    if (length(sky - md) < 2.5 * mr) {
        float side = sky.x < md.x ? -1.0 : 1.0;
        sky.x = clamp(md.x + side * 2.5 * mr, x0, x1);
        if (length(sky - md) < 2.5 * mr) sky.y = max(o.y + 0.1 * sz.y, md.y - 2.5 * mr);
    }
    // Nor on the sun and its rays.
    if (sunLight() > 0.0) {
        vec2 sd = deskOfPano(panoOfDir(F.sun.xyz));
        float sr = 3.0 * F.sun.w / F.pano.x;
        if (length(sky - sd) < sr) {
            float side = sky.x < sd.x ? -1.0 : 1.0;
            sky.x = clamp(sd.x + side * sr, x0, x1);
            if (length(sky - sd) < sr) sky.y = max(o.y + 0.1 * sz.y, sd.y - sr);
        }
    }
    s.sky = panoOf(sky);

    // Afloat it sways a little sideways and rides the real waves: its base
    // sits just under the surface, and it sinks at the end.
    vec2 w = s.w0 + vec2(s.w0.y, -s.w0.x) / D * 0.4 * sin(max(s.age - ROSE_LAND, 0.0) * 0.12);
    vec3 hg = seaHG(w);
    float sink = smoothstep(ROSE_LIFE - 14.0, ROSE_LIFE, s.age);
    s.W = vec3(w.x, hg.x - 0.06 - 0.7 * sink, w.y);
    vec3 ro = vec3(0.0, F.pano.w, 0.0);
    s.dist = length(s.W - ro);
    vec2 Pw = panoOfDir(normalize(s.W - ro));

    float u = clamp((s.age - 7.0) / (ROSE_LAND - 7.0), 0.0, 1.0);
    float ux = u * u * (3.0 - 2.0 * u);
    float uy = pow(u, 1.5);
    s.at = vec2(mix(s.sky.x, Pw.x, ux), mix(s.sky.y, Pw.y, uy));
    s.at.x += 0.035 * sin(u * TAU * 1.3 + h.z * 6.0) * sin(PI * u);
    s.size = mix(0.016, ROSE_SCALE / s.dist, ux) * mix(0.3, 1.0, smoothstep(3.0, 7.0, s.age));
    s.open = smoothstep(3.0, 7.0, s.age);
    s.landed = smoothstep(ROSE_LAND - 0.2, ROSE_LAND + 0.2, s.age);
    s.alpha = 1.0 - smoothstep(ROSE_LIFE - 8.0, ROSE_LIFE, s.age);

    // Orientation. In the air it tumbles; afloat it rocks with the slope of
    // the water under it, tipped toward the eye so the cup shows.
    float spinA = h.y * TAU + s.age * 0.5;
    float pitchA = 0.5 + 0.45 * sin(s.age * 0.7 + h.z * 5.0);
    float rollA = 0.45 * sin(s.age * 0.9 + h.x * 7.0);
    vec2 fwd = normalize(w), right = vec2(fwd.y, -fwd.x);
    float spinW = h.y * TAU + 0.03 * s.age;
    float pitchW = 0.42 - 1.6 * atan(dot(hg.yz, fwd));
    float rollW = -1.6 * atan(dot(hg.yz, right));
    float lt = s.landed;
    float spin = mix(spinA, spinW, lt), pitch = mix(pitchA, pitchW, lt), roll = mix(rollA, rollW, lt);
    s.R = rotX(pitch) * rotZ(roll) * rotY(spin);
    s.Rm = rotX(-pitch) * rotZ(roll) * rotY(spin);
    vec2 cd = deskOfPano(s.at);
    s.wd = warp(cd, deskOfPano(panoOfDir(F.moon.xyz))) - cd;
    return s;
}

// Roses alive at once at most: ROSE_LIFE / ROSE_SLOT, rounded up, plus the
// start jitter. They are the same for every pixel, so a tiny pass works
// them out once a frame (ROSE_PASS: this shader again, one texel per vec4
// of a rose, one row per rose) and the scene fetches them.
const int ROSES = 12;
// Texels per rose: its state (10), then its petals seen directly and in the
// water (petalFrame: 4 each).
const int ROSE_W = 10 + 8 * 18;

#ifdef ROSE_PASS
vec4 roseTexel(Rose s, int k) {
    switch (k) {
    case 0: return vec4(s.on ? 1.0 : 0.0, s.age, s.sky);
    case 1: return vec4(s.at, s.size, s.open);
    case 2: return vec4(s.alpha, s.landed, s.dist, s.W.x);
    case 3: return vec4(s.W.yz, s.w0);
    case 4: return vec4(s.R[0], s.wd.x);
    case 5: return vec4(s.R[1], s.wd.y);
    case 6: return vec4(s.R[2], 0.0);
    case 7: return vec4(s.Rm[0], 0.0);
    case 8: return vec4(s.Rm[1], 0.0);
    default: return vec4(s.Rm[2], 0.0);
    }
}
#else
// The roses pass's image, copied into a uniform block (gpu.rs): row j, texel k.
layout(std430, set = 0, binding = 6) readonly buffer Roses { vec4 rv[]; };
vec4 roseV(int k, int j) { return rv[j * ROSE_W + k]; }

Rose roseAt(int j) {
    Rose s;
    vec4 v0 = roseV(0, j);
    s.on = v0.x > 0.5;
    if (!s.on) return s;
    vec4 v1 = roseV(1, j), v2 = roseV(2, j);
    vec4 v3 = roseV(3, j), v4 = roseV(4, j);
    vec4 v5 = roseV(5, j), v6 = roseV(6, j);
    s.age = v0.y; s.sky = v0.zw;
    s.at = v1.xy; s.size = v1.z; s.open = v1.w;
    s.alpha = v2.x; s.landed = v2.y; s.dist = v2.z;
    s.W = vec3(v2.w, v3.xy); s.w0 = v3.zw;
    s.R = mat3(v4.xyz, v5.xyz, v6.xyz);
    s.wd = vec2(v4.w, v5.w);
    return s;
}

// The mirrored orientation: fetched only where the reflection is drawn.
mat3 roseRm(int j) {
    return mat3(roseV(7, j).xyz, roseV(8, j).xyz,
                roseV(9, j).xyz);
}
#endif

// The petals (17 round the cup, then the leaf): ROSE_PASS works out each
// one's plane for a rose turned by R, as rose3D needs it: depth t and the
// in-plane s, w as affine functions of the view-plane position q, their
// screen gradients, the half-axes, and the light on its face. A zero
// half-axis marks a petal seen edge-on (skipped).
const int PETALS = 18;
#ifdef ROSE_PASS
vec4 petalFrame(int n, mat3 R, float open, vec3 Lv, int comp) {
    const int COUNT[4] = int[](5, 5, 4, 3);
    const int FIRST[5] = int[](0, 5, 10, 14, 17);
    const float PR[4] = float[](0.5, 0.42, 0.34, 0.26);
    const float CD[4] = float[](0.36, 0.26, 0.16, 0.07);
    const float BY[4] = float[](0.0, 0.07, 0.14, 0.2);
    const float LEAN[4] = float[](1.2, 0.85, 0.52, 0.25);
    int i = n < 5 ? 0 : n < 10 ? 1 : n < 14 ? 2 : n < 17 ? 3 : 4;
    int j = n - FIRST[i];
    vec3 c, tng, u;
    float A, B;
    if (i < 4) {
        float phi = (float(j) + 0.5 * float(i)) * TAU / float(COUNT[i]) + 0.37 * float(i);
        vec3 radial = vec3(cos(phi), 0.0, sin(phi));
        tng = vec3(-sin(phi), 0.0, cos(phi));
        float lean = LEAN[i] * mix(0.2, 1.0, open);
        u = radial * sin(lean) + vec3(0, cos(lean), 0);
        float pr = PR[i] * mix(0.6, 1.0, open);
        c = radial * CD[i] * mix(0.35, 1.0, open) + vec3(0, BY[i], 0) + u * pr * 0.85;
        A = pr * 1.05;
        B = pr;
    } else {
        // The leaf, off the stem.
        tng = normalize(vec3(0.3, 0.0, 1.0));
        u = normalize(vec3(0.8, 0.5, -0.24));
        c = vec3(0.05, -0.75, 0.04) + u * 0.32;
        A = 0.13;
        B = 0.34;
    }
    mat3 Rt = transpose(R);
    vec3 dl = Rt * vec3(0, 0, -1), ez = -dl;
    vec3 ex = Rt * vec3(1, 0, 0), ey = Rt * vec3(0, 1, 0);
    vec3 np = cross(tng, u);
    float dn = dot(dl, np);
    if (abs(dn) < 1e-4) return vec4(0);
    // The view ray at q starts at ol = q.x ex + q.y ey + 4 ez; it meets the
    // petal's plane at t = dot(c - ol, np) / dn, at rel = ol + dl t - c.
    vec3 T = vec3(dot(c, np) - 4.0 * dot(ez, np), -dot(ex, np), -dot(ey, np)) / dn;
    vec3 S = vec3(4.0 * dot(ez, tng) - dot(c, tng), dot(ex, tng), dot(ey, tng)) + T * dot(dl, tng);
    vec3 W = vec3(4.0 * dot(ez, u) - dot(c, u), dot(ex, u), dot(ey, u)) + T * dot(dl, u);
    vec3 Px = ex - dl * dot(ex, np) / dn, Py = ey - dl * dot(ey, np) / dn;
    vec3 nf = dn < 0.0 ? np : -np;
    switch (comp) {
    case 0: return vec4(T, A);
    case 1: return vec4(S, B);
    case 2: return vec4(W, dot(nf, Rt * Lv));
    default: return vec4(dot(Px, tng), dot(Px, u), dot(Py, tng), dot(Py, u));
    }
}
#endif

#ifndef ROSE_PASS
// The rose as an object: petals are discs in their own planes round a cup
// (outer ones splayed, inner ones upright), a closed heart, and while it is
// in the air a stem and a leaf. For each pixel the view ray (orthographic:
// a rose is small) is intersected with every petal; the nearest wins, the
// one behind shows through its antialiased edge, and ink follows the
// nearest petal's rim. Cel light from the moon (`Lv`, view space): faces
// toward it in a lighter tone, petals lit from behind glow toward the lip.
// `q`: view-plane position in rose units, `px`: rose units per pixel.
// Returns colour and cover; `zv` is the nearest hit's view depth (toward
// the eye, rose units).
vec4 rose3D(vec2 q, int base, mat3 R, float open, float px, float stem, vec3 Lv, out float zv) {
    zv = -1e3;
    if (length(q) > 3.2) return vec4(0);
    mat3 Rt = transpose(R);
    vec3 dl = Rt * vec3(0, 0, -1);
    vec3 ol = Rt * vec3(q, 4.0);
    vec3 ex = Rt * vec3(1, 0, 0), ey = Rt * vec3(0, 1, 0);
    vec3 Ll = Rt * Lv;
    vec3 acc = pal(ACCENT);
    vec3 ink = pal(BG) * 0.45;
    float finer = smoothstep(30.0, 70.0, 1.0 / px);

    float t1 = 1e9, t2 = 1e9, a1 = 0.0, a2 = 0.0, e1 = 1e3;
    vec3 c1 = vec3(0), c2 = vec3(0);
    // Each petal's plane is worked out once a frame (petalFrame): its depth
    // and in-plane coordinates are affine in q, the rest is constant.
    for (int n = 0; n < PETALS; n++) {
        if (n == PETALS - 1 && stem <= 0.0) break;
        int at = base + 4 * n;
        vec4 pa = rv[at], pb = rv[at + 1], pc = rv[at + 2], pg = rv[at + 3];
        float A = pa.w, B = pb.w, ndl = pc.w;
        if (A == 0.0) continue;
        int i = n < 5 ? 0 : n < 10 ? 1 : n < 14 ? 2 : n < 17 ? 3 : 4;
        float t = pa.x + pa.y * q.x + pa.z * q.y;
        float s = pb.x + pb.y * q.x + pb.z * q.y, w = pc.x + pc.y * q.x + pc.z * q.y;
        // The lip comes to a soft point.
        float Bt = B * (1.0 + 0.12 * smoothstep(0.2, 1.0, w / B) * max(1.0 - abs(s) / A, 0.0));
        float f = length(vec2(s / A, w / Bt));
        vec2 gf = vec2(s / (A * A), w / (Bt * Bt)) / max(f, 1e-4);
        vec2 gs = vec2(gf.x * pg.x + gf.y * pg.y, gf.x * pg.z + gf.y * pg.w);
        float gpx = max(length(gs) * px, 1e-5);
        float edge = (1.0 - f) / gpx;
        if (edge < -1.5) continue;
        float cov = clamp(edge + 0.5, 0.0, 1.0);
        vec3 col;
        if (i < 4) {
            float layer = pow(0.82, float(i));
            col = mix(acc * 0.42, acc * 0.82, smoothstep(0.02, 0.1, ndl)) * layer;
            // Lit from behind: the petal glows toward its lip.
            col += acc * 0.4 * smoothstep(0.05, 0.35, -ndl) * smoothstep(0.45, 1.0, f);
            // The rolled lip: a light stroke just inside the top edge.
            float lip = (0.86 - f) / gpx;
            col = mix(col, mix(acc, pal(FG), 0.5) * 0.9,
                      line(abs(lip), 0.7) * smoothstep(0.25, 0.7, w / Bt) * finer * 0.8);
        } else {
            col = mix(pal(SURFACE), pal(RAISED), smoothstep(0.0, 0.1, ndl));
            col = mix(col, pal(MUTED) * 0.6, line(abs(s) / (gpx * A), 0.5) * step(0.0, w) * finer);
        }
        if (t < t1) {
            t2 = t1; c2 = c1; a2 = a1;
            t1 = t; c1 = col; a1 = cov; e1 = edge;
        } else if (t < t2) {
            t2 = t; c2 = col; a2 = cov;
        }
    }
    // The heart: a closed bud with a spiral seam.
    vec3 cs = vec3(0.0, 0.2 + 0.06 * open, 0.0);
    float rH = 0.14 * mix(0.8, 1.0, open);
    vec3 oc = ol - cs;
    float b = dot(oc, dl);
    float perp = sqrt(max(dot(oc, oc) - b * b, 0.0));
    float eH = (rH - perp) / px;
    if (eH > -1.5) {
        float tH = -b - sqrt(max(rH * rH - perp * perp, 0.0));
        vec3 hp = ol + dl * tH - cs;
        float s = (1.0 - hp.y / rH) * 1.5 - atan(hp.z, hp.x) / TAU;
        float arm = min(fract(s), 1.0 - fract(s)) * rH / 1.5 / px;
        vec3 col = mix(acc * 0.3, ink, line(arm, 0.7) * finer);
        col += acc * 0.25 * smoothstep(0.0, 0.4, dot(normalize(hp), Ll));
        float cov = clamp(eH + 0.5, 0.0, 1.0);
        if (tH < t1) {
            t2 = t1; c2 = c1; a2 = a1;
            t1 = tH; c1 = col; a1 = cov; e1 = eH;
        } else if (tH < t2) {
            t2 = tH; c2 = col; a2 = cov;
        }
    }
    vec3 col = mix(c2, c1, a1);
    float alpha = a1 + (1.0 - a1) * a2;
    // Ink on the nearest rim: heavier where nothing of the rose is behind.
    float inkL = line(abs(e1), a2 > 0.5 ? 0.75 : 1.3);
    col = mix(col, ink, inkL * 0.95);
    alpha = max(alpha, inkL);

    // The stem, behind it all, while it falls.
    if (stem > 0.0 && alpha < 1.0) {
        float d = 1e3;
        vec2 prev = (R * vec3(0.0, 0.05, 0.0)).xy;
        for (int k = 1; k <= 4; k++) {
            float fk = float(k);
            vec2 cur = (R * vec3(0.06 * sin(fk * 1.1) * fk * 0.3, 0.05 - fk * 0.5, 0.03 * fk)).xy;
            vec2 pa = q - prev, ba = cur - prev;
            d = min(d, length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0)));
            prev = cur;
        }
        float l = line(d / px, 1.1) * stem;
        col = mix(pal(MUTED) * 0.7, col, alpha);
        alpha = alpha + (1.0 - alpha) * l;
    }
    zv = 4.0 - t1;
    return vec4(col, alpha);
}
#endif

// The light as seen from the rose, in view space: mostly behind it. The
// moon's, or the sun's where that is the brighter (moving smoothly between).
vec3 roseLight(vec2 at) {
    float ml = moonLight(), sl = sunLight();
    vec2 m = mix(panoOfDir(F.moon.xyz), panoOfDir(F.sun.xyz), smoothstep(0.35, 0.65, sl / max(sl + ml, 1e-4)));
    float dy = m.x - at.x;
    return normalize(vec3(sin(dy), 0.3 + (m.y - at.y), -cos(dy)));
}

#ifndef ROSE_PASS
// `deskRaw`: this pixel before the warp. The warp moves each rose as a
// whole (by its displacement at the rose) instead of shearing it.
vec3 roses(vec3 c, vec2 Pw, vec2 deskRaw, vec2 moonDesk, bool raw, float opx, float depth, bool onSea, vec3 hp) {
    vec3 ro = vec3(0.0, F.pano.w, 0.0);
    for (int j = 0; j < ROSES; j++) {
        Rose s = roseAt(j);
        if (!s.on) continue;
        // Most pixels are nowhere near this rose (with its sparkles and
        // reflection), its star or its rings: skip them early. `slack`
        // covers the warp.
        {
            vec2 Pr = panoOf(deskRaw);
            float slack = 10.0 * F.pano.x + 2.0 * opx;
            vec2 dr = abs(Pr - s.at);
            bool body = s.open > 0.0 && max(dr.x, dr.y) < 3.6 * s.size + slack;
            bool star = s.age < 6.5 && length(Pr - s.sky) < 60.0 * opx + slack;
            bool rings = onSea && s.landed > 0.0 && length(hp.xz - s.W.xz) < 2.2;
            if (!(body || star || rings)) continue;
        }
        vec2 P = raw ? panoOf(deskRaw) : panoOf(deskRaw + s.wd);

        // The star it was: brightens, turns pink, gives way to the bloom.
        float sb = smoothstep(0.0, 2.5, s.age) * (1.0 - smoothstep(4.0, 6.5, s.age));
        if (sb > 0.0) {
            vec2 d = (P - s.sky) / opx;
            float glow = exp(-dot(d, d) / 3.0) + 0.25 * exp(-length(d) / 5.0);
            float rays = exp(-abs(d.x) / 0.8) * exp(-abs(d.y) / 9.0) + exp(-abs(d.y) / 0.8) * exp(-abs(d.x) / 9.0);
            c += mix(pal(FG), pal(ACCENT), smoothstep(1.0, 4.0, s.age)) * sb * (glow + 0.4 * rays);
        }

        // On the water (in perspective): rings where it landed, then small
        // ones running off its rim as it rocks.
        if (onSea && s.landed > 0.0) {
            float dd = length(hp.xz - s.W.xz);
            // Bioluminescence: a burst of light where it lands, then a faint
            // pool round it while it floats.
            float boost = 1.0 + 1.2 * F.audio.x + 0.8 * F.audio.w;
            float sinceL = s.age - ROSE_LAND;
            if (sinceL > 0.0 && sinceL < 6.0) {
                float rr = 0.4 + 0.35 * sinceL;
                c += pal(ACCENT) * 0.3 * exp(-dd * dd / (rr * rr)) * pow(1.0 - sinceL / 6.0, 2.0) * boost;
            }
            c += pal(ACCENT) * 0.07 * exp(-dd * dd / (1.4 * ROSE_SCALE * ROSE_SCALE)) * s.landed * s.alpha * boost;
            vec3 rdh = normalize(hp - ro);
            float fpw = length(hp - ro) * opx / max(-rdh.y, 0.02);
            float since = s.age - ROSE_LAND;
            for (int m = 0; m < 3; m++) {
                float R = 0.32 * (since - float(m) * 0.6);
                if (R <= 0.0 || since > 5.0) continue;
                float l = 1.0 - smoothstep(0.04, 0.04 + 1.2 * fpw, abs(dd - R));
                c = mix(c, pal(ACCENT) * 0.55, l * (1.0 - since / 5.0) * 0.7);
                c += pal(ACCENT) * 0.25 * l * (1.0 - since / 5.0);
            }
            for (int m = 0; m < 2; m++) {
                float ph = fract(s.age * 0.3 + float(m) * 0.5);
                float R = ROSE_SCALE * (0.75 + 0.9 * ph);
                float l = 1.0 - smoothstep(0.02, 0.02 + 1.2 * fpw, abs(dd - R));
                c = mix(c, mix(pal(MUTED), pal(ACCENT), 0.7) * 0.55, l * (1.0 - ph) * 0.5 * s.alpha * s.landed);
            }
        }

        if (s.open <= 0.0) continue;
        vec2 q = (P - s.at) / s.size;

        // Its reflection: the rose seen from below, mirrored about the
        // waterline and pulled sideways in slow bands by the swell. Smooth
        // in space and time, so it never shimmers.
        if (onSea && s.landed > 0.0 && q.y < 0.0 && q.y > -3.0) {
            float dn = -q.y;
            vec2 qm = vec2(q.x + 0.09 * dn * sin(dn * 7.0 - T() * 1.7 + float(j)), dn * 1.08);
            float zm;
            vec4 m = rose3D(qm, ROSE_W * j + 10 + 4 * PETALS, roseRm(j), s.open, opx / s.size, 0.0, roseLight(s.at), zm);
            float band = 0.65 + 0.35 * sin(dn * 16.0 - T() * 1.3 + float(j) * 2.0);
            float a = m.a * band * 0.5 * exp(-dn * 0.9) * s.landed * s.alpha;
            // Hidden by a crest in front of the rose, like the rose.
            a *= smoothstep(-0.6, -0.3, depth - s.dist);
            c = mix(c, m.rgb * 0.75, a);
        }
        float zv;
        vec4 rh = rose3D(q, ROSE_W * j + 10, s.R, s.open, opx / s.size, 1.0 - s.landed, roseLight(s.at), zv);
        float a = rh.a * s.alpha;
        // Afloat: what is under the actual surface is hidden (in the world,
        // over about a pixel, so the waterline is clean and steady), and so
        // is what a crest well in front covers.
        if (s.landed > 0.0 && a > 0.0) {
            vec3 toEye = normalize(ro - s.W);
            vec3 rgt = normalize(cross(vec3(0, 1, 0), toEye));
            vec3 up = cross(toEye, rgt);
            vec3 Wp = s.W + ROSE_SCALE * (rgt * q.x + up * q.y + toEye * zv);
            float pw = s.dist * opx;
            float under = seaH(Wp.xz) - Wp.y;
            float keep = 1.0 - smoothstep(-pw, pw, under);
            float roseDepth = s.dist - zv * ROSE_SCALE;
            keep *= smoothstep(-0.6, -0.3, depth - roseDepth);
            a *= mix(1.0, keep, s.landed);
        }
        c = mix(c, rh.rgb, a);

        // Sparkles round a bloom, twinkling on twos (big enough flowers only).
        if (s.size / opx > 30.0) {
            for (int m = 0; m < 3; m++) {
                vec3 hm = hash33(vec3(float(j), float(m), floor(T() / 2.5)));
                vec2 sp = s.at + (hm.xy * 2.0 - 1.0) * s.size * vec2(1.5, 1.0) + vec2(0.0, 0.4 * s.size);
                float tw = pow(sin(PI * fract(T() / 2.5 + hm.z)), 3.0) * step(0.5, fract(onTwos() * 6.0 + hm.z));
                vec2 dd = abs(P - sp) / opx;
                float star = exp(-dd.x / 0.7) * exp(-dd.y / 5.0) + exp(-dd.y / 0.7) * exp(-dd.x / 5.0);
                c += mix(pal(FG), pal(ACCENT), 0.5) * star * tw * 0.5 * s.alpha * s.open;
            }
        }
    }
    return c;
}
#endif

// Crest lines further out, where the ray-traced ink fades: dashes along the
// crests of the two long swells, in perspective on the water, until crests
// come closer together than a few pixels. On the moon's road they catch its
// light. Called in uniform control flow (screen derivatives).
vec3 crestDashes(vec3 c, vec3 p, vec3 rd, float t, vec2 P) {
    float amt = 0.0;
    for (int i = 0; i < 2; i++) {
        vec4 w = GEOW[i];
        float k = TAU / w.x;
        vec2 dir = vec2(-sin(w.z), -cos(w.z));
        float ph = k * dot(dir, p.xz) - waveOm(k) * T() + w.w;
        float fw = max(fwidth(ph), 1e-5);
        float dph = abs(mod(ph - 0.5 * PI + PI, TAU) - PI);
        float l = line(dph / fw, 0.6);
        // Broken into dashes along the crest, drifting slowly.
        float along = dot(vec2(-dir.y, dir.x), p.xz) / (w.x * 0.9);
        l *= smoothstep(0.42, 0.5, vnoise(vec2(along * 2.0 + T() * 0.05, floor((ph - 0.5 * PI) / TAU + 0.5) * 3.7 + float(i) * 11.0)));
        float spacing = TAU / fw;
        l *= smoothstep(4.0, 9.0, spacing);
        amt = max(amt, l * (i == 0 ? 1.0 : 0.6));
    }
    // Where the ray-traced ink still works, leave the crests to it.
    amt *= smoothstep(70.0, 180.0, t);
    vec2 mp = panoOfDir(F.moon.xyz);
    float road = exp(-pow((P.x - mp.x) / (0.03 + 1.6 * abs(rd.y)), 2.0));
    road *= moonLight();
    vec3 lc = mix(mix(pal(MUTED), pal(FG), 0.25) * 0.5, mix(pal(ACCENT), pal(FG), 0.3) * 0.9, road);
    if (sunLight() > 0.0) {
        vec2 sp = panoOfDir(F.sun.xyz);
        float sroad = exp(-pow((P.x - sp.x) / (0.03 + 1.6 * abs(rd.y)), 2.0)) * sunLight();
        lc = mix(lc, mix(sunCol(), pal(FG), 0.3) * 0.9, sroad);
    }
    // Far crests in a glowing patch carry its colour.
    lc = mix(lc, pal(ACCENT) * 0.7, bioPatch(p.xz) * 0.55 * (1.0 + 0.5 * F.audio.x));
    return mix(c, lc, amt * 0.8);
}

// ------------------------------------------------------- window ripples
// A window that closed, was minimised or moved away leaves ripples on the
// sea below where it stood (above the horizon: out on the water beneath
// it): ink rings running outwards, their crests lit by the glowing water.
vec3 windowRipples(vec3 c, vec3 hp, vec3 ro, float opx) {
    for (int i = 0; i < 4; i++) {
        vec4 r = F.ripples[i];
        if (r.w <= 0.0 || r.z >= 12.0) continue;
        vec2 Pp = panoOf(r.xy);
        float v = min(Pp.y, -F.pano.w / 45.0);
        float D = F.pano.w / -v;
        vec2 W = D * vec2(sin(Pp.x), cos(Pp.x));
        float dd = length(hp.xz - W);
        float speed = 1.3 * sqrt(D / 15.0);
        if (dd > speed * r.z + 1.0) continue;
        vec3 rdh = normalize(hp - ro);
        float fpw = length(hp - ro) * opx / max(-rdh.y, 0.02);
        float fade = r.w * pow(1.0 - r.z / 12.0, 2.0);
        for (int m = 0; m < 4; m++) {
            float age = r.z - float(m) * 0.45;
            if (age <= 0.0) continue;
            float l = 1.0 - smoothstep(0.03, 0.03 + 1.2 * fpw, abs(dd - speed * age));
            float k = fade * (1.0 - 0.2 * float(m));
            c = mix(c, mix(pal(MUTED), pal(FG), 0.3) * 0.6, l * k * 0.6);
            c += pal(ACCENT) * l * k * 0.25 * (1.0 + F.audio.x);
        }
    }
    return c;
}

// ------------------------------------------------------------------ main
#ifdef ROSE_PASS
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    Rose s = rose(at.y);
    if (at.x < 10) { outColor = roseTexel(s, at.x); return; }
    if (!s.on) { outColor = vec4(0); return; }
    int k = at.x - 10, o = k / (4 * PETALS);
    outColor = petalFrame((k % (4 * PETALS)) / 4, o == 0 ? s.R : s.Rm, s.open, roseLight(s.at), k % 4);
}
#elif defined(FIELD_PASS)
// The slow fields, one texel per 8x8 output pixels (they change over
// hundreds): the warp's displacement (desk mm), and the composite's hue
// drift and snow-cluster noise. The passes that use them filter bilinearly.
void main() {
    vec2 desk = deskOf(vuv * F.res.xy);
    vec2 md = deskOfPano(panoOfDir(F.moon.xyz));
    outColor = vec4(warp(desk, md) - desk, snoise(vec3(desk / 400.0, F.slow.y * 0.3)),
                    snoise(vec3(desk / 40.0, T() * 0.25)));
}
#else
void main() {
    vec2 outPx = gl_FragCoord.xy * F.res.xy * F.sres.zw;
    vec2 desk = deskOf(outPx);
    vec3 L = F.moon.xyz;
    vec2 moonDesk = deskOfPano(panoOfDir(L));
    bool raw = F.info.y == 1u;
    vec2 deskRaw = desk;
    if (!raw) desk += textureLod(fieldTex, gl_FragCoord.xy * F.sres.zw, 0.0).xy;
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
        c = sky(rd, raw ? rd : dirOf(panoOf(deskRaw)), P, opx);
        onSea = false;
    }
    // The horizon, one hairline across every monitor.
    c += pal(MUTED) * 0.06 * line(abs(P.y) / opx, 0.7);

    if (onSea) c = crestDashes(c, ro + rd * depth, rd, depth, P);
    c = roses(c, P, deskRaw, moonDesk, raw, opx, depth, onSea, ro + rd * min(depth, 1e5));
    if (onSea) c = windowRipples(c, ro + rd * min(depth, 1e5), ro, opx);

    // Form constant: rings around the moon, flowing inward; a trace of them
    // always, strong in episodes.
    if (!raw) {
        float r = length(desk - moonDesk) / (F.moon.w / F.pano.x);
        float rings = cos(TAU * 4.0 * log(max(r, 1e-3)) + TAU * 0.2 * T());
        float mask = smoothstep(1.15, 1.6, r) * (1.0 - smoothstep(3.5, 11.0, r)) * moonUp();
        c *= 1.0 + (0.02 + gate() * 0.22 + 0.06 * F.audio.w) * rings * mask;
    }

    if (F.info.y == 2u) c = vec3(min(depth, 1e4) / 300.0);
    outColor = vec4(max(c, vec3(0)), 1.0);
}
#endif
