#version 460
#extension GL_GOOGLE_include_directive : require
// A moon over the night sea, drawn as anime line art over ray-traced waves.
//
// Built in five lean, high-occupancy variants (build.rs):
//   FIELD_PASS    slow HPPD fields at 1/16 resolution
//   SKY_PASS      sky above the horizon (zero sea or rose registers)
//   SEA_PASS      ray-traced sea below the horizon (L2-cached height/normal/bio/shadow)
//   SEA_PASS+NO_RT  sea without shadows/reflections (laptops / quality 0)
//   ROSE_OVERLAY  3D roses drawn only inside their tiny screen-space scissor rects
#include "common.glsl"

layout(location = 0) in vec2 vuv;
layout(location = 0) out vec4 outColor;

// ------------------------------------------------------------ helpers
float calm() { return F.knobs.x; }
float gate() { return F.knobs.z * (1.0 - F.knobs.x); }
float onTwos() { return floor(T() * 12.0) / 12.0; }
float aaPx() { return 0.7 * F.res.y * F.sres.w; }
float line(float dPx, float w) { float a = aaPx(); return 1.0 - smoothstep(w - a, w + a, dPx); }

// ------------------------------------------------------------ HPPD warp
#ifdef FIELD_PASS
vec2 warp(vec2 desk, vec2 focus) {
    float Iv = I();
    vec2 d = curl2(desk / 140.0, F.slow.y);
    float len = length(d);
    d *= min(len, 3.0) / max(len, 1e-4);
    float dm = length(desk - focus) / (F.moon.w / F.pano.x);
    d *= smoothstep(1.25, 3.0, dm);
    if (sunLight() > 0.0) {
        float ds = length(desk - F.sun_p.xy) / (F.sun.w / F.pano.x);
        d *= smoothstep(1.8, 3.5, ds);
    }
    float amp = (0.45 + 2.0 * Iv) * (1.0 - calm()) * (1.0 + 0.5 * F.audio.x);
    float br = sin(F.slow.x) * (0.0018 + 0.007 * Iv) * (1.0 - calm());
    return desk + d * amp + (desk - focus) * br;
}

void main() {
    vec2 desk = deskOf(vuv * F.res.xy);
    outColor = vec4(warp(desk, F.moon_p.xy) - desk,
                    snoise(vec3(desk / 400.0, F.slow.y * 0.3)),
                    snoise(vec3(desk / 40.0, T() * 0.25)));
}
#else

// ============================================================================
// SEA PASS
// ============================================================================
#ifdef SEA_PASS
const float SEA_R = 700.0;
const float WAVE_TOP = 0.686;

// UV into polar seaHeightTex / seaShadowTex for world position xz.
bool polarUV(vec2 xz, out vec2 uv) {
    float r2 = dot(xz, xz);
    if (r2 >= 442225.0 || r2 < 1.0) { uv = vec2(0.0); return false; }
    float r = sqrt(r2);
    float yaw = atan(xz.x, xz.y);
    float u = (yaw - F.sea_grid0.x) * F.sea_grid0.y;
    if (u < 0.0 || u > 1.0) { uv = vec2(0.0); return false; }
    float v = (log(r) - F.sea_grid0.z) * F.sea_grid0.w;
    uv = vec2(u, v);
    return true;
}

// Single L2-cached texture fetch returning (h, dh/dx, dh/dz, bioPatch).
vec4 sampleSeaField(vec2 xz, out vec2 puv, out bool ok) {
    ok = polarUV(xz, puv);
    return ok ? textureLod(seaHeightTex, puv, 0.0) : vec4(0.0);
}

struct Ripple { vec2 slope; float var; };

Ripple ripples(vec2 x, float fp, int i0) {
    Ripple s = Ripple(vec2(0.0), 0.00015);
    float fp15 = 1.5 * fp;
    float fp50 = 5.0 * fp;
    for (int i = i0; i < 14; i++) {
        vec4 rk = F.rip_k[i];
        vec4 ra = F.rip_a[i];
        if (rk.w <= fp15) {
            s.var += ra.w;
            break;
        }
        float seen = smoothstep(fp15, fp50, rk.w);
        float ph = dot(rk.xy, x) + rk.z;
        s.slope += ra.xy * (fastCos(ph) * seen);
        s.var += ra.z * (1.0 - seen);
    }
    return s;
}

#ifndef NO_RT
float lipM(float d) {
    return d < 102.0 ? 0.48 : d < 165.0 ? 0.39 : d < 270.0 ? 0.30 : d < 420.0 ? 0.20 : 0.11;
}
float lipH(float d) {
    return d < 102.0 ? 0.686 : d < 165.0 ? 0.646 : d < 270.0 ? 0.581 : d < 420.0 ? 0.471 : 0.301;
}

// Single L2-cached reflection ray with smooth angular clearance (replaces 3 fanned rays).
float traceRefl(vec3 ro, vec3 rd, float tmin, float tmax, out float minAng) {
    minAng = 1e9;
    float rdxz = length(rd.xz);
    float t0, t1;
    if (rd.y < -1e-5) {
        t0 = max(tmin, (WAVE_TOP - ro.y) / rd.y);
        t1 = min(tmax, (-WAVE_TOP - ro.y) / rd.y);
    } else if (rd.y > 1e-5) {
        if (rd.y >= 0.48 * rdxz) return -1.0;
        t0 = tmin;
        t1 = min(tmax, (WAVE_TOP - ro.y) / rd.y);
    } else {
        if (abs(ro.y) > WAVE_TOP) return -1.0;
        t0 = tmin;
        t1 = tmax;
    }
    t1 = min(t1, SEA_R);
    if (!(t0 < t1)) return -1.0;

    float t = t0;
    float prevT = t0;
    float prevDiff = 1.0;
    for (int k = 0; k < 14; k++) {
        vec3 q = ro + rd * t;
        float d2 = dot(q.xz, q.xz);
        if (d2 >= 442225.0) return -1.0;
        float d = sqrt(d2);
        if (rd.y > 0.0 && q.y > lipH(d)) return -1.0;
        vec2 puv;
        float h = polarUV(q.xz, puv) ? textureLod(seaHeightTex, puv, 0.0).r : 0.0;
        float diff = q.y - h;
        if (diff <= 0.0) {
            if (k == 0) return -1.0;
            minAng = 0.0;
            return mix(prevT, t, clamp(prevDiff / max(prevDiff - diff, 1e-6), 0.0, 1.0));
        }
        if (t > 0.05) minAng = min(minAng, diff / t);
        float denom = lipM(d) * rdxz - rd.y;
        if (denom <= 1e-5) return -1.0;
        prevT = t;
        prevDiff = diff;
        t += max(diff / denom, 0.02 * (1.0 + t * 0.04));
        if (t > t1) return -1.0;
    }
    return -1.0;
}
#endif

vec3 horizonColor(vec3 rd) {
    vec3 c = pal(OVERLAY) * 0.8;
    float ml = moonLight();
    if (ml > 0.0) {
        float a = sqrt(max(2.0 - 2.0 * dot(rd, F.moon.xyz), 0.0));
        c += pal(ACCENT) * 0.010 * exp(-a * 2.0) * ml;
    }
    float sl = sunLight();
    if (sl > 0.0) {
        float as = sqrt(max(2.0 - 2.0 * dot(rd, F.sun.xyz), 0.0));
        c += sunCol() * 0.012 * exp(-as * 2.0) * sl;
    }
    return c;
}

vec3 bioGlow(vec3 p, float t, float opx, float patchy) {
    if (patchy <= 0.0) return vec3(0.0);
    float crest = smoothstep(0.12, 0.45, p.y);
    float boost = 1.0 + 1.2 * F.audio.x + 0.8 * F.audio.w;
    vec2 cell = floor(p.xz * 2.0);
    vec3 h = hash33(vec3(cell, 77.0 + float(F.info.z)));
    float sp = 0.0;
    if (h.z < 0.3) {
        vec2 cc = (cell + 0.2 + 0.6 * h.xy) * 0.5;
        float rs = 0.035, s = max(rs, 0.7 * t * opx);
        vec2 dv = p.xz - cc;
        float tw = 0.5 + 0.5 * sin(T() * (0.35 + 0.5 * h.x) + h.y * TAU);
        tw = tw * tw * tw;
        float invS2 = 1.0 / (s * s);
        sp = exp(-dot(dv, dv) * 0.5 * invS2) * (rs * rs * invS2) * tw;
    }
    return pal(ACCENT) * patchy * (0.04 * crest + 0.6 * sp * (0.4 + crest)) * boost * (1.0 - calm());
}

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

vec3 water(vec3 rd, float t, vec3 n, float var, float litM, float litS, vec3 refl) {
    float cosv = max(dot(-rd, n), 0.0);
    float omc = 1.0 - cosv;
    float omc2 = omc * omc;
    float fres = 0.02 + 0.98 * (omc2 * omc2 * omc);
    float ml = moonLight(), sl = sunLight();
    float face = max(smoothstep(0.22, 0.27, dot(n, F.moon.xyz)) * litM * smoothstep(0.1, 0.4, ml),
                     smoothstep(0.22, 0.27, dot(n, F.sun.xyz)) * litS * smoothstep(0.1, 0.4, sl));
    vec3 deep = mix(pal(BG) * 0.75, mix(pal(BG), pal(SURFACE), 0.8), face);
    vec3 c = mix(deep, refl, clamp(fres * 1.15, 0.0, 1.0));
    c = lightRoad(c, rd, n, var, F.sun, litS, sl, sunCol());
    c = lightRoad(c, rd, n, var, F.moon, litM, ml, pal(ACCENT));
    float haze = 1.0 - exp(-t * (1.0 / 1400.0));
    return mix(c, horizonColor(rd), haze * 0.85);
}

vec3 nearSea(vec3 ro, vec3 rd, float t, float cInk, float opx, out float bioVal) {
    vec3 p = ro + rd * t;
    vec2 puv;
    bool ok;
    vec4 hf = sampleSeaField(p.xz, puv, ok);
    vec3 hg = hf.rgb;
    bioVal = hf.a;
    float fp = t * opx / max(-rd.y, 0.02);
    Ripple rp = ripples(p.xz, fp, 5);
    vec2 slope = hg.yz + rp.slope;
    vec3 n = normalize(vec3(-slope.x, 1.0, -slope.y));

    float litM = 1.0, litS = 1.0;
#ifndef NO_RT
    if (F.info.x >= 1u && ok) {
        vec2 sh = textureLod(seaShadowTex, puv, 0.0).rg;
        litM = sh.r;
        litS = sh.g;
    }
#endif

    vec3 r = reflect(rd, n);
    vec3 skyR = horizonColor(normalize(vec3(r.x, abs(r.y), r.z)));
    vec3 refl = skyR;
#ifndef NO_RT
    if (F.info.x >= 2u && r.y < 0.20) {
        vec3 ng = normalize(vec3(-hg.y, 1.0, -hg.z));
        float minAng;
        float tk = traceRefl(p + ng * 0.03, r, 0.02, 30.0, minAng);
        if (tk > 0.0) {
            vec2 puv2;
            vec3 hg2 = polarUV((p + r * tk).xz, puv2) ? textureLod(seaHeightTex, puv2, 0.0).rgb : vec3(0.0);
            vec3 r2 = reflect(r, normalize(vec3(-hg2.y, 1.0, -hg2.z)));
            r2.y = abs(r2.y);
            refl = mix(horizonColor(normalize(r2)), pal(BG) * 0.75, 0.5);
        } else if (minAng < 0.015) {
            float w = 1.0 - smoothstep(0.0, 0.015, minAng);
            refl = mix(skyR, mix(skyR, pal(BG) * 0.75, 0.5), w * 0.65);
        }
    }
#endif
    vec3 c = water(rd, t, n, rp.var, litM, litS, refl);
    c += bioGlow(p, t, opx, bioVal);

    if (cInk > 0.0) {
        c = mix(c, mix(pal(MUTED), pal(FG), 0.25) * 0.5, cInk);
    }
    return c;
}

vec3 farSea(vec3 ro, vec3 rd, float t, float opx) {
    vec3 p = ro + rd * t;
    float fp = t * opx / max(-rd.y, 0.015);
    Ripple rp = ripples(p.xz, fp, 0);
    vec3 n = normalize(vec3(-rp.slope.x, 1.0, -rp.slope.y));
    vec3 r = reflect(rd, n);
    r.y = max(r.y, 0.004);
    return water(rd, t, n, rp.var, 1.0, 1.0, horizonColor(normalize(r)));
}

vec3 crestDashes(vec3 c, vec3 p, vec3 rd, float t, vec2 P, float opx, float bioVal) {
    if (t <= 70.0) return c;
    float amt = 0.0;
    vec2 rgt = normalize(vec2(rd.z, -rd.x));
    vec2 fwd = normalize(rd.xz);
    float pxX = t * opx;
    float pxY = t * opx / max(-rd.y, 0.015);
    const float WL2[2] = float[](23.0, 14.0);
    for (int i = 0; i < 2; i++) {
        vec4 w = F.geow[i];
        float ph = dot(w.xy, p.xz) + w.z;
        float fw = max(abs(dot(w.xy, rgt)) * pxX + abs(dot(w.xy, fwd)) * pxY, 1e-5);
        float spacing = TAU / fw;
        if (spacing <= 4.0) continue;
        float dph = abs(mod(ph - 0.5 * PI + PI, TAU) - PI);
        float l = line(dph / fw, 0.6);
        if (l <= 0.0) continue;
        vec2 dir = w.xy * (WL2[i] / TAU);
        float along = dot(vec2(-dir.y, dir.x), p.xz) / (WL2[i] * 0.9);
        l *= smoothstep(0.42, 0.5, vnoise(vec2(along * 2.0 + T() * 0.05, floor((ph - 0.5 * PI) / TAU + 0.5) * 3.7 + float(i) * 11.0)));
        l *= smoothstep(4.0, 9.0, spacing);
        amt = max(amt, l * (i == 0 ? 1.0 : 0.6));
    }
    if (amt <= 0.0) return c;
    amt *= smoothstep(70.0, 180.0, t);
    float denom = 0.03 + 1.6 * abs(rd.y);
    float rdx = (P.x - F.moon_p.z) / denom;
    float road = exp(-(rdx * rdx)) * moonLight();
    vec3 lc = mix(mix(pal(MUTED), pal(FG), 0.25) * 0.5, mix(pal(ACCENT), pal(FG), 0.3) * 0.9, road);
    if (sunLight() > 0.0) {
        float sdx = (P.x - F.sun_p.z) / denom;
        float sroad = exp(-(sdx * sdx)) * sunLight();
        lc = mix(lc, mix(sunCol(), pal(FG), 0.3) * 0.9, sroad);
    }
    float bp = bioVal >= 0.0 ? bioVal : 0.0;
    lc = mix(lc, pal(ACCENT) * 0.7, bp * 0.55 * (1.0 + 0.5 * F.audio.x));
    return mix(c, lc, amt * 0.8);
}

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
        float f1 = 1.0 - r.z / 12.0;
        float fade = r.w * f1 * f1;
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

void main() {
    vec2 outPx = gl_FragCoord.xy * F.res.xy * F.sres.zw;
    vec2 desk = deskOf(outPx);
    bool raw = F.info.y == 1u;
    if (!raw) desk += textureLod(fieldTex, gl_FragCoord.xy * F.sres.zw, 0.0).xy;
    vec2 P = panoOf(desk);
    vec3 rd = dirOf(P);
    vec3 ro = vec3(0.0, F.pano.w, 0.0);
    float opx = panoPx();

    vec2 visUV = vec2((P.x - F.sea_grid1.x) * F.sea_grid1.y,
                      (F.sea_grid1.z - P.y) * F.sea_grid1.w);
    ivec2 visSz = textureSize(seaVisTex, 0);
    ivec2 visPx = ivec2(visUV * vec2(visSz));
    vec2 vis = (visPx.x >= 0 && visPx.x < visSz.x && visPx.y >= 0 && visPx.y < visSz.y)
               ? texelFetch(seaVisTex, visPx, 0).rg : vec2(0.0);
    float tWave = vis.r;
    float cInk = vis.g;
    float tPlane = rd.y < -1e-5 ? -ro.y / rd.y : 1e7;
    vec3 c;
    float depth;
    float bioVal = -1.0;
    if (tWave > 0.0) {
        c = nearSea(ro, rd, tWave, cInk, opx, bioVal);
        depth = tWave;
    } else if (tPlane < 1e7) {
        c = farSea(ro, rd, tPlane, opx);
        depth = tPlane;
    } else {
        discard;
    }

    c += pal(MUTED) * 0.06 * line(abs(P.y) / opx, 0.7);
    c = crestDashes(c, ro + rd * depth, rd, depth, P, opx, bioVal);
    c = windowRipples(c, ro + rd * min(depth, 1e5), ro, opx);

    if (!raw && moonUp() > 0.0) {
        float r = length(desk - F.moon_p.xy) / (F.moon.w / F.pano.x);
        if (r > 1.15 && r < 11.0) {
            float rings = cos(TAU * 4.0 * log(r) + TAU * 0.2 * T());
            float mask = smoothstep(1.15, 1.6, r) * (1.0 - smoothstep(3.5, 11.0, r)) * moonUp();
            c *= 1.0 + (0.02 + gate() * 0.22 + 0.06 * F.audio.w) * rings * mask;
        }
    }

    if (F.info.y == 2u) c = vec3(min(depth, 1e4) / 300.0);
    outColor = vec4(max(c, vec3(0.0)), 1.0);
}
#endif // SEA_PASS

// ============================================================================
// SKY PASS
// ============================================================================
#ifdef SKY_PASS
float stars(vec2 P, float opx, float boost) {
    float s = 0.0;
    float invOpx = 1.0 / opx;
    float ot = onTwos();
    for (int layer = 0; layer < 2; layer++) {
        float cs = layer == 0 ? 0.02 : 0.007;
        float invCs = layer == 0 ? 50.0 : (1.0 / 0.007);
        vec2 id = floor(P * invCs);
        vec3 h = hashu_fast(uvec3(floatBitsToUint(id.x), floatBitsToUint(id.y), uint(layer) * 13u + F.info.z));
        float density = layer == 0 ? 0.3 : 0.08 + 0.6 * boost;
        if (h.z > density) continue;
        vec2 c = (id + 0.25 + 0.5 * h.xy) * cs;
        vec2 q = (P - c) * invOpx;
        float d2 = dot(q, q);
        float b = layer == 0 ? mix(0.12, 1.0, h.y * h.y) : mix(0.08, 0.25, h.x);
        float size = layer == 0 ? mix(0.7, 1.7, h.y) : 0.6;
        if (d2 > (size + 0.8) * (size + 0.8) && !(layer == 0 && b > 0.7)) continue;
        float tw = (0.8 + 0.2 * sin(ot * (0.6 + 1.8 * h.x) + h.y * TAU)) * (1.0 + 0.6 * F.audio.z * h.x);
        float d = sqrt(d2);
        s += b * tw * (1.0 - smoothstep(size - 0.5, size + 0.8, d));
        if (layer == 0 && b > 0.7) {
            vec2 a = abs(q);
            s += 0.3 * tw * (exp(-a.y * 1.5 - a.x * (1.0 / 6.0)) + exp(-a.x * 1.5 - a.y * (1.0 / 6.0)));
        }
    }
    return s;
}

vec3 shootingStar(vec2 P, float opx) {
    if (F.shoot[1].z < 0.5) return vec3(0.0);
    vec2 head = F.shoot[0].xy;
    vec2 dir = F.shoot[0].zw;
    float len = F.shoot[1].x;
    float fade = F.shoot[1].y;
    vec2 d = P - head;
    float along = clamp(-dot(d, dir) / len, 0.0, 1.0);
    float dist = length(d + dir * (along * len)) / opx;
    if (dist > 3.0) return vec3(0.0);
    return pal(FG) * 0.9 * (1.0 - along) * line(dist, 0.9) * fade;
}

vec3 moonDisc(vec3 rd, float opx, out float cover) {
    vec3 L = F.moon.xyz;
    float R = F.moon.w;
    if (dot(rd, L) < cos(1.08 * R)) { cover = 0.0; return vec3(0.0); }
    vec3 mx = normalize(cross(vec3(0.0, 1.0, 0.0), L)), my = cross(L, mx);
    vec2 q = vec2(dot(rd, mx), dot(rd, my)) / R;
    float r = length(q);
    float pq = opx / R;
    cover = 1.0 - smoothstep(1.0 - pq, 1.0 + pq, r);
    if (cover <= 0.0) return vec3(0.0);
    vec3 base = pal(ACCENT);
    float m = fbm2(q * 1.7 + 3.1, 4);
    float mdx = fbm2((q + vec2(pq, 0.0)) * 1.7 + 3.1, 4) - m;
    float mdy = fbm2((q + vec2(0.0, pq)) * 1.7 + 3.1, 4) - m;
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
        float inside = 1.0 - smoothstep(cr * 0.7, cr, length(dq + vec2(0.25, 0.2) * cr));
        c = mix(c, base * 0.8, (1.0 - smoothstep(cr * 0.95, cr, length(dq))) * (1.0 - inside) * 0.6);
    }
    float ci = 2.0 * F.moonx.x - 1.0, si = sqrt(max(1.0 - ci * ci, 0.0));
    vec3 sd = vec3(si * cos(F.moonx.y), si * sin(F.moonx.y), ci);
    float ld = dot(vec3(q, sqrt(max(1.0 - r * r, 0.0))), sd);
    float lw = 1.5 * pq * max(si, 0.2);
    c = mix(base * 0.06 + pal(SURFACE) * 0.4, c, smoothstep(-lw, lw, ld));
    c = mix(c, base * 0.35, line(abs(ld) / max(si * pq, 1e-5), 0.8) * 0.5 * step(0.05, si) * step(0.03, F.moonx.x));
    float limb = line(abs(r - (1.0 - 1.5 * pq)) / pq, 0.9);
    return mix(c, base * 0.4, limb * 0.8);
}

vec3 sunDisc(vec3 rd, float opx, out float cover) {
    cover = 0.0;
    vec3 L = F.sun.xyz;
    float R = F.sun.w;
    if (sunLight() <= 0.0 || dot(rd, L) < cos(2.4 * R)) return vec3(0.0);
    vec3 mx = normalize(cross(vec3(0.0, 1.0, 0.0), L)), my = cross(L, mx);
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
        float off = abs(th - a) * r / pq;
        float l = line(off, mix(0.7, 0.35, f)) * smoothstep(0.0, 0.08, f) * pow(1.0 - f, 1.5);
        amt = max(amt, l);
    }
    cover = amt;
    return col * 0.7;
}

vec3 wisps(vec3 c, vec2 P, float moonCover) {
    if (P.y < 0.03 || P.y > 0.5) return c;
    float near = exp(-length(P - F.moon_p.zw) * (1.0 / 0.3));
    for (int k = 0; k < 3; k++) {
        float fk = float(k);
        float x = P.x - F.slow.y * 0.12 * (1.0 + 0.4 * fk);
        float y = 0.14 + 0.1 * fk + 0.02 * sin(x * 2.3 + fk * 1.7) + 0.008 * sin(x * 7.0 + fk);
        float d = (P.y - y) / (0.012 + 0.008 * fk);
        if (abs(d) > 2.0) continue;
        float n = fbm2(vec2(x * 3.0 + fk * 7.1, d * 0.6 + fk * 3.3), 4);
        if (n <= 0.5) continue;
        float env = smoothstep(0.5, 0.72, n) * exp(-d * d);
        env *= 0.7 + 0.3 * vnoise(vec2(x * 40.0, d * 3.0));
        vec3 lc = mix(pal(MUTED) * 0.22, pal(ACCENT) * 0.4, near);
        c = mix(c, moonCover > 0.5 ? pal(ACCENT) * 0.55 : c + lc, env * 0.8);
    }
    return c;
}

void main() {
    vec2 outPx = gl_FragCoord.xy * F.res.xy * F.sres.zw;
    vec2 desk = deskOf(outPx);
    bool raw = F.info.y == 1u;
    vec2 deskRaw = desk;
    if (!raw) desk += textureLod(fieldTex, gl_FragCoord.xy * F.sres.zw, 0.0).xy;
    vec2 P = panoOf(desk);
    vec3 rd = dirOf(P);
    vec3 rdStars = raw ? rd : dirOf(panoOf(deskRaw));
    float opx = panoPx();
    float v = P.y;

    vec3 c = pal(BG) * 0.9;
    c += pal(OVERLAY) * 0.6 * exp(-max(v, 0.0) * (1.0 / 0.09));
    float ml = moonLight();
    if (ml > 0.0) {
        float a = sqrt(max(2.0 - 2.0 * dot(rd, F.moon.xyz), 0.0));
        c += pal(ACCENT) * (0.012 * exp(-a * 2.5) + 0.05 * exp(-max(a - F.moon.w, 0.0) * (1.0 / 0.035))) * ml;
    }
    float sl = sunLight();
    if (sl > 0.0) {
        float as = sqrt(max(2.0 - 2.0 * dot(rd, F.sun.xyz), 0.0));
        float dyaw = abs(mod(P.x - F.sun_p.z + PI, TAU) - PI);
        c += sunCol() * (0.006 * exp(-as * (1.0 / 0.3)) + 0.04 * exp(-max(as - F.sun.w, 0.0) * (1.0 / 0.035))) * sl;
        c += sunCol() * 0.012 * exp(-max(v, 0.0) * (1.0 / 0.035)) * exp(-dyaw * (1.0 / 0.35)) * sl;
    }

    vec3 rs = vec3(dot(F.sky_rot[0].xyz, rdStars),
                   dot(F.sky_rot[1].xyz, rdStars),
                   dot(F.sky_rot[2].xyz, rdStars));
    vec2 Ps = panoOfDir(rs);
    vec3 mn = vec3(F.sky_rot[0].w, F.sky_rot[1].w, F.sky_rot[2].w);
    float dmn = dot(rs, mn) * 12.5;
    float band = exp(-(dmn * dmn));
    float boost = 0.0;
    if (band > 0.002) {
        float lanes = smoothstep(0.48, 0.62, fbm2(Ps * 18.0 + 9.0, 3));
        float grain = vnoise(Ps / panoPx() * 0.5);
        c += pal(MUTED) * band * (1.0 - 0.8 * lanes) * (0.006 + 0.02 * grain * grain);
        boost = band * (1.0 - 0.6 * lanes);
    }
    float st = stars(Ps, opx, boost);
    c += pal(FG) * 0.55 * st * smoothstep(-0.01, 0.04, v);

    c += shootingStar(P, opx);

    float sc;
    vec3 sd = sunDisc(rd, opx, sc);
    c = mix(c, sd, sc);
    float cover;
    vec3 md = moonDisc(rd, opx, cover);
    c = wisps(mix(c, md, cover), P, cover);

    c += pal(MUTED) * 0.06 * line(abs(P.y) / opx, 0.7);

    if (!raw && moonUp() > 0.0) {
        float r = length(desk - F.moon_p.xy) / (F.moon.w / F.pano.x);
        if (r > 1.15 && r < 11.0) {
            float rings = cos(TAU * 4.0 * log(r) + TAU * 0.2 * T());
            float mask = smoothstep(1.15, 1.6, r) * (1.0 - smoothstep(3.5, 11.0, r)) * moonUp();
            c *= 1.0 + (0.02 + gate() * 0.22 + 0.06 * F.audio.w) * rings * mask;
        }
    }

    if (F.info.y == 2u) c = vec3(1e4 / 300.0);
    outColor = vec4(max(c, vec3(0.0)), 1.0);
}
#endif // SKY_PASS

// ============================================================================
// ROSE OVERLAY PASS (scissor-culled to tiny rose bounding boxes!)
// ============================================================================
#ifdef ROSE_OVERLAY
const float ROSE_LIFE = 110.0;
const float ROSE_LAND = 23.0;
const float ROSE_SCALE = 0.55;
const int PETALS = 18;
const int ROSE_W = 10 + 8 * PETALS;

layout(std430, set = 0, binding = 6) readonly buffer Roses { vec4 rv[]; };
vec4 roseV(int k, int j) { return rv[j * ROSE_W + k]; }

float fastPow08(float u) {
    float s = sqrt(u);
    return mix(s * sqrt(s), u, 0.2);
}

float seaH(vec2 x) {
    float r2 = dot(x, x);
    if (r2 >= 442225.0) return 0.0;
    float r = sqrt(r2);
    if (r >= 1.0) {
        float yaw = atan(x.x, x.y);
        float u = (yaw - F.sea_grid0.x) * F.sea_grid0.y;
        if (u >= 0.0 && u <= 1.0) {
            float v = (log(r) - F.sea_grid0.z) * F.sea_grid0.w;
            return textureLod(seaHeightTex, vec2(u, v), 0.0).r;
        }
    }
    float farFade = r <= 420.0 ? 1.0 : 1.0 - smoothstep(420.0, 665.0, r);
    float h = 0.0;
    for (int i = 0; i < 5; i++) {
        vec4 w = F.geow[i];
        float u = 0.5 + 0.5 * sin(dot(w.xy, x) + w.z);
        h += w.w * (2.0 * fastPow08(u) * u - 1.0);
    }
    return h * farFade;
}

struct Rose {
    float age;
    vec2 sky;
    vec2 at;
    float size;
    float open;
    float alpha;
    float landed;
    float dist;
    vec3 W;
    mat3 R;
    vec3 Lv;
    vec2 wd;
};

Rose roseAt(int j) {
    Rose s;
    vec4 v0 = roseV(0, j), v1 = roseV(1, j), v2 = roseV(2, j);
    vec4 v3 = roseV(3, j), v4 = roseV(4, j), v5 = roseV(5, j), v6 = roseV(6, j);
    s.age = v0.y; s.sky = v0.zw;
    s.at = v1.xy; s.size = v1.z; s.open = v1.w;
    s.alpha = v2.x; s.landed = v2.y; s.dist = v2.z;
    s.W = vec3(v2.w, v3.xy);
    s.R = mat3(v4.xyz, v5.xyz, v6.xyz);
    s.Lv = vec3(v4.w, v5.w, v6.w);
    vec2 uvAt = outPxOf(deskOfPano(s.at)) * F.res.zw;
    s.wd = textureLod(fieldTex, uvAt, 0.0).xy;
    return s;
}

mat3 roseRm(int j) {
    return mat3(roseV(7, j).xyz, roseV(8, j).xyz, roseV(9, j).xyz);
}

vec4 rose3D(vec2 q, int base, mat3 R, float open, float px, float stem, vec3 Lv, out float zv) {
    zv = -1e3;
    if (dot(q, q) > 10.24) return vec4(0.0);
    mat3 Rt = transpose(R);
    vec3 dl = Rt * vec3(0.0, 0.0, -1.0);
    vec3 ol = Rt * vec3(q, 4.0);
    vec3 Ll = Rt * Lv;
    vec3 acc = pal(ACCENT);
    vec3 ink = pal(BG) * 0.45;
    float finer = smoothstep(30.0, 70.0, 1.0 / px);

    float t1 = 1e9, t2 = 1e9, a1 = 0.0, a2 = 0.0, e1 = 1e3;
    vec3 c1 = vec3(0.0), c2 = vec3(0.0);
    const float LAYER_F[4] = float[](1.0, 0.82, 0.6724, 0.551368);
    for (int n = 0; n < PETALS; n++) {
        if (n == PETALS - 1 && stem <= 0.0) break;
        int at = base + 4 * n;
        vec4 pa = rv[at], pb = rv[at + 1], pc = rv[at + 2], pg = rv[at + 3];
        float A = pa.w, B = pb.w, ndl = pc.w;
        if (A == 0.0) continue;
        int i = n < 5 ? 0 : n < 10 ? 1 : n < 14 ? 2 : n < 17 ? 3 : 4;
        float s = pb.x + pb.y * q.x + pb.z * q.y, w = pc.x + pc.y * q.x + pc.z * q.y;
        if (abs(s) > A * 1.25 || abs(w) > B * 1.35) continue;
        float t = pa.x + pa.y * q.x + pa.z * q.y;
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
            col = mix(acc * 0.42, acc * 0.82, smoothstep(0.02, 0.1, ndl)) * LAYER_F[i];
            col += acc * 0.4 * smoothstep(0.05, 0.35, -ndl) * smoothstep(0.45, 1.0, f);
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
    float inkL = line(abs(e1), a2 > 0.5 ? 0.75 : 1.3);
    col = mix(col, ink, inkL * 0.95);
    alpha = max(alpha, inkL);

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

layout(push_constant) uniform RosePC {
    uint roseIdx;
} rpc;

void main() {
    uint ju = rpc.roseIdx;
    if (ju >= F.rose_info.x || F.info.y == 2u) discard;

    vec2 outPx = gl_FragCoord.xy * F.res.xy * F.sres.zw;
    vec2 deskRaw = deskOf(outPx);
    bool raw = F.info.y == 1u;
    vec2 desk = deskRaw;
    if (!raw) desk += textureLod(fieldTex, gl_FragCoord.xy * F.sres.zw, 0.0).xy;
    vec2 Pw = panoOf(desk);
    vec2 Pr = panoOf(deskRaw);
    vec3 rd = dirOf(Pw);
    vec3 ro = vec3(0.0, F.pano.w, 0.0);
    float opx = panoPx();

    // Fetch sea depth from seaVisTex for waterline/crest occlusion.
    vec2 visUV = vec2((Pw.x - F.sea_grid1.x) * F.sea_grid1.y,
                      (F.sea_grid1.z - Pw.y) * F.sea_grid1.w);
    ivec2 visSz = textureSize(seaVisTex, 0);
    ivec2 visPx = ivec2(visUV * vec2(visSz));
    float tWave = (visPx.x >= 0 && visPx.x < visSz.x && visPx.y >= 0 && visPx.y < visSz.y)
                  ? texelFetch(seaVisTex, visPx, 0).r : 0.0;
    float tPlane = rd.y < -1e-5 ? -ro.y / rd.y : 1e7;
    float depth = tWave > 0.0 ? tWave : tPlane;
    bool onSea = depth < 1e7;
    vec3 hp = ro + rd * min(depth, 1e5);

    vec4 bb = F.rose_bbox[ju];
    bool inBox = Pr.x >= bb.x && Pr.x <= bb.z && Pr.y >= bb.y && Pr.y <= bb.w;
    vec4 rr = F.rose_ring[ju];
    bool inRing = onSea && rr.z > 0.0 && dot(hp.xz - rr.xy, hp.xz - rr.xy) < 4.84;
    if (!inBox && !inRing) discard;

    // Premultiplied alpha accumulator: dst_new = add + dst_old * tr.
    vec3 add = vec3(0.0);
    float tr = 1.0;

    int j = int(ju);
    Rose s = roseAt(j);
    vec2 P = raw ? Pr : panoOf(deskRaw + s.wd);

    float sb = smoothstep(0.0, 2.5, s.age) * (1.0 - smoothstep(4.0, 6.5, s.age));
    if (sb > 0.0) {
        vec2 d = (P - s.sky) / opx;
        float glow = exp(-dot(d, d) / 3.0) + 0.25 * exp(-length(d) / 5.0);
        float rays = exp(-abs(d.x) / 0.8) * exp(-abs(d.y) / 9.0) + exp(-abs(d.y) / 0.8) * exp(-abs(d.x) / 9.0);
        add += mix(pal(FG), pal(ACCENT), smoothstep(1.0, 4.0, s.age)) * sb * (glow + 0.4 * rays);
    }

    if (onSea && s.landed > 0.0 && inRing) {
        float dd = length(hp.xz - s.W.xz);
        float boost = 1.0 + 1.2 * F.audio.x + 0.8 * F.audio.w;
        float sinceL = s.age - ROSE_LAND;
        if (sinceL > 0.0 && sinceL < 6.0) {
            float rad = 0.4 + 0.35 * sinceL;
            float u1 = 1.0 - sinceL / 6.0;
            add += pal(ACCENT) * 0.3 * exp(-dd * dd / (rad * rad)) * (u1 * u1) * boost;
        }
        add += pal(ACCENT) * 0.07 * exp(-dd * dd / (1.4 * ROSE_SCALE * ROSE_SCALE)) * s.landed * s.alpha * boost;
        vec3 rdh = normalize(hp - ro);
        float fpw = length(hp - ro) * opx / max(-rdh.y, 0.02);
        for (int m = 0; m < 3; m++) {
            float R = 0.32 * (sinceL - float(m) * 0.6);
            if (R <= 0.0 || sinceL > 5.0) continue;
            float l = 1.0 - smoothstep(0.04, 0.04 + 1.2 * fpw, abs(dd - R));
            float a = l * (1.0 - sinceL / 5.0) * 0.7;
            add = add * (1.0 - a) + pal(ACCENT) * 0.55 * a;
            tr *= (1.0 - a);
            add += pal(ACCENT) * 0.25 * l * (1.0 - sinceL / 5.0);
        }
        for (int m = 0; m < 2; m++) {
            float ph = fract(s.age * 0.3 + float(m) * 0.5);
            float R = ROSE_SCALE * (0.75 + 0.9 * ph);
            float l = 1.0 - smoothstep(0.02, 0.02 + 1.2 * fpw, abs(dd - R));
            float a = l * (1.0 - ph) * 0.5 * s.alpha * s.landed;
            add = add * (1.0 - a) + mix(pal(MUTED), pal(ACCENT), 0.7) * 0.55 * a;
            tr *= (1.0 - a);
        }
    }

    if (s.open > 0.0) {
        vec2 q = (P - s.at) / s.size;
        float origJ = rr.w;

        if (onSea && s.landed > 0.0 && q.y < 0.0 && q.y > -1.9 && abs(q.x) < 1.65) {
            float dn = -q.y;
            vec2 qm = vec2(q.x + 0.09 * dn * sin(dn * 7.0 - T() * 1.7 + origJ), dn * 1.08);
            float zm;
            vec4 m = rose3D(qm, ROSE_W * j + 10 + 4 * PETALS, roseRm(j), s.open, opx / s.size, 0.0, s.Lv, zm);
            float band = 0.65 + 0.35 * sin(dn * 16.0 - T() * 1.3 + origJ * 2.0);
            float a = m.a * band * 0.5 * exp(-dn * 0.9) * s.landed * s.alpha;
            a *= smoothstep(-0.6, -0.3, depth - s.dist);
            add = add * (1.0 - a) + (m.rgb * 0.75) * a;
            tr *= (1.0 - a);
        }
        float maxR2 = s.landed >= 1.0 ? 2.4 : 7.0;
        if (dot(q, q) <= maxR2) {
            float zv;
            vec4 rh = rose3D(q, ROSE_W * j + 10, s.R, s.open, opx / s.size, 1.0 - s.landed, s.Lv, zv);
            float a = rh.a * s.alpha;
            if (s.landed > 0.0 && a > 0.0) {
                vec3 toEye = normalize(ro - s.W);
                vec3 rgt = normalize(cross(vec3(0.0, 1.0, 0.0), toEye));
                vec3 up = cross(toEye, rgt);
                vec3 Wp = s.W + ROSE_SCALE * (rgt * q.x + up * q.y + toEye * zv);
                float pw = s.dist * opx;
                float under = seaH(Wp.xz) - Wp.y;
                float keep = 1.0 - smoothstep(-pw, pw, under);
                float roseDepth = s.dist - zv * ROSE_SCALE;
                keep *= smoothstep(-0.6, -0.3, depth - roseDepth);
                a *= mix(1.0, keep, s.landed);
            }
            add = add * (1.0 - a) + rh.rgb * a;
            tr *= (1.0 - a);
        }

        if (s.size / opx > 30.0) {
            for (int m = 0; m < 3; m++) {
                vec3 hm = hash33(vec3(origJ, float(m), floor(T() / 2.5)));
                vec2 sp = s.at + (hm.xy * 2.0 - 1.0) * s.size * vec2(1.5, 1.0) + vec2(0.0, 0.4 * s.size);
                float tw = sin(PI * fract(T() / 2.5 + hm.z));
                tw = tw * tw * tw * step(0.5, fract(onTwos() * 6.0 + hm.z));
                vec2 dd = abs(P - sp) / opx;
                float star = exp(-dd.x / 0.7) * exp(-dd.y / 5.0) + exp(-dd.y / 0.7) * exp(-dd.x / 5.0);
                add += mix(pal(FG), pal(ACCENT), 0.5) * star * tw * 0.5 * s.alpha * s.open;
            }
        }
    }
    if (tr >= 0.9999 && dot(add, add) <= 0.0) discard;
    outColor = vec4(max(add, vec3(0.0)), clamp(1.0 - tr, 0.0, 1.0));
}
#endif // ROSE_OVERLAY
#endif // FIELD_PASS
