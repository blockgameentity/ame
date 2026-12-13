#version 460
#extension GL_GOOGLE_include_directive : require
// Tracers: a full-resolution feedback buffer. Bright things leave copies of
// themselves, caught about 8 times a second (every third frame at 24 fps),
// so a moving light leaves a row of separate ghosts, not a smear; they fade
// over 0.2-0.7 s (longer at higher intensity), tinted toward the accent.
#include "common.glsl"

layout(location = 0) in vec2 vuv;
layout(location = 0) out vec4 outColor;

void main() {
    vec3 now = textureLod(sceneTex, vuv, 0.0).rgb;
    // Only real lights leave copies (moon, its road, roses, stars), not ink.
    vec3 bright = now * smoothstep(0.13, 0.2, lum(now));
    vec3 prev = texture(trailPrev, vuv).rgb;
    float tau = mix(0.2 + 0.5 * I(), 0.06, F.knobs.x);
    float decay = exp(-F.time.y / tau);
    prev = mix(prev, pal(ACCENT) * lum(prev) * 1.6, 1.0 - exp(-F.time.y / 0.8));
    bool catchFrame = uint(F.time.z) % 3u == 0u;
    outColor = vec4(catchFrame ? max(prev * decay, bright) : prev * decay, 1.0);
}
