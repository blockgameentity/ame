#version 460
#extension GL_GOOGLE_include_directive : require
// Tracers: a full-resolution feedback buffer. Bright things leave copies of
// themselves, caught about 8 times a second (every third frame at 24 fps),
// so a moving light leaves a row of separate ghosts, not a smear; they fade
// over 0.3-1.3 s (longer at higher intensity), tinted toward the accent. They
// fade in steps, on the frames that catch, so between catches nothing
// pulses.
#include "common.glsl"

layout(location = 0) in vec2 vuv;
layout(location = 0) out vec4 outColor;

void main() {
    vec3 now = textureLod(sceneTex, vuv, 0.0).rgb;
    // Only real lights leave copies (moon, its road, roses, stars), not ink.
    vec3 bright = now * smoothstep(0.13, 0.2, lum(now));
    vec3 prev = texture(trailPrev, vuv).rgb;
    float tau = mix(0.3 + 1.0 * I(), 0.06, F.knobs.x);
    bool catchFrame = uint(F.time.z) % 3u == 0u;
    float decay = catchFrame ? exp(-3.0 * F.time.y / tau) : 1.0;
    if (catchFrame) prev = mix(prev, pal(ACCENT) * lum(prev) * 1.6, 1.0 - exp(-3.0 * F.time.y / 0.8));
    outColor = vec4(catchFrame ? max(prev * decay, bright) : prev * decay, 1.0);
}
