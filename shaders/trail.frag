#version 460
#extension GL_GOOGLE_include_directive : require
// Tracers and afterimages: a half-resolution feedback buffer. Bright things
// leave copies of themselves that fade over 0.3-1.6 s (longer at higher
// intensity). When the virtual gaze jumps (schedule::gaze_mm), the old image
// stays where it was on the retina, so it slides across the scene with the
// eye: palinopsia. Copies are tinted toward the accent as they age.
#include "common.glsl"

layout(location = 0) in vec2 vuv;
layout(location = 0) out vec4 outColor;

void main() {
    vec3 now = textureLod(sceneTex, vuv, 1.0).rgb;
    vec3 bright = max(now - 0.045, 0.0);
    vec2 shift = F.gaze.xy - F.gaze.zw;
    vec3 prev = texture(trailPrev, vuv - shift).rgb;
    float tau = mix(0.25 + 0.9 * I(), 0.06, F.knobs.x);
    float decay = exp(-F.time.y / tau);
    prev = mix(prev, pal(ACCENT) * lum(prev) * 1.6, 1.0 - exp(-F.time.y / 0.8));
    outColor = vec4(max(prev * decay, bright), 1.0);
}
