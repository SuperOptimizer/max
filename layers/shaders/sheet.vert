#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(location = 0) out vec2 f; layout(location = 1) flat out int id; layout(location = 2) out vec2 uv;
const ivec2 C[6] = ivec2[](ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(0, 1), ivec2(1, 0), ivec2(1, 1));
void main() {
  int n = U.mode.z != 0 ? 64 : 1, q = gl_VertexIndex / 6; ivec2 g = (ivec2(q % n, q / n) + C[gl_VertexIndex % 6]) * (64 / n); id = gl_InstanceIndex; Inst I = inst[id]; f = vec2(g); uv = I.a.xy + f * I.a.z;
  vec3 p = vec3(uv, 0); if (U.mode.z != 0) p = I.c.xyz + uintBitsToFloat(node[int(I.a.w) * E * E + (g.y + M) * E + g.x + M].xyz);
  gl_Position = U.mvp * vec4(p, 1);
}
