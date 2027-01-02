#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(set = 0, binding = 6) uniform sampler2D pic; layout(set = 0, binding = 7) uniform sampler2D maps;
layout(location = 0) in vec2 uv; layout(location = 0) out vec4 o;
vec3 map(float v, float row) { return textureLod(maps, vec2((v * 255. + .5) / 256., (row + .5) / 16.), 0.).rgb; }
void main() {
  vec4 p = textureLod(pic, uv, 0.); vec3 none = vec3(.067); if (p.b <= 0.) { o = vec4(none, 1); return; }
  float v = p.r / p.b; if (U.opt.y > 0.) { vec4 q = vec4(0); float l = max(0., log2(max(U.opt.z, U.opt.w) / 24.)); vec2 d = exp2(l) / U.opt.zw; for (int k = 0; k < 9; k++) q += textureLod(pic, uv + (vec2(k % 3, k / 3) - 1.) * .6 * d, l); if (q.b > 0.) v += U.opt.y * (.5 * (U.win.x + U.win.y) - q.r / q.b); }
  float t = clamp((v - U.win.x) / max(U.win.y - U.win.x, 1e-4), 0., 1.); t = pow(t, U.win.z); if (U.opt.x > 0.) t = 1. - t; vec3 c = map(t, U.win.w);
  c = mix(c, vec3(.42, .5, 1.) * (.18 + .9 * dot(c, vec3(.3, .6, .1))), U.over2.y * clamp(p.a / p.b, 0., 1.));
  if (U.over.x > 0.) { float i = clamp((p.g / p.b - U.over.y) / max(U.over.z - U.over.y, 1e-4), 0., 1.), a = U.over.x * (U.over.w > 0. ? i : step(.001, i)); c = mix(c, map(i, U.over2.x), a); }
  o = vec4(mix(none, c, min(1., p.b)), 1);
}
