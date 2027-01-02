#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(set = 0, binding = 4) uniform sampler3D atlas; layout(set = 0, binding = 5) uniform sampler2D inks[4];
layout(location = 0) in vec2 f; layout(location = 1) flat in int id; layout(location = 2) in vec2 uv; layout(location = 0) out vec4 o;
Inst I; int S0; float drawn = 0.;   // drawn: how far the last place asked for was bridged
// ---- the scan: chunks of 128^3 in an atlas, found through a table that wraps round every 64 chunks; a chunk that is not there yet is read from the next coarser level ----
uint pg(int l, ivec3 c) { uint e = page[(l << 18) | ((c.z & 63) << 12) | ((c.y & 63) << 6) | (c.x & 63)]; return (e >> 13) == uint(((c.z >> 6) & 127) << 12 | ((c.y >> 6) & 63) << 6 | ((c.x >> 6) & 63)) ? e & 8191u : 0u; }
ivec3 corner(uint e) { int s = int(e) - 2; return ivec3(s & 7, (s >> 3) & 7, s >> 6) * 128; }
float tap(int l, ivec3 b, ivec3 v, float other) { uint e = pg(l, (v >> 7) + b); return e == 0u ? other : e == 1u ? 0. : texelFetch(atlas, corner(e) + (v & 127), 0).r; }
float scan(vec3 q) {   // at q voxels of the finest level from the patch's chunk; -1: nothing loaded there
  for (int l = U.lev.x; l <= U.lev.y; l++) {
    vec3 p = (q + .5) * exp2(-float(l)) - .5; ivec3 n = ivec3(floor(p + .5)), c = n >> 7, b = I.b.xyz >> l; uint e = pg(l, c + b); if (e == 0u) continue; if (e == 1u) return 0.;
    if (U.lev.z != 0) return texelFetch(atlas, corner(e) + (n & 127), 0).r;
    vec3 g = p - vec3(c << 7), h = clamp(g, 0., 127.); float v = textureLod(atlas, (vec3(corner(e)) + h + .5) * U.inv_.xyz, 0.).r; if (g == h) return v;
    ivec3 i = ivec3(floor(p)); vec3 t = p - vec3(i); float s = 0.;   // between two chunks
    for (int k = 0; k < 8; k++) { ivec3 d = ivec3(k & 1, (k >> 1) & 1, k >> 2); vec3 w = mix(1. - t, t, vec3(d)); s += w.x * w.y * w.z * tap(l, b, i + d, v); }
    return s;
  }
  return -1.;
}
// ---- the surface ----
vec3 nrm(uint w) { return (vec3(w & 1023u, (w >> 10) & 1023u, (w >> 20) & 1023u) - 511.) / 511.; }
bool at(vec2 g, out vec3 P, out vec3 N, out vec3 Tu, out vec3 Tv) {
  g = clamp(g + float(M), vec2(0), vec2(E) - 1.001); ivec2 i = ivec2(g); vec2 t = g - vec2(i); int k = S0 + i.y * E + i.x; uvec4 a = node[k], b = node[k + 1], c = node[k + E], d = node[k + E + 1];
  vec3 A = uintBitsToFloat(a.xyz), B = uintBitsToFloat(b.xyz), C = uintBitsToFloat(c.xyz), D = uintBitsToFloat(d.xyz); vec4 w = vec4((1. - t.x) * (1. - t.y), t.x * (1. - t.y), (1. - t.x) * t.y, t.x * t.y);
  P = A * w.x + B * w.y + C * w.z + D * w.w; N = nrm(a.w) * w.x + nrm(b.w) * w.y + nrm(c.w) * w.z + nrm(d.w) * w.w; N /= max(length(N), 1e-6); Tu = mix(B - A, D - C, t.y) / I.a.z; Tv = mix(C - A, D - B, t.x) / I.a.z;
  uvec4 s = uvec4(a.w, b.w, c.w, d.w); drawn = dot(w, vec4(s >> 31)); return dot(w, vec4((s >> 30) & 1u)) > .5;
}
vec3 grad(vec3 q, float h, vec3 a, vec3 b, vec3 n) { return vec3(scan(q + a * h) - scan(q - a * h), scan(q + b * h) - scan(q - b * h), scan(q + n * h) - scan(q - n * h)); }
float lit(vec3 q, vec3 a, vec3 b, vec3 n) {   // raking light on the density at q: 1 where the surface faces the lamp
  vec3 g = -grad(q, exp2(float(U.lev.x)), a, b, n); float m = length(g); if (m < .004) return 1.; vec3 L = normalize(vec3(U.light.xy, .45)); return clamp(dot(g / m, L), 0., 1.);
}
// ---- the modes: 0 maximum, 1 mean, 2 minimum, 3 median, 4 alpha, 5 Beer-Lambert, 6 volumetric, 7 relief, 8 peak, 9 mid-grey; front to back ----
float V[129], here = 0.;   // here: drawn, of the place under the pixel
float blend(vec2 g, out bool ok) {
  vec3 P, N, Tu, Tv; ok = false; int m = U.mode.x, n = 0; vec2 sh = vec2(0); if (!at(g, P, N, Tu, Tv)) return 0.; here = drawn;
  if (m == 6 && U.mode.z == 0) { vec3 d = U.eye.w > 0. ? vec3(I.a.xy + g * I.a.z, 0.) - U.eye.xyz : U.eye.xyz; sh = d.xy / d.z * U.ray.w / I.a.z; }
  float best = 0., acc = 0., A = 0., T = 1., sum = 0., last = -1.; bool tilt = dot(sh, sh) > 1e-9;
  for (int k = 0; k < U.mode.y; k++) {
    float w = U.ray.x - float(k) * U.ray.y; vec3 q = P + N * w, a = Tu, b = Tv, c = N; if (tilt) { vec3 p; if (!at(g + sh * w, p, c, a, b)) continue; q = p + c * w; }
    float v = scan(q); if (v < 0.) continue; ok = true; if (v < U.ray.z) continue;
    bool first = n++ == 0; sum += v;
    if (m == 0 || m == 8) best = first ? v : max(best, v); else if (m == 2) best = first ? v : min(best, v); else if (m == 9) best = first || abs(v - .5) < abs(best - .5) ? v : best; else if (m == 3) V[n - 1] = v;
    else if (m == 4) { float t = clamp((v - U.alpha.x) / max(U.alpha.y - U.alpha.x, 1e-4), 0., 1.); if (A >= U.alpha.z) break; float x = (1. - A) * min(t * U.alpha.w, 1.); acc += x * t; A += x; }
    else if (m == 5) { float x = exp(-U.beer.x * v); acc += v * U.beer.y * T * (1. - x); T *= x; if (T < .001) break; }
    else if (m == 6) { float t = clamp((v - U.alpha.x) / max(U.alpha.y - U.alpha.x, 1e-4), 0., 1.), x = 1. - pow(1. - min(.9999, pow(t, U.beer.w) * U.alpha.w), U.ray.y * exp2(-float(U.lev.w >> 8))); if (x > .002) { float s = U.light.z > 0. ? mix(1., 1.6 * lit(q, normalize(a), normalize(b), c), U.light.z) : 1.; x *= 1. - A; acc += x * v * s; A += x; if (A >= U.alpha.z) break; } }
    else if (m == 7) { if (v >= U.light.w) { float t = last >= 0. ? clamp((U.light.w - last) / max(v - last, 1e-4), 0., 1.) : 1.; q = P + N * (w + (1. - t) * U.ray.y); vec3 G = normalize(Tu), H = normalize(Tv); best = mix(v, .15 + .85 * lit(q, G, H, N), U.light.z) ; A = 1.; break; } last = v; }
  }
  if (n == 0) return 0.;
  if (m == 1) return sum / float(n); if (m == 8) return best - sum / float(n); if (m == 4 || m == 6) return acc; if (m == 5) return min(1., acc + U.beer.z * T); if (m == 7) return A > 0. ? best : 0.;
  if (m == 3) { float lo = 0., hi = 1.; for (int r = 0; r < 9; r++) { float x = .5 * (lo + hi); int c = 0; for (int k = 0; k < n; k++) c += V[k] <= x ? 1 : 0; if (c > n / 2) hi = x; else lo = x; } return hi; }
  return best;
}
void main() {
  I = inst[id]; S0 = int(I.a.w) * E * E; int s = U.lev.w & 255; vec2 dx = dFdx(f) / float(s), dy = dFdy(f) / float(s); float v = 0., w = 0., br = 0.;
  for (int j = 0; j < s; j++) for (int i = 0; i < s; i++) { bool ok; float x = blend(f + dx * (float(i) - .5 * float(s - 1)) + dy * (float(j) - .5 * float(s - 1)), ok); if (ok) v += x, w++, br += here; }
  if (w == 0.) discard;
  float ink = 0.;
  for (int k = 0; k < U.mode.w; k++) { vec2 t = uv * U.ink[k].xy + U.ink[k].zw; if (any(lessThan(t, vec2(0))) || any(greaterThan(t, vec2(1)))) continue; float x = k == 0 ? textureLod(inks[0], t, 0.).r : k == 1 ? textureLod(inks[1], t, 0.).r : k == 2 ? textureLod(inks[2], t, 0.).r : textureLod(inks[3], t, 0.).r; ink = max(ink, x); }
  o = vec4(v / w, ink, 1, br / w);
}
