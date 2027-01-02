#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(location = 0) out vec2 uv;
void main() { vec2 c = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1); uv = c; gl_Position = vec4((U.area.xy + c * U.area.zw) / U.screen.xy * 2. - 1., 0, 1); }
