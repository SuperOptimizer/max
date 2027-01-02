#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(location = 0) in vec2 p; layout(location = 1) in vec2 t; layout(location = 2) in vec4 c; layout(location = 0) out vec2 uv; layout(location = 1) out vec4 col;
void main() { uv = t; col = c; gl_Position = vec4(p / U.screen.xy * 2. - 1., 0, 1); }
