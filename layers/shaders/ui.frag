#version 450
layout(set = 0, binding = 8) uniform sampler2D font; layout(location = 0) in vec2 uv; layout(location = 1) in vec4 col; layout(location = 0) out vec4 o;
void main() { float a = 1.; if (uv.x >= 0.) { float d = textureLod(font, uv, 0.).r, w = max(fwidth(d) * .7, .02); a = smoothstep(.5 - w, .5 + w, d); } o = vec4(col.rgb, col.a * a); }
