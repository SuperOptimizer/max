#!/bin/sh
# build.sh: the shaders as numbers for the C program, ../spv.h (needs glslang; GLSLANG: where it lies). Only for who changes a shader
cd "$(dirname "$0")" && G=${GLSLANG:-glslang}; echo "/* made by shaders/build.sh; do not edit */" > ../spv.h
for s in sheet.vert sheet.frag screen.vert screen.frag ui.vert ui.frag; do n=spv_$(echo $s | tr . _); "$G" -V --target-env vulkan1.1 --vn "$n" -o t.h $s > t.log || { cat t.log; exit 1; }; grep -v '^	// ' t.h | sed 's/const uint32_t/static const uint32_t/; /pragma once/d' >> ../spv.h; rm -f t.h t.log; done
