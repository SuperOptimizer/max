// what the programs share; the C side is struct Uni in app.h
layout(std140, set = 0, binding = 0) uniform Uni {
  mat4 mvp;
  vec4 eye;      // in the flat view: the camera over the middle of the view, in voxels (w 1), or the direction it looks in (w 0)
  vec4 inv_;     // 1 / size of the atlas in voxels; w: nodes to a side of what is kept of a patch
  ivec4 lev;     // the level to read, the coarsest one, nearest voxel (1), samples to a pixel's side
  ivec4 mode;    // the mode, layers, rolled (1), ink pictures
  vec4 ray;      // first layer and step, in voxels of the finest level, towards the viewer; what is below this is left out; W scale
  vec4 alpha;    // least, most, threshold, material
  vec4 beer;     // extinction, emission, ambient, gamma
  vec4 light;    // direction on the surface x y, strength, where the surface begins
  vec4 ink[4];   // place on the surface -> place in the picture: u = x * p.x + p.z, v = y * p.y + p.w
  vec4 win;      // colours: black, white, gamma, row of the colour map
  vec4 opt;      // invert, evening out, size of the picture in pixels x y
  vec4 over;     // ink: opacity, from, to, its strength is its opacity (1)
  vec4 over2;    // row of its colour map, tint of bridged ground, -, -
  vec4 area;     // where the picture lies in the window, in pixels: x y w h
  vec4 screen;   // size of the window
} U;
struct Inst { vec4 a; ivec4 b; vec4 c; };   // a: x y of the patch's first node from the middle of the view, voxels to a node, slot. b: the chunk its places count from, x y z. c: that chunk's place in the rolled view
layout(std430, set = 0, binding = 1) readonly buffer Insts { Inst inst[]; };
layout(std430, set = 0, binding = 2) readonly buffer Nodes { uvec4 node[]; };   // place x y z as float bits; normal in 3 x 10 bits , 1 << 30 where there is surface and 1 << 31 where it was bridged, not followed
layout(std430, set = 0, binding = 3) readonly buffer Pages { uint page[]; };
const int E = 81, M = 8;   // nodes to a side of a patch with its margin
