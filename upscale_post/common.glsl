layout(set = 0, binding = 0, rgba16f) uniform image2D io;  // the upscaler's output (TAA or FSR 3.1), read-write
layout(set = 0, binding = 1, rgba16f) uniform image2D cp;  // our copy of it (an FSR 3.1 history image free this frame)
layout(set = 0, binding = 2, r32f) uniform image2D st;     // 2x1: [0] the smoothed mean luminance
layout(push_constant) uniform P { uint w; uint h; float sharp; uint grade; uint reset; } pc;
