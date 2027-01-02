/* gpu.c: Vulkan. Two steps to a picture: the surface with its layers blended goes into a picture of half floats (only when something of it changed), then contrast, colours, ink and the controls into the window */
#include "app.h"
#include "font.h"
#include "spv.h"
#define INST(X) X(DestroyInstance) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceQueueFamilyProperties) X(GetPhysicalDeviceMemoryProperties) X(CreateDevice) X(GetDeviceProcAddr) X(EnumerateDeviceExtensionProperties)
#define SURF(X) X(GetPhysicalDeviceSurfaceSupportKHR) X(GetPhysicalDeviceSurfaceCapabilitiesKHR) X(GetPhysicalDeviceSurfaceFormatsKHR)
#define DEV(X) X(GetDeviceQueue) X(DeviceWaitIdle) X(QueueSubmit) X(QueueWaitIdle) X(AllocateMemory) X(FreeMemory) X(MapMemory) X(BindBufferMemory) X(BindImageMemory) X(GetBufferMemoryRequirements) X(GetImageMemoryRequirements) X(CreateBuffer) X(DestroyBuffer) X(CreateImage) X(DestroyImage) X(CreateImageView) X(DestroyImageView) X(CreateSampler) X(CreateShaderModule) X(CreatePipelineLayout) X(CreateGraphicsPipelines) X(CreateRenderPass) X(CreateFramebuffer) X(DestroyFramebuffer) X(CreateDescriptorSetLayout) X(CreateDescriptorPool) X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CreateFence) X(WaitForFences) X(ResetFences) X(CreateSemaphore) X(DestroySemaphore) X(CreateQueryPool) X(GetQueryPoolResults) \
  X(CmdPipelineBarrier) X(CmdCopyBuffer) X(CmdCopyBufferToImage) X(CmdCopyImageToBuffer) X(CmdBlitImage) X(CmdFillBuffer) X(CmdBeginRenderPass) X(CmdEndRenderPass) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdBindVertexBuffers) X(CmdSetViewport) X(CmdSetScissor) X(CmdDraw) X(CmdResetQueryPool) X(CmdWriteTimestamp)
#define SWAP(X) X(CreateSwapchainKHR) X(DestroySwapchainKHR) X(GetSwapchainImagesKHR) X(AcquireNextImageKHR) X(QueuePresentKHR)
#define D(n) static PFN_vk##n vk##n;
INST(D) SURF(D) DEV(D) SWAP(D)
#undef D
#define OK(x) do { const VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "Vulkan: %s: %d\n", #x, (int)r_); exit(1); } } while (0)
enum { FR = 2, UNI = 1024, NINST = 2048, NVTX = 60000, STAGE = 40 << 20, PAGES = 6 << 18, MIPS = 8 };
char gpu_name[256]; double gpu_ms;
typedef struct { VkBuffer b; VkDeviceMemory m; u8 *at; } Buf;
typedef struct { VkImage i; VkDeviceMemory m; VkImageView v; int w, h, d, mips; } Img;
static VkInstance in; static VkPhysicalDevice pd; static VkDevice dev; static VkQueue q; static u32 qf; static VkPhysicalDeviceMemoryProperties mp; static VkPhysicalDeviceProperties pp; static VkSurfaceKHR surf;
static VkSwapchainKHR sc; static VkImage si[8]; static VkImageView sv[8]; static VkFramebuffer sf[8]; static int nsi, W, H; static u32 cur; static VkSemaphore done[8]; static VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM; static bool stale, shown;
static Img off, atlas, pic, dep, ink[4], maps, font; static VkImageView pic0; static VkFramebuffer pf; static VkSampler lin, clampl; static VkRenderPass rs, rw; static VkPipelineLayout pl; static VkDescriptorSetLayout dl; static VkPipeline pipe[3]; static VkQueryPool qp;
static struct { VkCommandBuffer c; VkFence f; VkSemaphore got; VkDescriptorSet s; Buf uni, inst, vtx, st, rb; size_t used; int rbw, rbh, chunks; bool timed; } fr[FR]; static int fi, nslot, npatch, pw, ph; static Buf nodes, pages; static u32 *pagev; static VkCommandPool cp;
static int dirty[65536]; static int ndirty; static bool pall = true; static int statn, statw, stath; static u16 *stat4; static VkCommandBuffer one;

static u32 mem(u32 bits, VkMemoryPropertyFlags f) { for (u32 i = 0; i < mp.memoryTypeCount; i++) if (bits >> i & 1 && (mp.memoryTypes[i].propertyFlags & f) == f) return i; return ~0u; }
static Buf buf(size_t n, VkBufferUsageFlags u, bool host, bool back) {
  Buf b = {0}; OK(vkCreateBuffer(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n, .usage = u}, 0, &b.b)); VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b.b, &r); u32 t = host ? back ? mem(r.memoryTypeBits, 14) : ~0u : mem(r.memoryTypeBits, 1); if (t == ~0u) t = mem(r.memoryTypeBits, host ? 6 : 0);   /* (14: read by the processor; 6: written by it; 1: the card's own) */
  OK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r.size, .memoryTypeIndex = t}, 0, &b.m)); OK(vkBindBufferMemory(dev, b.b, b.m, 0)); if (host) OK(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, (void **)&b.at)); return b;
}
static void unbuf(Buf *b) { if (b->b) vkDestroyBuffer(dev, b->b, 0), vkFreeMemory(dev, b->m, 0); *b = (Buf){0}; }
static VkImageView view(VkImage i, VkFormat f, VkImageViewType t, VkImageAspectFlags a, u32 mips) { VkImageView v; OK(vkCreateImageView(dev, &(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i, .viewType = t, .format = f, .subresourceRange = {a, 0, mips, 0, 1}}, 0, &v)); return v; }
static bool img(Img *o, VkFormat f, int w, int h, int d, int mips, VkImageUsageFlags u) {
  *o = (Img){.w = w, .h = h, .d = d, .mips = mips}; const VkImageAspectFlags a = f == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
  if (vkCreateImage(dev, &(VkImageCreateInfo){VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = d > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D, .format = f, .extent = {(u32)w, (u32)h, (u32)d}, .mipLevels = (u32)mips, .arrayLayers = 1, .samples = 1, .usage = u}, 0, &o->i) != VK_SUCCESS) return false;
  VkMemoryRequirements r; vkGetImageMemoryRequirements(dev, o->i, &r); if (vkAllocateMemory(dev, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r.size, .memoryTypeIndex = mem(r.memoryTypeBits, 1)}, 0, &o->m) != VK_SUCCESS) { vkDestroyImage(dev, o->i, 0); *o = (Img){0}; return false; }
  OK(vkBindImageMemory(dev, o->i, o->m, 0)); o->v = view(o->i, f, d > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D, a, (u32)mips); return true;
}
static void unimg(Img *o) { if (o->i) vkDestroyImageView(dev, o->v, 0), vkDestroyImage(dev, o->i, 0), vkFreeMemory(dev, o->m, 0); *o = (Img){0}; }
static void bar(VkCommandBuffer c, VkImage i, int m0, int mn, VkImageLayout a, VkImageLayout b, VkPipelineStageFlags sa, VkAccessFlags aa, VkPipelineStageFlags sb, VkAccessFlags ab) {
  vkCmdPipelineBarrier(c, sa, sb, 0, 0, 0, 0, 0, 1, &(VkImageMemoryBarrier){VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = aa, .dstAccessMask = ab, .oldLayout = a, .newLayout = b, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = i, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, (u32)m0, (u32)mn, 0, 1}});
}
#define UNDEF VK_IMAGE_LAYOUT_UNDEFINED
#define READ VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
#define DST VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
#define SRC VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
#define S_TOP VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
#define S_COPY VK_PIPELINE_STAGE_TRANSFER_BIT
#define S_FRAG VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
#define S_OUT VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
#define A_W VK_ACCESS_TRANSFER_WRITE_BIT
#define A_R VK_ACCESS_TRANSFER_READ_BIT
#define A_S VK_ACCESS_SHADER_READ_BIT
#define A_C VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
static VkCommandBuffer once(void) { OK(vkBeginCommandBuffer(one, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT})); return one; }
static void once_end(void) { OK(vkEndCommandBuffer(one)); OK(vkQueueSubmit(q, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &one}, 0)); OK(vkQueueWaitIdle(q)); }
static VkBufferImageCopy whole(size_t at, int w, int h, int d) { return (VkBufferImageCopy){.bufferOffset = at, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {(u32)w, (u32)h, (u32)d}}; }
static void put(Img *o, VkFormat f, const void *d, int w, int h, int bytes) {   /* a picture made once */
  unimg(o); if (!img(o, f, w, h, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) { fprintf(stderr, "no memory for a picture of %d x %d\n", w, h); exit(1); }
  const size_t n = (size_t)w * (size_t)h * (size_t)bytes; Buf s = buf(n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, false); memcpy(s.at, d, n); VkCommandBuffer c = once(); bar(c, o->i, 0, 1, UNDEF, DST, S_TOP, 0, S_COPY, A_W); const VkBufferImageCopy k = whole(0, w, h, 1); vkCmdCopyBufferToImage(c, s.b, o->i, DST, 1, &k); bar(c, o->i, 0, 1, DST, READ, S_COPY, A_W, S_FRAG, A_S); once_end(); unbuf(&s);
}
static void describe(void) {
  for (int k = 0; k < FR; k++) {
    VkDescriptorBufferInfo b[4] = {{fr[k].uni.b, 0, UNI}, {fr[k].inst.b, 0, VK_WHOLE_SIZE}, {nodes.b, 0, VK_WHOLE_SIZE}, {pages.b, 0, VK_WHOLE_SIZE}}; VkDescriptorImageInfo i[8] = {{lin, atlas.v, READ}, {clampl, ink[0].v, READ}, {clampl, ink[1].v, READ}, {clampl, ink[2].v, READ}, {clampl, ink[3].v, READ}, {clampl, pic.v, READ}, {clampl, maps.v, READ}, {clampl, font.v, READ}}; VkWriteDescriptorSet w[9]; int n = 0;
    for (u32 j = 0; j < 9; j++) { if (j == 6 && !pic.v) continue; w[n++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = fr[k].s, .dstBinding = j, .descriptorCount = j == 5 ? 4 : 1, .descriptorType = j == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : j < 4 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pBufferInfo = j < 4 ? b + j : 0, .pImageInfo = j < 4 ? 0 : i + (j < 5 ? 0 : j == 5 ? 1 : j - 1)}; }
    vkUpdateDescriptorSets(dev, (u32)n, w, 0, 0);
  }
}
static VkPipeline pipeline(int k) {
  static const struct { const u32 *v, *f; size_t nv, nf; } S[3] = {{spv_sheet_vert, spv_sheet_frag, sizeof spv_sheet_vert, sizeof spv_sheet_frag}, {spv_screen_vert, spv_screen_frag, sizeof spv_screen_vert, sizeof spv_screen_frag}, {spv_ui_vert, spv_ui_frag, sizeof spv_ui_vert, sizeof spv_ui_frag}}; VkShaderModule m[2]; VkPipeline p;
  OK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = S[k].nv, .pCode = S[k].v}, 0, m)); OK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = S[k].nf, .pCode = S[k].f}, 0, m + 1));
  const VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = m[0], .pName = "main"}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = m[1], .pName = "main"}};
  const VkVertexInputBindingDescription vb = {0, sizeof(Vtx), VK_VERTEX_INPUT_RATE_VERTEX}; const VkVertexInputAttributeDescription va[3] = {{0, 0, VK_FORMAT_R32G32_SFLOAT, 0}, {1, 0, VK_FORMAT_R32G32_SFLOAT, 8}, {2, 0, VK_FORMAT_R8G8B8A8_UNORM, 16}}; const VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, .vertexBindingDescriptionCount = k == 2, .pVertexBindingDescriptions = &vb, .vertexAttributeDescriptionCount = k == 2 ? 3 : 0, .pVertexAttributeDescriptions = va};
  const VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = k == 1 ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST}; const VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1}; const VkPipelineRasterizationStateCreateInfo ra = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1};
  const VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = 1}; const VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = k == 0, .depthWriteEnable = k == 0, .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL};
  const VkPipelineColorBlendAttachmentState ba = {.blendEnable = k == 2, .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA, .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE, .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE, .colorWriteMask = 15}; const VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &ba}; const VkDynamicState dy[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR}; const VkPipelineDynamicStateCreateInfo dn = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dy};
  OK(vkCreateGraphicsPipelines(dev, 0, 1, &(VkGraphicsPipelineCreateInfo){VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = st, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &ra, .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb, .pDynamicState = &dn, .layout = pl, .renderPass = k ? rw : rs}, 0, &p)); return p;
}
static void swapchain(void) {
  VkSurfaceCapabilitiesKHR c; OK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surf, &c)); if (c.currentExtent.width != ~0u) W = (int)c.currentExtent.width, H = (int)c.currentExtent.height; stale = W < 1 || H < 1; if (stale) return;
  W = MIN(MAX(W, (int)c.minImageExtent.width), (int)c.maxImageExtent.width), H = MIN(MAX(H, (int)c.minImageExtent.height), (int)c.maxImageExtent.height); VkSwapchainKHR old = sc; u32 n = MAX(3, c.minImageCount); if (c.maxImageCount) n = MIN(n, c.maxImageCount);
  OK(vkCreateSwapchainKHR(dev, &(VkSwapchainCreateInfoKHR){VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, .surface = surf, .minImageCount = n, .imageFormat = fmt, .imageExtent = {(u32)W, (u32)H}, .imageArrayLayers = 1, .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, .preTransform = c.currentTransform, .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, .presentMode = VK_PRESENT_MODE_FIFO_KHR, .clipped = 0, .oldSwapchain = old}, 0, &sc));
  for (int i = 0; i < nsi; i++) vkDestroyFramebuffer(dev, sf[i], 0), vkDestroyImageView(dev, sv[i], 0), vkDestroySemaphore(dev, done[i], 0);
  if (old) vkDestroySwapchainKHR(dev, old, 0);
  n = 8; OK(vkGetSwapchainImagesKHR(dev, sc, &n, si)); nsi = (int)n; for (int i = 0; i < nsi; i++) { sv[i] = view(si[i], fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 1); OK(vkCreateFramebuffer(dev, &(VkFramebufferCreateInfo){VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rw, .attachmentCount = 1, .pAttachments = sv + i, .width = (u32)W, .height = (u32)H, .layers = 1}, 0, sf + i)); OK(vkCreateSemaphore(dev, &(VkSemaphoreCreateInfo){VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}, 0, done + i)); }
}
static void picture(int w, int h) {   /* the picture that the layers are blended into */
  if (w == pw && h == ph) return;
  vkDeviceWaitIdle(dev); if (pf) vkDestroyFramebuffer(dev, pf, 0), vkDestroyImageView(dev, pic0, 0); unimg(&pic), unimg(&dep); for (int k = 0; k < FR; k++) unbuf(&fr[k].rb), fr[k].rbw = 0;
  pw = w, ph = h; int m = 1; while (m < MIPS && MAX(w, h) >> m > 8) m++;
  if (!img(&pic, VK_FORMAT_R16G16B16A16_SFLOAT, w, h, 1, m, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) || !img(&dep, VK_FORMAT_D32_SFLOAT, w, h, 1, 1, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) { fprintf(stderr, "no memory for the window\n"); exit(1); }
  pic0 = view(pic.i, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 1); const VkImageView a[2] = {pic0, dep.v}; OK(vkCreateFramebuffer(dev, &(VkFramebufferCreateInfo){VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rs, .attachmentCount = 2, .pAttachments = a, .width = (u32)w, .height = (u32)h, .layers = 1}, 0, &pf));
  VkCommandBuffer c = once(); bar(c, pic.i, 0, m, UNDEF, READ, S_TOP, 0, S_FRAG, A_S); once_end(); for (int k = 0; k < FR; k++) fr[k].rb = buf((size_t)1024 * 1024 * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, true); describe();
}
bool gpu_open(int w, int h, double mb, int which, bool list) {
  PFN_vkGetInstanceProcAddr gip = (PFN_vkGetInstanceProcAddr)plat_vulkan(); if (!gip) { fprintf(stderr, "Vulkan was not found"); fprintf(stderr, "%s\n", "; on a Mac: brew install molten-vk"); return false; }
  W = w, H = h; const char *sx = plat_surface_ext(), *ie[8]; u32 ni = 0, n = 0; PFN_vkEnumerateInstanceExtensionProperties ee = plat_fn((void *)gip(0, "vkEnumerateInstanceExtensionProperties")); PFN_vkCreateInstance ci = plat_fn((void *)gip(0, "vkCreateInstance")); ee(0, &n, 0); VkExtensionProperties *x = calloc(n + 1, sizeof *x); ee(0, &n, x); VkInstanceCreateFlags fl = 0;
  if (sx) ie[ni++] = "VK_KHR_surface", ie[ni++] = sx;
  for (u32 i = 0; i < n; i++) if (!strcmp(x[i].extensionName, "VK_KHR_portability_enumeration")) ie[ni++] = "VK_KHR_portability_enumeration", fl = 1;
  free(x); const char *ly = "VK_LAYER_KHRONOS_validation"; bool check = getenv("LAYERS_CHECK") != 0; VkResult r = VK_ERROR_LAYER_NOT_PRESENT; for (int k = 0; k < 2 && r == VK_ERROR_LAYER_NOT_PRESENT; k++) { r = ci(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .flags = fl, .pApplicationInfo = &(VkApplicationInfo){VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "layers", .apiVersion = VK_API_VERSION_1_1}, .enabledLayerCount = check, .ppEnabledLayerNames = &ly, .enabledExtensionCount = ni, .ppEnabledExtensionNames = ie}, 0, &in); if (r == VK_ERROR_LAYER_NOT_PRESENT && check) fprintf(stderr, "the checking layer is not on this machine: going on without it\n"), check = false; } if (r) { fprintf(stderr, "Vulkan did not start (%d)\n", (int)r); return false; }
#define D(n) vk##n = plat_fn((void *)gip(in, "vk" #n));
  INST(D) if (sx) { SURF(D) OK(plat_surface(in, gip, &surf)); }
#undef D
  VkPhysicalDevice all[16]; n = 16; vkEnumeratePhysicalDevices(in, &n, all); int best = -1, bs = -1; for (int i = 0; i < (int)n; i++) {
    VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(all[i], &p); u32 nq = 16; VkQueueFamilyProperties qs[16]; vkGetPhysicalDeviceQueueFamilyProperties(all[i], &nq, qs); int f = -1; for (int j = 0; j < (int)nq && f < 0; j++) { VkBool32 can = 1; if (surf) vkGetPhysicalDeviceSurfaceSupportKHR(all[i], (u32)j, surf, &can); if (can && qs[j].queueFlags & 1) f = j; }
    if (list) printf("%d: %s\n", i, p.deviceName); const int s = f < 0 ? -1 : i == which ? 100 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1; if (s > bs) bs = s, best = i, qf = (u32)f;
  }
  if (best < 0) { fprintf(stderr, "no graphics card that Vulkan can draw with\n"); return false; } pd = all[best]; vkGetPhysicalDeviceProperties(pd, &pp); vkGetPhysicalDeviceMemoryProperties(pd, &mp); snprintf(gpu_name, sizeof gpu_name, "%s", pp.deviceName);
  const char *de[4]; u32 nd = 0; n = 0; vkEnumerateDeviceExtensionProperties(pd, 0, &n, 0); x = calloc(n + 1, sizeof *x); vkEnumerateDeviceExtensionProperties(pd, 0, &n, x); for (u32 i = 0; i < n; i++) if (!strcmp(x[i].extensionName, "VK_KHR_portability_subset")) de[nd++] = "VK_KHR_portability_subset"; free(x); if (surf) de[nd++] = "VK_KHR_swapchain";
  const float pr = 1; OK(vkCreateDevice(pd, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &pr}, .enabledExtensionCount = nd, .ppEnabledExtensionNames = de}, 0, &dev));
  PFN_vkGetDeviceProcAddr gdp = vkGetDeviceProcAddr;
#define D(n) vk##n = plat_fn((void *)gdp(dev, "vk" #n));
  DEV(D) if (surf) { SWAP(D) }
#undef D
  vkGetDeviceQueue(dev, qf, 0, &q); OK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qf}, 0, &cp)); OK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .commandBufferCount = 1}, &one));
  if (surf) { VkSurfaceFormatKHR sfm[64]; n = 64; vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surf, &n, sfm); bool have = false; for (u32 i = 0; i < n; i++) have |= sfm[i].format == fmt; if (!have) fmt = sfm[0].format; }
  OK(vkCreateSampler(dev, &(VkSamplerCreateInfo){VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = 1, .minFilter = 1, .mipmapMode = 1, .addressModeU = 2, .addressModeV = 2, .addressModeW = 2, .maxLod = 16}, 0, &clampl)); lin = clampl;
  /* the scan's atlas: 8 x 8 chunks across, as many deep as there is room for */
  VkDeviceSize heap = 0; for (u32 i = 0; i < mp.memoryHeapCount; i++) if (mp.memoryHeaps[i].flags & 1) heap = MAX(heap, mp.memoryHeaps[i].size);
  if (mb <= 0) mb = MIN(2048, (double)heap / 1048576 / 4);
  for (int d = MIN((int)(mb / 128), (int)pp.limits.maxImageDimension3D / 128); d >= 2 && !atlas.i; d = d * 3 / 4) if (img(&atlas, VK_FORMAT_R8_UNORM, 1024, 1024, d * 128, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) nslot = 64 * d;
  if (!atlas.i) { fprintf(stderr, "no memory on %s\n", gpu_name); return false; } npatch = 900;
  nodes = buf((size_t)npatch * PE * PE * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, false); pages = buf(PAGES * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, false); pagev = calloc(PAGES, 4);
  VkCommandBuffer c = once(); bar(c, atlas.i, 0, 1, UNDEF, READ, S_TOP, 0, S_FRAG, A_S); vkCmdFillBuffer(c, pages.b, 0, VK_WHOLE_SIZE, 0); once_end();
  VkAttachmentDescription at[2] = {{0, VK_FORMAT_R16G16B16A16_SFLOAT, 1, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, UNDEF, SRC}, {0, VK_FORMAT_D32_SFLOAT, 1, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, UNDEF, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL}};
  const VkAttachmentReference ca = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, da = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL}; VkSubpassDescription sp = {.colorAttachmentCount = 1, .pColorAttachments = &ca, .pDepthStencilAttachment = &da}; VkSubpassDependency dp[2] = {{VK_SUBPASS_EXTERNAL, 0, S_COPY | S_FRAG | S_OUT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, S_OUT | S_FRAG | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, A_W | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, A_C | A_S | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT, 0}, {0, VK_SUBPASS_EXTERNAL, S_OUT, S_COPY, A_C, A_R, 0}};
  OK(vkCreateRenderPass(dev, &(VkRenderPassCreateInfo){VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 2, .pAttachments = at, .subpassCount = 1, .pSubpasses = &sp, .dependencyCount = 2, .pDependencies = dp}, 0, &rs));
  at[0].format = fmt, at[0].finalLayout = surf ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : SRC; sp.pDepthStencilAttachment = 0; dp[0] = (VkSubpassDependency){VK_SUBPASS_EXTERNAL, 0, S_OUT | S_COPY, S_OUT | S_FRAG, A_W, A_C | A_S, 0}; dp[1] = (VkSubpassDependency){0, VK_SUBPASS_EXTERNAL, S_OUT, S_COPY, A_C, A_R, 0};
  OK(vkCreateRenderPass(dev, &(VkRenderPassCreateInfo){VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 1, .pAttachments = at, .subpassCount = 1, .pSubpasses = &sp, .dependencyCount = 2, .pDependencies = dp}, 0, &rw));
  VkDescriptorSetLayoutBinding lb[9]; for (u32 j = 0; j < 9; j++) lb[j] = (VkDescriptorSetLayoutBinding){j, j == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : j < 4 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, j == 5 ? 4 : 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0};
  OK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 9, .pBindings = lb}, 0, &dl)); OK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dl}, 0, &pl));
  const VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, FR}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * FR}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8 * FR}}; VkDescriptorPool dpl; OK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = FR, .poolSizeCount = 3, .pPoolSizes = ps}, 0, &dpl));
  for (int k = 0; k < FR; k++) {
    OK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpl, .descriptorSetCount = 1, .pSetLayouts = &dl}, &fr[k].s)); OK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .commandBufferCount = 1}, &fr[k].c)); OK(vkCreateFence(dev, &(VkFenceCreateInfo){VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = 1}, 0, &fr[k].f)); OK(vkCreateSemaphore(dev, &(VkSemaphoreCreateInfo){VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}, 0, &fr[k].got));
    fr[k].uni = buf(UNI, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, false), fr[k].inst = buf(NINST * sizeof(Inst), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, false), fr[k].vtx = buf(NVTX * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true, false), fr[k].st = buf(STAGE, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, false);
  }
  OK(vkCreateQueryPool(dev, &(VkQueryPoolCreateInfo){VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 * FR}, 0, &qp)); const u8 z = 0; for (int k = 0; k < 4; k++) put(&ink[k], VK_FORMAT_R8_UNORM, &z, 1, 1, 1); static u8 zm[256 * 16 * 4]; put(&maps, VK_FORMAT_R8G8B8A8_UNORM, zm, 256, 16, 4); put(&font, VK_FORMAT_R8_UNORM, font_px, FONT_W, FONT_H, 1);
  if (surf) swapchain(); else { img(&off, fmt, W, H, 1, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT); OK(vkCreateFramebuffer(dev, &(VkFramebufferCreateInfo){VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rw, .attachmentCount = 1, .pAttachments = &off.v, .width = (u32)W, .height = (u32)H, .layers = 1}, 0, sf)); }
  picture(16, 16); for (int k = 0; k < 3; k++) pipe[k] = pipeline(k); return true;
}
void gpu_resize(int w, int h) { if (w != W || h != H) W = w, H = h, stale = true; }
int gpu_slots(void) { return nslot; } int gpu_patches(void) { return npatch; } void gpu_idle(void) { vkDeviceWaitIdle(dev); }
static const VkMemoryBarrier toread = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = A_W, .dstAccessMask = A_S}, towrite = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = A_S, .dstAccessMask = A_W};
#define S_BOTH (S_FRAG | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT)
bool gpu_begin(void) {
  if (surf && stale) { vkDeviceWaitIdle(dev); swapchain(); if (stale) return false; }
  OK(vkWaitForFences(dev, 1, &fr[fi].f, 1, ~0ull));
  if (fr[fi].timed) { u64 t[2]; if (!vkGetQueryPoolResults(dev, qp, (u32)(2 * fi), 2, 16, t, 8, VK_QUERY_RESULT_64_BIT)) gpu_ms = (double)(t[1] - t[0]) * pp.limits.timestampPeriod * 1e-6; fr[fi].timed = false; }
  if (fr[fi].rbw) { const int w = fr[fi].rbw, h = fr[fi].rbh; stat4 = realloc(stat4, (size_t)w * (size_t)h * 8); memcpy(stat4, fr[fi].rb.at, (size_t)w * (size_t)h * 8); statw = w, stath = h, statn++; fr[fi].rbw = 0; }
  if (surf) { const VkResult r = vkAcquireNextImageKHR(dev, sc, ~0ull, fr[fi].got, 0, &cur); if (r == VK_ERROR_OUT_OF_DATE_KHR) { stale = true; return gpu_begin(); } if (r != VK_SUBOPTIMAL_KHR) OK(r); }
  OK(vkResetFences(dev, 1, &fr[fi].f)); OK(vkBeginCommandBuffer(fr[fi].c, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT})); fr[fi].used = 0, fr[fi].chunks = 0; vkCmdPipelineBarrier(fr[fi].c, S_BOTH, S_COPY, 0, 1, &towrite, 0, 0, 0, 0); return true;
}
static u8 *room(size_t n, size_t *at) { const size_t a = (fr[fi].used + 15) & ~(size_t)15; if (a + n > STAGE) return 0; *at = a, fr[fi].used = a + n; return fr[fi].st.at + a; }
bool gpu_chunk(int slot, const u8 *d) {
  size_t at; if (fr[fi].chunks >= 16) return false; u8 *p = room(2097152, &at); if (!p) return false; memcpy(p, d, 2097152); if (!fr[fi].chunks++) bar(fr[fi].c, atlas.i, 0, 1, READ, DST, S_FRAG, A_S, S_COPY, A_W);
  VkBufferImageCopy k = whole(at, 128, 128, 128); k.imageOffset = (VkOffset3D){(slot & 7) * 128, (slot >> 3 & 7) * 128, (slot >> 6) * 128}; vkCmdCopyBufferToImage(fr[fi].c, fr[fi].st.b, atlas.i, DST, 1, &k); return true;
}
bool gpu_patch(int slot, const u32 (*node)[4]) { size_t at; const size_t n = PE * PE * 16; if (fr[fi].used > STAGE - 3000000) return false; u8 *p = room(n, &at); if (!p) return false; memcpy(p, node, n); const VkBufferCopy k = {at, (size_t)slot * n, n}; vkCmdCopyBuffer(fr[fi].c, fr[fi].st.b, nodes.b, 1, &k); return true; }
void gpu_page(int at, u32 v) { if (pagev[at] == v) return; pagev[at] = v; if (ndirty < 65536) dirty[ndirty++] = at; else pall = true; }
void gpu_end(const Frame *f) {
  VkCommandBuffer c = fr[fi].c; VkDescriptorSet s = fr[fi].s;
  if (ndirty) {
    size_t at; VkBufferCopy *k = malloc((size_t)ndirty * sizeof *k); u32 *p = (u32 *)(void *)room((size_t)ndirty * 4, &at);
    if (p && !pall) { for (int i = 0; i < ndirty; i++) p[i] = pagev[dirty[i]], k[i] = (VkBufferCopy){at + 4 * (size_t)i, 4 * (size_t)dirty[i], 4}; vkCmdCopyBuffer(c, fr[fi].st.b, pages.b, (u32)ndirty, k); ndirty = 0; }
    else if ((p = (u32 *)(void *)room(PAGES * 4, &at))) { memcpy(p, pagev, PAGES * 4); k[0] = (VkBufferCopy){at, 0, PAGES * 4}; vkCmdCopyBuffer(c, fr[fi].st.b, pages.b, 1, k); ndirty = 0, pall = false; }
    else pall = true;
    free(k);
  }
  if (fr[fi].chunks) bar(c, atlas.i, 0, 1, DST, READ, S_COPY, A_W, S_FRAG, A_S);
  vkCmdPipelineBarrier(c, S_COPY, S_BOTH, 0, 1, &toread, 0, 0, 0, 0);
  const int aw = MAX(8, (int)f->u.area[2]), ah = MAX(8, (int)f->u.area[3]); picture(aw, ah); memcpy(fr[fi].uni.at, &f->u, sizeof f->u); const int ni = MIN(f->ninst, NINST), nv = MIN(f->nvtx, NVTX); memcpy(fr[fi].inst.at, f->inst, (size_t)ni * sizeof(Inst)); memcpy(fr[fi].vtx.at, f->vtx, (size_t)nv * sizeof(Vtx));
  vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &s, 0, 0);
  if (f->sheet) {
    vkCmdResetQueryPool(c, qp, (u32)(2 * fi), 2); vkCmdWriteTimestamp(c, S_TOP, qp, (u32)(2 * fi)); VkClearValue cl[2] = {0}; cl[1].depthStencil.depth = 1;
    vkCmdBeginRenderPass(c, &(VkRenderPassBeginInfo){VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rs, .framebuffer = pf, .renderArea = {{0, 0}, {(u32)aw, (u32)ah}}, .clearValueCount = 2, .pClearValues = cl}, VK_SUBPASS_CONTENTS_INLINE); const VkViewport v = {0, 0, (float)aw, (float)ah, 0, 1}; const VkRect2D r = {{0, 0}, {(u32)aw, (u32)ah}}; vkCmdSetViewport(c, 0, 1, &v); vkCmdSetScissor(c, 0, 1, &r);
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[0]); if (ni) vkCmdDraw(c, f->u.mode[2] ? 64 * 64 * 6 : 6, (u32)ni, 0, 0); vkCmdEndRenderPass(c); vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, (u32)(2 * fi + 1)); fr[fi].timed = true;
    int w = aw, h = ah, k0 = 0; for (int m = 1; m < pic.mips; m++) {   /* made smaller, again and again; the picture itself lies as a source already */
      const int nw = MAX(1, w / 2), nh = MAX(1, h / 2); bar(c, pic.i, m, 1, UNDEF, DST, S_COPY | S_FRAG, 0, S_COPY, A_W); const VkImageBlit b = {{VK_IMAGE_ASPECT_COLOR_BIT, (u32)m - 1, 0, 1}, {{0, 0, 0}, {w, h, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, (u32)m, 0, 1}, {{0, 0, 0}, {nw, nh, 1}}}; vkCmdBlitImage(c, pic.i, SRC, pic.i, DST, 1, &b, VK_FILTER_LINEAR); bar(c, pic.i, m, 1, DST, SRC, S_COPY, A_W, S_COPY, A_R); w = nw, h = nh; if (MAX(aw, ah) >> k0 > 1000) k0 = m;
    }
    if (f->stats) { const int rw_ = MAX(1, aw >> k0), rh = MAX(1, ah >> k0); VkBufferImageCopy k = whole(0, rw_, rh, 1); k.imageSubresource.mipLevel = (u32)k0; vkCmdCopyImageToBuffer(c, pic.i, SRC, fr[fi].rb.b, 1, &k); fr[fi].rbw = rw_, fr[fi].rbh = rh; vkCmdPipelineBarrier(c, S_COPY, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &(VkMemoryBarrier){VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = A_W, .dstAccessMask = VK_ACCESS_HOST_READ_BIT}, 0, 0, 0, 0); }
    bar(c, pic.i, 0, pic.mips, SRC, READ, S_COPY, A_R, S_FRAG, A_S);
  }
  const VkClearValue bg = {0}; vkCmdBeginRenderPass(c, &(VkRenderPassBeginInfo){VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rw, .framebuffer = sf[surf ? cur : 0], .renderArea = {{0, 0}, {(u32)W, (u32)H}}, .clearValueCount = 1, .pClearValues = &bg}, VK_SUBPASS_CONTENTS_INLINE); const VkViewport v = {0, 0, (float)W, (float)H, 0, 1}; const VkRect2D r = {{0, 0}, {(u32)W, (u32)H}}; vkCmdSetViewport(c, 0, 1, &v); vkCmdSetScissor(c, 0, 1, &r);
  vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[1]); vkCmdDraw(c, 4, 1, 0, 0); if (nv) { const VkDeviceSize z = 0; vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe[2]); vkCmdBindVertexBuffers(c, 0, 1, &fr[fi].vtx.b, &z); vkCmdDraw(c, (u32)nv, 1, 0, 0); } vkCmdEndRenderPass(c); OK(vkEndCommandBuffer(c));
  const VkPipelineStageFlags wm = S_OUT; OK(vkQueueSubmit(q, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .waitSemaphoreCount = surf != 0, .pWaitSemaphores = &fr[fi].got, .pWaitDstStageMask = &wm, .commandBufferCount = 1, .pCommandBuffers = &c, .signalSemaphoreCount = surf != 0, .pSignalSemaphores = done + cur}, fr[fi].f));
  if (surf) { const VkResult e = vkQueuePresentKHR(q, &(VkPresentInfoKHR){VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1, .pWaitSemaphores = done + cur, .swapchainCount = 1, .pSwapchains = &sc, .pImageIndices = &cur}); if (e == VK_ERROR_OUT_OF_DATE_KHR || e == VK_SUBOPTIMAL_KHR) stale = true; else OK(e); }
  shown = true; fi = (fi + 1) % FR;
}
void gpu_ink(int k, const u8 *d, int w, int h) { const u8 z = 0; vkDeviceWaitIdle(dev); put(&ink[k], VK_FORMAT_R8_UNORM, d ? d : &z, d ? w : 1, d ? h : 1, 1); describe(); }
void gpu_maps(const u8 *rgba) { vkDeviceWaitIdle(dev); put(&maps, VK_FORMAT_R8G8B8A8_UNORM, rgba, 256, 16, 4); describe(); }
int gpu_stats(const u16 **h4, int *w, int *h) { *h4 = stat4, *w = statw, *h = stath; return statn; }
u8 *gpu_shot(int *w, int *h) {
  if (!shown) return 0; vkDeviceWaitIdle(dev); const size_t n = (size_t)W * (size_t)H * 4; Buf b = buf(n, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, true); VkCommandBuffer c = once(); VkImage i = surf ? si[cur] : off.i; if (surf) bar(c, i, 0, 1, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, SRC, S_OUT, 0, S_COPY, A_R); const VkBufferImageCopy k = whole(0, W, H, 1); vkCmdCopyImageToBuffer(c, i, SRC, b.b, 1, &k); if (surf) bar(c, i, 0, 1, SRC, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, S_COPY, A_R, S_OUT, 0); once_end();
  u8 *o = malloc(n); for (size_t j = 0; j < n; j += 4) { const bool bgr = fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB; o[j] = b.at[j + (bgr ? 2 : 0)], o[j + 1] = b.at[j + 1], o[j + 2] = b.at[j + (bgr ? 0 : 2)], o[j + 3] = 255; } unbuf(&b); *w = W, *h = H; return o;
}
