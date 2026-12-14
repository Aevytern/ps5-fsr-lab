/* fsr4up.inc (2026-12-06): AMD FSR 4.1.1 (the INT8 network, Quality: 2560x1440 -> 3840x2160) in the place of
 * FSR 3.1 (fsr31up.inc), with a live switch between the two. The user: «خلنا نبني اساس الصورة والجودة والجمال».
 *
 * Shaders: AMD's original DXIL of the 28 Quality-4K passes (SDK DLL d0dcccc7, found by vkd3d hash through fsr4vk's
 * fsr411 manifest) -> dxil-spirv with the GLSL450 memory model and classic bindings -> lds_arrays.py -> rebind.py
 * (one binding per register: SRV +0, UAV +32, CBV +64, sampler +96). They are read from /data/ps5-fsr4/ at start
 * (<name>.spv + <name>.bind; chain.txt names the 28 in order), so a pass can be swapped without a rebuild.
 * Resources and constants follow fsr4vk (native/quality-context.hpp, fsr411-recorder.hpp; provider/ffx_vk_provider.cpp):
 *   pass 0 = auto exposure (SPD): t0 colour, u0 counter (1x1 R32UI), u1 mip (160x90 R32F), u2 exposure (2x1 R32F),
 *            b0 = SPD constants (slot + 512)
 *   pass 1 = pre: t0 history, t1 motion, t2 depth, t3 colour, t4 recurrent, t17 exposure, t18 initializers,
 *            u3 reprojected, u11 scratch, b1 = main constants (slot + 0), s0 linear clamp
 *   passes 2-26 = the network and its tensor borders: t18 initializers, u11 scratch, b0 = tensor sizes (slot + 1024)
 *   pass 27 = post: t3 colour, t9 reprojected, t17 exposure, u1 history, u2 OUTPUT, u6 recurrent, u11 scratch, b1
 * The game's four images (colour, depth, motion, the 4K output) are FSR 3.1's raw views (same slot lending, same
 * record point). ps5vk ends every dispatch with a CS partial flush, so no barriers are recorded (as fsr31up).
 * Compiles take seconds (2.8 s - 6.2 s for the big passes), so they run on their own thread inside Sword's arena
 * (lsfg_heap_scope) with ps5vk's disk cache in /data/ps5-fsr4/cache: FSR 3.1 runs until FSR 4 is ready.
 * Live pick: L1 + R1 + OPTIONS toggles FSR 4 <-> FSR 3.1 (a note says which); /data/ps5-fg-fsr4-off starts on 3.1.
 * Log lines "fsr4up:". */
#define F4_DIR "/data/ps5-fsr4"
#include "f4_zero_spv.h" /* the scratch clear (f4_zero.comp) */
#define F4_NP 28
#define F4_SLOT 2048u
#define F4_NB 16
static const uint16_t F4_GROUPS[F4_NP][2] = {
    {40, 23}, {240, 135}, {188, 1}, {30, 1080}, {188, 1}, {30, 1080}, {188, 1}, {15, 540}, {94, 1}, {15, 540},
    {94, 1}, {15, 540}, {94, 1}, {8, 270}, {47, 1}, {8, 270}, {47, 1}, {8, 270}, {47, 1}, {8, 270},
    {94, 1}, {15, 540}, {94, 1}, {15, 540}, {188, 1}, {30, 1080}, {188, 1}, {120, 68}}; /* the manifest, 4K Quality */
enum
{
    F4_I_HIST = 0, F4_I_REPROJ, F4_I_RECUR, F4_I_EXPO, F4_I_CNT, F4_I_MIP, F4_I_ESM /* the smoothed exposure (esm pass) */, F4_I_N
};
struct f4_main
{
    float inv_size[2], scale[2], inv_scale[2], jitter[2], mv_scale[2], tex_size[2], max_render_size[2], mvjc[2];
    uint32_t width, height, reset, width_lr, height_lr;
    float pre_exposure, previous_pre_exposure;
    uint32_t rcas_enabled;
    float rcas_sharpness, padding;
};
static_assert(sizeof(f4_main) == 104, "fsr4 main constants");
struct f4_spd
{
    uint32_t mips, groups, offset[2];
    float inverse_size[2], pre_exposure, pad;
};
struct f4_bind
{
    uint16_t binding;
    int8_t kind;
    uint8_t reg;
};
static volatile int g_f4_state = 0; /* 0 off, 1 compiling, 2 READY, -1 failed */
static volatile bool g_f4_use = true;  /* the live pick (FSR 4 when ready) */
static volatile int g_f4_snap = 0; /* the present thread saves one real frame (/data/ps5-fg-fsr4-snap appeared) */
static volatile uint32_t g_f4_note = 0; /* the menu shows a note (menu.inc patch) */
static volatile uint8_t g_f4_slot_reset[F31_RING] = {}; /* the record asks the apply of the same frame for reset = 1 */
static int g_f4_sw_prev = -1;
static VkDevice g_f4_dev = VK_NULL_HANDLE;
static VkPipeline g_f4_pipe[F4_NP] = {};
static VkPipelineLayout g_f4_pl[F4_NP] = {};
static VkDescriptorSetLayout g_f4_dsl[F4_NP] = {};
static VkDescriptorSet g_f4_set[F4_NP][F31_RING] = {};
static f4_bind g_f4_b[F4_NP][F4_NB] = {};
static uint8_t g_f4_nb[F4_NP] = {};
/* a pass's dispatch size: <name>.grp "gx gy gz" when present (the ps5-fsr4 kernels: bizkut/ps5-fsr4, built from source by
 * fsr4bb/bb_dump.c + bb_export.py), else the manifest's F4_GROUPS; a chain may then have fewer than 28 passes */
static uint32_t g_f4_grp[F4_NP][3] = {};
static int g_f4_nchain = F4_NP;
static void *g_f4_wts_map = nullptr; /* the weights buffer stays mapped: a debug pass may write a readout there */
static size_t g_f4_wts_n = 0;
static VkBuffer g_f4_wts = VK_NULL_HANDLE; /* weights.bin: the model + the generated kernels' weight tables (t18 as a storage buffer) */
static char g_f4_name[F4_NP][24] = {};
static VkImageView g_f4_view[F4_I_N] = {};
static VkFormat g_f4_fmt[F4_I_N] = {};
static uint32_t g_f4_w[F4_I_N] = {}, g_f4_h[F4_I_N] = {};
static VkDescriptorSet g_f4_clear_set[F4_I_N] = {};
static VkBuffer g_f4_scratch = VK_NULL_HANDLE, g_f4_init = VK_NULL_HANDLE, g_f4_ubo = VK_NULL_HANDLE;
static VkBufferView g_f4_scratch_v = VK_NULL_HANDLE, g_f4_init_v = VK_NULL_HANDLE;
static VkBufferView g_f4_tbl_v[F4_NP] = {}; /* a pass's constant table (<name>.tbl, private_tables.py), binding 30 */
static VmaAllocator g_f4_alloc = VK_NULL_HANDLE;
/* the scratch is zeroed before every frame, as fsr4vk's reference runner does (vkCmdFillBuffer before the passes,
 * quality-context.hpp: "Retain the zero-initialized scratch behavior"); ours never did - the network read leftovers */
static VkPipeline g_f4_zero_pipe = VK_NULL_HANDLE;
static VkPipelineLayout g_f4_zero_pl = VK_NULL_HANDLE;
static VkDescriptorSet g_f4_zero_set = VK_NULL_HANDLE;
static bool f4_zero_init(VkDevice device)
{
    VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.bindingCount = 1;
    lci.pBindings = &b;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(device, &lci, nullptr, &dsl) != VK_SUCCESS)
        return false;
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1;
    pci.pSetLayouts = &dsl;
    pci.pushConstantRangeCount = 1;
    pci.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(device, &pci, nullptr, &g_f4_zero_pl) != VK_SUCCESS)
        return false;
    VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(f4_zero_spv);
    smi.pCode = f4_zero_spv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smi, nullptr, &mod) != VK_SUCCESS)
        return false;
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = g_f4_zero_pl;
    lsfg_heap_scope(1);
    const bool ok = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_f4_zero_pipe) == VK_SUCCESS;
    lsfg_heap_scope(-1);
    if (!ok)
        return false;
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1};
    VkDescriptorPoolCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dci.maxSets = 1;
    dci.poolSizeCount = 1;
    dci.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(device, &dci, nullptr, &pool) != VK_SUCCESS)
        return false;
    VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    if (vkAllocateDescriptorSets(device, &ai, &g_f4_zero_set) != VK_SUCCESS)
        return false;
    VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = g_f4_zero_set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
    w.pTexelBufferView = &g_f4_scratch_v;
    vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
    return true;
}
static uint8_t *g_f4_ubo_map = nullptr;
static bool g_f4_cleared = false;
static uint32_t g_f4_mask = 0xffffffffu;
static int g_f4_npass = F4_NP; /* /data/ps5-fsr4/npass.txt: only the first n passes (a bisect of a GPU hang) */
static bool g_f4_cache_only = false; /* no resources: compile for the disk cache only */
static uint64_t g_f4_last_frame = 0, g_f4_compile_ms = 0; /* g_f4_blocks: fsr31up.inc */

static void *f4up_read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = n > 0 ? malloc((size_t)n + 1) : nullptr;
    if (p && fread(p, 1, (size_t)n, f) != (size_t)n)
    {
        free(p);
        p = nullptr;
    }
    fclose(f);
    if (p)
        ((char *)p)[n] = 0;
    *size = p ? (size_t)n : 0;
    return p;
}

/* FSR 4's AMD material (the network passes, weights.bin, initializers.bin) is not shipped with this project: the player
 * brings ONE file, /data/ps5-fsr4/fsr4.pack (tools/make_fsr4_pack.py), as with Lossless.dll for LSFG. The project's own
 * passes (esm, rcas) and chain.txt are built in (f4_builtin.h). A name found in neither is read from F4_DIR, so an
 * unpacked folder still works. */
#include "f4_builtin.h"
static unsigned char *g_f4_pack = nullptr;
static size_t g_f4_pack_n = 0;
static bool g_f4_pack_tried = false, g_f4_nopack = false;
static void f4_pack_load(void)
{
    if (g_f4_pack_tried)
        return;
    g_f4_pack_tried = true;
    size_t n = 0;
    unsigned char *p = (unsigned char *)f4up_read_file(F4_DIR "/fsr4.pack", &n);
    uint32_t ver = 0, cnt = 0;
    if (p && n >= 16 && memcmp(p, "FSR4PACK", 8) == 0)
        memcpy(&ver, p + 8, 4), memcpy(&cnt, p + 12, 4);
    bool ok = ver == 1 && cnt > 0 && cnt < 4096 && 16 + (size_t)cnt * 40 <= n;
    for (uint32_t i = 0; ok && i < cnt; i++)
    {
        uint32_t off = 0, sz = 0;
        memcpy(&off, p + 16 + i * 40 + 32, 4);
        memcpy(&sz, p + 16 + i * 40 + 36, 4);
        ok = (size_t)off + sz <= n;
    }
    if (!ok)
    {
        free(p);
        g_f4_nopack = true;
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: no valid " F4_DIR "/fsr4.pack (%u bytes) - FSR 4 needs it\n",
             (unsigned)n);
        return;
    }
    g_f4_pack = p, g_f4_pack_n = n;
    flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: fsr4.pack %u bytes, %u files\n", (unsigned)n, (unsigned)cnt);
}
static void f4_pack_free(void)
{
    free(g_f4_pack);
    g_f4_pack = nullptr;
    g_f4_pack_n = 0; /* stays tried: later reads (mask.txt) never load it again */
}
static void *f4_copy(const void *d, size_t n, size_t *size)
{
    char *c = (char *)malloc(n + 1);
    if (c)
        memcpy(c, d, n), c[n] = 0;
    *size = c ? n : 0;
    return c;
}
static void *f4up_read(const char *path, size_t *size)
{
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    for (const f4_builtin_ent &e : k_f4_builtin)
        if (strcmp(e.name, base) == 0)
            return f4_copy(e.data, e.size, size);
    f4_pack_load();
    if (g_f4_pack)
    {
        uint32_t cnt = 0;
        memcpy(&cnt, g_f4_pack + 12, 4);
        for (uint32_t i = 0; i < cnt; i++)
        {
            const unsigned char *ent = g_f4_pack + 16 + i * 40;
            char nm[33] = {};
            memcpy(nm, ent, 32);
            if (strcmp(nm, base) == 0)
            {
                uint32_t off = 0, sz = 0;
                memcpy(&off, ent + 32, 4);
                memcpy(&sz, ent + 36, 4);
                return f4_copy(g_f4_pack + off, sz, size);
            }
        }
    }
    return f4up_read_file(path, size);
}

static bool f4_image(VkDevice device, VmaAllocator allocator, int id, VkFormat fmt, uint32_t w, uint32_t h)
{
    VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo aci = {};
    aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VkResult r = vmaCreateImage(allocator, &ici, &aci, &image, &alloc, nullptr);
    if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY)
    {
        aci.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        r = vmaCreateImage(allocator, &ici, &aci, &image, &alloc, nullptr);
    }
    if (r != VK_SUCCESS)
    {
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: image %d (format %d, %ux%u) FAILED rc %d\n", id, (int)fmt, w, h, (int)r);
        return false;
    }
    VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = fmt;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(device, &vci, nullptr, &g_f4_view[id]) != VK_SUCCESS)
        return false;
    g_f4_fmt[id] = fmt;
    g_f4_w[id] = w;
    g_f4_h[id] = h;
    return true;
}

static bool f4_buffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage, bool host, VkBuffer *buf, void **map)
{
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    VmaAllocationCreateInfo aci = {};
    aci.usage = host ? VMA_MEMORY_USAGE_CPU_TO_GPU : VMA_MEMORY_USAGE_GPU_ONLY;
    if (host)
        aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocation a = VK_NULL_HANDLE;
    VmaAllocationInfo info = {};
    VkResult r = vmaCreateBuffer(allocator, &bci, &aci, buf, &a, &info);
    if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY)
    {
        aci.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        r = vmaCreateBuffer(allocator, &bci, &aci, buf, &a, &info);
    }
    if (r != VK_SUCCESS || (host && !info.pMappedData))
    {
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: buffer of %llu bytes FAILED rc %d\n", (unsigned long long)size, (int)r);
        return false;
    }
    if (map)
        *map = info.pMappedData;
    return true;
}

static bool f4_texel_view(VkDevice device, VkBuffer buf, VkBufferView *view)
{
    VkBufferViewCreateInfo vi = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
    vi.buffer = buf;
    vi.format = VK_FORMAT_R32_UINT;
    vi.offset = 0;
    vi.range = VK_WHOLE_SIZE;
    return vkCreateBufferView(device, &vi, nullptr, view) == VK_SUCCESS;
}

/* the tensor sizes (slot + 1024) never change: written into every slot once */
static void f4_static_constants(void)
{
    static const uint32_t div[17] = {2, 1, 2, 2, 4, 4, 4, 8, 8, 8, 4, 4, 2, 2, 1, 1, 1};
    const uint32_t W = (g_f31_ow + 7u) & ~7u, H = (g_f31_oh + 7u) & ~7u;
    uint32_t t[17][4] = {};
    for (int i = 0; i < 17; i++)
    {
        t[i][0] = W / div[i];
        t[i][1] = H / div[i];
    }
    for (uint32_t s = 0; s < F31_RING; s++)
        memcpy(g_f4_ubo_map + (size_t)s * F4_SLOT + 1024u, t, sizeof(t));
}

/* fsr31_init's thread: the images and buffers (fast); the passes are compiled on fsr4's own thread */
static void fsr4_start(VkDevice device);
static void fsr4_init(VkDevice device, VmaAllocator allocator)
{
    const char *const L = "/data/ps5-framegen-logs/ps5-worker.txt";
    if (g_f4_state != 0 || !g_f31_ready)
        return;
    if (sw_on("/data/ps5-fg-fsr4-never"))
    {
        flog(L, "fsr4up: /data/ps5-fg-fsr4-never - FSR 4 stays off (FSR 3.1 only)\n");
        return;
    }
    g_f4_dev = device;
    g_f4_alloc = allocator;
    const uint32_t ow = g_f31_ow, oh = g_f31_oh, rw = g_f31_rw, rh = g_f31_rh;
    /* the two 4K RGBA16F images are FSR 3.1's own (its upscaled pair, I_UPS1 / I_UPS2): the two never run in the same
     * frame, and a switch starts either one's history over. With them separate the driver's memory ran out at the
     * scratch buffer (2026-12-06: "buffer of 83232256 bytes FAILED rc -2"); shared, FSR 4 adds ~116 MB, not ~250. */
    for (int k = 0; k < 2; k++)
    {
        const int id = k ? F4_I_REPROJ : F4_I_HIST, from = k ? I_UPS2 : I_UPS1;
        g_f4_view[id] = g_f31_view[from];
        g_f4_fmt[id] = g_f31_fmt[from];
        g_f4_w[id] = g_f31_w[from];
        g_f4_h[id] = g_f31_h[from];
    }
    bool ok = g_f4_fmt[F4_I_HIST] == VK_FORMAT_R16G16B16A16_SFLOAT && g_f4_w[F4_I_HIST] == ow && g_f4_h[F4_I_HIST] == oh &&
              f4_image(device, allocator, F4_I_RECUR, VK_FORMAT_R8G8B8A8_UNORM, ow, oh) &&
              f4_image(device, allocator, F4_I_EXPO, VK_FORMAT_R32_SFLOAT, 2, 1) &&
              f4_image(device, allocator, F4_I_CNT, VK_FORMAT_R32_UINT, 1, 1) &&
              f4_image(device, allocator, F4_I_ESM, VK_FORMAT_R32_SFLOAT, 1, 1) &&
              f4_image(device, allocator, F4_I_MIP, VK_FORMAT_R32_SFLOAT, (rw + 15) / 16, (rh + 15) / 16);
    /* the network's scratch: fsr4vk scratch_capacity() for outputs over 1080p */
    void *init_map = nullptr, *ubo_map = nullptr;
    ok = ok && f4_buffer(allocator, 83232256ull, VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, &g_f4_scratch, nullptr) &&
         f4_buffer(allocator, 131072ull, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, true, &g_f4_init, &init_map) &&
         f4_buffer(allocator, (VkDeviceSize)F4_SLOT * F31_RING, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, &g_f4_ubo, &ubo_map);
    if (!ok)
    {
        /* the compile still runs, to fill ps5vk's disk cache (/data/ps5-fsr4/cache): a build with a bigger compiler
         * arena warms it once, the normal build then loads the big passes compiled and has the memory for these */
        flog(L, "fsr4up: resources FAILED (out of memory?) - FSR 3.1 only; compiling anyway to warm the disk cache\n");
        g_f4_cache_only = true;
        g_f4_state = 1;
        fsr4_start(device);
        return;
    }
    size_t n = 0;
    void *ini = f4up_read(F4_DIR "/initializers.bin", &n);
    if (!ini || n != 131072u)
    {
        flog(L, g_f4_nopack ? "fsr4up: FSR 4 is off - no " F4_DIR "/fsr4.pack (bring your own, see the README); GAME TAA and FSR 3.1 work\n"
                            : "fsr4up: initializers.bin missing or not 131072 bytes (%u) - FSR 3.1 only\n", (unsigned)n);
        free(ini);
        g_f4_state = -1;
        return;
    }
    memcpy(init_map, ini, n);
    free(ini);
    {
        size_t wn = 0;
        void *wt = f4up_read(F4_DIR "/weights.bin", &wn);
        void *wmap = nullptr;
        if (wt && wn && f4_buffer(allocator, wn, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &g_f4_wts, &wmap))
        {
            memcpy(wmap, wt, wn);
            g_f4_wts_map = wmap;
            g_f4_wts_n = wn;
            flog(L, "fsr4up: weights.bin %u bytes (the ps5-fsr4 kernels)\n", (unsigned)wn);
        }
        free(wt);
    }
    g_f4_ubo_map = (uint8_t *)ubo_map;
    memset(g_f4_ubo_map, 0, (size_t)F4_SLOT * F31_RING);
    f4_static_constants();
    if (!f4_texel_view(device, g_f4_scratch, &g_f4_scratch_v) || !f4_texel_view(device, g_f4_init, &g_f4_init_v))
    {
        flog(L, "fsr4up: texel buffer views FAILED - FSR 3.1 only\n");
        g_f4_state = -1;
        return;
    }
    g_f4_sw_prev = sw_on("/data/ps5-fg-fsr4-off") ? 1 : 0;
    g_f4_use = g_f4_sw_prev == 0;
    flog(L, "fsr4up: resources ready (~%u MB); compiling the passes on their own thread\n",
         (unsigned)(((uint64_t)ow * oh * 4 + 83232256ull + 131072ull) >> 20));
    g_f4_state = 1;
    fsr4_start(device);
}

/* binding -> resource (the registers as fsr4vk's tables give them) */
static bool f4_write_set(VkDevice device, int p, VkDescriptorSet s, uint32_t slot)
{
    VkWriteDescriptorSet w[F4_NB] = {};
    VkDescriptorImageInfo ii[F4_NB] = {};
    VkDescriptorBufferInfo bi[F4_NB] = {};
    uint32_t n = 0;
    for (uint32_t i = 0; i < g_f4_nb[p]; i++)
    {
        const f4_bind &b = g_f4_b[p][i];
        w[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[n].dstSet = s;
        w[n].dstBinding = b.binding;
        w[n].descriptorCount = 1;
        w[n].descriptorType = (VkDescriptorType)b.kind;
        VkImageView v = VK_NULL_HANDLE;
        switch (b.kind)
        {
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: /* pre's two sampled images, made combined (o01c) */
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            if (p == 0)
                v = b.reg == 0 ? g_f31_view[I_IN_COLOR] : VK_NULL_HANDLE;
            else
                v = b.reg == 0 ? g_f4_view[F4_I_HIST] : b.reg == 1 ? g_f31_view[I_IN_MV] : b.reg == 2 ? g_f31_view[I_IN_DEPTH]
                  : b.reg == 3 ? g_f31_view[I_IN_COLOR] : b.reg == 4 ? g_f4_view[F4_I_RECUR] : b.reg == 9 ? g_f4_view[F4_I_REPROJ]
                  : b.reg == 17 ? g_f4_view[F4_I_EXPO] : VK_NULL_HANDLE;
            break;
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            if (p == 0)
                v = b.reg == 0 ? g_f4_view[F4_I_CNT] : b.reg == 1 ? g_f4_view[F4_I_MIP] : b.reg == 2 ? g_f4_view[F4_I_EXPO] : VK_NULL_HANDLE;
            else
                v = b.reg == 1 ? g_f4_view[F4_I_HIST] : b.reg == 2 ? g_f31_view[I_OUT] : b.reg == 3 ? g_f4_view[F4_I_REPROJ]
                  : b.reg == 6 ? g_f4_view[F4_I_RECUR] : b.reg == 40 ? g_f4_view[F4_I_EXPO] /* esm */
                  : b.reg == 41 ? g_f4_view[F4_I_ESM] : VK_NULL_HANDLE;
            break;
        case VK_DESCRIPTOR_TYPE_SAMPLER:
            ii[n] = {g_f31_smp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL};
            w[n].pImageInfo = &ii[n];
            n++;
            continue;
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        {
            const bool init = b.kind == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
            if (init && b.reg == 30 && g_f4_tbl_v[p])
            {
                w[n].pTexelBufferView = &g_f4_tbl_v[p];
                n++;
                continue;
            }
            if ((init && b.reg != 18) || (!init && b.reg != 11))
            {
                flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: pass %d (%s) binding %u: texel buffer register %u unknown\n", p, g_f4_name[p], b.binding, b.reg);
                return false;
            }
            w[n].pTexelBufferView = init ? &g_f4_init_v : &g_f4_scratch_v;
            n++;
            continue;
        }
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: /* the ps5-fsr4 passes: u11 scratch, t18 the weights */
        {
            const VkBuffer sb = b.reg == 11 ? g_f4_scratch : b.reg == 18 ? g_f4_wts : VK_NULL_HANDLE;
            if (!sb)
            {
                flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: pass %d (%s) binding %u: storage buffer register %u has no buffer\n", p, g_f4_name[p], b.binding, b.reg);
                return false;
            }
            bi[n] = {sb, 0, VK_WHOLE_SIZE};
            w[n].pBufferInfo = &bi[n];
            n++;
            continue;
        }
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        {
            VkDeviceSize off = 0, range = 0;
            if (p == 0 && b.reg == 0)
                off = 512, range = 32;
            else if (p != 0 && b.reg == 0)
                off = 1024, range = 272;
            else if (p != 0 && b.reg == 1)
                off = 0, range = 112;
            else
            {
                flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: pass %d (%s) binding %u: constants register b%u unknown\n", p, g_f4_name[p], b.binding, b.reg);
                return false;
            }
            bi[n] = {g_f4_ubo, (VkDeviceSize)slot * F4_SLOT + off, range};
            w[n].pBufferInfo = &bi[n];
            n++;
            continue;
        }
        default:
            break;
        }
        if (v == VK_NULL_HANDLE)
        {
            flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: pass %d (%s) binding %u: type %d register %u has no resource\n", p, g_f4_name[p], b.binding, (int)b.kind, b.reg);
            return false;
        }
        ii[n] = {b.kind == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ? g_f31_smp : VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL};
        w[n].pImageInfo = &ii[n];
        n++;
    }
    vkUpdateDescriptorSets(device, n, w, 0, nullptr);
    return true;
}

/* one pass: its files, layout, pipeline, pool and sets */
static bool f4_pass(VkDevice device, int p, const char *name)
{
    const char *const L = "/data/ps5-framegen-logs/ps5-worker.txt";
    snprintf(g_f4_name[p], sizeof(g_f4_name[p]), "%s", name);
    char path[128];
    size_t sb = 0, bb = 0;
    snprintf(path, sizeof(path), F4_DIR "/%s.spv", name);
    void *spv = f4up_read(path, &sb);
    snprintf(path, sizeof(path), F4_DIR "/%s.bind", name);
    char *bind = (char *)f4up_read(path, &bb);
    if (!spv || !bind)
    {
        flog(L, "fsr4up: pass %d %s: missing spv or bind\n", p, name);
        free(spv);
        free(bind);
        return false;
    }
    VkDescriptorSetLayoutBinding b[F4_NB] = {};
    uint32_t n = 0;
    char *save = nullptr;
    for (char *line = strtok_r(bind, "\n", &save); line; line = strtok_r(nullptr, "\n", &save))
    {
        int s = 0, bi = 0, k = 0, c = 0, reg = 0;
        if (sscanf(line, "%d %d %d %d reg%d", &s, &bi, &k, &c, &reg) != 5 || n >= F4_NB)
            continue;
        b[n].binding = (uint32_t)bi;
        b[n].descriptorType = (VkDescriptorType)k;
        b[n].descriptorCount = 1;
        b[n].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        g_f4_b[p][n] = {(uint16_t)bi, (int8_t)k, (uint8_t)reg};
        n++;
    }
    g_f4_nb[p] = (uint8_t)n;
    g_f4_grp[p][0] = p < F4_NP ? F4_GROUPS[p][0] : 1;
    g_f4_grp[p][1] = p < F4_NP ? F4_GROUPS[p][1] : 1;
    g_f4_grp[p][2] = 1;
    {
        size_t gb = 0;
        snprintf(path, sizeof(path), F4_DIR "/%s.grp", name);
        char *g = (char *)f4up_read(path, &gb);
        if (g)
        {
            unsigned gx = 0, gy = 0, gz = 0;
            if (sscanf(g, "%u %u %u", &gx, &gy, &gz) == 3 && gx && gy && gz)
                g_f4_grp[p][0] = gx, g_f4_grp[p][1] = gy, g_f4_grp[p][2] = gz;
            free(g);
        }
    }
    if (p == 0) /* the auto-exposure SPD runs at the render size, which the game's resolution entry decides */
        g_f4_grp[0][0] = (g_f31_rw + 63u) / 64u, g_f4_grp[0][1] = (g_f31_rh + 63u) / 64u, g_f4_grp[0][2] = 1;
    for (uint32_t i = 0; i < n; i++)
        if (g_f4_b[p][i].kind == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && g_f4_b[p][i].reg == 30)
        { /* the pass's constant table, moved out of Private memory (private_tables.py) */
            size_t tb = 0;
            snprintf(path, sizeof(path), F4_DIR "/%s.tbl", name);
            void *t = f4up_read(path, &tb);
            VkBuffer buf = VK_NULL_HANDLE;
            void *map = nullptr;
            if (!t || !tb || !f4_buffer(g_f4_alloc, tb, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, true, &buf, &map) ||
                !f4_texel_view(device, buf, &g_f4_tbl_v[p]))
            {
                flog(L, "fsr4up: pass %d %s: constant table %s missing or not mapped\n", p, name, path);
                free(t);
                free(spv);
                return false;
            }
            memcpy(map, t, tb);
            free(t);
            flog(L, "fsr4up: pass %d %s: constant table %u bytes\n", p, name, (unsigned)tb);
        }
    free(bind);
    VkDescriptorSetLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.bindingCount = n;
    lci.pBindings = b;
    bool ok = vkCreateDescriptorSetLayout(device, &lci, nullptr, &g_f4_dsl[p]) == VK_SUCCESS;
    if (ok)
    {
        VkPipelineLayoutCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pci.setLayoutCount = 1;
        pci.pSetLayouts = &g_f4_dsl[p];
        ok = vkCreatePipelineLayout(device, &pci, nullptr, &g_f4_pl[p]) == VK_SUCCESS;
    }
    VkShaderModule mod = VK_NULL_HANDLE;
    if (ok)
    {
        VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = sb;
        smi.pCode = (const uint32_t *)spv;
        ok = vkCreateShaderModule(device, &smi, nullptr, &mod) == VK_SUCCESS;
    }
    free(spv);
    const uint64_t t0 = tsc();
    VkResult r = VK_ERROR_UNKNOWN;
    if (ok)
    {
        VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = g_f4_pl[p];
        lsfg_heap_scope(1); /* the compiler's small blocks from Sword's arena (the game's heap is nearly full) */
        r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_f4_pipe[p]);
        lsfg_heap_scope(-1);
        ok = r == VK_SUCCESS;
    }
    const uint64_t ms = (tsc() - t0) / 1600000u;
    g_f4_compile_ms += ms;
    flog(L, "fsr4up: pass %2d %-10s %u bindings, pipeline %d (%llu ms)\n", p, name, n, (int)r, (unsigned long long)ms);
    if (!ok)
        return false;
    if (g_f4_cache_only)
        return true;
    uint32_t cnt[8] = {};
    for (uint32_t i = 0; i < n; i++)
        if (g_f4_b[p][i].kind >= 0 && g_f4_b[p][i].kind < 8)
            cnt[g_f4_b[p][i].kind]++;
    VkDescriptorPoolSize ps[8] = {};
    uint32_t np = 0;
    for (int k = 0; k < 8; k++)
        if (cnt[k])
            ps[np++] = {(VkDescriptorType)k, cnt[k] * F31_RING};
    VkDescriptorPoolCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dci.maxSets = F31_RING;
    dci.poolSizeCount = np;
    dci.pPoolSizes = ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(device, &dci, nullptr, &pool) != VK_SUCCESS)
    {
        flog(L, "fsr4up: pass %d pool FAILED\n", p);
        return false;
    }
    for (uint32_t sl = 0; sl < F31_RING; sl++)
    {
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &g_f4_dsl[p];
        const VkResult ar = vkAllocateDescriptorSets(device, &ai, &g_f4_set[p][sl]);
        if (ar != VK_SUCCESS || !f4_write_set(device, p, g_f4_set[p][sl], sl))
        {
            flog(L, "fsr4up: pass %d set %u FAILED (rc %d)\n", p, sl, (int)ar);
            return false;
        }
    }
    VkDescriptorPool cpool = VK_NULL_HANDLE;
    if (p == 0) /* the clear sets (fsr31up's clear passes, one per own image), from their own pool as fsr31up does */
    {
        VkDescriptorPoolSize cps[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4 * F4_I_N}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4 * F4_I_N},
                                       {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4 * F4_I_N}};
        VkDescriptorPoolCreateInfo cci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        cci.maxSets = 2 * F4_I_N;
        cci.poolSizeCount = 3;
        cci.pPoolSizes = cps;
        const VkResult cr = vkCreateDescriptorPool(device, &cci, nullptr, &cpool);
        if (cr != VK_SUCCESS)
        {
            flog(L, "fsr4up: clear pool FAILED rc %d\n", (int)cr);
            return false;
        }
    }
    if (p == 0)
        for (int id = 0; id < F4_I_N; id++)
        {
            const int cp = g_f4_fmt[id] == VK_FORMAT_R32_UINT ? F31_P_CLEAR_U : F31_P_CLEAR_F;
            VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = cpool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &g_f31_dsl[cp];
            const VkResult car = vkAllocateDescriptorSets(device, &ai, &g_f4_clear_set[id]);
            if (car != VK_SUCCESS)
            {
                flog(L, "fsr4up: clear set %d FAILED rc %d (layout %p)\n", id, (int)car, (void *)g_f31_dsl[cp]);
                return false;
            }
            VkDescriptorImageInfo ci = {VK_NULL_HANDLE, g_f4_view[id], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet cw = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            cw.dstSet = g_f4_clear_set[id];
            cw.dstBinding = 0;
            cw.descriptorCount = 1;
            cw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            cw.pImageInfo = &ci;
            vkUpdateDescriptorSets(device, 1, &cw, 0, nullptr);
        }
    return true;
}

static void fsr4_compile_all(VkDevice device)
{
    const char *const L = "/data/ps5-framegen-logs/ps5-worker.txt";
    /* ps5vk's disk cache (key: build + SPIR-V + options): the second launch takes the compiled passes from /data */
    mkdir(F4_DIR "/cache", 0777);
    setenv("PS5VK_SHADER_CACHE_DIR", F4_DIR "/cache", 1);
    size_t ln = 0;
    char *list = (char *)f4up_read(F4_DIR "/chain.txt", &ln);
    if (!list)
    {
        flog(L, "fsr4up: no " F4_DIR "/chain.txt - FSR 3.1 only\n");
        g_f4_state = -1;
        return;
    }
    int p = 0;
    bool ok = true;
    char *save = nullptr;
    for (char *name = strtok_r(list, " \r\n", &save); ok && name && p < F4_NP; name = strtok_r(nullptr, " \r\n", &save))
        ok = f4_pass(device, p++, name);
    free(list);
    g_f4_nchain = p;
    if (!ok || p == 0)
    {
        flog(L, "fsr4up: FAILED at pass %d of %d - FSR 3.1 only\n", ok ? p : p - 1, F4_NP);
        g_f4_state = -1;
        return;
    }
    {
        size_t nb = 0;
        char *t = (char *)f4up_read(F4_DIR "/npass.txt", &nb);
        if (t)
        {
            if (t[0] == 'm') /* "m <hex>": only the passes whose bits are set */
                g_f4_mask = (uint32_t)strtoul(t + 1, nullptr, 16);
            else
            {
                const int n = atoi(t);
                if (n >= 0 && n < g_f4_nchain)
                    g_f4_npass = n;
            }
            free(t);
            flog(L, "fsr4up: npass.txt - the first %d passes, mask 0x%07x\n", g_f4_npass, (unsigned)g_f4_mask);
        }
    }
    if (g_f4_cache_only)
    {
        flog(L, "fsr4up: disk cache warmed (%d passes, %llu ms) - FSR 3.1 only this session\n", F4_NP, (unsigned long long)g_f4_compile_ms);
        g_f4_state = -1;
        return;
    }
    if (!f4_zero_init(device))
        flog(L, "fsr4up: scratch clear pipeline FAILED (the scratch is not zeroed)\n");
    __atomic_store_n(&g_f4_state, 2, __ATOMIC_RELEASE);
    g_f4_note = 1;
    flog(L, "fsr4up: FSR 4 READY (%d passes, %llu ms of compiling); in use: %s\n", F4_NP, (unsigned long long)g_f4_compile_ms,
         g_f4_use ? "FSR 4" : "FSR 3.1 (/data/ps5-fg-fsr4-off)");
}
alignas(0x4000) static uint8_t g_f4_stack[512u * 1024u];
/* the live pass mask (a timing tool): /data/ps5-fsr4/mask.txt "<hex>" leaves out the passes whose bit is 0 - read by
 * this thread every 2 s, never on the render path; no file = every pass */
static volatile uint32_t g_f4_live_mask = 0xffffffffu;
static void *fsr4_thread(void *)
{
    fsr4_compile_all(g_f4_dev);
    f4_pack_free(); /* the passes and the weights are on the GPU now */
    while (g_f4_state == 2)
    {
        size_t n = 0;
        char *t = (char *)f4up_read(F4_DIR "/mask.txt", &n);
        const uint32_t m = t && n ? (uint32_t)strtoul(t, nullptr, 16) : 0xffffffffu;
        free(t);
        {
            struct stat st;
            g_taa_up_skip = stat("/data/ps5-fg-taa-keep", &st) != 0; /* patch_step13: keep the game TAA's resolve */
            g_up_sharp = stat("/data/ps5-fg-rcas-high", &st) == 0 ? 3 : stat("/data/ps5-fg-rcas-med", &st) == 0 ? 2 : stat("/data/ps5-fg-rcas-low", &st) == 0 ? 1 : 0;
            g_up_color = stat("/data/ps5-fg-color-cinema", &st) == 0 ? 3 : stat("/data/ps5-fg-color-vivid", &st) == 0 ? 2 : stat("/data/ps5-fg-color-subtle", &st) == 0 ? 1 : 0;
            g_taa_up_skip_prep = stat("/data/ps5-fg-taa-skip-prep", &st) == 0;
            /* the jitter's sign per axis, live (fsr31up reads them at init too): a same-scene A/B without a restart */
            const float jall = stat("/data/ps5-fg-fsr31-jneg", &st) == 0 ? -1.0f : 1.0f;
            g_f31_jsx = jall * (stat("/data/ps5-fg-fsr31-jxneg", &st) == 0 ? -1.0f : 1.0f);
            g_f31_jsy = jall * (stat("/data/ps5-fg-fsr31-jyneg", &st) == 0 ? -1.0f : 1.0f);
        }
        if (g_f4_wts_map)
        { /* /data/ps5-fsr4/dump.txt: the mapped weights buffer (a debug pass's readout) -> the logs folder, once */
            size_t dn = 0;
            char *dt = (char *)f4up_read(F4_DIR "/dump.txt", &dn);
            if (dt)
            {
                free(dt);
                unlink(F4_DIR "/dump.txt");
                const int fd = open("/data/ps5-framegen-logs/ps5-f4-dump.bin", O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (fd >= 0)
                {
                    (void)!write(fd, g_f4_wts_map, g_f4_wts_n);
                    close(fd);
                }
                flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: weights buffer dumped (%u bytes)\n", (unsigned)g_f4_wts_n);
            }
        }
        if (m != g_f4_live_mask)
        {
            g_f4_live_mask = m;
            flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: live pass mask 0x%08x\n", (unsigned)m);
        }
        sleep(2);
    }
    return nullptr;
}
static void fsr4_start(VkDevice device)
{
    (void)device;
    pthread_attr_t attr;
    pthread_t th = {};
    if (pthread_attr_init(&attr) != 0)
    {
        g_f4_state = -1;
        return;
    }
    if (pthread_attr_setstack(&attr, g_f4_stack, sizeof(g_f4_stack)) != 0 || pthread_create(&th, &attr, fsr4_thread, nullptr) != 0)
    {
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: thread FAILED - FSR 3.1 only\n");
        g_f4_state = -1;
    }
    pthread_attr_destroy(&attr);
}

/* the pad (menu.inc's hook, the game's input thread): L1 + R1 + OPTIONS */
static void fsr4_toggle(void)
{
    g_f4_use = !g_f4_use; /* back on FSR 4: its first block starts its history over (fsr4_record sees the gap) */
    g_f4_note = 1;
}

/* the game thread, in the TAA apply hook (fsr31_on_apply, same slot): FSR 4's constants for this frame */
static void fsr4_on_apply(uint32_t slot, float jx, float jy, bool cut)
{
    { /* the game's frame time (TAA apply to TAA apply), logged every 60 frames: what each upscaler costs */
        static uint64_t t_last = 0, t_sum = 0, t_max = 0;
        static uint32_t t_n = 0;
        const uint64_t now = tsc();
        if (t_last)
        {
            const uint64_t d = now - t_last;
            t_sum += d;
            t_max = d > t_max ? d : t_max;
            static uint32_t slow_said = 0;
            if (d > 150u * 1600000u && slow_said < 40)
            {
                slow_said++;
                flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: slow game frame %.1f ms (%s, blocks %llu)\n",
                     (double)d / 1600000.0, g_f4_state == 2 && g_f4_use && !(g_gens != 0 && sw_on("/data/ps5-fg-upscaler-auto")) ? "FSR 4" : "FSR 3.1", (unsigned long long)g_f4_blocks);
            }
            if (++t_n == 60)
            {
                flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: game frame %.2f ms avg, %.1f max (%s, mask %08x)\n",
                     (double)t_sum / 60.0 / 1600000.0, (double)t_max / 1600000.0,
                     g_f4_state == 2 && g_f4_use && !(g_gens != 0 && sw_on("/data/ps5-fg-upscaler-auto")) ? "FSR 4" : "FSR 3.1", (unsigned)g_f4_live_mask);
                t_sum = t_max = 0;
                t_n = 0;
            }
        }
        t_last = now;
    }
    if (g_f4_state != 2 || !g_f4_ubo_map)
        return;
    f4_main c = {};
    const float ow = (float)g_f31_ow, oh = (float)g_f31_oh, rw = (float)g_f31_rw, rh = (float)g_f31_rh;
    c.inv_size[0] = 1.0f / ow;
    c.inv_size[1] = 1.0f / oh;
    c.scale[0] = ow / rw;
    c.scale[1] = oh / rh;
    c.inv_scale[0] = rw / ow;
    c.inv_scale[1] = rh / oh;
    c.jitter[0] = jx;
    c.jitter[1] = jy;
    c.mv_scale[0] = g_f31_mvsign / rw; /* the FFX API's scale (1: render px) over the render size, as FSR 3.1 */
    c.mv_scale[1] = g_f31_mvsign / rh;
    c.tex_size[0] = ow;
    c.tex_size[1] = oh;
    c.max_render_size[0] = rw;
    c.max_render_size[1] = rh;
    c.width = g_f31_ow;
    c.height = g_f31_oh;
    c.width_lr = g_f31_rw;
    c.height_lr = g_f31_rh;
    c.reset = (cut || g_f4_slot_reset[slot]) ? 1u : 0u;
    c.pre_exposure = 1.0f;
    c.previous_pre_exposure = 1.0f;
    c.rcas_enabled = 0; /* the chain's own kernels read it: 0 (the rcas pass reads rcas_sharpness and the grade word) */
    c.rcas_sharpness = k_up_sharp_s[g_up_sharp & 3];
    { const uint32_t gw = up_grade_word(); memcpy(&c.padding, &gw, 4); }
    f4_spd sp = {};
    {
        uint32_t m = 0, v = g_f31_rw > g_f31_rh ? g_f31_rw : g_f31_rh;
        while (v > 1)
        {
            v >>= 1;
            m++;
        }
        sp.mips = m > 12 ? 12 : m;
    }
    sp.groups = ((g_f31_rw + 63) / 64) * ((g_f31_rh + 63) / 64);
    sp.inverse_size[0] = 1.0f / rw;
    sp.inverse_size[1] = 1.0f / rh;
    sp.pre_exposure = 1.0f;
    memcpy(g_f4_ubo_map + (size_t)slot * F4_SLOT, &c, sizeof(c));
    memcpy(g_f4_ubo_map + (size_t)slot * F4_SLOT + 512u, &sp, sizeof(sp));
}

static void f4_clear(VkCommandBuffer cmd, int id)
{
    const int p = g_f4_fmt[id] == VK_FORMAT_R32_UINT ? F31_P_CLEAR_U : F31_P_CLEAR_F;
    f31_push pc = {};
    pc.size[0] = (int32_t)g_f4_w[id];
    pc.size[1] = (int32_t)g_f4_h[id];
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_f31_pipe[p]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_f31_pl[p], 0, 1, &g_f4_clear_set[id], 0, nullptr);
    vkCmdPushConstants(cmd, g_f31_pl[p], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (g_f4_w[id] + 7) / 8, (g_f4_h[id] + 7) / 8, 1);
}

/* the worker, inside fsr31_record with the game's four raw views already set: FSR 4's 28 passes in place of FSR 3.1's.
 * false: FSR 3.1 records as before (FSR 4 not ready, or picked off). */
static bool fsr4_record(VkCommandBuffer cmd, uint64_t frame, uint32_t slot)
{
    {
        static int snap_prev = -1;
        const int sn = sw_on("/data/ps5-fg-fsr4-snap") ? 1 : 0;
        if (snap_prev == 0 && sn)
            g_f4_snap = 1;
        snap_prev = sn;
    }
    {
        const int off = sw_on("/data/ps5-fg-fsr4-off") ? 1 : 0;
        if (off != g_f4_sw_prev && g_f4_sw_prev >= 0)
        {
            g_f4_use = !off;
            g_f4_note = 1;
        }
        g_f4_sw_prev = off;
    }
    if (__atomic_load_n(&g_f4_state, __ATOMIC_ACQUIRE) != 2 || !g_f4_use)
        return false;
    /* (2026-12-13) Upscaler AUTO - FSR 3.1 while frames are generated (FSR 4 costs ~10 ms of the base frame:
     * 48 against 39 ms at 1800, 42 against 33 at 1440), FSR 4 without them; a switch starts the history over */
    if (g_gens != 0 && sw_on("/data/ps5-fg-upscaler-auto"))
        return false;
    if (!g_f4_cleared)
    {
        g_f4_cleared = true;
        for (int id = 0; id < F4_I_N; id++)
            f4_clear(cmd, id);
    }
    /* a gap (the first block, FSR 3.1 ran between, or a block was missed): this frame's constants start over */
    g_f4_slot_reset[slot] = (g_f4_last_frame == 0 || g_f4_last_frame + 1 != frame) ? 1 : 0;
    g_f4_last_frame = frame;
    if (g_f4_zero_pipe && !sw_on("/data/ps5-fg-fsr4-nozero"))
    {
        const uint32_t words = 83232256u / 4u, groups = (words + 255u) / 256u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_f4_zero_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_f4_zero_pl, 0, 1, &g_f4_zero_set, 0, nullptr);
        vkCmdPushConstants(cmd, g_f4_zero_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &words);
        vkCmdDispatch(cmd, 65535u, (groups + 65534u) / 65535u, 1);
    }
    const int np = g_f4_npass < g_f4_nchain ? g_f4_npass : g_f4_nchain;
    for (int p = 0; p < np; p++)
    {
        if (!((g_f4_mask >> p) & 1u) || !((g_f4_live_mask >> p) & 1u))
            continue;
        if (g_f4_blocks == 0) /* the first block: where a recording stall stops (2026-12-07 hunt) */
            flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: recording pass %d (%s)\n", p, g_f4_name[p]);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_f4_pipe[p]);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_f4_pl[p], 0, 1, &g_f4_set[p][slot], 0, nullptr);
        vkCmdDispatch(cmd, g_f4_grp[p][0], g_f4_grp[p][1], g_f4_grp[p][2]);
    }
    if (np >= g_f4_nchain && g_f4_mask == 0xffffffffu && g_f4_live_mask == 0xffffffffu)
        g_taa_up_frame[frame & 63u] = frame; /* the whole output is ours this frame: the TAA's resolve may go (patch_step13) */
    if (g_f4_blocks == 0)
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: first block's dispatches recorded\n");
    g_f4_blocks++;
    if (g_f4_blocks == 1)
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: first block recorded (frame %llu, %d passes)\n", (unsigned long long)frame, g_f4_npass);
    if ((g_f4_blocks % 1200u) == 1u)
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4up: blocks %llu (frame %llu)\n", (unsigned long long)g_f4_blocks,
             (unsigned long long)frame);
    return true;
}
