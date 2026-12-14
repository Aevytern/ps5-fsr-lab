/* fsr31up.inc (2026-12-06): AMD FidelityFX FSR 3.1 UPSCALER in place of GTA VI's own TAA upscale.
 * The user: «اريد شيء ثوري» - render 1440p, FSR 3.1 builds the 4K picture (PSSR's job on a Pro), then the game goes on.
 *
 * Where: right after the game's TAA apply (mvview's slot-13 hook). The early snapshot (mvfg.inc, /data/ps5-fg-earlysnap-taa)
 * already copies a block of our GPU commands into the game's render command buffer at that exact point; our passes are
 * recorded into the same block (es_record -> fsr31_record), so they run on the game's own GPU timeline, reading the TAA's
 * inputs (colour RGBA16F HDR, depth R32F reversed-Z, motion RG16F render px - mvview's descriptors) and overwriting the
 * TAA's 4K output (the apply's result[0], RGBA16F) that the rest of the frame (post, UI, tonemap) then reads.
 * Per-frame constants: written by the game thread in the apply hook (fsr31_on_apply) into the UBO slot of the frame the
 * block belongs to (g_es_next_frame % ES_RING); the block itself is recorded two frames ahead by the worker.
 * Shaders: FidelityFX SDK v1.1.4 GLSL (fsr31up/build_spv.sh: FP32, HDR input, low-res motion, inverted depth, no wave
 * ops, combined image samplers - ps5vk takes no separate samplers) + two clear passes; pipelines from fsr31_probe.h.
 * Switch: /data/ps5-fg-fsr31up (read when FSR3 FI is built). Log lines "fsr31up:". */
#define F31_RING ES_RING
enum
{
    F31_P_PREPARE = 0,
    F31_P_LUMA_PYR = 1,
    F31_P_SHADE_PYR = 2,
    F31_P_SHADE = 3,
    F31_P_REACT = 4,
    F31_P_LUMA_INST = 5,
    F31_P_ACCUM = 6,
    F31_P_RCAS = 7,
    F31_P_CLEAR_F = 8,
    F31_P_CLEAR_U = 9,
    F31_NPASS = 10
};
/* logical resources (the SDK's names) */
enum
{
    L_NONE = -1,
    L_IN_COLOR = 0, L_IN_DEPTH, L_IN_MV, L_OUT, L_EXPOSURE, L_REACTIVE, L_TRANSP, L_FRAME_INFO, L_SPD_ATOMIC, L_SPD_MIPS,
    L_SPD_MIP0, L_SPD_MIP1, L_SPD_MIP2, L_SPD_MIP3, L_SPD_MIP4, L_SPD_MIP5,
    L_ACC_SRV, L_ACC_UAV, L_CUR_LUMA, L_PREV_LUMA, L_FARTHEST, L_LUMA_INST, L_SHADING, L_LOCKS, L_UPS_SRV, L_UPS_UAV,
    L_FD_MIP1, L_LH_SRV, L_LH_UAV, L_DREACT, L_DMV, L_DDEPTH, L_RPND, L_CB, L_CB_SPD
};
/* binding -> logical, per pass (from the pass .glsl defines, LOW_RESOLUTION_MOTION_VECTORS 1, no sharpening) */
static const int8_t F31_MAP[8][16] = {
    /* prepare_inputs */ {L_IN_MV, L_IN_DEPTH, L_IN_COLOR, L_DMV, L_DDEPTH, L_RPND, L_FARTHEST, L_CUR_LUMA, L_CB, -1, -1, -1, -1, -1, -1, -1},
    /* luma_pyramid */ {L_CUR_LUMA, L_FARTHEST, L_SPD_ATOMIC, L_FRAME_INFO, L_SPD_MIP0, L_SPD_MIP1, L_SPD_MIP2, L_SPD_MIP3, L_SPD_MIP4,
                        L_SPD_MIP5, L_FD_MIP1, L_CB, L_CB_SPD, -1, -1, -1},
    /* shading_change_pyramid */ {L_CUR_LUMA, L_PREV_LUMA, L_DMV, L_EXPOSURE, L_SPD_ATOMIC, L_SPD_MIP0, L_SPD_MIP1, L_SPD_MIP2,
                                  L_SPD_MIP3, L_SPD_MIP4, L_SPD_MIP5, L_CB, L_CB_SPD, -1, -1, -1},
    /* shading_change */ {L_SPD_MIPS, L_SHADING, L_CB, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    /* prepare_reactivity */ {L_RPND, L_DMV, L_DDEPTH, L_REACTIVE, L_TRANSP, L_ACC_SRV, L_SHADING, L_CUR_LUMA, L_EXPOSURE, L_DREACT,
                              L_LOCKS, L_ACC_UAV, L_CB, -1, -1, -1},
    /* luma_instability */ {L_EXPOSURE, L_DREACT, L_DMV, L_FRAME_INFO, L_LH_SRV, L_FD_MIP1, L_CUR_LUMA, L_LH_UAV, L_LUMA_INST, L_CB,
                            -1, -1, -1, -1, -1, -1},
    /* accumulate */ {L_EXPOSURE, L_DREACT, L_DMV, L_UPS_SRV, L_NONE /* lanczos lut: unused (analytic) */, L_FD_MIP1, L_CUR_LUMA,
                      L_LUMA_INST, L_IN_COLOR, L_UPS_UAV, L_OUT, L_LOCKS, L_CB, -1, -1, -1},
    /* rcas (unused) */ {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
};
/* physical images */
enum
{
    I_ACC1 = 0, I_ACC2, I_LUMA1, I_LUMA2, I_INTER, I_SHADE, I_LOCKS, I_UPS1, I_UPS2, I_SPD, I_FD1, I_LH1, I_LH2, I_ATOMIC,
    I_DREACT, I_DMV, I_DDEPTH, I_RPND, I_EXPO, I_REACT, I_FINFO, I_IN_COLOR, I_IN_DEPTH, I_IN_MV, I_OUT, I_COUNT
};
struct f31_cb
{
    int32_t renderSize[2], prevRenderSize[2], upscaleSize[2], prevUpscaleSize[2], maxRenderSize[2], maxUpscaleSize[2];
    float deviceToViewDepth[4];
    float jitter[2], prevJitter[2], mvScale[2], downscale[2], mvJitterCancel[2];
    float tanHalfFov, jitterSeqLen, deltaTime, deltaPreExposure, viewSpaceToMeters, frameIndex, velocityFactor,
        reactivenessScale, shadingChangeScale, accumulationAddedPerFrame, minDisocclusionAccumulation;
};
struct f31_cb_spd
{
    uint32_t mips, numWorkGroups, workGroupOffset[2], renderSize[2];
};
#define F31_SLOT_BYTES 512u /* the FSR constants at +0, SPD's at +256 */
static bool g_f31_ready = false, g_f31_on = false;
static VkDevice g_f31_dev = VK_NULL_HANDLE;
static VkPipeline g_f31_pipe[F31_NPASS] = {};
static VkPipelineLayout g_f31_pl[F31_NPASS] = {};
static VkDescriptorSetLayout g_f31_dsl[F31_NPASS] = {};
static VkDescriptorSet g_f31_set[8][2][F31_RING] = {}; /* pass, parity, constants slot */
static VkDescriptorSet g_f31_clear_set[I_COUNT] = {};
static VkImageView g_f31_view[I_COUNT] = {};
static VkImageView g_f31_spd_mip[6] = {};
static VkFormat g_f31_fmt[I_COUNT] = {};
static uint32_t g_f31_w[I_COUNT] = {}, g_f31_h[I_COUNT] = {};
static VkSampler g_f31_smp = VK_NULL_HANDLE;
static VkBuffer g_f31_ubo = VK_NULL_HANDLE;
static uint8_t *g_f31_ubo_map = nullptr;
static uint32_t g_f31_rw = 2560, g_f31_rh = 1440, g_f31_ow = 3840, g_f31_oh = 2160;
static volatile uint32_t g_f31_out_words[8] = {};
static volatile bool g_f31_out_have = false;
static uint64_t g_f31_blocks = 0, g_f31_consts = 0, g_f31_skips = 0;
static float g_f31_prev_jitter[2] = {}, g_f31_frame_index = 0.0f;
static uint64_t g_f31_last_cuts = 0;
static bool g_f31_cleared = false;
static float g_f31_jsign = 1.0f, g_f31_mvsign = 1.0f, g_f31_jsx = 1.0f, g_f31_jsy = 1.0f; /* + per axis: -jxneg / -jyneg */ /* /data/ps5-fg-fsr31-jneg, -mvneg at init: flip for a test */
struct f31_push
{
    float v[4];
    int32_t size[2];
    int32_t pad[2];
};

/* FSR 4 (fsr4up.inc, included after this file): the same inputs, record point and constants slot */
static void fsr4_init(VkDevice device, VmaAllocator allocator);
static void fsr4_on_apply(uint32_t slot, float jx, float jy, bool cut);
/* (2026-12-12) the menu's Sharpness and Color & contrast rows on FSR 4 - f4rcas/f4_rcas.comp, run as
 * the chain's last pass (rcas in chain.txt). Levels: s 0/0.35/0.70/0.95, contrast 0/0.16/0.26/0.42, vibrance 0/0.45/1/0.30 */
static volatile int g_up_sharp = 0, g_up_color = 0;
static const float k_up_sharp_s[4] = {0.0f, 0.35f, 0.70f, 0.95f};
static const float k_up_con[4] = {0.0f, 0.16f, 0.26f, 0.42f}, k_up_vib[4] = {0.0f, 0.45f, 1.00f, 0.30f};
static inline uint32_t up_grade_word(void)
{
    const int lv = g_up_color;
    if (lv <= 0 || lv > 3)
        return 0u;
    const uint32_t con = (uint32_t)(k_up_con[lv] * 1000.0f + 0.5f), vib = (uint32_t)(k_up_vib[lv] * 1000.0f + 0.5f);
    return (con > 1023u ? 1023u : con) | (vib > 2047u ? 2047u : vib) << 10;
}
static bool fsr4_record(VkCommandBuffer cmd, uint64_t frame, uint32_t slot);
static void upscale_post_init(VkDevice device, VmaAllocator allocator); /* upscale_post.inc */
static void upscale_post_record(VkCommandBuffer cmd, int mode, int free_img);
static uint64_t g_f4_blocks = 0, g_f31_after_f4 = 0;

static bool f31_image(VkDevice device, VmaAllocator allocator, int id, VkFormat fmt, uint32_t w, uint32_t h, uint32_t mips)
{
    VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = mips;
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
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr31up: image %d (format %d, %ux%u, %u mips) FAILED rc %d\n", id, (int)fmt, w, h, mips, (int)r);
        return false;
    }
    VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = fmt;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
    if (vkCreateImageView(device, &vci, nullptr, &g_f31_view[id]) != VK_SUCCESS)
    {
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr31up: image %d view FAILED\n", id);
        return false;
    }
    if (id == I_SPD)
        for (uint32_t m = 0; m < 6 && m < mips; m++)
        {
            vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1};
            if (vkCreateImageView(device, &vci, nullptr, &g_f31_spd_mip[m]) != VK_SUCCESS)
            {
                flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr31up: SPD mip %u view FAILED\n", m);
                return false;
            }
        }
    g_f31_fmt[id] = fmt;
    g_f31_w[id] = w;
    g_f31_h[id] = h;
    return true;
}

/* logical -> the view for this frame's parity (the SDK's ping-pong: odd frames read 2 and write 1) */
static VkImageView f31_view(int l, bool odd)
{
    switch (l)
    {
    case L_IN_COLOR: return g_f31_view[I_IN_COLOR];
    case L_IN_DEPTH: return g_f31_view[I_IN_DEPTH];
    case L_IN_MV: return g_f31_view[I_IN_MV];
    case L_OUT: return g_f31_view[I_OUT];
    case L_EXPOSURE: return g_f31_view[I_EXPO];
    case L_REACTIVE:
    case L_TRANSP: return g_f31_view[I_REACT];
    case L_FRAME_INFO: return g_f31_view[I_FINFO];
    case L_SPD_ATOMIC: return g_f31_view[I_ATOMIC];
    case L_SPD_MIPS: return g_f31_view[I_SPD];
    case L_SPD_MIP0: case L_SPD_MIP1: case L_SPD_MIP2: case L_SPD_MIP3: case L_SPD_MIP4: case L_SPD_MIP5:
        return g_f31_spd_mip[l - L_SPD_MIP0];
    case L_ACC_SRV: return g_f31_view[odd ? I_ACC2 : I_ACC1];
    case L_ACC_UAV: return g_f31_view[odd ? I_ACC1 : I_ACC2];
    case L_CUR_LUMA: return g_f31_view[odd ? I_LUMA2 : I_LUMA1];
    case L_PREV_LUMA: return g_f31_view[odd ? I_LUMA1 : I_LUMA2];
    case L_FARTHEST:
    case L_LUMA_INST: return g_f31_view[I_INTER];
    case L_SHADING: return g_f31_view[I_SHADE];
    case L_LOCKS: return g_f31_view[I_LOCKS];
    case L_UPS_SRV: return g_f31_view[odd ? I_UPS2 : I_UPS1];
    case L_UPS_UAV: return g_f31_view[odd ? I_UPS1 : I_UPS2];
    case L_FD_MIP1: return g_f31_view[I_FD1];
    case L_LH_SRV: return g_f31_view[odd ? I_LH2 : I_LH1];
    case L_LH_UAV: return g_f31_view[odd ? I_LH1 : I_LH2];
    case L_DREACT: return g_f31_view[I_DREACT];
    case L_DMV: return g_f31_view[I_DMV];
    case L_DDEPTH: return g_f31_view[I_DDEPTH];
    case L_RPND: return g_f31_view[I_RPND];
    default: return VK_NULL_HANDLE;
    }
}

static bool f31_pipeline(VkDevice device, int p)
{
    const struct fsr31_probe_pass &P = FSR31_PROBE[p];
    VkDescriptorSetLayoutBinding b[24] = {};
    uint32_t n = 0;
    for (uint32_t i = 0; i < P.nbind && n < 24; i++)
    {
        if (P.bind[i][2] < 0)
            continue;
        b[n].binding = (uint32_t)P.bind[i][1];
        b[n].descriptorType = (VkDescriptorType)P.bind[i][2];
        b[n].descriptorCount = 1;
        b[n].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        n++;
    }
    VkDescriptorSetLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.bindingCount = n;
    lci.pBindings = b;
    if (vkCreateDescriptorSetLayout(device, &lci, nullptr, &g_f31_dsl[p]) != VK_SUCCESS)
        return false;
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(f31_push)};
    VkPipelineLayoutCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1;
    pci.pSetLayouts = &g_f31_dsl[p];
    pci.pushConstantRangeCount = 1;
    pci.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(device, &pci, nullptr, &g_f31_pl[p]) != VK_SUCCESS)
        return false;
    VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = P.bytes;
    smi.pCode = P.spv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smi, nullptr, &mod) != VK_SUCCESS)
        return false;
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = g_f31_pl[p];
    lsfg_heap_scope(1); /* the compiler's small blocks from Sword's arena, not the game's nearly full heap (heap.cpp) */
    const bool ok = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_f31_pipe[p]) == VK_SUCCESS;
    lsfg_heap_scope(-1);
    return ok;
}

static bool f31_write_set(VkDevice device, int p, VkDescriptorSet s, bool odd, uint32_t slot)
{
    const struct fsr31_probe_pass &P = FSR31_PROBE[p];
    VkWriteDescriptorSet w[24] = {};
    VkDescriptorImageInfo ii[24] = {};
    VkDescriptorBufferInfo bi[24] = {};
    uint32_t n = 0;
    for (uint32_t i = 0; i < P.nbind && n < 24; i++)
    {
        const int kind = P.bind[i][2], binding = P.bind[i][1];
        if (kind < 0)
            continue;
        w[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[n].dstSet = s;
        w[n].dstBinding = (uint32_t)binding;
        w[n].descriptorCount = 1;
        w[n].descriptorType = (VkDescriptorType)kind;
        if (p >= F31_P_CLEAR_F)
        { /* the clear passes: binding 0 = the image to clear, set per image (f31_clear_sets) */
            continue;
        }
        const int l = binding < 16 ? F31_MAP[p][binding] : -1;
        if (kind == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
        {
            bi[n] = {g_f31_ubo, (VkDeviceSize)slot * F31_SLOT_BYTES + (l == L_CB_SPD ? 256u : 0u), 256};
            w[n].pBufferInfo = &bi[n];
        }
        else
        {
            const VkImageView v = f31_view(l, odd);
            if (v == VK_NULL_HANDLE)
            {
                flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr31up: pass %s binding %d (logical %d) has no view\n", P.name, binding, l);
                return false;
            }
            ii[n] = {kind == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ? g_f31_smp : VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL};
            w[n].pImageInfo = &ii[n];
        }
        n++;
    }
    vkUpdateDescriptorSets(device, n, w, 0, nullptr);
    return true;
}

static void fsr31_init(VkDevice device, VmaAllocator allocator)
{
    const char *const L = "/data/ps5-framegen-logs/ps5-worker.txt";
    if (g_f31_ready || !g_es_fb)
    {
        if (!g_es_fb)
            flog(L, "fsr31up: needs the early snapshot with the game's TAA (/data/ps5-fg-earlysnap-taa) - off\n");
        return;
    }
    g_f31_dev = device;
    g_f31_jsign = sw_on("/data/ps5-fg-fsr31-jneg") ? -1.0f : 1.0f;
    g_f31_jsx = g_f31_jsign * (sw_on("/data/ps5-fg-fsr31-jxneg") ? -1.0f : 1.0f);
    g_f31_jsy = g_f31_jsign * (sw_on("/data/ps5-fg-fsr31-jyneg") ? -1.0f : 1.0f);
    g_f31_mvsign = sw_on("/data/ps5-fg-fsr31-mvneg") ? -1.0f : 1.0f;
    { /* the render size the game's resolution entry gave (1440p, Balanced 2258x1270, Performance 1920x1080...), not a fixed 1440p */
        uint32_t words[3][8];
        uint64_t in[22];
        uint32_t cw = 0, ch = 0;
        if (mv_snapshot(words, in))
            mv_desc_size(words[2][1], words[2][2], &cw, &ch);
        if (cw >= 1280u && cw <= g_f31_ow && ch >= 720u && ch <= g_f31_oh)
        {
            g_f31_rw = cw;
            g_f31_rh = ch;
        }
        flog(L, "fsr31up: render size %ux%u (the game's colour now: %ux%u)\n", g_f31_rw, g_f31_rh, cw, ch);
    }
    const uint32_t rw = g_f31_rw, rh = g_f31_rh, ow = g_f31_ow, oh = g_f31_oh, hw = (rw + 1) / 2, hh = (rh + 1) / 2;
    bool ok = true;
    for (int p = 0; ok && p < F31_NPASS; p++)
        if (p != F31_P_RCAS)
            ok = f31_pipeline(device, p);
    if (!ok)
    {
        flog(L, "fsr31up: pipelines FAILED\n");
        return;
    }
    /* ps5vk has no storage R8_UNORM / R16_SFLOAT (rc -11): R32_SFLOAT in their place (the descriptor format decides
     * typed loads and stores on this GPU, so the shaders' r8 / r16f qualifiers still work) */
    const VkFormat R8 = VK_FORMAT_R32_SFLOAT, R16F = VK_FORMAT_R32_SFLOAT, RG16F = VK_FORMAT_R16G16_SFLOAT,
                   RGBA16F = VK_FORMAT_R16G16B16A16_SFLOAT, R32F = VK_FORMAT_R32_SFLOAT, R32U = VK_FORMAT_R32_UINT;
    ok = f31_image(device, allocator, I_ACC1, R8, rw, rh, 1) && f31_image(device, allocator, I_ACC2, R8, rw, rh, 1) &&
         f31_image(device, allocator, I_LUMA1, R16F, rw, rh, 1) && f31_image(device, allocator, I_LUMA2, R16F, rw, rh, 1) &&
         f31_image(device, allocator, I_INTER, R16F, rw, rh, 1) && f31_image(device, allocator, I_SHADE, R8, hw, hh, 1) &&
         f31_image(device, allocator, I_LOCKS, R8, ow, oh, 1) && f31_image(device, allocator, I_UPS1, RGBA16F, ow, oh, 1) &&
         f31_image(device, allocator, I_UPS2, RGBA16F, ow, oh, 1) && f31_image(device, allocator, I_SPD, RG16F, hw, hh, 6) &&
         f31_image(device, allocator, I_FD1, R16F, hw, hh, 1) && f31_image(device, allocator, I_LH1, RGBA16F, rw, rh, 1) &&
         f31_image(device, allocator, I_LH2, RGBA16F, rw, rh, 1) && f31_image(device, allocator, I_ATOMIC, R32U, 1, 1, 1) &&
         f31_image(device, allocator, I_DREACT, VK_FORMAT_R8G8B8A8_UNORM, rw, rh, 1) && f31_image(device, allocator, I_DMV, RG16F, rw, rh, 1) &&
         f31_image(device, allocator, I_DDEPTH, R32F, rw, rh, 1) && f31_image(device, allocator, I_RPND, R32U, rw, rh, 1) &&
         f31_image(device, allocator, I_EXPO, VK_FORMAT_R32G32_SFLOAT, 1, 1, 1) && f31_image(device, allocator, I_REACT, R8, 1, 1, 1) &&
         f31_image(device, allocator, I_FINFO, VK_FORMAT_R32G32B32A32_SFLOAT, 1, 1, 1);
    if (!ok)
    {
        flog(L, "fsr31up: images FAILED (out of memory?)\n");
        return;
    }
    /* the game's four images: small views whose words the game's descriptors replace (ps5vk_ps5_set_raw_view) */
    g_f31_view[I_IN_COLOR] = mv_dummy_view(device, allocator, RGBA16F);
    g_f31_view[I_IN_DEPTH] = mv_dummy_view(device, allocator, R32F);
    g_f31_view[I_IN_MV] = mv_dummy_view(device, allocator, RG16F);
    g_f31_view[I_OUT] = mv_dummy_view(device, allocator, RGBA16F);
    if (!g_f31_view[I_IN_COLOR] || !g_f31_view[I_IN_DEPTH] || !g_f31_view[I_IN_MV] || !g_f31_view[I_OUT])
    {
        flog(L, "fsr31up: game views FAILED\n");
        return;
    }
    {
        VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.maxLod = 16.0f;
        if (vkCreateSampler(device, &si, nullptr, &g_f31_smp) != VK_SUCCESS)
            return;
    }
    {
        VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = (VkDeviceSize)F31_SLOT_BYTES * F31_RING;
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VmaAllocationCreateInfo aci = {};
        aci.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
        aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocation a = VK_NULL_HANDLE;
        VmaAllocationInfo info = {};
        if (vmaCreateBuffer(allocator, &bci, &aci, &g_f31_ubo, &a, &info) != VK_SUCCESS || !info.pMappedData)
        {
            flog(L, "fsr31up: constants buffer FAILED\n");
            return;
        }
        g_f31_ubo_map = (uint8_t *)info.pMappedData;
        memset(g_f31_ubo_map, 0, (size_t)F31_SLOT_BYTES * F31_RING);
    }
    VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2048}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2048},
                                  {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 512}};
    VkDescriptorPoolCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dci.maxSets = 8 * 2 * F31_RING + I_COUNT + 8;
    dci.poolSizeCount = 3;
    dci.pPoolSizes = ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(device, &dci, nullptr, &pool) != VK_SUCCESS)
    {
        flog(L, "fsr31up: descriptor pool FAILED\n");
        return;
    }
    for (int p = 0; ok && p < 7; p++)
    { /* one pool per pass: one big pool ran out of pool memory at pass 4 (rc -1000069000) */
        uint32_t nst = 0, ncs = 0, nub = 0, nsi = 0; /* + plain sampled images (the utexture2D reads) */
        for (uint32_t i = 0; i < FSR31_PROBE[p].nbind; i++)
        {
            const int k = FSR31_PROBE[p].bind[i][2];
            nst += k == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            ncs += k == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            nub += k == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            nsi += k == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        }
        const uint32_t sets = 2 * F31_RING;
        VkDescriptorPoolSize pps[4] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (nst ? nst : 1) * sets},
                                       {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, (nsi ? nsi : 1) * sets},
                                       {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, (ncs ? ncs : 1) * sets},
                                       {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, (nub ? nub : 1) * sets}};
        VkDescriptorPoolCreateInfo pci2 = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pci2.maxSets = sets;
        pci2.poolSizeCount = 4;
        pci2.pPoolSizes = pps;
        VkDescriptorPool pp = VK_NULL_HANDLE;
        if (vkCreateDescriptorPool(device, &pci2, nullptr, &pp) != VK_SUCCESS)
        {
            flog(L, "fsr31up: pool for pass %d FAILED\n", p);
            ok = false;
            break;
        }
        for (int odd = 0; ok && odd < 2; odd++)
            for (uint32_t sl = 0; ok && sl < F31_RING; sl++)
            {
                VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                ai.descriptorPool = pp;
                ai.descriptorSetCount = 1;
                ai.pSetLayouts = &g_f31_dsl[p];
                const VkResult ar = vkAllocateDescriptorSets(device, &ai, &g_f31_set[p][odd][sl]);
                ok = ar == VK_SUCCESS && f31_write_set(device, p, g_f31_set[p][odd][sl], odd != 0, sl);
                if (!ok)
                    flog(L, "fsr31up: set pass %d parity %d slot %u: allocate rc %d\n", p, odd, sl, (int)ar);
            }
    }
    /* one clear set per own image (float or uint pass by format) */
    for (int id = 0; ok && id < I_IN_COLOR; id++)
    {
        const int p = (g_f31_fmt[id] == R32U) ? F31_P_CLEAR_U : F31_P_CLEAR_F;
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &g_f31_dsl[p];
        const VkResult ar = vkAllocateDescriptorSets(device, &ai, &g_f31_clear_set[id]);
        ok = ar == VK_SUCCESS;
        if (!ok)
            flog(L, "fsr31up: clear set %d: allocate rc %d\n", id, (int)ar);
        if (ok)
        {
            VkDescriptorImageInfo ii = {VK_NULL_HANDLE, g_f31_view[id], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = g_f31_clear_set[id];
            w.dstBinding = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w.pImageInfo = &ii;
            vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
        }
    }
    g_f31_ready = ok;
    g_f31_on = ok;
    if (ok)
        upscale_post_init(device, allocator); /* Sharpness / Color for GAME TAA and FSR 3.1 */
    flog(L, "fsr31up: FSR 3.1 upscaler %ux%u -> %ux%u: %s (passes, ~%u MB of images, %u sets)\n", rw, rh, ow, oh,
         ok ? "READY" : "FAILED (descriptor sets)",
         (unsigned)(((uint64_t)ow * oh * 8u * 2u + (uint64_t)ow * oh + (uint64_t)rw * rh * (1 + 1 + 2 + 2 + 2 + 8 + 8 + 4 + 4 + 4 + 4)) >> 20),
         (unsigned)(7 * 2 * F31_RING));
    if (ok)
        fsr4_init(device, allocator); /* FSR 4 beside it (its passes compile on their own thread) */
}

/* the game thread, in the TAA apply hook, right after the original apply (a = result, b = the upscaler, c = inputs) */
static void fsr31_on_apply(uint64_t a, uint64_t b, uint64_t c)
{
    if (!g_f31_on || !mv_plausible(a) || !mv_plausible(b) || !mv_plausible(c))
        return;
    /* the output image's descriptor (result[0] -> +8 -> +0x28 -> +0x18), as mvview reads the inputs' */
    {
        const uint64_t o = *(const volatile uint64_t *)(uintptr_t)a;
        const uint64_t desc = mv_ld(mv_ld(mv_ld(o, 8), 0x28), 0x18);
        if (mv_plausible(desc))
        {
            for (int j = 0; j < 4; j++)
            {
                const uint64_t w = mv_ld(desc, (uint64_t)j * 8);
                g_f31_out_words[2 * j] = (uint32_t)w;
                g_f31_out_words[2 * j + 1] = (uint32_t)(w >> 32);
            }
            g_f31_out_have = true;
        }
    }
    const volatile float *in = (const volatile float *)(uintptr_t)c;
    const float ms = in[14], nearz = in[16], fov = in[18]; /* in+0x38 frame ms, +0x40 near, +0x48 vertical FOV (rad) */
    const volatile float *jit = (const volatile float *)(uintptr_t)(b + 0x190); /* the TAA's Halton jitter, render px */
    const uint64_t fr = g_es_next_frame;
    const uint32_t slot = (uint32_t)(fr % F31_RING);
    f31_cb cb = {};
    cb.renderSize[0] = cb.prevRenderSize[0] = cb.maxRenderSize[0] = (int32_t)g_f31_rw;
    cb.renderSize[1] = cb.prevRenderSize[1] = cb.maxRenderSize[1] = (int32_t)g_f31_rh;
    cb.upscaleSize[0] = cb.prevUpscaleSize[0] = cb.maxUpscaleSize[0] = (int32_t)g_f31_ow;
    cb.upscaleSize[1] = cb.prevUpscaleSize[1] = cb.maxUpscaleSize[1] = (int32_t)g_f31_oh;
    /* reversed, infinite: c = 0 + eps, e = near (the SDK's setupDeviceDepthToViewSpaceDepthParams) */
    const float aspect = (float)g_f31_rw / (float)g_f31_rh;
    const float f = (fov > 0.1f && fov < 3.0f) ? fov : 0.7f;
    const float cot = cosf(0.5f * f) / sinf(0.5f * f);
    cb.deviceToViewDepth[0] = -(0.0f + 1.192092896e-07f);
    cb.deviceToViewDepth[1] = (nearz > 0.0f && nearz < 10.0f) ? nearz : 0.05f;
    cb.deviceToViewDepth[2] = 1.0f / (cot / aspect);
    cb.deviceToViewDepth[3] = 1.0f / cot;
    const float jx = g_f31_jsx * jit[0], jy = g_f31_jsy * jit[1];
    cb.jitter[0] = jx;
    cb.jitter[1] = jy;
    cb.prevJitter[0] = g_f31_prev_jitter[0];
    cb.prevJitter[1] = g_f31_prev_jitter[1];
    g_f31_prev_jitter[0] = jx;
    g_f31_prev_jitter[1] = jy;
    cb.mvScale[0] = g_f31_mvsign / (float)g_f31_rw;
    cb.mvScale[1] = g_f31_mvsign / (float)g_f31_rh;
    cb.downscale[0] = (float)g_f31_rw / (float)g_f31_ow;
    cb.downscale[1] = (float)g_f31_rh / (float)g_f31_oh;
    cb.tanHalfFov = tanf(atanf(tanf(0.5f * f) * aspect)); /* horizontal half angle, as the SDK */
    cb.jitterSeqLen = ceilf(8.0f * ((float)g_f31_ow / (float)g_f31_rw) * ((float)g_f31_ow / (float)g_f31_rw)); /* ffxFsr3UpscalerGetJitterPhaseCount: 18 at 1440p, 23 Balanced, 32 Performance */
    cb.deltaTime = (ms > 0.0f && ms < 1000.0f) ? ms / 1000.0f : 0.033f;
    cb.deltaPreExposure = 1.0f;
    cb.viewSpaceToMeters = 1.0f;
    const bool cut = g_mv_cuts != g_f31_last_cuts;
    if (cut)
    {
        g_f31_last_cuts = g_mv_cuts;
        g_f31_frame_index = 0.0f;
    }
    cb.frameIndex = g_f31_frame_index;
    g_f31_frame_index += 1.0f;
    cb.velocityFactor = 1.0f;
    cb.reactivenessScale = 1.0f;
    cb.shadingChangeScale = 1.0f;
    cb.accumulationAddedPerFrame = 1.0f / 3.0f;
    cb.minDisocclusionAccumulation = -1.0f / 3.0f;
    /* SPD (ffxSpdSetup on the render rect, all mips) */
    f31_cb_spd sp = {};
    const uint32_t ex = (g_f31_rw - 1) / 64, ey = (g_f31_rh - 1) / 64;
    sp.workGroupOffset[0] = 0;
    sp.workGroupOffset[1] = 0;
    sp.numWorkGroups = (ex + 1) * (ey + 1);
    {
        uint32_t m = 0, v = g_f31_rw > g_f31_rh ? g_f31_rw : g_f31_rh;
        while (v > 1)
        {
            v >>= 1;
            m++;
        }
        sp.mips = m > 12 ? 12 : m;
    }
    sp.renderSize[0] = g_f31_rw;
    sp.renderSize[1] = g_f31_rh;
    memcpy(g_f31_ubo_map + (size_t)slot * F31_SLOT_BYTES, &cb, sizeof(cb));
    memcpy(g_f31_ubo_map + (size_t)slot * F31_SLOT_BYTES + 256u, &sp, sizeof(sp));
    g_f31_consts++;
    fsr4_on_apply(slot, jx, jy, cut); /* FSR 4's constants for the same frame (when it is ready) */
}

static void f31_clear(VkCommandBuffer cmd, int id, float v0, float v1)
{
    const int p = (g_f31_fmt[id] == VK_FORMAT_R32_UINT) ? F31_P_CLEAR_U : F31_P_CLEAR_F;
    f31_push pc = {};
    pc.v[0] = v0;
    pc.v[1] = v1;
    pc.size[0] = (int32_t)g_f31_w[id];
    pc.size[1] = (int32_t)g_f31_h[id];
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_f31_pipe[p]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_f31_pl[p], 0, 1, &g_f31_clear_set[id], 0, nullptr);
    vkCmdPushConstants(cmd, g_f31_pl[p], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (g_f31_w[id] + 7) / 8, (g_f31_h[id] + 7) / 8, 1);
}
static void f31_dispatch(VkCommandBuffer cmd, int p, bool odd, uint32_t slot, uint32_t gx, uint32_t gy)
{
    f31_push pc = {};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_f31_pipe[p]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_f31_pl[p], 0, 1, &g_f31_set[p][odd ? 1 : 0][slot], 0, nullptr);
    vkCmdPushConstants(cmd, g_f31_pl[p], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, gx, gy, 1);
}

/* the worker, inside es_record (the block of `frame`, after MOTION's snapshot dispatch) */
/* the driver's raw-view table has 8 slots (prebuilt libps5vk: PS5VK_PS5_RAW_VIEWS 8, unrolled): g_mv_views keep 3 and
 * lsfg_hdr.inc's 10-bit views (the generator's pictures and outputs) take up to 5. Ours need 4 more, so while our passes
 * are recorded (the words are read at record time) lsfg_hdr's views step out and come back after; without this its
 * set_raw_view calls found the table full and the generated frames were written as RGBA8 into the 10-bit display
 * buffers . lsfg_hdr.inc (build step 8) has these. */
static void f31_lh_park(void);
static void f31_lh_unpark(void);
static void fsr31_record(VkCommandBuffer cmd, uint64_t frame)
{
    if (!g_f31_on || !g_f31_ready)
        return;
    if (sw_on("/data/ps5-fg-fsr31-off")) /* live: the game's own TAA picture, for an A/B on the same scene */
    {
        g_f31_skips++;
        /* the game's TAA picture gets the Sharpness / Color rows too (upscale_post.inc), in FSR 3.1's free images */
        if (g_f31_out_have && (g_up_sharp || g_up_color))
        {
            uint32_t tw8[8], tw = 0, th = 0;
            for (int i = 0; i < 8; i++)
                tw8[i] = g_f31_out_words[i];
            mv_desc_size(tw8[1], tw8[2], &tw, &th);
            if (tw == g_f31_ow && th == g_f31_oh)
            {
                f31_lh_park();
                ps5vk_ps5_set_raw_view(g_f31_view[I_OUT], tw8);
                upscale_post_record(cmd, 0, 0);
                ps5vk_ps5_set_raw_view(g_f31_view[I_OUT], nullptr);
                f31_lh_unpark();
                g_f31_cleared = false; /* its history image held our copy: FSR 3.1 starts over when picked */
            }
        }
        return;
    }
    uint32_t words[3][8];
    uint64_t in[22];
    if (!g_f31_out_have || !mv_snapshot(words, in))
    {
        g_f31_skips++;
        return;
    }
    uint32_t cw = 0, ch = 0, ow = 0, oh = 0;
    mv_desc_size(words[2][1], words[2][2], &cw, &ch);
    uint32_t ow8[8];
    for (int i = 0; i < 8; i++)
        ow8[i] = g_f31_out_words[i];
    mv_desc_size(ow8[1], ow8[2], &ow, &oh);
    if (cw != g_f31_rw || ch != g_f31_rh || ow != g_f31_ow || oh != g_f31_oh)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr31up: sizes differ (colour %ux%u, output %ux%u; built for %ux%u -> %ux%u) - skipped\n",
                 cw, ch, ow, oh, g_f31_rw, g_f31_rh, g_f31_ow, g_f31_oh);
        }
        g_f31_skips++;
        return;
    }
    f31_lh_park();
    ps5vk_ps5_set_raw_view(g_f31_view[I_IN_MV], words[0]);
    ps5vk_ps5_set_raw_view(g_f31_view[I_IN_DEPTH], words[1]);
    ps5vk_ps5_set_raw_view(g_f31_view[I_IN_COLOR], words[2]);
    ps5vk_ps5_set_raw_view(g_f31_view[I_OUT], ow8);
    const bool odd = (frame & 1u) != 0;
    const uint32_t slot = (uint32_t)(frame % F31_RING);
    if (fsr4_record(cmd, frame, slot)) /* FSR 4 ready and picked: its 28 passes in place of FSR 3.1's */
    {
        ps5vk_ps5_set_raw_view(g_f31_view[I_IN_MV], nullptr);
        ps5vk_ps5_set_raw_view(g_f31_view[I_IN_DEPTH], nullptr);
        ps5vk_ps5_set_raw_view(g_f31_view[I_IN_COLOR], nullptr);
        ps5vk_ps5_set_raw_view(g_f31_view[I_OUT], nullptr);
        f31_lh_unpark();
        return;
    }
    if (g_f4_blocks != 0 && g_f31_after_f4 != g_f4_blocks) /* FSR 4 ran since (in our shared images): start over */
    {
        g_f31_after_f4 = g_f4_blocks;
        g_f31_frame_index = 0.0f;
        g_f31_cleared = false;
    }
    if (!g_f31_cleared)
    {
        g_f31_cleared = true;
        const int z[] = {I_ACC1, I_ACC2, I_LUMA1, I_LUMA2, I_LH1, I_LH2, I_UPS1, I_UPS2, I_SPD, I_EXPO, I_REACT, I_INTER,
                         I_SHADE, I_LOCKS, I_FD1, I_DREACT, I_DMV, I_DDEPTH};
        for (int id : z)
            f31_clear(cmd, id, 0.0f, 0.0f);
        f31_clear(cmd, I_FINFO, -1.0f, 1.0f);
    }
    f31_clear(cmd, I_RPND, 0.0f, 0.0f); /* reversed depth: 0 */
    f31_clear(cmd, I_ATOMIC, 0.0f, 0.0f);
    const uint32_t sx = (g_f31_rw + 7) / 8, sy = (g_f31_rh + 7) / 8;
    const uint32_t spdx = (g_f31_rw - 1) / 64 + 1, spdy = (g_f31_rh - 1) / 64 + 1;
    f31_dispatch(cmd, F31_P_PREPARE, odd, slot, sx, sy);
    f31_dispatch(cmd, F31_P_LUMA_PYR, odd, slot, spdx, spdy);
    f31_clear(cmd, I_ATOMIC, 0.0f, 0.0f);
    f31_dispatch(cmd, F31_P_SHADE_PYR, odd, slot, spdx, spdy);
    f31_dispatch(cmd, F31_P_SHADE, odd, slot, (g_f31_rw / 2 + 7) / 8, (g_f31_rh / 2 + 7) / 8);
    f31_dispatch(cmd, F31_P_REACT, odd, slot, sx, sy);
    f31_dispatch(cmd, F31_P_LUMA_INST, odd, slot, sx, sy);
    f31_dispatch(cmd, F31_P_ACCUM, odd, slot, (g_f31_ow + 7) / 8, (g_f31_oh + 7) / 8);
    upscale_post_record(cmd, 1, odd ? 1 : 0); /* Sharpness / Color (the history image accumulate just read is free) */
    g_taa_up_frame[frame & 63u] = frame; /* the whole output is ours this frame (patch_step13) */
    ps5vk_ps5_set_raw_view(g_f31_view[I_IN_MV], nullptr); /* our slots back to the table */
    ps5vk_ps5_set_raw_view(g_f31_view[I_IN_DEPTH], nullptr);
    ps5vk_ps5_set_raw_view(g_f31_view[I_IN_COLOR], nullptr);
    ps5vk_ps5_set_raw_view(g_f31_view[I_OUT], nullptr);
    f31_lh_unpark();
    g_f31_blocks++;
    if ((g_f31_blocks % 1200u) == 1u)
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr31up: blocks %llu, constants %llu, skipped %llu (frame %llu)\n",
             (unsigned long long)g_f31_blocks, (unsigned long long)g_f31_consts, (unsigned long long)g_f31_skips,
             (unsigned long long)frame);
}
