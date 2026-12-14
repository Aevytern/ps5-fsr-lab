/* upscale_post.inc (2026-12-12) - Sharpness and Color & contrast for GAME TAA and FSR 3.1, the same menu rows FSR 4
 * already has (its rcas pass). Three dispatches at the end of our block, on the upscaler's output (the game's TAA
 * image, which FSR 3.1 overwrites): copy it into the FSR 3.1 history image that is free this frame (RCAS reads
 * neighbours), the scene's smoothed mean luminance (one workgroup), then RCAS + the grade back into the output.
 * Nothing runs while both rows are OFF. Included from fsr3.inc after fsr4up.inc (it reads g_up_sharp / g_up_color). */
#include "upscale_post_spv.h"

struct upscale_post_push
{
    uint32_t w, h;
    float sharp;
    uint32_t grade, reset;
};
static bool g_op_ready = false;
static VkPipeline g_op_pipe[3] = {};
static VkPipelineLayout g_op_pl = VK_NULL_HANDLE;
static VkDescriptorSetLayout g_op_dsl = VK_NULL_HANDLE;
static VkDescriptorSet g_op_set[2] = {}; /* the copy into I_UPS1 / I_UPS2 */
static VkImageView g_op_state = VK_NULL_HANDLE;
static int g_op_last_mode = -1;
static uint64_t g_op_runs = 0;

static void upscale_post_init(VkDevice device, VmaAllocator allocator)
{
    const char *const L = "/data/ps5-framegen-logs/ps5-worker.txt";
    VkDescriptorSetLayoutBinding b[3] = {};
    for (uint32_t i = 0; i < 3; i++)
        b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.bindingCount = 3;
    lci.pBindings = b;
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(upscale_post_push)};
    VkPipelineLayoutCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1;
    pci.pSetLayouts = &g_op_dsl;
    pci.pushConstantRangeCount = 1;
    pci.pPushConstantRanges = &pr;
    if (vkCreateDescriptorSetLayout(device, &lci, nullptr, &g_op_dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(device, &pci, nullptr, &g_op_pl) != VK_SUCCESS)
    {
        flog(L, "upscale post: layouts FAILED\n");
        return;
    }
    const uint32_t *code[3] = {post_copy_spv, post_mean_spv, upscale_post_spv};
    const size_t bytes[3] = {sizeof(post_copy_spv), sizeof(post_mean_spv), sizeof(upscale_post_spv)};
    for (int p = 0; p < 3; p++)
    {
        VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = bytes[p];
        smi.pCode = code[p];
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &smi, nullptr, &mod) != VK_SUCCESS)
        {
            flog(L, "upscale post: shader %d FAILED\n", p);
            return;
        }
        VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = g_op_pl;
        lsfg_heap_scope(1);
        const bool ok = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_op_pipe[p]) == VK_SUCCESS;
        lsfg_heap_scope(-1);
        if (!ok)
        {
            flog(L, "upscale post: pipeline %d FAILED\n", p);
            return;
        }
    }
    /* the state: 2x1 r32f */
    VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R32_SFLOAT;
    ici.extent = {2, 1, 1};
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
    if (vmaCreateImage(allocator, &ici, &aci, &image, &alloc, nullptr) != VK_SUCCESS)
    {
        flog(L, "upscale post: state image FAILED\n");
        return;
    }
    VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_R32_SFLOAT;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(device, &vci, nullptr, &g_op_state) != VK_SUCCESS)
        return;
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 6};
    VkDescriptorPoolCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dci.maxSets = 2;
    dci.poolSizeCount = 1;
    dci.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(device, &dci, nullptr, &pool) != VK_SUCCESS)
        return;
    for (int k = 0; k < 2; k++)
    {
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &g_op_dsl;
        if (vkAllocateDescriptorSets(device, &ai, &g_op_set[k]) != VK_SUCCESS)
        {
            flog(L, "upscale post: set %d FAILED\n", k);
            return;
        }
        VkDescriptorImageInfo ii[3] = {{VK_NULL_HANDLE, g_f31_view[I_OUT], VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, g_f31_view[k ? I_UPS2 : I_UPS1], VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, g_op_state, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet w[3] = {};
        for (uint32_t i = 0; i < 3; i++)
        {
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[i].dstSet = g_op_set[k];
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[i].pImageInfo = &ii[i];
        }
        vkUpdateDescriptorSets(device, 3, w, 0, nullptr);
    }
    g_op_ready = true;
    flog(L, "upscale post: Sharpness / Color & contrast for GAME TAA and FSR 3.1 READY\n");
}

/* the worker, inside fsr31_record, with the I_OUT raw view set. mode 0 = GAME TAA, 1 = FSR 3.1; free = the FSR 3.1
 * history image (0 I_UPS1, 1 I_UPS2) no pass reads again this frame */
static void upscale_post_record(VkCommandBuffer cmd, int mode, int free_img)
{
    if (!g_op_ready)
        return;
    static uint64_t polls = 0;
    if (g_f4_state != 2 && (polls++ % 120u) == 0) /* FSR 4's thread reads the rows; without it, here */
    {
        struct stat st;
        g_up_sharp = stat("/data/ps5-fg-rcas-high", &st) == 0 ? 3 : stat("/data/ps5-fg-rcas-med", &st) == 0 ? 2 : stat("/data/ps5-fg-rcas-low", &st) == 0 ? 1 : 0;
        g_up_color = stat("/data/ps5-fg-color-cinema", &st) == 0 ? 3 : stat("/data/ps5-fg-color-vivid", &st) == 0 ? 2 : stat("/data/ps5-fg-color-subtle", &st) == 0 ? 1 : 0;
    }
    upscale_post_push pc = {};
    pc.w = g_f31_ow;
    pc.h = g_f31_oh;
    pc.sharp = k_up_sharp_s[g_up_sharp & 3];
    pc.grade = up_grade_word();
    if (pc.sharp <= 0.0f && (pc.grade & 0x1fffffu) == 0u)
    {
        g_op_last_mode = -1; /* nothing to do: the next run starts its mean over */
        return;
    }
    pc.reset = mode != g_op_last_mode ? 1u : 0u;
    g_op_last_mode = mode;
    const VkDescriptorSet s = g_op_set[free_img ? 1 : 0];
    const uint32_t gx = (g_f31_ow + 7) / 8, gy = (g_f31_oh + 7) / 8;
    for (int p = 0; p < 3; p++)
    {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_op_pipe[p]);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_op_pl, 0, 1, &s, 0, nullptr);
        vkCmdPushConstants(cmd, g_op_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        if (p == 1)
            vkCmdDispatch(cmd, 1, 1, 1);
        else
            vkCmdDispatch(cmd, gx, gy, 1);
    }
    if ((++g_op_runs % 3600u) == 1u)
        flog("/data/ps5-framegen-logs/ps5-worker.txt", "upscale post: %s, sharpness %d, colour %d (runs %llu)\n",
             mode ? "FSR 3.1" : "GAME TAA", g_up_sharp, g_up_color, (unsigned long long)g_op_runs);
}
