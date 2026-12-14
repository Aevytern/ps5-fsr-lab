/* fsr31_probe.inc (2026-12-06): does ps5vk (Sword's driver + libpsbc) take the FidelityFX FSR 3.1 upscaler's
 * eight passes as they are? For each pass: a descriptor set layout from the SPIR-V's own bindings (fsr31_probe.h,
 * gen_probe_h.py), a pipeline layout, the shader module and the compute pipeline - each step's VkResult logged. Run
 * once, after FSR3 FI is built (fsr3_poll). The ISA log (ps5-isa-all.txt) gets the compiled code as for every pipeline. */
#include "fsr31_probe.h"
static bool g_fsr31_probed = false;
static void fsr31_probe(VkDevice device)
{
    const char *const L = "/data/ps5-framegen-logs/ps5-worker.txt";
    if (g_fsr31_probed)
        return;
    g_fsr31_probed = true;
    VkSampler smp = VK_NULL_HANDLE;
    {
        VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        vkCreateSampler(device, &si, nullptr, &smp);
    }
    int ok_all = 0;
    for (uint32_t p = 0; p < sizeof(FSR31_PROBE) / sizeof(FSR31_PROBE[0]); p++)
    {
        const struct fsr31_probe_pass &P = FSR31_PROBE[p];
        VkDescriptorSetLayoutBinding b[24] = {};
        uint32_t n = 0, nst = 0, nsi = 0, nub = 0, nsm = 0;
        for (uint32_t i = 0; i < P.nbind && n < 24; i++)
        {
            const int kind = P.bind[i][2];
            if (kind < 0)
                continue;
            b[n].binding = (uint32_t)P.bind[i][1];
            b[n].descriptorType = (VkDescriptorType)kind;
            b[n].descriptorCount = (uint32_t)P.bind[i][3];
            b[n].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            if (kind == VK_DESCRIPTOR_TYPE_SAMPLER)
            {
                b[n].pImmutableSamplers = &smp;
                nsm++;
            }
            nst += kind == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            nsi += kind == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            nub += kind == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            n++;
        }
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkDescriptorSetLayoutCreateInfo lci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lci.bindingCount = n;
        lci.pBindings = b;
        const VkResult r1 = vkCreateDescriptorSetLayout(device, &lci, nullptr, &dsl);
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkResult r2 = VK_ERROR_UNKNOWN, r3 = VK_ERROR_UNKNOWN, r4 = VK_ERROR_UNKNOWN;
        if (r1 == VK_SUCCESS)
        {
            VkPipelineLayoutCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pci.setLayoutCount = 1;
            pci.pSetLayouts = &dsl;
            r2 = vkCreatePipelineLayout(device, &pci, nullptr, &pl);
        }
        VkShaderModule mod = VK_NULL_HANDLE;
        if (r2 == VK_SUCCESS)
        {
            VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smi.codeSize = P.bytes;
            smi.pCode = P.spv;
            r3 = vkCreateShaderModule(device, &smi, nullptr, &mod);
        }
        VkPipeline pipe = VK_NULL_HANDLE;
        const uint64_t t0 = tsc();
        if (r3 == VK_SUCCESS)
        {
            VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = mod;
            ci.stage.pName = "main";
            ci.layout = pl;
            r4 = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe);
        }
        const uint64_t us = (tsc() - t0) / 1600u;
        ok_all += r4 == VK_SUCCESS;
        flog(L, "fsr31probe: %-22s local %ux%ux%u | storage %u sampled %u ubo %u samplers %u | dsl %d layout %d module %d pipeline %d (%llu us)\n",
             P.name, P.local[0], P.local[1], P.local[2], nst, nsi, nub, nsm, (int)r1, (int)r2, (int)r3, (int)r4,
             (unsigned long long)us);
    }
    flog(L, "fsr31probe: %d of %u FSR 3.1 upscaler passes compiled on the console\n", ok_all,
         (unsigned)(sizeof(FSR31_PROBE) / sizeof(FSR31_PROBE[0])));
}
