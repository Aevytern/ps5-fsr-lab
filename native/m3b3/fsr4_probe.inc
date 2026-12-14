/* fsr4_probe.inc (2026-12-06): does ps5vk take FSR 4's INT8 network (the BC-250 fork's shaders, the PS5's own
 * GPU, DXIL -> dxil-spirv classic -> rebind.py)? The SPIR-V and bind tables are read from /data/ps5-fg-fsr4/ (no
 * rebuild to try other shaders): <name>.spv + <name>.bind ("local x y z" then "set binding vktype count regN").
 * For each pass in /data/ps5-fg-fsr4/list.txt: layout, module, compute pipeline - VkResult and compile time logged. */
#include <stdio.h>
static bool g_fsr4_probed = false;
static void *f4_read(const char *path, size_t *size)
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
static void fsr4_probe_run(VkDevice device)
{
    const char *const L = "/data/ps5-framegen-logs/ps5-worker.txt";
    size_t ln = 0;
    char *list = (char *)f4_read("/data/ps5-fg-fsr4/list.txt", &ln);
    if (!list)
    {
        flog(L, "fsr4probe: no /data/ps5-fg-fsr4/list.txt\n");
        return;
    }
    flog(L, "fsr4probe: start (list %u bytes)\n", (unsigned)ln);
    VkSampler smp = VK_NULL_HANDLE;
    {
        VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        vkCreateSampler(device, &si, nullptr, &smp);
    }
    int ok_all = 0, total = 0;
    for (char *name = strtok(list, " \r\n"); name; name = strtok(nullptr, " \r\n"))
    {
        char path[256];
        size_t sb = 0, bb = 0;
        snprintf(path, sizeof(path), "/data/ps5-fg-fsr4/%s.spv", name);
        void *spv = f4_read(path, &sb);
        snprintf(path, sizeof(path), "/data/ps5-fg-fsr4/%s.bind", name);
        char *bind = (char *)f4_read(path, &bb);
        total++;
        if (!spv || !bind)
        {
            flog(L, "fsr4probe: %-10s missing spv or bind\n", name);
            free(spv);
            free(bind);
            continue;
        }
        VkDescriptorSetLayoutBinding b[32] = {};
        uint32_t n = 0, lx = 0, ly = 0, lz = 0;
        char *save = nullptr;
        for (char *line = strtok_r(bind, "\n", &save); line; line = strtok_r(nullptr, "\n", &save))
        {
            int s = 0, bi = 0, k = 0, c = 0;
            if (sscanf(line, "local %u %u %u", &lx, &ly, &lz) == 3)
                continue;
            if (sscanf(line, "%d %d %d %d", &s, &bi, &k, &c) != 4 || n >= 32)
                continue;
            b[n].binding = (uint32_t)bi;
            b[n].descriptorType = (VkDescriptorType)k;
            b[n].descriptorCount = c > 0 ? (uint32_t)c : 1u;
            b[n].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            if (k == VK_DESCRIPTOR_TYPE_SAMPLER)
                b[n].pImmutableSamplers = &smp;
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
            smi.codeSize = sb;
            smi.pCode = (const uint32_t *)spv;
            r3 = vkCreateShaderModule(device, &smi, nullptr, &mod);
        }
        VkPipeline pipe = VK_NULL_HANDLE;
        flog(L, "fsr4probe: %-10s compiling (%u KB, %u bindings, dsl %d module %d)\n", name, (unsigned)(sb / 1024), n, (int)r1, (int)r3);
        const uint64_t t0 = tsc();
        if (r3 == VK_SUCCESS)
        {
            VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = mod;
            ci.stage.pName = "main";
            ci.layout = pl;
            lsfg_heap_scope(1); /* the compiler's small blocks from Sword's arena, not the game's nearly full heap
                                 * (2026-12-06: "SYSTEM HEAP REFUSED" in ps5-heap.txt = the big FSR 4 passes' deaths) */
            r4 = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe);
            lsfg_heap_scope(-1);
        }
        const uint64_t ms = (tsc() - t0) / 1600000u; /* tsc ~1.6 GHz */
        ok_all += r4 == VK_SUCCESS;
        flog(L, "fsr4probe: %-10s local %ux%ux%u | %u bindings | dsl %d layout %d module %d pipeline %d (%llu ms, %u KB)\n",
             name, lx, ly, lz, n, (int)r1, (int)r2, (int)r3, (int)r4, (unsigned long long)ms, (unsigned)(sb / 1024));
        free(spv);
        free(bind);
    }
    free(list);
    flog(L, "fsr4probe: %d of %d FSR 4 passes compiled on the console\n", ok_all, total);
}

/* the probe runs on its own thread: a long compile must not hold the thread that called us (the game's frame) -
 * 2026-12-06: big FSR 4 passes killed the game silently; a compile taking seconds on the frame path is suspect */
static VkDevice g_fsr4_probe_dev = VK_NULL_HANDLE;
alignas(0x4000) static uint8_t g_fsr4_probe_stack[512u * 1024u];
static void *fsr4_probe_thread(void *)
{
    flog("/data/ps5-framegen-logs/ps5-worker.txt", "fsr4probe: on its own thread\n");
    fsr4_probe_run(g_fsr4_probe_dev);
    return nullptr;
}
static void fsr4_probe(VkDevice device)
{
    if (g_fsr4_probed)
        return;
    g_fsr4_probed = true;
    g_fsr4_probe_dev = device;
    pthread_attr_t attr;
    pthread_t th = {};
    if (pthread_attr_init(&attr) != 0)
        return;
    if (pthread_attr_setstack(&attr, g_fsr4_probe_stack, sizeof(g_fsr4_probe_stack)) == 0)
        pthread_create(&th, &attr, fsr4_probe_thread, nullptr);
    pthread_attr_destroy(&attr);
}
