#include "nn-vulkan.hpp"
#include "product_log.hpp"
#include "nn/io-profile.hpp"
#include "ablation.hpp"
#include "plan-command.hpp"
#include "llm.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

#define DEBUG_VULKAN_BUFFERS false
#define DEBUG_VULKAN_TRACE false

#if DEBUG_VULKAN_TRACE
    #define VULKAN_TRACE(...) printf("VULKAN_TRACE: "); printf(__VA_ARGS__); printf("\n");
#else
    #define VULKAN_TRACE(...)
#endif

static constexpr NnUint VULKAN_Q40_MATMUL_THREADS = 256u;
static constexpr NnUint VULKAN_SMALLK_Q40_MATMUL_THREADS = 128u;
static constexpr NnUint VULKAN_SMALLK_Q40_MATMUL_MAX_BLOCKS = 256u;

static bool envFlagEnabled(const char *name) {
    const char *value = std::getenv(name);
    return value != nullptr && std::strcmp(value, "0") != 0;
}


static bool vulkanMatmulSelectDebugEnabled() {
    static const bool enabled = envFlagEnabled("EDGEVISOR_DEBUG_VULKAN_MATMUL_SELECT");
    return enabled;
}

static bool vulkanSmallKMatmulDisabled() {
    static const bool disabled = envFlagEnabled("EDGEVISOR_VULKAN_DISABLE_SMALLK_MATMUL");
    return disabled;
}


static bool hasPortabilityExtension() {
#ifdef __APPLE__
    const std::vector<vk::ExtensionProperties> extensionProperties = vk::enumerateInstanceExtensionProperties();
    for (const auto& extension : extensionProperties) {
        if (std::strcmp(extension.extensionName, "VK_KHR_portability_enumeration") == 0)
            return true;
    }
#endif
    return false;
}

static void logVulkanPlanApplyAblationEvent(
    NnUint stageIndex,
    NnUint fromNode,
    NnUint toNode,
    NnUint layerIndex,
    NnUint pos,
    NnUint cmd,
    bool success,
    const char *reason) {
    EdgeVisorAblationEvent ev;
    ev.eventId = "plan_command_apply";
    ev.triggerPos = pos;
    ev.triggerLayer = layerIndex;
    ev.affectedStage = stageIndex;
    ev.fromNode = fromNode;
    ev.toNode = toNode;
    ev.selectedPolicy = std::string("gpu_apply_cmd_") + std::to_string((unsigned)cmd);
    ev.bindingUpdateCount = 1u;
    ev.applySuccess = success;
    auto appendFallbackReason = [&](const char *fallbackReason) {
        if (fallbackReason == nullptr || fallbackReason[0] == '\0') return;
        if (!ev.fallbackReason.empty()) ev.fallbackReason += ";";
        ev.fallbackReason += fallbackReason;
    };
    appendFallbackReason(reason);
    const EdgeVisorAblationConfig &cfg = getEdgeVisorAblationConfig();
    if (cfg.pointerSwizzlingMode == PointerSwizzlingMode::OPERATOR_REBUILD) {
        appendFallbackReason("operator_rebuild_substitutes_lightweight_pointer_swizzling");
        ev.fallbackCount = 1u;
    } else if (cfg.pointerSwizzlingMode == PointerSwizzlingMode::WEIGHT_REMATERIALIZE) {
        appendFallbackReason("weight_rematerialize_substitutes_lightweight_pointer_swizzling");
        ev.materializedBytes = ev.bindingUpdateCount;
        ev.fallbackCount = 1u;
    }
    edgevisorAblationLogEvent(ev);
}

static bool hasValidationLayer() {
    const std::vector<vk::LayerProperties> layerProperties = vk::enumerateInstanceLayerProperties();
    for (const auto& layer : layerProperties) {
        if (std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0)
            return true;
    }
    return false;
}

static void assertDeviceExtensionSupport(const vk::PhysicalDevice &physicalDevice, const std::vector<const char *> &requiredExtensions) {
    auto availableExtensions = physicalDevice.enumerateDeviceExtensionProperties();
    for (const auto& ext : requiredExtensions) {
        bool found = false;
        for (const auto& extension : availableExtensions) {
            if (std::strcmp(extension.extensionName, ext) == 0) {
                found = true;
                break;
            }
        }
        if (!found)
            throw std::runtime_error(std::string("Device extension ") + ext + " is not supported");
    }
}

#define MEMORY_TYPE_INDEX_NOT_FOUND ~0

static uint32_t findMemoryTypeIndex(const vk::PhysicalDevice *physicalDevice, vk::MemoryPropertyFlags expectedFlags) {
    vk::PhysicalDeviceMemoryProperties memoryProperties = physicalDevice->getMemoryProperties();
    for (uint32_t index = 0; index < memoryProperties.memoryTypeCount; index++) {
        auto flags = memoryProperties.memoryTypes[index].propertyFlags;
        if ((flags & expectedFlags) == expectedFlags) {
            return index;
        }
    }
    return MEMORY_TYPE_INDEX_NOT_FOUND;
}

NnVulkanContext::NnVulkanContext(const NnUint gpuIndex) {
    vk::InstanceCreateFlags createInstanceFlags(0);
    std::vector<const char*> instanceLayers = {};
    std::vector<const char*> instanceExtensions = {};
    std::vector<const char*> deviceExtension = {};

    if (hasValidationLayer()) {
        instanceLayers.push_back("VK_LAYER_KHRONOS_validation");
    }
    if (hasPortabilityExtension()) {
#ifdef VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
        createInstanceFlags |= static_cast<vk::InstanceCreateFlags>(VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR);
#endif
        instanceExtensions.push_back("VK_KHR_portability_enumeration");
        deviceExtension.push_back("VK_KHR_portability_subset");
    }
    deviceExtension.push_back("VK_KHR_8bit_storage");
    deviceExtension.push_back("VK_KHR_16bit_storage");
    deviceExtension.push_back("VK_KHR_maintenance4");

    vk::ApplicationInfo appInfo {"EdgeVisor", 1, nullptr, 0, VK_API_VERSION_1_2 };
    vk::InstanceCreateInfo instanceCreateInfo(createInstanceFlags, &appInfo, instanceLayers, instanceExtensions);
    instance = vk::createInstance(instanceCreateInfo);

    auto physicalDevices = instance.enumeratePhysicalDevices();
    const NnSize nDevices = physicalDevices.size();
    if (gpuIndex >= nDevices)
        throw std::runtime_error("Invalid GPU index, found " + std::to_string(nDevices) + " GPUs");
    physicalDevice = physicalDevices[gpuIndex];
    assertDeviceExtensionSupport(physicalDevice, deviceExtension);

    vk::PhysicalDeviceProperties deviceProps = physicalDevice.getProperties();
    vk::PhysicalDeviceMemoryProperties memoryProperties = physicalDevice.getMemoryProperties();
    if (productLogLevel() >= 1) {
        printf("🌋 Device: %s\n", (char*)deviceProps.deviceName);
        printf("🌋 DeviceApiVersion: %d.%d.%d\n", VK_VERSION_MAJOR(deviceProps.apiVersion), VK_VERSION_MINOR(deviceProps.apiVersion), VK_VERSION_PATCH(deviceProps.apiVersion));
        printf("🌋 MaxComputeSharedMemory: %d kB\n", deviceProps.limits.maxComputeSharedMemorySize / 1024);
        printf("🌋 NonCoherentAtomSize: %lu bytes\n", (NnSize)deviceProps.limits.nonCoherentAtomSize);
        for (unsigned int h = 0; h < memoryProperties.memoryHeapCount; h++) {
            if (memoryProperties.memoryHeaps[h].flags & vk::MemoryHeapFlagBits::eDeviceLocal)
                printf("🌋 Heap[%u]: %lu MB\n", h, ((NnSize)memoryProperties.memoryHeaps[h].size) / (1024 * 1024));
        }
    }

    vk::PhysicalDeviceFeatures deviceFeatures = physicalDevice.getFeatures();
    VkPhysicalDeviceFeatures2 deviceFeatures2;
    deviceFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    deviceFeatures2.pNext = nullptr;
    deviceFeatures2.features = (VkPhysicalDeviceFeatures)deviceFeatures;

    VkPhysicalDeviceVulkan11Features vk11Features;
    vk11Features.pNext = nullptr;
    vk11Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    deviceFeatures2.pNext = &vk11Features;

    VkPhysicalDeviceVulkan12Features vk12Features;
    vk12Features.pNext = nullptr;
    vk12Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk11Features.pNext = &vk12Features;
    vkGetPhysicalDeviceFeatures2(physicalDevice, &deviceFeatures2);

    std::vector<vk::QueueFamilyProperties> queueFamilyProps = physicalDevice.getQueueFamilyProperties();
    auto propIt = std::find_if(queueFamilyProps.begin(), queueFamilyProps.end(), [](const vk::QueueFamilyProperties& Prop) {
        return Prop.queueFlags & vk::QueueFlagBits::eCompute;
    });
    queueFamilyIndex = std::distance(queueFamilyProps.begin(), propIt);

    const float queuePriority = 1.0f;
    vk::DeviceQueueCreateInfo deviceQueueCreateInfo(vk::DeviceQueueCreateFlags(), queueFamilyIndex, 1, &queuePriority);

    vk::DeviceCreateInfo deviceCreateInfo(vk::DeviceCreateFlags(), deviceQueueCreateInfo);
    deviceCreateInfo.enabledExtensionCount = deviceExtension.size();
    deviceCreateInfo.ppEnabledExtensionNames = deviceExtension.data();
    deviceCreateInfo.setPNext(&deviceFeatures2);
    device = physicalDevice.createDevice(deviceCreateInfo);

    vk::CommandPoolCreateInfo commandPoolCreateInfo(vk::CommandPoolCreateFlags(vk::CommandPoolCreateFlagBits::eTransient | vk::CommandPoolCreateFlagBits::eResetCommandBuffer), queueFamilyIndex);
    commandPool = device.createCommandPool(commandPoolCreateInfo);
    queue = device.getQueue(queueFamilyIndex, 0);
    nonCoherentAtomSize = deviceProps.limits.nonCoherentAtomSize;
    VULKAN_TRACE("Context created");
}

NnVulkanContext::~NnVulkanContext() {
    device.destroyCommandPool(commandPool);
    device.destroy();
    instance.destroy();
    VULKAN_TRACE("Context destroyed");
}

static vk::Instance createProfileInstance() {
    vk::InstanceCreateFlags createInstanceFlags(0);
    std::vector<const char*> instanceExtensions;
    if (hasPortabilityExtension()) {
#ifdef VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
        createInstanceFlags |= static_cast<vk::InstanceCreateFlags>(VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR);
#endif
        instanceExtensions.push_back("VK_KHR_portability_enumeration");
    }
    vk::ApplicationInfo appInfo {"EdgeVisor", 1, nullptr, 0, VK_API_VERSION_1_2};
    vk::InstanceCreateInfo instanceCreateInfo(createInstanceFlags, &appInfo, {}, instanceExtensions);
    return vk::createInstance(instanceCreateInfo);
}

int nnVulkanDeviceCount() {
    vk::Instance instance = createProfileInstance();
    const int count = (int)instance.enumeratePhysicalDevices().size();
    instance.destroy();
    return count;
}

static int vulkanDeviceScore(vk::PhysicalDeviceType type) {
    if (type == vk::PhysicalDeviceType::eDiscreteGpu) return 3;
    if (type == vk::PhysicalDeviceType::eIntegratedGpu) return 2;
    if (type == vk::PhysicalDeviceType::eVirtualGpu) return 1;
    return 0;
}

static unsigned long long vulkanDeviceLocalBytes(const vk::PhysicalDevice &device) {
    const vk::PhysicalDeviceMemoryProperties memory = device.getMemoryProperties();
    unsigned long long heapBytes = 0;
    for (unsigned h = 0; h < memory.memoryHeapCount; ++h) {
        if (memory.memoryHeaps[h].flags & vk::MemoryHeapFlagBits::eDeviceLocal)
            heapBytes += (unsigned long long)memory.memoryHeaps[h].size;
    }
    return heapBytes;
}

int nnVulkanPreferredDeviceIndex() {
    vk::Instance instance = createProfileInstance();
    const std::vector<vk::PhysicalDevice> devices = instance.enumeratePhysicalDevices();
    int best = 0;
    int bestScore = -1;
    unsigned long long bestBytes = 0;
    for (size_t i = 0; i < devices.size(); ++i) {
        const vk::PhysicalDeviceProperties props = devices[i].getProperties();
        const int score = vulkanDeviceScore(props.deviceType);
        const unsigned long long bytes = vulkanDeviceLocalBytes(devices[i]);
        if (score > bestScore || (score == bestScore && bytes > bestBytes)) {
            best = (int)i;
            bestScore = score;
            bestBytes = bytes;
        }
    }
    instance.destroy();
    return best;
}

std::string nnVulkanDeviceInfo(NnUint gpuIndex) {
    vk::Instance instance = createProfileInstance();
    const std::vector<vk::PhysicalDevice> devices = instance.enumeratePhysicalDevices();
    if (gpuIndex >= devices.size()) {
        instance.destroy();
        throw std::runtime_error("Invalid Vulkan GPU index");
    }
    const vk::PhysicalDeviceProperties props = devices[gpuIndex].getProperties();
    const vk::PhysicalDeviceMemoryProperties memory = devices[gpuIndex].getMemoryProperties();
    unsigned long long heapBytes = 0;
    for (unsigned h = 0; h < memory.memoryHeapCount; ++h) {
        if (memory.memoryHeaps[h].flags & vk::MemoryHeapFlagBits::eDeviceLocal)
            heapBytes += (unsigned long long)memory.memoryHeaps[h].size;
    }
    std::ostringstream out;
    out << "Vulkan[" << gpuIndex << "]: " << (const char *)props.deviceName
        << ", deviceLocal=" << (heapBytes / (1024ull * 1024ull)) << " MB";
    instance.destroy();
    return out.str();
}

unsigned long long nnVulkanDeviceLocalBytes(NnUint gpuIndex) {
    vk::Instance instance = createProfileInstance();
    const std::vector<vk::PhysicalDevice> devices = instance.enumeratePhysicalDevices();
    if (gpuIndex >= devices.size()) {
        instance.destroy();
        throw std::runtime_error("Invalid Vulkan GPU index");
    }
    const vk::PhysicalDeviceMemoryProperties memory = devices[gpuIndex].getMemoryProperties();
    unsigned long long heapBytes = 0;
    for (unsigned h = 0; h < memory.memoryHeapCount; ++h) {
        if (memory.memoryHeaps[h].flags & vk::MemoryHeapFlagBits::eDeviceLocal)
            heapBytes += (unsigned long long)memory.memoryHeaps[h].size;
    }
    instance.destroy();
    return heapBytes;
}

static std::vector<char> readProfileSpv(const char *fileName) {
    std::vector<std::string> paths;
    paths.push_back(std::string("src/nn/vulkan/") + fileName);
    paths.push_back(std::string("EdgeVisor/src/nn/vulkan/") + fileName);
#if defined(__linux__)
    char exe[4096];
    const ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        std::string dir(exe);
        const std::string::size_type slash = dir.find_last_of('/');
        if (slash != std::string::npos) dir.resize(slash);
        paths.push_back(dir + "/src/nn/vulkan/" + fileName);
        paths.push_back(dir + "/../src/nn/vulkan/" + fileName);
    }
#endif
    for (const std::string &path : paths) {
        std::ifstream in(path.c_str(), std::ios::binary);
        if (!in) continue;
        return std::vector<char>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    throw std::runtime_error(std::string(fileName) + " was not found next to the build");
}

double nnVulkanProfileGemmMs(NnUint gpuIndex, int n) {
    if (n < 16) n = 16;
    NnVulkanContext context(gpuIndex);
    const std::vector<char> code = readProfileSpv("profile_gemm.spv");
    vk::ShaderModuleCreateInfo shaderInfo(
        vk::ShaderModuleCreateFlags(),
        code.size(),
        reinterpret_cast<const uint32_t *>(code.data()));
    vk::ShaderModule shader = context.device.createShaderModule(shaderInfo);

    const vk::DescriptorSetLayoutBinding bindings[3] = {
        {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
    };
    vk::DescriptorSetLayoutCreateInfo setInfo(vk::DescriptorSetLayoutCreateFlags(), 3, bindings);
    vk::DescriptorSetLayout setLayout = context.device.createDescriptorSetLayout(setInfo);
    vk::PushConstantRange push(vk::ShaderStageFlagBits::eCompute, 0, sizeof(uint32_t));
    vk::PipelineLayoutCreateInfo layoutInfo(vk::PipelineLayoutCreateFlags(), 1, &setLayout, 1, &push);
    vk::PipelineLayout pipelineLayout = context.device.createPipelineLayout(layoutInfo);

    vk::PipelineShaderStageCreateInfo stage(
        vk::PipelineShaderStageCreateFlags(),
        vk::ShaderStageFlagBits::eCompute,
        shader,
        "main");
    vk::ComputePipelineCreateInfo pipelineInfo(vk::PipelineCreateFlags(), stage, pipelineLayout);
    vk::Pipeline pipeline = context.device.createComputePipelines(nullptr, pipelineInfo).value.front();

    const vk::DeviceSize bufferBytes = (vk::DeviceSize)n * (vk::DeviceSize)n * sizeof(float);
    const uint32_t memoryType = findMemoryTypeIndex(
        &context.physicalDevice,
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    if (memoryType == MEMORY_TYPE_INDEX_NOT_FOUND)
        throw std::runtime_error("Vulkan profile gemm needs host-visible memory");
    std::pair<vk::Buffer, vk::DeviceMemory> bufferA = context.createRawBuffer(memoryType, bufferBytes, vk::BufferUsageFlagBits::eStorageBuffer);
    std::pair<vk::Buffer, vk::DeviceMemory> bufferB = context.createRawBuffer(memoryType, bufferBytes, vk::BufferUsageFlagBits::eStorageBuffer);
    std::pair<vk::Buffer, vk::DeviceMemory> bufferC = context.createRawBuffer(memoryType, bufferBytes, vk::BufferUsageFlagBits::eStorageBuffer);
    float *mappedA = (float *)context.device.mapMemory(bufferA.second, 0, bufferBytes);
    float *mappedB = (float *)context.device.mapMemory(bufferB.second, 0, bufferBytes);
    for (size_t i = 0; i < (size_t)n * (size_t)n; ++i) {
        mappedA[i] = 0.01f;
        mappedB[i] = 0.02f;
    }
    context.device.unmapMemory(bufferA.second);
    context.device.unmapMemory(bufferB.second);

    vk::DescriptorPoolSize poolSize(vk::DescriptorType::eStorageBuffer, 3);
    vk::DescriptorPoolCreateInfo poolInfo(vk::DescriptorPoolCreateFlags(), 1, 1, &poolSize);
    vk::DescriptorPool pool = context.device.createDescriptorPool(poolInfo);
    vk::DescriptorSetAllocateInfo allocInfo(pool, 1, &setLayout);
    vk::DescriptorSet descriptorSet = context.device.allocateDescriptorSets(allocInfo).front();
    const vk::DescriptorBufferInfo infos[3] = {
        {bufferA.first, 0, bufferBytes},
        {bufferB.first, 0, bufferBytes},
        {bufferC.first, 0, bufferBytes},
    };
    vk::WriteDescriptorSet write(
        descriptorSet, 0, 0, 3, vk::DescriptorType::eStorageBuffer, nullptr, infos, nullptr);
    context.device.updateDescriptorSets(1, &write, 0, nullptr);

    vk::CommandBufferAllocateInfo commandInfo(context.commandPool, vk::CommandBufferLevel::ePrimary, 1);
    vk::CommandBuffer command = context.device.allocateCommandBuffers(commandInfo).front();
    vk::CommandBufferBeginInfo beginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit);
    const uint32_t pushN = (uint32_t)n;
    const uint32_t groups = (uint32_t)((n + 15) / 16);
    auto record = [&]() {
        command.begin(beginInfo);
        command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
        command.pushConstants(pipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pushN), &pushN);
        command.dispatch(groups, groups, 1);
        command.end();
    };
    record();
    vk::SubmitInfo submit(0, nullptr, nullptr, 1, &command);
    context.queue.submit(submit, nullptr);
    context.queue.waitIdle();
    const auto start = std::chrono::steady_clock::now();
    const int iters = 3;
    for (int i = 0; i < iters; ++i) {
        command.reset();
        record();
        context.queue.submit(submit, nullptr);
        context.queue.waitIdle();
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    context.device.freeMemory(bufferA.second);
    context.device.freeMemory(bufferB.second);
    context.device.freeMemory(bufferC.second);
    context.device.destroyBuffer(bufferA.first);
    context.device.destroyBuffer(bufferB.first);
    context.device.destroyBuffer(bufferC.first);
    context.device.destroyDescriptorPool(pool);
    context.device.destroyPipeline(pipeline);
    context.device.destroyPipelineLayout(pipelineLayout);
    context.device.destroyDescriptorSetLayout(setLayout);
    context.device.destroyShaderModule(shader);
    return ms / (double)iters;
}

double nnVulkanProfileLayerMs(NnUint gpuIndex, unsigned dim, unsigned hiddenDim, unsigned nHeads, unsigned nKvHeads) {
    if (dim == 0u) return 0.0;
    const unsigned hidden = hiddenDim == 0u ? dim : hiddenDim;
    const unsigned heads = nHeads == 0u ? 1u : nHeads;
    const unsigned kvHeads = nKvHeads == 0u ? heads : nKvHeads;
    const unsigned kvDim = (unsigned)(((unsigned long long)dim / heads) * kvHeads);
    const unsigned kv = kvDim == 0u ? dim : kvDim;
    const unsigned long long shapes[4] = {
        (unsigned long long)dim * dim,
        (unsigned long long)kv * dim,
        (unsigned long long)hidden * dim,
        (unsigned long long)dim * hidden
    };
    unsigned long long maxElems = shapes[0];
    for (int i = 1; i < 4; ++i) if (shapes[i] > maxElems) maxElems = shapes[i];
    const unsigned maxVector = std::max(dim, std::max(hidden, kv));

    NnVulkanContext context(gpuIndex);
    const std::vector<char> code = readProfileSpv("profile_gemv.spv");
    vk::ShaderModuleCreateInfo shaderInfo(
        vk::ShaderModuleCreateFlags(),
        code.size(),
        reinterpret_cast<const uint32_t *>(code.data()));
    vk::ShaderModule shader = context.device.createShaderModule(shaderInfo);
    const vk::DescriptorSetLayoutBinding bindings[3] = {
        {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
    };
    vk::DescriptorSetLayoutCreateInfo setInfo(vk::DescriptorSetLayoutCreateFlags(), 3, bindings);
    vk::DescriptorSetLayout setLayout = context.device.createDescriptorSetLayout(setInfo);
    vk::PushConstantRange push(vk::ShaderStageFlagBits::eCompute, 0, sizeof(uint32_t) * 2u);
    vk::PipelineLayoutCreateInfo layoutInfo(vk::PipelineLayoutCreateFlags(), 1, &setLayout, 1, &push);
    vk::PipelineLayout pipelineLayout = context.device.createPipelineLayout(layoutInfo);
    vk::PipelineShaderStageCreateInfo stage(
        vk::PipelineShaderStageCreateFlags(),
        vk::ShaderStageFlagBits::eCompute,
        shader,
        "main");
    vk::ComputePipelineCreateInfo pipelineInfo(vk::PipelineCreateFlags(), stage, pipelineLayout);
    vk::Pipeline pipeline = context.device.createComputePipelines(nullptr, pipelineInfo).value.front();

    uint32_t memoryType = findMemoryTypeIndex(&context.physicalDevice, vk::MemoryPropertyFlagBits::eDeviceLocal);
    if (memoryType == MEMORY_TYPE_INDEX_NOT_FOUND) {
        memoryType = findMemoryTypeIndex(
            &context.physicalDevice,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    }
    if (memoryType == MEMORY_TYPE_INDEX_NOT_FOUND)
        throw std::runtime_error("Vulkan layer profile needs a memory heap");
    const vk::DeviceSize weightBytes = (vk::DeviceSize)maxElems * sizeof(float);
    const vk::DeviceSize vectorBytes = (vk::DeviceSize)maxVector * sizeof(float);
    std::pair<vk::Buffer, vk::DeviceMemory> bufferW = context.createRawBuffer(memoryType, weightBytes, vk::BufferUsageFlagBits::eStorageBuffer);
    std::pair<vk::Buffer, vk::DeviceMemory> bufferX = context.createRawBuffer(memoryType, vectorBytes, vk::BufferUsageFlagBits::eStorageBuffer);
    std::pair<vk::Buffer, vk::DeviceMemory> bufferY = context.createRawBuffer(memoryType, vectorBytes, vk::BufferUsageFlagBits::eStorageBuffer);

    vk::DescriptorPoolSize poolSize(vk::DescriptorType::eStorageBuffer, 3);
    vk::DescriptorPoolCreateInfo poolInfo(vk::DescriptorPoolCreateFlags(), 1, 1, &poolSize);
    vk::DescriptorPool pool = context.device.createDescriptorPool(poolInfo);
    vk::DescriptorSetAllocateInfo allocInfo(pool, 1, &setLayout);
    vk::DescriptorSet descriptorSet = context.device.allocateDescriptorSets(allocInfo).front();
    const vk::DescriptorBufferInfo infos[3] = {
        {bufferW.first, 0, weightBytes},
        {bufferX.first, 0, vectorBytes},
        {bufferY.first, 0, vectorBytes},
    };
    vk::WriteDescriptorSet write(descriptorSet, 0, 0, 3, vk::DescriptorType::eStorageBuffer, nullptr, infos, nullptr);
    context.device.updateDescriptorSets(1, &write, 0, nullptr);

    vk::CommandBufferAllocateInfo commandInfo(context.commandPool, vk::CommandBufferLevel::ePrimary, 1);
    vk::CommandBuffer command = context.device.allocateCommandBuffers(commandInfo).front();
    vk::CommandBufferBeginInfo beginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit);
    struct GemvPush { uint32_t rows; uint32_t cols; };
    auto timeShape = [&](unsigned rows, unsigned cols) -> double {
        GemvPush pushValue;
        pushValue.rows = rows;
        pushValue.cols = cols;
        const uint32_t groups = (rows + 63u) / 64u;
        auto record = [&]() {
            command.begin(beginInfo);
            command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
            command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
            command.pushConstants(pipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pushValue), &pushValue);
            command.dispatch(groups, 1, 1);
            command.end();
        };
        record();
        vk::SubmitInfo submit(0, nullptr, nullptr, 1, &command);
        context.queue.submit(submit, nullptr);
        context.queue.waitIdle();
        const auto start = std::chrono::steady_clock::now();
        const int iters = 3;
        for (int i = 0; i < iters; ++i) {
            command.reset();
            record();
            context.queue.submit(submit, nullptr);
            context.queue.waitIdle();
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return ms / (double)iters;
    };
    const double q = timeShape(dim, dim);
    const double k = timeShape(kv, dim);
    const double up = timeShape(hidden, dim);
    const double down = timeShape(dim, hidden);

    context.device.freeMemory(bufferW.second);
    context.device.freeMemory(bufferX.second);
    context.device.freeMemory(bufferY.second);
    context.device.destroyBuffer(bufferW.first);
    context.device.destroyBuffer(bufferX.first);
    context.device.destroyBuffer(bufferY.first);
    context.device.destroyDescriptorPool(pool);
    context.device.destroyPipeline(pipeline);
    context.device.destroyPipelineLayout(pipelineLayout);
    context.device.destroyDescriptorSetLayout(setLayout);
    context.device.destroyShaderModule(shader);
    return 2.0 * q + 2.0 * k + 2.0 * up + down;
}

std::pair<vk::Buffer, vk::DeviceMemory> NnVulkanContext::createRawBuffer(const uint32_t memoryTypeIndex, const vk::DeviceSize bufferSize, const vk::BufferUsageFlags usageFlags) {
    vk::BufferCreateInfo bufferCreateInfo {
        vk::BufferCreateFlags(),
        bufferSize,
        usageFlags,
        vk::SharingMode::eExclusive,
        1,
        &queueFamilyIndex
    };
    vk::Buffer buffer = device.createBuffer(bufferCreateInfo);

    vk::MemoryRequirements memoryRequirements = device.getBufferMemoryRequirements(buffer);
    vk::MemoryAllocateInfo bufferMemoryAllocateInfo(memoryRequirements.size, memoryTypeIndex);
    vk::DeviceMemory bufferMemory = device.allocateMemory(bufferMemoryAllocateInfo);

    device.bindBufferMemory(buffer, bufferMemory, 0);
    return std::make_pair(buffer, bufferMemory);
}

NnVulkanStagingCopier::NnVulkanStagingCopier(NnVulkanContext *context) :
    context(context)
{
    allocatedSize = 0u;

    memoryTypeIndex = findMemoryTypeIndex(&context->physicalDevice, vk::MemoryPropertyFlagBits::eHostVisible);
    if (memoryTypeIndex == MEMORY_TYPE_INDEX_NOT_FOUND)
        throw std::runtime_error("Cannot find host visible memory type");
}

NnVulkanStagingCopier::~NnVulkanStagingCopier() {
    tryRelease();
}

void NnVulkanStagingCopier::tryRelease() {
    if (allocatedSize > 0u) {
        context->device.unmapMemory(hostMemory);
        context->device.freeMemory(hostMemory);
        context->device.destroyBuffer(hostBuffer);
        allocatedSize = 0u;
    }
}

void NnVulkanStagingCopier::allocate(const NnSize size) {
    if (allocatedSize != size) {
        tryRelease();

        auto b = context->createRawBuffer(memoryTypeIndex, size, vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst);
        hostBuffer = b.first;
        hostMemory = b.second;
        hostPointer = context->device.mapMemory(hostMemory, 0, size);
        allocatedSize = size;
    }
}

void NnVulkanStagingCopier::copy(NnByte *data, const NnSize size, const NnVulkanStagingCopierDirection direction) {
    assert(size == allocatedSize);

    const bool ioProfile = edgevisorIoProbeEnabled();
    const std::uint64_t startUs = ioProfile ? edgevisorIoProbeNowUs() : 0u;
    switch (direction) {
    case COPY_TO_DEVICE:
        std::memcpy(hostPointer, data, size);
        if (ioProfile) edgevisorIoProbeRecordHostMemcpy(EDGEVISOR_IO_PROBE_H2D, edgevisorIoProbeNowUs() - startUs, (std::uint64_t)size);
        break;
    case COPY_FROM_DEVICE:
        std::memcpy(data, hostPointer, size);
        if (ioProfile) edgevisorIoProbeRecordHostMemcpy(EDGEVISOR_IO_PROBE_D2H, edgevisorIoProbeNowUs() - startUs, (std::uint64_t)size);
        break;
    }
}

void NnVulkanStagingCopier::addCopyCommand(vk::CommandBuffer& commandBuffer, vk::Buffer& target, const NnSize offset, const NnSize size, const NnVulkanStagingCopierDirection direction) {
    assert(size == allocatedSize);

    VkBufferCopy copyRegion;
    copyRegion.size = size;
    switch (direction) {
    case COPY_TO_DEVICE:
        copyRegion.srcOffset = 0u;
        copyRegion.dstOffset = offset;
        vkCmdCopyBuffer(commandBuffer, hostBuffer, target, 1, &copyRegion);
        break;
    case COPY_FROM_DEVICE:
        copyRegion.srcOffset = offset;
        copyRegion.dstOffset = 0u;
        vkCmdCopyBuffer(commandBuffer, target, hostBuffer, 1, &copyRegion);
        break;
    }
}

void NnVulkanStagingCopier::executeCopyCommand(vk::Buffer& target, const NnSize offset, const NnSize size, const NnVulkanStagingCopierDirection direction) {
    const bool ioProfile = edgevisorIoProbeEnabled();
    const std::uint64_t startUs = ioProfile ? edgevisorIoProbeNowUs() : 0u;
    vk::CommandBufferAllocateInfo allocInfo(context->commandPool, vk::CommandBufferLevel::ePrimary, 1);
    const std::vector<vk::CommandBuffer> cmdBuffers = context->device.allocateCommandBuffers(allocInfo);
    vk::CommandBuffer commandBuffer = cmdBuffers.front();
    commandBuffer.begin({ vk::CommandBufferUsageFlags{ vk::CommandBufferUsageFlagBits::eOneTimeSubmit } });
    addCopyCommand(commandBuffer, target, offset, size, direction);
    commandBuffer.end();

    vk::Fence fence = context->device.createFence(vk::FenceCreateInfo());
    vk::SubmitInfo submitInfo(0, nullptr, nullptr, 1, &commandBuffer);
    context->queue.submit({ submitInfo }, fence);
    assert(context->device.waitForFences({ fence }, true, uint64_t(-1)) == vk::Result::eSuccess);

    context->device.destroyFence(fence);
    context->device.freeCommandBuffers(context->commandPool, 1, &commandBuffer);
    if (ioProfile) {
        edgevisorIoProbeRecordVulkanCopyCommand(
            direction == COPY_TO_DEVICE ? EDGEVISOR_IO_PROBE_H2D : EDGEVISOR_IO_PROBE_D2H,
            edgevisorIoProbeNowUs() - startUs,
            (std::uint64_t)size);
    }
}

NnVulkanBuffer::NnVulkanBuffer(NnVulkanContext *context, NnVulkanStagingCopier *copier, const char *name, const NnSize bufferSize, const bool isSliceable, vk::BufferUsageFlags usageFlags, bool fastAccess) :
    context(context),
    copier(copier),
    name(name),
    bufferSize(bufferSize),
    isSliceable(isSliceable),
    usageFlags(usageFlags)
{
    this->hostPointer = nullptr;

    isHostVisible = false;

    VULKAN_TRACE("Creating buffer of size %zu (fastAccess=%d)", bufferSize, fastAccess);

    uint32_t memoryTypeIndex = MEMORY_TYPE_INDEX_NOT_FOUND;
    if (fastAccess) {
        memoryTypeIndex = findMemoryTypeIndex(
            &context->physicalDevice,
            vk::MemoryPropertyFlagBits::eHostVisible |
            vk::MemoryPropertyFlagBits::eHostCoherent |
            vk::MemoryPropertyFlagBits::eHostCached
        );
        if (memoryTypeIndex == MEMORY_TYPE_INDEX_NOT_FOUND)
            memoryTypeIndex = findMemoryTypeIndex(
                &context->physicalDevice,
                vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent
            );
        if (memoryTypeIndex != MEMORY_TYPE_INDEX_NOT_FOUND)
            isHostVisible = true;
    }
    if (!isHostVisible) {
        memoryTypeIndex = findMemoryTypeIndex(
            &context->physicalDevice,
            vk::MemoryPropertyFlagBits::eDeviceLocal
        );
        if (memoryTypeIndex == MEMORY_TYPE_INDEX_NOT_FOUND)
            throw std::runtime_error("Cannot find host visible memory type");
    }

    auto b = context->createRawBuffer(memoryTypeIndex, bufferSize, usageFlags | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst);
    deviceBuffer = b.first;
    deviceMemory = b.second;
    if (isHostVisible)
        hostPointer = (NnByte *)context->device.mapMemory(deviceMemory, 0, bufferSize);
    VULKAN_TRACE("Created buffer of size %zu (fastAccess=%d)", bufferSize, fastAccess);
}

NnVulkanBuffer::~NnVulkanBuffer() {
    if (hostPointer != nullptr)
        context->device.unmapMemory(deviceMemory);
    context->device.freeMemory(deviceMemory);
    context->device.destroyBuffer(deviceBuffer);
    VULKAN_TRACE("Destroyed buffer of size %zu", bufferSize);
}

void NnVulkanBuffer::write(const NnByte *data) {
    write(data, 0u, bufferSize);
}

void NnVulkanBuffer::write(const NnByte *data, const NnSize offset, const NnSize size) {
    assert(offset + size <= bufferSize);

    if (isHostVisible && hostPointer != nullptr) {
        const bool ioProfile = edgevisorIoProbeEnabled();
        const std::uint64_t memcpyStartUs = ioProfile ? edgevisorIoProbeNowUs() : 0u;
        std::memcpy(&hostPointer[offset], data, size);
        if (ioProfile) edgevisorIoProbeRecordHostMemcpy(EDGEVISOR_IO_PROBE_H2D, edgevisorIoProbeNowUs() - memcpyStartUs, (std::uint64_t)size);
        const std::uint64_t flushStartUs = ioProfile ? edgevisorIoProbeNowUs() : 0u;
        context->device.flushMappedMemoryRanges({ { deviceMemory, offset, (vk::DeviceSize)size } });
        if (ioProfile) edgevisorIoProbeRecordVulkanFlush(edgevisorIoProbeNowUs() - flushStartUs, (std::uint64_t)size);
        VULKAN_TRACE("Wrote %zu bytes to host visible buffer", size);
    } else {
        copier->allocate(size);
        copier->copy((NnByte *)data, size, COPY_TO_DEVICE);
        copier->executeCopyCommand(deviceBuffer, offset, size, COPY_TO_DEVICE);
        VULKAN_TRACE("Wrote %zu bytes to buffer", size);
    }
}

void NnVulkanBuffer::read(NnByte *data) {
    read(data, 0u, bufferSize);
}

void NnVulkanBuffer::read(NnByte *data, const NnSize offset, const NnSize size) {
    assert(offset + size <= bufferSize);

    if (isHostVisible && hostPointer != nullptr) {
        const bool ioProfile = edgevisorIoProbeEnabled();
        const std::uint64_t invalidateStartUs = ioProfile ? edgevisorIoProbeNowUs() : 0u;
        context->device.invalidateMappedMemoryRanges({ {deviceMemory, offset, (vk::DeviceSize)size} });
        if (ioProfile) edgevisorIoProbeRecordVulkanInvalidate(edgevisorIoProbeNowUs() - invalidateStartUs, (std::uint64_t)size);
        const std::uint64_t memcpyStartUs = ioProfile ? edgevisorIoProbeNowUs() : 0u;
        std::memcpy(data, &hostPointer[offset], size);
        if (ioProfile) edgevisorIoProbeRecordHostMemcpy(EDGEVISOR_IO_PROBE_D2H, edgevisorIoProbeNowUs() - memcpyStartUs, (std::uint64_t)size);

        VULKAN_TRACE("Read %zu bytes from host visible buffer", size);
    } else {
        copier->allocate(size);
        copier->executeCopyCommand(deviceBuffer, offset, size, COPY_FROM_DEVICE);
        copier->copy(data, size, COPY_FROM_DEVICE);

        VULKAN_TRACE("Read %zu bytes from buffer", size);
    }
}

NnSize NnVulkanBuffer::calcSliceSize(const NnSize nominator, const NnSize denominator) {
    if (!isSliceable)
        return bufferSize;

    assert(bufferSize % denominator == 0);

    NnSize size = (bufferSize / denominator) * nominator;
    if (context->nonCoherentAtomSize != 0) {
        // TODO: this alignment is not needed for coherent memory
        size += context->nonCoherentAtomSize - (size % context->nonCoherentAtomSize);
        size = std::min(size, bufferSize);
    }
    return size;
}

NnVulkanBufferFactory::NnVulkanBufferFactory(NnVulkanContext *context, NnVulkanStagingCopier *copier) :
    context(context),
    copier(copier)
{}

std::unique_ptr<NnVulkanBuffer> NnVulkanBufferFactory::create(const char *name, const NnSize bufferSize, const bool isSliceable, vk::BufferUsageFlags usageFlags, bool fastAccess) {
    return std::unique_ptr<NnVulkanBuffer>(new NnVulkanBuffer(context, copier, name, bufferSize, isSliceable, usageFlags, fastAccess));
}

static void collectOpConfigs(std::vector<NnByte *> &out, NnNodeConfig *nodeConfig, NnOpCode opCode) {
    if (nodeConfig == nullptr) return;
    for (NnUint i = 0; i < nodeConfig->nSegments; i++) {
        NnSegmentConfig *segmentConfig = &nodeConfig->segments[i];
        for (NnUint j = 0; j < segmentConfig->nOps; j++) {
            if (segmentConfig->ops[j].code == opCode)
                out.push_back(segmentConfig->ops[j].config);
        }
    }
}


static bool isVulkanControlOp(NnOpCode code) {
    return code == OP_PLAN_BARRIER || code == OP_PLAN_APPLY;
}

static const NnStageConfig *findStageForNodeVulkan(const NnUnevenPartitionPlan *plan, NnUint nodeIndex) {
    if (plan == nullptr || plan->stages == nullptr) return nullptr;
    for (NnUint s = 0; s < plan->nStages; ++s) {
        const NnStageConfig *st = &plan->stages[s];
        for (NnUint i = 0; i < st->nNodes; ++i) {
            if (st->nodeIndices[i] == nodeIndex) return st;
        }
    }
    return nullptr;
}

static bool hasHeadDeltaForStageVulkan(const std::vector<int> &deltaHeadOrKv, const NnStageConfig *stage) {
    if (stage == nullptr) return false;
    for (NnUint i = 0; i < stage->nNodes; ++i) {
        const NnUint n = stage->nodeIndices[i];
        if (n < deltaHeadOrKv.size() && deltaHeadOrKv[n] != 0) return true;
    }
    return false;
}

static bool validateKvShadowCoverageVulkan(
    const NnUnevenPartitionPlan *plan,
    const NnStageConfig *stage,
    const std::vector<int> &deltaHeadOrKv,
    char *reason,
    size_t reasonSize
) {
    auto setReason = [&](const char *value) {
        if (reason != nullptr && reasonSize != 0u) {
            std::snprintf(reason, reasonSize, "%s", value != nullptr ? value : "kv_shadow_invalid");
        }
    };
    if (!getEnableStageFullWeights()) {
        setReason("kv_shadow_requires_stage_full_weights");
        return false;
    }
    if (!getEnableKvRedundancyDuringMigration()) {
        setReason("kv_shadow_redundancy_disabled");
        return false;
    }
    if (plan == nullptr || stage == nullptr ||
        plan->kvHeadSplit.starts == nullptr || plan->kvHeadSplit.lengths == nullptr ||
        plan->kvHeadComputeSplit.starts == nullptr || plan->kvHeadComputeSplit.lengths == nullptr) {
        setReason("kv_shadow_split_missing");
        return false;
    }

    NnUint newStart = 0u;
    for (NnUint i = 0; i < stage->nNodes; ++i) {
        const NnUint n = stage->nodeIndices[i];
        if (n >= deltaHeadOrKv.size()) {
            setReason("kv_shadow_delta_missing");
            return false;
        }
        const int newLenSigned = (int)plan->kvHeadSplit.lengths[n] + deltaHeadOrKv[n];
        if (newLenSigned < 0) {
            setReason("kv_shadow_underflow");
            return false;
        }

        const NnUint newLen = (NnUint)newLenSigned;
        const NnUint newEnd = newStart + newLen;
        const NnUint shadowStart = plan->kvHeadComputeSplit.starts[n];
        const NnUint shadowEnd = shadowStart + plan->kvHeadComputeSplit.lengths[n];
        if (newStart < shadowStart || newEnd > shadowEnd) {
            setReason("kv_shadow_coverage_miss");
            return false;
        }
        newStart = newEnd;
    }
    setReason("");
    return true;
}

static bool handleVulkanPlanBarrier(
    NnVulkanDevice *device,
    NnNetExecution *netExecution,
    NnSegmentConfig *segmentConfig,
    NnUint opIndex,
    NnUint batchSize
) {
    if (device == nullptr || netExecution == nullptr || segmentConfig == nullptr) return true;
    NnOpConfig *op = &segmentConfig->ops[opIndex];
    if (op->input.source != SRC_PIPE || op->output.source != SRC_PIPE) return true;

    const float *posPipe = (const float *)netExecution->pipes[op->input.pointerIndex];
    float *planPipe = (float *)netExecution->pipes[op->output.pointerIndex];
    const NnUint layerIndex = op->index;
    const NnUint pos = (posPipe != nullptr && posPipe[0] >= 0.0f) ? (NnUint)posPipe[0] : 0u;

    const NnUnevenPartitionPlan *planConst = device->getPartitionPlan();
    const NnUint myNode = device->getNodeIndex();
    const NnStageConfig *myStage = (planConst != nullptr && planConst->nStages > 0u)
        ? findStageForNodeVulkan(planConst, myNode)
        : nullptr;

    const PlanCommandSnapshot snap = planCommandCache().load();
    const PlanCommand &pc = snap.cmd;
    const bool hasPlanPayload =
        (pc.cmdKind == PLAN_CMD_KIND_HEAD ||
         pc.cmdKind == PLAN_CMD_KIND_FFN ||
         pc.cmdKind == PLAN_CMD_KIND_BOTH ||
         (pc.version == EDGEVISOR_PLAN_CMD_VERSION_V2 && pc.nMoves != 0u));
    const bool hasCmd =
        (pc.magic == EDGEVISOR_PLAN_CMD_MAGIC) &&
        (pc.version == EDGEVISOR_PLAN_CMD_VERSION_V1 || pc.version == EDGEVISOR_PLAN_CMD_VERSION_V2) &&
        (pc.mode == PLAN_CMD_MODE_EXACT || pc.mode == PLAN_CMD_MODE_NEXT_BARRIER) &&
        hasPlanPayload;

    const bool stageOk = (pc.stageIndex == 0xFFFFFFFFu) || (myStage != nullptr && myStage->stageIndex == pc.stageIndex);
    const bool isStageRoot = stageOk && (myStage != nullptr) && (myStage->rootNodeIndex == myNode);
    const unsigned int curEpoch = device->getPlanEpoch();
    unsigned int emitEpoch = curEpoch;
    unsigned int cmd = 0u;
    unsigned int headMove = 0u;
    unsigned int ffnMove = 0u;
    unsigned int fromNode = 0u;
    unsigned int toNode = 0u;

    bool trigger = false;
    if (hasCmd && isStageRoot) {
        const unsigned int lastEmitted = device->getLastPlanCmdSeqEmitted();
        if (!(pc.seq != 0u && pc.seq <= lastEmitted)) {
            if (pc.mode == PLAN_CMD_MODE_EXACT) {
                const bool exactMatch = (layerIndex == pc.triggerLayer) && (pos == pc.triggerPos);
                const bool missedExact =
                    (pc.triggerPos != 0xFFFFFFFFu) &&
                    (pc.triggerLayer != 0xFFFFFFFFu) &&
                    ((pos > pc.triggerPos) || (pos == pc.triggerPos && layerIndex > pc.triggerLayer));
                trigger = exactMatch || missedExact;
                if (missedExact && !exactMatch) {
                    printf("🧭 [plan][emit][gpu] node=%u stage=%u layer=%u pos=%u late-trigger for exact target layer=%u pos=%u\n",
                        (unsigned)myNode,
                        (unsigned)(myStage != nullptr ? myStage->stageIndex : 0u),
                        (unsigned)layerIndex,
                        (unsigned)pos,
                        (unsigned)pc.triggerLayer,
                        (unsigned)pc.triggerPos);
                    std::fflush(stdout);
                }
            } else {
                trigger = true;
            }
        }
    }

    if (trigger) {
        emitEpoch = curEpoch + 1u;
        if (pc.version == EDGEVISOR_PLAN_CMD_VERSION_V2 && pc.nMoves == 1u) {
            const PlanMove &m = pc.moves[0];
            cmd = m.cmdKind;
            headMove = m.headMove;
            ffnMove = m.ffnMove;
            fromNode = m.fromNodeIndex;
            toNode = m.toNodeIndex;
            printf("🧭 [plan][emit][gpu] node=%u stage=%u layer=%u pos=%u epoch=%u kind=single-move headMove=%u ffnMove=%u from=%u to=%u seq=%u\n",
                (unsigned)myNode,
                (unsigned)(myStage != nullptr ? myStage->stageIndex : 0u),
                (unsigned)layerIndex,
                (unsigned)pos,
                (unsigned)emitEpoch,
                (unsigned)headMove,
                (unsigned)ffnMove,
                (unsigned)fromNode,
                (unsigned)toNode,
                (unsigned)pc.seq);
        } else if (pc.version == EDGEVISOR_PLAN_CMD_VERSION_V2 && pc.nMoves != 0u) {
            cmd = 4u;
            fromNode = pc.seq;
            printf("🧭 [plan][emit][gpu] node=%u stage=%u layer=%u pos=%u epoch=%u kind=cmdlist seq=%u moves=%u\n",
                (unsigned)myNode,
                (unsigned)(myStage != nullptr ? myStage->stageIndex : 0u),
                (unsigned)layerIndex,
                (unsigned)pos,
                (unsigned)emitEpoch,
                (unsigned)pc.seq,
                (unsigned)pc.nMoves);
        } else {
            cmd = pc.cmdKind;
            headMove = pc.nHeadsToMove;
            ffnMove = pc.nFfnToMove;
            fromNode = pc.fromNodeIndex;
            toNode = pc.toNodeIndex;
            printf("🧭 [plan][emit][gpu] node=%u stage=%u layer=%u pos=%u epoch=%u kind=%u headMove=%u ffnMove=%u from=%u to=%u\n",
                (unsigned)myNode,
                (unsigned)(myStage != nullptr ? myStage->stageIndex : 0u),
                (unsigned)layerIndex,
                (unsigned)pos,
                (unsigned)emitEpoch,
                (unsigned)cmd,
                (unsigned)headMove,
                (unsigned)ffnMove,
                (unsigned)fromNode,
                (unsigned)toNode);
        }
        device->setLastPlanCmdSeqEmitted(pc.seq);
        std::fflush(stdout);
    }

    for (NnUint b = 0; b < batchSize; ++b) {
        float *out = planPipe + b * 8u;
        out[0] = (float)emitEpoch;
        out[1] = (float)cmd;
        out[2] = (float)fromNode;
        out[3] = (float)toNode;
        out[4] = (float)headMove;
        out[5] = (float)layerIndex;
        out[6] = (float)pos;
        out[7] = (float)ffnMove;
    }
    return true;
}

static bool handleVulkanPlanApply(
    NnVulkanDevice *device,
    NnNetExecution *netExecution,
    NnSegmentConfig *segmentConfig,
    NnUint opIndex
) {
    if (device == nullptr || netExecution == nullptr || segmentConfig == nullptr) return true;
    NnOpConfig *op = &segmentConfig->ops[opIndex];
    if (op->input.source != SRC_PIPE) return true;

    const float *in0 = (const float *)netExecution->pipes[op->input.pointerIndex];
    if (in0 == nullptr) return true;
    const unsigned int curEpoch = device->getPlanEpoch();
    const unsigned int msgEpoch = (in0[0] >= 0.0f) ? (unsigned int)in0[0] : 0u;
    const unsigned int cmd = (in0[1] >= 0.0f) ? (unsigned int)in0[1] : 0u;
    const unsigned int fromNode = (in0[2] >= 0.0f) ? (unsigned int)in0[2] : 0u;
    const unsigned int toNode = (in0[3] >= 0.0f) ? (unsigned int)in0[3] : 0u;
    const unsigned int headMove = (in0[4] >= 0.0f) ? (unsigned int)in0[4] : 0u;
    const unsigned int layerIndex = (in0[5] >= 0.0f) ? (unsigned int)in0[5] : 0u;
    const unsigned int pos = (in0[6] >= 0.0f) ? (unsigned int)in0[6] : 0u;
    const unsigned int ffnMove = (in0[7] >= 0.0f) ? (unsigned int)in0[7] : 0u;

    if (!(cmd == 1u || cmd == 2u || cmd == 3u || cmd == 4u) || msgEpoch <= curEpoch) return true;

    auto *plan = const_cast<NnUnevenPartitionPlan *>(device->getPartitionPlan());
    if (plan == nullptr || plan->nStages == 0u) return true;
    const auto *cfg = (const NnPlanApplyOpCodeConfig *)op->config;
    const NnUint onlyStage = cfg != nullptr ? cfg->onlyStageIndex : 0u;
    if (onlyStage >= plan->nStages) return true;
    const NnUint myNode = device->getNodeIndex();
    const NnStageConfig *myStage = findStageForNodeVulkan(plan, myNode);
    if (myStage == nullptr || myStage->stageIndex != onlyStage) return true;
    const NnStageConfig *st = &plan->stages[onlyStage];

    auto inStage = [&](NnUint node) -> bool {
        for (NnUint i = 0; i < st->nNodes; ++i) if (st->nodeIndices[i] == node) return true;
        return false;
    };
    auto stageRank = [&](NnUint node) -> int {
        for (NnUint i = 0; i < st->nNodes; ++i) if (st->nodeIndices[i] == node) return (int)i;
        return -1;
    };
    auto adjacent = [&](NnUint a, NnUint b) -> bool {
        const int ra = stageRank(a), rb = stageRank(b);
        if (ra < 0 || rb < 0) return false;
        const int d = (ra >= rb) ? (ra - rb) : (rb - ra);
        return d == 1;
    };
    auto recomputeStarts = [&](NnDimSplit &split) {
        NnUint run = 0u;
        for (NnUint i = 0; i < st->nNodes; ++i) {
            const NnUint n = st->nodeIndices[i];
            split.starts[n] = run;
            run += split.lengths[n];
        }
    };

    NnUint stageQHeadsTotal = 0u, stageKvHeadsTotal = 0u;
    if (plan->kvHeadSplit.lengths != nullptr && plan->headSplit.lengths != nullptr) {
        for (NnUint i = 0; i < st->nNodes; ++i) {
            const NnUint n = st->nodeIndices[i];
            stageQHeadsTotal += plan->headSplit.lengths[n];
            stageKvHeadsTotal += plan->kvHeadSplit.lengths[n];
        }
    }
    NnUint gqaGroupSize = 1u;
    if (stageKvHeadsTotal != 0u && stageQHeadsTotal != 0u && (stageQHeadsTotal % stageKvHeadsTotal) == 0u) {
        gqaGroupSize = stageQHeadsTotal / stageKvHeadsTotal;
        if (gqaGroupSize == 0u) gqaGroupSize = 1u;
    }

    std::vector<int> deltaHeadOrKv(plan->nNodes, 0);
    std::vector<int> deltaFfn(plan->nNodes, 0);
    bool reject = false;

    auto addMove = [&](NnUint f, NnUint t, NnUint h, NnUint ffn) {
        if (!inStage(f) || !inStage(t) || f == t || !adjacent(f, t)) { reject = true; return; }
        if (h != 0u) {
            if (gqaGroupSize > 1u) {
                const bool kvRedundancyEnabled = getEnableKvRedundancyDuringMigration();
                const bool allowNoShadowHeadMigration = getAllowNoShadowHeadMigration();
                if (!kvRedundancyEnabled && !allowNoShadowHeadMigration) { reject = true; return; }
                if (kvRedundancyEnabled && !allowNoShadowHeadMigration && h > NN_KV_REDUNDANCY_PAD_HEADS) { reject = true; return; }
            }
            deltaHeadOrKv[f] -= (int)h;
            deltaHeadOrKv[t] += (int)h;
        }
        if (ffn != 0u) {
            deltaFfn[f] -= (int)ffn;
            deltaFfn[t] += (int)ffn;
        }
    };

    if (cmd == 4u) {
        const unsigned int wantSeq = fromNode;
        const PlanCommandSnapshot snap2 = planCommandCache().load();
        const PlanCommand &pc2 = snap2.cmd;
        if (!isValidPlanCommandHeader(pc2) || pc2.seq != wantSeq || !planCommandHasMoveList(pc2)) {
            printf("🧭 [plan][apply][gpu] node=%u stage=%u epoch=%u layer=%u pos=%u cmdlist missing/mismatch\n",
                (unsigned)myNode, (unsigned)onlyStage, (unsigned)msgEpoch, (unsigned)layerIndex, (unsigned)pos);
            std::fflush(stdout);
            logVulkanPlanApplyAblationEvent(onlyStage, fromNode, toNode, layerIndex, pos, cmd, false, "cmdlist_missing_or_mismatch");
            return true;
        }
        const uint32_t maxMovesAllowed = std::min<uint32_t>(EDGEVISOR_PLAN_CMD_MAX_MOVES, (uint32_t)(2u * st->nNodes));
        if (pc2.nMoves > maxMovesAllowed) {
            printf("🧭 [plan][apply][gpu] node=%u stage=%u epoch=%u reject: nMoves=%u > maxAllowed=%u\n",
                (unsigned)myNode, (unsigned)onlyStage, (unsigned)msgEpoch, (unsigned)pc2.nMoves, (unsigned)maxMovesAllowed);
            std::fflush(stdout);
            logVulkanPlanApplyAblationEvent(onlyStage, fromNode, toNode, layerIndex, pos, cmd, false, "too_many_moves");
            return true;
        }
        for (uint32_t i = 0; i < pc2.nMoves; ++i) {
            addMove(pc2.moves[i].fromNodeIndex, pc2.moves[i].toNodeIndex, pc2.moves[i].headMove, pc2.moves[i].ffnMove);
            if (reject) break;
        }
    } else {
        addMove(fromNode, toNode, (cmd == 1u || cmd == 3u) ? headMove : 0u, (cmd == 2u || cmd == 3u) ? ffnMove : 0u);
    }

    if (reject) {
        printf("🧭 [plan][apply][gpu] node=%u stage=%u epoch=%u layer=%u pos=%u reject: bad move\n",
            (unsigned)myNode, (unsigned)onlyStage, (unsigned)msgEpoch, (unsigned)layerIndex, (unsigned)pos);
        std::fflush(stdout);
        logVulkanPlanApplyAblationEvent(onlyStage, fromNode, toNode, layerIndex, pos, cmd, false, "bad_move");
        return true;
    }

    if (gqaGroupSize > 1u &&
        getEnableKvRedundancyDuringMigration() &&
        !getAllowNoShadowHeadMigration() &&
        hasHeadDeltaForStageVulkan(deltaHeadOrKv, st)) {
        char reason[96] = {0};
        if (!validateKvShadowCoverageVulkan(plan, st, deltaHeadOrKv, reason, sizeof(reason))) {
            printf("🧭 [plan][apply][gpu] node=%u stage=%u epoch=%u layer=%u pos=%u reject: %s\n",
                (unsigned)myNode,
                (unsigned)onlyStage,
                (unsigned)msgEpoch,
                (unsigned)layerIndex,
                (unsigned)pos,
                reason);
            std::fflush(stdout);
            logVulkanPlanApplyAblationEvent(onlyStage, fromNode, toNode, layerIndex, pos, cmd, false, reason);
            return true;
        }
    }

    bool changed = false;
    if (gqaGroupSize > 1u && plan->kvHeadSplit.starts && plan->kvHeadSplit.lengths) {
        for (NnUint i = 0; i < st->nNodes; ++i) {
            const NnUint n = st->nodeIndices[i];
            const int newLen = (int)plan->kvHeadSplit.lengths[n] + deltaHeadOrKv[n];
            if (newLen < 0) reject = true;
        }
        if (!reject) {
            for (NnUint i = 0; i < st->nNodes; ++i) {
                const NnUint n = st->nodeIndices[i];
                if (deltaHeadOrKv[n] != 0) {
                    plan->kvHeadSplit.lengths[n] = (NnUint)((int)plan->kvHeadSplit.lengths[n] + deltaHeadOrKv[n]);
                    changed = true;
                }
            }
            if (changed) {
                recomputeStarts(plan->kvHeadSplit);
                for (NnUint i = 0; i < st->nNodes; ++i) {
                    const NnUint n = st->nodeIndices[i];
                    plan->headSplit.starts[n] = plan->kvHeadSplit.starts[n] * gqaGroupSize;
                    plan->headSplit.lengths[n] = plan->kvHeadSplit.lengths[n] * gqaGroupSize;
                }
            }
        }
    } else if (plan->headSplit.starts && plan->headSplit.lengths) {
        for (NnUint i = 0; i < st->nNodes; ++i) {
            const NnUint n = st->nodeIndices[i];
            const int newLen = (int)plan->headSplit.lengths[n] + deltaHeadOrKv[n];
            if (newLen < 0) reject = true;
        }
        if (!reject) {
            for (NnUint i = 0; i < st->nNodes; ++i) {
                const NnUint n = st->nodeIndices[i];
                if (deltaHeadOrKv[n] != 0) {
                    plan->headSplit.lengths[n] = (NnUint)((int)plan->headSplit.lengths[n] + deltaHeadOrKv[n]);
                    changed = true;
                }
            }
            if (changed) recomputeStarts(plan->headSplit);
        }
    }

    bool ffnChanged = false;
    if (!reject && plan->ffnSplit.starts && plan->ffnSplit.lengths) {
        for (NnUint i = 0; i < st->nNodes; ++i) {
            const NnUint n = st->nodeIndices[i];
            const int newLen = (int)plan->ffnSplit.lengths[n] + deltaFfn[n];
            if (newLen < 0) reject = true;
        }
        if (!reject) {
            for (NnUint i = 0; i < st->nNodes; ++i) {
                const NnUint n = st->nodeIndices[i];
                if (deltaFfn[n] != 0) {
                    plan->ffnSplit.lengths[n] = (NnUint)((int)plan->ffnSplit.lengths[n] + deltaFfn[n]);
                    ffnChanged = true;
                }
            }
            if (ffnChanged) {
                recomputeStarts(plan->ffnSplit);
                changed = true;
            }
        }
    }

    if (reject) {
        printf("🧭 [plan][apply][gpu] node=%u stage=%u epoch=%u layer=%u pos=%u reject: split underflow\n",
            (unsigned)myNode, (unsigned)onlyStage, (unsigned)msgEpoch, (unsigned)layerIndex, (unsigned)pos);
        std::fflush(stdout);
        logVulkanPlanApplyAblationEvent(onlyStage, fromNode, toNode, layerIndex, pos, cmd, false, "split_underflow");
        return true;
    }

    if (changed) {
        printf("🧭 [plan][apply][gpu] node=%u stage=%u epoch=%u layer=%u pos=%u cmd=%u kvHeads=%u qHeads=%u ffnDim=%u\n",
            (unsigned)myNode,
            (unsigned)onlyStage,
            (unsigned)msgEpoch,
            (unsigned)layerIndex,
            (unsigned)pos,
            (unsigned)cmd,
            (unsigned)(plan->kvHeadSplit.lengths ? plan->kvHeadSplit.lengths[myNode] : 0u),
            (unsigned)(plan->headSplit.lengths ? plan->headSplit.lengths[myNode] : 0u),
            (unsigned)(plan->ffnSplit.lengths ? plan->ffnSplit.lengths[myNode] : 0u));
        std::fflush(stdout);
        logVulkanPlanApplyAblationEvent(onlyStage, fromNode, toNode, layerIndex, pos, cmd, true, "");
        device->setPlanEpoch(msgEpoch);
    }
    return true;
}

static constexpr NnSize VULKAN_KV_CONVERT_ZERO_CHUNK = 65536u;

static void writeZeroRangeVulkan(NnVulkanBuffer *buffer, const NnSize offset, const NnSize size) {
    std::vector<NnByte> zeros((size_t)std::min<NnSize>(size, VULKAN_KV_CONVERT_ZERO_CHUNK), 0);
    NnSize done = 0u;
    while (done < size) {
        const NnSize step = std::min<NnSize>(size - done, (NnSize)zeros.size());
        buffer->write(zeros.data(), offset + done, step);
        done += step;
    }
}

NnVulkanDeviceData::NnVulkanDeviceData(NnVulkanBufferFactory *bufferFactory, NnNetConfig *netConfig, NnNodeConfig *nodeConfig) :
    netConfig(netConfig),
    nodeConfig(nodeConfig),
    pipes(netConfig->nPipes),
    buffers(nodeConfig->nBuffers),
    internalBuffers()
{
    for (NnUint i = 0; i < netConfig->nPipes; i++) {
        const NnPipeConfig *config = &netConfig->pipes[i];
        const bool isSliceable = config->size.z == 1u;
        pipes[i] = bufferFactory->create(config->name, config->size.nBytes, isSliceable, vk::BufferUsageFlagBits::eStorageBuffer, true);
    }
    for (NnUint i = 0; i < nodeConfig->nBuffers; i++) {
        const NnBufferConfig *config = &nodeConfig->buffers[i];
        const bool isSliceable = config->size.z == 1u;
        buffers[i] = bufferFactory->create(config->name, config->size.nBytes, isSliceable, vk::BufferUsageFlagBits::eStorageBuffer, false);
        // A quantized K cache keeps its seal cursor and its FP32 residual ring in
        // the buffer itself, and device-local memory arrives undefined. Start it
        // zeroed so an unsealed slot reads as "no tokens sealed yet".
        if (isKvQuantFloatType(config->size.floatType))
            writeZeroRangeVulkan(buffers[i].get(), 0u, config->size.nBytes);
    }

    std::vector<NnByte *> ropeOpConfigs;
    collectOpConfigs(ropeOpConfigs, nodeConfig, OP_ROPE);
    std::vector<NnUint> initializedRopeBuffers;
    for (NnByte *rawConfig : ropeOpConfigs) {
        NnRopeOpConfig *ropeLlamaOpConfig = (NnRopeOpConfig *)rawConfig;
        if (ropeLlamaOpConfig == nullptr) continue;
        const NnUint bufferIndex = ropeLlamaOpConfig->ropeCacheBufferIndex;
        if (std::find(initializedRopeBuffers.begin(), initializedRopeBuffers.end(), bufferIndex) != initializedRopeBuffers.end())
            continue;
        assert(bufferIndex < nodeConfig->nBuffers);
        NnVulkanBuffer *buffer = buffers[bufferIndex].get();
        std::vector<NnByte> ropeCache(ropeLlamaOpConfig->slice.cacheSize.nBytes);
        fullfillRopeCache(ropeLlamaOpConfig, (float *)ropeCache.data());
        buffer->write(ropeCache.data());
        initializedRopeBuffers.push_back(bufferIndex);
    }
}

NnVulkanDeviceData::~NnVulkanDeviceData() {
    pipes.clear();
    buffers.clear();
    internalBuffers.clear();
    retiredBuffers.clear();
    VULKAN_TRACE("Destroyed device data");
}

// Drops buffer objects replaced by an earlier convertKvBufferPair(). The caller
// must have made the device idle first: destruction is only ordered against
// queue work, not against descriptor sets, and every segment rebuilds its
// descriptors in refreshPointers() before the next dispatch.
void NnVulkanDeviceData::reclaimRetiredBuffers() {
    retiredBuffers.clear();
}

NnSize3D NnVulkanDeviceData::resolveBufferSize(NnPointerConfig *config) {
    if (config->source == SRC_BUFFER)
        return nodeConfig->buffers[config->pointerIndex].size;
    if (config->source == SRC_PIPE)
        return netConfig->pipes[config->pointerIndex].size;
    throw std::invalid_argument("Unsupported pointer config");
}

NnVulkanBuffer *NnVulkanDeviceData::resolvePointerVulkanBuffer(NnPointerConfig *config) {
    if (config->source == SRC_BUFFER)
        return resolveBufferByIndex(config->pointerIndex);
    if (config->source == SRC_PIPE)
        return resolvePipeByIndex(config->pointerIndex);
    throw std::invalid_argument("Unsupported pointer config");
}

NnUint NnVulkanDeviceData::resolveBufferBatchOffset(NnPointerConfig *config, NnUint batchIndex, NnUint zIndex) {
    assert(batchIndex < netConfig->nBatches);
    const NnPointerLayout layout = resolvePointerLayout(
        netConfig, nodeConfig, nodeConfig->partitionPlan, config);
    if (config->type == PNTR_RAW) return 0u;
    if (layout.physicalSize.z == 0u) {
        throw std::invalid_argument("Vulkan pointer has an empty Z dimension");
    }
    // Some reduction/broadcast ops build batch metadata using the larger of
    // input/output Z. A one-plane operand is intentionally reused.
    const NnUint physicalZ = zIndex % layout.physicalSize.z;
    const NnSize blockSize = getBlockSize(layout.physicalSize.floatType);
    const NnSize rowBlocks = layout.physicalSize.x / blockSize;
    return (NnUint)(
        rowBlocks * netConfig->nBatches * physicalZ +
        rowBlocks * batchIndex +
        layout.logicalOffset / blockSize);
}

NnUint NnVulkanDeviceData::resolveBufferBatchWidth(NnPointerConfig *config) {
    const NnPointerLayout layout = resolvePointerLayout(
        netConfig, nodeConfig, nodeConfig->partitionPlan, config);
    const NnSize blockSize = getBlockSize(layout.logicalSize.floatType);
    return (NnUint)(layout.logicalSize.x / blockSize);
}

NnVulkanBuffer *NnVulkanDeviceData::resolvePipeByIndex(NnUint pipeIndex) {
    assert(pipeIndex < netConfig->nPipes);
    return pipes[pipeIndex].get();
}

NnVulkanBuffer *NnVulkanDeviceData::resolveBufferByIndex(NnUint bufferIndex) {
    assert(bufferIndex < nodeConfig->nBuffers);
    return buffers[bufferIndex].get();
}

NnUint NnVulkanDeviceData::getBufferCount() const {
    return nodeConfig != nullptr ? nodeConfig->nBuffers : 0u;
}

const NnSize3D *NnVulkanDeviceData::getBufferSize(NnUint bufferIndex) const {
    if (nodeConfig == nullptr || bufferIndex >= nodeConfig->nBuffers) return nullptr;
    return &nodeConfig->buffers[bufferIndex].size;
}


void NnVulkanDeviceData::setPartitionPlan(const NnUnevenPartitionPlan *plan) {
    if (nodeConfig != nullptr) {
        nodeConfig->partitionPlan = plan;
    }
}

const NnUnevenPartitionPlan *NnVulkanDeviceData::getPartitionPlan() const {
    return nodeConfig != nullptr ? nodeConfig->partitionPlan : nullptr;
}

NnUint NnVulkanDeviceData::getNodeIndex() const {
    return nodeConfig != nullptr ? nodeConfig->nodeIndex : 0u;
}

NnVulkanDevice::NnVulkanDevice(NnUint gpuIndex, NnNetConfig *netConfig, NnNodeConfig *nodeConfig, NnNetExecution *netExecution, const NnUnevenPartitionPlan *partitionPlan) :
    context(gpuIndex),
    copier(&context),
    bufferFactory(&context, &copier),
    netConfig(netConfig),
    nodeConfig(nodeConfig),
    netExecution(netExecution),
    partitionPlan(partitionPlan),
    data(&bufferFactory, netConfig, nodeConfig)
{
    setPartitionPlan(partitionPlan);
}

NnVulkanDevice::~NnVulkanDevice() {}


void NnVulkanDevice::setPartitionPlan(const NnUnevenPartitionPlan *plan) {
    partitionPlan = plan;
    if (nodeConfig != nullptr) {
        nodeConfig->partitionPlan = plan;
    }
    data.setPartitionPlan(plan);
}

NnUint NnVulkanDevice::getKvKSealedThrough(NnUint bufferIndex, NnUint slotId) const {
    const unsigned long long key = ((unsigned long long)bufferIndex << 32) | (unsigned long long)slotId;
    const auto it = kvKSealedThrough.find(key);
    return it != kvKSealedThrough.end() ? it->second : 0u;
}

void NnVulkanDevice::setKvKSealedThrough(NnUint bufferIndex, NnUint slotId, NnUint sealedThrough) {
    kvKSealedThrough[((unsigned long long)bufferIndex << 32) | (unsigned long long)slotId] = sealedThrough;
}

NnUint NnVulkanDevice::maxNThreads() {
    // Segment compute stays on thread 0; additional threads parallelize the
    // per-peer socket exchanges in sync steps.
    const NnUint nThreads = std::thread::hardware_concurrency();
    return nThreads == 0u ? 1u : nThreads;
}

void NnVulkanDevice::synchronize() {
    // Wait on the compute queue rather than the whole device: that is where
    // every segment's command buffer is submitted, and it is the narrowest
    // fence that still makes a bracketed op's kernels complete.
    context.queue.waitIdle();
}

NnDeviceSegment *NnVulkanDevice::createSegment(NnUint segmentIndex) {
    NnSegmentConfig *segmentConfig = &nodeConfig->segments[segmentIndex];
    return new NnVulkanDeviceSegment(this, &context, &copier, &bufferFactory, &data, netConfig, segmentIndex, segmentConfig, netExecution);
};

// Chunked helpers for convertKvBufferPair(): every temporary buffer is bounded
// by one K group, one V row or one 64 KiB zero-fill page, so a conversion never
// materializes a full [seqLen, kvDim] FP32 tensor.
bool NnVulkanDevice::convertKvBufferPair(NnUint kBufferIndex, NnUint vBufferIndex, const NnSize3D &newKSize, const NnSize3D &newVSize, NnUint kvWidth, NnUint kvSlotCount, NnUint filledThrough) {
    if (nodeConfig == nullptr || kBufferIndex >= nodeConfig->nBuffers || vBufferIndex >= nodeConfig->nBuffers) return false;
    const NnSize3D &kOld = nodeConfig->buffers[kBufferIndex].size;
    const NnSize3D &vOld = nodeConfig->buffers[vBufferIndex].size;
    const NnFloatType srcType = kOld.floatType;
    const NnFloatType dstType = newKSize.floatType;
    if (srcType == dstType) return false;
    if (vOld.floatType != srcType || newVSize.floatType != dstType) return false;
    if (kvWidth == 0u || kvSlotCount == 0u || (kvWidth % KV_QUANT_GROUP_SIZE) != 0u) return false;

    const bool srcQuant = isKvQuantFloatType(srcType);
    const bool dstQuant = isKvQuantFloatType(dstType);
    // Same conversion matrix as the CPU/CUDA backends: Q2 -> Q4 re-packing,
    // quant -> F_32 promotion and F_32 -> quant demotion. Q4 -> Q2 is rejected
    // because Q4 codes carry more precision than Q2 can represent.
    if (srcQuant && dstQuant && !(srcType == F_Q2_KV && dstType == F_Q4_KV)) return false;

    const NnUint seqLen = (NnUint)((NnSize)newVSize.y / (NnSize)kvSlotCount);
    if (seqLen == 0u || (NnSize)seqLen * (NnSize)kvSlotCount != (NnSize)newVSize.y) return false;
    const NnUint filled = filledThrough < seqLen ? filledThrough : seqLen;

    const NnSize metaBytes = kvCacheKMetaBytes();
    const NnUint group32 = KV_QUANT_GROUP_SIZE;

    NnVulkanBuffer *oldK = data.resolveBufferByIndex(kBufferIndex);
    NnVulkanBuffer *oldV = data.resolveBufferByIndex(vBufferIndex);
    if (oldK == nullptr || oldV == nullptr) return false;

    context.device.waitIdle();

    std::unique_ptr<NnVulkanBuffer> newK = bufferFactory.create(
        nodeConfig->buffers[kBufferIndex].name, newKSize.nBytes,
        newKSize.z == 1u, vk::BufferUsageFlagBits::eStorageBuffer, false);
    std::unique_ptr<NnVulkanBuffer> newV = bufferFactory.create(
        nodeConfig->buffers[vBufferIndex].name, newVSize.nBytes,
        newVSize.z == 1u, vk::BufferUsageFlagBits::eStorageBuffer, false);
    if (!newK || !newV) return false;

    writeZeroRangeVulkan(newK.get(), 0u, newKSize.nBytes);
    writeZeroRangeVulkan(newV.get(), 0u, newVSize.nBytes);

    const NnSize q2RowBytes = getBytes(F_Q2_KV, kvWidth);
    const NnSize q4RowBytes = getBytes(F_Q4_KV, kvWidth);
    const NnSize f32RowBytes = (NnSize)kvWidth * sizeof(float);

    for (NnUint slot = 0u; slot < kvSlotCount; ++slot) {
        if (srcQuant && dstQuant) {
            // ---- Q2 -> Q4: K groups re-pack one group at a time, the FP32
            // residual window copies row by row, V rows re-pack block by block.
            const NnSize srcPerSlot = (NnSize)kOld.nBytesXY;
            const NnSize dstPerSlot = (NnSize)newKSize.nBytesXY;
            const NnSize srcGroupBytes = kvCacheKGroupBytes(srcType, kvWidth);
            const NnSize dstGroupBytes = kvCacheKGroupBytes(dstType, kvWidth);
            const NnUint srcNGroups = (NnUint)(((NnSize)kOld.x - metaBytes - kvCacheKResidualBytes(kvWidth)) / srcGroupBytes);
            const NnUint dstNGroups = (NnUint)(((NnSize)newKSize.x - metaBytes - kvCacheKResidualBytes(kvWidth)) / dstGroupBytes);
            const NnSize srcSlotBase = (NnSize)slot * srcPerSlot;
            const NnSize dstSlotBase = (NnSize)slot * dstPerSlot;

            std::uint32_t sealedSrc = 0u;
            oldK->read((NnByte *)&sealedSrc, srcSlotBase, sizeof(sealedSrc));
            const NnUint nSealedGroups = (std::min(sealedSrc, (std::uint32_t)filled)) / group32;
            if (nSealedGroups > dstNGroups) return false;

            std::vector<NnByte> srcGroup((size_t)srcGroupBytes);
            std::vector<NnByte> dstGroup((size_t)dstGroupBytes);
            for (NnUint g = 0u; g < nSealedGroups; ++g) {
                const NnSize srcOffset = srcSlotBase + metaBytes + (NnSize)g * srcGroupBytes;
                oldK->read(srcGroup.data(), srcOffset, srcGroupBytes);
                convertKGroupQ2ToQ4(srcGroup.data(), kvWidth, dstGroup.data(), kvWidth, kvWidth);
                newK->write(dstGroup.data(), dstSlotBase + metaBytes + (NnSize)g * dstGroupBytes, dstGroupBytes);
            }
            const std::uint32_t sealedDst = (std::uint32_t)(nSealedGroups * group32);
            newK->write((const NnByte *)&sealedDst, dstSlotBase, sizeof(sealedDst));

            std::vector<NnByte> residualRow((size_t)f32RowBytes);
            for (NnUint t = 0u; t < group32; ++t) {
                oldK->read(residualRow.data(),
                    srcSlotBase + metaBytes + (NnSize)srcNGroups * srcGroupBytes + (NnSize)t * f32RowBytes,
                    f32RowBytes);
                newK->write(residualRow.data(),
                    dstSlotBase + metaBytes + (NnSize)dstNGroups * dstGroupBytes + (NnSize)t * f32RowBytes,
                    f32RowBytes);
            }

            std::vector<NnByte> srcRow((size_t)q2RowBytes);
            std::vector<NnByte> dstRow((size_t)q4RowBytes);
            for (NnUint r = 0u; r < filled; ++r) {
                const NnSize row = (NnSize)slot * (NnSize)seqLen + (NnSize)r;
                oldV->read(srcRow.data(), row * q2RowBytes, q2RowBytes);
                convertQ2KvVToQ4KvV((const NnBlockQ2Kv *)srcRow.data(), (NnBlockQ4Kv *)dstRow.data(), kvWidth);
                newV->write(dstRow.data(), row * q4RowBytes, q4RowBytes);
            }
        } else if (srcQuant) {
            // ---- quant -> F_32 promotion: sealed groups expand one group at a
            // time into FP32 token rows, the open tail copies from the residual
            // window, V rows dequantize one row at a time.
            const NnSize srcPerSlot = (NnSize)kOld.nBytesXY;
            const NnSize srcGroupBytes = kvCacheKGroupBytes(srcType, kvWidth);
            const NnUint srcNGroups = (NnUint)(((NnSize)kOld.x - metaBytes - kvCacheKResidualBytes(kvWidth)) / srcGroupBytes);
            const NnSize srcSlotBase = (NnSize)slot * srcPerSlot;
            const NnSize dstSlotBase = (NnSize)slot * (NnSize)seqLen * f32RowBytes;

            std::uint32_t sealedSrc = 0u;
            oldK->read((NnByte *)&sealedSrc, srcSlotBase, sizeof(sealedSrc));
            const NnUint nSealedGroups = (std::min(sealedSrc, (std::uint32_t)filled)) / group32;

            std::vector<NnByte> srcGroup((size_t)srcGroupBytes);
            std::vector<float> groupRows((size_t)group32 * kvWidth);
            for (NnUint g = 0u; g < nSealedGroups; ++g) {
                oldK->read(srcGroup.data(), srcSlotBase + metaBytes + (NnSize)g * srcGroupBytes, srcGroupBytes);
                convertKGroupKvToF32(srcType, srcGroup.data(), kvWidth, groupRows.data(), kvWidth, kvWidth, group32);
                newK->write((const NnByte *)groupRows.data(),
                    dstSlotBase + (NnSize)(g * group32) * f32RowBytes,
                    (NnSize)group32 * f32RowBytes);
            }
            std::vector<NnByte> tailRow((size_t)f32RowBytes);
            for (NnUint r = nSealedGroups * group32; r < filled; ++r) {
                oldK->read(tailRow.data(),
                    srcSlotBase + metaBytes + (NnSize)srcNGroups * srcGroupBytes + (NnSize)(r % group32) * f32RowBytes,
                    f32RowBytes);
                newK->write(tailRow.data(), dstSlotBase + (NnSize)r * f32RowBytes, f32RowBytes);
            }

            const NnSize srcRowBytes = getBytes(srcType, kvWidth);
            std::vector<NnByte> srcRow((size_t)srcRowBytes);
            std::vector<float> dstRow((size_t)kvWidth);
            for (NnUint r = 0u; r < filled; ++r) {
                const NnSize row = (NnSize)slot * (NnSize)seqLen + (NnSize)r;
                oldV->read(srcRow.data(), row * srcRowBytes, srcRowBytes);
                if (srcType == F_Q4_KV)
                    dequantizeQ4KvVToF32((const NnBlockQ4Kv *)srcRow.data(), dstRow.data(), kvWidth, 1u, 0u);
                else
                    dequantizeQ2KvVToF32((const NnBlockQ2Kv *)srcRow.data(), dstRow.data(), kvWidth, 1u, 0u);
                newV->write((const NnByte *)dstRow.data(), row * f32RowBytes, f32RowBytes);
            }
        } else {
            // ---- F_32 -> quant demotion: full K groups seal straight from the
            // FP32 rows, the remaining tail lands in the new residual window and
            // V rows quantize one row at a time.
            const NnUint nFullGroups = filled / group32;
            const NnSize dstPerSlot = (NnSize)newKSize.nBytesXY;
            const NnSize dstGroupBytes = kvCacheKGroupBytes(dstType, kvWidth);
            const NnUint dstNGroups = (NnUint)(((NnSize)newKSize.x - metaBytes - kvCacheKResidualBytes(kvWidth)) / dstGroupBytes);
            if (nFullGroups > dstNGroups) return false;
            const NnSize srcSlotBase = (NnSize)slot * (NnSize)seqLen * f32RowBytes;
            const NnSize dstSlotBase = (NnSize)slot * dstPerSlot;

            std::vector<float> groupRows((size_t)group32 * kvWidth);
            std::vector<NnByte> dstGroup((size_t)dstGroupBytes);
            for (NnUint g = 0u; g < nFullGroups; ++g) {
                oldK->read((NnByte *)groupRows.data(),
                    srcSlotBase + (NnSize)(g * group32) * f32RowBytes,
                    (NnSize)group32 * f32RowBytes);
                if (dstType == F_Q4_KV)
                    sealKGroupF32ToQ4Kv(groupRows.data(), kvWidth, dstGroup.data(), kvWidth, 0u, kvWidth);
                else
                    sealKGroupF32ToQ2Kv(groupRows.data(), kvWidth, dstGroup.data(), kvWidth, 0u, kvWidth);
                newK->write(dstGroup.data(), dstSlotBase + metaBytes + (NnSize)g * dstGroupBytes, dstGroupBytes);
            }
            const std::uint32_t sealedDst = (std::uint32_t)(nFullGroups * group32);
            newK->write((const NnByte *)&sealedDst, dstSlotBase, sizeof(sealedDst));

            std::vector<NnByte> tailRow((size_t)f32RowBytes);
            for (NnUint r = nFullGroups * group32; r < filled; ++r) {
                oldK->read(tailRow.data(), srcSlotBase + (NnSize)r * f32RowBytes, f32RowBytes);
                newK->write(tailRow.data(),
                    dstSlotBase + metaBytes + (NnSize)dstNGroups * dstGroupBytes + (NnSize)(r % group32) * f32RowBytes,
                    f32RowBytes);
            }

            std::vector<float> srcRow((size_t)kvWidth);
            const NnSize dstRowBytes = getBytes(dstType, kvWidth);
            std::vector<NnByte> dstRow((size_t)dstRowBytes);
            for (NnUint r = 0u; r < filled; ++r) {
                const NnSize row = (NnSize)slot * (NnSize)seqLen + (NnSize)r;
                oldV->read((NnByte *)srcRow.data(), row * f32RowBytes, f32RowBytes);
                if (dstType == F_Q4_KV)
                    quantizeF32ToQ4KvV(srcRow.data(), (NnBlockQ4Kv *)dstRow.data(), kvWidth, 1u, 0u);
                else
                    quantizeF32ToQ2KvV(srcRow.data(), (NnBlockQ2Kv *)dstRow.data(), kvWidth, 1u, 0u);
                newV->write(dstRow.data(), row * dstRowBytes, dstRowBytes);
            }
        }
    }

    context.device.waitIdle();
    // Park the old buffer objects: segment descriptor sets still reference them
    // until the next refreshPointers() rebuild, which frees them afterwards.
    data.retiredBuffers.push_back(std::move(data.buffers[kBufferIndex]));
    data.retiredBuffers.push_back(std::move(data.buffers[vBufferIndex]));
    data.buffers[kBufferIndex] = std::move(newK);
    data.buffers[vBufferIndex] = std::move(newV);
    nodeConfig->buffers[kBufferIndex].size = newKSize;
    nodeConfig->buffers[vBufferIndex].size = newVSize;
    // Reseed the host-side seal cursor mirror: the new K cache holds exactly the
    // groups that were sealed before conversion, and slot cursors restart there.
    for (NnUint slot = 0u; slot < kvSlotCount; ++slot) {
        const NnUint sealedGroups = (filled / KV_QUANT_GROUP_SIZE);
        setKvKSealedThrough(kBufferIndex, slot, sealedGroups * KV_QUANT_GROUP_SIZE);
    }
    planEpoch.fetch_add(1u, std::memory_order_acq_rel);
    return true;
}

static const char *getSmallKQ80Q40MatmulShaderFileName() {
    return "matmul-forward-q80-q40-f32-smallk.spv";
}

static const char *getShaderFileName(const NnOpCode opCode, const NnOpQuantType quantType) {
    if (opCode == OP_MERGE_ADD) {
        if (quantType == F32_F32_F32) return "merge-add-forward-f32-f32.spv";
        if (quantType == Q80_Q80_F32) return "merge-add-forward-q80-f32.spv";
    }
    if (opCode == OP_MERGE_SUM) {
        if (quantType == F32_F32_F32) return "merge-sum-forward-f32-f32.spv";
    }
    if (opCode == OP_EMBEDDING) {
        if (quantType == F32_F32_F32) return "embedding-forward-f32-f32.spv";
        if (quantType == F32_Q80_F32) return "embedding-forward-f32-q80-f32.spv";
    }
    if (opCode == OP_ROPE) {
        if (quantType == F32_F32_F32) return "rope-forward-f32-f32.spv";
    }
    if (opCode == OP_INV_RMS) {
        if (quantType == F32_F32_F32) return "inv-rms-forward-f32-f32.spv";
    }
    if (opCode == OP_MATMUL) {
        if (quantType == F32_F32_F32) return "matmul-forward-f32-f32-f32.spv";
        if (quantType == Q80_Q40_F32) return "matmul-forward-q80-q40-f32.spv";
    }
    if (opCode == OP_MULTIHEAD_ATT) {
        if (quantType == F32_F32_F32) return "multi-head-att-forward-f32-f32.spv";
        if (quantType == F32_Q4KV_F32) return "multi-head-att-forward-f32-q4kv.spv";
        if (quantType == F32_Q2KV_F32) return "multi-head-att-forward-f32-q2kv.spv";
    }
    if (opCode == OP_RMS_NORM) {
        if (quantType == F32_F32_F32) return "rms-norm-forward-f32-f32-f32.spv";
    }
    if (opCode == OP_SILU) {
        if (quantType == F32_F32_F32) return "silu-forward-f32-f32.spv";
    }
    if (opCode == OP_MUL) {
        if (quantType == F32_F32_F32) return "mul-forward-f32-f32.spv";
    }
    if (opCode == OP_SILU_MUL) {
        if (quantType == F32_F32_F32) return "silu-mul-forward-f32-f32.spv";
    }
    if (opCode == OP_SCALE) {
        if (quantType == F32_F32_F32) return "scale-forward-f32-f32.spv";
    }
    if (opCode == OP_CAST) {
        if (quantType == F32_F32_F32) return "cast-forward-f32-f32.spv";
        if (quantType == F32_F32_Q80) return "cast-forward-f32-q80.spv";
        if (quantType == Q80_Q80_F32) return "cast-forward-q80-f32.spv";
    }
    if (opCode == OP_REPEAT_Z) {
        if (quantType == F32_F32_Q80) return "repeatz-forward-f32-q80.spv";
    }
    if (opCode == OP_SHIFT) {
        if (quantType == F32_F32_F32) return "shift-forward-f32-f32.spv";
        if (quantType == F32_F32_Q4KV) return "shift-forward-f32-q4kv.spv";
        if (quantType == F32_F32_Q2KV) return "shift-forward-f32-q2kv.spv";
    }
    if (opCode == OP_SOFTMAX) {
        if (quantType == F32_F32_F32) return "softmax-forward-f32-f32.spv";
    }
    if (opCode == OP_MOE_GATE) {
        if (quantType == F32_F32_F32) return "moe-gate-forward-f32-f32.spv";
    }
    throw std::invalid_argument(std::string("Unsupported shader: ") + opCodeToString(opCode) + "/" + opQuantTypeToString(quantType));
}

// Quantized K cache geometry shared by resolveShaderConstants() and forward().
// A K slot is [meta 64B][nGroups * groupBytes][32 * kvWidth * 4B residual] and
// a quantized V cache holds one block row per token.
typedef struct {
    bool active;         // true when this op targets a quantized KV cache
    bool asValue;        // V (per-token blocks) rather than K (sealed groups)
    NnUint nCols;        // per-batch input row width in channels
    NnUint kvWidth;      // destination row width in channels
    NnUint nGroups;      // sealed 32-token groups per K slot (0 on the V path)
    NnUint kPerSlotBytes; // K slot byte extent (0 on the V path)
    NnUint vRowsPerSlot; // quantized V token rows per request slot
    NnUint vRowBytes;    // quantized V row byte extent
} NnVulkanKvPlan;

static NnVulkanKvPlan emptyKvPlan() {
    NnVulkanKvPlan plan;
    plan.active = false;
    plan.asValue = false;
    plan.nCols = 0u;
    plan.kvWidth = 0u;
    plan.nGroups = 0u;
    plan.kPerSlotBytes = 0u;
    plan.vRowsPerSlot = 0u;
    plan.vRowBytes = 0u;
    return plan;
}

static NnVulkanKvPlan resolveVulkanKvShiftPlan(NnVulkanDeviceData *data, const NnOpConfig *opConfig, const NnSize3D &inputSize, const NnSize3D &outputSize) {
    NnVulkanKvPlan plan = emptyKvPlan();
    if (opConfig->code != OP_SHIFT || opConfig->config == nullptr) return plan;
    const NnFloatType kvType = outputSize.floatType;
    if (!isKvQuantFloatType(kvType)) return plan;
    const NnShiftOpCodeConfig *config = (const NnShiftOpCodeConfig *)opConfig->config;

    // inputSize for a batched pointer spans every batch row, so the per-row
    // channel count has to come from the batch width instead.
    plan.active = true;
    plan.nCols = data->resolveBufferBatchWidth(const_cast<NnPointerConfig *>(&opConfig->input));
    plan.kvWidth = (config->dstRowStride == 0u) ? plan.nCols : config->dstRowStride;
    plan.asValue = (config->kvRole == (NnUint)KV_ROLE_V) ||
        (config->kvRole == (NnUint)KV_ROLE_NONE && (NnSize)outputSize.x == (NnSize)plan.kvWidth);
    if (!plan.asValue) {
        const NnSize groupBytes = kvCacheKGroupBytes(kvType, plan.kvWidth);
        const NnSize residualBytes = kvCacheKResidualBytes(plan.kvWidth);
        const NnSize perSlotBytes = (NnSize)outputSize.x;
        plan.kPerSlotBytes = (NnUint)perSlotBytes;
        plan.nGroups = (perSlotBytes > kvCacheKMetaBytes() + residualBytes)
            ? (NnUint)((perSlotBytes - kvCacheKMetaBytes() - residualBytes) / groupBytes)
            : 0u;
    }
    return plan;
}

static NnVulkanKvPlan resolveVulkanKvAttentionPlan(NnVulkanDeviceData *data, const NnOpConfig *opConfig) {
    NnVulkanKvPlan plan = emptyKvPlan();
    if (opConfig->code != OP_MULTIHEAD_ATT || opConfig->config == nullptr) return plan;
    const NnMultiHeadAttOpConfig *config = (const NnMultiHeadAttOpConfig *)opConfig->config;
    const NnSize3D *keySize = data->getBufferSize(config->keyCacheBufferIndex);
    const NnSize3D *valueSize = data->getBufferSize(config->valueCacheBufferIndex);
    if (keySize == nullptr || valueSize == nullptr) return plan;
    const NnFloatType kvType = keySize->floatType;
    if (!isKvQuantFloatType(kvType) || valueSize->floatType != kvType) return plan;

    const NnUint kvSlotCount = (keySize->y != 0u) ? keySize->y : 1u;
    if (valueSize->x == 0u || (NnSize)valueSize->y % (NnSize)kvSlotCount != 0u) return plan;

    plan.active = true;
    plan.kvWidth = valueSize->x;
    plan.kPerSlotBytes = keySize->x;
    plan.nGroups = (config->seqLen + KV_QUANT_GROUP_SIZE - 1u) / KV_QUANT_GROUP_SIZE;
    plan.vRowsPerSlot = (NnUint)((NnSize)valueSize->y / (NnSize)kvSlotCount);
    plan.vRowBytes = (NnUint)getBytes(kvType, plan.kvWidth);
    return plan;
}

// Single entry point for the quantized-KV geometry of any op. OP_MULTIHEAD_ATT
// reads its K/V caches through the op config (it has no weight tensor), while
// OP_SHIFT derives the layout from its destination pointer, so both have to be
// routed to their own resolver here instead of assuming the shift layout.
static NnVulkanKvPlan resolveVulkanKvOpPlan(
    NnVulkanDeviceData *data,
    const NnOpConfig *opConfig,
    const NnSize3D &inputSize,
    const NnSize3D &outputSize
) {
    if (opConfig->code == OP_MULTIHEAD_ATT)
        return resolveVulkanKvAttentionPlan(data, opConfig);
    return resolveVulkanKvShiftPlan(data, opConfig, inputSize, outputSize);
}

// KIVI-style KV caches ride in the middle quant slot for OP_MULTIHEAD_ATT
// (the op has no weight tensor), so the regular <input>_<weight>_<output>
// derivation has to be redirected to the cache element type.
static NnOpQuantType resolveVulkanOpQuantType(
    NnVulkanDeviceData *data,
    const NnOpConfig *opConfig,
    const NnSize3D &inputSize,
    const NnSize3D &outputSize
) {
    const NnVulkanKvPlan attPlan = resolveVulkanKvAttentionPlan(data, opConfig);
    if (attPlan.active) {
        const NnMultiHeadAttOpConfig *config = (const NnMultiHeadAttOpConfig *)opConfig->config;
        const NnSize3D *keySize = data->getBufferSize(config->keyCacheBufferIndex);
        return getOpQuantType(inputSize.floatType, keySize->floatType, outputSize.floatType);
    }
    return getOpQuantType(inputSize.floatType, opConfig->weightSize.floatType, outputSize.floatType);
}

static NnSize3D resolveShaderLogicalSize(NnVulkanDeviceData *data, NnPointerConfig *config);

static void buildShaderLayout(std::vector<NnOpBufferAccess> &a, NnVulkanDeviceData *data, NnVulkanDeviceSegmentData *segmentData, NnUint opIndex, NnOpConfig *opConfig) {
    // input
    a.push_back({ACCESS_READONLY, data->resolvePointerVulkanBuffer(&opConfig->input)});
    // output
    a.push_back({ACCESS_READ_WRITE, data->resolvePointerVulkanBuffer(&opConfig->output)});
    // batch info
    a.push_back({ACCESS_IMMUTABLE, segmentData->resolveOpBatchInfoVulkanBuffer(opIndex)});
    // weight
    if (opConfig->weightSize.nBytes > 0)
        a.push_back({ACCESS_IMMUTABLE, segmentData->resolveOpWeightVulkanBuffer(opIndex)});
    // config
    if (opConfig->configSize > 0) {
        a.push_back({ACCESS_IMMUTABLE, segmentData->resolveOpConfigVulkanBuffer(opIndex)});

        switch (opConfig->code) {
        case OP_RMS_NORM: {
            const NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)opConfig->config;
            a.push_back({ACCESS_READONLY, data->resolveBufferByIndex(config->invRmsBufferIndex)});
        } break;
        case OP_MUL:
        case OP_SILU_MUL: {
            const NnMulOpCodeConfig *config = (NnMulOpCodeConfig *)opConfig->config;
            a.push_back({ACCESS_READONLY, data->resolveBufferByIndex(config->multiplierBufferIndex)});
        } break;
        case OP_MATMUL: {
            const NnMatmulOpConfig *config = (NnMatmulOpConfig *)opConfig->config;
            a.push_back({ACCESS_READONLY, data->resolveBufferByIndex(config->activeExpertIndexesBufferIndex)});
        } break;
        case OP_SCALE: {
            const NnScaleOpCodeConfig *config = (NnScaleOpCodeConfig *)opConfig->config;
            a.push_back({ACCESS_READONLY, data->resolveBufferByIndex(config->scaleBufferIndex)});
        } break;
        case OP_SHIFT: {
            const NnShiftOpCodeConfig *config = (NnShiftOpCodeConfig *)opConfig->config;
            a.push_back({ACCESS_READONLY, data->resolvePipeByIndex(config->indexPipeIndex)});
            a.push_back({ACCESS_READONLY, data->resolvePipeByIndex(config->slotPipeIndex)});
            // Quantized K shifts additionally bind the per-batch seal cursor the
            // host maintains (see kvCursorBefore()); the V path leaves it unused.
            const NnSize3D inputSize = resolveShaderLogicalSize(data, &opConfig->input);
            const NnSize3D outputSize = resolveShaderLogicalSize(data, &opConfig->output);
            if (resolveVulkanKvOpPlan(data, opConfig, inputSize, outputSize).active)
                a.push_back({ACCESS_IMMUTABLE, segmentData->resolveOpKvCursorVulkanBuffer(opIndex)});
        } break;
        case OP_ROPE: {
            const NnRopeOpConfig *config = (NnRopeOpConfig *)opConfig->config;
            a.push_back({ACCESS_READONLY, data->resolvePipeByIndex(config->positionPipeIndex)});
            a.push_back({ACCESS_IMMUTABLE, data->resolveBufferByIndex(config->ropeCacheBufferIndex)});
        } break;
        case OP_MULTIHEAD_ATT: {
            const NnMultiHeadAttOpConfig *config = (NnMultiHeadAttOpConfig *)opConfig->config;
            a.push_back({ACCESS_READONLY, data->resolvePipeByIndex(config->positionPipeIndex)});
            a.push_back({ACCESS_READONLY, data->resolveBufferByIndex(config->queryBufferIndex)});
            a.push_back({ACCESS_READONLY, data->resolveBufferByIndex(config->keyCacheBufferIndex)});
            a.push_back({ACCESS_READONLY, data->resolveBufferByIndex(config->valueCacheBufferIndex)});
            a.push_back({ACCESS_READ_WRITE, data->resolveBufferByIndex(config->attBufferIndex)});
            a.push_back({ACCESS_READONLY, data->resolvePipeByIndex(config->slotPipeIndex)});
        } break;
        case OP_MOE_GATE: {
            const NnMoeGateOpCodeConfig *config = (NnMoeGateOpCodeConfig *)opConfig->config;
            a.push_back({ACCESS_READ_WRITE, data->resolveBufferByIndex(config->indexesBufferIndex)});
        } break;
        default:
            break;
        }
    }
}

static bool containsBuffer(std::vector<NnVulkanBuffer *> &buffers, NnVulkanBuffer *buffer) {
    for (NnVulkanBuffer *b : buffers) {
        if (b == buffer) return true;
    }
    return false;
}

static void resolveBuffersToSync(std::vector<std::vector<NnVulkanBuffer *>>& buffersToSync, std::vector<std::vector<NnOpBufferAccess>>& accesses) {
    std::vector<NnVulkanBuffer *> modifiedBuffers;
    for (NnUint opIndex = 0; opIndex < accesses.size(); opIndex++) {
        if (opIndex > 0) {
            bool flush = false;
            for (const NnOpBufferAccess &access : accesses[opIndex]) {
                if (access.type == ACCESS_READONLY && containsBuffer(modifiedBuffers, access.buffer)) {
                    flush = true;
                    break;
                }
            }
            if (flush) {
                for (NnVulkanBuffer *buffer : modifiedBuffers)
                    buffersToSync[opIndex].push_back(buffer);
                modifiedBuffers.clear();
            }
        }
        for (const NnOpBufferAccess &access : accesses[opIndex]) {
            if (access.type == ACCESS_READ_WRITE && !containsBuffer(modifiedBuffers, access.buffer))
                modifiedBuffers.push_back(access.buffer);
        }
    }
}

static NnUint resolveNumberOfBatchInfoZ(const NnSize3D inputSize, const NnSize3D outputSize) {
    return std::max(inputSize.z, outputSize.z);
}

static std::vector<NnVulkanBatchInfo> buildBatchInfo(NnOpConfig *opConfig, NnVulkanDeviceData *data, NnUint nBatches) {
    const NnUint nZ = resolveNumberOfBatchInfoZ(
        data->resolveBufferSize(&opConfig->input),
        data->resolveBufferSize(&opConfig->output)
    );

    std::vector<NnVulkanBatchInfo> batchInfo(nZ * nBatches);
    for (NnUint zIndex = 0; zIndex < nZ; zIndex++) {
        for (NnUint batchIndex = 0; batchIndex < nBatches; batchIndex++) {
            const NnUint b = zIndex * nBatches + batchIndex;
            batchInfo[b].inputOffset = data->resolveBufferBatchOffset(&opConfig->input, batchIndex, zIndex);
            batchInfo[b].inputSizeX = data->resolveBufferBatchWidth(&opConfig->input);
            batchInfo[b].outputOffset = data->resolveBufferBatchOffset(&opConfig->output, batchIndex, zIndex);
            batchInfo[b].outputSizeX = data->resolveBufferBatchWidth(&opConfig->output);
        }
    }
    return batchInfo;
}

static NnSize3D resolveShaderLogicalSize(NnVulkanDeviceData *data, NnPointerConfig *config) {
    NnSize3D size = data->resolveBufferSize(config);
    if (config->type == PNTR_BATCHED_SLICE) {
        size.x = data->resolveBufferBatchWidth(config) * getBlockSize(size.floatType);
    }
    return size;
}

static std::vector<NnUint> resolveShaderConstants(
    const NnOpConfig *opConfig,
    const NnUint nBatches,
    const NnSize3D inputSize,
    const NnSize3D outputSize,
    const NnVulkanKvPlan &kvPlan,
    const NnUint q40MatmulThreads = VULKAN_Q40_MATMUL_THREADS
) {
    std::vector<NnUint> consts;
    consts.push_back(nBatches);

    if (
        opConfig->code == OP_CAST ||
        opConfig->code == OP_MATMUL ||
        opConfig->code == OP_MERGE_SUM ||
        opConfig->code == OP_MUL ||
        opConfig->code == OP_SILU_MUL ||
        opConfig->code == OP_REPEAT_Z ||
        opConfig->code == OP_SCALE ||
        opConfig->code == OP_SILU ||
        opConfig->code == OP_SOFTMAX
    ) {
        const NnUint nZ = resolveNumberOfBatchInfoZ(inputSize, outputSize);
        consts.push_back(nZ);
    }
    if (opConfig->code == OP_MATMUL) {
        if (opConfig->weightSize.floatType == F_Q40) {
            // The q80*q40 shader uses local_size_x as a specialization constant.
            // Online head/FFN repartition can change a matmul input width after
            // pipeline creation, so do not specialize this to the initial slice.
            // The shader guards against threads beyond BatchInfo.inputSizeX.
            assert(inputSize.x % Q40_BLOCK_SIZE == 0);
            consts.push_back(q40MatmulThreads);
            consts.push_back(opConfig->weightSize.y / Q40_BLOCK_SIZE); // physical weight row stride, in Q40 blocks
            consts.push_back(opConfig->weightSize.x); // physical output rows per expert
        } else if (opConfig->weightSize.floatType == F_32) {
            consts.push_back(opConfig->weightSize.y); // physical weight row stride, in elements
            consts.push_back(opConfig->weightSize.x); // physical output rows per expert
        }
    }
    if (opConfig->code == OP_MOE_GATE) {
        const NnMoeGateOpCodeConfig *config = (NnMoeGateOpCodeConfig *)opConfig->config;
        consts.push_back(inputSize.x);
        consts.push_back(config->k);
    }
    if (kvPlan.active) {
        // shift-forward-f32-{q4kv,q2kv} / multi-head-att-forward-f32-{q4kv,q2kv}
        consts.push_back(kvPlan.kvWidth);
        consts.push_back(kvPlan.nGroups);
        consts.push_back(kvPlan.kPerSlotBytes);
        if (opConfig->code == OP_MULTIHEAD_ATT) {
            consts.push_back(kvPlan.vRowsPerSlot);
            consts.push_back(kvPlan.vRowBytes);
        }
    }
    return consts;
}

static bool isQ80Q40MatmulPipeline(const NnOpConfig *opConfig, const NnSize3D inputSize, const NnSize3D outputSize) {
    return opConfig->code == OP_MATMUL &&
        inputSize.floatType == F_Q80 &&
        opConfig->weightSize.floatType == F_Q40 &&
        outputSize.floatType == F_32;
}

static NnUint resolveQ80BlockCount(const NnSize3D inputSize) {
    if (inputSize.floatType == F_Q80 && (inputSize.x % Q80_BLOCK_SIZE) == 0u) {
        return inputSize.x / Q80_BLOCK_SIZE;
    }
    return inputSize.x;
}

static bool shouldUseSmallKQ80Q40MatmulPipeline(
    const NnOpConfig *opConfig,
    const NnSize3D inputSize,
    const NnSize3D outputSize,
    const vk::Pipeline smallKPipeline
) {
    return smallKPipeline &&
        !vulkanSmallKMatmulDisabled() &&
        isQ80Q40MatmulPipeline(opConfig, inputSize, outputSize) &&
        (inputSize.x % Q80_BLOCK_SIZE) == 0u &&
        (inputSize.x / Q80_BLOCK_SIZE) <= VULKAN_SMALLK_Q40_MATMUL_MAX_BLOCKS;
}

static NnUint resolveShaderNumberOfWorkGroupsX(const NnOpConfig *opConfig, const NnSize3D inputSize, const NnSize3D outputSize, const NnVulkanKvPlan &kvPlan) {
    if (kvPlan.active) {
        // Quantized KV shaders always use local_size_x = 32 workers, each
        // owning one 32-channel block; the MHA one uses the head count.
        if (opConfig->code == OP_MULTIHEAD_ATT)
            return ((const NnMultiHeadAttOpConfig *)opConfig->config)->nHeads0;
        return kvPlan.nCols / KV_QUANT_GROUP_SIZE;
    }
    if (
        opConfig->code == OP_CAST ||
        opConfig->code == OP_REPEAT_Z
    ) {
        if (outputSize.floatType == F_Q80) {
            return outputSize.x / Q80_BLOCK_SIZE;
        } else if (inputSize.floatType == F_Q80) {
            // Q80 -> F32 (pp_cast_in): one workgroup per input block, and input
            // and output describe the same 32 channels, so this equals
            // outputSize.x / Q80_BLOCK_SIZE.
            return inputSize.x / Q80_BLOCK_SIZE;
        } else {
            constexpr NnUint chunkSize = 4u; // Shader constant
            return outputSize.x / chunkSize;
        }
    }
    if (opConfig->code == OP_MERGE_ADD) {
        if (inputSize.floatType == F_Q80) {
            return outputSize.x / Q80_BLOCK_SIZE; // Yes, outputSize is used here
        } else {
            return 32u;
        }
    }
    if (opConfig->code == OP_MATMUL) {
        if (opConfig->weightSize.floatType == F_Q40) {
            constexpr NnUint tileSizeD = 8u; // Shader constant
            return (outputSize.x + tileSizeD - 1u) / tileSizeD;
        } else {
            return 32u;
        }
    }
    if (opConfig->code == OP_MULTIHEAD_ATT)
        return ((NnMultiHeadAttOpConfig *)opConfig->config)->nHeads0;
    if (opConfig->code == OP_INV_RMS)
        return ((NnInvRmsOpConfig *)opConfig->config)->nColumns;
    if (opConfig->code == OP_MUL || opConfig->code == OP_SILU_MUL) {
        constexpr NnUint chunkSize = 4u; // Shader constant
        const NnMulOpCodeConfig *config = (const NnMulOpCodeConfig *)opConfig->config;
        const NnUint logicalSizeX =
            (config != nullptr && config->view.sizeX != 0u) ? config->view.sizeX : outputSize.x;
        return (logicalSizeX + chunkSize - 1u) / chunkSize;
    }
    if (
        opConfig->code == OP_EMBEDDING ||
        opConfig->code == OP_RMS_NORM ||
        opConfig->code == OP_SCALE ||
        opConfig->code == OP_SILU ||
        opConfig->code == OP_SHIFT ||
        opConfig->code == OP_MERGE_SUM
    ) {
        constexpr NnUint chunkSize = 4u; // Shader constant
        assert(outputSize.x % chunkSize == 0);
        return outputSize.x / chunkSize;
    }
    return 1u;
}

static NnUint resolveShaderNumberOfWorkGroupsZ(const NnOpConfig *opConfig, const NnSize3D inputSize, const NnSize3D outputSize) {
    if (
        opConfig->code == OP_MERGE_SUM ||
        opConfig->code == OP_REPEAT_Z ||
        opConfig->code == OP_MOE_GATE
    ) {
        return 1u;
    }
    return resolveNumberOfBatchInfoZ(inputSize, outputSize);
}

static std::vector<uint32_t> readShader(const char *fileName) {
    std::vector<uint32_t> code;
    std::string path = std::string("./src/nn/vulkan/") + fileName;
    FILE *file = fopen(path.c_str(), "rb");
    if (!file)
        throw std::runtime_error("Failed to open shader file: " + path);
    constexpr size_t maxSize = 65536;
    uint32_t chunk[maxSize];
    size_t bytesRead = fread(chunk, 1, maxSize, file);
    assert(bytesRead < maxSize); // Check if the file is too large
    if (bytesRead > 0)
        code.insert(code.end(), chunk, chunk + bytesRead);
    if (ferror(file)) {
        fclose(file);
        throw std::runtime_error("Failed to read shader file: " + path);
    }
    fclose(file);
    return code;
}

static vk::ShaderModule createShaderModule(NnVulkanContext *context, const char *shaderFileName) {
    std::vector<uint32_t> code = readShader(shaderFileName);
    VULKAN_TRACE("Loading shader: %s", shaderFileName);
    vk::ShaderModuleCreateInfo shaderModuleCreateInfo(
        vk::ShaderModuleCreateFlags(),
        code.size(),
        code.data()
    );
    return context->device.createShaderModule(shaderModuleCreateInfo);
}

static void fillSpecializationInfo(
    std::vector<vk::SpecializationMapEntry> &entries,
    vk::SpecializationInfo &info,
    const std::vector<NnUint> &constants
) {
    entries.resize(constants.size());
    for (NnUint i = 0; i < constants.size(); i++) {
        entries[i] = vk::SpecializationMapEntry(
            i,
            i * sizeof(NnUint),
            sizeof(NnUint)
        );
        VULKAN_TRACE("Spec constant %d: %u", i, constants[i]);
    }
    info = vk::SpecializationInfo(
        constants.size(),
        entries.data(),
        constants.size() * sizeof(NnUint),
        constants.data()
    );
}

static vk::Pipeline createComputePipeline(
    NnVulkanContext *context,
    vk::PipelineCache pipelineCache,
    vk::PipelineLayout pipelineLayout,
    const vk::PipelineShaderStageCreateInfo &shaderCreateInfo
) {
    vk::ComputePipelineCreateInfo pipelineInfo(vk::PipelineCreateFlags(), shaderCreateInfo, pipelineLayout, vk::Pipeline(), 0);
    return context->device.createComputePipelines(pipelineCache, pipelineInfo).value.front();
}

static vk::DescriptorType toDescriptorType(NnVulkanBuffer *buffer) {
    if (buffer->usageFlags & vk::BufferUsageFlagBits::eUniformBuffer)
        return vk::DescriptorType::eUniformBuffer;
    if (buffer->usageFlags & vk::BufferUsageFlagBits::eStorageBuffer)
        return vk::DescriptorType::eStorageBuffer;
    throw std::invalid_argument("Unsupported buffer usage");
}

NnVulkanDeviceSegmentData::NnVulkanDeviceSegmentData(NnVulkanBufferFactory *bufferFactory, NnVulkanDeviceData *data, NnSegmentConfig *segmentConfig, NnUint nBatches) :
    data(data),
    batchInfoBufferIndex(segmentConfig->nOps, UINT32_MAX),
    weightBufferIndex(segmentConfig->nOps, UINT32_MAX),
    configBufferIndex(segmentConfig->nOps, UINT32_MAX),
    kvCursorBufferIndex(segmentConfig->nOps, UINT32_MAX)
{
    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
        if (isVulkanControlOp(opConfig->code)) {
            continue;
        }

        std::vector<NnVulkanBatchInfo> batchInfo = buildBatchInfo(opConfig, data, nBatches);
        VULKAN_TRACE("Resolved for %s %zu batch infos", opCodeToString(opConfig->code), batchInfo.size());

        NnSize batchInfoSize = sizeof(NnVulkanBatchInfo) * batchInfo.size();
        data->internalBuffers.push_back(
            bufferFactory->create("batchInfo", batchInfoSize, false, vk::BufferUsageFlagBits::eUniformBuffer, false)
        );
        NnVulkanBuffer *batchInfoBuffer = data->internalBuffers.back().get();
        batchInfoBuffer->write((NnByte *)batchInfo.data());
        batchInfoBufferIndex[opIndex] = data->internalBuffers.size() - 1;

        if (opConfig->weightSize.nBytes > 0) {
            data->internalBuffers.push_back(
                bufferFactory->create("weights", opConfig->weightSize.nBytes, false, vk::BufferUsageFlagBits::eStorageBuffer, false)
            );
            weightBufferIndex[opIndex] = data->internalBuffers.size() - 1;
        }
        if (opConfig->configSize > 0) {
            data->internalBuffers.push_back(
                bufferFactory->create("config", opConfig->configSize, false, vk::BufferUsageFlagBits::eUniformBuffer, false)
            );
            NnVulkanBuffer *configBuffer = data->internalBuffers.back().get();
            configBuffer->write(opConfig->config);
            configBufferIndex[opIndex] = data->internalBuffers.size() - 1;
        }
        if (opConfig->code == OP_SHIFT && opConfig->configSize > 0) {
            // One cursor word per batch entry plus a tail word holding the live
            // batch count; both are rewritten every forward.
            const NnSize cursorWords = (NnSize)std::max<NnUint>(nBatches, 1u) + 1u;
            data->internalBuffers.push_back(
                bufferFactory->create("kvCursor", sizeof(NnUint) * cursorWords, false, vk::BufferUsageFlagBits::eStorageBuffer, false)
            );
            std::vector<NnUint> zeros((size_t)cursorWords, 0u);
            data->internalBuffers.back()->write((NnByte *)zeros.data());
            kvCursorBufferIndex[opIndex] = data->internalBuffers.size() - 1;
        }
    }
}

NnVulkanBuffer *NnVulkanDeviceSegmentData::resolveOpBatchInfoVulkanBuffer(NnUint opIndex) {
    assert(batchInfoBufferIndex[opIndex] != UINT32_MAX);
    return data->internalBuffers[batchInfoBufferIndex[opIndex]].get();
}

NnVulkanBuffer *NnVulkanDeviceSegmentData::resolveOpConfigVulkanBuffer(NnUint opIndex) {
    assert(configBufferIndex[opIndex] != UINT32_MAX);
    return data->internalBuffers[configBufferIndex[opIndex]].get();
}

NnVulkanBuffer *NnVulkanDeviceSegmentData::resolveOpWeightVulkanBuffer(NnUint opIndex) {
    assert(weightBufferIndex[opIndex] != UINT32_MAX);
    return data->internalBuffers[weightBufferIndex[opIndex]].get();
}

NnVulkanBuffer *NnVulkanDeviceSegmentData::resolveOpKvCursorVulkanBuffer(NnUint opIndex) {
    assert(kvCursorBufferIndex[opIndex] != UINT32_MAX);
    return data->internalBuffers[kvCursorBufferIndex[opIndex]].get();
}

NnVulkanDeviceSegment::NnVulkanDeviceSegment(NnVulkanDevice *ownerDevice, NnVulkanContext *context, NnVulkanStagingCopier *copier, NnVulkanBufferFactory *bufferFactory, NnVulkanDeviceData *data, NnNetConfig *netConfig, NnUint segmentIndex, NnSegmentConfig *segmentConfig, NnNetExecution *netExecution) :
    context(context),
    copier(copier),
    data(data),
    netConfig(netConfig),
    segmentIndex(segmentIndex),
    segmentConfig(segmentConfig),
    netExecution(netExecution),
    ownerDevice(ownerDevice),
    bufferFactory(bufferFactory),
    shaderModules(segmentConfig->nOps),
    descriptorSets(segmentConfig->nOps),
    descriptorSetLayouts(segmentConfig->nOps),
    pipelineLayouts(segmentConfig->nOps),
    pipelines(segmentConfig->nOps),
    smallKMatmulShaderModules(segmentConfig->nOps),
    smallKMatmulPipelines(segmentConfig->nOps),
    buffersToSync(segmentConfig->nOps),
    opInputTypes(segmentConfig->nOps, F_UNK),
    opOutputTypes(segmentConfig->nOps, F_UNK),
    opBoundBuffers(segmentConfig->nOps),
    computeResourcesReady(false),
    lastBatchSize(0u),
    commandBufferDirty(true)
{
    this->segmentData.reset(new NnVulkanDeviceSegmentData(bufferFactory, data, segmentConfig, netExecution->nBatches));
    initComputeResources(bufferFactory);
}

// Build every Vulkan object owned by this segment: pipelines, descriptor sets,
// the pipeline cache, the fence and the reusable command buffer. Split out of
// the constructor so refreshPointers() can rebuild them after buffers were
// replaced or an op's quantization type changed.
void NnVulkanDeviceSegment::initComputeResources(NnVulkanBufferFactory *bufferFactory) {
    (void)bufferFactory;
    computeResourcesReady = false;
    lastBatchSize = 0u;
    commandBufferDirty = true;
    for (NnUint i = 0; i < segmentConfig->nOps; ++i) {
        opInputTypes[i] = F_UNK;
        opOutputTypes[i] = F_UNK;
        opBoundBuffers[i].clear();
    }

    bool hasVulkanComputeOps = false;
    for (NnUint i = 0; i < segmentConfig->nOps; ++i) {
        if (!isVulkanControlOp(segmentConfig->ops[i].code)) {
            hasVulkanComputeOps = true;
            break;
        }
    }
    if (!hasVulkanComputeOps) {
        computeResourcesReady = false;
        return;
    }

    std::vector<vk::PipelineShaderStageCreateInfo> shaderCreateInfos(segmentConfig->nOps);
    std::vector<vk::PipelineShaderStageCreateInfo> smallKMatmulShaderCreateInfos(segmentConfig->nOps);
    std::vector<std::vector<NnOpBufferAccess>> opBufferAccesses(segmentConfig->nOps);

    std::vector<vk::SpecializationInfo> specInfos(segmentConfig->nOps);
    std::vector<std::vector<vk::SpecializationMapEntry>> specEntries(segmentConfig->nOps);
    std::vector<std::vector<NnUint>> constants(segmentConfig->nOps);
    std::vector<vk::SpecializationInfo> smallKMatmulSpecInfos(segmentConfig->nOps);
    std::vector<std::vector<vk::SpecializationMapEntry>> smallKMatmulSpecEntries(segmentConfig->nOps);
    std::vector<std::vector<NnUint>> smallKMatmulConstants(segmentConfig->nOps);

    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
        if (isVulkanControlOp(opConfig->code)) {
            continue;
        }
        const NnSize3D inputSize = resolveShaderLogicalSize(data, &opConfig->input);
        const NnSize3D outputSize = resolveShaderLogicalSize(data, &opConfig->output);
        const NnVulkanKvPlan kvPlan = resolveVulkanKvOpPlan(data, opConfig, inputSize, outputSize);
        const NnOpQuantType opQuant = resolveVulkanOpQuantType(data, opConfig, inputSize, outputSize);
        const char *shaderFileName = getShaderFileName(opConfig->code, opQuant);

        buildShaderLayout(opBufferAccesses[opIndex], data, segmentData.get(), opIndex, opConfig);
        opInputTypes[opIndex] = inputSize.floatType;
        opOutputTypes[opIndex] = outputSize.floatType;
        opBoundBuffers[opIndex].clear();
        for (NnOpBufferAccess &access : opBufferAccesses[opIndex])
            opBoundBuffers[opIndex].push_back(access.buffer);

        constants[opIndex] = resolveShaderConstants(opConfig, netConfig->nBatches, inputSize, outputSize, kvPlan);
        fillSpecializationInfo(specEntries[opIndex], specInfos[opIndex], constants[opIndex]);

        vk::ShaderModule shaderModule = createShaderModule(context, shaderFileName);
        vk::PipelineShaderStageCreateInfo shaderCreateInfo(
            vk::PipelineShaderStageCreateFlags(),
            vk::ShaderStageFlagBits::eCompute,
            shaderModule,
            "main",
            &specInfos[opIndex]
        );

        shaderModules[opIndex] = shaderModule;
        shaderCreateInfos[opIndex] = shaderCreateInfo;

        if (opQuant == Q80_Q40_F32 && !vulkanSmallKMatmulDisabled()) {
            smallKMatmulConstants[opIndex] = resolveShaderConstants(
                opConfig,
                netConfig->nBatches,
                inputSize,
                outputSize,
                kvPlan,
                VULKAN_SMALLK_Q40_MATMUL_THREADS
            );
            fillSpecializationInfo(
                smallKMatmulSpecEntries[opIndex],
                smallKMatmulSpecInfos[opIndex],
                smallKMatmulConstants[opIndex]
            );

            vk::ShaderModule smallKShaderModule = createShaderModule(context, getSmallKQ80Q40MatmulShaderFileName());
            vk::PipelineShaderStageCreateInfo smallKShaderCreateInfo(
                vk::PipelineShaderStageCreateFlags(),
                vk::ShaderStageFlagBits::eCompute,
                smallKShaderModule,
                "main",
                &smallKMatmulSpecInfos[opIndex]
            );
            smallKMatmulShaderModules[opIndex] = smallKShaderModule;
            smallKMatmulShaderCreateInfos[opIndex] = smallKShaderCreateInfo;
        }

        VULKAN_TRACE("Segment %d, opIndex: %d, buffers: %zu", segmentIndex, opIndex, opBufferAccesses[opIndex].size());
    }

    NnUint nUniformBuffers = 0;
    NnUint nStorageBuffers = 0;
    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        if (isVulkanControlOp(segmentConfig->ops[opIndex].code)) {
            vk::DescriptorSetLayoutCreateInfo descriptorSetLayoutCreateInfo(
                vk::DescriptorSetLayoutCreateFlags(),
                0,
                nullptr
            );
            descriptorSetLayouts[opIndex] = context->device.createDescriptorSetLayout(descriptorSetLayoutCreateInfo);
            continue;
        }
        std::vector<NnOpBufferAccess> &accesses = opBufferAccesses[opIndex];
        std::vector<vk::DescriptorSetLayoutBinding> descriptorSetLayoutBindings(accesses.size());
        for (NnUint i = 0; i < accesses.size(); i++) {
            vk::DescriptorType descriptorType = toDescriptorType(accesses[i].buffer);
            descriptorSetLayoutBindings[i] = vk::DescriptorSetLayoutBinding(
                i,
                descriptorType,
                1,
                vk::ShaderStageFlagBits::eCompute
            );
            if (descriptorType == vk::DescriptorType::eUniformBuffer)
                nUniformBuffers++;
            else if (descriptorType == vk::DescriptorType::eStorageBuffer)
                nStorageBuffers++;
        }

        vk::DescriptorSetLayoutCreateInfo descriptorSetLayoutCreateInfo(
            vk::DescriptorSetLayoutCreateFlags(),
            descriptorSetLayoutBindings.size(),
            descriptorSetLayoutBindings.data()
        );
        vk::DescriptorSetLayout descriptorSetLayout = context->device.createDescriptorSetLayout(descriptorSetLayoutCreateInfo);

        descriptorSetLayouts[opIndex] = descriptorSetLayout;
    }

    std::vector<vk::DescriptorPoolSize> descriptorPoolSizes;
    if (nStorageBuffers > 0)
        descriptorPoolSizes.push_back(vk::DescriptorPoolSize(vk::DescriptorType::eStorageBuffer, nStorageBuffers));
    if (nUniformBuffers > 0)
        descriptorPoolSizes.push_back(vk::DescriptorPoolSize(vk::DescriptorType::eUniformBuffer, nUniformBuffers));
    if (descriptorPoolSizes.empty())
        descriptorPoolSizes.push_back(vk::DescriptorPoolSize(vk::DescriptorType::eUniformBuffer, 1));

    vk::DescriptorPoolCreateInfo descriptorPoolCreateInfo(
        vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        segmentConfig->nOps,
        descriptorPoolSizes.size(),
        descriptorPoolSizes.data()
    );
    descriptorPool = context->device.createDescriptorPool(descriptorPoolCreateInfo);

    vk::DescriptorSetAllocateInfo descriptorSetAllocInfo(descriptorPool, descriptorSetLayouts.size(), descriptorSetLayouts.data());
    descriptorSets = context->device.allocateDescriptorSets(descriptorSetAllocInfo);

    std::vector<vk::WriteDescriptorSet> writeDescriptorSets(nUniformBuffers + nStorageBuffers);
    std::vector<vk::DescriptorBufferInfo> bufferInfos(nUniformBuffers + nStorageBuffers);
    NnUint writeDescriptorSetIndex = 0;
    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        if (isVulkanControlOp(segmentConfig->ops[opIndex].code)) {
            continue;
        }
        std::vector<NnOpBufferAccess> &accesses = opBufferAccesses[opIndex];
        for (NnUint i = 0; i < accesses.size(); i++) {
            NnVulkanBuffer *buffer = accesses[i].buffer;
            bufferInfos[writeDescriptorSetIndex] = vk::DescriptorBufferInfo(
                buffer->deviceBuffer,
                0,
                buffer->bufferSize
            );
            vk::DescriptorType descriptorType = toDescriptorType(buffer);
            writeDescriptorSets[writeDescriptorSetIndex] = vk::WriteDescriptorSet(
                descriptorSets[opIndex],
                i,
                0,
                1,
                descriptorType,
                nullptr,
                &bufferInfos.data()[writeDescriptorSetIndex],
                nullptr
            );
            writeDescriptorSetIndex++;
        }
    }

    context->device.updateDescriptorSets(writeDescriptorSets, nullptr);

    pipelineCache = context->device.createPipelineCache(vk::PipelineCacheCreateInfo());

    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        if (isVulkanControlOp(segmentConfig->ops[opIndex].code)) {
            continue;
        }
        vk::PipelineLayoutCreateInfo pipelineLayoutCreateInfo(vk::PipelineLayoutCreateFlags(), 1, &descriptorSetLayouts[opIndex]);
        pipelineLayouts[opIndex] = context->device.createPipelineLayout(pipelineLayoutCreateInfo);

        pipelines[opIndex] = createComputePipeline(context, pipelineCache, pipelineLayouts[opIndex], shaderCreateInfos[opIndex]);
        if (smallKMatmulShaderModules[opIndex]) {
            smallKMatmulPipelines[opIndex] = createComputePipeline(
                context,
                pipelineCache,
                pipelineLayouts[opIndex],
                smallKMatmulShaderCreateInfos[opIndex]
            );
        }
    }

    fence = context->device.createFence(vk::FenceCreateInfo());

    vk::CommandBufferAllocateInfo commandBufferAllocInfo(context->commandPool, vk::CommandBufferLevel::ePrimary, 1);
    const std::vector<vk::CommandBuffer> cmdBuffers = context->device.allocateCommandBuffers(commandBufferAllocInfo);
    commandBuffer = cmdBuffers.front();

    resolveBuffersToSync(buffersToSync, opBufferAccesses);
    computeResourcesReady = true;
}

// Tear down everything initComputeResources() built. The caller must make the
// device idle first; refreshPointers() does that before rebuilding.
void NnVulkanDeviceSegment::destroyComputeResources() {
    if (commandBuffer) {
        context->device.freeCommandBuffers(context->commandPool, 1, &commandBuffer);
        commandBuffer = vk::CommandBuffer();
    }
    if (descriptorPool) {
        context->device.destroyDescriptorPool(descriptorPool);
        descriptorPool = vk::DescriptorPool();
    }
    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        if (smallKMatmulPipelines[opIndex]) {
            context->device.destroyPipeline(smallKMatmulPipelines[opIndex]);
            smallKMatmulPipelines[opIndex] = vk::Pipeline();
        }
        if (pipelines[opIndex]) {
            context->device.destroyPipeline(pipelines[opIndex]);
            pipelines[opIndex] = vk::Pipeline();
        }
        if (pipelineLayouts[opIndex]) {
            context->device.destroyPipelineLayout(pipelineLayouts[opIndex]);
            pipelineLayouts[opIndex] = vk::PipelineLayout();
        }
    }
    if (fence) {
        context->device.destroyFence(fence);
        fence = vk::Fence();
    }
    if (pipelineCache) {
        context->device.destroyPipelineCache(pipelineCache);
        pipelineCache = vk::PipelineCache();
    }
    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        if (descriptorSetLayouts[opIndex]) {
            context->device.destroyDescriptorSetLayout(descriptorSetLayouts[opIndex]);
            descriptorSetLayouts[opIndex] = vk::DescriptorSetLayout();
        }
        if (smallKMatmulShaderModules[opIndex]) {
            context->device.destroyShaderModule(smallKMatmulShaderModules[opIndex]);
            smallKMatmulShaderModules[opIndex] = vk::ShaderModule();
        }
        if (shaderModules[opIndex]) {
            context->device.destroyShaderModule(shaderModules[opIndex]);
            shaderModules[opIndex] = vk::ShaderModule();
        }
    }
    descriptorSets.clear();
    descriptorSets.resize(segmentConfig->nOps);
    buffersToSync.assign(segmentConfig->nOps, std::vector<NnVulkanBuffer *>());
    computeResourcesReady = false;
    commandBufferDirty = true;
    lastBatchSize = 0u;
}

// True when the pipeline set no longer matches the buffers / quantization types
// the segment is supposed to run on. convertKvBufferPair() swaps buffers and
// changes element types, so a refresh has to rebuild in that case.
bool NnVulkanDeviceSegment::computeResourceSignatureChanged() const {
    if (!computeResourcesReady) return true;
    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
        if (isVulkanControlOp(opConfig->code)) continue;
        const NnSize3D inputSize = resolveShaderLogicalSize(data, &opConfig->input);
        const NnSize3D outputSize = resolveShaderLogicalSize(data, &opConfig->output);
        if (inputSize.floatType != opInputTypes[opIndex] || outputSize.floatType != opOutputTypes[opIndex])
            return true;
        std::vector<NnOpBufferAccess> accesses;
        buildShaderLayout(accesses, data, segmentData.get(), opIndex, opConfig);
        if (accesses.size() != opBoundBuffers[opIndex].size()) return true;
        for (size_t i = 0; i < accesses.size(); ++i) {
            if (accesses[i].buffer != opBoundBuffers[opIndex][i]) return true;
        }
    }
    return false;
}

NnVulkanDeviceSegment::~NnVulkanDeviceSegment() {
    context->device.waitIdle();
    destroyComputeResources();
    VULKAN_TRACE("Destroyed segment");
}


void NnVulkanDeviceSegment::loadWeight(NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight) {
    assert(opIndex < segmentConfig->nOps);
    assert(offset + nBytes <= segmentConfig->ops[opIndex].weightSize.nBytes);
    NnVulkanBuffer *buffer = segmentData->resolveOpWeightVulkanBuffer(opIndex);
    buffer->write(weight, offset, nBytes);
}


void NnVulkanDeviceSegment::setPartitionPlan(const NnUnevenPartitionPlan *plan) {
    if (ownerDevice != nullptr) {
        ownerDevice->setPartitionPlan(plan);
    } else if (data != nullptr) {
        data->setPartitionPlan(plan);
    }
    refreshPointers();
}


bool NnVulkanDeviceSegment::exportLayerKvRow(
    NnUint layerIndex,
    NnUint position,
    NnUint kvDim,
    std::vector<float> &kRow,
    std::vector<float> &vRow,
    NnUint rangeStart,
    NnUint rangeLen) {
    const bool partial = rangeLen != 0u;
    const NnUint outDim = partial ? rangeLen : kvDim;
    kRow.assign(outDim, 0.0f);
    vRow.assign(outDim, 0.0f);
    if (data == nullptr || segmentConfig == nullptr || kvDim == 0u || outDim == 0u) return false;
    if (partial && rangeStart + rangeLen > kvDim) return false;

    bool readAny = false;
    for (NnUint i = 0; i < segmentConfig->nOps; ++i) {
        const NnOpConfig &op = segmentConfig->ops[i];
        if (op.code != OP_MULTIHEAD_ATT || op.index != layerIndex) continue;
        const auto *cfg = (const NnMultiHeadAttOpConfig *)op.config;
        if (cfg == nullptr) continue;

        // Full KV row width: quantized caches use the planner's kvStride and the
        // legacy path falls back to kvDim0 for buffers allocated per node.
        const NnUint kvWidthFull = (cfg->kvStride != 0u) ? cfg->kvStride : cfg->kvDim0;

        auto readOne = [&](NnUint bufIdx, std::vector<float> &dstRow, const char *tag) {
            if (bufIdx >= data->getBufferCount()) return;
            const NnSize3D *bSize = data->getBufferSize(bufIdx);
            if (bSize == nullptr || bSize->x == 0u || bSize->y == 0u) return;
            const NnFloatType bType = bSize->floatType;
            const bool quantCache = isKvQuantFloatType(bType);
            if (!quantCache && bType != F_32) return;
            if (position >= cfg->seqLen) return;

            const NnUint srcStart = partial ? rangeStart : cfg->kvStart;
            const NnUint dstStart = partial ? 0u : cfg->kvStart;
            const NnUint needLen = partial ? rangeLen : cfg->kvDim0;
            if (dstStart >= dstRow.size() || needLen == 0u) return;
            // Quantized K caches are per-slot byte layouts, so bound reads by the
            // KV row width instead of the raw buffer extent.
            const bool isKCache = (bufIdx == cfg->keyCacheBufferIndex);
            const NnUint srcAvail = (quantCache && isKCache)
                ? (kvWidthFull > srcStart ? kvWidthFull - srcStart : 0u)
                : (bSize->x > srcStart ? bSize->x - srcStart : 0u);
            const NnUint dstAvail = (NnUint)dstRow.size() - dstStart;
            const NnUint readLen = std::min(needLen, std::min(srcAvail, dstAvail));
            if (readLen == 0u) return;

            context->device.waitIdle();
            NnVulkanBuffer *buffer = data->resolveBufferByIndex(bufIdx);
            if (bType == F_32) {
                const NnSize offset = ((NnSize)position * (NnSize)bSize->x + (NnSize)srcStart) * sizeof(float);
                buffer->read((NnByte *)(dstRow.data() + dstStart), offset, (NnSize)readLen * sizeof(float));
            } else if (isKCache) {
                // K: per-slot [meta][sealed SoA groups][FP32 residual], slot 0.
                const NnSize perSlotBytes = (NnSize)bSize->x;
                const NnSize groupBytes = kvCacheKGroupBytes(bType, kvWidthFull);
                const NnSize residualBytes = kvCacheKResidualBytes(kvWidthFull);
                if (perSlotBytes <= kvCacheKMetaBytes() + residualBytes) return;
                const NnUint nGroups = (NnUint)((perSlotBytes - kvCacheKMetaBytes() - residualBytes) / groupBytes);
                const NnUint sealed = (ownerDevice != nullptr)
                    ? ownerDevice->getKvKSealedThrough(bufIdx, 0u) : 0u;
                if (position < sealed) {
                    // Sealed token: read the owning group only and dequantize the
                    // single row on the host.
                    std::vector<NnByte> groupScratch((size_t)groupBytes);
                    buffer->read(groupScratch.data(),
                        (NnSize)kvCacheKMetaBytes() + (NnSize)(position / KV_QUANT_GROUP_SIZE) * groupBytes,
                        groupBytes);
                    dequantizeKRowFromGroup(
                        bType, groupScratch.data(), kvWidthFull,
                        srcStart, readLen, position % KV_QUANT_GROUP_SIZE,
                        dstRow.data() + dstStart);
                } else {
                    const NnSize offset = (NnSize)kvCacheKMetaBytes() + (NnSize)nGroups * groupBytes
                        + (NnSize)(position % KV_QUANT_GROUP_SIZE) * (NnSize)kvWidthFull * sizeof(float)
                        + (NnSize)srcStart * sizeof(float);
                    buffer->read((NnByte *)(dstRow.data() + dstStart), offset, (NnSize)readLen * sizeof(float));
                }
            } else {
                // V: one quantized block row per token.
                if ((srcStart % KV_QUANT_GROUP_SIZE) != 0u || (readLen % KV_QUANT_GROUP_SIZE) != 0u)
                    throw std::runtime_error("Vulkan KV export requires 32-aligned V channel ranges");
                const NnSize rowBytes = getBytes(bType, kvWidthFull);
                const NnSize blockBytes = (bType == F_Q4_KV) ? sizeof(NnBlockQ4Kv) : sizeof(NnBlockQ2Kv);
                std::vector<NnByte> rowScratch((size_t)((readLen / KV_QUANT_GROUP_SIZE) * blockBytes));
                buffer->read(rowScratch.data(),
                    (NnSize)position * rowBytes + (NnSize)(srcStart / KV_QUANT_GROUP_SIZE) * blockBytes,
                    (NnSize)rowScratch.size());
                if (bType == F_Q4_KV)
                    dequantizeQ4KvVToF32((const NnBlockQ4Kv *)rowScratch.data(), dstRow.data() + dstStart, readLen, 1u, 0u);
                else
                    dequantizeQ2KvVToF32((const NnBlockQ2Kv *)rowScratch.data(), dstRow.data() + dstStart, readLen, 1u, 0u);
            }
            readAny = true;

            if (envFlagEnabled("EDGEVISOR_MIGRATION_VERBOSE_LOG")) {
                std::printf("🧩 [kv-export-gpu] node=%u seg=%u layer=%u pos=%u %sBuf=%u srcRange=[%u,%u) dstRange=[%u,%u) partial=%u\n",
                    (unsigned)(data ? data->getNodeIndex() : 0u),
                    (unsigned)segmentIndex,
                    (unsigned)layerIndex,
                    (unsigned)position,
                    tag,
                    (unsigned)bufIdx,
                    (unsigned)srcStart,
                    (unsigned)(srcStart + readLen),
                    (unsigned)dstStart,
                    (unsigned)(dstStart + readLen),
                    partial ? 1u : 0u);
                std::fflush(stdout);
            }
        };

        readOne(cfg->keyCacheBufferIndex, kRow, "k");
        readOne(cfg->valueCacheBufferIndex, vRow, "v");
    }
    return readAny;
}

bool NnVulkanDeviceSegment::applyTransferredKvRow(
    NnUint layerIndex,
    NnUint position,
    const std::vector<float> &kRow,
    const std::vector<float> &vRow,
    NnUint rangeStart,
    NnUint rangeLen) {
    if (data == nullptr || segmentConfig == nullptr) return false;
    if (kRow.empty() || vRow.empty() || kRow.size() != vRow.size()) return false;
    if (rangeLen != 0u && rangeLen != kRow.size()) return false;

    bool wroteAny = false;
    for (NnUint i = 0; i < segmentConfig->nOps; ++i) {
        const NnOpConfig &op = segmentConfig->ops[i];
        if (op.code != OP_MULTIHEAD_ATT || op.index != layerIndex) continue;
        const auto *cfg = (const NnMultiHeadAttOpConfig *)op.config;
        if (cfg == nullptr) continue;

        const NnUint kvWidthFull = (cfg->kvStride != 0u) ? cfg->kvStride : cfg->kvDim0;

        auto writeOne = [&](NnUint bufIdx, const std::vector<float> &srcRow, const char *tag) {
            if (bufIdx >= data->getBufferCount()) return;
            const NnSize3D *bSize = data->getBufferSize(bufIdx);
            if (bSize == nullptr || bSize->x == 0u || bSize->y == 0u) return;
            const NnFloatType bType = bSize->floatType;
            const bool quantCache = isKvQuantFloatType(bType);
            if (!quantCache && bType != F_32) return;
            if (position >= cfg->seqLen) return;

            const bool isPartial = rangeLen != 0u;
            const NnUint dstStart = isPartial ? rangeStart : cfg->kvStart;
            const NnUint srcStart = isPartial ? 0u : cfg->kvStart;
            const NnUint needLen = isPartial ? rangeLen : cfg->kvDim0;
            if (srcStart >= srcRow.size() || needLen == 0u) return;
            // Quantized K caches are per-slot byte layouts, so bound writes by
            // the KV row width instead of the raw buffer extent.
            const bool isKCache = (bufIdx == cfg->keyCacheBufferIndex);
            const NnUint dstAvail = (quantCache && isKCache)
                ? (kvWidthFull > dstStart ? kvWidthFull - dstStart : 0u)
                : (bSize->x > dstStart ? bSize->x - dstStart : 0u);
            const NnUint writeLen = std::min(needLen, std::min((NnUint)srcRow.size() - srcStart, dstAvail));
            if (writeLen == 0u) return;

            context->device.waitIdle();
            NnVulkanBuffer *buffer = data->resolveBufferByIndex(bufIdx);
            if (bType == F_32) {
                const NnSize offset = ((NnSize)position * (NnSize)bSize->x + (NnSize)dstStart) * sizeof(float);
                buffer->write((const NnByte *)(srcRow.data() + srcStart), offset, (NnSize)writeLen * sizeof(float));
                wroteAny = true;
            } else if (isKCache) {
                // K: read the seal cursor, unseal the owning group on rollback,
                // drop the row into the FP32 residual window and re-seal once the
                // group is complete. Slot 0.
                const NnSize perSlotBytes = (NnSize)bSize->x;
                const NnSize groupBytes = kvCacheKGroupBytes(bType, kvWidthFull);
                const NnSize residualBytes = kvCacheKResidualBytes(kvWidthFull);
                if (perSlotBytes <= kvCacheKMetaBytes() + residualBytes) return;
                const NnUint nGroups = (NnUint)((perSlotBytes - kvCacheKMetaBytes() - residualBytes) / groupBytes);
                const NnUint g = position / KV_QUANT_GROUP_SIZE;
                if (g >= nGroups) throw std::runtime_error("Vulkan KV apply position exceeds cache groups");

                const NnSize groupsOffset = (NnSize)kvCacheKMetaBytes() + (NnSize)nGroups * groupBytes;
                NnUint sealed = (ownerDevice != nullptr) ? ownerDevice->getKvKSealedThrough(bufIdx, 0u) : 0u;
                if (position < sealed) {
                    // Rollback: dequantize all 32 token rows of the group back
                    // into the residual window, then rewind the cursor.
                    std::vector<NnByte> groupScratch((size_t)groupBytes);
                    buffer->read(groupScratch.data(),
                        (NnSize)kvCacheKMetaBytes() + (NnSize)g * groupBytes, groupBytes);
                    std::vector<float> groupRows((size_t)KV_QUANT_GROUP_SIZE * kvWidthFull, 0.0f);
                    convertKGroupKvToF32(bType, groupScratch.data(), kvWidthFull,
                        groupRows.data(), kvWidthFull, kvWidthFull, KV_QUANT_GROUP_SIZE);
                    buffer->write((const NnByte *)groupRows.data(), groupsOffset, (NnSize)groupRows.size() * sizeof(float));
                    sealed = g * KV_QUANT_GROUP_SIZE;
                }

                buffer->write((const NnByte *)(srcRow.data() + srcStart),
                    groupsOffset + (NnSize)(position % KV_QUANT_GROUP_SIZE) * (NnSize)kvWidthFull * sizeof(float)
                        + (NnSize)dstStart * sizeof(float),
                    (NnSize)writeLen * sizeof(float));

                if ((position % KV_QUANT_GROUP_SIZE) == (KV_QUANT_GROUP_SIZE - 1u)) {
                    std::vector<float> groupRows((size_t)KV_QUANT_GROUP_SIZE * kvWidthFull, 0.0f);
                    buffer->read((NnByte *)groupRows.data(), groupsOffset, (NnSize)groupRows.size() * sizeof(float));
                    std::vector<NnByte> groupDst((size_t)groupBytes);
                    if (bType == F_Q4_KV)
                        sealKGroupF32ToQ4Kv(groupRows.data(), kvWidthFull, groupDst.data(), kvWidthFull, 0u, kvWidthFull);
                    else
                        sealKGroupF32ToQ2Kv(groupRows.data(), kvWidthFull, groupDst.data(), kvWidthFull, 0u, kvWidthFull);
                    buffer->write(groupDst.data(), (NnSize)kvCacheKMetaBytes() + (NnSize)g * groupBytes, groupBytes);
                    sealed = (g + 1u) * KV_QUANT_GROUP_SIZE;
                }
                const std::uint32_t sealedWord = (std::uint32_t)sealed;
                buffer->write((const NnByte *)&sealedWord, 0u, sizeof(sealedWord));
                if (ownerDevice != nullptr) ownerDevice->setKvKSealedThrough(bufIdx, 0u, sealed);
                wroteAny = true;
            } else {
                // V: quantize the row into 32-channel blocks.
                if ((dstStart % KV_QUANT_GROUP_SIZE) != 0u || (writeLen % KV_QUANT_GROUP_SIZE) != 0u)
                    throw std::runtime_error("Vulkan KV apply requires 32-aligned V channel ranges");
                const NnSize rowBytes = getBytes(bType, kvWidthFull);
                const NnSize blockBytes = (bType == F_Q4_KV) ? sizeof(NnBlockQ4Kv) : sizeof(NnBlockQ2Kv);
                std::vector<float> rowCopy(srcRow.begin() + srcStart, srcRow.begin() + srcStart + writeLen);
                std::vector<NnByte> rowScratch((size_t)((writeLen / KV_QUANT_GROUP_SIZE) * blockBytes));
                if (bType == F_Q4_KV)
                    quantizeF32ToQ4KvV(rowCopy.data(), (NnBlockQ4Kv *)rowScratch.data(), writeLen, 1u, 0u);
                else
                    quantizeF32ToQ2KvV(rowCopy.data(), (NnBlockQ2Kv *)rowScratch.data(), writeLen, 1u, 0u);
                buffer->write(rowScratch.data(),
                    (NnSize)position * rowBytes + (NnSize)(dstStart / KV_QUANT_GROUP_SIZE) * blockBytes,
                    (NnSize)rowScratch.size());
                wroteAny = true;
            }

            if (envFlagEnabled("EDGEVISOR_MIGRATION_VERBOSE_LOG")) {
                std::printf("🧩 [kv-write-gpu] node=%u seg=%u layer=%u pos=%u %sBuf=%u srcRange=[%u,%u) dstRange=[%u,%u) partial=%u\n",
                    (unsigned)(data ? data->getNodeIndex() : 0u),
                    (unsigned)segmentIndex,
                    (unsigned)layerIndex,
                    (unsigned)position,
                    tag,
                    (unsigned)bufIdx,
                    (unsigned)srcStart,
                    (unsigned)(srcStart + writeLen),
                    (unsigned)dstStart,
                    (unsigned)(dstStart + writeLen),
                    isPartial ? 1u : 0u);
                std::fflush(stdout);
            }
        };

        writeOne(cfg->keyCacheBufferIndex, kRow, "k");
        writeOne(cfg->valueCacheBufferIndex, vRow, "v");
    }
    return wroteAny;
}

// Builds the per-batch K seal cursor the quantized shift shaders consume. The
// rule matches the shader exactly: a token at or past the cursor appends to the
// residual ring and advances the cursor by 32 when it completes a group; a token
// before the cursor unseals that group and rewinds the cursor to its start.
// `sealedThrough` is advanced in place so callers can persist the post-batch
// cursor for the next forward.
static void buildKvCursorBefore(
    const NnShiftOpCodeConfig *config,
    const std::vector<NnUint> &positions,
    const std::vector<NnUint> &slots,
    std::vector<NnUint> &sealedThrough,
    std::vector<NnUint> &cursorBefore
) {
    cursorBefore.resize(positions.size());
    std::vector<NnUint> cursor = sealedThrough;
    for (size_t b = 0; b < positions.size(); ++b) {
        const NnUint slot = (config->kvSlotStride == 0u) ? 0u : slots[b];
        NnUint &cur = cursor[slot];
        const NnUint pos = positions[b];
        cursorBefore[b] = cur;
        if (pos < cur) cur = (pos / KV_QUANT_GROUP_SIZE) * KV_QUANT_GROUP_SIZE;
        if ((pos % KV_QUANT_GROUP_SIZE) == (KV_QUANT_GROUP_SIZE - 1u))
            cur = ((pos / KV_QUANT_GROUP_SIZE) + 1u) * KV_QUANT_GROUP_SIZE;
    }
    sealedThrough = cursor;
}

void NnVulkanDeviceSegment::refreshPointers() {
    if (data == nullptr || segmentConfig == nullptr || segmentData == nullptr) return;
    const NnUnevenPartitionPlan *plan = (ownerDevice != nullptr) ? ownerDevice->getPartitionPlan() : data->getPartitionPlan();
    data->setPartitionPlan(plan);
    const NnUint nodeIndex = data->getNodeIndex();

    // A KV buffer conversion (convertKvBufferPair) replaces the NnVulkanBuffer
    // objects and changes element types, which invalidates every descriptor
    // set, pipeline layout and specialization constant built from them.
    if (computeResourceSignatureChanged()) {
        context->device.waitIdle();
        destroyComputeResources();
        initComputeResources(bufferFactory);
    }

    auto getSplitStart = [&](NnSliceTag tag, NnUint *outStart) -> bool {
        if (plan == nullptr || outStart == nullptr) return false;
        switch (tag) {
            case NN_SLICE_VOCAB:
                if (plan->vocabSplit.starts) { *outStart = plan->vocabSplit.starts[nodeIndex]; return true; }
                return false;
            case NN_SLICE_FFN:
                if (plan->ffnSplit.starts) { *outStart = plan->ffnSplit.starts[nodeIndex]; return true; }
                return false;
            case NN_SLICE_DIM:
                if (plan->dimSplit.starts) { *outStart = plan->dimSplit.starts[nodeIndex]; return true; }
                return false;
            case NN_SLICE_HEAD:
                if (plan->headSplit.starts) { *outStart = plan->headSplit.starts[nodeIndex]; return true; }
                return false;
            case NN_SLICE_KV_HEAD:
                if (plan->kvHeadSplit.starts) { *outStart = plan->kvHeadSplit.starts[nodeIndex]; return true; }
                return false;
            default:
                return false;
        }
    };

    auto findRmsNormColSize = [&](NnUint fromOpIndex, const NnSize3D &inputSizeNow) -> NnUint {
        for (NnUint j = fromOpIndex + 1u; j < segmentConfig->nOps && j < fromOpIndex + 8u; ++j) {
            NnOpConfig *c = &segmentConfig->ops[j];
            if (c->code != OP_RMS_NORM) continue;
            if (c->weightSize.x == 0u) continue;
            if (inputSizeNow.x % c->weightSize.x != 0u) continue;
            return c->weightSize.x;
        }
        return 0u;
    };

    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; ++opIndex) {
        NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
        if (isVulkanControlOp(opConfig->code)) continue;

        std::vector<NnVulkanBatchInfo> batchInfo = buildBatchInfo(opConfig, data, netExecution->nBatches);
        NnVulkanBuffer *batchInfoBuffer = segmentData->resolveOpBatchInfoVulkanBuffer(opIndex);
        batchInfoBuffer->write((NnByte *)batchInfo.data());

        NnSize3D inputSize = resolveShaderLogicalSize(data, &opConfig->input);
        NnSize3D outputSize = resolveShaderLogicalSize(data, &opConfig->output);
        if (opConfig->code == OP_CAST &&
            opConfig->output.type == PNTR_BATCHED_SLICE &&
            inputSize.x != outputSize.x) {
            outputSize = size3D(outputSize.floatType, outputSize.z, outputSize.y, inputSize.x);
        }

        if ((opConfig->code == OP_MUL || opConfig->code == OP_SILU_MUL) && opConfig->config != nullptr) {
            auto *cfg = (NnMulOpCodeConfig *)opConfig->config;
            if (const NnSize3D *multSize = data->getBufferSize(cfg->multiplierBufferIndex)) {
                cfg->multiplierRowStride = multSize->x;
            }
        }

        // Quantized K caches encode the per-slot byte stride in kvSlotStride;
        // re-derive it after a buffer conversion changed the per-slot layout
        // size. F_32 caches keep the element stride set by the planner.
        if (opConfig->code == OP_SHIFT && opConfig->config != nullptr &&
            opConfig->output.source == SRC_BUFFER &&
            isKvQuantFloatType(outputSize.floatType)) {
            auto *shiftCfgSync = (NnShiftOpCodeConfig *)opConfig->config;
            if (shiftCfgSync->kvRole == (NnUint)KV_ROLE_K) {
                if (const NnSize3D *kSize = data->getBufferSize(opConfig->output.pointerIndex))
                    shiftCfgSync->kvSlotStride = (NnUint)kSize->x;
            }
        }

        if (plan != nullptr && opConfig->config != nullptr) {
            if (opConfig->code == OP_MULTIHEAD_ATT) {
                auto *cfg = (NnMultiHeadAttOpConfig *)opConfig->config;
                const bool fullAttBuffer =
                    opConfig->input.type == PNTR_BATCHED_SLICE ||
                    opConfig->output.type == PNTR_BATCHED_SLICE;
                if (plan->headSplit.starts && plan->headSplit.lengths) {
                    cfg->nHeads0 = plan->headSplit.lengths[nodeIndex];
                    cfg->qSliceD0 = cfg->nHeads0 * cfg->headDim;
                    if (fullAttBuffer) {
                        cfg->qStart = plan->headSplit.starts[nodeIndex] * cfg->headDim;
                        cfg->qStride = cfg->nHeads * cfg->headDim;
                    } else {
                        cfg->qStart = 0u;
                        cfg->qStride = cfg->qSliceD0;
                    }
                }
                if (plan->kvHeadSplit.starts && plan->kvHeadSplit.lengths) {
                    const NnUint kvHeads0 = plan->kvHeadSplit.lengths[nodeIndex];
                    cfg->kvDim0 = kvHeads0 * cfg->headDim;
                    if (fullAttBuffer) {
                        cfg->kvStart = plan->kvHeadSplit.starts[nodeIndex] * cfg->headDim;
                        cfg->kvStride = cfg->nKvHeads * cfg->headDim;
                    } else {
                        cfg->kvStart = 0u;
                        cfg->kvStride = cfg->kvDim0;
                    }
                }
            } else if (opConfig->code == OP_SHIFT) {
                auto *cfg = (NnShiftOpCodeConfig *)opConfig->config;
                if (cfg->dstRowStride != 0u && cfg->dstColStartUnit != 0u &&
                    plan->kvHeadSplit.starts && plan->kvHeadSplit.lengths) {
                    cfg->dstColStart = plan->kvHeadSplit.starts[nodeIndex] * cfg->dstColStartUnit;
                }
            } else if (opConfig->code == OP_MATMUL) {
                auto *cfg = (NnMatmulOpConfig *)opConfig->config;
                if (cfg->view == 1u && cfg->outSliceTag != NN_SLICE_AUTO && cfg->outStartUnit != 0u) {
                    NnUint st = 0u;
                    if (getSplitStart(cfg->outSliceTag, &st)) {
                        cfg->outStart = st * cfg->outStartUnit;
                        if (cfg->outResidentStart != 0u && cfg->outStart >= cfg->outResidentStart) {
                            cfg->outStart -= cfg->outResidentStart;
                        }
                    }
                }
                if (cfg->view == 2u && cfg->inSliceTag != NN_SLICE_AUTO && cfg->inStartUnit != 0u) {
                    NnUint st = 0u;
                    if (getSplitStart(cfg->inSliceTag, &st)) {
                        cfg->inStart = st * cfg->inStartUnit;
                        if (cfg->inResidentStart != 0u && cfg->inStart >= cfg->inResidentStart) {
                            cfg->inStart -= cfg->inResidentStart;
                        }
                    }
                }
                if (cfg->aView.sizeX != 0u) cfg->aView.sizeX = inputSize.x;
                if (cfg->cView.sizeX != 0u) cfg->cView.sizeX = outputSize.x;
            } else if (opConfig->code == OP_MUL || opConfig->code == OP_SILU_MUL) {
                auto *cfg = (NnMulOpCodeConfig *)opConfig->config;
                if (plan->ffnSplit.starts && plan->ffnSplit.lengths && cfg->view.sizeX != 0u) {
                    cfg->view.offset = plan->ffnSplit.starts[nodeIndex];
                    cfg->view.sizeX = plan->ffnSplit.lengths[nodeIndex];
                    cfg->view.strideX = 1u;
                }
            } else if (opConfig->code == OP_INV_RMS) {
                auto *cfg = (NnInvRmsOpConfig *)opConfig->config;
                const NnUint colSize = findRmsNormColSize(opIndex, inputSize);
                if (colSize != 0u && inputSize.x % colSize == 0u) {
                    const NnUint newCols = inputSize.x / colSize;
                    if (outputSize.x >= newCols && newCols != 0u) cfg->nColumns = newCols;
                }
            } else if (opConfig->code == OP_RMS_NORM) {
                auto *cfg = (NnRmsNormOpConfig *)opConfig->config;
                const NnUint colSize = opConfig->weightSize.x;
                if (colSize != 0u && inputSize.x % colSize == 0u) {
                    const NnUint newCols = inputSize.x / colSize;
                    if (newCols != 0u) cfg->nColumns = newCols;
                }
            } else if (opConfig->code == OP_ROPE) {
                auto *cfg = (NnRopeOpConfig *)opConfig->config;
                if (cfg->isQ == 1u) cfg->slice.qDim0 = inputSize.x;
                else cfg->slice.kvDim0 = inputSize.x;
            }
        }

        if (opConfig->configSize > 0) {
            NnVulkanBuffer *configBuffer = segmentData->resolveOpConfigVulkanBuffer(opIndex);
            configBuffer->write(opConfig->config);
        }
    }

    commandBufferDirty = true;
    lastBatchSize = 0u;
    if (ownerDevice != nullptr) {
        planEpochReady.store(ownerDevice->getPlanEpoch(), std::memory_order_release);
    }
}

void NnVulkanDeviceSegment::forward(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize)  {
    // GPU segments are single-threaded; extra executor threads only take part
    // in sync steps (socket partitioning) and must no-op here.
    if (threadIndex != 0) return;

    if (opIndex != 0) {
        // TODO: this is a design problem, executor tries to forward all ops in a segment
        return;
    }

    if (ownerDevice != nullptr) {
        const unsigned int deviceEpoch = ownerDevice->getPlanEpoch();
        const unsigned int readyEpoch = planEpochReady.load(std::memory_order_acquire);
        if (readyEpoch != deviceEpoch) {
            refreshPointers();
            planEpochReady.store(deviceEpoch, std::memory_order_release);
        }
    }

    // TODO: this should be called only after weights loading is done
    copier->tryRelease();

    // TODO: refactor this block
    {
        // PreSync pipes (POS today) are consumed through op config bindings by
        // ROPE/MHA/SHIFT, not necessarily as the primary op input. In PP mode a
        // non-first stage can have sync-only leading segments, so restricting
        // this upload to segment 0/1 leaves the first real Vulkan segment with a
        // stale position buffer and corrupts KV-cache writes during prefill.
        for (NnUint i = 0; i < netConfig->nPreSyncs; i++) {
            NnPreSyncConfig *preSyncConfig = &netConfig->preSyncs[i];
            NnByte *pipeData = netExecution->pipes[preSyncConfig->pipeIndex];
            NnVulkanBuffer *buffer = data->pipes[preSyncConfig->pipeIndex].get();
            buffer->write(pipeData, 0u, buffer->calcSliceSize(batchSize, netConfig->nBatches));
        }

        for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
            NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
            if (opConfig->input.source == SRC_PIPE) {
                NnByte *pipeData = netExecution->pipes[opConfig->input.pointerIndex];
                NnVulkanBuffer *buffer = data->pipes[opConfig->input.pointerIndex].get();
                buffer->write(pipeData, 0u, buffer->calcSliceSize(batchSize, netConfig->nBatches));
            }
        }
    }


    bool hasOnlyControlOps = true;
    for (NnUint i = 0; i < segmentConfig->nOps; ++i) {
        NnOpConfig *opConfig = &segmentConfig->ops[i];
        if (opConfig->code == OP_PLAN_BARRIER) {
            handleVulkanPlanBarrier(ownerDevice, netExecution, segmentConfig, i, batchSize);
        } else if (opConfig->code == OP_PLAN_APPLY) {
            handleVulkanPlanApply(ownerDevice, netExecution, segmentConfig, i);
        } else {
            hasOnlyControlOps = false;
        }
    }
    if (hasOnlyControlOps) {
        return;
    }

    // Quantized K shifts need the per-batch seal cursor, which the host replays
    // from the same rule the shader applies. Positions and slots are already
    // host-authoritative (POS/SLOT pipes), so no device read-back is required.
    for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
        NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
        if (isVulkanControlOp(opConfig->code)) continue;
        if (opConfig->config == nullptr || opConfig->code != OP_SHIFT) continue;
        const NnSize3D inputSize = resolveShaderLogicalSize(data, &opConfig->input);
        const NnSize3D outputSize = resolveShaderLogicalSize(data, &opConfig->output);
        const NnVulkanKvPlan kvPlan = resolveVulkanKvOpPlan(data, opConfig, inputSize, outputSize);
        if (!kvPlan.active || kvPlan.asValue) continue;
        const NnShiftOpCodeConfig *shiftConfig = (const NnShiftOpCodeConfig *)opConfig->config;
        if (opConfig->output.pointerIndex >= data->getBufferCount()) continue;

        const NnSize3D *kSize = data->getBufferSize(opConfig->output.pointerIndex);
        NnVulkanBuffer *kBuffer = data->resolveBufferByIndex(opConfig->output.pointerIndex);
        if (kSize == nullptr || kBuffer == nullptr) continue;
        const NnUint kvSlotCount = (kSize->y != 0u) ? kSize->y : 1u;

        // Freshly allocated Vulkan memory has undefined contents, so the seal
        // cursor is tracked on the host (starting at zero) rather than read
        // back from each slot's meta header.
        std::vector<NnUint> sealedThrough(kvSlotCount, 0u);
        for (NnUint s = 0u; s < kvSlotCount; ++s)
            sealedThrough[s] = (ownerDevice != nullptr)
                ? ownerDevice->getKvKSealedThrough(opConfig->output.pointerIndex, s)
                : 0u;

        // kvSlotStride==0 is the single-slot form: every batch entry lands in
        // slot 0, and the cursor buffer still has to carry the live batch count
        // so the shader's batch loop runs at all.
        std::vector<NnUint> positions(batchSize, 0u);
        std::vector<NnUint> slots(batchSize, 0u);
        const NnByte *posPipe = netExecution->pipes[shiftConfig->indexPipeIndex];
        const NnByte *slotPipe = (shiftConfig->slotPipeIndex < netExecution->nPipes)
            ? netExecution->pipes[shiftConfig->slotPipeIndex]
            : nullptr;
        for (NnUint b = 0u; b < batchSize; ++b) {
            positions[b] = (NnUint)((const float *)posPipe)[b];
            slots[b] = (shiftConfig->kvSlotStride != 0u && slotPipe != nullptr)
                ? (NnUint)((const float *)slotPipe)[b]
                : 0u;
            if (slots[b] >= kvSlotCount) slots[b] = 0u;
        }
        std::vector<NnUint> cursorBefore;
        buildKvCursorBefore(shiftConfig, positions, slots, sealedThrough, cursorBefore);
        // buildKvCursorBefore() advances sealedThrough in place, so it now holds
        // the post-batch cursor: record it for the next forward. This mirrors
        // the value the shader publishes into each slot's meta[0].
        if (ownerDevice != nullptr) {
            for (NnUint s = 0u; s < kvSlotCount; ++s)
                ownerDevice->setKvKSealedThrough(opConfig->output.pointerIndex, s, sealedThrough[s]);
        }

        // The tail word of the cursor buffer carries the live batch count.
        cursorBefore.resize((size_t)netConfig->nBatches + 1u, 0u);
        cursorBefore[netConfig->nBatches] = batchSize;
        NnVulkanBuffer *cursorBuffer = segmentData->resolveOpKvCursorVulkanBuffer(opIndex);
        cursorBuffer->write((const NnByte *)cursorBefore.data(), 0u, sizeof(NnUint) * cursorBefore.size());
    }

    if (lastBatchSize != batchSize || commandBufferDirty) {
        lastBatchSize = batchSize;
        commandBufferDirty = false;
        commandBuffer.begin({ vk::CommandBufferUsageFlags{} });

        for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
            if (isVulkanControlOp(segmentConfig->ops[opIndex].code)) {
                continue;
            }
            std::vector<vk::BufferMemoryBarrier> memoryBarriers;
            for (NnVulkanBuffer *buffer : buffersToSync[opIndex]) {
                vk::BufferMemoryBarrier barrier(
                    vk::AccessFlagBits::eShaderWrite,
                    vk::AccessFlagBits::eShaderRead,
                    context->queueFamilyIndex,
                    context->queueFamilyIndex,
                    buffer->deviceBuffer,
                    0,
                    buffer->calcSliceSize(batchSize, netConfig->nBatches)
                );
                memoryBarriers.push_back(barrier);
            }
            if (!memoryBarriers.empty()) {
                commandBuffer.pipelineBarrier(
                    vk::PipelineStageFlagBits::eComputeShader,
                    vk::PipelineStageFlagBits::eComputeShader,
                    vk::DependencyFlags(),
                    nullptr,
                    memoryBarriers,
                    nullptr
                );
                VULKAN_TRACE("Created memory barrier for %zu buffers", memoryBarriers.size());
            }

            NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
            const NnSize3D inputSize = resolveShaderLogicalSize(data, &opConfig->input);
            const NnSize3D outputSize = resolveShaderLogicalSize(data, &opConfig->output);
            const NnVulkanKvPlan kvPlan = resolveVulkanKvOpPlan(data, opConfig, inputSize, outputSize);
            const bool useSmallKMatmul = shouldUseSmallKQ80Q40MatmulPipeline(
                opConfig,
                inputSize,
                outputSize,
                smallKMatmulPipelines[opIndex]
            );
            const char *pipelineName = useSmallKMatmul ? "smallk" : "large";
            commandBuffer.bindPipeline(
                vk::PipelineBindPoint::eCompute,
                useSmallKMatmul ? smallKMatmulPipelines[opIndex] : pipelines[opIndex]
            );
            commandBuffer.bindDescriptorSets(
                vk::PipelineBindPoint::eCompute,
                pipelineLayouts[opIndex],
                0,
                { descriptorSets[opIndex] },
                {}
            );

            const NnUint groupCountX = resolveShaderNumberOfWorkGroupsX(opConfig, inputSize, outputSize, kvPlan);
            // Only the quantized K shift owns one 32-channel block per workgroup
            // and iterates the batch inside the shader. The V shift, the
            // quantized attention (one workgroup per head per batch entry) and
            // every legacy shader dispatch one row per batch entry.
            const bool serialBatchKvShift = kvPlan.active && !kvPlan.asValue && opConfig->code == OP_SHIFT;
            const NnUint groupCountY = serialBatchKvShift ? 1u : batchSize;
            const NnUint groupCountZ = resolveShaderNumberOfWorkGroupsZ(opConfig, inputSize, outputSize);

            if (opConfig->code == OP_MATMUL && vulkanMatmulSelectDebugEnabled()) {
                const NnMatmulOpConfig *matmulConfig = opConfig->config != nullptr
                    ? (const NnMatmulOpConfig *)opConfig->config
                    : nullptr;
                const NnUint kBlocks = resolveQ80BlockCount(inputSize);
                std::printf(
                    "[vulkan][matmul-select] op=%s batchSize=%u kBlocks=%u n=%u view=%u pipeline=%s\n",
                    opConfig->name != nullptr ? opConfig->name : "<unnamed>",
                    (unsigned)batchSize,
                    (unsigned)kBlocks,
                    (unsigned)outputSize.x,
                    (unsigned)(matmulConfig != nullptr ? matmulConfig->view : 0u),
                    pipelineName
                );
                std::fflush(stdout);
            }

            commandBuffer.dispatch(groupCountX, groupCountY, groupCountZ);
            VULKAN_TRACE("Dispatched %s (%d, %d, %d)", opCodeToString(opConfig->code), groupCountX, groupCountY, groupCountZ);
        }
        commandBuffer.end();
    }

    vk::SubmitInfo submitInfo(0, nullptr, nullptr, 1, &commandBuffer);
    context->queue.submit({ submitInfo }, fence);
    assert(context->device.waitForFences({ fence }, true, uint64_t(-1)) == vk::Result::eSuccess);

    context->device.resetFences({ fence });
    VULKAN_TRACE("Forwarded");

    // TODO: refactor this block
    {
        for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
            NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
            if (opConfig->output.source == SRC_PIPE) {
                NnByte *pipeData = netExecution->pipes[opConfig->output.pointerIndex];
                NnVulkanBuffer *buffer = data->pipes[opConfig->output.pointerIndex].get();
                buffer->read(pipeData, 0u, buffer->calcSliceSize(batchSize, netConfig->nBatches));
            }
        }
    }

#if DEBUG_VULKAN_BUFFERS
    NnUint nBuffers = data->buffers.size();
    for (NnUint i = 0; i < nBuffers; i++) {
        NnVulkanBuffer *buffer = data->buffers[i].get();
        printf("[%3d:%3d:%10s] ", segmentIndex, i, buffer->name);
        std::vector<NnByte> data(buffer->bufferSize);
        buffer->read(data.data());
        if (strncmp(buffer->name, "q_", 2) == 0) {
            NnUint nBytes = 32;
            if (buffer->bufferSize < nBytes)
                nBytes = buffer->bufferSize;
            for (NnUint j = 0; j < nBytes; j++)
                printf(" %x", data.data()[j]);
        } else {
            NnUint nNumbers = buffer->bufferSize / sizeof(float);
            if (nNumbers > 16)
                nNumbers = 16;
            float *nums = (float *)data.data();
            for (NnUint j = 0; j < nNumbers; j++)
                printf(" %.4f", nums[j]);
        }
        printf("\n");
    }
#endif
}
