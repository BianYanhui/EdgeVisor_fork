#ifndef NN_VULKAN_HPP
#define NN_VULKAN_HPP

#include <vulkan/vulkan.hpp>
#include <vector>
#include <string>
#include <atomic>
#include <unordered_map>
#include "nn-executor.hpp"
#include "nn-cpu-ops.hpp"

class NnVulkanContext {
public:
    vk::Instance instance;
    vk::PhysicalDevice physicalDevice;
    vk::Device device;
    uint32_t queueFamilyIndex;
    vk::CommandPool commandPool;
    vk::Queue queue;
    NnSize nonCoherentAtomSize;
    NnVulkanContext(const NnUint gpuIndex);
    ~NnVulkanContext();
    std::pair<vk::Buffer, vk::DeviceMemory> createRawBuffer(const uint32_t memoryTypeIndex, const vk::DeviceSize bufferSize, const vk::BufferUsageFlags usageFlags);
};

enum NnVulkanStagingCopierDirection {
    COPY_TO_DEVICE,
    COPY_FROM_DEVICE
};

class NnVulkanStagingCopier {
private:
    NnVulkanContext *context;
    uint32_t memoryTypeIndex;

    vk::DeviceSize allocatedSize;
    vk::Buffer hostBuffer;
    vk::DeviceMemory hostMemory;
    void *hostPointer;
public:
    NnVulkanStagingCopier(NnVulkanContext *context);
    ~NnVulkanStagingCopier();
    void allocate(const NnSize size);
    void copy(NnByte *data, const NnSize size, const NnVulkanStagingCopierDirection direction);
    void executeCopyCommand(vk::Buffer& target, const NnSize offset, const NnSize size, const NnVulkanStagingCopierDirection direction);
    void addCopyCommand(vk::CommandBuffer& commandBuffer, vk::Buffer& target, const NnSize offset, const NnSize size, const NnVulkanStagingCopierDirection direction);
    void tryRelease();
};

class NnVulkanBuffer {
private:
    bool isHostVisible;
    NnVulkanContext *context;
    NnVulkanStagingCopier *copier;
    vk::DeviceMemory deviceMemory;
    NnByte *hostPointer;
public:
    const char *name;
    NnSize bufferSize;
    bool isSliceable;
    vk::Buffer deviceBuffer;
    vk::BufferUsageFlags usageFlags;
    NnVulkanBuffer(NnVulkanContext *context, NnVulkanStagingCopier *copier, const char *name, const NnSize bufferSize, const bool isSliceable, vk::BufferUsageFlags usageFlags, bool fastAccess);
    ~NnVulkanBuffer();
    void write(const NnByte *data);
    void write(const NnByte *data, const NnSize offset, const NnSize size);
    void read(NnByte *data);
    void read(NnByte *data, const NnSize offset, const NnSize size);
    NnSize calcSliceSize(const NnSize nominator, const NnSize denominator);
};

class NnVulkanBufferFactory {
private:
    NnVulkanContext *context;
    NnVulkanStagingCopier *copier;
public:
    NnVulkanBufferFactory(NnVulkanContext *context, NnVulkanStagingCopier *copier);
    std::unique_ptr<NnVulkanBuffer> create(const char *name, const NnSize bufferSize, const bool isSliceable, vk::BufferUsageFlags usageFlags, bool fastAccess);
};

typedef struct {
    NnUint inputOffset;
    NnUint inputSizeX;
    NnUint outputOffset;
    NnUint outputSizeX;
} NnVulkanBatchInfo;

class NnVulkanDeviceData {
private:
    NnNetConfig *netConfig;
    NnNodeConfig *nodeConfig;
public:
    std::vector<std::unique_ptr<NnVulkanBuffer>> pipes;
    std::vector<std::unique_ptr<NnVulkanBuffer>> buffers;
    std::vector<std::unique_ptr<NnVulkanBuffer>> internalBuffers;
    // Buffers replaced by the previous convertKvBufferPair() call. Every segment
    // rebuilt its descriptor sets before this point (the executor refreshes
    // after each conversion), so they are safe to release now.
    std::vector<std::unique_ptr<NnVulkanBuffer>> retiredBuffers;
    NnVulkanDeviceData(NnVulkanBufferFactory *bufferFactory, NnNetConfig *netConfig, NnNodeConfig *nodeConfig);
    ~NnVulkanDeviceData();

    // Releases buffers parked by an earlier convertKvBufferPair().
    void reclaimRetiredBuffers();

    NnSize3D resolveBufferSize(NnPointerConfig *config);
    NnVulkanBuffer *resolvePointerVulkanBuffer(NnPointerConfig *config);
    NnUint resolveBufferBatchOffset(NnPointerConfig *config, NnUint batchIndex, NnUint zIndex);
    NnUint resolveBufferBatchWidth(NnPointerConfig *config);
    NnVulkanBuffer *resolvePipeByIndex(NnUint pipeIndex);
    NnVulkanBuffer *resolveBufferByIndex(NnUint bufferIndex);
    NnUint getBufferCount() const;
    const NnSize3D *getBufferSize(NnUint bufferIndex) const;
    void setPartitionPlan(const NnUnevenPartitionPlan *plan);
    const NnUnevenPartitionPlan *getPartitionPlan() const;
    NnUint getNodeIndex() const;
};

class NnVulkanDevice : public NnDevice {
private:
    NnVulkanContext context;
    NnVulkanStagingCopier copier;
    NnVulkanBufferFactory bufferFactory;
    NnNetConfig *netConfig;
    NnNodeConfig *nodeConfig;
    NnNetExecution *netExecution;
    const NnUnevenPartitionPlan *partitionPlan;
    std::atomic_uint planEpoch{0u};
    std::atomic_uint lastPlanCmdSeqEmitted{0u};
    // Host mirror of each quantized K slot's seal cursor, keyed by
    // (bufferIndex << 32) | slotId. Freshly allocated device memory is not
    // defined, so the cursor is tracked here from zero instead of being read
    // back from the slot's meta header.
    std::unordered_map<unsigned long long, NnUint> kvKSealedThrough;
public:
    NnVulkanDeviceData data;
    NnVulkanDevice(NnUint gpuIndex, NnNetConfig *netConfig, NnNodeConfig *nodeConfig, NnNetExecution *netExecution, const NnUnevenPartitionPlan *partitionPlan = nullptr);
    ~NnVulkanDevice() override;
    NnUint maxNThreads() override;
    NnDeviceSegment *createSegment(NnUint segmentIndex) override;
    void setPartitionPlan(const NnUnevenPartitionPlan *plan);
    const NnUnevenPartitionPlan *getPartitionPlan() const { return partitionPlan; }
    NnUint getKvKSealedThrough(NnUint bufferIndex, NnUint slotId) const;
    void setKvKSealedThrough(NnUint bufferIndex, NnUint slotId, NnUint sealedThrough);
    unsigned int getPlanEpoch() const { return planEpoch.load(std::memory_order_acquire); }
    void setPlanEpoch(unsigned int e) { planEpoch.store(e, std::memory_order_release); }
    unsigned int getLastPlanCmdSeqEmitted() const { return lastPlanCmdSeqEmitted.load(std::memory_order_acquire); }
    void setLastPlanCmdSeqEmitted(unsigned int s) { lastPlanCmdSeqEmitted.store(s, std::memory_order_release); }
    NnUint getNodeIndex() const { return nodeConfig ? nodeConfig->nodeIndex : 0u; }
    // Telemetry hook: blocks until the compute queue is idle, so an op bracketed
    // by two calls measures GPU work rather than just its command-buffer submit.
    // Only used by the [pp-perf] path, which is off unless asked for.
    void synchronize() override;
    // A Vulkan segment also runs every op from the op-0 forward() call (higher
    // indexes return immediately), so the executor must not gate away op 0.
    bool executesWholeSegmentPerForward() const override { return true; }
    bool convertKvBufferPair(
        NnUint kBufferIndex,
        NnUint vBufferIndex,
        const NnSize3D &newKSize,
        const NnSize3D &newVSize,
        NnUint kvWidth,
        NnUint kvSlotCount,
        NnUint filledThrough) override;
};

class NnVulkanDeviceSegmentData {
private:
    NnVulkanDeviceData *data;
    std::vector<NnUint> batchInfoBufferIndex;
    std::vector<NnUint> weightBufferIndex;
    std::vector<NnUint> configBufferIndex;
public:
    // Per-batch K seal cursor (tokens already folded into the group image) used
    // by the quantized shift shaders. The host replays the same rule the shader
    // applies, which keeps every workgroup consistent without a cross-workgroup
    // read of the group image it is writing.
    std::vector<NnUint> kvCursorBufferIndex;
    NnVulkanDeviceSegmentData(NnVulkanBufferFactory *bufferFactory, NnVulkanDeviceData *data, NnSegmentConfig *segmentConfig, NnUint nBatches);
    NnVulkanBuffer *resolveOpBatchInfoVulkanBuffer(NnUint opIndex);
    NnVulkanBuffer *resolveOpWeightVulkanBuffer(NnUint opIndex);
    NnVulkanBuffer *resolveOpConfigVulkanBuffer(NnUint opIndex);
    NnVulkanBuffer *resolveOpKvCursorVulkanBuffer(NnUint opIndex);
};

enum NnOpBufferAccessType {
    ACCESS_IMMUTABLE,
    ACCESS_READONLY,
    ACCESS_READ_WRITE,
};

typedef struct {
    NnOpBufferAccessType type;
    NnVulkanBuffer *buffer;
} NnOpBufferAccess;

class NnVulkanDeviceSegment : public NnDeviceSegment {
private:
    NnVulkanContext *context;
    NnVulkanStagingCopier *copier;
    NnVulkanDeviceData *data;
    NnNetConfig *netConfig;
    NnUint segmentIndex;
    NnSegmentConfig *segmentConfig;
    NnNetExecution *netExecution;
    NnVulkanDevice *ownerDevice;
    NnVulkanBufferFactory *bufferFactory;
    std::unique_ptr<NnVulkanDeviceSegmentData> segmentData;

    std::vector<vk::ShaderModule> shaderModules;
    std::vector<vk::DescriptorSetLayout> descriptorSetLayouts;
    vk::DescriptorPool descriptorPool;
    std::vector<vk::DescriptorSet> descriptorSets;
    vk::Fence fence;
    std::vector<vk::PipelineLayout> pipelineLayouts;
    std::vector<vk::Pipeline> pipelines;
    std::vector<vk::ShaderModule> smallKMatmulShaderModules;
    std::vector<vk::Pipeline> smallKMatmulPipelines;
    vk::PipelineCache pipelineCache;
    vk::CommandBuffer commandBuffer;
    std::vector<std::vector<NnVulkanBuffer *>> buffersToSync;
    // Bound buffer handles / quant types the current pipeline set was built
    // from; a change forces a resource rebuild in refreshPointers().
    std::vector<NnFloatType> opInputTypes;
    std::vector<NnFloatType> opOutputTypes;
    std::vector<std::vector<NnVulkanBuffer *>> opBoundBuffers;
    bool computeResourcesReady;
    NnUint lastBatchSize;
    bool commandBufferDirty;
    std::atomic_uint planEpochReady{0u};

    void initComputeResources(NnVulkanBufferFactory *bufferFactory);
    void destroyComputeResources();
    bool computeResourceSignatureChanged() const;
public:
    NnVulkanDeviceSegment(NnVulkanDevice *ownerDevice, NnVulkanContext *context, NnVulkanStagingCopier *copier, NnVulkanBufferFactory *bufferFactory, NnVulkanDeviceData *data, NnNetConfig *netConfig, NnUint segmentIndex, NnSegmentConfig *segmentConfig, NnNetExecution *netExecution);
    ~NnVulkanDeviceSegment() override;
    NnDevice *getDevice() const override { return ownerDevice; }
    void loadWeight(NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight) override;
    void forward(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) override;
    void setPartitionPlan(const NnUnevenPartitionPlan *plan) override;
    void refreshPointers() override;
    bool exportLayerKvRow(
        NnUint layerIndex,
        NnUint position,
        NnUint kvDim,
        std::vector<float> &kRow,
        std::vector<float> &vRow,
        NnUint rangeStart = 0u,
        NnUint rangeLen = 0u) override;
    bool applyTransferredKvRow(
        NnUint layerIndex,
        NnUint position,
        const std::vector<float> &kRow,
        const std::vector<float> &vRow,
        NnUint rangeStart = 0u,
        NnUint rangeLen = 0u) override;
};

int nnVulkanDeviceCount();
int nnVulkanPreferredDeviceIndex();
std::string nnVulkanDeviceInfo(NnUint gpuIndex);
double nnVulkanProfileGemmMs(NnUint gpuIndex, int n);
double nnVulkanProfileLayerMs(NnUint gpuIndex, unsigned dim, unsigned hiddenDim, unsigned nHeads, unsigned nKvHeads);
unsigned long long nnVulkanDeviceLocalBytes(NnUint gpuIndex);

#endif
