#ifndef LLM_HPP
#define LLM_HPP

#include "nn/nn-core.hpp"
#include "nn/nn-executor.hpp"
#include "nn/nn-network-local.hpp"
#include "nn/nn-network.hpp"
#include <vector>
#include <unordered_set>


enum LlmHeaderKey {
    VERSION = 0,
    ARCH_TYPE = 1,
    DIM = 2,
    HIDDEN_DIM = 3,
    N_LAYERS = 4,
    N_HEADS = 5,
    N_KV_HEADS = 6,
    N_EXPERTS = 7,
    N_ACTIVE_EXPERTS = 8,
    VOCAB_SIZE = 9,
    SEQ_LEN = 10,
    HIDDEN_ACT = 11,
    ROPE_THETA = 12,
    WEIGHT_FLOAT_TYPE = 13,
    ROPE_SCALING_FACTOR = 14,
    ROPE_SCALING_LOW_FREQ_FACTOR = 15,
    ROPE_SCALING_HIGH_FREQ_FACTORY = 16,
    ROPE_SCALING_ORIG_MAX_SEQ_LEN = 17,
    ROPE_TYPE = 18,
    HEAD_DIM = 19,
    NORM_EPSILON = 20,
    MOE_HIDDEN_DIM = 21,
};

enum LlmHiddenAct {
    HIDDEN_ACT_GELU,
    HIDDEN_ACT_SILU,
};

enum LlmArchType {
    LLAMA = 0xABCD00,
    QWEN3 = 0xABCD01,
    QWEN3_MOE = 0xABCD02,
};

typedef struct {
    NnSize headerSize;
    NnSize fileSize;
    int version;
    LlmArchType archType;
    NnUint dim;
    NnUint nLayers;
    NnUint nHeads;
    NnUint headDim;
    NnUint nKvHeads;
    NnUint nExperts;
    NnUint nActiveExperts;
    NnUint origSeqLen; // Original model context length
    NnUint seqLen; // Limited context length by the `--max-seq-len` argument
    NnUint hiddenDim;
    NnUint moeHiddenDim;
    LlmHiddenAct hiddenAct;
    NnUint qDim;
    NnUint kvDim;
    NnUint vocabSize;
    float ropeTheta;
    NnRopeType ropeType;
    float ropeScalingFactor;
    float ropeScalingLowFreqFactor;
    float ropeScalingHighFreqFactory;
    NnUint ropeScalingOrigMaxSeqLen;
    float normEpsilon;

    NnFloatType weightType;
    NnFloatType syncType;
    // Mixed-precision KV. `kvFloatType` is the precision of the primary K/V
    // caches every layer runs on; `shadowKvType` is the precision of the
    // redundant boundary copies a takeover can promote. Both default to F_32,
    // which reproduces the pre-mixed-precision graph byte for byte.
    NnFloatType kvFloatType;
    NnFloatType shadowKvType;
    // Precision of the PP activation put on the wire between stages. Only the
    // X payload crossing a stage boundary changes; every in-stage activation,
    // the KV caches, the logits and the TP sync buffers keep their own types.
    // F_32 (the default) reproduces the pre-Q80 graph byte for byte.
    NnFloatType ppFloatType;
    // Real-time bandwidth-adaptive PP activation (--pp-float-type dynamic).
    // When set, the graph carries both PP casts (pp_cast_out -> X_PP at F_Q80
    // and pp_cast_out_f32 -> X at F_32) and the transport picks one per token
    // from the measured link bandwidth. ppFloatType stays F_Q80 so X_PP is
    // allocated and the 32-alignment guard applies; a static f32/q80 run keeps
    // this false and reproduces the byte-for-byte static framing.
    bool ppDynamicMode;
} LlmHeader;

enum RuntimeLayerRole : NnByte {
    RUNTIME_LAYER_DISABLED = 0u,
    RUNTIME_LAYER_PRIMARY = 1u,
    RUNTIME_LAYER_REDUNDANT = 2u,
};

struct RuntimeStageLayerPlan {
    NnUint nLayers = 0u;
    NnUint nStages = 0u;
    // Flattened [stageIndex * nLayers + layerIndex]
    std::vector<RuntimeLayerRole> layerRoleByStage;

    inline RuntimeLayerRole getRole(NnUint stageIndex, NnUint layerIndex) const {
        if (stageIndex >= nStages || layerIndex >= nLayers) return RUNTIME_LAYER_DISABLED;
        return layerRoleByStage[(size_t)stageIndex * (size_t)nLayers + (size_t)layerIndex];
    }

    inline void setRole(NnUint stageIndex, NnUint layerIndex, RuntimeLayerRole role) {
        if (stageIndex >= nStages || layerIndex >= nLayers) return;
        layerRoleByStage[(size_t)stageIndex * (size_t)nLayers + (size_t)layerIndex] = role;
    }
};

RuntimeStageLayerPlan buildRuntimeStageLayerPlan(
    const NnUnevenPartitionPlan *plan,
    NnUint nLayers);

typedef struct {
    LlmHeader *header;
    NnNetConfig netConfig;
    NnNodeConfig *nodeConfigs;
    NnRowMatmulSlice qSlice;
    NnRowMatmulSlice kSlice;
    NnRowMatmulSlice vSlice;
    NnColMatmulSlice woSlice;
    NnRowMatmulSlice w1Slice;
    NnColMatmulSlice w2Slice;
    NnRowMatmulSlice w3Slice;
    NnRowMatmulSlice wclsSlice;
    NnUint positionPipeIndex;
    NnUint slotPipeIndex;
    NnUint tokenPipeIndex;
    NnUint xPipeIndex;
    NnUint logitsPipeIndex;
    NnUint zqPipeIndex;
    NnUint planPipeIndex;
    // Pipe the PP activation travels in. Identical to xPipeIndex when the
    // activation stays F_32 (zero extra memory, zero extra ops); a dedicated
    // Q80 pipe when h->ppFloatType is F_Q80. Only the stage-boundary send /
    // receive touches it -- in-stage activations keep using xPipeIndex at F_32.
    NnUint ppWirePipeIndex;
    // Optional: side-effect KV-cache aggregation (post-attention).
    // When enabled, each node all-gathers per-node KV cache slices into these pipes.
    // These pipes are not used by any compute ops.
    NnUint kvAggKPipeIndex;
    NnUint kvAggVPipeIndex;
    NnUint maxActiveSeqs;
    NnSize3D tokenEmbeddingSize;
    NnSize3D rmsNormSize;
    NnSize3D qkRmsNormSize;
    NnSize3D moeGateSize;
    RuntimeStageLayerPlan runtimeStageLayerPlan;
    // Per-node, per-layer KV cache buffer registry for uneven runtime graph.
    // Value is buffer index in node config, or (NnUint)-1 when absent.
    std::vector<std::vector<NnUint>> nodeLayerKBufferIndex;
    std::vector<std::vector<NnUint>> nodeLayerVBufferIndex;
} LlmNet;

typedef struct {
    LlmHeader *header;
    NnNetConfig netConfig;
    NnNodeConfig *nodeConfigs;      // [nNodes]

    // Attention 前投影（行切：按输入维 D_in 切）
    NnRowMatmulSliceUneven *qSlices;      // [nNodes] for W_q
    NnRowMatmulSliceUneven *kSlices;      // [nNodes] for W_k
    NnRowMatmulSliceUneven *vSlices;      // [nNodes] for W_v

    // Attention 输出投影（列切：按输出维 D_out 切）
    NnColMatmulSliceUneven *woSlices;     // [nNodes] for W_o

    // FFN（w1/w3 行切；w2 列切）
    NnRowMatmulSliceUneven *w1Slices;     // [nNodes] for W1 (D_in -> ffDim)
    NnColMatmulSliceUneven *w2Slices;     // [nNodes] for W2 (ffDim -> D_out)
    NnRowMatmulSliceUneven *w3Slices;     // [nNodes] for W3 (D_in -> ffDim)

    // 词表投影（通常按行切 vocab 维）
    NnRowMatmulSliceUneven *wclsSlices;   // [nNodes] for W_cls

    // 多头注意力与缓存的分片（按 head/kv 维非均匀）
    NnMultiHeadAttSliceUneven *mhaSlices; // [nNodes]  每个节点的 headStart / nHeads_node / attSize 等
    NnKvCacheSliceUneven     *kvSlices;   // [nNodes]  每个节点的 KV 维/容量切片
    NnRopeSliceUneven        *ropeSlices; // [nNodes]  每个节点的 RoPE cache 切片（由 head 切映射得到）

    // ---------- ② Pipe 索引（保持原有） ----------
    NnUint positionPipeIndex;
    NnUint slotPipeIndex;
    NnUint tokenPipeIndex;
    NnUint xPipeIndex;
    NnUint logitsPipeIndex;

    NnUint zqPipeIndex;
    NnSize3D tokenEmbeddingSize;
    NnSize3D rmsNormSize;
    NnSize3D qkRmsNormSize;
    NnSize3D moeGateSize;

} LlmNetUneven;  


LlmHeader loadLlmHeader(const char* path, const unsigned int maxSeqLen, NnFloatType syncType);

// --kv-float-type / --shadow-kv-type value parsing. `shadow` selects the Q2
// alias set: a primary cache promotes *to* Q4/F32, a shadow cache demotes to
// Q2. Throws std::runtime_error on an unknown or inapplicable value.
NnFloatType parseKvFloatTypeValue(const char *text, bool shadow);

// --pp-float-type / EDGEVISOR_PP_FLOAT_TYPE value parsing. Only the PP
// activation wire format is selectable here: "f32" keeps today's FP32 handoff
// and "q80" quantizes the activation crossing a stage boundary. Throws
// std::runtime_error on anything else.
NnFloatType parsePpFloatTypeValue(const char *text);

// Same parser, plus the "dynamic" / "auto" form that asks for real-time
// bandwidth-adaptive framing. `outType` is F_Q80 for dynamic too (so X_PP is
// allocated and dim % 32 is checked) and `outDynamic` says which of the two it
// was. `outDynamic` may be null. Throws std::runtime_error on anything else.
NnFloatType parsePpFloatTypeConfig(const char *text, NnFloatType *outType, bool *outDynamic);

// Sizes one K/V cache pair for `kvType` over `kvSlotCount` request slots.
// F_32 keeps the plain (seqLen * slots, width) element layout; the KIVI types
// use nn-core's per-slot K byte layout and V's blocked row layout. The strides
// are what OP_SHIFT needs: quantized K counts bytes per slot, quantized V
// counts token rows per slot.
void makeKvCacheSizes(
    NnFloatType kvType,
    NnUint kvSlotCount,
    NnUint seqLen,
    NnUint kvWidth,
    NnSize3D *outKSize,
    NnSize3D *outVSize,
    NnUint *outKSlotStride,
    NnUint *outVSlotStride);

void printLlmHeader(LlmHeader *header);
LlmNet buildLlmNet(LlmHeader *h, NnUint nNodes, NnUint nBatches);
LlmNet buildLlmNet(LlmHeader *h, NnUint nNodes, NnUint nBatches, NnUint maxActiveSeqs);
LlmNet buildLlmNetUneven(LlmHeader *h, NnUint nNodes, NnUint nBatches, const NnUnevenPartitionPlan* plan);
LlmNet buildLlmNetUneven(LlmHeader *h, NnUint nNodes, NnUint nBatches, const NnUnevenPartitionPlan* plan, NnUint maxActiveSeqs);
void releaseLlmNet(LlmNet *net);
void loadLlmNetWeight(const char* path, LlmNet *net, NnRootWeightLoader *loader);
void loadLlmNetWeightUneven(const char* path, LlmNet *net, NnLocalWeightLoader *loader, const NnUnevenPartitionPlan* plan, NnUint nodeIndex);

// Load only the listed transformer layers. Used by a receiving stage to pull in
// weights for layers a migration is bringing over after the fact, instead of
// holding them from boot. Returns the layer range it walked.
void loadLlmNetWeightUnevenFiltered(const char *path, LlmNet *net, NnLocalWeightLoader *loader,
                                    const NnUnevenPartitionPlan* plan, NnUint nodeIndex,
                                    const std::unordered_set<NnUint> *onlyLayers);

// Bytes one transformer layer of this model occupies in the weight file, so a
// harness can predict the upload cost of an N-layer move.
NnSize predictLlmLayerWeightBytes(const char* path);

// Set enable plan barrier flag (called from app after reading bootstrap packet)
void setEnablePlanBarrier(bool enable);
bool getEnablePlanBarrier();

// Set enable stage full weights flag (called from app after reading bootstrap packet)
void setEnableStageFullWeights(bool enable);
bool getEnableStageFullWeights();

// Set migration-time KV redundancy flag (called from app after reading bootstrap packet)
void setEnableKvRedundancyDuringMigration(bool enable);
bool getEnableKvRedundancyDuringMigration();

// Allows online head/KV ownership updates when Shadow KV is disabled and
// runtime recovery will provide state by transfer or recompute.
void setAllowNoShadowHeadMigration(bool enable);
bool getAllowNoShadowHeadMigration();

// Set KV aggregate graph build flag (called from app/bootstrap)
void setEnableKvAggregate(bool enable);
bool getEnableKvAggregate();

#endif
