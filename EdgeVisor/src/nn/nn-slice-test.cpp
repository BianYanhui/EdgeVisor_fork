#include "nn-core.hpp"

#include <cstdio>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Exception>
void requireThrows(const std::function<void()> &fn, const char *message) {
    try {
        fn();
    } catch (const Exception &) {
        return;
    }
    throw std::runtime_error(message);
}

void setSplit(NnDimSplit &split, const NnUint *starts, const NnUint *lengths, NnUint n) {
    split.starts = new NnUint[n];
    split.lengths = new NnUint[n];
    for (NnUint i = 0; i < n; ++i) {
        split.starts[i] = starts[i];
        split.lengths[i] = lengths[i];
    }
}

void setAllSplits(
    NnUnevenPartitionPlan &plan,
    const NnUint *starts,
    const NnUint *lengths
) {
    setSplit(plan.vocabSplit, starts, lengths, plan.nNodes);
    setSplit(plan.ffnSplit, starts, lengths, plan.nNodes);
    setSplit(plan.dimSplit, starts, lengths, plan.nNodes);
    setSplit(plan.headSplit, starts, lengths, plan.nNodes);
    setSplit(plan.kvHeadSplit, starts, lengths, plan.nNodes);
}

struct ConfigFixture {
    NnPipeConfig pipe;
    NnBufferConfig buffer;
    NnNetConfig net;
    NnNodeConfig node;

    ConfigFixture(NnFloatType type, NnUint z, NnUint batches, NnUint x, NnUint nNodes, NnUint nodeIndex) {
        pipe = {nullptr, size3D(type, z, batches, x)};
        buffer = {nullptr, size3D(type, z, batches, x)};
        net = {batches, nNodes, 1u, &pipe, 0u, nullptr};
        node.nodeIndex = nodeIndex;
        node.nBuffers = 1u;
        node.buffers = &buffer;
        node.nSegments = 0u;
        node.segments = nullptr;
        node.partitionPlan = nullptr;
    }
};

NnPointerLayout layout(
    ConfigFixture &fixture,
    NnPointerSource source,
    NnPointerType type,
    NnSliceTag tag,
    const NnUnevenPartitionPlan *plan = nullptr
) {
    const NnPointerConfig config{source, 0u, type, tag};
    return resolvePointerLayout(&fixture.net, &fixture.node, plan, &config);
}

void testOpCount() {
    require(OP_COUNT == OP_PLAN_APPLY + 1, "OP_COUNT must follow the final opcode");
    require(N_OP_CODES == OP_COUNT, "legacy opcode count alias must cover every opcode");
    for (NnUint code = 0u; code < OP_COUNT; ++code) {
        require(opCodeToString((NnOpCode)code) != nullptr, "opcode is missing a name");
    }
}

void testRawAndBatchPointers() {
    ConfigFixture f(F_32, 2u, 3u, 8u, 2u, 1u);
    const NnPointerLayout raw = layout(f, SRC_PIPE, PNTR_RAW, NN_SLICE_AUTO);
    require(raw.logicalSize.x == 48u && raw.logicalSize.y == 1u, "raw pointer shape");
    require(raw.byteOffset == 0u, "raw pointer offset");

    const NnPointerLayout batch = layout(f, SRC_BUFFER, PNTR_BATCH, NN_SLICE_AUTO);
    require(batch.logicalSize.x == 8u && batch.logicalSize.y == 3u && batch.logicalSize.z == 2u, "batch shape");
    require(batch.batchStrideBytes == 8u * sizeof(float), "batch stride");
    require(batch.zStrideBytes == 3u * 8u * sizeof(float), "Z stride");
}

void testUniformAndUnevenSlices() {
    {
        ConfigFixture f(F_32, 1u, 2u, 12u, 3u, 1u);
        const NnPointerLayout p = layout(f, SRC_BUFFER, PNTR_BATCHED_SLICE, NN_SLICE_AUTO);
        require(p.logicalOffset == 4u && p.logicalSize.x == 4u, "uniform slice");
        require(p.byteOffset == 4u * sizeof(float), "uniform byte offset");
    }

    const NnUint starts[] = {0u, 2u, 5u};
    const NnUint lengths[] = {2u, 3u, 5u};
    NnUnevenPartitionPlan plan;
    plan.nNodes = 3u;
    setAllSplits(plan, starts, lengths);
    ConfigFixture f(F_32, 1u, 2u, 10u, 3u, 1u);

    const NnSliceTag tags[] = {
        NN_SLICE_AUTO, NN_SLICE_VOCAB, NN_SLICE_FFN, NN_SLICE_DIM,
        NN_SLICE_HEAD, NN_SLICE_KV_HEAD
    };
    for (NnSliceTag tag : tags) {
        const NnPointerLayout p = layout(f, SRC_BUFFER, PNTR_BATCHED_SLICE, tag, &plan);
        require(p.logicalOffset == 2u && p.logicalSize.x == 3u, "tagged uneven slice");
    }

    ConfigFixture head(F_32, 1u, 2u, 80u, 3u, 1u);
    const NnPointerLayout hp = layout(
        head, SRC_BUFFER, PNTR_BATCHED_SLICE, NN_SLICE_HEAD, &plan);
    require(hp.logicalOffset == 16u && hp.logicalSize.x == 24u, "head multiplier slice");
}

void testStageLocalAndStackedSlices() {
    NnUnevenPartitionPlan plan;
    plan.nNodes = 4u;
    plan.nStages = 2u;
    plan.stages = new NnStageConfig[2];
    plan.stages[0].nNodes = 2u;
    plan.stages[0].nodeIndices = new NnUint[2]{0u, 1u};
    plan.stages[1].nNodes = 2u;
    plan.stages[1].nodeIndices = new NnUint[2]{2u, 3u};
    const NnUint starts[] = {0u, 4u, 0u, 3u};
    const NnUint lengths[] = {4u, 4u, 3u, 5u};
    setAllSplits(plan, starts, lengths);

    ConfigFixture local(F_32, 1u, 2u, 8u, 4u, 3u);
    const NnPointerLayout stage = layout(
        local, SRC_BUFFER, PNTR_BATCHED_SLICE, NN_SLICE_DIM, &plan);
    require(stage.logicalOffset == 3u && stage.logicalSize.x == 5u, "stage-local slice");

    ConfigFixture stacked(F_32, 1u, 2u, 32u, 4u, 3u);
    const NnPointerLayout explicitStack = layout(
        stacked, SRC_PIPE, PNTR_BATCHED_SLICE, NN_SLICE_STACKED_BY_NODE, &plan);
    require(explicitStack.logicalOffset == 24u && explicitStack.logicalSize.x == 8u, "stacked slice");

    ConfigFixture autoStack(F_32, 1u, 2u, 32u, 4u, 2u);
    const NnPointerLayout inferredStack = layout(
        autoStack, SRC_PIPE, PNTR_BATCHED_SLICE, NN_SLICE_AUTO, &plan);
    require(inferredStack.logicalOffset == 16u && inferredStack.logicalSize.x == 8u, "inferred stacked slice");
}

void testQuantizedAlignmentAndBounds() {
    {
        NnUnevenPartitionPlan plan;
        plan.nNodes = 2u;
        const NnUint starts[] = {0u, 64u};
        const NnUint lengths[] = {64u, 64u};
        setAllSplits(plan, starts, lengths);
        ConfigFixture f(F_Q80, 1u, 2u, 128u, 2u, 1u);
        const NnPointerLayout p = layout(
            f, SRC_BUFFER, PNTR_BATCHED_SLICE, NN_SLICE_FFN, &plan);
        require(p.logicalOffset == 64u && p.logicalSize.x == 64u, "Q80 aligned slice");
        require(p.byteOffset == 2u * sizeof(NnBlockQ80), "Q80 byte offset");
    }
    {
        NnUnevenPartitionPlan plan;
        plan.nNodes = 2u;
        const NnUint starts[] = {0u, 48u};
        const NnUint lengths[] = {48u, 80u};
        setAllSplits(plan, starts, lengths);
        ConfigFixture f(F_Q80, 1u, 2u, 128u, 2u, 1u);
        requireThrows<std::invalid_argument>([&]() {
            layout(f, SRC_BUFFER, PNTR_BATCHED_SLICE, NN_SLICE_FFN, &plan);
        }, "misaligned Q80 slice must be rejected");
    }
    {
        NnUnevenPartitionPlan plan;
        plan.nNodes = 2u;
        const NnUint starts[] = {0u, 8u};
        const NnUint lengths[] = {5u, 5u};
        setAllSplits(plan, starts, lengths);
        ConfigFixture f(F_32, 1u, 2u, 10u, 2u, 1u);
        requireThrows<std::out_of_range>([&]() {
            layout(f, SRC_BUFFER, PNTR_BATCHED_SLICE, NN_SLICE_DIM, &plan);
        }, "out-of-bounds partition slice must be rejected");
    }
}

void testTensorViews() {
    const NnTensorView packed{0u, 0u, 0u, 0u, 0u};
    const NnTensorViewLayout a = resolveTensorView(&packed, 3u, 8u, 24u);
    require(a.sizeY == 3u && a.sizeX == 8u, "packed view shape");
    require(a.strideY == 8u && a.strideX == 1u && a.spanElements == 24u, "packed view strides");

    const NnTensorView strided{2u, 2u, 3u, 8u, 2u};
    const NnTensorViewLayout b = resolveTensorView(&strided, 0u, 0u, 32u);
    require(b.offset == 2u && b.spanElements == 13u, "strided view span");

    const NnTensorView bad{7u, 2u, 3u, 8u, 1u};
    requireThrows<std::out_of_range>([&]() {
        resolveTensorView(&bad, 0u, 0u, 16u);
    }, "out-of-bounds tensor view must be rejected");
}

void testPpStageBypassLinks() {
    std::vector<NnStageDef> stageDefs = {
        {1u, {1.0f}, {}},
        {1u, {1.0f}, {}},
        {1u, {1.0f}, {}}
    };
    NnUnevenPartitionPlan plan = createPartitionPlan(
        stageDefs,
        4u,   // globalNHeads
        4u,   // globalNKvHeads
        16u,  // globalVocabSize
        16u,  // globalFfnDim
        16u); // globalDim

    require(plan.nStages == 3u, "three-stage plan");
    require(getPpPrevStageIndex(&plan, 0u) == (NnUint)-1, "first stage has no prev");
    require(getPpNextStageIndex(&plan, 0u) == 1u, "stage 0 initially links to stage 1");
    require(getPpPrevStageIndex(&plan, 1u) == 0u, "stage 1 initially links back to stage 0");
    require(getPpNextStageIndex(&plan, 1u) == 2u, "stage 1 initially links to stage 2");

    require(applyPpStageBypass(&plan, 1u, 2u), "middle stage bypass accepted");
    require(getPpNextStageIndex(&plan, 0u) == 2u, "stage 0 relinks directly to stage 2");
    require(getPpPrevStageIndex(&plan, 2u) == 0u, "stage 2 relinks directly to stage 0");
    require(getPpPrevStageIndex(&plan, 1u) == (NnUint)-1, "ejected stage has no prev");
    require(getPpNextStageIndex(&plan, 1u) == (NnUint)-1, "ejected stage has no next");

    require(!applyPpStageBypass(&plan, 0u, 2u), "first stage bypass rejected");
    require(!applyPpStageBypass(&plan, 2u, 0u), "last stage bypass rejected");
    require(!applyPpStageBypass(&plan, 1u, 2u), "already ejected stage bypass rejected");
}

} // namespace

// ======================================================================================
// KIVI-style KV quantization tests
// ======================================================================================

namespace {

void testKvCoreTypesAndSizes() {
    require(std::string(floatTypeToString(F_Q4_KV)) == "F_Q4_KV", "F_Q4_KV name");
    require(std::string(floatTypeToString(F_Q2_KV)) == "F_Q2_KV", "F_Q2_KV name");
    require(isKvQuantFloatType(F_Q4_KV) && isKvQuantFloatType(F_Q2_KV), "KV quant types detected");
    require(!isKvQuantFloatType(F_32) && !isKvQuantFloatType(F_16) &&
        !isKvQuantFloatType(F_Q40) && !isKvQuantFloatType(F_Q80), "non-KV types rejected");

    require(sizeof(NnBlockQ4Kv) == 20u, "Q4_KV block must be 20 bytes");
    require(sizeof(NnBlockQ2Kv) == 12u, "Q2_KV block must be 12 bytes");

    require(getBlockSize(F_Q4_KV) == 32u && getBlockSize(F_Q2_KV) == 32u, "KV block size is 32");
    require(getBytes(F_Q4_KV, 64u) == 2u * sizeof(NnBlockQ4Kv), "Q4_KV getBytes");
    require(getBytes(F_Q2_KV, 64u) == 2u * sizeof(NnBlockQ2Kv), "Q2_KV getBytes");

    // V cache: F_32 identical to size2D; quantized types use blocked layout.
    const NnSize3D v32 = sizeKvCacheV(F_32, 3u, 16u, 64u);
    const NnSize3D v32Ref = size2D(F_32, 16u * 3u, 64u);
    require(v32.nBytes == v32Ref.nBytes && v32.nBytesXY == v32Ref.nBytesXY, "V F_32 size equals size2D");
    const NnSize3D vQ4 = sizeKvCacheV(F_Q4_KV, 3u, 16u, 64u);
    require(vQ4.nBytes == (NnSize)(16u * 3u * 64u / 32u) * sizeof(NnBlockQ4Kv), "V Q4_KV size");
    const NnSize3D vQ2 = sizeKvCacheV(F_Q2_KV, 2u, 40u, 32u);
    require(vQ2.nBytes == (NnSize)(40u * 2u * 32u / 32u) * sizeof(NnBlockQ2Kv), "V Q2_KV size");

    // K cache: F_32 identical to size2D; quantized slots carry meta + groups + residual.
    const NnSize3D k32 = sizeKvCacheK(F_32, 3u, 16u, 64u);
    require(k32.nBytes == v32Ref.nBytes && k32.nBytesXY == v32Ref.nBytesXY, "K F_32 size equals size2D");

    require(kvCacheKMetaBytes() == 64u, "K meta is 64 bytes");
    require(kvCacheKResidualBytes(64u) == 32u * 64u * sizeof(float), "K residual bytes");
    require(kvCacheKGroupBytes(F_Q4_KV, 64u) == 20u * 64u, "Q4_KV group bytes");
    require(kvCacheKGroupBytes(F_Q2_KV, 64u) == 12u * 64u, "Q2_KV group bytes");
    require(kvCacheKSlotBytes(F_Q4_KV, 64u, 64u) == 2u * 20u * 64u, "Q4_KV slot groups (2 full groups)");
    require(kvCacheKSlotBytes(F_Q2_KV, 65u, 32u) == 3u * 12u * 32u, "Q2_KV slot groups (partial group rounds up)");

    const NnSize perSlot = kvCacheKMetaBytes() +
        kvCacheKSlotBytes(F_Q4_KV, 64u, 64u) + kvCacheKResidualBytes(64u);
    const NnSize3D kQ4 = sizeKvCacheK(F_Q4_KV, 3u, 64u, 64u);
    require(kQ4.nBytesXY == perSlot, "K Q4_KV per-slot bytes");
    require(kQ4.nBytes == 3u * perSlot, "K Q4_KV total bytes");

    // New op quant combos resolve and stringify.
    require(getOpQuantType(F_32, F_UNK, F_Q4_KV) == F32_F32_Q4KV, "F32_UNK_Q4KV combo");
    require(getOpQuantType(F_32, F_32, F_Q4_KV) == F32_F32_Q4KV, "F32_F32_Q4KV combo");
    require(getOpQuantType(F_32, F_Q4_KV, F_32) == F32_Q4KV_F32, "F32_Q4KV_F32 combo");
    require(getOpQuantType(F_32, F_UNK, F_Q2_KV) == F32_F32_Q2KV, "F32_UNK_Q2KV combo");
    require(getOpQuantType(F_Q2_KV, F_32, F_32) == F32_Q2KV_F32, "F32_Q2KV_F32 combo");
    require(std::string(opQuantTypeToString(F32_F32_Q4KV)) == "F32_F32_Q4KV", "Q4KV op quant name");
    require(std::string(opQuantTypeToString(F32_Q2KV_F32)) == "F32_Q2KV_F32", "Q2KV op quant name");
    require(N_OP_QUANTS == F32_Q2KV_F32 + 1, "N_OP_QUANTS covers KV combos");
}

void testVKvPackingLayout() {
    // Exact nibble/bit layout checks with hand-computed codes.
    {
        NnBlockQ4Kv block;
        block.d = nnFloatToHalf(0.5f);
        block.m = nnFloatToHalf(-1.0f);
        for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE / 2; j++)
            block.qs[j] = (NnByte)(((2u * j) & 0xFu) | (((2u * j + 1u) & 0xFu) << 4));

        float out[KV_QUANT_GROUP_SIZE];
        dequantizeQ4KvVToF32(&block, out, KV_QUANT_GROUP_SIZE, 1u, 0u);
        for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE; j++) {
            const float expected = -1.0f + (float)(j % 16u) * 0.5f;
            require(out[j] == expected, "Q4_KV nibble layout dequantize");
        }
    }
    {
        NnBlockQ2Kv block;
        block.d = nnFloatToHalf(0.25f);
        block.m = nnFloatToHalf(-2.0f);
        for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE / 4; j++)
            block.qs[j] = (NnByte)(((4u * j) % 4u) | (((4u * j + 1u) % 4u) << 2) |
                                   (((4u * j + 2u) % 4u) << 4) | (((4u * j + 3u) % 4u) << 6));

        float out[KV_QUANT_GROUP_SIZE];
        dequantizeQ2KvVToF32(&block, out, KV_QUANT_GROUP_SIZE, 1u, 0u);
        for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE; j++) {
            const float expected = -2.0f + (float)(j % 4u) * 0.25f;
            require(out[j] == expected, "Q2_KV 2-bit layout dequantize");
        }
    }
    {
        // Quantize x[j] = j (Q4): codes must equal clamp(round(j / scale), 0, 15)
        // and pack into bytes as documented (even index low nibble).
        float x[KV_QUANT_GROUP_SIZE];
        for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE; j++)
            x[j] = (float)j;

        NnBlockQ4Kv block;
        quantizeF32ToQ4KvV(x, &block, KV_QUANT_GROUP_SIZE, 1u, 0u);

        const float scale = nnHalfToFloat(block.d);
        require(scale > 0.0f, "Q4_KV scale positive for ramp input");
        require(nnHalfToFloat(block.m) == 0.0f, "Q4_KV min at zero for ramp input");
        for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE; j++) {
            float q = roundf((x[j] - 0.0f) / scale);
            if (q < 0.0f) q = 0.0f;
            if (q > 15.0f) q = 15.0f;
            const NnUint code = (NnUint)q;
            const NnUint byteIdx = j / 2u;
            const NnUint nibble = (j % 2u) == 0u ? (block.qs[byteIdx] & 0xFu) : ((block.qs[byteIdx] >> 4) & 0xFu);
            require(nibble == code, "Q4_KV packing bit layout");
        }
    }
}

void testVKvQuantRoundtrip() {
    const NnUint n = 256u; // 8 groups
    std::vector<float> x(n);
    NnUint seed = 12345u;
    for (NnUint i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        x[i] = ((float)((seed >> 16) & 0xFFu) / 127.5f) - 1.0f;
    }

    // Q4 roundtrip: worst-case error is bounded by half the quantization step.
    std::vector<NnBlockQ4Kv> q4(n / KV_QUANT_GROUP_SIZE);
    std::vector<float> outQ4(n);
    quantizeF32ToQ4KvV(x.data(), q4.data(), n, 1u, 0u);
    dequantizeQ4KvVToF32(q4.data(), outQ4.data(), n, 1u, 0u);
    float maxErrQ4 = 0.0f;
    for (NnUint i = 0; i < n; i++) {
        const float err = fabsf(outQ4[i] - x[i]);
        if (err > maxErrQ4) maxErrQ4 = err;
    }
    require(maxErrQ4 < 0.1f, "Q4_KV V roundtrip error bounded");

    // Q2 roundtrip: 4 levels per group.
    std::vector<NnBlockQ2Kv> q2(n / KV_QUANT_GROUP_SIZE);
    std::vector<float> outQ2(n);
    quantizeF32ToQ2KvV(x.data(), q2.data(), n, 1u, 0u);
    dequantizeQ2KvVToF32(q2.data(), outQ2.data(), n, 1u, 0u);
    float maxErrQ2 = 0.0f;
    for (NnUint i = 0; i < n; i++) {
        const float err = fabsf(outQ2[i] - x[i]);
        if (err > maxErrQ2) maxErrQ2 = err;
    }
    require(maxErrQ2 < 0.45f, "Q2_KV V roundtrip error bounded");
    require(maxErrQ2 > maxErrQ4, "Q2_KV is coarser than Q4_KV");

    // Multi-thread split must produce identical bytes.
    std::vector<NnBlockQ4Kv> q4mt(n / KV_QUANT_GROUP_SIZE);
    quantizeF32ToQ4KvV(x.data(), q4mt.data(), n, 2u, 0u);
    quantizeF32ToQ4KvV(x.data(), q4mt.data(), n, 2u, 1u);
    require(std::memcmp(q4.data(), q4mt.data(), q4.size() * sizeof(NnBlockQ4Kv)) == 0,
        "Q4_KV threading split is deterministic");

    // Degenerate (constant) group: zero scale, zero codes, dequantize == min.
    std::vector<float> constant(n, 0.5f);
    std::vector<NnBlockQ4Kv> cq4(n / KV_QUANT_GROUP_SIZE);
    std::vector<float> cout4(n);
    quantizeF32ToQ4KvV(constant.data(), cq4.data(), n, 1u, 0u);
    require(nnHalfToFloat(cq4[0].d) == 0.0f, "constant group has zero scale");
    for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE / 2; j++)
        require(cq4[0].qs[j] == 0, "constant group codes are zero");
    dequantizeQ4KvVToF32(cq4.data(), cout4.data(), n, 1u, 0u);
    for (NnUint i = 0; i < n; i++)
        require(cout4[i] == 0.5f, "constant group dequantizes to min");

    // Direct Q2 -> Q4 conversion stays within the Q2 error envelope.
    std::vector<NnBlockQ4Kv> q4conv(n / KV_QUANT_GROUP_SIZE);
    convertQ2KvVToQ4KvV(q2.data(), q4conv.data(), n);
    std::vector<float> outConv(n);
    dequantizeQ4KvVToF32(q4conv.data(), outConv.data(), n, 1u, 0u);
    float maxErrConv = 0.0f;
    for (NnUint i = 0; i < n; i++) {
        const float err = fabsf(outConv[i] - x[i]);
        if (err > maxErrConv) maxErrConv = err;
    }
    require(maxErrConv < 0.5f, "Q2->Q4 V conversion error bounded");
    float maxDiffConv = 0.0f;
    for (NnUint i = 0; i < n; i++) {
        const float diff = fabsf(outConv[i] - outQ2[i]);
        if (diff > maxDiffConv) maxDiffConv = diff;
    }
    require(maxDiffConv <= 0.4f, "Q2->Q4 V conversion close to Q2 dequantize");
}

void testKPerChannelGroupOps() {
    const NnUint W = 8u;
    const NnUint outlierCh = 3u;

    // 32 tokens x W channels; channel 3 carries a 100x magnitude outlier.
    std::vector<float> residual(32u * W);
    NnUint seed = 777u;
    for (NnUint t = 0; t < 32u; t++) {
        for (NnUint c = 0; c < W; c++) {
            seed = seed * 1103515245u + 12345u;
            float v = ((float)((seed >> 16) & 0xFFu) / 127.5f) - 1.0f;
            if (c == outlierCh)
                v *= 100.0f;
            residual[t * W + c] = v;
        }
    }

    // ---- Q4: per-channel sealing keeps normal channels accurate. ----
    std::vector<NnByte> groupQ4(kvCacheKGroupBytes(F_Q4_KV, W));
    require(groupQ4.size() == 20u * W, "Q4 group buffer size");
    sealKGroupF32ToQ4Kv(residual.data(), W, groupQ4.data(), W, 0u, W);

    std::vector<float> unsealed(32u * W);
    unsealKGroupKvToF32(F_Q4_KV, groupQ4.data(), W, 0u, W, unsealed.data(), W);

    float maxErrNormalK = 0.0f;
    float maxErrOutlierK = 0.0f;
    for (NnUint t = 0; t < 32u; t++) {
        for (NnUint c = 0; c < W; c++) {
            const float err = fabsf(unsealed[t * W + c] - residual[t * W + c]);
            if (c == outlierCh) {
                if (err > maxErrOutlierK) maxErrOutlierK = err;
            } else {
                if (err > maxErrNormalK) maxErrNormalK = err;
            }
        }
    }
    require(maxErrNormalK < 0.1f, "per-channel Q4 keeps normal channels accurate");

    // Per-token (V-style) quantization of the same matrix: groups of 32
    // consecutive elements mix the outlier channel with normal channels, so
    // normal channels suffer the outlier's coarse scale.
    std::vector<NnBlockQ4Kv> vBlocks((32u * W) / KV_QUANT_GROUP_SIZE);
    std::vector<float> vOut(32u * W);
    quantizeF32ToQ4KvV(residual.data(), vBlocks.data(), 32u * W, 1u, 0u);
    dequantizeQ4KvVToF32(vBlocks.data(), vOut.data(), 32u * W, 1u, 0u);
    float maxErrNormalV = 0.0f;
    for (NnUint t = 0; t < 32u; t++) {
        for (NnUint c = 0; c < W; c++) {
            if (c == outlierCh) continue;
            const float err = fabsf(vOut[t * W + c] - residual[t * W + c]);
            if (err > maxErrNormalV) maxErrNormalV = err;
        }
    }
    require(maxErrNormalV > 1.0f, "per-token Q4 suffers the outlier channel");
    require(maxErrNormalK * 10.0f < maxErrNormalV, "per-channel is >10x better than per-token");
    require(maxErrOutlierK < 8.0f, "outlier channel still bounded under per-channel Q4");

    // Row dequantization must match the unsealed rows exactly.
    for (NnUint t = 0; t < 32u; t += 7u) {
        float row[W];
        dequantizeKRowFromGroup(F_Q4_KV, groupQ4.data(), W, 0u, W, t, row);
        for (NnUint c = 0; c < W; c++)
            require(row[c] == unsealed[t * W + c], "row dequantize matches unseal");
    }

    // ---- Partial-column sealing: channels [4, 8) sealed from a strided slice. ----
    std::vector<float> residualB(32u * W, 0.0f);
    for (NnUint t = 0; t < 32u; t++)
        for (NnUint c = 0; c < 4u; c++)
            residualB[t * W + c] = 0.25f * (float)(t % 5u) - 0.5f;
    std::vector<NnByte> groupQ4b(kvCacheKGroupBytes(F_Q4_KV, W), 0);
    sealKGroupF32ToQ4Kv(residualB.data(), W, groupQ4b.data(), W, 4u, 4u);

    // Group channels [0, 4) must remain untouched (zero scale/min).
    for (NnUint c = 0; c < 4u; c++) {
        std::uint16_t d;
        std::uint16_t m;
        std::memcpy(&d, groupQ4b.data() + c * 2u, sizeof(d));
        std::memcpy(&m, groupQ4b.data() + W * 2u + c * 2u, sizeof(m));
        require(d == 0u && m == 0u, "partial-column seal leaves other channels untouched");
    }

    std::vector<float> unsealedB(32u * 4u, 12345.0f);
    unsealKGroupKvToF32(F_Q4_KV, groupQ4b.data(), W, 4u, 4u, unsealedB.data(), 4u);
    for (NnUint t = 0; t < 32u; t++)
        for (NnUint c = 0; c < 4u; c++)
            require(fabsf(unsealedB[t * 4u + c] - residualB[t * W + c]) < 0.1f,
                "partial-column Q4 seal/unseal");

    // ---- Q2 per-channel sealing. ----
    std::vector<NnByte> groupQ2(kvCacheKGroupBytes(F_Q2_KV, W));
    require(groupQ2.size() == 12u * W, "Q2 group buffer size");
    sealKGroupF32ToQ2Kv(residual.data(), W, groupQ2.data(), W, 0u, W);
    std::vector<float> unsealedQ2(32u * W);
    unsealKGroupKvToF32(F_Q2_KV, groupQ2.data(), W, 0u, W, unsealedQ2.data(), W);
    float maxErrNormalQ2 = 0.0f;
    for (NnUint t = 0; t < 32u; t++) {
        for (NnUint c = 0; c < W; c++) {
            if (c == outlierCh) continue;
            const float err = fabsf(unsealedQ2[t * W + c] - residual[t * W + c]);
            if (err > maxErrNormalQ2) maxErrNormalQ2 = err;
        }
    }
    require(maxErrNormalQ2 < 0.5f, "per-channel Q2 keeps normal channels bounded");

    // ---- Direct Q2 -> Q4 group conversion. ----
    std::vector<NnByte> groupQ4Conv(kvCacheKGroupBytes(F_Q4_KV, W));
    convertKGroupQ2ToQ4(groupQ2.data(), W, groupQ4Conv.data(), W, W);
    std::vector<float> unsealedConv(32u * W);
    unsealKGroupKvToF32(F_Q4_KV, groupQ4Conv.data(), W, 0u, W, unsealedConv.data(), W);
    float maxDiffKConv = 0.0f;
    for (NnUint i = 0; i < 32u * W; i++) {
        const float diff = fabsf(unsealedConv[i] - unsealedQ2[i]);
        if (diff > maxDiffKConv) maxDiffKConv = diff;
    }
    require(maxDiffKConv < 0.5f, "Q2->Q4 K group conversion stays near Q2");

    // ---- FP32 expansion with a partial token count. ----
    const NnUint validTokens = 20u;
    std::vector<float> partialResidual(32u * W, 0.0f);
    for (NnUint t = 0; t < validTokens; t++)
        for (NnUint c = 0; c < W; c++)
            partialResidual[t * W + c] = residual[t * W + c];
    std::vector<NnByte> groupPartial(kvCacheKGroupBytes(F_Q4_KV, W), 0);
    sealKGroupF32ToQ4Kv(partialResidual.data(), W, groupPartial.data(), W, 0u, W);

    std::vector<float> expanded(32u * W, -999.0f);
    convertKGroupKvToF32(F_Q4_KV, groupPartial.data(), W, expanded.data(), W, W, validTokens);

    std::vector<float> partialUnsealed(32u * W);
    unsealKGroupKvToF32(F_Q4_KV, groupPartial.data(), W, 0u, W, partialUnsealed.data(), W);
    for (NnUint t = 0; t < validTokens; t++)
        for (NnUint c = 0; c < W; c++)
            require(expanded[t * W + c] == partialUnsealed[t * W + c], "FP32 expansion matches unseal");
    for (NnUint t = validTokens; t < 32u; t++)
        for (NnUint c = 0; c < W; c++)
            require(expanded[t * W + c] == -999.0f, "FP32 expansion respects token bound");
}

} // namespace

int main() {
    initQuants();
    testOpCount();
    testRawAndBatchPointers();
    testUniformAndUnevenSlices();
    testStageLocalAndStackedSlices();
    testQuantizedAlignmentAndBounds();
    testTensorViews();
    testPpStageBypassLinks();
    testKvCoreTypesAndSizes();
    testVKvPackingLayout();
    testVKvQuantRoundtrip();
    testKPerChannelGroupOps();
    std::printf("All pointer/slice/view/KV-quant tests passed\n");
    return 0;
}
