#include "app.hpp"     // AppCliArgs / LlmHeader / LlmBootstrapPacket
#include "llm.hpp"     // LlmHeader, LlmNet, buildLlmNetUneven, releaseLlmNet
#include "nn/nn-core.hpp"
#include "nn/nn-config-builder.hpp"
#include <iostream>
#include <vector>
#include <cassert>
#include <cstring>
#include <stdexcept>

// ---------------------------------------------------------------------------
// PP activation wire graph (--pp-float-type f32|q80)
//
// buildLlmNetUneven is the single place the PP handoff graph is defined, so this
// pins the properties the Q80 wire format has to hold without needing a model
// checkpoint on disk:
//
//   1. X stays F_32. In-stage activations, the shadow/takeover scratch, the
//      Algo2 shifted start and the rollback path all read and write X at F_32.
//   2. X_PP exists exactly once at F_Q80 and is the pipe pp_send / pp_recv name.
//   3. A receiver dequantizes X_PP back into X (pp_cast_in) and only then does
//      the intra-stage TP broadcast, which therefore stays at FP32.
//   4. The default (f32) allocates no X_PP at all and keeps using X, so the
//      pre-Q80 graph is reproduced byte for byte.
// ---------------------------------------------------------------------------

static const NnOpConfig *findOpByName(const NnNodeConfig *node, const char *name) {
    if (node == nullptr) return nullptr;
    for (NnUint s = 0u; s < node->nSegments; ++s) {
        const NnSegmentConfig &seg = node->segments[s];
        for (NnUint i = 0u; i < seg.nOps; ++i) {
            if (seg.ops[i].name != nullptr && std::strcmp(seg.ops[i].name, name) == 0) return &seg.ops[i];
        }
    }
    return nullptr;
}

static const NnSegmentConfig *findSegmentByName(const NnNodeConfig *node, const char *name) {
    if (node == nullptr) return nullptr;
    for (NnUint s = 0u; s < node->nSegments; ++s) {
        const NnSegmentConfig &seg = node->segments[s];
        for (NnUint i = 0u; i < seg.nOps; ++i) {
            if (seg.ops[i].name != nullptr && std::strcmp(seg.ops[i].name, name) == 0) return &seg;
        }
        // pp_recv is a sync-only segment with no op to match on; it is reached
        // through findPpSyncPipeIndex instead.
    }
    return nullptr;
}

static NnUint findPipeIndexByName(const NnNetConfig *netConfig, const char *name) {
    if (netConfig == nullptr) return (NnUint)-1;
    for (NnUint i = 0u; i < netConfig->nPipes; ++i) {
        if (netConfig->pipes[i].name != nullptr && std::strcmp(netConfig->pipes[i].name, name) == 0) return i;
    }
    return (NnUint)-1;
}

static NnUint countNamedPipe(const NnNetConfig *netConfig, const char *name) {
    NnUint count = 0u;
    if (netConfig == nullptr) return 0u;
    for (NnUint i = 0u; i < netConfig->nPipes; ++i) {
        if (netConfig->pipes[i].name != nullptr && std::strcmp(netConfig->pipes[i].name, name) == 0) count += 1u;
    }
    return count;
}

// Pipe a PP sync names. (NnUint)-1 when the node has no such sync.
static NnUint findPpSyncPipeIndex(const NnNodeConfig *node, NnSyncType type) {
    if (node == nullptr) return (NnUint)-1;
    for (NnUint s = 0u; s < node->nSegments; ++s) {
        const NnSegmentConfig &seg = node->segments[s];
        for (NnUint i = 0u; i < seg.nSyncs; ++i) {
            if (seg.syncs[i].syncType == type) return seg.syncs[i].pipeIndex;
        }
    }
    return (NnUint)-1;
}

// Four stages of two layers each over four nodes: a first stage (no recv), two
// middle stages (recv + cast_in + send) and a last stage (recv only). That is
// every PP hop shape the builder can produce.
static LlmHeader makePpTestHeader(NnFloatType ppFloatType) {
    LlmHeader h;
    std::memset(&h, 0, sizeof(h));
    h.archType = LLAMA;
    h.hiddenAct = HIDDEN_ACT_SILU;
    h.ropeType = ROPE_LLAMA;
    h.ropeTheta = 10000.0f;
    h.ropeScalingFactor = 1.0f;
    h.normEpsilon = 1e-5f;
    // Q80 weights and a Q80 TP sync type on purpose: the activation wire
    // format must not follow either of them.
    h.weightType = F_Q80;
    h.syncType = F_Q80;
    h.kvFloatType = F_32;
    h.shadowKvType = F_32;
    h.ppFloatType = ppFloatType;
    h.dim = 256u;
    h.hiddenDim = 512u;
    h.nLayers = 8u;
    h.nHeads = 8u;
    h.headDim = 32u;
    h.nKvHeads = 8u;
    h.vocabSize = 1024u;
    h.seqLen = 64u;
    h.origSeqLen = 64u;
    h.qDim = h.headDim * h.nHeads;
    h.kvDim = h.headDim * h.nKvHeads;
    return h;
}

static void checkPpActivationGraph(NnFloatType ppFloatType) {
    LlmHeader header = makePpTestHeader(ppFloatType);
    const NnUint nNodes = 4u;
    const NnUint nBatches = 1u;

    std::vector<NnStageDef> stageDefs;
    for (NnUint s = 0u; s < nNodes; ++s) {
        NnStageDef def;
        def.nLayers = 2u;
        def.tpRatios.push_back(1.0f);
        def.layersExplicit = true;
        stageDefs.push_back(def);
    }
    NnUnevenPartitionPlan plan = createPartitionPlan(
        stageDefs, header.nHeads, header.nKvHeads, header.vocabSize, header.hiddenDim, header.dim);
    LlmNet net = buildLlmNetUneven(&header, nNodes, nBatches, &plan);

    const bool q80 = (ppFloatType == F_Q80);
    const NnUint xPipe = findPipeIndexByName(&net.netConfig, "X");
    const NnUint ppPipe = findPipeIndexByName(&net.netConfig, "X_PP");

    // 1. X is always FP32, whatever the wire format is.
    assert(xPipe != (NnUint)-1);
    assert(net.netConfig.pipes[xPipe].size.floatType == F_32);
    assert(net.xPipeIndex == xPipe);

    // 2. X_PP exists exactly once for Q80 and not at all for F_32, and the net
    //    reports the pipe the handoff really uses.
    if (q80) {
        assert(ppPipe != (NnUint)-1);
        assert(countNamedPipe(&net.netConfig, "X_PP") == 1u);
        assert(net.netConfig.pipes[ppPipe].size.floatType == F_Q80);
        assert(net.ppWirePipeIndex == ppPipe);
        // Wire bytes are the Q80 block layout, not a plain quarter: each 32
        // element block carries a 2-byte fp16 scale plus 32 int8 codes, so a
        // 3072-dim activation is 96 * 34 = 3264 bytes instead of 12288.
        assert((header.dim % Q80_BLOCK_SIZE) == 0u);
        const NnSize expectedWireBytes = (NnSize)(header.dim / Q80_BLOCK_SIZE) * sizeof(NnBlockQ80);
        assert(net.netConfig.pipes[ppPipe].size.nBytes == expectedWireBytes);
        assert(net.netConfig.pipes[ppPipe].size.nBytes < net.netConfig.pipes[xPipe].size.nBytes);
    } else {
        assert(ppPipe == (NnUint)-1);
        assert(countNamedPipe(&net.netConfig, "X_PP") == 0u);
        assert(net.ppWirePipeIndex == net.xPipeIndex);
    }
    const NnUint wirePipe = q80 ? ppPipe : xPipe;

    for (NnUint nodeIndex = 0u; nodeIndex < nNodes; ++nodeIndex) {
        const NnNodeConfig *node = &net.nodeConfigs[nodeIndex];
        const bool isFirst = (nodeIndex == 0u);
        const bool isLast = (nodeIndex == nNodes - 1u);

        // 3. Sender: pp_cast_out writes the wire pipe and the send names it.
        if (!isLast) {
            const NnOpConfig *castOut = findOpByName(node, "pp_cast_out");
            assert(castOut != nullptr);
            assert(castOut->code == OP_CAST);
            assert(castOut->output.type == PNTR_BATCH);
            assert(castOut->output.source == SRC_PIPE);
            assert(castOut->output.pointerIndex == wirePipe);
            assert(findPpSyncPipeIndex(node, SYNC_PP_SEND) == wirePipe);
            // The right-boundary snapshot the failover replay keeps must stay
            // F_32: the quantization is the cast's job, not the cache's.
            const NnOpConfig *stageCache = findOpByName(node, "pp_stage_cache");
            assert(stageCache != nullptr);
            assert(stageCache->output.source == SRC_BUFFER);
            const NnUint cacheIndex = stageCache->output.pointerIndex;
            assert(node->buffers[cacheIndex].size.floatType == F_32);
        } else {
            assert(findPpSyncPipeIndex(node, SYNC_PP_SEND) == (NnUint)-1);
        }

        // 4. Receiver: pp_recv reads the wire pipe; at Q80 a second segment
        //    dequantizes X_PP into X and only then broadcasts inside the stage.
        if (!isFirst) {
            assert(findPpSyncPipeIndex(node, SYNC_PP_RECV) == wirePipe);

            const NnOpConfig *castIn = findOpByName(node, "pp_cast_in");
            if (q80) {
                assert(castIn != nullptr);
                assert(castIn->code == OP_CAST);
                assert(castIn->input.source == SRC_PIPE);
                assert(castIn->input.pointerIndex == ppPipe);
                assert(castIn->output.source == SRC_PIPE);
                assert(castIn->output.pointerIndex == xPipe);
                // pp_cast_in is followed by an F_32 broadcast, not a Q80 one:
                // the TP sync precision never changes.
                const NnSegmentConfig *castInSeg = findSegmentByName(node, "pp_cast_in");
                assert(castInSeg != nullptr && castInSeg->nSyncs == 1u);
                assert(castInSeg->syncs[0].syncType == SYNC_WITH_ROOT);
                assert(castInSeg->syncs[0].pipeIndex == xPipe);
                // And the F_32 receive no longer broadcasts on its own, or the
                // stage would publish the still-quantized buffer.
                const NnUint recvPipe = findPpSyncPipeIndex(node, SYNC_PP_RECV);
                assert(recvPipe != xPipe);
            } else {
                assert(castIn == nullptr);
            }
        } else {
            assert(findPpSyncPipeIndex(node, SYNC_PP_RECV) == (NnUint)-1);
            assert(findOpByName(node, "pp_cast_in") == nullptr);
        }

        // 5. Nothing else moved: the stage's first attention still reads X at
        //    F_32, which is the invariant shadow / takeover / rollback rely on.
        if (!isFirst) {
            const NnOpConfig *blockCast = findOpByName(node, "block_cast_x_pp");
            assert(blockCast != nullptr);
            assert(blockCast->input.pointerIndex == xPipe);
            assert(blockCast->output.source == SRC_BUFFER);
        }
    }

    releaseLlmNet(&net);
    releasePartitionPlan(&plan);
    std::cout << "  [通过] pp_float_type=" << floatTypeToString(ppFloatType)
              << " PP activation graph (X=F_32, wire="
              << (q80 ? "X_PP F_Q80" : "X F_32") << ")" << std::endl;
}

// The 32-alignment guard. The main graph test above deliberately uses F_Q80
// weights, which already constrain dim to 32, so these two checks use FP32
// weights: then the *only* thing that can require 32-alignment is the PP wire,
// which is exactly the guard under test.
static LlmHeader makeAlignedPpTestHeader(NnFloatType ppFloatType, NnUint dim) {
    LlmHeader h = makePpTestHeader(ppFloatType);
    h.weightType = F_32;
    h.syncType = F_32;
    h.dim = dim;
    h.hiddenDim = dim * 2u;
    h.vocabSize = 32u;
    h.seqLen = 32u;
    h.origSeqLen = 32u;
    return h;
}

static std::vector<NnStageDef> makeTwoStageDefs() {
    std::vector<NnStageDef> stageDefs;
    for (NnUint s = 0u; s < 2u; ++s) {
        NnStageDef def;
        def.nLayers = 4u;
        def.tpRatios.push_back(1.0f);
        def.layersExplicit = true;
        stageDefs.push_back(def);
    }
    return stageDefs;
}

static void checkPpActivationAlignedDimBuilds() {
    LlmHeader header = makeAlignedPpTestHeader(F_Q80, 288u); // 9 * 32
    std::vector<NnStageDef> stageDefs = makeTwoStageDefs();
    NnUnevenPartitionPlan plan = createPartitionPlan(
        stageDefs, header.nHeads, header.nKvHeads, header.vocabSize, header.hiddenDim, header.dim);
    LlmNet net = buildLlmNetUneven(&header, 2u, 1u, &plan);
    assert(findPipeIndexByName(&net.netConfig, "X_PP") != (NnUint)-1);
    releaseLlmNet(&net);
    releasePartitionPlan(&plan);
    std::cout << "  [通过] pp_float_type=q80 32-aligned dim builds an X_PP pipe" << std::endl;
}

// A dim Q80 cannot block must be rejected rather than build a pipe whose byte
// layout no kernel agrees on.
static void checkPpActivationRejectsMisalignedDim() {
    LlmHeader header = makeAlignedPpTestHeader(F_Q80, 250u); // not a multiple of 32
    std::vector<NnStageDef> stageDefs = makeTwoStageDefs();
    NnUnevenPartitionPlan plan = createPartitionPlan(
        stageDefs, header.nHeads, header.nKvHeads, header.vocabSize, header.hiddenDim, header.dim);

    bool rejected = false;
    std::string message;
    try {
        LlmNet net = buildLlmNetUneven(&header, 2u, 1u, &plan);
        releaseLlmNet(&net);
    } catch (const std::exception &e) {
        rejected = true;
        message = e.what();
    }
    releasePartitionPlan(&plan);
    assert(rejected);
    assert(message.find("32-aligned") != std::string::npos);
    std::cout << "  [通过] pp_float_type=q80 rejects a non-32-aligned dim (" << message << ")" << std::endl;
}

int main() {
    std::cout << "--- [buildLlmNetUneven] PP activation wire graph test ---" << std::endl;
    try {
        checkPpActivationGraph(F_32);
        checkPpActivationGraph(F_Q80);
        checkPpActivationAlignedDimBuilds();
        checkPpActivationRejectsMisalignedDim();
    } catch (const std::exception &e) {
        std::cerr << "测试失败: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "\n--- 所有 [pp-float-type] 图构建测试通过 ---" << std::endl;
    return 0;
}
