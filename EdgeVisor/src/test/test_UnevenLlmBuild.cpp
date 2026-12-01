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

// True when the node has a sync-only segment whose only sync is `type`.
// pp_recv / pp_x_broadcast carry no op, so findSegmentByName cannot see them.
static bool hasSyncOnlySegment(const NnNodeConfig *node, NnSyncType type) {
    if (node == nullptr) return false;
    for (NnUint s = 0u; s < node->nSegments; ++s) {
        const NnSegmentConfig &seg = node->segments[s];
        if (seg.nOps != 0u || seg.nSyncs != 1u) continue;
        if (seg.syncs[0].syncType == type) return true;
    }
    return false;
}

static NnUint findPipeIndexByName(const NnNetConfig *netConfig, const char *name) {
    if (netConfig == nullptr) return (NnUint)-1;    for (NnUint i = 0u; i < netConfig->nPipes; ++i) {
        if (netConfig->pipes[i].name != nullptr && std::strcmp(netConfig->pipes[i].name, name) == 0) return i;
    }
    return (NnUint)-1;
}

static NnUint countNamedPipe(const NnNetConfig *netConfig, const char *name) {    NnUint count = 0u;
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

// ---------------------------------------------------------------------------
// --pp-float-type dynamic / auto
//
// The dynamic graph is the Q80 graph plus a second, FP32 cast on the send side.
// Both casts and the receiver's dequantize segment must exist, because the
// transport picks one cast per token from the measured link bandwidth. The
// static graphs must not grow a pp_cast_out_f32 at all, or a static run would
// change its wire bytes.
// ---------------------------------------------------------------------------

static void checkPpDynamicGraph() {
    LlmHeader header = makePpTestHeader(F_Q80);
    header.ppDynamicMode = true;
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

    const NnUint xPipe = findPipeIndexByName(&net.netConfig, "X");
    const NnUint ppPipe = findPipeIndexByName(&net.netConfig, "X_PP");
    // 1. The dynamic graph allocates X_PP exactly like q80 does.
    assert(xPipe != (NnUint)-1);
    assert(ppPipe != (NnUint)-1);
    assert(countNamedPipe(&net.netConfig, "X_PP") == 1u);
    assert(net.netConfig.pipes[xPipe].size.floatType == F_32);
    assert(net.netConfig.pipes[ppPipe].size.floatType == F_Q80);
    assert(net.ppWirePipeIndex == ppPipe);

    for (NnUint nodeIndex = 0u; nodeIndex < nNodes; ++nodeIndex) {
        const NnNodeConfig *node = &net.nodeConfigs[nodeIndex];
        const bool isFirst = (nodeIndex == 0u);
        const bool isLast = (nodeIndex == nNodes - 1u);

        if (!isLast) {
            // 2. Sender holds both casts, each writing its own pipe.
            const NnOpConfig *castQ80 = findOpByName(node, "pp_cast_out");
            const NnOpConfig *castF32 = findOpByName(node, "pp_cast_out_f32");
            assert(castQ80 != nullptr);
            assert(castF32 != nullptr);
            assert(castQ80->code == OP_CAST && castF32->code == OP_CAST);
            assert(castQ80->output.source == SRC_PIPE && castQ80->output.pointerIndex == ppPipe);
            assert(castF32->output.source == SRC_PIPE && castF32->output.pointerIndex == xPipe);
            assert(castQ80->input.source == SRC_BUFFER && castF32->input.source == SRC_BUFFER);
            // Both read the same F_32 stage-output snapshot.
            assert(castQ80->input.pointerIndex == castF32->input.pointerIndex);
            // Each cast is its own one-op segment, so a GPU backend can gate
            // exactly one of them per token.
            const NnSegmentConfig *q80Seg = findSegmentByName(node, "pp_cast_out");
            const NnSegmentConfig *f32Seg = findSegmentByName(node, "pp_cast_out_f32");
            assert(q80Seg != nullptr && q80Seg->nOps == 1u && q80Seg->nSyncs == 0u);
            assert(f32Seg != nullptr && f32Seg->nOps == 1u && f32Seg->nSyncs == 0u);
            assert(q80Seg != f32Seg);
            // 3. The send names X: it is the pipe the F32 framing reads, and
            //    the Q80 framing already has its blocks in X_PP by then.
            assert(findPpSyncPipeIndex(node, SYNC_PP_SEND) == xPipe);
        } else {
            assert(findOpByName(node, "pp_cast_out") == nullptr);
            assert(findOpByName(node, "pp_cast_out_f32") == nullptr);
        }

        if (!isFirst) {
            // 4. Receiver always lands the packet in X_PP and dequantizes into
            //    X; the executor skips that cast when the header said F32.
            assert(findPpSyncPipeIndex(node, SYNC_PP_RECV) == ppPipe);
            const NnOpConfig *castIn = findOpByName(node, "pp_cast_in");
            assert(castIn != nullptr);
            assert(castIn->input.pointerIndex == ppPipe);
            assert(castIn->output.pointerIndex == xPipe);
            // The cast is its own one-op segment so a GPU backend can gate it,
            // and the FP32 broadcast that has to run every token lives in the
            // segment right after it.
            const NnSegmentConfig *castInSeg = findSegmentByName(node, "pp_cast_in");
            assert(castInSeg != nullptr && castInSeg->nSyncs == 0u);
            // The FP32 broadcast that has to run every token is its own
            // sync-only segment right after the (gated) cast.
            assert(hasSyncOnlySegment(node, SYNC_WITH_ROOT));
            NnUint rootBroadcastPipe = (NnUint)-1;
            for (NnUint s = 0u; s < node->nSegments; ++s) {
                const NnSegmentConfig &seg = node->segments[s];
                if (seg.nOps == 0u && seg.nSyncs == 1u && seg.syncs[0].syncType == SYNC_WITH_ROOT)
                    rootBroadcastPipe = seg.syncs[0].pipeIndex;
            }
            assert(rootBroadcastPipe == xPipe);
            // And the F_32 receive no longer broadcasts on its own, or the
            // stage would publish the still-quantized buffer.
            const NnUint recvPipe = findPpSyncPipeIndex(node, SYNC_PP_RECV);
            assert(recvPipe != xPipe);
        } else {
            assert(findPpSyncPipeIndex(node, SYNC_PP_RECV) == (NnUint)-1);
            assert(findOpByName(node, "pp_cast_in") == nullptr);
        }
    }

    releaseLlmNet(&net);
    releasePartitionPlan(&plan);
    std::cout << "  [通过] pp_float_type=dynamic PP activation graph (both casts, X_PP wire)" << std::endl;
}

// A static run must not grow the second cast: that is what keeps its framing
// and its wire byte count identical to the pre-dynamic build.
static void checkStaticGraphHasNoDynamicCast() {
    for (NnFloatType type : {F_32, F_Q80}) {
        LlmHeader header = makePpTestHeader(type);
        const NnUint nNodes = 4u;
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
        LlmNet net = buildLlmNetUneven(&header, nNodes, 1u, &plan);
        for (NnUint nodeIndex = 0u; nodeIndex < nNodes; ++nodeIndex) {
            assert(findOpByName(&net.nodeConfigs[nodeIndex], "pp_cast_out_f32") == nullptr);
        }
        if (type == F_Q80) {
            // A static q80 send still names X_PP, so its single cast is the
            // only writer of the pipe the sync reads.
            assert(findPpSyncPipeIndex(&net.nodeConfigs[0], SYNC_PP_SEND) ==
                   findPipeIndexByName(&net.netConfig, "X_PP"));
        } else {
            assert(findPpSyncPipeIndex(&net.nodeConfigs[0], SYNC_PP_SEND) ==
                   findPipeIndexByName(&net.netConfig, "X"));
        }
        releaseLlmNet(&net);
        releasePartitionPlan(&plan);
        std::cout << "  [通过] static pp_float_type=" << floatTypeToString(type)
                  << " emits no pp_cast_out_f32" << std::endl;
    }
}

// Dynamic also has to honour the 32-alignment guard, because it allocates the
// same Q80 X_PP pipe.
static void checkPpDynamicRejectsMisalignedDim() {
    LlmHeader header = makeAlignedPpTestHeader(F_Q80, 250u);
    header.ppDynamicMode = true;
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
    std::cout << "  [通过] pp_float_type=dynamic rejects a non-32-aligned dim" << std::endl;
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
        checkPpDynamicGraph();
        checkStaticGraphHasNoDynamicCast();
        checkPpDynamicRejectsMisalignedDim();
    } catch (const std::exception &e) {
        std::cerr << "测试失败: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "\n--- 所有 [pp-float-type] 图构建测试通过 ---" << std::endl;
    return 0;
}
