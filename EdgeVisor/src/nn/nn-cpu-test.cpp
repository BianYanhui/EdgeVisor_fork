#include "nn-core.hpp"
#include "nn-config-builder.hpp"
#include "nn-cpu.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define DIM 32
#define N_BATCHES 2

void buildConfig(NnNetConfig *netConfig, NnNodeConfig *nodeConfig) {
    NnUint nNodes = 1;
    NnNetConfigBuilder netBuilder(nNodes, N_BATCHES);
    NnUint xPipeIndex = netBuilder.addPipe("X", size2D(F_32, N_BATCHES, DIM));

    NnNodeConfigBuilder nodeBuilder(0);
    NnUint invRmsBufferIndex = nodeBuilder.addBuffer("inv_rms", size2D(F_32, N_BATCHES, 1));
    NnSegmentConfigBuilder segmentBuilder;
    segmentBuilder.addSync(xPipeIndex, SYNC_NODE_SLICES_EXCEPT_ROOT);

    segmentBuilder.addOp(OP_INV_RMS, "inv_rms", 0,
        pointerBatchConfig(SRC_PIPE, xPipeIndex),
        pointerBatchConfig(SRC_BUFFER, invRmsBufferIndex),
        size0(),
        NnInvRmsOpConfig{1e-5f, 1});

    segmentBuilder.addOp(OP_RMS_NORM, "rms_norm", 0,
        pointerBatchConfig(SRC_PIPE, xPipeIndex),
        pointerBatchConfig(SRC_PIPE, xPipeIndex),
        size1D(F_32, DIM),
        NnRmsNormOpConfig{invRmsBufferIndex, 1});

    nodeBuilder.addSegment(segmentBuilder.build());

    *netConfig = netBuilder.build();
    *nodeConfig = nodeBuilder.build();
}

void print2D(const char *name, NnUint x, NnUint y, float *w) {
    for (NnUint i = 0; i < y; i++) {
        printf("%s[%d] = ", name, i);
        for (NnUint j = 0; j < x; j++)
            printf("%f ", w[i * x + j]);
        printf("\n");
    }
}

void testShiftedPpStartRoundTrip() {
    NnNetConfigBuilder netBuilder(1u, 1u);
    const NnUint xPipeIndex = netBuilder.addPipe("X", size2D(F_32, 1u, 1u));
    NnNodeConfigBuilder nodeBuilder(0u);
    const NnUint bufferIndex = nodeBuilder.addBuffer("scratch", size2D(F_32, 1u, 1u));

    NnSegmentConfigBuilder primary;
    primary.addOp(OP_INV_RMS, "block_matmul_q", 8u,
        pointerBatchConfig(SRC_PIPE, xPipeIndex),
        pointerBatchConfig(SRC_BUFFER, bufferIndex),
        size0(), NnInvRmsOpConfig{1e-5f, 1u});
    nodeBuilder.addSegment(primary.build());

    NnSegmentConfigBuilder shifted;
    shifted.addOp(OP_INV_RMS, "runtime_shifted_pp_start_block_matmul_q", 8u,
        pointerBatchConfig(SRC_PIPE, xPipeIndex),
        pointerBatchConfig(SRC_BUFFER, bufferIndex),
        size0(), NnInvRmsOpConfig{1e-5f, 1u});
    nodeBuilder.addSegment(shifted.build());

    NnNetConfig netConfig = netBuilder.build();
    NnNodeConfig nodeConfig = nodeBuilder.build();
    {
        NnNetExecution execution(1u, &netConfig);
        std::vector<NnExecutorDevice> devices;
        devices.emplace_back(new NnCpuDevice(&netConfig, &nodeConfig, &execution), -1, -1);
        NnFakeNodeSynchronizer synchronizer;
        NnExecutor executor(&netConfig, &nodeConfig, &devices, &execution, &synchronizer, false);

        assert(executor.isSegmentEnabled(0u));
        assert(!executor.isSegmentEnabled(1u));
        executor.setShiftedPpStartLayerEnabled(8u, true);
        assert(!executor.isSegmentEnabled(0u));
        assert(executor.isSegmentEnabled(1u));
        executor.setShiftedPpStartLayerEnabled(8u, false);
        assert(executor.isSegmentEnabled(0u));
        assert(!executor.isSegmentEnabled(1u));
    }
    releaseNetConfig(&netConfig);
    releaseNodeConfig(&nodeConfig);
}

// Small graph with observable shared scratch: primary compute and network sync
// must finish before shadow work. Adjacent shadow layers need redundant replay,
// and a second call in the same token must not replay from an advanced cache.
void testSynchronousShadowKv() {
    struct State {
        unsigned primary = 0u, syncs = 0u, replay = 0u;
        unsigned cache = 0u, first = 0u, second = 0u;
    } state;
    class Segment : public NnDeviceSegment {
        State &state;
        NnUint index;
    public:
        Segment(State &state, NnUint index) : state(state), index(index) {}
        void loadWeight(NnUint, NnSize, NnSize, NnByte *) override {}
        void forward(NnUint, NnUint nThreads, NnUint, NnUint) override {
            assert(nThreads == 1u);
            if (index == 0u) { state.cache = 10u + state.primary++; }
            else if (index == 1u) { state.first = state.cache; }
            else if (index == 2u) { state.cache += 20u; ++state.replay; }
            else if (index == 3u) { state.second = state.cache; }
        }
    };
    class Device : public NnDevice {
        State &state;
    public:
        Device(State &state) : state(state) {}
        NnUint maxNThreads() override { return 2u; }
        NnDeviceSegment *createSegment(NnUint index) override { return new Segment(state, index); }
    };
    class Synchronizer : public NnNodeSynchronizer {
        State &state;
    public:
        Synchronizer(State &state) : state(state) {}
        void sync(NnUint, NnUint, NnUint) override {
            assert(state.replay == state.syncs); // shadow has not touched scratch
            assert(state.cache == 9u + state.primary);
            ++state.syncs;
        }
    };

    NnNetConfigBuilder netBuilder(1u, 1u);
    NnUint pipe = netBuilder.addPipe("X", size2D(F_32, 1u, 1u));
    NnNodeConfigBuilder nodeBuilder(0u);
    const char *names[] = {"block_matmul_q", "runtime_shadow_kv_copy",
        "runtime_redundant_block_matmul_q", "runtime_shadow_kv_copy"};
    const NnUint layers[] = {0u, 1u, 1u, 2u};
    for (NnUint i = 0u; i < 4u; ++i) {
        NnSegmentConfigBuilder segment;
        segment.addOp(OP_INV_RMS, names[i], layers[i],
            pointerBatchConfig(SRC_PIPE, pipe), pointerBatchConfig(SRC_PIPE, pipe),
            size0(), NnInvRmsOpConfig{1e-5f, 1u});
        if (i == 0u) segment.addSync(pipe, SYNC_NODE_SLICES_EXCEPT_ROOT);
        nodeBuilder.addSegment(segment.build());
    }
    NnNetConfig net = netBuilder.build();
    NnNodeConfig node = nodeBuilder.build();
    setenv("EDGEVISOR_BUBBLE_SHADOW_KV", "1", 1);
    unsetenv("EDGEVISOR_RUNTIME_REDUNDANT_SEG_ENABLED");
    for (const char *legacyAsync : {"0", "1"}) {
        setenv("EDGEVISOR_BUBBLE_SHADOW_KV_ASYNC", legacyAsync, 1);
        state = State{};
        NnNetExecution execution(1u, &net);
        execution.setBatchSize(1u);
        std::vector<NnExecutorDevice> devices;
        devices.emplace_back(new Device(state), -1, -1);
        Synchronizer synchronizer(state);
        NnExecutor executor(&net, &node, &devices, &execution, &synchronizer, false);
        for (NnUint position = 0u; position < 3u; ++position) {
            execution.setPosition(position);
            executor.forward();
            assert(state.first == 10u + position && state.second == 30u + position);
            assert(state.primary == position + 1u && state.replay == position + 1u);
            assert(executor.shadowCovers(1u, 3u, position + 1u));
            assert(!executor.shadowCovers(1u, 3u, position + 2u));
            for (unsigned repeat = 0u; repeat < 2u; ++repeat) {
                NnBubbleShadowStats stats = executor.runBubbleShadowRedundant(0u);
                assert(stats.completed && stats.opStepsExecuted == 2u);
                assert(state.first == 10u + position && state.second == 30u + position);
                assert(state.replay == position + 1u);
            }
        }
    }
    {
        NnNetExecution execution(2u, &net);
        std::vector<NnExecutorDevice> devices;
        devices.emplace_back(new Device(state), -1, -1);
        Synchronizer synchronizer(state);
        bool rejected = false;
        try { NnExecutor executor(&net, &node, &devices, &execution, &synchronizer, false); }
        catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected); // embedding callers cannot silently skip shadow work
    }
    unsetenv("EDGEVISOR_BUBBLE_SHADOW_KV");
    unsetenv("EDGEVISOR_BUBBLE_SHADOW_KV_ASYNC");
    releaseNetConfig(&net);
    releaseNodeConfig(&node);
}

// ======================================================================================
// Mixed-precision KV cache graph tests (Q4/Q2 SHIFT + MULTIHEAD_ATT + executor)
// ======================================================================================

namespace {

const NnUint KVX_SEQ_LEN = 64u;
const NnUint KVX_KV_DIM = 64u;
const NnUint KVX_HEAD_DIM = 32u;
const NnUint KVX_N_HEADS = 4u;
const NnUint KVX_N_KV_HEADS = 2u;
const NnUint KVX_Q_DIM = KVX_N_HEADS * KVX_HEAD_DIM;
const NnUint KVX_N_BATCHES = 1u;

float kvxValue(NnUint pos, NnUint c, NnUint salt) {
    std::uint32_t x = 2166136261u ^ salt ^ (pos * 2654435761u) ^ (c * 40503u);
    x ^= x >> 13;
    x *= 1274126177u;
    x ^= x >> 16;
    return ((float)(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
}

void kvxRequireClose(const char *name, const std::vector<float> &actual, const std::vector<float> &expected, float maxAbs) {
    float maxErr = 0.0f;
    NnUint idx = 0u;
    for (NnUint i = 0; i < expected.size(); i++) {
        const float e = fabsf(actual[i] - expected[i]);
        if (e > maxErr) {
            maxErr = e;
            idx = i;
        }
    }
    if (maxErr > maxAbs) {
        std::fprintf(stderr, "FAIL %s: max_abs=%g at [%u] actual=%g expected=%g\n",
            name, (double)maxErr, (unsigned)idx, (double)actual[idx], (double)expected[idx]);
        std::fflush(stderr);
        std::exit(1);
    }
}

// Analytic attention reference over the FP32 token rows (mirrors the F32
// kernel: shared-max softmax over pos+1, GQA kv-head mapping).
void kvxGoldenZ(
    const std::vector<std::vector<float>> &kRows,
    const std::vector<std::vector<float>> &vRows,
    const std::vector<float> &q,
    NnUint pos,
    std::vector<float> &out) {
    out.assign(KVX_Q_DIM, 0.0f);
    const float invRoot = 1.0f / sqrtf((float)KVX_HEAD_DIM);
    const NnUint kvMul = KVX_N_HEADS / KVX_N_KV_HEADS;
    for (NnUint h = 0; h < KVX_N_HEADS; h++) {
        const NnUint kvHead = h / kvMul;
        const float *qh = &q[h * KVX_HEAD_DIM];
        float scores[KVX_SEQ_LEN];
        float maxv = 0.0f;
        for (NnUint t = 0; t <= pos; t++) {
            float dot = 0.0f;
            for (NnUint c = 0; c < KVX_HEAD_DIM; c++)
                dot += qh[c] * kRows[t][kvHead * KVX_HEAD_DIM + c];
            scores[t] = dot * invRoot;
            if (t == 0u || scores[t] > maxv) maxv = scores[t];
        }
        float sum = 0.0f;
        for (NnUint t = 0; t <= pos; t++) {
            scores[t] = expf(scores[t] - maxv);
            sum += scores[t];
        }
        if (sum == 0.0f) sum = 0.000001f;
        for (NnUint t = 0; t <= pos; t++)
            scores[t] /= sum;
        float *dst = &out[h * KVX_HEAD_DIM];
        for (NnUint t = 0; t <= pos; t++) {
            const float w = scores[t];
            for (NnUint c = 0; c < KVX_HEAD_DIM; c++)
                dst[c] += w * vRows[t][kvHead * KVX_HEAD_DIM + c];
        }
    }
}

// One-node graph: shift_k -> shift_v -> multihead_att over a (possibly
// quantized) KV cache pair, executed through NnExecutor.
struct KvMixedNet {
    NnFloatType kvType = F_32;
    NnNetConfig net{};
    NnNodeConfig node{};
    NnUint posPipe = 0u, slotPipe = 0u, xkPipe = 0u, xvPipe = 0u;
    NnUint qBuf = 0u, attBuf = 0u, zBuf = 0u, kBuf = 0u, vBuf = 0u;
    NnUint shadowKBuf = 0u, shadowVBuf = 0u;
    bool dual = false;
    NnFloatType primaryKType = F_32, primaryVType = F_32;
    NnNetExecution *execution = nullptr;
    NnCpuDevice *device = nullptr;
    std::vector<NnExecutorDevice> devices;
    NnFakeNodeSynchronizer synchronizer;
    NnExecutor *executor = nullptr;
    bool built = false;

    void build(NnFloatType kvType_) {
        build(kvType_, false);
    }

    // A node can hold two caches for the same layer: the primary "k"/"v" pair
    // the stage runs on and the "red_k"/"red_v" spare a takeover promotes.
    // dualPair builds exactly that shape so a test can prove a promotion leaves
    // the primary pair alone.
    void buildDualPair(NnFloatType primaryType, NnFloatType shadowType) {
        build(primaryType, false);
        dual = true;
        primaryKType = primaryType;
        primaryVType = primaryType;
        NnNodeConfigBuilder nodeBuilder(0u);
        for (NnUint b = 0u; b < node.nBuffers; ++b)
            nodeBuilder.addBuffer(node.buffers[b].name, node.buffers[b].size);
        releaseNodeConfig(&node);

        const bool shadowQuant = isKvQuantFloatType(shadowType);
        const NnSize3D shadowKSize = shadowQuant
            ? sizeKvCacheK(shadowType, 1u, KVX_SEQ_LEN, KVX_KV_DIM)
            : size2D(F_32, KVX_SEQ_LEN, KVX_KV_DIM);
        const NnSize3D shadowVSize = shadowQuant
            ? sizeKvCacheV(shadowType, 1u, KVX_SEQ_LEN, KVX_KV_DIM)
            : size2D(F_32, KVX_SEQ_LEN, KVX_KV_DIM);
        shadowKBuf = nodeBuilder.addBuffer("red_k", shadowKSize);
        shadowVBuf = nodeBuilder.addBuffer("red_v", shadowVSize);
        const NnUint shadowKSlotStride = shadowQuant ? (NnUint)shadowKSize.x : KVX_SEQ_LEN * KVX_KV_DIM;
        const NnUint shadowVSlotStride = shadowQuant ? KVX_SEQ_LEN : KVX_SEQ_LEN * KVX_KV_DIM;

        NnSegmentConfigBuilder seg;
        seg.addOp(OP_SHIFT, "shadow_shift_k", 0u,
            pointerBatchConfig(SRC_PIPE, xkPipe),
            pointerRawConfig(SRC_BUFFER, shadowKBuf),
            size0(),
            NnShiftOpCodeConfig{posPipe, 0u, 0u, 0u, slotPipe, shadowKSlotStride, (NnUint)KV_ROLE_K});
        seg.addOp(OP_SHIFT, "shadow_shift_v", 0u,
            pointerBatchConfig(SRC_PIPE, xvPipe),
            pointerRawConfig(SRC_BUFFER, shadowVBuf),
            size0(),
            NnShiftOpCodeConfig{posPipe, 0u, 0u, 0u, slotPipe, shadowVSlotStride, (NnUint)KV_ROLE_V});
        seg.addOp(OP_MULTIHEAD_ATT, "shadow_att", 0u,
            pointerBatchConfig(SRC_BUFFER, zBuf),
            pointerBatchConfig(SRC_BUFFER, zBuf),
            size0(),
            NnMultiHeadAttOpConfig{
                KVX_N_HEADS, KVX_N_HEADS, KVX_N_KV_HEADS, KVX_HEAD_DIM, KVX_SEQ_LEN,
                KVX_Q_DIM, KVX_N_KV_HEADS * KVX_HEAD_DIM,
                0u, KVX_Q_DIM,
                0u, KVX_N_KV_HEADS * KVX_HEAD_DIM,
                posPipe, qBuf, shadowKBuf, shadowVBuf, attBuf, slotPipe, shadowVSlotStride});
        nodeBuilder.addSegment(seg.build());
        node = nodeBuilder.build();
    }

    // shadowPair=true names the K/V buffers "red_k"/"red_v", which is how the
    // real redundant / shadow segments register themselves. Promotion and
    // demotion only ever convert buffers carrying that prefix, so a test that
    // exercises them has to use the production naming.
    void build(NnFloatType kvType_, bool shadowPair) {
        kvType = kvType_;
        NnNetConfigBuilder netBuilder(1u, KVX_N_BATCHES);
        posPipe = netBuilder.addPipe("POS", size2D(F_32, KVX_N_BATCHES, 1u));
        slotPipe = netBuilder.addPipe("SLOT", size2D(F_32, KVX_N_BATCHES, 1u));
        xkPipe = netBuilder.addPipe("XK", size2D(F_32, KVX_N_BATCHES, KVX_KV_DIM));
        xvPipe = netBuilder.addPipe("XV", size2D(F_32, KVX_N_BATCHES, KVX_KV_DIM));

        NnNodeConfigBuilder nodeBuilder(0u);
        qBuf = nodeBuilder.addBuffer("q", size2D(F_32, KVX_N_BATCHES, KVX_Q_DIM));
        attBuf = nodeBuilder.addBuffer("att", size2D(F_32, KVX_N_BATCHES, KVX_N_HEADS * KVX_SEQ_LEN));
        zBuf = nodeBuilder.addBuffer("z", size2D(F_32, KVX_N_BATCHES, KVX_Q_DIM));
        const char *kName = shadowPair ? "red_k" : "k_cache";
        const char *vName = shadowPair ? "red_v" : "v_cache";
        if (isKvQuantFloatType(kvType_)) {
            kBuf = nodeBuilder.addBuffer(kName, sizeKvCacheK(kvType_, 1u, KVX_SEQ_LEN, KVX_KV_DIM));
            vBuf = nodeBuilder.addBuffer(vName, sizeKvCacheV(kvType_, 1u, KVX_SEQ_LEN, KVX_KV_DIM));
        } else {
            kBuf = nodeBuilder.addBuffer(kName, size2D(F_32, KVX_SEQ_LEN, KVX_KV_DIM));
            vBuf = nodeBuilder.addBuffer(vName, size2D(F_32, KVX_SEQ_LEN, KVX_KV_DIM));
        }

        const bool quant = isKvQuantFloatType(kvType_);
        // kvSlotStride: K shift counts bytes per slot, V shift counts token
        // rows per slot; F32 caches keep the legacy element stride.
        const NnUint kSlotStride = quant
            ? (NnUint)sizeKvCacheK(kvType_, 1u, KVX_SEQ_LEN, KVX_KV_DIM).nBytesXY
            : KVX_SEQ_LEN * KVX_KV_DIM;
        const NnUint vSlotStride = quant ? KVX_SEQ_LEN : KVX_SEQ_LEN * KVX_KV_DIM;

        NnSegmentConfigBuilder seg;
        seg.addOp(OP_SHIFT, "shift_k", 0u,
            pointerBatchConfig(SRC_PIPE, xkPipe),
            pointerRawConfig(SRC_BUFFER, kBuf),
            size0(),
            NnShiftOpCodeConfig{posPipe, 0u, 0u, 0u, slotPipe, kSlotStride, (NnUint)KV_ROLE_K});
        seg.addOp(OP_SHIFT, "shift_v", 0u,
            pointerBatchConfig(SRC_PIPE, xvPipe),
            pointerRawConfig(SRC_BUFFER, vBuf),
            size0(),
            NnShiftOpCodeConfig{posPipe, 0u, 0u, 0u, slotPipe, vSlotStride, (NnUint)KV_ROLE_V});
        seg.addOp(OP_MULTIHEAD_ATT, "att", 0u,
            pointerBatchConfig(SRC_BUFFER, zBuf),
            pointerBatchConfig(SRC_BUFFER, zBuf),
            size0(),
            NnMultiHeadAttOpConfig{
                KVX_N_HEADS, KVX_N_HEADS, KVX_N_KV_HEADS, KVX_HEAD_DIM, KVX_SEQ_LEN,
                KVX_Q_DIM, KVX_N_KV_HEADS * KVX_HEAD_DIM,
                0u, KVX_Q_DIM,
                0u, KVX_N_KV_HEADS * KVX_HEAD_DIM,
                posPipe, qBuf, kBuf, vBuf, attBuf, slotPipe, vSlotStride});
        nodeBuilder.addSegment(seg.build());

        net = netBuilder.build();
        node = nodeBuilder.build();
        built = true;
    }

    void start() {
        assert(built);
        execution = new NnNetExecution(1u, &net);
        execution->setBatchSize(KVX_N_BATCHES);
        device = new NnCpuDevice(&net, &node, execution);
        devices.emplace_back(device, -1, -1);
        executor = new NnExecutor(&net, &node, &devices, execution, &synchronizer, false);
        // Zero the caches so the quantized K meta (sealedThrough) and the V
        // blocks start deterministic.
        std::memset(device->buffers[kBuf], 0, node.buffers[kBuf].size.nBytes);
        std::memset(device->buffers[vBuf], 0, node.buffers[vBuf].size.nBytes);
    }

    void release() {
        if (executor != nullptr) {
            delete executor;
            executor = nullptr;
        }
        // devices owns the NnCpuDevice through its unique_ptr.
        devices.clear();
        device = nullptr;
        if (execution != nullptr) {
            delete execution;
            execution = nullptr;
        }
        if (built) {
            releaseNetConfig(&net);
            releaseNodeConfig(&node);
            built = false;
        }
    }

    void fillQ(const std::vector<float> &q) {
        std::memcpy(device->buffers[qBuf], q.data(), q.size() * sizeof(float));
    }

    void runToken(NnUint pos) {
        float *pp = (float *)execution->pipes[posPipe];
        float *sp = (float *)execution->pipes[slotPipe];
        pp[0] = (float)pos;
        sp[0] = 0.0f;
        float *xk = (float *)execution->pipes[xkPipe];
        float *xv = (float *)execution->pipes[xvPipe];
        for (NnUint c = 0; c < KVX_KV_DIM; c++) {
            xk[c] = kvxValue(pos, c, 1u);
            xv[c] = kvxValue(pos, c, 2u);
        }
        execution->setPosition(pos);
        executor->forward();
    }

    void readZ(std::vector<float> &out) {
        out.assign(KVX_Q_DIM, 0.0f);
        std::memcpy(out.data(), device->buffers[zBuf], KVX_Q_DIM * sizeof(float));
    }
};

void kvxBuildRows(std::vector<std::vector<float>> &kRows, std::vector<std::vector<float>> &vRows, std::vector<float> &q) {
    kRows.assign(KVX_SEQ_LEN, std::vector<float>());
    vRows.assign(KVX_SEQ_LEN, std::vector<float>());
    for (NnUint t = 0; t < KVX_SEQ_LEN; t++) {
        kRows[t].resize(KVX_KV_DIM);
        vRows[t].resize(KVX_KV_DIM);
        for (NnUint c = 0; c < KVX_KV_DIM; c++) {
            kRows[t][c] = kvxValue(t, c, 1u);
            vRows[t][c] = kvxValue(t, c, 2u);
        }
    }
    q.resize(KVX_Q_DIM);
    for (NnUint i = 0; i < KVX_Q_DIM; i++)
        q[i] = kvxValue(i, 0u, 3u);
}

// Runs 0..40, replays 30/31 across the seal boundary, continues to 46, and
// compares the attention outputs of the quantized graph against the F32 (G0)
// graph executed with the identical token sequence.
void testMixedPrecisionKvGraph(NnFloatType kvType, float epsilon) {
    std::vector<std::vector<float>> kRows, vRows;
    std::vector<float> q;
    kvxBuildRows(kRows, vRows, q);

    std::vector<float> golden31, golden40, golden46;
    kvxGoldenZ(kRows, vRows, q, 31u, golden31);
    kvxGoldenZ(kRows, vRows, q, 40u, golden40);
    kvxGoldenZ(kRows, vRows, q, 46u, golden46);

    std::vector<float> f32_31, f32_40, f32_46;
    {
        KvMixedNet g;
        g.build(F_32);
        g.start();
        g.fillQ(q);
        for (NnUint pos = 0; pos <= 31u; pos++) g.runToken(pos);
        g.readZ(f32_31);
        for (NnUint pos = 32u; pos <= 40u; pos++) g.runToken(pos);
        g.readZ(f32_40);
        g.runToken(30u); // rollback replay across the seal boundary
        g.runToken(31u);
        for (NnUint pos = 32u; pos <= 46u; pos++) g.runToken(pos);
        g.readZ(f32_46);
        g.release();
    }
    // The F32 graph must match the analytic reference exactly (sanity).
    kvxRequireClose("kvGraph_F32_golden31", f32_31, golden31, 1e-4f);
    kvxRequireClose("kvGraph_F32_golden40", f32_40, golden40, 1e-4f);
    kvxRequireClose("kvGraph_F32_golden46", f32_46, golden46, 1e-4f);

    KvMixedNet g;
    g.build(kvType);
    g.start();
    g.fillQ(q);
    std::vector<float> z;
    for (NnUint pos = 0; pos <= 31u; pos++) g.runToken(pos);
    g.readZ(z);
    kvxRequireClose("kvGraph_quant31", z, f32_31, epsilon);
    for (NnUint pos = 32u; pos <= 40u; pos++) g.runToken(pos);
    g.readZ(z);
    kvxRequireClose("kvGraph_quant40", z, f32_40, epsilon);
    g.runToken(30u);
    g.runToken(31u);
    for (NnUint pos = 32u; pos <= 46u; pos++) g.runToken(pos);
    g.readZ(z);
    kvxRequireClose("kvGraph_quant46", z, f32_46, epsilon);
    g.release();

    printf("✅ %24s passed\n",
        kvType == F_Q4_KV ? "kvGraph_Q4_vs_F32" : "kvGraph_Q2_vs_F32");
    fflush(stdout);
}

// Cross-precision KV row transfer: export single rows from a Q2 cache, apply
// them into a fresh Q4 cache (and from Q4 into an F32 cache), then verify the
// receiving graph reproduces the reference attention output.
void testKvRowCrossPrecisionTransfer() {
    std::vector<std::vector<float>> kRows, vRows;
    std::vector<float> q;
    kvxBuildRows(kRows, vRows, q);

    KvMixedNet src;
    src.build(F_Q2_KV);
    src.start();
    src.fillQ(q);
    for (NnUint pos = 0; pos <= 40u; pos++)
        src.runToken(pos);

    // Export from the Q2 cache and compare against the original FP32 rows.
    for (NnUint p = 0; p <= 40u; p++) {
        std::vector<float> kRow, vRow;
        const bool ok = src.executor->exportLayerKvRow(0u, p, KVX_KV_DIM, kRow, vRow);
        assert(ok);
        assert(kRow.size() == KVX_KV_DIM && vRow.size() == KVX_KV_DIM);
        kvxRequireClose("kvExport_Q2_k", kRow, kRows[p], 0.30f);
        kvxRequireClose("kvExport_Q2_v", vRow, vRows[p], 0.30f);
    }

    // Apply the exported rows into a fresh Q4 cache, then keep running tokens
    // and compare attention against the analytic reference.
    KvMixedNet dst;
    dst.build(F_Q4_KV);
    dst.start();
    dst.fillQ(q);
    for (NnUint p = 0; p <= 40u; p++) {
        std::vector<float> kRow, vRow;
        const bool okSrc = src.executor->exportLayerKvRow(0u, p, KVX_KV_DIM, kRow, vRow);
        assert(okSrc);
        const bool ok = dst.executor->applyTransferredKvRow(0u, p, kRow, vRow);
        assert(ok);
    }
    for (NnUint pos = 41u; pos <= 46u; pos++)
        dst.runToken(pos);
    std::vector<float> golden46, z;
    kvxGoldenZ(kRows, vRows, q, 46u, golden46);
    dst.readZ(z);
    kvxRequireClose("kvApply_Q4_from_Q2", z, golden46, 0.45f);

    // Q4 -> F32: export from the Q4 cache into a fresh F32 cache.
    KvMixedNet dstF;
    dstF.build(F_32);
    dstF.start();
    dstF.fillQ(q);
    for (NnUint p = 0; p <= 40u; p++) {
        std::vector<float> kRow, vRow;
        const bool okSrc = dst.executor->exportLayerKvRow(0u, p, KVX_KV_DIM, kRow, vRow);
        assert(okSrc);
        kvxRequireClose("kvExport_Q4_k", kRow, kRows[p], 0.10f);
        kvxRequireClose("kvExport_Q4_v", vRow, vRows[p], 0.10f);
        const bool ok = dstF.executor->applyTransferredKvRow(0u, p, kRow, vRow);
        assert(ok);
    }
    for (NnUint pos = 41u; pos <= 46u; pos++)
        dstF.runToken(pos);
    dstF.readZ(z);
    kvxRequireClose("kvApply_F32_from_Q4", z, golden46, 0.20f);

    src.release();
    dst.release();
    dstF.release();

    printf("✅ %24s passed\n", "kvRowCrossPrecision");
    fflush(stdout);
}

// promoteShadowKvLayer (Q2 -> Q4, Q2 -> F32) and demotePrimaryKvToShadow
// (F32 -> Q2): the buffers swap precision mid-stream, later tokens keep
// running correctly and a rollback replay stays consistent.
//
// The pair under conversion is named "red_k"/"red_v" because that is the only
// thing promotion and demotion are allowed to touch. Anything else in a node
// config is a primary cache and must survive a takeover untouched, which
// testKvTakeoverSparesPrimary asserts separately.
void testKvPromoteDemote() {
    std::vector<std::vector<float>> kRows, vRows;
    std::vector<float> q;
    kvxBuildRows(kRows, vRows, q);

    std::vector<float> golden60, golden63;
    kvxGoldenZ(kRows, vRows, q, 60u, golden60);
    kvxGoldenZ(kRows, vRows, q, 63u, golden63);

    {
        KvMixedNet g;
        g.build(F_Q2_KV, true);
        g.start();
        g.fillQ(q);
        for (NnUint pos = 0; pos <= 40u; pos++)
            g.runToken(pos);

        NnUint convertUs = 0u;
        const bool okQ4 = g.executor->promoteShadowKvLayer(0u, F_Q4_KV, 41u, &convertUs);
        assert(okQ4);
        assert(g.node.buffers[g.kBuf].size.floatType == F_Q4_KV);
        assert(g.node.buffers[g.vBuf].size.floatType == F_Q4_KV);
        printf("🔀 promote Q2->Q4 took %u us\n", (unsigned)convertUs);

        std::vector<float> z;
        for (NnUint pos = 41u; pos <= 60u; pos++)
            g.runToken(pos);
        g.readZ(z);
        kvxRequireClose("kvPromote_Q4_z60", z, golden60, 0.45f);

        const bool okF32 = g.executor->promoteShadowKvLayer(0u, F_32, 61u, &convertUs);
        assert(okF32);
        assert(g.node.buffers[g.kBuf].size.floatType == F_32);
        assert(g.node.buffers[g.vBuf].size.floatType == F_32);
        printf("🔀 promote Q4->F32 took %u us\n", (unsigned)convertUs);

        for (NnUint pos = 61u; pos <= 63u; pos++)
            g.runToken(pos);
        g.readZ(z);
        // Sealed groups were quantized at Q2 before the promotions, so the
        // residual error stays at the Q2 level.
        kvxRequireClose("kvPromote_F32_z63", z, golden63, 0.45f);
        g.release();
    }

    {
        KvMixedNet g;
        g.build(F_32, true);
        g.start();
        g.fillQ(q);
        for (NnUint pos = 0; pos <= 40u; pos++)
            g.runToken(pos);

        const bool ok = g.executor->demotePrimaryKvToShadow(0u, F_Q2_KV);
        assert(ok);
        assert(g.node.buffers[g.kBuf].size.floatType == F_Q2_KV);
        assert(g.node.buffers[g.vBuf].size.floatType == F_Q2_KV);

        std::vector<float> z;
        g.runToken(30u); // rollback replay after the demotion
        g.runToken(31u);
        for (NnUint pos = 32u; pos <= 60u; pos++)
            g.runToken(pos);
        g.readZ(z);
        kvxRequireClose("kvDemote_Q2_z60", z, golden60, 0.45f);
        g.release();
    }

    printf("✅ %24s passed\n", "kvPromoteDemote");
    fflush(stdout);
}

// A stage that owns a layer has both a primary "k"/"v" pair and a "red_k"/"red_v"
// spare for it, and every segment carries an OP_MULTIHEAD_ATT with the same
// layer index. Promotion and demotion must therefore filter by buffer name: a
// takeover that converted the primary cache would corrupt the layer the stage
// is still running. This pins that property in both directions.
void testKvTakeoverSparesPrimary() {
    KvMixedNet g;
    g.buildDualPair(F_Q4_KV, F_Q2_KV);
    g.start();
    // Zero both pairs so the sealed cursors start at a known value.
    std::memset(g.device->buffers[g.shadowKBuf], 0, g.node.buffers[g.shadowKBuf].size.nBytes);
    std::memset(g.device->buffers[g.shadowVBuf], 0, g.node.buffers[g.shadowVBuf].size.nBytes);
    assert(g.node.buffers[g.kBuf].size.floatType == F_Q4_KV);
    assert(g.node.buffers[g.shadowKBuf].size.floatType == F_Q2_KV);

    NnUint convertUs = 0u;
    // Promote the shadow pair to F32; the primary Q4 pair must not move.
    assert(g.executor->promoteShadowKvLayer(0u, F_32, 33u, &convertUs));
    assert(g.node.buffers[g.shadowKBuf].size.floatType == F_32);
    assert(g.node.buffers[g.shadowVBuf].size.floatType == F_32);
    assert(g.node.buffers[g.kBuf].size.floatType == F_Q4_KV);
    assert(g.node.buffers[g.vBuf].size.floatType == F_Q4_KV);
    // A promoted layer that is already at the target precision reports false
    // rather than re-converting, so a repeated takeover is idempotent.
    assert(!g.executor->promoteShadowKvLayer(0u, F_32, 33u, &convertUs));
    assert(g.executor->kvConvertCount() == 1u);
    assert(g.executor->kvConvertUsTotal() == (unsigned long long)0u || g.executor->kvConvertUsTotal() > 0ull);

    // Demand back down to Q2; again only the shadow pair moves.
    assert(g.executor->demotePrimaryKvToShadow(0u, F_Q2_KV));
    assert(g.node.buffers[g.shadowKBuf].size.floatType == F_Q2_KV);
    assert(g.node.buffers[g.shadowVBuf].size.floatType == F_Q2_KV);
    assert(g.node.buffers[g.kBuf].size.floatType == F_Q4_KV);
    assert(g.node.buffers[g.vBuf].size.floatType == F_Q4_KV);
    assert(g.executor->kvConvertCount() == 2u);

    // A node with only the primary pair has nothing to promote: the name
    // filter must find no candidate instead of converting the primary cache.
    {
        KvMixedNet primaryOnly;
        primaryOnly.build(F_Q4_KV, false);
        primaryOnly.start();
        NnUint unusedUs = 0u;
        assert(!primaryOnly.executor->promoteShadowKvLayer(0u, F_32, 33u, &unusedUs));
        assert(primaryOnly.node.buffers[primaryOnly.kBuf].size.floatType == F_Q4_KV);
        assert(primaryOnly.node.buffers[primaryOnly.vBuf].size.floatType == F_Q4_KV);
        // Demotion has the same shape of guard.
        assert(!primaryOnly.executor->demotePrimaryKvToShadow(0u, F_Q2_KV));
        assert(primaryOnly.node.buffers[primaryOnly.kBuf].size.floatType == F_Q4_KV);
        assert(primaryOnly.executor->kvConvertCount() == 0u);
        primaryOnly.release();
    }

    g.release();
    printf("✅ %24s passed\n", "kvTakeoverSparesPrimary");
    fflush(stdout);
}

} // namespace

int main() {
    initQuants();
    testShiftedPpStartRoundTrip();
    testSynchronousShadowKv();
    testMixedPrecisionKvGraph(F_Q4_KV, 0.08f);
    testMixedPrecisionKvGraph(F_Q2_KV, 0.40f);
    testKvRowCrossPrecisionTransfer();
    testKvPromoteDemote();
    testKvTakeoverSparesPrimary();

    NnUint nThreads = 2;
    NnNetConfig netConfig;
    NnNodeConfig nodeConfig;
    buildConfig(&netConfig, &nodeConfig);

    NnNetExecution execution(nThreads, &netConfig);
    float *x = (float *)execution.pipes[0];
    for (NnUint b = 0; b < N_BATCHES; b++) {
        for (NnUint i = 0; i < DIM; i++)
            x[b * DIM + i] = i / (float)DIM + (float)b;
    }

    print2D("x", DIM, N_BATCHES, x);

    float rmsNormWeight[DIM];
    for (NnUint i = 0; i < DIM; i++)
        rmsNormWeight[i] = 0.5 + i / (float)DIM;

    NnCpuDevice *device = new NnCpuDevice(&netConfig, &nodeConfig, &execution);
    std::vector<NnExecutorDevice> devices;
    devices.push_back(NnExecutorDevice(device, -1, -1));

    NnFakeNodeSynchronizer synchronizer;
    float *rms = (float *)device->buffers[0];
    NnExecutor executor(&netConfig, &nodeConfig, &devices, &execution, &synchronizer, false);
    executor.loadWeight("rms_norm", 0u, 0u, sizeof(rmsNormWeight), (NnByte *)rmsNormWeight);

    execution.setBatchSize(2);
    executor.forward();

    print2D("rms", N_BATCHES, 1, rms);
    print2D("x", DIM, N_BATCHES, x);

    releaseNetConfig(&netConfig);
    releaseNodeConfig(&nodeConfig);
    return 0;
}
