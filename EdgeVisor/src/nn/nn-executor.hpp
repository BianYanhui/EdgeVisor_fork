#ifndef NN_EXECUTOR_H
#define NN_EXECUTOR_H

#include "nn-core.hpp"
#include <atomic>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <mutex>
#include <thread>
#include "pthread.h"

class NnExecutor;
class NnNetExecution;
class NnDevice;

// Segment kind codes for per-layer compute profiling. The executor fills
// LayerPerfState from these, and the CUDA backend uses the same codes to know
// which slot a per-segment GPU timing sample belongs to.
enum NnSegmentKindCode {
    NN_SEG_KIND_OTHER = 0,
    NN_SEG_KIND_ATTN  = 1,
    NN_SEG_KIND_FFN   = 2
};

// Per-layer GPU timing target: which segment feeds which (layer, kind) slot of
// NnNetExecution::LayerPerfState. Derived from the same ATTN/FFN segment
// classification the executor uses for its CPU-side accounting.
struct NnLayerPerfSegmentBinding {
    NnUint segmentIndex;
    NnUint layerIndex;
    NnByte kind;
};

// Exact KV op timing, collected only when EDGEVISOR_KV_OP_TIMING=1. A normal
// run never touches this struct and no backend synchronizes a stream to fill
// it, so the timing mode cannot perturb TPOT/ITL measurements.
struct NnKvOpTiming {
    // OP_SHIFT time split by which copy of the cache it wrote: the primary
    // (executing) one or the redundant/shadow one.
    std::atomic<unsigned long long> shiftPrimaryUs{0};
    std::atomic<unsigned long long> shiftShadowUs{0};
    // Dequantize + attention: every OP_MULTIHEAD_ATT, primary or shadow.
    std::atomic<unsigned long long> attUs{0};
    // Time of the redundant / shadow segments themselves (the work a plain PP
    // run would not do at all), including the shift and attention above.
    std::atomic<unsigned long long> shadowComputeUs{0};
    // Shadow KV passes that ran and the ones that reached the end of the
    // queued step list. attempted == 0 means shadow KV never ran, which is not
    // the same as "ran and never finished".
    std::atomic<unsigned long long> shadowAttempted{0};
    std::atomic<unsigned long long> shadowCompleted{0};
    // PP activation quantization (pp_cast_out) / dequantization (pp_cast_in)
    // accounted separately, because they are the cost the Q80 wire format adds
    // to the stage boundary. Collected only when the PP timing env var is set.
    std::atomic<unsigned long long> ppQuantCount{0};
    std::atomic<unsigned long long> ppQuantUs{0};
    std::atomic<unsigned long long> ppDequantCount{0};
    std::atomic<unsigned long long> ppDequantUs{0};

    void notePpQuant(unsigned long long us) {
        ppQuantCount.fetch_add(1u, std::memory_order_relaxed);
        ppQuantUs.fetch_add(us, std::memory_order_relaxed);
    }
    void notePpDequant(unsigned long long us) {
        ppDequantCount.fetch_add(1u, std::memory_order_relaxed);
        ppDequantUs.fetch_add(us, std::memory_order_relaxed);
    }

    void noteShift(bool shadow, unsigned long long us) {
        if (shadow) shiftShadowUs.fetch_add(us, std::memory_order_relaxed);
        else shiftPrimaryUs.fetch_add(us, std::memory_order_relaxed);
    }
    void noteAtt(unsigned long long us) {
        attUs.fetch_add(us, std::memory_order_relaxed);
    }
    void noteShadowCompute(unsigned long long us) {
        shadowComputeUs.fetch_add(us, std::memory_order_relaxed);
    }
    double shadowReadyRate() const {
        const unsigned long long attempted = shadowAttempted.load(std::memory_order_relaxed);
        if (attempted == 0ull) return 0.0;
        return (double)shadowCompleted.load(std::memory_order_relaxed) / (double)attempted;
    }
};

class NnDeviceSegment {public:
    virtual ~NnDeviceSegment() {};
    // The device that created this segment, or nullptr for segments not owned
    // by an NnDevice-backed backend. Lets backend-neutral executor code reach
    // device-level hooks (e.g. convertKvBufferPair) without per-backend casts.
    virtual NnDevice *getDevice() const { return nullptr; }
    virtual void loadWeight(NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight) = 0;
    virtual void forward(NnUint opIndex, NnUint nThreads, NnUint threadIndex, NnUint batchSize) = 0;
    virtual void setPartitionPlan(const NnUnevenPartitionPlan * /*plan*/) {}
    virtual void refreshPointers() {}
    virtual bool exportLayerKvRow(
        NnUint /*layerIndex*/,
        NnUint /*position*/,
        NnUint /*kvDim*/,
        std::vector<float> & /*kRow*/,
        std::vector<float> & /*vRow*/,
        NnUint /*rangeStart*/ = 0u,
        NnUint /*rangeLen*/ = 0u) { return false; }
    virtual bool applyTransferredKvRow(
        NnUint /*layerIndex*/,
        NnUint /*position*/,
        const std::vector<float> & /*kRow*/,
        const std::vector<float> & /*vRow*/,
        NnUint /*rangeStart*/ = 0u,
        NnUint /*rangeLen*/ = 0u) { return false; }
};

class NnDevice {
public:
    virtual NnUint maxNThreads() = 0;
    virtual ~NnDevice() {}
    virtual NnDeviceSegment *createSegment(NnUint segmentIndex) = 0;

    // Single-device forward residency hooks. A device that keeps its pipes
    // resident on the GPU across the whole forward() implements these; the
    // defaults below leave every other backend byte-for-byte unchanged.
    //
    // beginForward() is called once before the executor threads start,
    // endForward() once after the last executor thread has returned (and after
    // the bubble-shadow drain, so every shadow op on this device is finished).
    // syncPipeToHost()/invalidatePipeOnDevice() let the executor tell the device
    // that a sync step is about to read a pipe on the host, or that a sync step
    // overwrote a pipe on the host and the device copy is therefore stale.
    virtual void beginForward(NnNetExecution * /*execution*/) {}
    virtual void endForward(NnNetExecution * /*execution*/) {}
    virtual void syncPipeToHost(NnUint /*pipeIndex*/, NnUint /*batchSize*/) {}
    virtual void invalidatePipeOnDevice(NnUint /*pipeIndex*/) {}
    // Declares which segments carry per-layer GPU timing. Called once by the
    // executor after it has classified every segment; the device stores the
    // list and uses it to record per-segment cudaEvents.
    virtual void setLayerPerfSegments(const std::vector<NnLayerPerfSegmentBinding> & /*bindings*/) {}

    // --- Exact KV op timing (EDGEVISOR_KV_OP_TIMING only) -------------------
    // Blocks until every kernel already issued on this device's stream has
    // finished, so an op bracketed by two calls measures GPU work and not just
    // its launch. The default is a no-op: a host backend has nothing to wait
    // for. The executor calls this exclusively when kvOpTimingEnabled_ is set,
    // which keeps every normal run's asynchronous path untouched.
    virtual void syncForTiming() {}

    // Blocks until every kernel already issued on this device has finished.
    // Unlike syncForTiming() this is a general telemetry hook: the executor uses
    // it to bracket the PP quantization / dequantization ops when
    // EDGEVISOR_PP_OP_TIMING (or the legacy EDGEVISOR_KV_OP_TIMING) is set. The
    // default is a no-op, so a host backend keeps its synchronous behaviour.
    virtual void synchronize() {}

    // True when this backend executes a whole segment inside one forward()
    // call (CUDA does: only opIndex 0 does any work) and therefore has to time
    // its own KV ops per op. The executor then leaves the accounting to the
    // segment instead of bracketing individual executor steps, which would
    // charge the entire segment to whichever op happened to be op 0.
    virtual bool kvOpTimingPerOpInBackend() const { return false; }

    // True when one forward() call runs the whole segment: only the op-0 step
    // does any work and every other op index returns immediately. A dynamic PP
    // cast is always its own one-op segment, so gating that step is safe; this
    // hook tells the failover splice whether re-running op 0 is enough.
    virtual bool executesWholeSegmentPerForward() const { return false; }

    // Counter block the backend records into when it times ops itself. Set
    // once, and only when KV op timing is enabled; null means off.
    virtual void setKvOpTimingSink(NnKvOpTiming * /*sink*/) {}
    virtual NnKvOpTiming *kvOpTimingSink() const { return nullptr; }

    // Mixed-precision KV cache conversion hook. Reallocates the (K, V) buffer
    // pair to the element types/sizes described by newKSize/newVSize while
    // converting existing contents in place. kvWidth is the per-token KV row
    // width (channels), kvSlotCount the number of request slots and
    // filledThrough the exclusive end position of valid tokens. Returns false
    // when the backend does not support the requested conversion; backends
    // that can serve it (CPU today, CUDA/Vulkan later) override this.
    virtual bool convertKvBufferPair(
        NnUint /*kBufferIndex*/,
        NnUint /*vBufferIndex*/,
        const NnSize3D & /*newKSize*/,
        const NnSize3D & /*newVSize*/,
        NnUint /*kvWidth*/,
        NnUint /*kvSlotCount*/,
        NnUint /*filledThrough*/) { return false; }
};

class NnNodeSynchronizer {
public:
    virtual ~NnNodeSynchronizer() {};
    virtual void sync(NnUint segmentIndex, NnUint nThreads, NnUint threadIndex) = 0;
    // Called exactly once per STEP_SYNC_NODES executor step, after all executor threads
    // have returned from sync(). This is safe for additional network I/O on shared sockets.
    virtual void onSyncStepComplete(NnUint /*segmentIndex*/) {}
};

class NnFakeNodeSynchronizer : public NnNodeSynchronizer {
    public:
        ~NnFakeNodeSynchronizer() override {};
        void sync(NnUint segmentIndex, NnUint nThreads, NnUint threadIndex) override;
};

// Shared decision state for --pp-float-type dynamic. The executor gates which
// PP cast segment runs for the token being forwarded, and the synchronizer
// writes/reads the matching 8-byte framing header. Both must see the same two
// numbers, so the app allocates one of these and hands it to both.
//
// `active` stays 0 for a static f32/q80 run: nothing reads or writes this
// struct then, and the wire format is exactly what it was.
struct NnPpDynamicState {
    // Wire kind the *next* PP send should use: 0 = F32, 1 = Q80.
    std::atomic<NnUint> sendMode{0u};
    // Wire kind of the packet the last SYNC_PP_RECV accepted, which tells the
    // receiver whether pp_cast_in has anything to do for this token.
    std::atomic<NnUint> lastRecvMode{0u};
    // 1 once the graph was built with ppDynamicMode.
    std::atomic<NnUint> active{0u};
};

class NnNetExecution {
public:
    NnUint nThreads;
    NnUint nPipes;
    NnByte **pipes;
    NnUint batchSize;
    NnUint position;
    NnUint nBatches;

    // Optional per-layer profiling state shared between executor and synchronizer.
    // Allocated lazily when benchmark/profile is enabled.
    struct LayerPerfState;
    LayerPerfState *layerPerf = nullptr;

    NnNetExecution(NnUint nThreads, NnNetConfig *netConfig);
    ~NnNetExecution();
    void setBatchSize(NnUint batchSize);
    void setPosition(NnUint position);
};

// Per-layer CPU compute timing (microseconds), filled by executor and consumed by synchronizer.
struct NnNetExecution::LayerPerfState {
    NnUint nLayers = 0u;
    // Indexed by layerIndex.
    std::vector<unsigned long long> attnUs;
    std::vector<unsigned long long> ffnUs;
    void reset() {
        std::fill(attnUs.begin(), attnUs.end(), 0ull);
        std::fill(ffnUs.begin(), ffnUs.end(), 0ull);
    }
};

enum NnExecutorStepType {
    STEP_EXECUTE_OP,
    STEP_SYNC_NODES,
};

#define N_STEP_TYPES STEP_SYNC_NODES + 1

struct NnExecutorSyncProfile {
    unsigned long long ppSendUs = 0ull;
    unsigned long long ppRecvUs = 0ull;
    unsigned long long rootWaitUs = 0ull;
    unsigned long long logitsUs = 0ull;
    unsigned long long otherUs = 0ull;

    void reset() {
        ppSendUs = 0ull;
        ppRecvUs = 0ull;
        rootWaitUs = 0ull;
        logitsUs = 0ull;
        otherUs = 0ull;
    }
};

class NnExecutorDevice {
public:
    std::unique_ptr<NnDevice> device;
    int segmentFrom;
    int segmentTo;
    NnExecutorDevice(NnDevice *device, int segmentFrom, int segmentTo);
};

typedef struct {
    NnExecutorStepType type;
    NnDeviceSegment *segment;
    NnUint arg0;
    NnOpConfig *opConfig;
    NnUint segmentIndex;
} NnExecutorStep;

typedef struct {
    NnUint nThreads;
    NnUint nSteps;
    NnExecutorStep *steps;
    NnNodeSynchronizer *synchronizer;
    std::atomic_uint currentStepIndex;
    std::atomic_uint doneThreadCount;
    std::atomic_bool isAlive;
    NnUint batchSize;
    NnUint position;
    Timer *timer;
    NnUint totalTime[N_STEP_TYPES];

    // Optional per-layer compute profiling.
    NnNetExecution::LayerPerfState *layerPerf;
    const NnByte *segmentKinds;
    const NnByte *segmentRuntimeRoles;
    const std::atomic_uint8_t *segmentEnabled;
    const int *segmentLayerIndex;
    const NnByte *segmentHasExecOps;
    NnUint nSegments;
    NnUint nodeIndex;
    NnExecutorSyncProfile *syncProfile;
    const NnByte *segmentSyncProfileKinds;
    // Exact KV op timing block (EDGEVISOR_KV_OP_TIMING only). Null in a normal
    // run, so the execute path can branch on it without any other bookkeeping.
    NnKvOpTiming *kvOpTiming;
    // PP activation timing block (EDGEVISOR_PP_OP_TIMING only). Usually the same
    // struct as kvOpTiming, but published independently so one switch does not
    // imply the other.
    NnKvOpTiming *ppOpTiming;
    // Set when one device owns every segment on this node (see NnExecutor's
    // residencyDevice); the executor threads use it to invalidate device pipes
    // after each sync step. `residencyStage` is this node's stage from the
    // partition plan (null when it has none).
    NnDevice *residencyDevice;
    const NnStageConfig *residencyStage;
    const NnNodeConfig *nodeConfig;
    // Owner, so the root-wait path can start the shadow KV pass while the
    // executor threads are blocked in sync(). Null in tests that drive
    // executeStep without an executor.
    NnExecutor *executor;
    // --pp-float-type dynamic only: the wire-mode decision shared with the
    // transport. Null for a static f32/q80 run, so every existing code path
    // takes exactly the branch it took before.
    NnPpDynamicState *ppDynamic;
} NnExecutorContext;

typedef struct {
    NnUint threadIndex;
    NnExecutorContext *context;
    PthreadHandler handler;
} NnExecutorThread;

typedef struct {
    NnUint segmentsVisited;
    NnUint opStepsExecuted;
    NnUint skippedSyncSteps;
    NnUint attnSegments;
    NnUint ffnSegments;
    NnUint otherSegments;
    NnUint uniqueLayers;
    NnUint budgetHit;
    NnUint completed;
    NnUint drainUs;
    unsigned long long elapsedUs;
} NnBubbleShadowStats;

class NnExecutorException : public std::runtime_error {
public:
    NnExecutorException(const std::string message);
};

class NnExecutor {
private:
    NnNetExecution *netExecution;
    NnNodeConfig *nodeConfig;
    std::vector<std::unique_ptr<NnDeviceSegment>> segments;
    std::vector<NnExecutorStep> steps;
    // Segment classification (ATTN/FFN/OTHER) for per-layer compute profiling.
    std::vector<NnByte> segmentKinds;
    // Segment runtime role for gate control: 0=unguarded, 1=primary(active), 2=redundant.
    std::vector<NnByte> segmentRuntimeRoles;
    std::vector<int> segmentLayerIndex;
    std::vector<NnByte> segmentHasExecOps;
    std::unique_ptr<std::atomic_uint8_t[]> segmentEnabled;
    NnExecutorThread *threads;
    NnExecutorContext context;
    mutable std::mutex bubbleShadowMutex;
    NnBubbleShadowStats lastBubbleShadowStats;
    NnExecutorSyncProfile lastSyncProfile;
    bool bubbleShadowComplete;
    NnUint bubbleShadowCursor;
    NnUint bubbleShadowDrainUs;
    // Whether this forward's shadow pass has already been counted as complete,
    // so the root-wait chunk and the post-forward drain cannot both count it.
    bool shadowCompletionCounted_;
    std::vector<NnUint> bubbleShadowStepIndices;
    // Exclusive end position whose shadow KV has been written, per layer.
    std::vector<NnUint> shadowFilledThrough_;
    // Mixed-precision conversion accounting, accumulated by
    // promoteShadowKvLayer / demotePrimaryKvToShadow so a run can report what
    // the takeover conversions actually cost.
    unsigned long long kvConvertUsTotal_;
    NnUint kvConvertCount_;
    std::vector<NnByte> segmentSyncProfileKinds;
    // Single-device pipe residency. Non-null only when this node has exactly one
    // device entry and it covers every segment, so one device owns the whole
    // forward and may keep pipes resident between segments. Multi-device nodes
    // (CUDA + CPU fallback ranges, tests) leave this null and keep the old
    // per-segment upload/download behaviour.
    NnDevice *residencyDevice;
    // Exact KV op timing. Enabled only by EDGEVISOR_KV_OP_TIMING=1, read once
    // in the constructor; when false the execute path takes no lock, no clock
    // sample and no device sync at all.
    bool kvOpTimingEnabled_;
    NnKvOpTiming kvOpTiming_;
    // PP activation op timing. Same opt-in shape as the KV block: read once in
    // the constructor, and when false the execute path does not synchronize any
    // device or sample a clock for a PP cast.
    bool ppOpTimingEnabled_;
    // Wire activation type of this node's PP graph (F_32 when it has no PP hop).
    NnFloatType ppWireFloatType_;
    // True when this node's graph carries a SYNC_PP_SEND or SYNC_PP_RECV step.
    bool hasPpHop_;
    // True when the graph was built with ppDynamicMode (--pp-float-type
    // dynamic). Both PP casts exist then and this node gates one of them per
    // token from `ppDynamic`; a static run leaves it false and runs the
    // single-cast graph it has always run.
    bool ppDynamicMode_;
    // The wire-mode latch shared with the transport. Only meaningful when
    // ppDynamicMode_ is true.
    mutable NnPpDynamicState ppDynamicState_;
    // The (FP32, Q80) pipe pair of this node's dynamic PP hop. The builder
    // splits the casts off from the syncs, so neither pipe is visible from one
    // segment: the sender's pp_cast_out_f32 writes X and pp_cast_out writes
    // X_PP, while the receiver's SYNC_PP_RECV names X_PP and pp_cast_in writes
    // X. A dynamic send reads whichever one the wire kind selected and a
    // dynamic receive fills whichever one the header selected, so both have to
    // be published to the host before a send and invalidated after a receive.
    // Both are (NnUint)-1 when this node has no dynamic PP hop.
    NnUint ppF32Pipe_;
    NnUint ppQ80Pipe_;
    NnBubbleShadowStats runBubbleShadowRedundantInternal(NnUint budgetUs, bool allowWhileRunning);
    NnBubbleShadowStats runBubbleShadowRedundantChunk(NnUint budgetUs, bool allowWhileRunning);
    bool isRedundantLayerActive(NnUint layerIndex) const;
    // Layers this node currently executes, derived from the runtime gate. The
    // fault penalty scales by this so a stage that gave layers away does not
    // keep paying for work it no longer does.
    NnUint countExecutedLayers() const;
    void noteShadowFilled(NnUint layerIndex);
    void replayRedundantLayer(NnUint layerIndex);
    void resetBubbleShadowStateForForward();
    void drainBubbleShadowKv();
    // Re-resolve pointers/config bindings for the segments a KV buffer
    // conversion rewrote, without the whole-executor refresh that refuses to
    // run while the executor is alive.
    void refreshTouchedSegmentPointers(const std::vector<NnUint> &segmentIndices);
    // True when the PP root-wait bubble on this node can host the shadow KV
    // pass: shadow KV on, async bubble enabled, single executor thread, and the
    // step really is a pure root-wait sync with work still queued.
    bool shouldRunBubbleShadowDuringSync(const NnExecutorStep *step, NnUint nThreads, NnUint threadIndex) const;
    bool hasPendingBubbleShadow() const;
    friend void executeStep(NnExecutorStep *step, NnUint nThreads, NnExecutorThread *thread, NnExecutorContext *context);
public:
    NnExecutor(NnNetConfig *netConfig, NnNodeConfig *nodeConfig, std::vector<NnExecutorDevice> *device, NnNetExecution *netExecution, NnNodeSynchronizer *synchronizer, bool benchmark);
    ~NnExecutor();
    void loadWeight(const char *name, NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight);
    // deferBubbleShadow=true leaves the shadow KV drain to the caller, which
    // runs it later with runDeferredBubbleShadowKv(). That is how the root hides
    // the pass in its PP wait instead of charging it after the forward.
    void forward(bool deferBubbleShadow);
    void forward();
    // Drains whatever shadow KV work forward(true) deferred. No-op when shadow
    // KV is off, when the pass already completed inside forward, or when there
    // is nothing queued.
    void runDeferredBubbleShadowKv();
    NnBubbleShadowStats runBubbleShadowRedundant(NnUint budgetUs);
    NnBubbleShadowStats getLastBubbleShadowStats() const;
    NnExecutorSyncProfile getLastSyncProfile() const;
    // CPU-only today: update partition plan used for PNTR_BATCHED_SLICE resolution.
    void setPartitionPlan(const NnUnevenPartitionPlan *plan);
    // CPU-only today: re-resolve segment pointers after updating partition plan.
    void refreshPointers();
    // Convenience: set plan + refresh pointers/configs as one atomic reconfigure step.
    void applyPartitionPlan(const NnUnevenPartitionPlan *plan);
    // Runtime segment gate APIs.
    void setSegmentEnabled(NnUint segmentIndex, bool enabled);
    void setRuntimeLayerGate(bool enablePrimarySegments, bool enableRedundantSegments);
    void setPrimaryLayerEnabled(NnUint layerIndex, bool enabled);
    void setRedundantLayerEnabled(NnUint layerIndex, bool enabled);
    // Run enabled right-boundary layers, then copy the stage-output cache back to the PP send pipe.
    void spliceRedundantLayersIntoSend(NnUint beginLayer, NnUint endLayer);
    NnUint executionPosition() const;
    bool shadowCovers(NnUint beginLayer, NnUint endLayer, NnUint position) const;
    // False when this node has no redundant or shadow-KV layer. Otherwise
    // filledThrough is the minimum exclusive end position across those layers.
    // A layer that has not been written contributes 0, which is not ready.
    bool redundantShadowCursor(NnUint *filledThrough) const;
    void setShiftedPpStartLayerEnabled(NnUint layerIndex, bool enabled);
    bool isSegmentEnabled(NnUint segmentIndex) const;
    void setPpSyncEnabled(bool enabled);
    bool exportLayerKvRow(
        NnUint layerIndex,
        NnUint position,
        NnUint kvDim,
        std::vector<float> &kRow,
        std::vector<float> &vRow,
        NnUint rangeStart = 0u,
        NnUint rangeLen = 0u);
    bool applyTransferredKvRow(
        NnUint layerIndex,
        NnUint position,
        const std::vector<float> &kRow,
        const std::vector<float> &vRow,
        NnUint rangeStart = 0u,
        NnUint rangeLen = 0u);
    // Mixed-precision KV promotion: converts the redundant/shadow layer's
    // quantized KV cache (e.g. Q2) to a higher precision (Q4 or F32) in place,
    // preserving filledThrough tokens, then refreshes segment pointers.
    // Reports the measured conversion time in microseconds.
    bool promoteShadowKvLayer(NnUint layerIndex, NnFloatType targetKvType, NnUint filledThrough, NnUint *outConvertUs);
    // Mixed-precision demotion: converts the layer's primary KV cache back to
    // a quantized shadow precision (e.g. F32 or Q4 down to Q2) in place and
    // refreshes segment pointers. Used by rollback / rejoin paths.
    bool demotePrimaryKvToShadow(NnUint layerIndex, NnFloatType shadowKvType);
    // Total microseconds spent converting KV caches and how many conversions
    // ran. Both stay zero unless a takeover promoted or demoted a layer.
    unsigned long long kvConvertUsTotal() const { return kvConvertUsTotal_; }
    NnUint kvConvertCount() const { return kvConvertCount_; }
    // Exact KV op timing block. Null when EDGEVISOR_KV_OP_TIMING is off, which
    // is what callers use to decide whether to print a [kv-perf] line at all.
    const NnKvOpTiming *kvOpTiming() const { return kvOpTimingEnabled_ ? &kvOpTiming_ : nullptr; }
    // One [kv-perf] line for this node. No-op unless the timing env var is set,
    // so end-of-run reporting costs nothing in a normal run.
    void logKvPerf() const;
    // --- PP activation op timing (EDGEVISOR_PP_OP_TIMING) -------------------
    // The same NnKvOpTiming block carries the PP quant/dequant counters; this is
    // the flag that decides whether they are collected at all. Set by
    // EDGEVISOR_PP_OP_TIMING=1, or implicitly by EDGEVISOR_KV_OP_TIMING=1 so a
    // run asking for exact op timing gets the PP numbers too.
    bool ppOpTimingEnabled() const { return ppOpTimingEnabled_; }
    // One [pp-perf] line for this node. No-op unless PP timing is on.
    void logPpPerf() const;
    // Activation wire format this node's graph was built for, for the [pp-comm]
    // line. Derived from the PP send/receive pipe size, so it stays correct even
    // on a worker that only learned the precision from the bootstrap.
    NnFloatType ppWireFloatType() const { return ppWireFloatType_; }
    // True when this node's graph carries a PP handoff, which is what makes a
    // [pp-comm] line meaningful for it.
    bool hasPpHop() const { return hasPpHop_; }
    // The (FP32, Q80) pipe pair of this node's dynamic PP hop. Returns false
    // for a static graph or a node with no PP hop. Used by the executor to
    // publish both pipes before a dynamic send and to invalidate both after a
    // dynamic receive.
    bool getPpWirePipes(NnUint *f32Pipe, NnUint *q80Pipe) const {
        if (!ppDynamicMode_ || ppF32Pipe_ == (NnUint)-1 || ppQ80Pipe_ == (NnUint)-1) return false;
        if (f32Pipe != nullptr) *f32Pipe = ppF32Pipe_;
        if (q80Pipe != nullptr) *q80Pipe = ppQ80Pipe_;
        return true;
    }
    // True when the graph was built with --pp-float-type dynamic: both PP casts
    // exist and the wire kind is chosen per token at runtime.
    bool ppDynamicMode() const { return ppDynamicMode_; }
    // A worker does not build the graph itself (it deserializes the root's node
    // config, which carries no op names), so the app tells it. The cast gate is
    // driven by the op names this executor did see, so this only turns on the
    // transport-side decision; an op that is not in the graph cannot be gated.
    void setPpDynamicMode(bool enabled) {
        if (!enabled) return;
        ppDynamicMode_ = true;
        ppDynamicState_.active.store(1u, std::memory_order_relaxed);
        if (context.ppDynamic == nullptr) context.ppDynamic = &ppDynamicState_;
    }
    // Shared decision state the transport reads/writes. Null when this node has
    // no PP hop or the graph is static.
    NnPpDynamicState *ppDynamicState() {
        return ppDynamicMode_ ? &ppDynamicState_ : nullptr;
    }
    // Wire kind the next PP send should use (0 = F32, 1 = Q80). Always F32 for
    // a static graph, which is the mode its single cast implies.
    NnUint getPpSendWireMode() const {
        return ppDynamicMode_ ? ppDynamicState_.sendMode.load(std::memory_order_relaxed) : 0u;
    }
    void setPpSendWireMode(NnUint mode) {
        ppDynamicState_.sendMode.store(mode, std::memory_order_relaxed);
    }
    NnUint getLastRecvPpWireMode() const {
        return ppDynamicMode_ ? ppDynamicState_.lastRecvMode.load(std::memory_order_relaxed) : 0u;
    }
    void setLastRecvPpWireMode(NnUint mode) {
        ppDynamicState_.lastRecvMode.store(mode, std::memory_order_relaxed);
    }
    NnUint nodeIndex() const { return nodeConfig != nullptr ? nodeConfig->nodeIndex : 0u; }
    NnUint getTotalTime(NnExecutorStepType type);
};

#endif
