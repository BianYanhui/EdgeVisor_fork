#include <atomic>
#include "failover_gate.hpp"
#include "product_log.hpp"
#include <cassert>
#include <cstring>
#include <exception>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "nn-executor.hpp"
#include "nn-cpu.hpp"
#include "ablation.hpp"

// Segment kind codes for per-layer compute profiling.
static constexpr NnByte SEG_KIND_OTHER = 0;
static constexpr NnByte SEG_KIND_ATTN  = 1;
static constexpr NnByte SEG_KIND_FFN   = 2;
static constexpr NnByte SEG_ROLE_UNGUARDED = 0;
static constexpr NnByte SEG_ROLE_PRIMARY = 1;
static constexpr NnByte SEG_ROLE_REDUNDANT = 2;
static constexpr NnByte SEG_ROLE_SHADOW_KV = 3;
static constexpr NnByte SEG_ROLE_SHIFTED_PP_START = 4;
static constexpr NnByte SEG_SYNC_OTHER = 0;
static constexpr NnByte SEG_SYNC_PP_SEND = 1;
static constexpr NnByte SEG_SYNC_PP_RECV = 2;
static constexpr NnByte SEG_SYNC_ROOT_WAIT = 3;
static constexpr NnByte SEG_SYNC_LOGITS = 4;

static bool migrationVerboseLogEnabled() {
    const char *value = std::getenv("EDGEVISOR_MIGRATION_VERBOSE_LOG");
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 && std::strcmp(value, "False") != 0 && std::strcmp(value, "off") != 0 && std::strcmp(value, "OFF") != 0;
}

static inline bool nameHas(const char *name, const char *needle) {
    if (name == nullptr || needle == nullptr) return false;
    return std::strstr(name, needle) != nullptr;
}

static NnByte classifySegmentKind(const NnSegmentConfig &seg) {
    bool hasAttn = false;
    bool hasFfn = false;
    for (NnUint i = 0; i < seg.nOps; ++i) {
        const char *n = seg.ops[i].name;
        // FFN / MoE markers
        if (nameHas(n, "block_matmul_w1") || nameHas(n, "block_matmul_w2") || nameHas(n, "block_matmul_w3") ||
            nameHas(n, "block_moe_") || nameHas(n, "moe_") || nameHas(n, "_moe_")) {
            hasFfn = true;
        }
        // Attention markers
        if (nameHas(n, "block_matmul_q") || nameHas(n, "block_matmul_k") || nameHas(n, "block_matmul_v") ||
            nameHas(n, "block_matmul_wo") || nameHas(n, "block_multihead_att") || nameHas(n, "block_rope_") ||
            nameHas(n, "_att")) {
            hasAttn = true;
        }
    }
    if (hasFfn) return SEG_KIND_FFN;
    if (hasAttn) return SEG_KIND_ATTN;
    return SEG_KIND_OTHER;
}

static const char *segmentKindToString(NnByte kind) {
    if (kind == SEG_KIND_ATTN) return "attn";
    if (kind == SEG_KIND_FFN) return "ffn";
    return "other";
}

static const char *segmentRoleToString(NnByte role) {
    if (role == SEG_ROLE_PRIMARY) return "primary";
    if (role == SEG_ROLE_REDUNDANT) return "redundant";
    if (role == SEG_ROLE_SHADOW_KV) return "shadow-kv";
    if (role == SEG_ROLE_SHIFTED_PP_START) return "shifted-pp-start";
    return "unguarded";
}

static void inferActiveRedundantAndShadowKvLayer(const NnSegmentConfig *seg, int *activeLayer, int *redundantLayer, int *shadowKvLayer) {
    if (activeLayer != nullptr) *activeLayer = -1;
    if (redundantLayer != nullptr) *redundantLayer = -1;
    if (shadowKvLayer != nullptr) *shadowKvLayer = -1;
    if (seg == nullptr || seg->ops == nullptr) return;

    for (NnUint i = 0; i < seg->nOps; ++i) {
        const NnOpConfig &op = seg->ops[i];
        const bool isShadowKv = nameHas(op.name, "runtime_shadow_kv_");
        const bool isRedundant = !isShadowKv && nameHas(op.name, "runtime_redundant_");
        if (isShadowKv) {
            if (shadowKvLayer != nullptr && *shadowKvLayer < 0) {
                *shadowKvLayer = (int)op.index;
            }
            continue;
        }
        if (isRedundant) {
            if (redundantLayer != nullptr && *redundantLayer < 0) {
                *redundantLayer = (int)op.index;
            }
        } else {
            if (activeLayer != nullptr && *activeLayer < 0) {
                *activeLayer = (int)op.index;
            }
        }
    }
}

static void inferActiveAndRedundantLayer(const NnSegmentConfig *seg, int *activeLayer, int *redundantLayer) {
    inferActiveRedundantAndShadowKvLayer(seg, activeLayer, redundantLayer, nullptr);
}

static bool segmentHasOpName(const NnSegmentConfig *seg, const char *needle) {
    if (seg == nullptr || seg->ops == nullptr || needle == nullptr) return false;
    for (NnUint i = 0; i < seg->nOps; ++i) {
        if (nameHas(seg->ops[i].name, needle)) return true;
    }
    return false;
}

static bool segmentHasSyncType(const NnSegmentConfig *seg, NnSyncType syncType) {
    if (seg == nullptr || seg->syncs == nullptr) return false;
    for (NnUint i = 0; i < seg->nSyncs; ++i) {
        if (seg->syncs[i].syncType == syncType) return true;
    }
    return false;
}

static NnByte classifySegmentSyncProfileKind(const NnSegmentConfig *seg) {
    if (segmentHasSyncType(seg, SYNC_PP_SEND)) return SEG_SYNC_PP_SEND;
    if (segmentHasSyncType(seg, SYNC_PP_RECV)) return SEG_SYNC_PP_RECV;

    const bool hasLogitsOp =
        segmentHasOpName(seg, "final_cast_logits") ||
        segmentHasOpName(seg, "final_matmul_logits");
    if (hasLogitsOp &&
        (segmentHasSyncType(seg, SYNC_NODE_SLICES_EXCEPT_ROOT) ||
         segmentHasSyncType(seg, SYNC_NODE_SLICES_TO_STAGE_ROOT))) {
        return SEG_SYNC_LOGITS;
    }

    if (seg != nullptr && seg->nOps == 0u &&
        segmentHasSyncType(seg, SYNC_NODE_SLICES_EXCEPT_ROOT)) {
        return SEG_SYNC_ROOT_WAIT;
    }

    return SEG_SYNC_OTHER;
}

static bool parseEnvBoolOr(const char *name, bool fallback) {
    const char *v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "False") == 0)
        return false;
    return true;
}

static bool isSegRuntimePrintEnabled() {
    static int cached = -1;
    if (cached < 0) {
        cached = parseEnvBoolOr("EDGEVISOR_SEG_RUNTIME_PRINT", false) ? 1 : 0;
    }
    return cached == 1;
}

static bool isBubbleShadowKvEnabledForExecutor() {
    return parseEnvBoolOr("EDGEVISOR_BUBBLE_SHADOW_KV", false);
}

// Exact KV op timing is opt-in: EDGEVISOR_KV_OP_TIMING=1. It is read once per
// executor, and when it is off nothing below samples a clock or touches a
// device stream, so TPOT/ITL measurements stay exactly as they were.
static bool kvOpTimingEnvEnabled() {
    return parseEnvBoolOr("EDGEVISOR_KV_OP_TIMING", false);
}

// PP activation op timing is its own opt-in switch, EDGEVISOR_PP_OP_TIMING=1.
// A run that already asked for exact KV timing gets the PP counters for free,
// so a single flag still explains a whole boundary hop.
static bool ppOpTimingEnvEnabled() {
    return parseEnvBoolOr("EDGEVISOR_PP_OP_TIMING", false) || kvOpTimingEnvEnabled();
}

// True for the two ops the PP timing mode brackets: the sender's quantization
// (pp_cast_out) and the receiver's dequantization (pp_cast_in).
static bool isPpCastTimedOp(const NnOpConfig *op) {
    if (op == nullptr || op->code != OP_CAST) return false;
    return nameHas(op->name, "pp_cast_out") || nameHas(op->name, "pp_cast_in");
}

// --pp-float-type dynamic gates one PP cast per token from the wire-mode latch
// the transport shares through NnExecutorContext::ppDynamic. The builder gives
// each cast its own one-op segment precisely so this gate can drop exactly one
// of them:
//
//   pp_cast_out      (X_PP at F_Q80) runs only when the wire kind is Q80
//   pp_cast_out_f32  (X    at F_32)  runs only when the wire kind is F32
//   pp_cast_in       (X_PP -> X)     runs only when the received packet was Q80,
//                                    because an F32 packet already landed in X
//
// The segments that carry the syncs (pp_send, pp_x_broadcast) have no cast op,
// so they always run: a token must still be sent, and X must still be
// broadcast inside the stage, whichever wire kind it happens to use.
static bool skipDynamicPpCastStep(NnExecutorStep *step, NnExecutorContext *context) {
    if (context == nullptr || context->ppDynamic == nullptr) return false;
    if (step == nullptr || step->type != STEP_EXECUTE_OP || step->opConfig == nullptr) return false;
    if (step->opConfig->code != OP_CAST || step->opConfig->name == nullptr) return false;
    if (context->ppDynamic->active.load(std::memory_order_relaxed) == 0u) return false;

    const char *name = step->opConfig->name;
    const bool isCastOutQ80 = std::strcmp(name, "pp_cast_out") == 0;
    const bool isCastOutF32 = std::strcmp(name, "pp_cast_out_f32") == 0;
    const bool isCastIn = std::strcmp(name, "pp_cast_in") == 0;
    if (!isCastOutQ80 && !isCastOutF32 && !isCastIn) return false;

    if (isCastOutQ80) return context->ppDynamic->sendMode.load(std::memory_order_relaxed) == 0u;
    if (isCastOutF32) return context->ppDynamic->sendMode.load(std::memory_order_relaxed) != 0u;
    return context->ppDynamic->lastRecvMode.load(std::memory_order_relaxed) == 0u;
}

// True when this op is one of the KV cache ops the timing mode reports: an
// OP_SHIFT that writes K/V (role set, or a block_shift_k/v by name) or an
// attention op, which is where the KV dequantization happens.
static bool isKvTimedOp(const NnOpConfig *op) {
    if (op == nullptr) return false;
    if (op->code == OP_MULTIHEAD_ATT) return true;
    if (op->code != OP_SHIFT) return false;
    if (op->config != nullptr) {
        const NnShiftOpCodeConfig *cfg = (const NnShiftOpCodeConfig *)op->config;
        if (cfg->kvRole != (NnUint)KV_ROLE_NONE) return true;
    }
    return nameHas(op->name, "block_shift_k") || nameHas(op->name, "block_shift_v");
}

// One clock sample, in microseconds. steady_clock is monotonic, which matters
// because these numbers are summed over a whole session.
static inline unsigned long long kvTimingNowUs() {
    return (unsigned long long)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Runs the shadow KV pass inside the PP root-wait bubble (a pure sync step with
// no local compute) instead of draining it after forward(). On by default: the
// bubble is dead time on the root, and the shadow pass only touches its own
// scratch buffers, so overlapping it with the wait is free latency.
static bool bubbleShadowRootWaitAsyncEnabled() {
    static const char *const keys[] = {"0", "false", "False", "off", "OFF"};
    const char *v = std::getenv("EDGEVISOR_BUBBLE_SHADOW_KV_ASYNC");
    if (v == nullptr || v[0] == '\0') return true;
    for (std::size_t i = 0u; i < sizeof(keys) / sizeof(keys[0]); ++i) {
        if (std::strcmp(v, keys[i]) == 0) return false;
    }
    return true;
}

static long parseEnvLongOr(const char *name, long fallback) {
    const char *v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char *end = nullptr;
    const long out = std::strtol(v, &end, 10);
    if (end == v) return fallback;
    return out;
}

static NnByte parseSegmentKindNameOrAny(const char *v) {
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "any") == 0) return 255u;
    if (std::strcmp(v, "attn") == 0) return SEG_KIND_ATTN;
    if (std::strcmp(v, "ffn") == 0) return SEG_KIND_FFN;
    if (std::strcmp(v, "other") == 0) return SEG_KIND_OTHER;
    return 255u;
}

static NnByte parseSegmentRoleNameOrAny(const char *v) {
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "any") == 0) return 255u;
    if (std::strcmp(v, "primary") == 0) return SEG_ROLE_PRIMARY;
    if (std::strcmp(v, "redundant") == 0) return SEG_ROLE_REDUNDANT;
    if (std::strcmp(v, "shadow-kv") == 0) return SEG_ROLE_SHADOW_KV;
    if (std::strcmp(v, "shifted-pp-start") == 0) return SEG_ROLE_SHIFTED_PP_START;
    if (std::strcmp(v, "unguarded") == 0) return SEG_ROLE_UNGUARDED;
    return 255u;
}

struct TestComputeDelayConfig {
    bool enabled = false;
    bool decodeOnly = true;
    long node = -1;
    long layer = -1;
    long minPos = -1;
    long afterDecodeTokens = -1;
    long delayUs = 0;
    NnByte kind = 255u;
    NnByte role = 255u;
};

// Fault schedule: a list of (posBegin, posEnd, slowdown) windows applied to the
// stage that owns `node`. A slowdown of s makes one forward on that stage cost
// s times its nominal time, which is what a clock/power cap looks like from the
// rest of the pipeline. `window` fields are inclusive positions.
//
// Format (EDGEVISOR_FAULT_SCHEDULE):
//     node:posBegin-posEnd:slowdown[,node:posBegin-posEnd:slowdown]...
// e.g. "2:1000-1400:4,2:3000-3400:6"
//
// `EDGEVISOR_FAULT_SCHEDULE_CALIBRATE=1` measures this node's nominal forward time
// during decode and uses it as the reference, so the injected slowdown is a
// ratio rather than a wall-clock constant. Without calibration the schedule
// falls back to EDGEVISOR_FAULT_STEP_COST_US (default 0 = disabled).
struct FaultWindow {
    long posBegin = 0;
    long posEnd = 0;
    double slowdown = 1.0;
};

struct FaultScheduleConfig {
    bool enabled = false;
    bool calibrate = false;
    long node = -1;
    long calibPosBegin = -1;
    long calibPosEnd = -1;
    long stepCostUs = 0;
    std::vector<FaultWindow> windows;
};

static const TestComputeDelayConfig &testComputeDelayConfig() {
    static const TestComputeDelayConfig cfg = []() {
        TestComputeDelayConfig c;
        c.delayUs = parseEnvLongOr("EDGEVISOR_TEST_COMPUTE_DELAY_US", 0);
        c.enabled = c.delayUs > 0;
        c.decodeOnly = parseEnvBoolOr("EDGEVISOR_TEST_COMPUTE_DELAY_DECODE_ONLY", true);
        c.node = parseEnvLongOr("EDGEVISOR_TEST_COMPUTE_DELAY_NODE", -1);
        c.layer = parseEnvLongOr("EDGEVISOR_TEST_COMPUTE_DELAY_LAYER", -1);
        c.minPos = parseEnvLongOr("EDGEVISOR_TEST_COMPUTE_DELAY_MIN_POS", -1);
        c.afterDecodeTokens = parseEnvLongOr("EDGEVISOR_TEST_COMPUTE_DELAY_AFTER_DECODE_TOKENS", -1);
        c.kind = parseSegmentKindNameOrAny(std::getenv("EDGEVISOR_TEST_COMPUTE_DELAY_KIND"));
        c.role = parseSegmentRoleNameOrAny(std::getenv("EDGEVISOR_TEST_COMPUTE_DELAY_ROLE"));
        return c;
    }();
    return cfg;
}

static bool testComputeDelayDecodeWindowReady(const TestComputeDelayConfig &cfg, const NnExecutorContext *context) {
    static std::atomic<bool> sawPrefillBatch(false);
    static std::atomic<long> decodeStartPos(-1);
    if (context == nullptr) return false;
    if (!cfg.decodeOnly) return true;
    if (context->batchSize > 1u) {
        sawPrefillBatch.store(true, std::memory_order_relaxed);
        return false;
    }
    if (context->batchSize != 1u) return false;
    if (cfg.afterDecodeTokens < 0) return true;
    if (!sawPrefillBatch.load(std::memory_order_relaxed)) return false;

    long start = decodeStartPos.load(std::memory_order_relaxed);
    if (start < 0) {
        long expected = -1;
        decodeStartPos.compare_exchange_strong(expected, (long)context->position, std::memory_order_relaxed);
        start = decodeStartPos.load(std::memory_order_relaxed);
    }
    return (long)context->position >= start + cfg.afterDecodeTokens;
}

static bool shouldInjectTestComputeDelay(const NnExecutorStep *step, const NnExecutorThread *thread, const NnExecutorContext *context) {
    const TestComputeDelayConfig &cfg = testComputeDelayConfig();
    if (!cfg.enabled || step == nullptr || thread == nullptr || context == nullptr) return false;
    if (step->type != STEP_EXECUTE_OP || step->arg0 != 0u) return false;
    if (!testComputeDelayDecodeWindowReady(cfg, context)) return false;
    if (cfg.minPos >= 0 && (long)context->position < cfg.minPos) return false;
    if (cfg.node >= 0 && (long)context->nodeIndex != cfg.node) return false;
    if (step->segmentIndex >= context->nSegments) return false;
    if (context->segmentLayerIndex == nullptr || context->segmentKinds == nullptr || context->segmentRuntimeRoles == nullptr) return false;

    const int layer = context->segmentLayerIndex[step->segmentIndex];
    if (cfg.layer >= 0 && layer != (int)cfg.layer) return false;
    if (cfg.kind != 255u && context->segmentKinds[step->segmentIndex] != cfg.kind) return false;
    if (cfg.role != 255u && context->segmentRuntimeRoles[step->segmentIndex] != cfg.role) return false;
    return true;
}

// --- Fault schedule -------------------------------------------------------
// Injects repeatable compute slowdowns on one stage. Unlike the one-shot
// EDGEVISOR_TEST_COMPUTE_DELAY_* knob, this can fire several times inside a single
// episode, each window a different severity, so recovery cost is measured
// against a pipeline that degrades, recovers, and degrades again.
static const FaultScheduleConfig &faultScheduleConfig() {
    static const FaultScheduleConfig cfg = []() {
        FaultScheduleConfig c;
        const char *spec = std::getenv("EDGEVISOR_FAULT_SCHEDULE");
        if (spec == nullptr || spec[0] == '\0') return c;
        std::string text(spec);
        std::stringstream ss(text);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            // node:posBegin-posEnd:slowdown
            const size_t c1 = item.find(':');
            if (c1 == std::string::npos) continue;
            const size_t c2 = item.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            try {
                const long node = std::stol(item.substr(0, c1));
                const std::string window = item.substr(c1 + 1, c2 - c1 - 1);
                const double slowdown = std::stod(item.substr(c2 + 1));
                const size_t dash = window.find('-');
                if (dash == std::string::npos) continue;
                FaultWindow w;
                w.posBegin = std::stol(window.substr(0, dash));
                w.posEnd = std::stol(window.substr(dash + 1));
                w.slowdown = slowdown;
                if (w.posEnd < w.posBegin || w.slowdown <= 1.0) continue;
                if (c.node < 0) c.node = node;
                if (c.node != node) continue;
                c.windows.push_back(w);
            } catch (...) {
                continue;
            }
        }
        c.enabled = !c.windows.empty();
        c.calibrate = parseEnvBoolOr("EDGEVISOR_FAULT_SCHEDULE_CALIBRATE", true);
        c.stepCostUs = parseEnvLongOr("EDGEVISOR_FAULT_STEP_COST_US", 0);
        c.calibPosBegin = parseEnvLongOr("EDGEVISOR_FAULT_CALIB_POS_BEGIN", -1);
        c.calibPosEnd = parseEnvLongOr("EDGEVISOR_FAULT_CALIB_POS_END", -1);
        return c;
    }();
    return cfg;
}

// Nominal per-forward cost of this node, in microseconds. Calibrated from the
// decode forwards that fall inside the calibration window; until enough
// samples exist the schedule reports "not ready" so a half-learned baseline
// never inflates a fault window.
struct FaultCalibrationState {
    double sumUs = 0.0;
    long samples = 0;
    std::atomic<long> publishedUs{0};
    // Cost of one primary layer in this stage, in microseconds. This is the
    // quantity the degradation scales; shadow work is excluded because it does
    // not slow down with the clock.
    std::atomic<long> publishedPerLayerUs{0};
    // How many layers were executing when the baseline was taken.
    NnUint layersAtCalibration = 0u;
};

static FaultCalibrationState &faultCalibrationState() {
    static FaultCalibrationState state;
    return state;
}

static bool faultCalibrationReady(const FaultScheduleConfig &cfg) {
    return faultCalibrationState().publishedUs.load(std::memory_order_relaxed) > 0;
}

static void faultCalibrationObserve(const FaultScheduleConfig &cfg, const NnExecutorContext *context, double ms, NnUint primaryLayers) {
    if (!cfg.calibrate || context == nullptr || ms <= 0.0) return;
    if (cfg.calibPosBegin >= 0 && (long)context->position < cfg.calibPosBegin) return;
    if (cfg.calibPosEnd >= 0 && (long)context->position > cfg.calibPosEnd) return;
    if (primaryLayers == 0u) return;
    FaultCalibrationState &state = faultCalibrationState();
    state.sumUs += ms * 1000.0;
    state.samples += 1;
    state.layersAtCalibration = primaryLayers;
    if (state.samples >= 8) {
        const long avg = (long)(state.sumUs / (double)state.samples);
        if (avg > 0) {
            state.publishedUs.store(avg, std::memory_order_relaxed);
            state.publishedPerLayerUs.store(avg / (long)primaryLayers, std::memory_order_relaxed);
        }
    }
}

// Layers this node executes on the current forward. The fault penalty is
// per-layer, so it shrinks when a rebalance hands layers to a neighbour.
//
// Counts primary layers only. A redundant (shadow) segment is spare capacity
// kept for a possible takeover, not work this stage must finish every token;
// counting it would make EV's own preparation inflate the degradation penalty
// and hide the benefit it is supposed to show.
NnUint NnExecutor::countExecutedLayers() const {
    if (nodeConfig == nullptr || segmentEnabled == nullptr || segmentRuntimeRoles.empty()) return 0u;
    NnUint count = 0u;
    for (NnUint s = 0u; s < nodeConfig->nSegments; ++s) {
        if (s >= segmentRuntimeRoles.size()) break;
        if (segmentEnabled[s].load(std::memory_order_relaxed) == 0u) continue;
        if (segmentRuntimeRoles[s] != SEG_ROLE_PRIMARY) continue;
        if (nodeConfig->segments[s].nOps == 0u) continue;
        // One layer has an attention segment and an FFN segment; count the
        // attention half so the total tracks layers, not segments.
        if (segmentKinds.size() > s && segmentKinds[s] == SEG_KIND_ATTN) ++count;
    }
    return count;
}

static double faultSlowdownAt(const FaultScheduleConfig &cfg, const NnExecutorContext *context) {
    if (!cfg.enabled || context == nullptr) return 1.0;
    if (cfg.node >= 0 && (long)context->nodeIndex != cfg.node) return 1.0;
    const long pos = (long)context->position;
    for (const FaultWindow &w : cfg.windows) {
        if (pos >= w.posBegin && pos <= w.posEnd) return w.slowdown;
    }
    return 1.0;
}

static std::unordered_set<NnUint> parseLayerSetEnv(const char *name) {
    std::unordered_set<NnUint> out;
    const char *v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return out;

    std::stringstream ss{std::string(v)};
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) continue;
        try {
            int x = std::stoi(token);
            if (x >= 0) out.insert((NnUint)x);
        } catch (...) {
        }
    }
    return out;
}

static NnByte classifySegmentRuntimeRole(const NnSegmentConfig *seg, NnByte segKind) {
    if (seg == nullptr) return SEG_ROLE_UNGUARDED;
    int activeLayer = -1;
    int redundantLayer = -1;
    int shadowKvLayer = -1;
    inferActiveRedundantAndShadowKvLayer(seg, &activeLayer, &redundantLayer, &shadowKvLayer);

    if (shadowKvLayer >= 0) {
        return SEG_ROLE_SHADOW_KV;
    }
    if (segmentHasOpName(seg, "runtime_shifted_pp_start")) {
        return SEG_ROLE_SHIFTED_PP_START;
    }
    if (redundantLayer >= 0) {
        return SEG_ROLE_REDUNDANT;
    }

    const bool looksPrimaryLayerSeg =
        (segKind == SEG_KIND_ATTN || segKind == SEG_KIND_FFN) ||
        segmentHasOpName(seg, "plan_barrier") ||
        segmentHasOpName(seg, "plan_apply");

    if (looksPrimaryLayerSeg && activeLayer >= 0) {
        return SEG_ROLE_PRIMARY;
    }
    return SEG_ROLE_UNGUARDED;
}

static NnUint inferMaxLayerIndex(const NnNodeConfig *nodeConfig) {
    NnUint maxIdx = 0u;
    if (nodeConfig == nullptr || nodeConfig->segments == nullptr) return 0u;
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        const NnSegmentConfig &seg = nodeConfig->segments[s];
        for (NnUint i = 0; i < seg.nOps; ++i) {
            maxIdx = std::max(maxIdx, seg.ops[i].index);
        }
    }
    return maxIdx;
}

struct PointerBindingWorkStats {
    uint64_t bindingUpdates = 0u;
    uint64_t materializedBytes = 0u;
    uint64_t fallbackCount = 0u;
};

struct PointerRebuildDescriptor {
    uint32_t opCode;
    uint32_t opIndex;
    uint32_t inputKey;
    uint32_t outputKey;
    uint32_t weightHash;
    uint32_t dependencyMask;
    uint64_t descriptorHash;
};

static volatile uint64_t gPointerBindingSink = 0u;

static uint64_t parseEnvUint64Or(const char *name, uint64_t fallback) {
    const char *v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end == v) return fallback;
    return (uint64_t)parsed;
}

static uint64_t estimateOpWeightBytes(const NnOpConfig &op) {
    if (op.weightSize.nBytes > 0u) return (uint64_t)op.weightSize.nBytes;
    if (op.weightSize.length > 0u) return (uint64_t)op.weightSize.length * sizeof(float);
    return 0u;
}

static uint64_t estimateNodeWeightBytes(const NnNodeConfig *nodeConfig) {
    uint64_t total = 0u;
    if (nodeConfig == nullptr || nodeConfig->segments == nullptr) return total;
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        const NnSegmentConfig &seg = nodeConfig->segments[s];
        for (NnUint i = 0; i < seg.nOps; ++i) {
            total += estimateOpWeightBytes(seg.ops[i]);
            total += (uint64_t)seg.ops[i].configSize;
        }
    }
    return total;
}

static PointerBindingWorkStats simulateOperatorRebuildBindingWork(const NnNodeConfig *nodeConfig) {
    PointerBindingWorkStats stats;
    if (nodeConfig == nullptr || nodeConfig->segments == nullptr) return stats;

    uint64_t totalOps = 0u;
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        totalOps += (uint64_t)nodeConfig->segments[s].nOps;
    }
    if (totalOps == 0u) return stats;

    const uint64_t rounds = parseEnvUint64Or("EDGEVISOR_OPERATOR_REBUILD_ROUNDS", 96u);
    std::vector<PointerRebuildDescriptor> graph;
    graph.reserve((size_t)totalOps);
    uint64_t checksum = 1469598103934665603ull;

    for (uint64_t r = 0u; r < rounds; ++r) {
        graph.clear();
        for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
            const NnSegmentConfig &seg = nodeConfig->segments[s];
            for (NnUint i = 0; i < seg.nOps; ++i) {
                const NnOpConfig &op = seg.ops[i];
                PointerRebuildDescriptor d;
                d.opCode = (uint32_t)op.code;
                d.opIndex = (uint32_t)op.index;
                d.inputKey = ((uint32_t)op.input.source << 24) ^ ((uint32_t)op.input.type << 16) ^
                             ((uint32_t)op.input.sliceTag << 8) ^ (uint32_t)op.input.pointerIndex;
                d.outputKey = ((uint32_t)op.output.source << 24) ^ ((uint32_t)op.output.type << 16) ^
                              ((uint32_t)op.output.sliceTag << 8) ^ (uint32_t)op.output.pointerIndex;
                d.weightHash = (uint32_t)((estimateOpWeightBytes(op) >> 6) ^ op.configSize ^ (uint64_t)(s * 131u + i));
                d.dependencyMask = (uint32_t)((d.inputKey * 16777619u) ^ (d.outputKey + d.weightHash + (uint32_t)r));
                d.descriptorHash = ((uint64_t)d.inputKey << 32) ^ d.outputKey ^ ((uint64_t)d.weightHash << 7) ^ r;
                graph.push_back(d);
            }
        }

        for (size_t i = 0; i < graph.size(); ++i) {
            PointerRebuildDescriptor &d = graph[i];
            const size_t prev = (i == 0u) ? (graph.size() - 1u) : (i - 1u);
            const size_t next = (i + 1u == graph.size()) ? 0u : (i + 1u);
            d.dependencyMask ^= graph[prev].outputKey + graph[next].inputKey + (uint32_t)i;
            d.descriptorHash ^= ((uint64_t)d.dependencyMask << 17) | ((uint64_t)d.opCode << 3);
            checksum ^= d.descriptorHash + 0x9e3779b97f4a7c15ull + (checksum << 6) + (checksum >> 2);
        }
    }

    gPointerBindingSink ^= checksum;
    stats.bindingUpdates = totalOps;
    stats.fallbackCount = 1u;
    return stats;
}

static PointerBindingWorkStats simulateWeightRematerializeBindingWork(const NnNodeConfig *nodeConfig) {
    PointerBindingWorkStats stats;
    uint64_t targetBytes = parseEnvUint64Or("EDGEVISOR_WEIGHT_REMATERIALIZE_BYTES", 0u);
    if (targetBytes == 0u) {
        const uint64_t estimated = estimateNodeWeightBytes(nodeConfig);
        targetBytes = estimated > 0u ? estimated : (64ull * 1024ull * 1024ull);
    }
    const uint64_t capBytes = parseEnvUint64Or("EDGEVISOR_WEIGHT_REMATERIALIZE_MAX_BYTES", 256ull * 1024ull * 1024ull);
    if (capBytes > 0u && targetBytes > capBytes) targetBytes = capBytes;
    const uint64_t passes = std::max<uint64_t>(1u, parseEnvUint64Or("EDGEVISOR_WEIGHT_REMATERIALIZE_PASSES", 1u));
    const uint64_t chunkBytesRaw = parseEnvUint64Or("EDGEVISOR_WEIGHT_REMATERIALIZE_CHUNK_BYTES", 8ull * 1024ull * 1024ull);
    const size_t chunkBytes = (size_t)std::max<uint64_t>(1024u, std::min<uint64_t>(chunkBytesRaw, targetBytes));

    std::vector<NnByte> host(chunkBytes);
    std::vector<NnByte> device(chunkBytes);
    for (size_t i = 0u; i < host.size(); ++i) {
        host[i] = (NnByte)((i * 131u + 17u) & 0xffu);
    }

    uint64_t copied = 0u;
    uint64_t checksum = 1099511628211ull;
    for (uint64_t p = 0u; p < passes; ++p) {
        uint64_t passCopied = 0u;
        while (passCopied < targetBytes) {
            const size_t n = (size_t)std::min<uint64_t>((uint64_t)chunkBytes, targetBytes - passCopied);
            std::memcpy(device.data(), host.data(), n);
            if (n > 0u) {
                device[0] ^= (NnByte)((copied + p) & 0xffu);
                checksum ^= (uint64_t)device[0] + ((uint64_t)device[n - 1u] << 8) + copied;
                checksum *= 1099511628211ull;
            }
            copied += (uint64_t)n;
            passCopied += (uint64_t)n;
        }
    }

    gPointerBindingSink ^= checksum;
    stats.bindingUpdates = (nodeConfig != nullptr) ? (uint64_t)nodeConfig->nSegments : 0u;
    stats.materializedBytes = targetBytes * passes;
    stats.fallbackCount = 1u;
    return stats;
}

void NnFakeNodeSynchronizer::sync(NnUint segmentIndex, NnUint nThreads, NnUint threadIndex) {
    // Nothing
}

NnNetExecution::NnNetExecution(NnUint nThreads, NnNetConfig *netConfig) {
    this->nThreads = nThreads;
    this->nBatches = netConfig->nBatches;
    this->nPipes = netConfig->nPipes;
    this->batchSize = 0; // This value must be overwritten before calling forward
    this->position = 0;

    pipes = new NnByte *[netConfig->nPipes];
    for (NnUint pipeIndex = 0; pipeIndex < netConfig->nPipes; pipeIndex++) {
        NnPipeConfig *pipeConfig = &netConfig->pipes[pipeIndex];
        NnByte *pipe = new NnByte[pipeConfig->size.nBytes];
        std::memset(pipe, 0, pipeConfig->size.nBytes);
        pipes[pipeIndex] = pipe;
    }

    layerPerf = nullptr;
}

NnNetExecution::~NnNetExecution() {
    if (layerPerf != nullptr) {
        delete layerPerf;
        layerPerf = nullptr;
    }
    for (NnUint pipeIndex = 0; pipeIndex < nPipes; pipeIndex++)
        delete[] pipes[pipeIndex];
    delete[] pipes;
}

void NnNetExecution::setBatchSize(NnUint batchSize) {
    assert(batchSize <= nBatches);
    this->batchSize = batchSize;
}

void NnNetExecution::setPosition(NnUint position) {
    this->position = position;
}

NnExecutorDevice::NnExecutorDevice(NnDevice *device, int segmentFrom, int segmentTo) {
    this->device = std::unique_ptr<NnDevice>(device);
    this->segmentFrom = segmentFrom;
    this->segmentTo = segmentTo;
}

NnExecutorException::NnExecutorException(const std::string message)
    : std::runtime_error(message) 
{}

NnExecutor::NnExecutor(NnNetConfig *netConfig, NnNodeConfig *nodeConfig, std::vector<NnExecutorDevice> *devices, NnNetExecution *netExecution, NnNodeSynchronizer *synchronizer, bool benchmark)
    : netExecution(netExecution), nodeConfig(nodeConfig), segments(nodeConfig->nSegments), steps(), segmentKinds(), segmentRuntimeRoles(), segmentLayerIndex(), segmentHasExecOps(), segmentEnabled(nullptr), threads(nullptr)
    , bubbleShadowMutex(), lastBubbleShadowStats{}, lastSyncProfile{}, bubbleShadowComplete(false), bubbleShadowCursor(0u), bubbleShadowDrainUs(0u), shadowCompletionCounted_(false), bubbleShadowStepIndices(), shadowFilledThrough_(), kvConvertUsTotal_(0ull), kvConvertCount_(0u), segmentSyncProfileKinds()
    , residencyDevice(nullptr)
    // Read once: everything downstream branches on this flag (or on the null
    // context.kvOpTiming pointer it publishes), so an ordinary run costs one
    // getenv in the constructor and nothing per token.
    , kvOpTimingEnabled_(kvOpTimingEnvEnabled())
    , ppOpTimingEnabled_(ppOpTimingEnvEnabled())
    , ppWireFloatType_(F_32)
    , hasPpHop_(false)
    , ppDynamicMode_(false)
    , ppF32Pipe_((NnUint)-1)
    , ppQ80Pipe_((NnUint)-1)
{
    if (isBubbleShadowKvEnabledForExecutor() && netExecution->nThreads != 1u)
        throw std::invalid_argument("Shadow KV requires one executor thread");
    NnUint maxNThreads = 0;
    for (NnExecutorDevice &d : *devices) {
        if (d.device->maxNThreads() > maxNThreads)
            maxNThreads = d.device->maxNThreads();
    }
    if (netExecution->nThreads > maxNThreads)
        throw std::invalid_argument("This configuration supports max " + std::to_string(maxNThreads) + " threads");

    // Lazily allocate per-layer profiling state when benchmark/profile is enabled.
    if (benchmark && this->netExecution != nullptr && this->netExecution->layerPerf == nullptr) {
        const NnUint maxLayer = inferMaxLayerIndex(nodeConfig);
        const NnUint nLayers = maxLayer + 1u;
        auto *st = new NnNetExecution::LayerPerfState();
        st->nLayers = nLayers;
        st->attnUs.resize(nLayers, 0ull);
        st->ffnUs.resize(nLayers, 0ull);
        this->netExecution->layerPerf = st;
    }

    bool useSynchronizer = netConfig->nNodes > 1;

    // Build segment kind table for this node config.
    segmentKinds.assign(nodeConfig->nSegments, SEG_KIND_OTHER);
    segmentRuntimeRoles.assign(nodeConfig->nSegments, SEG_ROLE_UNGUARDED);
    segmentLayerIndex.assign(nodeConfig->nSegments, -1);
    segmentHasExecOps.assign(nodeConfig->nSegments, 0u);
    segmentSyncProfileKinds.assign(nodeConfig->nSegments, SEG_SYNC_OTHER);
    std::vector<int> segmentActiveLayers(nodeConfig->nSegments, -1);
    const std::unordered_set<NnUint> skipPrimaryLayers = parseLayerSetEnv("EDGEVISOR_RUNTIME_PRIMARY_SKIP_LAYERS");
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        segmentKinds[s] = classifySegmentKind(nodeConfig->segments[s]);
        segmentRuntimeRoles[s] = classifySegmentRuntimeRole(&nodeConfig->segments[s], segmentKinds[s]);
        segmentSyncProfileKinds[s] = classifySegmentSyncProfileKind(&nodeConfig->segments[s]);
        int activeLayer = -1;
        int redundantLayer = -1;
        int shadowKvLayer = -1;
        inferActiveRedundantAndShadowKvLayer(
            &nodeConfig->segments[s],
            &activeLayer,
            &redundantLayer,
            &shadowKvLayer);
        segmentActiveLayers[s] = activeLayer;
        segmentLayerIndex[s] =
            (activeLayer >= 0) ? activeLayer :
            ((redundantLayer >= 0) ? redundantLayer : shadowKvLayer);
        segmentHasExecOps[s] = (nodeConfig->segments[s].nOps > 0) ? 1u : 0u;
    }

    // Wire activation precision of this node's PP graph. Taken from the pipe a
    // SYNC_PP_SEND / SYNC_PP_RECV step names, which is X for an FP32 handoff and
    // X_PP for Q80. A node with no PP hop never has one, so it stays F_32.
    ppWireFloatType_ = F_32;
    hasPpHop_ = false;
    ppDynamicMode_ = false;
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        const NnSegmentConfig &seg = nodeConfig->segments[s];
        if (seg.syncs == nullptr) continue;
        for (NnUint i = 0; i < seg.nSyncs; ++i) {
            const NnSyncType type = seg.syncs[i].syncType;
            if (type != SYNC_PP_SEND && type != SYNC_PP_RECV) continue;
            hasPpHop_ = true;
            const NnUint pipeIndex = seg.syncs[i].pipeIndex;
            if (netConfig != nullptr && pipeIndex < netConfig->nPipes) {
                ppWireFloatType_ = netConfig->pipes[pipeIndex].size.floatType;
            }
            break;
        }
    }
    // --pp-float-type dynamic is recognised from the graph, not from the
    // environment: the sender's pp_send segment carries the extra
    // "pp_cast_out_f32" op only when the builder was asked for both casts. That
    // keeps a static run -- including one bootstrapped from a dynamic root that
    // was not rebuilt -- from ever taking the dynamic path.
    //
    // A worker does not build that graph itself (it deserializes the root's node
    // config, whose op names are not on the wire), so it is told by the
    // executor's owner through setPpDynamicMode() instead.
    for (NnUint s = 0; s < nodeConfig->nSegments && !ppDynamicMode_; ++s) {
        if (segmentHasOpName(&nodeConfig->segments[s], "pp_cast_out_f32")) ppDynamicMode_ = true;
    }

    // Resolve the two pipes the dynamic hop can use. On a sender they are the
    // outputs of the two casts; on a receiver they are the recv sync's pipe and
    // the dequantize target. Both sides of a hop are needed at runtime because
    // the wire kind is only known per token.
    ppF32Pipe_ = (NnUint)-1;
    ppQ80Pipe_ = (NnUint)-1;
    if (ppDynamicMode_) {
        for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
            const NnSegmentConfig &seg = nodeConfig->segments[s];
            if (seg.syncs != nullptr) {
                for (NnUint i = 0; i < seg.nSyncs; ++i) {
                    if (seg.syncs[i].syncType == SYNC_PP_RECV) ppQ80Pipe_ = seg.syncs[i].pipeIndex;
                }
            }
            for (NnUint i = 0; seg.ops != nullptr && i < seg.nOps; ++i) {
                const NnOpConfig &op = seg.ops[i];
                if (op.name == nullptr || op.output.source != SRC_PIPE) continue;
                if (std::strcmp(op.name, "pp_cast_out_f32") == 0 ||
                    std::strcmp(op.name, "pp_cast_in") == 0) {
                    ppF32Pipe_ = op.output.pointerIndex;
                } else if (std::strcmp(op.name, "pp_cast_out") == 0) {
                    ppQ80Pipe_ = op.output.pointerIndex;
                }
            }
        }
    }

    segmentEnabled.reset(new std::atomic_uint8_t[nodeConfig->nSegments]);
    const bool enablePrimaryByDefault = parseEnvBoolOr("EDGEVISOR_RUNTIME_ACTIVE_SEG_ENABLED", true);
    const bool enableRedundantByDefault = parseEnvBoolOr("EDGEVISOR_RUNTIME_REDUNDANT_SEG_ENABLED", false);
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        const NnByte role = segmentRuntimeRoles[s];
        const bool enabled =
            (role == SEG_ROLE_PRIMARY) ? enablePrimaryByDefault :
            (role == SEG_ROLE_REDUNDANT) ? enableRedundantByDefault :
            (role == SEG_ROLE_SHADOW_KV) ? false :
            (role == SEG_ROLE_SHIFTED_PP_START) ? false :
            true;
        bool finalEnabled = enabled;
        if (role == SEG_ROLE_PRIMARY && segmentActiveLayers[s] >= 0 &&
            skipPrimaryLayers.find((NnUint)segmentActiveLayers[s]) != skipPrimaryLayers.end()) {
            finalEnabled = false;
        }
        segmentEnabled[s].store(finalEnabled ? 1u : 0u, std::memory_order_relaxed);
    }

    for (NnUint segmentIndex = 0; segmentIndex < nodeConfig->nSegments; segmentIndex++) {
        NnDevice *device = nullptr;
        for (NnExecutorDevice &d : *devices) {
            if (
                (d.segmentFrom == -1 && d.segmentTo == -1) ||
                (segmentIndex >= d.segmentFrom && segmentIndex <= d.segmentTo)
            ) {
                device = d.device.get();
                break;
            }
        }
        if (device == nullptr)
            throw std::invalid_argument("Cannot locate device for segment " + std::to_string(segmentIndex));

        NnSegmentConfig *segmentConfig = &nodeConfig->segments[segmentIndex];
        const NnByte segKind = segmentKinds[segmentIndex];
        const NnByte segRole = segmentRuntimeRoles[segmentIndex];
        const bool hasExecOps = segmentConfig->nOps > 0;
        const bool hasSyncOps = useSynchronizer && segmentConfig->nSyncs > 0;
        const bool segEnabled = segmentEnabled[segmentIndex].load(std::memory_order_relaxed) != 0u;
        int activeLayer = -1;
        int redundantLayer = -1;
        inferActiveAndRedundantLayer(segmentConfig, &activeLayer, &redundantLayer);

        if (productLogLevel() >= 1) std::printf(
            "executor-init node=%u segment=%u kind=%s role=%s enabled=%u activeLayer=%d redundantLayer=%d nOps=%u nSyncs=%u createExec=%u createSync=%u\n",
            (unsigned)(nodeConfig ? nodeConfig->nodeIndex : 0u),
            (unsigned)segmentIndex,
            segmentKindToString(segKind),
            segmentRoleToString(segRole),
            segEnabled ? 1u : 0u,
            activeLayer,
            redundantLayer,
            (unsigned)segmentConfig->nOps,
            (unsigned)segmentConfig->nSyncs,
            hasExecOps ? 1u : 0u,
            hasSyncOps ? 1u : 0u);

        if (segmentConfig->nOps > 0) {
            NnDeviceSegment *segment = device->createSegment(segmentIndex);
            segments[segmentIndex] = std::unique_ptr<NnDeviceSegment>(segment);

            for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
                steps.push_back(NnExecutorStep{ STEP_EXECUTE_OP, segment, opIndex, &segmentConfig->ops[opIndex], segmentIndex });
            }
        }
        if (useSynchronizer && segmentConfig->nSyncs > 0){
            steps.push_back(NnExecutorStep{ STEP_SYNC_NODES, nullptr, segmentIndex, nullptr, segmentIndex });
        }

    }

    steps.shrink_to_fit();
    bubbleShadowStepIndices.clear();
    for (NnUint i = 0u; i < (NnUint)steps.size(); ++i) {
        const NnExecutorStep &step = steps[i];
        if (step.segmentIndex < segmentRuntimeRoles.size() &&
            segmentRuntimeRoles[step.segmentIndex] == SEG_ROLE_SHADOW_KV) {
            bubbleShadowStepIndices.push_back(i);
        }
    }
    bubbleShadowStepIndices.shrink_to_fit();

    context.nThreads = netExecution->nThreads;
    context.synchronizer = synchronizer;
    context.nSteps = (NnUint)steps.size();
    context.steps = steps.data();
    context.layerPerf = (this->netExecution != nullptr) ? this->netExecution->layerPerf : nullptr;
    context.segmentKinds = segmentKinds.empty() ? nullptr : segmentKinds.data();
    context.segmentRuntimeRoles = segmentRuntimeRoles.empty() ? nullptr : segmentRuntimeRoles.data();
    context.segmentEnabled = segmentEnabled.get();
    context.segmentLayerIndex = segmentLayerIndex.empty() ? nullptr : segmentLayerIndex.data();
    context.segmentHasExecOps = segmentHasExecOps.empty() ? nullptr : segmentHasExecOps.data();
    context.nSegments = (this->nodeConfig != nullptr) ? this->nodeConfig->nSegments : 0u;
    context.nodeIndex = (this->nodeConfig != nullptr) ? this->nodeConfig->nodeIndex : 0u;
    context.syncProfile = &lastSyncProfile;
    context.segmentSyncProfileKinds = segmentSyncProfileKinds.empty() ? nullptr : segmentSyncProfileKinds.data();
    context.residencyDevice = nullptr;
    context.residencyStage = nullptr;
    context.nodeConfig = nodeConfig;
    context.executor = this;
    // Publish the dynamic-PP decision state only when the graph was built for
    // it, so the execute path's per-step branch is a single null check.
    context.ppDynamic = ppDynamicMode_ ? &ppDynamicState_ : nullptr;
    // Publish the KV timing block only when the run asked for it. Null is the
    // signal every measurement path checks for, so this single assignment is
    // what keeps a normal run free of clock reads and device syncs.
    context.kvOpTiming = kvOpTimingEnabled_ ? &kvOpTiming_ : nullptr;
    // PP activation timing is published separately even though it books into the
    // same struct: a run that only wants [pp-perf] must not also switch the KV
    // counters (and the backend's per-op self-timing) on.
    context.ppOpTiming = ppOpTimingEnabled_ ? &kvOpTiming_ : nullptr;
    // A backend that times KV ops itself needs the same block, and only gets
    // one when timing is on.
    if (kvOpTimingEnabled_) {
        for (NnExecutorDevice &d : *devices) {
            if (d.device) d.device->setKvOpTimingSink(&kvOpTiming_);
        }
    }
    context.currentStepIndex.store(0u);
    context.doneThreadCount.store(0u);
    context.isAlive.store(false);
    context.batchSize = 0u;
    context.position = 0u;
    std::memset(context.totalTime, 0, sizeof(context.totalTime));
    // Stage execution time is the takeover split's speed signal, so the timer
    // stays on even when the benchmark flag is off. The extra read is one
    // clock sample per step on the last thread.
    (void)benchmark;
    context.timer = new Timer();

    threads = new NnExecutorThread[netExecution->nThreads];
    for (NnUint threadIndex = 0; threadIndex < netExecution->nThreads; threadIndex++) {
        NnExecutorThread *thread = &threads[threadIndex];
        thread->threadIndex = threadIndex;
        thread->context = &context;
    }

    // --- Single-device pipe residency -------------------------------------
    // Residency is worth having only when one device owns every segment of this
    // node: then no other backend has to see a pipe between two of its ops, and
    // the device can keep the pipes on the GPU for the whole forward. Any
    // multi-device layout (CUDA plus a CPU fallback range, as in the mixed
    // nn-cuda-test case) keeps the old per-segment upload/download path, so the
    // cross-device pipe semantics stay exactly as they are.
    if (devices->size() == 1u && !devices->empty()) {
        NnExecutorDevice &only = (*devices)[0];
        const bool coversAll =
            (only.segmentFrom == -1 && only.segmentTo == -1) ||
            (only.segmentFrom == 0 && only.segmentTo >= (int)nodeConfig->nSegments - 1);
        if (coversAll && only.device) residencyDevice = only.device.get();
    }
    if (residencyDevice != nullptr) {
        context.residencyDevice = residencyDevice;
        // The plan is the only source of stage membership here: nodeConfig has
        // no stage pointer, and the sync semantics depend on the stage's node
        // count. A node without a stage keeps residencyStage == nullptr, which
        // makes every conditional sync treat itself as multi-node (the safe
        // direction: an extra re-upload instead of a stale read).
        context.residencyStage = nullptr;
        if (nodeConfig->partitionPlan != nullptr) {
            const NnUnevenPartitionPlan *plan = nodeConfig->partitionPlan;
            for (NnUint s = 0u; s < plan->nStages && context.residencyStage == nullptr; ++s) {
                const NnStageConfig &st = plan->stages[s];
                for (NnUint i = 0u; i < st.nNodes; ++i) {
                    if (st.nodeIndices[i] != nodeConfig->nodeIndex) continue;
                    context.residencyStage = &st;
                    break;
                }
            }
        }
        // Tell the device which segments carry per-layer GPU timing so it can
        // record cudaEvents at the segment boundaries.
        //
        // Every ATTN/FFN segment that the main executor loop can run is
        // registered, so the sum matches the CPU-side accounting exactly: a
        // disabled takeover segment never records an event and contributes
        // nothing, while an enabled one contributes, just as executeStep charges
        // its op steps. Shadow-KV segments are excluded: they run in the drain
        // after every thread returned, and the CPU accounting does not charge
        // that work to a layer either.
        std::vector<NnLayerPerfSegmentBinding> bindings;
        for (NnUint s = 0u; s < nodeConfig->nSegments; ++s) {
            const NnByte kind = segmentKinds[s];
            if (kind != NN_SEG_KIND_ATTN && kind != NN_SEG_KIND_FFN) continue;
            if (segmentHasExecOps.size() <= s || segmentHasExecOps[s] == 0u) continue;
            if (s < segmentRuntimeRoles.size() && segmentRuntimeRoles[s] == SEG_ROLE_SHADOW_KV) continue;
            if (segmentLayerIndex[s] < 0) continue;
            NnLayerPerfSegmentBinding b;
            b.segmentIndex = s;
            b.layerIndex = (NnUint)segmentLayerIndex[s];
            b.kind = kind;
            bindings.push_back(b);
        }
        residencyDevice->setLayerPerfSegments(bindings);
    }
}

NnExecutor::~NnExecutor() {
    if (context.timer != nullptr)
        delete context.timer;
    delete[] threads;
}

void NnExecutor::loadWeight(const char *name, NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight) {
    bool loaded = false;
    for (NnUint segmentIndex = 0; segmentIndex < nodeConfig->nSegments; segmentIndex++) {
        NnSegmentConfig *segmentConfig = &nodeConfig->segments[segmentIndex];
        for (NnUint i = 0; i < segmentConfig->nOps; i++) {
            NnOpConfig *opConfig = &segmentConfig->ops[i];
            if (opConfig->index == opIndex && std::strcmp(opConfig->name, name) == 0) {
                NnDeviceSegment *segment = segments[segmentIndex].get();
                assert(segment != nullptr);
                // Shadow KV and takeover segments may share the same logical
                // op name/layer, so every matching segment must receive weight.
                segment->loadWeight(i, offset, nBytes, weight);
                loaded = true;
            }
        }
    }
    if (loaded) return;
    throw std::invalid_argument(
        "Cannot locate op name='" + std::string(name) +
        "' index=" + std::to_string(opIndex) +
        " on node=" + std::to_string(nodeConfig ? nodeConfig->nodeIndex : 0u) +
        ". (Likely plan/config mismatch between root and worker binaries or --ratios)"
    );
}

inline void executeStep(NnExecutorStep *step, NnUint nThreads, NnExecutorThread *thread, NnExecutorContext *context) {
    const bool segRuntimePrint = isSegRuntimePrintEnabled();
    const bool isThread0 = (thread != nullptr && thread->threadIndex == 0u);
    const bool canInspectSeg =
        (context != nullptr && step != nullptr && step->segmentIndex < context->nSegments &&
         context->segmentEnabled != nullptr && context->segmentLayerIndex != nullptr &&
         context->segmentHasExecOps != nullptr && context->segmentRuntimeRoles != nullptr);
    const bool isFirstExecOpStep = (step->type == STEP_EXECUTE_OP && step->arg0 == 0u);
    const bool isSyncOnlyStep = (step->type == STEP_SYNC_NODES && canInspectSeg && context->segmentHasExecOps[step->segmentIndex] == 0u);

    if (context != nullptr && context->segmentEnabled != nullptr && step->segmentIndex < context->nSegments) {
        const bool enabled = context->segmentEnabled[step->segmentIndex].load(std::memory_order_relaxed) != 0u;

        if (segRuntimePrint && isThread0 && canInspectSeg && (isFirstExecOpStep || isSyncOnlyStep)) {
            const int layer = context->segmentLayerIndex[step->segmentIndex];
            const NnByte role = context->segmentRuntimeRoles[step->segmentIndex];
            std::printf("🧮 [seg-runtime] segment=%u layer=%d role=%s status=%s\n",
                (unsigned)step->segmentIndex,
                layer,
                segmentRoleToString(role),
                enabled ? "执行" : "休眠");
        }

        if (!enabled) {
            return;
        }
    }

    if (shouldInjectTestComputeDelay(step, thread, context)) {
        const long delayUs = testComputeDelayConfig().delayUs;
        std::this_thread::sleep_for(std::chrono::microseconds(delayUs));
    }

    // --pp-float-type dynamic: only the cast that matches this token's wire kind
    // runs. The receiver's pp_cast_in is skipped for an F32-framed packet, which
    // costs 0 us, and the segment's SYNC_WITH_ROOT still broadcasts X.
    if (thread != nullptr && thread->threadIndex == 0u && skipDynamicPpCastStep(step, context)) {
        return;
    }

    if (step->type == STEP_EXECUTE_OP) {
        // Exact KV op timing ([kv-perf]). Off unless EDGEVISOR_KV_OP_TIMING=1,
        // and even then only KV work is measured. A normal run takes exactly
        // the old path: no clock sample and no device sync.
        NnKvOpTiming *kvTiming = (context != nullptr) ? context->kvOpTiming : nullptr;
        // PP activation timing ([pp-perf]). Same shape, separate switch, and the
        // same segment device used for the sync bracket.
        NnKvOpTiming *ppTiming = (context != nullptr) ? context->ppOpTiming : nullptr;
        NnDevice *timingDevice = (step->segment != nullptr) ? step->segment->getDevice() : nullptr;
        if (timingDevice == nullptr && context != nullptr) timingDevice = context->residencyDevice;
        // A backend that runs a whole segment inside one forward() call (CUDA)
        // times its own KV ops: here only the op-0 step does any work, so
        // bracketing the executor steps would charge the entire segment to
        // whichever op happened to come first. That backend also books its own
        // whole-segment shadow total, so this side stays out of it entirely.
        const bool backendTimesOps =
            timingDevice != nullptr && timingDevice->kvOpTimingPerOpInBackend();
        // PP activation casts have their own account and their own bracket, and
        // they are not KV ops. They are resolved first so that turning on
        // EDGEVISOR_KV_OP_TIMING (which also enables the PP counters) does not
        // silently drop them: a pp_cast_* is never a KV op, so the two branches
        // below can never both claim the same step.
        //
        // `backendTimesOps` deliberately does not gate this. It exists because a
        // self-timing backend charges a whole *multi-op* segment to op 0; the PP
        // segments hold exactly one op each (plus a sync), so bracketing the
        // executor step measures precisely that cast on every backend.
        const bool ppCastSeg =
            (context != nullptr && context->nodeConfig != nullptr &&
             step->segmentIndex < context->nSegments &&
             context->nodeConfig->segments[step->segmentIndex].nOps == 1u);
        const bool ppCastOp = ppTiming != nullptr && isThread0 &&
            ppCastSeg && isPpCastTimedOp(step->opConfig);
        if (ppCastOp) {
            // One op wide: quantize on the sender, dequantize on the receiver,
            // once per token per boundary. `synchronize()` is the general device
            // fence (not KV-specific), so this works for CPU, CUDA and Vulkan.
            if (timingDevice != nullptr) timingDevice->synchronize();
            const unsigned long long startUs = kvTimingNowUs();
            step->segment->forward(step->arg0, nThreads, thread->threadIndex, context->batchSize);
            if (timingDevice != nullptr) timingDevice->synchronize();
            const unsigned long long elapsedUs = kvTimingNowUs() - startUs;
            if (nameHas(step->opConfig->name, "pp_cast_out")) ppTiming->notePpQuant(elapsedUs);
            else ppTiming->notePpDequant(elapsedUs);
        } else if (kvTiming != nullptr && isThread0) {
            const NnByte role = (context->segmentRuntimeRoles != nullptr &&
                                 step->segmentIndex < context->nSegments)
                ? context->segmentRuntimeRoles[step->segmentIndex] : SEG_ROLE_UNGUARDED;
            const bool shadowSegment = (role == SEG_ROLE_REDUNDANT || role == SEG_ROLE_SHADOW_KV);
            const bool kvOp = !backendTimesOps && isKvTimedOp(step->opConfig);
            // With a self-timing backend the segment books its own shadow total
            // (see NnCudaDeviceSegment::forward), so this side must not add it
            // again: the whole-segment number comes from exactly one place.
            const bool measureShadow = shadowSegment && !backendTimesOps;
            if (measureShadow || kvOp) {
                if (timingDevice != nullptr) timingDevice->syncForTiming();
                const unsigned long long startUs = kvTimingNowUs();
                step->segment->forward(step->arg0, nThreads, thread->threadIndex, context->batchSize);
                if (timingDevice != nullptr) timingDevice->syncForTiming();
                const unsigned long long elapsedUs = kvTimingNowUs() - startUs;
                // shadow_compute is the cost of the redundant/shadow work as a
                // whole; the shift/attention counters overlap it on purpose,
                // since they say how much of that work was KV rather than
                // adding to it.
                if (measureShadow) kvTiming->noteShadowCompute(elapsedUs);
                if (kvOp) {
                    if (step->opConfig->code == OP_SHIFT) kvTiming->noteShift(shadowSegment, elapsedUs);
                    else kvTiming->noteAtt(elapsedUs);
                }
            } else {
                step->segment->forward(step->arg0, nThreads, thread->threadIndex, context->batchSize);
            }
        } else {
            step->segment->forward(step->arg0, nThreads, thread->threadIndex, context->batchSize);
        }
    } else if (step->type == STEP_SYNC_NODES) {
        NnExecutor *executor = context->executor;
        // --pp-float-type dynamic keeps each PP cast in its own one-op segment
        // and the syncs in sync-only segments, so the residency path's own
        // publish (which covers pipes written by the segment it just forwarded)
        // never hands these to the host. The syncs read them from
        // execution->pipes[], so publish them here. syncPipeToHost() is a no-op
        // unless the device really holds newer bytes, and the whole block is
        // gated on dynamic mode, so a static run is untouched.
        if (context->ppDynamic != nullptr && context->residencyDevice != nullptr &&
            context->ppDynamic->active.load(std::memory_order_relaxed) != 0u &&
            thread != nullptr && thread->threadIndex == 0u && context->nodeConfig != nullptr &&
            step->segmentIndex < context->nSegments) {
            const NnSegmentConfig &dynSeg = context->nodeConfig->segments[step->segmentIndex];
            for (NnUint i = 0; dynSeg.syncs != nullptr && i < dynSeg.nSyncs; ++i) {
                context->residencyDevice->syncPipeToHost(dynSeg.syncs[i].pipeIndex, context->batchSize);
                if (dynSeg.syncs[i].syncType != SYNC_PP_SEND || context->executor == nullptr) continue;
                // pp_send names only X, but the wire kind (latched after the
                // cast ran) may ship X_PP instead.
                NnUint f32Pipe = (NnUint)-1;
                NnUint q80Pipe = (NnUint)-1;
                if (context->executor->getPpWirePipes(&f32Pipe, &q80Pipe)) {
                    context->residencyDevice->syncPipeToHost(f32Pipe, context->batchSize);
                    context->residencyDevice->syncPipeToHost(q80Pipe, context->batchSize);
                }
            }
        }
        // The PP root-wait bubble is a sync-only step where this node has no
        // local compute left to do: everything it needs is on the wire. That is
        // the one place the shadow KV pass can run concurrently with the wait
        // instead of being charged to the token after the forward.
        if (executor != nullptr && executor->shouldRunBubbleShadowDuringSync(step, nThreads, thread->threadIndex)) {
            std::thread shadowThread([executor]() {
                // A throw out of a std::thread body is std::terminate, and a
                // failed shadow pass must not take the whole forward down: its
                // result is a cache the next token can rebuild. Swallow it and
                // leave the cursor where it stopped.
                try {
                    (void)executor->runBubbleShadowRedundantChunk(0u, true);
                } catch (...) {
                }
            });
            try {
                context->synchronizer->sync(step->arg0, nThreads, thread->threadIndex);
            } catch (...) {
                // Join before unwinding so the thread never outlives the state
                // it reads. A failed sync leaves the forward itself failed, but
                // the shadow pass still has to be reclaimed.
                if (shadowThread.joinable()) shadowThread.join();
                throw;
            }
            if (shadowThread.joinable()) shadowThread.join();
        } else {
            context->synchronizer->sync(step->arg0, nThreads, thread->threadIndex);
        }
    } else {
        throw std::invalid_argument("Unsupported step type");
    }
}

static std::exception_ptr g_executorError;
static std::atomic_flag g_executorErrorClaim = ATOMIC_FLAG_INIT;

// Which pipes a sync step leaves host-authoritative. Every sync writes through
// `execution->pipes[]`, so a pipe whose payload a sync can receive from a peer
// ends up with bytes the device copy does not have.
//
// Pipes a sync only *reads* must stay device-authoritative: SYNC_PP_SEND just
// puts X on the wire, and invalidating it would force a pointless re-upload of
// the very buffer the kernels just produced.
//
// SYNC_WITH_ROOT / SYNC_NODE_SLICES are conditional: they exchange bytes only
// when the stage has peers. On the 4xT4 pipeline every stage holds exactly one
// node, so those calls return immediately and the device copy is still the one
// the kernels wrote.
static bool syncWritesHostPipe(NnSyncType syncType, const NnStageConfig *stage) {
    const bool multiNodeStage = (stage == nullptr || stage->nNodes > 1u);
    switch (syncType) {
        case SYNC_PP_RECV:
            // The received activation lands in the host pipe.
            return true;
        case SYNC_WITH_ROOT:
        case SYNC_NODE_SLICES:
            return multiNodeStage;
        case SYNC_PP_SEND:
            // Read-only: the pipe is read here and the peer's copy is its own.
            return false;
        case SYNC_NODE_SLICES_EXCEPT_ROOT:
        case SYNC_NODE_SLICES_TO_STAGE_ROOT:
            // Senders read the pipe, receivers write it, and the role is not
            // visible from here. Marking it dirty on both sides is the safe
            // direction: a needless re-upload, never a stale read.
            return true;
        default:
            return true;
    }
}

// After a sync step: tell the single resident device which of the pipes that
// sync touched it must re-read from the host before a kernel uses them again.
// A disabled segment's steps are skipped entirely by executeStep, so its sync
// never ran and its pipes must keep whatever state they had.
static void invalidatePipesAfterSync(NnExecutorContext *context, NnUint segmentIndex) {
    if (context == nullptr || context->residencyDevice == nullptr) return;
    if (context->segmentEnabled != nullptr && segmentIndex < context->nSegments &&
        context->segmentEnabled[segmentIndex].load(std::memory_order_relaxed) == 0u) {
        return;
    }
    const NnNodeConfig *nodeConfig = context->nodeConfig;
    if (nodeConfig == nullptr || segmentIndex >= nodeConfig->nSegments) return;
    const NnSegmentConfig &seg = nodeConfig->segments[segmentIndex];
    if (seg.syncs == nullptr) return;
    for (NnUint i = 0; i < seg.nSyncs; ++i) {
        const NnSyncConfig &sync = seg.syncs[i];
        if (!syncWritesHostPipe(sync.syncType, context->residencyStage)) continue;
        context->residencyDevice->invalidatePipeOnDevice(sync.pipeIndex);
        // A dynamic PP receive writes whichever pipe the framing header
        // selected: the Q80 wire pipe (sync.pipeIndex) or the FP32 X pipe that
        // pp_cast_in dequantizes into. The sync only names the first, so the
        // device would otherwise keep a stale X resident for a token whose
        // pp_cast_in was gated off and hand the kernels the previous token's
        // activation.
        if (sync.syncType == SYNC_PP_RECV && context->executor != nullptr && context->ppDynamic != nullptr) {
            NnUint f32Pipe = (NnUint)-1;
            NnUint q80Pipe = (NnUint)-1;
            if (context->executor->getPpWirePipes(&f32Pipe, &q80Pipe)) {
                context->residencyDevice->invalidatePipeOnDevice(f32Pipe);
                context->residencyDevice->invalidatePipeOnDevice(q80Pipe);
            }
        }
    }
}

// Opens the single-device residency window for one forward() and closes it on
// every exit path, including the NnPeerOfflineException a failed sync step
// throws. Without this, a mid-forward throw would leave the device thinking its
// pipes are authoritative and the next forward would read stale device bytes.
struct ForwardResidencyGuard {
    NnDevice *device;
    NnNetExecution *execution;
    bool active;
    ForwardResidencyGuard(NnDevice *device, NnNetExecution *execution)
        : device(device), execution(execution), active(false) {
        if (device != nullptr && execution != nullptr) {
            device->beginForward(execution);
            active = true;
        }
    }
    ~ForwardResidencyGuard() {
        finish();
    }
    // Idempotent: forward() calls it explicitly after the shadow drain so the
    // download happens inside the timed region, and the destructor covers the
    // throw paths.
    void finish() {
        if (!active) return;
        active = false;
        device->endForward(execution);
    }
private:
    ForwardResidencyGuard(const ForwardResidencyGuard &);
    ForwardResidencyGuard &operator=(const ForwardResidencyGuard &);
};

static inline void *executorThreadHandler(void *arg) {
    NnExecutorThread *thread = (NnExecutorThread *)arg;
    NnExecutorContext *context = thread->context;
    NnUint nThreads = context->nThreads;
    NnUint doneCount = nThreads - 1;

    while (context->isAlive.load()) {
        const unsigned int currentStepIndex = context->currentStepIndex.load();
        if (currentStepIndex == context->nSteps)
            break;

        NnExecutorStep *step = &context->steps[currentStepIndex];
        try {
            executeStep(step, nThreads, thread, context);
        } catch (const std::runtime_error &e) {
            context->isAlive.store(false);
            if (!g_executorErrorClaim.test_and_set(std::memory_order_acq_rel))
                g_executorError = std::current_exception();
            printf("Execution error: %s\n", e.what());
            break;
        }

        NnUint currentCount = context->doneThreadCount.fetch_add(1);
        if (currentCount == doneCount) {
            if (context->timer != nullptr) {
                NnUint time = context->timer->elapsedMicroseconds();
                context->totalTime[step->type] += time;

                if (context->syncProfile != nullptr && context->segmentSyncProfileKinds != nullptr &&
                    step->type == STEP_SYNC_NODES && step->segmentIndex < context->nSegments) {
                    const NnByte syncKind = context->segmentSyncProfileKinds[step->segmentIndex];
                    if (syncKind == SEG_SYNC_PP_SEND) {
                        context->syncProfile->ppSendUs += (unsigned long long)time;
                    } else if (syncKind == SEG_SYNC_PP_RECV) {
                        context->syncProfile->ppRecvUs += (unsigned long long)time;
                    } else if (syncKind == SEG_SYNC_ROOT_WAIT) {
                        context->syncProfile->rootWaitUs += (unsigned long long)time;
                    } else if (syncKind == SEG_SYNC_LOGITS) {
                        context->syncProfile->logitsUs += (unsigned long long)time;
                    } else {
                        context->syncProfile->otherUs += (unsigned long long)time;
                    }
                }

                // Per-layer compute profiling (ATTN/FFN only).
                if (context->layerPerf != nullptr && context->segmentKinds != nullptr && step->type == STEP_EXECUTE_OP && step->opConfig != nullptr) {
                    const NnUint layerIndex = step->opConfig->index;
                    if (layerIndex < context->layerPerf->nLayers && step->segmentIndex < context->nSegments) {
                        const NnByte kind = context->segmentKinds[step->segmentIndex];
                        if (kind == SEG_KIND_ATTN) {
                            context->layerPerf->attnUs[layerIndex] += (unsigned long long)time;
                        } else if (kind == SEG_KIND_FFN) {
                            context->layerPerf->ffnUs[layerIndex] += (unsigned long long)time;
                        }
                    }
                }

                context->timer->reset();
            }

            // Optional hook after a full sync step (safe: all threads finished sync()).
            if (step->type == STEP_SYNC_NODES && context->synchronizer != nullptr) {
                context->synchronizer->onSyncStepComplete(step->arg0);
            }

            // A sync step just rewrote host pipes behind the device's back. Tell
            // the single device which of them it must re-upload before a kernel
            // reads them again. The device stays authoritative for pipes the
            // sync only read (PP send, logits gather).
            if (step->type == STEP_SYNC_NODES && context->residencyDevice != nullptr) {
                invalidatePipesAfterSync(context, step->segmentIndex);
            }

            context->doneThreadCount.store(0);
            context->currentStepIndex.fetch_add(1);
        } else {
            while (
                context->currentStepIndex.load() == currentStepIndex &&
                context->isAlive.load()
            );
        }
    }
    return nullptr;
}

void NnExecutor::forward() {
    forward(false);
}

void NnExecutor::forward(bool deferBubbleShadow) {
    g_executorError = nullptr;
    g_executorErrorClaim.clear(std::memory_order_release);
    assert(netExecution->batchSize > 0);

    const auto forwardEntered = std::chrono::steady_clock::now();
    NnUint nThreads = netExecution->nThreads;
    context.isAlive.exchange(true);
    context.currentStepIndex.exchange(0);
    context.doneThreadCount.exchange(0);
    context.batchSize = netExecution->batchSize;
    context.position = netExecution->position;

    // Fault schedule: charge this forward the extra time a degraded stage would
    // need. Calibration yields a per-primary-layer cost, so the penalty is
    // (slowdown-1) x (that cost) x (primary layers still here). A stage that
    // handed layers away therefore pays less, which is what a rebalance buys.
    //
    // Deriving the cost per primary layer matters for EV: its forward also runs
    // shadow segments, and those do not get slower when the clock drops. Taking
    // the raw forward time as the baseline would double-count that preparation
    // work into the degradation penalty.
    const FaultScheduleConfig &faultCfg = faultScheduleConfig();
    if (faultCfg.enabled) {
        const double slowdown = faultSlowdownAt(faultCfg, &context);
        if (slowdown > 1.0) {
            const FaultCalibrationState &calib = faultCalibrationState();
            const NnUint layersNow = countExecutedLayers();
            const long perLayerUs = calib.publishedPerLayerUs.load(std::memory_order_relaxed);
            const long baselineUs = faultCfg.stepCostUs > 0 ? faultCfg.stepCostUs : 0;
            double extraUs = 0.0;
            if (perLayerUs > 0 && layersNow > 0u) {
                extraUs = (slowdown - 1.0) * (double)perLayerUs * (double)layersNow;
            } else if (baselineUs > 0) {
                extraUs = (slowdown - 1.0) * (double)baselineUs;
            }
            if (extraUs >= 1.0) {
                static std::atomic<long> lastLoggedPos(-1);
                if (lastLoggedPos.exchange((long)context.position) != (long)context.position) {
                    std::printf("🧱 [fault] node=%d pos=%ld slowdown=%.2f layers=%u "
                                "per_layer_us=%ld extra_us=%.0f\n",
                        (int)context.nodeIndex, (long)context.position, slowdown,
                        (unsigned)layersNow, perLayerUs, extraUs);
                    std::fflush(stdout);
                }
                std::this_thread::sleep_for(std::chrono::microseconds((long long)extraUs));
            }
        }
    }

    resetBubbleShadowStateForForward();

    lastSyncProfile.reset();

    if (context.timer != nullptr) {
        std::memset(context.totalTime, 0, sizeof(context.totalTime));
        context.timer->reset();
    }

    if (netExecution != nullptr && netExecution->layerPerf != nullptr) {
        netExecution->layerPerf->reset();
    }

    // Open the single-device residency window before the first executor thread
    // runs and close it after the shadow drain. RAII, because a sync step can
    // throw NnPeerOfflineException in the middle of the forward: the window has
    // to be closed (and the device copies flushed) on that path too, otherwise
    // the next forward, or a takeover splice, would read a stale device pipe.
    ForwardResidencyGuard residencyGuard(residencyDevice, netExecution);

    NnUint threadIndex;
    for (threadIndex = 1; threadIndex < nThreads; threadIndex++) {
        int result = pthread_create(&threads[threadIndex].handler, NULL, (PthreadFunc)executorThreadHandler, (void *)&threads[threadIndex]);
        assert(result == 0 && "Failed to create thread");
    }
    executorThreadHandler((void *)&threads[0]);
    for (threadIndex = 1; threadIndex < nThreads; threadIndex++)
        pthread_join(threads[threadIndex].handler, NULL);

    // Calibrate the nominal forward cost used by the fault schedule. Only
    // decode forwards before the first fault window are eligible, so the
    // reference is never contaminated by the slowdown we are injecting.
    if (faultCfg.enabled && faultCfg.calibrate && netExecution->batchSize == 1u) {
        const long pos = (long)context.position;
        bool beforeFirstFault = true;
        for (const FaultWindow &w : faultCfg.windows) {
            if (pos >= w.posBegin) { beforeFirstFault = false; break; }
        }
        if (beforeFirstFault) {
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - forwardEntered).count();
            // Normalize to a per-primary-layer cost. The measured forward may
            // also contain shadow (redundant) work, which a degradation does
            // not scale; dividing by the primary layer count and multiplying
            // back at fault time keeps the penalty proportional to the work
            // that actually gets slower.
            const NnUint primaries = countExecutedLayers();
            faultCalibrationObserve(faultCfg, &context, ms, primaries);
        }
    }

    // The root-wait bubble may already have run the shadow pass concurrently
    // with sync(), in which case this drain is a no-op. It stays as the
    // catch-all for nodes without a root-wait step and for the case where the
    // bubble was shorter than the shadow work.
    if (!deferBubbleShadow) {
        drainBubbleShadowKv();
    }
    // Shadow segments write pipes on the device too, so the residency window
    // has to outlive the drain: endForward()'s batch download is what publishes
    // the shadow KV rows and the takeover splice's ZQ back to the host.
    residencyGuard.finish();
    const bool completed = context.isAlive.load();
    context.isAlive.store(false);
    if (g_executorError) {
        std::exception_ptr error = g_executorError;
        g_executorError = nullptr;
        std::rethrow_exception(error);
    }
    if (!completed)
        throw NnExecutorException("Execution failed in one of the threads");
}

NnBubbleShadowStats NnExecutor::runBubbleShadowRedundantInternal(NnUint budgetUs, bool allowWhileRunning) {
    if (!allowWhileRunning && context.isAlive.load()) {
        throw std::runtime_error("Cannot run bubble shadow work while executor is running");
    }

    {
        std::lock_guard<std::mutex> lock(bubbleShadowMutex);
        // forward() resets this cursor once per token and may already drain
        // the work. Re-running from cursor zero would start with the cache
        // advanced by the preceding redundant layer and corrupt KV history.
        if (bubbleShadowComplete) return lastBubbleShadowStats;
    }
    return runBubbleShadowRedundantChunk(budgetUs, allowWhileRunning);
}

NnBubbleShadowStats NnExecutor::runBubbleShadowRedundant(NnUint budgetUs) {
    return runBubbleShadowRedundantInternal(budgetUs, false);
}

void NnExecutor::resetBubbleShadowStateForForward() {
    std::lock_guard<std::mutex> lock(bubbleShadowMutex);
    lastBubbleShadowStats = NnBubbleShadowStats{};
    bubbleShadowComplete = bubbleShadowStepIndices.empty();
    bubbleShadowCursor = 0u;
    bubbleShadowDrainUs = 0u;
    shadowCompletionCounted_ = false;
    // A forward with shadow steps queued *and shadow KV turned on* is one
    // attempt at keeping the redundant KV history current. Whether it reaches
    // the end of the queue is counted separately, and that ratio is the ready
    // rate [kv-perf] reports. A run that never enabled the feature has no
    // attempts, which is not the same as "tried and failed".
    if (!bubbleShadowComplete && kvOpTimingEnabled_ && isBubbleShadowKvEnabledForExecutor()) {
        kvOpTiming_.shadowAttempted.fetch_add(1ull, std::memory_order_relaxed);
    }
}

bool NnExecutor::isRedundantLayerActive(NnUint layerIndex) const {
    if (segmentEnabled == nullptr || nodeConfig == nullptr) return false;
    for (NnUint s = 0u; s < nodeConfig->nSegments; ++s) {
        if (s >= segmentRuntimeRoles.size() || segmentRuntimeRoles[s] != SEG_ROLE_REDUNDANT) continue;
        if (segmentEnabled[s].load(std::memory_order_relaxed) == 0u) continue;

        const NnSegmentConfig *seg = &nodeConfig->segments[s];
        int activeLayer = -1;
        int redundantLayer = -1;
        inferActiveAndRedundantLayer(seg, &activeLayer, &redundantLayer);
        if (redundantLayer >= 0 && (NnUint)redundantLayer == layerIndex) return true;
    }
    return false;
}

void NnExecutor::noteShadowFilled(NnUint layerIndex) {
    if (netExecution == nullptr) return;
    const NnUint batch = std::max<NnUint>(netExecution->batchSize, 1u);
    const NnUint end = netExecution->position + batch;
    if (shadowFilledThrough_.size() <= layerIndex)
        shadowFilledThrough_.resize((size_t)layerIndex + 1u, 0u);
    if (end > shadowFilledThrough_[layerIndex]) shadowFilledThrough_[layerIndex] = end;
}

void NnExecutor::replayRedundantLayer(NnUint layerIndex) {
    if (netExecution == nullptr || netExecution->batchSize == 0u) return;
    const NnUint batchSize = netExecution->batchSize;
    for (const NnExecutorStep &step : steps) {
        if (step.type != STEP_EXECUTE_OP || step.segment == nullptr) continue;
        if (step.segmentIndex >= segmentRuntimeRoles.size()) continue;
        if (segmentRuntimeRoles[step.segmentIndex] != SEG_ROLE_REDUNDANT) continue;
        if (step.segmentIndex >= segmentLayerIndex.size()) continue;
        if (segmentLayerIndex[step.segmentIndex] < 0) continue;
        if ((NnUint)segmentLayerIndex[step.segmentIndex] != layerIndex) continue;
        step.segment->forward(step.arg0, 1u, 0u, batchSize);
    }
    noteShadowFilled(layerIndex);
}

NnUint NnExecutor::executionPosition() const {
    return netExecution == nullptr ? 0u : netExecution->position;
}

bool NnExecutor::redundantShadowCursor(NnUint *filledThrough) const {
    bool any = false;
    NnUint minimum = 0xFFFFFFFFu;
    for (size_t s = 0u; s < segmentRuntimeRoles.size(); ++s) {
        const NnByte role = segmentRuntimeRoles[s];
        if (role != SEG_ROLE_REDUNDANT && role != SEG_ROLE_SHADOW_KV) continue;
        if (s >= segmentLayerIndex.size()) continue;
        const int layer = segmentLayerIndex[s];
        if (layer < 0) continue;
        any = true;
        const NnUint filled = (size_t)layer < shadowFilledThrough_.size()
            ? shadowFilledThrough_[(size_t)layer] : 0u;
        if (filled < minimum) minimum = filled;
    }
    if (!any) {
        if (filledThrough != nullptr) *filledThrough = 0xFFFFFFFFu;
        return false;
    }
    if (filledThrough != nullptr) *filledThrough = minimum;
    return true;
}

bool NnExecutor::shadowCovers(NnUint beginLayer, NnUint endLayer, NnUint position) const {
    return shadowHistoryCovers(
        shadowFilledThrough_.empty() ? nullptr : shadowFilledThrough_.data(),
        (unsigned)shadowFilledThrough_.size(),
        beginLayer,
        endLayer,
        position);
}

NnBubbleShadowStats NnExecutor::runBubbleShadowRedundantChunk(NnUint budgetUs, bool allowWhileRunning) {
    NnBubbleShadowStats stats{};
    if (!allowWhileRunning && context.isAlive.load()) {
        throw std::runtime_error("Cannot run bubble shadow work while executor is running");
    }
    if (netExecution == nullptr || netExecution->batchSize == 0u) return stats;
    if (netExecution->nThreads != 1u) {
        throw std::runtime_error("Shadow KV requires one executor thread");
    }

    const auto start = std::chrono::high_resolution_clock::now();
    auto elapsedUs = [&]() -> unsigned long long {
        return (unsigned long long)std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - start).count();
    };

    const NnUint batchSize = netExecution->batchSize;
    std::unordered_set<NnUint> visitedLayers;
    NnUint lastSegment = (NnUint)-1;

    while (true) {
        NnUint segmentStartCursor = 0u;
        NnUint segmentEndCursor = 0u;
        NnUint segmentIndex = 0u;

        {
            std::unique_lock<std::mutex> lock(bubbleShadowMutex);
            if (bubbleShadowComplete || bubbleShadowCursor >= (NnUint)bubbleShadowStepIndices.size()) {
                bubbleShadowComplete = true;
                break;
            }
            if (budgetUs > 0u && elapsedUs() >= (unsigned long long)budgetUs) {
                stats.budgetHit = 1u;
                break;
            }

            segmentStartCursor = bubbleShadowCursor;
            const NnUint firstStepIndex = bubbleShadowStepIndices[segmentStartCursor];
            if (firstStepIndex >= (NnUint)steps.size()) {
                bubbleShadowCursor += 1u;
                continue;
            }
            segmentIndex = steps[firstStepIndex].segmentIndex;
            segmentEndCursor = segmentStartCursor;
            while (segmentEndCursor < (NnUint)bubbleShadowStepIndices.size()) {
                const NnUint idx = bubbleShadowStepIndices[segmentEndCursor];
                if (idx >= (NnUint)steps.size() || steps[idx].segmentIndex != segmentIndex) break;
                segmentEndCursor += 1u;
            }
            bubbleShadowCursor = segmentEndCursor;
        }

        if (segmentIndex >= segmentRuntimeRoles.size()) continue;
        if (segmentRuntimeRoles[segmentIndex] != SEG_ROLE_SHADOW_KV) continue;
        if (segmentIndex < segmentLayerIndex.size() &&
            segmentLayerIndex[segmentIndex] >= 0 &&
            isRedundantLayerActive((NnUint)segmentLayerIndex[segmentIndex])) {
            continue;
        }

        if (lastSegment != segmentIndex) {
            lastSegment = segmentIndex;
            stats.segmentsVisited += 1u;
            const NnByte kind = segmentIndex < segmentKinds.size() ? segmentKinds[segmentIndex] : SEG_KIND_OTHER;
            if (kind == SEG_KIND_ATTN) {
                stats.attnSegments += 1u;
            } else if (kind == SEG_KIND_FFN) {
                stats.ffnSegments += 1u;
            } else {
                stats.otherSegments += 1u;
            }
            if (segmentIndex < segmentLayerIndex.size() && segmentLayerIndex[segmentIndex] >= 0) {
                visitedLayers.insert((NnUint)segmentLayerIndex[segmentIndex]);
            }
        }

        for (NnUint c = segmentStartCursor; c < segmentEndCursor; ++c) {
            const NnUint stepIndex = bubbleShadowStepIndices[c];
            if (stepIndex >= (NnUint)steps.size()) continue;
            NnExecutorStep *step = &steps[stepIndex];
            if (step->type == STEP_SYNC_NODES) {
                stats.skippedSyncSteps += 1u;
                continue;
            }
            if (step->type != STEP_EXECUTE_OP) continue;
            if (step->segment == nullptr) continue;

            step->segment->forward(step->arg0, 1u, 0u, batchSize);
            stats.opStepsExecuted += 1u;
        }

        if (segmentIndex < segmentLayerIndex.size() && segmentLayerIndex[segmentIndex] >= 0) {
            const int layer = segmentLayerIndex[segmentIndex];
            noteShadowFilled((NnUint)layer);
            int nextLayer = -1;
            if (bubbleShadowCursor < (NnUint)bubbleShadowStepIndices.size()) {
                const NnUint nextStep = bubbleShadowStepIndices[bubbleShadowCursor];
                if (nextStep < (NnUint)steps.size()) {
                    const NnUint nextSegment = steps[nextStep].segmentIndex;
                    if (nextSegment < segmentLayerIndex.size())
                        nextLayer = segmentLayerIndex[nextSegment];
                }
            }
            // The next shadow layer reads the stage-output cache. Replay this
            // layer's full redundant forward first so that cache is the real
            // input of layer+1, not the original stage output again.
            if (nextLayer == layer + 1)
                replayRedundantLayer((NnUint)layer);
        }
    }

    stats.uniqueLayers = (NnUint)visitedLayers.size();
    stats.elapsedUs = elapsedUs();

    {
        std::lock_guard<std::mutex> lock(bubbleShadowMutex);
        lastBubbleShadowStats.segmentsVisited += stats.segmentsVisited;
        lastBubbleShadowStats.opStepsExecuted += stats.opStepsExecuted;
        lastBubbleShadowStats.skippedSyncSteps += stats.skippedSyncSteps;
        lastBubbleShadowStats.attnSegments += stats.attnSegments;
        lastBubbleShadowStats.ffnSegments += stats.ffnSegments;
        lastBubbleShadowStats.otherSegments += stats.otherSegments;
        lastBubbleShadowStats.uniqueLayers += stats.uniqueLayers;
        lastBubbleShadowStats.budgetHit |= stats.budgetHit;
        lastBubbleShadowStats.elapsedUs += stats.elapsedUs;
        if (bubbleShadowCursor >= (NnUint)bubbleShadowStepIndices.size()) {
            bubbleShadowComplete = true;
            stats.completed = 1u;
            lastBubbleShadowStats.completed = 1u;
            // Count each finished pass once, even if several chunks race to
            // close it (root-wait thread plus the post-forward drain).
            if (kvOpTimingEnabled_ && !shadowCompletionCounted_) {
                shadowCompletionCounted_ = true;
                kvOpTiming_.shadowCompleted.fetch_add(1ull, std::memory_order_relaxed);
            }
        }
    }

    if (!allowWhileRunning && context.timer != nullptr) {
        context.timer->reset();
    }
    return stats;
}

void NnExecutor::drainBubbleShadowKv() {
    if (!isBubbleShadowKvEnabledForExecutor()) return;

    bool needsDrain = false;
    {
        std::lock_guard<std::mutex> lock(bubbleShadowMutex);
        needsDrain = !bubbleShadowComplete && bubbleShadowCursor < (NnUint)bubbleShadowStepIndices.size();
    }
    if (!needsDrain) return;

    const auto start = std::chrono::high_resolution_clock::now();
    (void)runBubbleShadowRedundantChunk(0u, true);
    const unsigned long long drainUs = (unsigned long long)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - start).count();
    std::lock_guard<std::mutex> lock(bubbleShadowMutex);
    bubbleShadowDrainUs += (NnUint)std::min<unsigned long long>(drainUs, (unsigned long long)UINT32_MAX);
    lastBubbleShadowStats.drainUs = bubbleShadowDrainUs;
}

NnBubbleShadowStats NnExecutor::getLastBubbleShadowStats() const {
    std::lock_guard<std::mutex> lock(bubbleShadowMutex);
    return lastBubbleShadowStats;
}

bool NnExecutor::hasPendingBubbleShadow() const {
    std::lock_guard<std::mutex> lock(bubbleShadowMutex);
    return !bubbleShadowComplete && bubbleShadowCursor < (NnUint)bubbleShadowStepIndices.size();
}

bool NnExecutor::shouldRunBubbleShadowDuringSync(const NnExecutorStep *step, NnUint nThreads, NnUint threadIndex) const {
    if (!isBubbleShadowKvEnabledForExecutor()) return false;
    if (!bubbleShadowRootWaitAsyncEnabled()) return false;
    // The chunk runner drives the shadow segments with one thread, and the
    // extra thread must not race a second executor thread for the same
    // scratch buffers. Anything but the single-threaded layout keeps the old
    // post-forward drain.
    if (nThreads != 1u || threadIndex != 0u) return false;
    if (step == nullptr || step->type != STEP_SYNC_NODES) return false;
    if (step->segmentIndex >= segmentSyncProfileKinds.size()) return false;
    if (segmentSyncProfileKinds[step->segmentIndex] != SEG_SYNC_ROOT_WAIT) return false;
    return hasPendingBubbleShadow();
}

void NnExecutor::runDeferredBubbleShadowKv() {
    if (!isBubbleShadowKvEnabledForExecutor()) return;
    if (!hasPendingBubbleShadow()) return;
    // forward(true) closed its own residency window, so this needs its own.
    // The guard also keeps the device's pipe-ownership bookkeeping consistent
    // for the shadow segments' device writes.
    ForwardResidencyGuard residencyGuard(residencyDevice, netExecution);
    drainBubbleShadowKv();
    residencyGuard.finish();
}

NnExecutorSyncProfile NnExecutor::getLastSyncProfile() const {
    return lastSyncProfile;
}

void NnExecutor::logKvPerf() const {
    if (!kvOpTimingEnabled_) return;
    const unsigned long long attempted = kvOpTiming_.shadowAttempted.load(std::memory_order_relaxed);
    const unsigned long long completed = kvOpTiming_.shadowCompleted.load(std::memory_order_relaxed);
    const double readyRate = attempted == 0ull ? 0.0 : (double)completed / (double)attempted;
    std::printf("[kv-perf] node=%u kv_shift_primary_us=%llu kv_shift_shadow_us=%llu kv_att_us=%llu "
                "shadow_compute_us=%llu shadow_attempted=%llu shadow_completed=%llu "
                "shadow_ready_rate=%.4f convert_count=%u convert_us=%llu\n",
        (unsigned)nodeIndex(),
        kvOpTiming_.shiftPrimaryUs.load(std::memory_order_relaxed),
        kvOpTiming_.shiftShadowUs.load(std::memory_order_relaxed),
        kvOpTiming_.attUs.load(std::memory_order_relaxed),
        kvOpTiming_.shadowComputeUs.load(std::memory_order_relaxed),
        attempted,
        completed,
        readyRate,
        (unsigned)kvConvertCount_,
        kvConvertUsTotal_);
    std::fflush(stdout);
}

void NnExecutor::logPpPerf() const {
    if (!ppOpTimingEnabled_) return;
    std::printf("[pp-perf] node=%u quant_count=%llu quant_us=%llu dequant_count=%llu dequant_us=%llu\n",
        (unsigned)nodeIndex(),
        kvOpTiming_.ppQuantCount.load(std::memory_order_relaxed),
        kvOpTiming_.ppQuantUs.load(std::memory_order_relaxed),
        kvOpTiming_.ppDequantCount.load(std::memory_order_relaxed),
        kvOpTiming_.ppDequantUs.load(std::memory_order_relaxed));
    std::fflush(stdout);
}

void NnExecutor::refreshPointers() {
    if (context.isAlive.load()) {
        throw std::runtime_error("Cannot refresh pointers while executor is running");
    }
    const EdgeVisorAblationConfig &cfg = getEdgeVisorAblationConfig();
    EdgeVisorAblationEvent event;
    event.eventId = "binding_refresh";
    event.selectedPolicy = std::string("pointer_") + toString(cfg.pointerSwizzlingMode);
    event.bindingUpdateCount = nodeConfig != nullptr ? nodeConfig->nSegments : 0u;

    const auto t0 = std::chrono::high_resolution_clock::now();
    PointerBindingWorkStats stats;
    if (cfg.pointerSwizzlingMode == PointerSwizzlingMode::OPERATOR_REBUILD) {
        stats = simulateOperatorRebuildBindingWork(nodeConfig);
        event.fallbackReason = "operator_rebuild_substitutes_lightweight_pointer_swizzling";
        event.stallTimeMs = 0.0;
    } else if (cfg.pointerSwizzlingMode == PointerSwizzlingMode::WEIGHT_REMATERIALIZE) {
        stats = simulateWeightRematerializeBindingWork(nodeConfig);
        event.fallbackReason = "weight_rematerialize_substitutes_lightweight_pointer_swizzling";
        event.stallTimeMs = 0.0;
    }

    for (NnUint segmentIndex = 0; segmentIndex < nodeConfig->nSegments; segmentIndex++) {
        NnDeviceSegment *segment = segments[segmentIndex].get();
        if (segment == nullptr)
            continue;
        segment->refreshPointers();
    }
    const auto t1 = std::chrono::high_resolution_clock::now();

    event.tBindMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (stats.bindingUpdates > 0u) event.bindingUpdateCount = stats.bindingUpdates;
    event.materializedBytes = stats.materializedBytes;
    event.fallbackCount = stats.fallbackCount;
    edgevisorAblationLogEvent(event);
}

void NnExecutor::refreshTouchedSegmentPointers(const std::vector<NnUint> &segmentIndices) {
    if (nodeConfig == nullptr) return;
    // No isAlive guard on purpose: the caller is a KV buffer conversion, and a
    // real dropout runs it from the failover hook while the forward that
    // noticed the dead peer is still on the stack. The converted buffers belong
    // to the layer's redundant/shadow segments only, which are idle at this
    // point (the gate has not opened before a promotion, and has just closed
    // after a demotion), so refreshing them cannot race a running op.
    for (size_t i = 0; i < segmentIndices.size(); ++i) {
        const NnUint segmentIndex = segmentIndices[i];
        if (segmentIndex >= nodeConfig->nSegments || segmentIndex >= segments.size()) continue;
        NnDeviceSegment *segment = segments[segmentIndex].get();
        if (segment == nullptr) continue;
        segment->refreshPointers();
    }
}

void NnExecutor::setPartitionPlan(const NnUnevenPartitionPlan *plan) {
    if (context.isAlive.load()) {
        throw std::runtime_error("Cannot update partition plan while executor is running");
    }
    for (NnUint segmentIndex = 0; segmentIndex < nodeConfig->nSegments; segmentIndex++) {
        NnDeviceSegment *segment = segments[segmentIndex].get();
        if (segment == nullptr)
            continue;
        segment->setPartitionPlan(plan);
    }
}

void NnExecutor::applyPartitionPlan(const NnUnevenPartitionPlan *plan) {
    setPartitionPlan(plan);
    refreshPointers();
}

void NnExecutor::setSegmentEnabled(NnUint segmentIndex, bool enabled) {
    if (segmentEnabled == nullptr || nodeConfig == nullptr || segmentIndex >= nodeConfig->nSegments) {
        throw std::out_of_range("segmentIndex out of range");
    }
    segmentEnabled[segmentIndex].store(enabled ? 1u : 0u, std::memory_order_relaxed);
}

void NnExecutor::setRuntimeLayerGate(bool enablePrimarySegments, bool enableRedundantSegments) {
    if (segmentEnabled == nullptr || nodeConfig == nullptr) return;
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        const NnByte role = (s < segmentRuntimeRoles.size()) ? segmentRuntimeRoles[s] : SEG_ROLE_UNGUARDED;
        if (role == SEG_ROLE_PRIMARY) {
            segmentEnabled[s].store(enablePrimarySegments ? 1u : 0u, std::memory_order_relaxed);
        } else if (role == SEG_ROLE_REDUNDANT) {
            segmentEnabled[s].store(enableRedundantSegments ? 1u : 0u, std::memory_order_relaxed);
        }
    }
}

void NnExecutor::setPrimaryLayerEnabled(NnUint layerIndex, bool enabled) {
    if (segmentEnabled == nullptr || nodeConfig == nullptr) return;
    NnUint matched = 0u;
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        if (s >= segmentRuntimeRoles.size()) continue;
        if (segmentRuntimeRoles[s] != SEG_ROLE_PRIMARY && segmentRuntimeRoles[s] != SEG_ROLE_SHIFTED_PP_START) continue;
        const NnSegmentConfig *seg = &nodeConfig->segments[s];
        int activeLayer = -1;
        int redundantLayer = -1;
        inferActiveAndRedundantLayer(seg, &activeLayer, &redundantLayer);
        if (activeLayer >= 0 && (NnUint)activeLayer == layerIndex) {
            if (segmentRuntimeRoles[s] == SEG_ROLE_PRIMARY) {
                segmentEnabled[s].store(enabled ? 1u : 0u, std::memory_order_relaxed);
                matched += 1u;
            } else if (!enabled) {
                segmentEnabled[s].store(0u, std::memory_order_relaxed);
            }
        }
    }
    std::printf("🛂 [layer-gate] node=%u role=primary layer=%u enabled=%u matchedSegs=%u\n",
        (unsigned)(nodeConfig ? nodeConfig->nodeIndex : 0u),
        (unsigned)layerIndex,
        enabled ? 1u : 0u,
        (unsigned)matched);
    std::fflush(stdout);
}

void NnExecutor::setRedundantLayerEnabled(NnUint layerIndex, bool enabled) {
    if (segmentEnabled == nullptr || nodeConfig == nullptr) return;
    NnUint matched = 0u;
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        if (s >= segmentRuntimeRoles.size() || segmentRuntimeRoles[s] != SEG_ROLE_REDUNDANT) continue;
        const NnSegmentConfig *seg = &nodeConfig->segments[s];
        int activeLayer = -1;
        int redundantLayer = -1;
        inferActiveAndRedundantLayer(seg, &activeLayer, &redundantLayer);
        if (redundantLayer >= 0 && (NnUint)redundantLayer == layerIndex) {
            segmentEnabled[s].store(enabled ? 1u : 0u, std::memory_order_relaxed);
            matched += 1u;
        }
    }
    std::printf("🛂 [layer-gate] node=%u role=redundant layer=%u enabled=%u matchedSegs=%u\n",
        (unsigned)(nodeConfig ? nodeConfig->nodeIndex : 0u),
        (unsigned)layerIndex,
        enabled ? 1u : 0u,
        (unsigned)matched);
    std::fflush(stdout);
}

void NnExecutor::spliceRedundantLayersIntoSend(NnUint beginLayer, NnUint endLayer) {
    if (netExecution == nullptr || beginLayer >= endLayer) return;
    const NnUint batchSize = netExecution->batchSize;
    if (batchSize == 0u) return;
    auto layerInRange = [&](NnUint segmentIndex) -> bool {
        if (segmentIndex >= segmentLayerIndex.size()) return false;
        const int layer = segmentLayerIndex[segmentIndex];
        return layer >= 0 && (NnUint)layer >= beginLayer && (NnUint)layer < endLayer;
    };
    for (const NnExecutorStep &step : steps) {
        if (step.type != STEP_EXECUTE_OP || step.segment == nullptr) continue;
        if (step.segmentIndex >= segmentRuntimeRoles.size()) continue;
        if (segmentRuntimeRoles[step.segmentIndex] != SEG_ROLE_REDUNDANT) continue;
        if (!layerInRange(step.segmentIndex)) continue;
        if (segmentEnabled != nullptr &&
            segmentEnabled[step.segmentIndex].load(std::memory_order_relaxed) == 0u) continue;
        step.segment->forward(step.arg0, 1u, 0u, batchSize);
    }
    // Refresh the wire-format activation the failed send left behind. Static
    // f32/q80 graphs have exactly one pp_cast_out, so this is the same single
    // statement it always was. A dynamic graph has both casts, each in its own
    // one-op segment, and only the one matching the current wire kind may run:
    // the packet the retry sends is the one the framing header will describe.
    const bool dynamic = (context.ppDynamic != nullptr &&
                          context.ppDynamic->active.load(std::memory_order_relaxed) != 0u);
    const NnUint sendMode = dynamic
        ? context.ppDynamic->sendMode.load(std::memory_order_relaxed) : 0u;
    for (const NnExecutorStep &step : steps) {
        if (step.type != STEP_EXECUTE_OP || step.segment == nullptr || step.opConfig == nullptr) continue;
        if (step.opConfig->name == nullptr) continue;
        const bool isCastQ80 = std::strcmp(step.opConfig->name, "pp_cast_out") == 0;
        const bool isCastF32 = std::strcmp(step.opConfig->name, "pp_cast_out_f32") == 0;
        if (!isCastQ80 && !isCastF32) continue;
        if (dynamic) {
            // Run only the cast the current wire kind needs.
            if (isCastQ80 && sendMode == 0u) continue;
            if (isCastF32 && sendMode != 0u) continue;
        } else if (isCastF32) {
            continue;
        }
        step.segment->forward(step.arg0, 1u, 0u, batchSize);
    }
}

void NnExecutor::setShiftedPpStartLayerEnabled(NnUint layerIndex, bool enabled) {
    if (segmentEnabled == nullptr || nodeConfig == nullptr) return;
    NnUint shiftedMatched = 0u;
    NnUint primaryAttMatched = 0u;
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        if (s >= segmentRuntimeRoles.size()) continue;
        const NnSegmentConfig *seg = &nodeConfig->segments[s];
        int activeLayer = -1;
        int redundantLayer = -1;
        inferActiveAndRedundantLayer(seg, &activeLayer, &redundantLayer);
        if (activeLayer < 0 || (NnUint)activeLayer != layerIndex) continue;

        const NnByte role = segmentRuntimeRoles[s];
        if (role == SEG_ROLE_SHIFTED_PP_START) {
            segmentEnabled[s].store(enabled ? 1u : 0u, std::memory_order_relaxed);
            shiftedMatched += 1u;
        }
    }
    if (shiftedMatched > 0u) {
        for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
            if (s >= segmentRuntimeRoles.size()) continue;
            const NnSegmentConfig *seg = &nodeConfig->segments[s];
            int activeLayer = -1;
            int redundantLayer = -1;
            inferActiveAndRedundantLayer(seg, &activeLayer, &redundantLayer);
            if (activeLayer < 0 || (NnUint)activeLayer != layerIndex) continue;

            const NnByte role = segmentRuntimeRoles[s];
            if (role == SEG_ROLE_PRIMARY && s < segmentKinds.size() && segmentKinds[s] == SEG_KIND_ATTN) {
            // Shifted PP start reads from X pipe; primary attention reads from
            // ZQ. They are mutually exclusive for the same layer.
                segmentEnabled[s].store(enabled ? 0u : 1u, std::memory_order_relaxed);
                primaryAttMatched += 1u;
            }
        }
    }
    std::printf("🛂 [layer-gate] node=%u role=shifted-pp-start layer=%u enabled=%u matchedSegs=%u primaryAttToggled=%u\n",
        (unsigned)(nodeConfig ? nodeConfig->nodeIndex : 0u),
        (unsigned)layerIndex,
        enabled ? 1u : 0u,
        (unsigned)shiftedMatched,
        (unsigned)primaryAttMatched);
    std::fflush(stdout);
}

bool NnExecutor::isSegmentEnabled(NnUint segmentIndex) const {
    if (segmentEnabled == nullptr || nodeConfig == nullptr || segmentIndex >= nodeConfig->nSegments) {
        return false;
    }
    return segmentEnabled[segmentIndex].load(std::memory_order_relaxed) != 0u;
}

void NnExecutor::setPpSyncEnabled(bool enabled) {
    if (segmentEnabled == nullptr || nodeConfig == nullptr) return;
    NnUint matched = 0u;
    NnUint castInMatched = 0u;
    NnUint castOutF32Matched = 0u;
    NnUint broadcastMatched = 0u;
    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        if (s >= segmentSyncProfileKinds.size()) continue;
        const NnByte kind = segmentSyncProfileKinds[s];
        if (kind == SEG_SYNC_PP_SEND || kind == SEG_SYNC_PP_RECV) {
            segmentEnabled[s].store(enabled ? 1u : 0u, std::memory_order_relaxed);
            matched += 1u;
            continue;
        }
        // The Q80 receiver's dequantize segment is a separate segment that has
        // to follow the receive it belongs to: bypassing the hop means its
        // pp_cast_in must go quiet too, otherwise it would read a stale
        // X_PP (or an uninitialized one) with the sync disabled. The plain
        // F_32 graph has no such segment, so its behaviour is unchanged.
        if (segmentHasOpName(&nodeConfig->segments[s], "pp_cast_in")) {
            segmentEnabled[s].store(enabled ? 1u : 0u, std::memory_order_relaxed);
            castInMatched += 1u;
        }
        // A dynamic sender holds both casts, each in its own one-op segment.
        // Bypassing the hop must silence the F32 one too; the executor already
        // gates the Q80 one per token.
        if (segmentHasOpName(&nodeConfig->segments[s], "pp_cast_out_f32")) {
            segmentEnabled[s].store(enabled ? 1u : 0u, std::memory_order_relaxed);
            castOutF32Matched += 1u;
        }
        // A dynamic receiver broadcasts X in its own segment right after the
        // (gated) cast. With the hop bypassed nothing has received a new
        // activation, so that broadcast must not run either.
        if (segmentHasOpName(&nodeConfig->segments[s], "pp_x_broadcast")) {
            segmentEnabled[s].store(enabled ? 1u : 0u, std::memory_order_relaxed);
            broadcastMatched += 1u;
        }
    }
    std::printf("🛂 [stage-bypass] node=%u ppSyncEnabled=%u matchedSegs=%u ppCastInSegs=%u "
                "ppCastOutF32Segs=%u ppXBroadcastSegs=%u\n",
        (unsigned)(nodeConfig ? nodeConfig->nodeIndex : 0u),
        enabled ? 1u : 0u,
        (unsigned)matched,
        (unsigned)castInMatched,
        (unsigned)castOutF32Matched,
        (unsigned)broadcastMatched);
    std::fflush(stdout);
}

bool NnExecutor::exportLayerKvRow(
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
    if (nodeConfig == nullptr || segments.empty() || kvDim == 0u || outDim == 0u) return false;
    if (partial && rangeStart + rangeLen > kvDim) return false;

    bool readAny = false;
    std::unordered_set<NnUint> readK;
    std::unordered_set<NnUint> readV;

    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        if (s >= segments.size()) continue;
        NnDeviceSegment *baseSeg = segments[s].get();
        if (baseSeg == nullptr) continue;
        auto *cpuSeg = dynamic_cast<NnCpuDeviceSegment *>(baseSeg);
        if (cpuSeg == nullptr || cpuSeg->device == nullptr) {
            if (baseSeg->exportLayerKvRow(layerIndex, position, kvDim, kRow, vRow, rangeStart, rangeLen)) {
                readAny = true;
            }
            continue;
        }

        NnSegmentConfig *seg = &nodeConfig->segments[s];
        for (NnUint i = 0; i < seg->nOps; ++i) {
            const NnOpConfig &op = seg->ops[i];
            if (op.code != OP_MULTIHEAD_ATT || op.index != layerIndex) continue;
            const auto *cfg = (const NnMultiHeadAttOpConfig *)op.config;
            if (cfg == nullptr) continue;
            const NnUint kvWidth = (cfg->kvStride != 0u) ? cfg->kvStride : cfg->kvDim0;

            auto readOne = [&](NnUint bufIdx, std::vector<float> &dstRow, std::unordered_set<NnUint> &seen) {
                if (seen.find(bufIdx) != seen.end()) return;
                if (bufIdx >= cpuSeg->device->getBufferCount()) return;

                const NnSize3D &bSize = nodeConfig->buffers[bufIdx].size;
                const NnFloatType bType = bSize.floatType;
                const bool quantCache = isKvQuantFloatType(bType);
                if (!quantCache && bType != F_32) return;
                if (bSize.x == 0u || bSize.y == 0u) return;
                if (position >= cfg->seqLen) return;

                const NnUint srcStart = partial ? rangeStart : cfg->kvStart;
                const NnUint dstStart = partial ? 0u : cfg->kvStart;
                const NnUint needLen = partial ? rangeLen : cfg->kvDim0;
                if (srcStart >= bSize.x || dstStart >= dstRow.size() || needLen == 0u) return;

                // Quantized K caches are per-slot byte layouts; bound channel
                // reads by the KV row width instead of the raw buffer extent.
                const bool isKCache = (bufIdx == cfg->keyCacheBufferIndex);
                const NnUint srcAvail = (quantCache && isKCache)
                    ? (kvWidth - srcStart)
                    : (NnUint)bSize.x - srcStart;
                const NnUint dstAvail = (NnUint)dstRow.size() - dstStart;
                const NnUint readLen = std::min(needLen, std::min(srcAvail, dstAvail));
                if (readLen == 0u) return;

                NnByte *buf = cpuSeg->device->buffers[bufIdx];
                float *dstPtr = dstRow.data() + dstStart;
                bool readOk = false;
                if (bType == F_32) {
                    const float *src = (const float *)buf + (NnSize)position * (NnSize)bSize.x + (NnSize)srcStart;
                    std::memcpy(dstPtr, src, (size_t)readLen * sizeof(float));
                    readOk = true;
                } else if (isKCache) {
                    // K: per-slot [meta][sealed groups][FP32 residual], slot 0.
                    const NnSize perSlotBytes = (NnSize)bSize.x;
                    const NnSize groupBytes = kvCacheKGroupBytes(bType, kvWidth);
                    const NnSize residualBytes = kvCacheKResidualBytes(kvWidth);
                    if (perSlotBytes > (NnSize)kvCacheKMetaBytes() + residualBytes) {
                        const NnUint nGroups = (NnUint)((perSlotBytes - (NnSize)kvCacheKMetaBytes() - residualBytes) / groupBytes);
                        const NnByte *slotBase = buf;
                        std::uint32_t sealedThrough;
                        std::memcpy(&sealedThrough, slotBase, sizeof(sealedThrough));
                        const NnByte *groupsBase = slotBase + kvCacheKMetaBytes();
                        const float *residual = (const float *)(groupsBase + (NnSize)nGroups * groupBytes);
                        assert((srcStart % KV_QUANT_GROUP_SIZE) == 0u);
                        assert((readLen % KV_QUANT_GROUP_SIZE) == 0u);
                        if ((NnUint)position < sealedThrough) {
                            dequantizeKRowFromGroup(
                                bType,
                                groupsBase + (NnSize)((NnUint)position / KV_QUANT_GROUP_SIZE) * groupBytes,
                                kvWidth,
                                srcStart,
                                readLen,
                                (NnUint)position % KV_QUANT_GROUP_SIZE,
                                dstPtr);
                        } else {
                            std::memcpy(dstPtr,
                                residual + (NnSize)((NnUint)position % KV_QUANT_GROUP_SIZE) * (NnSize)kvWidth + (NnSize)srcStart,
                                (size_t)readLen * sizeof(float));
                        }
                        readOk = true;
                    }
                } else {
                    // V: one quantized block row per token, slot 0 rows.
                    const NnSize rowBytes = getBytes(bType, kvWidth);
                    const NnSize blockBytes = (bType == F_Q4_KV) ? sizeof(NnBlockQ4Kv) : sizeof(NnBlockQ2Kv);
                    const NnByte *rowPtr = buf + (NnSize)position * rowBytes + (NnSize)(srcStart / KV_QUANT_GROUP_SIZE) * blockBytes;
                    assert((srcStart % KV_QUANT_GROUP_SIZE) == 0u);
                    assert((readLen % KV_QUANT_GROUP_SIZE) == 0u);
                    if (bType == F_Q4_KV)
                        dequantizeQ4KvVToF32((const NnBlockQ4Kv *)rowPtr, dstPtr, readLen, 1u, 0u);
                    else
                        dequantizeQ2KvVToF32((const NnBlockQ2Kv *)rowPtr, dstPtr, readLen, 1u, 0u);
                    readOk = true;
                }
                if (!readOk) return;
                seen.insert(bufIdx);
                readAny = true;
                if (migrationVerboseLogEnabled()) {
                    std::printf("🧩 [kv-export] node=%u seg=%u layer=%u pos=%u buf=%u srcRange=[%u,%u) dstRange=[%u,%u) partial=%u\n",
                        (unsigned)(nodeConfig ? nodeConfig->nodeIndex : 0u),
                        (unsigned)s,
                        (unsigned)layerIndex,
                        (unsigned)position,
                        (unsigned)bufIdx,
                        (unsigned)srcStart,
                        (unsigned)(srcStart + readLen),
                        (unsigned)dstStart,
                        (unsigned)(dstStart + readLen),
                        partial ? 1u : 0u);
                }
            };

            readOne(cfg->keyCacheBufferIndex, kRow, readK);
            readOne(cfg->valueCacheBufferIndex, vRow, readV);
        }
    }

    if (!readAny) {
        std::printf("⚠️  [kv-export] no source buffers read for layer=%u pos=%u\n",
            (unsigned)layerIndex,
            (unsigned)position);
        std::fflush(stdout);
    } else {
        std::fflush(stdout);
    }
    return readAny;
}

bool NnExecutor::applyTransferredKvRow(
    NnUint layerIndex,
    NnUint position,
    const std::vector<float> &kRow,
    const std::vector<float> &vRow,
    NnUint rangeStart,
    NnUint rangeLen) {
    if (nodeConfig == nullptr || segments.empty()) return false;
    if (kRow.empty() || vRow.empty() || kRow.size() != vRow.size()) return false;
    if (rangeLen != 0u && rangeLen != kRow.size()) return false;

    bool wroteAny = false;
    std::unordered_set<NnUint> writtenK;
    std::unordered_set<NnUint> writtenV;

    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        if (s >= segments.size()) continue;
        NnDeviceSegment *baseSeg = segments[s].get();
        if (baseSeg == nullptr) continue;
        auto *cpuSeg = dynamic_cast<NnCpuDeviceSegment *>(baseSeg);
        if (cpuSeg == nullptr || cpuSeg->device == nullptr) {
            if (baseSeg->applyTransferredKvRow(layerIndex, position, kRow, vRow, rangeStart, rangeLen)) {
                wroteAny = true;
            }
            continue;
        }

        NnSegmentConfig *seg = &nodeConfig->segments[s];
        for (NnUint i = 0; i < seg->nOps; ++i) {
            const NnOpConfig &op = seg->ops[i];
            if (op.code != OP_MULTIHEAD_ATT || op.index != layerIndex) continue;

            const auto *cfg = (const NnMultiHeadAttOpConfig *)op.config;
            if (cfg == nullptr) continue;
            const NnUint kvWidth = (cfg->kvStride != 0u) ? cfg->kvStride : cfg->kvDim0;

            auto writeOne = [&](NnUint bufIdx, const std::vector<float> &srcRow, std::unordered_set<NnUint> &written, const char *tag) {
                if (written.find(bufIdx) != written.end()) return;
                if (bufIdx >= cpuSeg->device->getBufferCount()) return;

                const NnSize3D &bSize = nodeConfig->buffers[bufIdx].size;
                const NnFloatType bType = bSize.floatType;
                const bool quantCache = isKvQuantFloatType(bType);
                if (!quantCache && bType != F_32) return;
                if (bSize.x == 0u || bSize.y == 0u) return;
                if (position >= cfg->seqLen) return;

                const bool partial = rangeLen != 0u;
                const NnUint dstStart = partial ? rangeStart : cfg->kvStart;
                const NnUint srcStart = partial ? 0u : cfg->kvStart;
                const NnUint needLen = partial ? rangeLen : cfg->kvDim0;
                if (srcStart >= srcRow.size() || dstStart >= bSize.x || needLen == 0u) return;

                // Quantized K caches are per-slot byte layouts; bound channel
                // writes by the KV row width instead of the raw buffer extent.
                const bool isKCache = (bufIdx == cfg->keyCacheBufferIndex);
                const NnUint dstAvail = (quantCache && isKCache)
                    ? (kvWidth - dstStart)
                    : (NnUint)bSize.x - dstStart;
                const NnUint srcAvail = (NnUint)srcRow.size() - srcStart;
                const NnUint writeLen = std::min(needLen, std::min(srcAvail, dstAvail));
                if (writeLen == 0u) return;

                NnByte *buf = cpuSeg->device->buffers[bufIdx];
                bool writeOk = false;
                if (bType == F_32) {
                    float *dst = (float *)buf + (NnSize)position * (NnSize)bSize.x + (NnSize)dstStart;
                    std::memcpy(dst, srcRow.data() + srcStart, (size_t)writeLen * sizeof(float));
                    writeOk = true;
                } else if (isKCache) {
                    // K: write into the FP32 residual window; unseal the owning
                    // group first on rollback, re-seal when the row completes
                    // the group. Slot 0.
                    const NnSize perSlotBytes = (NnSize)bSize.x;
                    const NnSize groupBytes = kvCacheKGroupBytes(bType, kvWidth);
                    const NnSize residualBytes = kvCacheKResidualBytes(kvWidth);
                    if (perSlotBytes > (NnSize)kvCacheKMetaBytes() + residualBytes) {
                        const NnUint nGroups = (NnUint)((perSlotBytes - (NnSize)kvCacheKMetaBytes() - residualBytes) / groupBytes);
                        NnByte *slotBase = buf;
                        std::uint32_t sealedThrough;
                        std::memcpy(&sealedThrough, slotBase, sizeof(sealedThrough));
                        NnByte *groupsBase = slotBase + kvCacheKMetaBytes();
                        float *residual = (float *)(groupsBase + (NnSize)nGroups * groupBytes);
                        const NnUint g = (NnUint)position / KV_QUANT_GROUP_SIZE;
                        assert((dstStart % KV_QUANT_GROUP_SIZE) == 0u);
                        assert((writeLen % KV_QUANT_GROUP_SIZE) == 0u);
                        if ((NnUint)position < sealedThrough) {
                            unsealKGroupKvToF32(bType, groupsBase + (NnSize)g * groupBytes, kvWidth, dstStart, writeLen, residual, kvWidth);
                            sealedThrough = (std::uint32_t)(g * KV_QUANT_GROUP_SIZE);
                            std::memcpy(slotBase, &sealedThrough, sizeof(sealedThrough));
                        }
                        std::memcpy(residual + (NnSize)((NnUint)position % KV_QUANT_GROUP_SIZE) * (NnSize)kvWidth + (NnSize)dstStart,
                            srcRow.data() + srcStart,
                            (size_t)writeLen * sizeof(float));
                        if ((position % KV_QUANT_GROUP_SIZE) == (KV_QUANT_GROUP_SIZE - 1u)) {
                            assert(g < nGroups);
                            NnByte *groupPtr = groupsBase + (NnSize)g * groupBytes;
                            if (bType == F_Q4_KV)
                                sealKGroupF32ToQ4Kv(residual, kvWidth, groupPtr, kvWidth, dstStart, writeLen);
                            else
                                sealKGroupF32ToQ2Kv(residual, kvWidth, groupPtr, kvWidth, dstStart, writeLen);
                            sealedThrough = (std::uint32_t)((g + 1u) * KV_QUANT_GROUP_SIZE);
                            std::memcpy(slotBase, &sealedThrough, sizeof(sealedThrough));
                        }
                        writeOk = true;
                    }
                } else {
                    // V: quantize the row into 32-channel blocks, slot 0 rows.
                    const NnSize rowBytes = getBytes(bType, kvWidth);
                    const NnSize blockBytes = (bType == F_Q4_KV) ? sizeof(NnBlockQ4Kv) : sizeof(NnBlockQ2Kv);
                    NnByte *rowPtr = buf + (NnSize)position * rowBytes + (NnSize)(dstStart / KV_QUANT_GROUP_SIZE) * blockBytes;
                    assert((dstStart % KV_QUANT_GROUP_SIZE) == 0u);
                    assert((writeLen % KV_QUANT_GROUP_SIZE) == 0u);
                    if (bType == F_Q4_KV)
                        quantizeF32ToQ4KvV(srcRow.data() + srcStart, (NnBlockQ4Kv *)rowPtr, writeLen, 1u, 0u);
                    else
                        quantizeF32ToQ2KvV(srcRow.data() + srcStart, (NnBlockQ2Kv *)rowPtr, writeLen, 1u, 0u);
                    writeOk = true;
                }
                if (!writeOk) return;
                written.insert(bufIdx);
                wroteAny = true;
                if (migrationVerboseLogEnabled()) {
                    std::printf("🧩 [kv-write] node=%u seg=%u layer=%u pos=%u %sBuf=%u bufX=%u srcRange=[%u,%u) dstRange=[%u,%u) partial=%u\n",
                        (unsigned)(nodeConfig ? nodeConfig->nodeIndex : 0u),
                        (unsigned)s,
                        (unsigned)layerIndex,
                        (unsigned)position,
                        tag,
                        (unsigned)bufIdx,
                        (unsigned)bSize.x,
                        (unsigned)srcStart,
                        (unsigned)(srcStart + writeLen),
                        (unsigned)dstStart,
                        (unsigned)(dstStart + writeLen),
                        partial ? 1u : 0u);
                    std::fflush(stdout);
                }
            };

            writeOne(cfg->keyCacheBufferIndex, kRow, writtenK, "k");
            writeOne(cfg->valueCacheBufferIndex, vRow, writtenV, "v");
        }
    }

    if (!wroteAny) {
        std::printf("⚠️  [kv-write] no target buffers written for layer=%u pos=%u (mapping check failed)\n",
            (unsigned)layerIndex,
            (unsigned)position);
        std::fflush(stdout);
    }
    return wroteAny;
}

// Shared worker for promoteShadowKvLayer / demotePrimaryKvToShadow: walks every
// segment that owns an OP_MULTIHEAD_ATT for `layerIndex`, derives the new K/V
// buffer geometries for `targetKvType` and asks the owning device to convert
// the buffer pair in place.
//
// Only the segments it reports back through `outTouchedSegments` need a pointer
// refresh, and the caller must refresh exactly those. Converting a whole
// executor used to mean NnExecutor::refreshPointers(), which refuses to run
// while the executor is alive. That is precisely the situation a real dropout
// creates: the failover hook fires from inside a forward (enableArmedSlice,
// before the activated redundant segment has run at all), so the global
// refresh threw "Cannot refresh pointers while executor is running" and took
// the pipeline down with the takeover. The converted buffers only belong to
// the layer's own redundant/shadow segments, which are silent on both paths --
// before promotion the gate has not opened yet, after demotion it has just
// closed -- so refreshing just those segments is both sufficient and free of
// concurrent access.
//
// onlyRedundant restricts the walk to buffers named "red_*". Takeover
// promotion and rollback demotion must never touch the main "k"/"v" chain: a
// stage that owns a layer has both a primary and a redundant cache for it, and
// both segments carry an OP_MULTIHEAD_ATT with the same layer index. Without
// the name filter a promotion would silently rewrite the primary cache of the
// layer the stage is still running.
static bool convertExecutorKvBuffers(
    NnNodeConfig *nodeConfig,
    std::vector<std::unique_ptr<NnDeviceSegment>> &segments,
    NnUint layerIndex,
    NnFloatType targetKvType,
    NnUint filledThrough,
    NnUint *outConvertUs,
    bool onlyRedundant = false,
    std::vector<NnUint> *outTouchedSegments = nullptr) {
    if (outConvertUs != nullptr) *outConvertUs = 0u;
    if (outTouchedSegments != nullptr) outTouchedSegments->clear();
    if (nodeConfig == nullptr || segments.empty()) return false;

    bool convertedAny = false;
    unsigned long long convertUsTotal = 0ull;
    // Collect the segments whose op configs this conversion rewrote. The caller
    // refreshes exactly these, which is what keeps a live takeover working.
    auto markTouched = [&](NnUint segmentIndex) {
        if (outTouchedSegments == nullptr) return;
        for (size_t i = 0; i < outTouchedSegments->size(); ++i)
            if ((*outTouchedSegments)[i] == segmentIndex) return;
        outTouchedSegments->push_back(segmentIndex);
    };

    for (NnUint s = 0; s < nodeConfig->nSegments; ++s) {
        if (s >= segments.size()) continue;
        NnDeviceSegment *baseSeg = segments[s].get();
        if (baseSeg == nullptr) continue;
        // Backend-neutral dispatch: any device-backed segment (CPU today, CUDA
        // / Vulkan later) exposes its device through getDevice(), so the
        // conversion below works for every backend that implements
        // NnDevice::convertKvBufferPair.
        NnDevice *segDevice = baseSeg->getDevice();
        if (segDevice == nullptr) continue;

        NnSegmentConfig *seg = &nodeConfig->segments[s];
        for (NnUint i = 0; i < seg->nOps; ++i) {
            const NnOpConfig &op = seg->ops[i];
            if (op.code != OP_MULTIHEAD_ATT || op.index != layerIndex) continue;
            const auto *cfg = (const NnMultiHeadAttOpConfig *)op.config;
            if (cfg == nullptr) continue;

            const NnUint kBuf = cfg->keyCacheBufferIndex;
            const NnUint vBuf = cfg->valueCacheBufferIndex;
            if (kBuf >= nodeConfig->nBuffers || vBuf >= nodeConfig->nBuffers) continue;
            if (onlyRedundant) {
                const char *kName = nodeConfig->buffers[kBuf].name;
                const char *vName = nodeConfig->buffers[vBuf].name;
                if (kName == nullptr || vName == nullptr) continue;
                if (std::strncmp(kName, "red_", 4) != 0 || std::strncmp(vName, "red_", 4) != 0) continue;
            }
            const NnSize3D &kOld = nodeConfig->buffers[kBuf].size;
            const NnSize3D &vOld = nodeConfig->buffers[vBuf].size;
            const NnFloatType srcKvType = kOld.floatType; // copy: conversion mutates the config
            if (srcKvType == targetKvType) continue; // already at target precision

            const NnUint kvWidth = (cfg->kvStride != 0u) ? cfg->kvStride : cfg->kvDim0;
            // The V cache stores seqLen * kvSlotCount token rows for both F32
            // and quantized layouts, so derive the slot count from the V
            // geometry and the op's seqLen (the K cache y means rows for F32
            // but slots for quantized caches).
            const NnUint kvSlotCount = (cfg->seqLen != 0u && ((NnSize)vOld.y % (NnSize)cfg->seqLen) == 0u)
                ? (NnUint)((NnSize)vOld.y / (NnSize)cfg->seqLen)
                : 1u;
            const NnUint seqLen = cfg->seqLen;
            if (seqLen == 0u || kvWidth == 0u) continue;
            NnSize3D newKSize;
            NnSize3D newVSize;
            if (targetKvType == F_32) {
                newKSize = size2D(F_32, seqLen * kvSlotCount, kvWidth);
                newVSize = size2D(F_32, seqLen * kvSlotCount, kvWidth);
            } else if (isKvQuantFloatType(targetKvType)) {
                newKSize = sizeKvCacheK(targetKvType, kvSlotCount, seqLen, kvWidth);
                newVSize = sizeKvCacheV(targetKvType, kvSlotCount, seqLen, kvWidth);
            } else {
                continue;
            }

            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = segDevice->convertKvBufferPair(kBuf, vBuf, newKSize, newVSize, kvWidth, kvSlotCount, filledThrough);
            const auto t1 = std::chrono::steady_clock::now();
            if (!ok) continue;
            convertUsTotal += (unsigned long long)std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
            convertedAny = true;
            // This segment's own bindings point at the replaced buffers.
            markTouched(s);

            // The KV shift ops still carry the per-slot stride of the previous
            // precision. A quantized K cache encodes its slot extent in bytes,
            // while a quantized V cache counts token rows and F_32 caches keep
            // the plain element stride, so the value has to be re-derived from
            // the new geometry. Backend refreshPointers() only re-derives the
            // quantized K case, so F_32 has to be set here.
            //
            // Both the shadow segment and the takeover segment write into this
            // same buffer pair (they share red_k/red_v), so every segment on
            // the node is rescanned, not just the one that owned the attention
            // op that triggered the conversion. Each segment that binds either
            // buffer is recorded, because its pointers now point at memory the
            // conversion replaced.
            const bool quantTarget = isKvQuantFloatType(targetKvType);
            for (NnUint ts = 0; ts < nodeConfig->nSegments; ++ts) {
                NnSegmentConfig *shiftSeg = &nodeConfig->segments[ts];
                for (NnUint j = 0; j < shiftSeg->nOps; ++j) {
                    const NnOpConfig &shiftOp = shiftSeg->ops[j];
                    const bool bindsPair =
                        (shiftOp.input.source == SRC_BUFFER &&
                            (shiftOp.input.pointerIndex == kBuf || shiftOp.input.pointerIndex == vBuf)) ||
                        (shiftOp.output.source == SRC_BUFFER &&
                            (shiftOp.output.pointerIndex == kBuf || shiftOp.output.pointerIndex == vBuf));
                    // An attention op reaches the pair through its config, not
                    // through a pointer config, so it needs the same treatment:
                    // the takeover segment reads red_k/red_v this way and would
                    // otherwise keep a binding to the replaced buffers.
                    bool attUsesPair = false;
                    if (shiftOp.code == OP_MULTIHEAD_ATT && shiftOp.config != nullptr) {
                        const auto *attCfg = (const NnMultiHeadAttOpConfig *)shiftOp.config;
                        attUsesPair = attCfg->keyCacheBufferIndex == kBuf || attCfg->valueCacheBufferIndex == vBuf;
                    }
                    if (bindsPair || attUsesPair) markTouched(ts);
                    if (shiftOp.code != OP_SHIFT || shiftOp.config == nullptr) continue;
                    if (shiftOp.output.source != SRC_BUFFER) continue;
                    if (shiftOp.output.pointerIndex != kBuf && shiftOp.output.pointerIndex != vBuf) continue;
                    auto *shiftCfg = (NnShiftOpCodeConfig *)shiftOp.config;
                    // An F32 single-slot cache keeps stride 0, which is the
                    // legacy "no slot dimension" encoding; do not disturb it.
                    if (shiftCfg->kvSlotStride == 0u && kvSlotCount <= 1u) continue;
                    const bool pointsToK = shiftOp.output.pointerIndex == kBuf;
                    const bool pointsToV = shiftOp.output.pointerIndex == vBuf;
                    const bool isK = pointsToK || (!pointsToV && shiftCfg->kvRole == (NnUint)KV_ROLE_K);
                    const bool isV = pointsToV || (!pointsToK && shiftCfg->kvRole == (NnUint)KV_ROLE_V);
                    if (isK)
                        shiftCfg->kvSlotStride = quantTarget ? (NnUint)newKSize.x : (seqLen * kvWidth);
                    else if (isV)
                        shiftCfg->kvSlotStride = quantTarget ? seqLen : (seqLen * kvWidth);
                }
            }

            std::printf("🔀 [kv-convert] node=%u seg=%u layer=%u %s -> %s kvWidth=%u slots=%u filled=%u us=%llu\n",
                (unsigned)nodeConfig->nodeIndex,
                (unsigned)s,
                (unsigned)layerIndex,
                floatTypeToString(srcKvType),
                floatTypeToString(targetKvType),
                (unsigned)kvWidth,
                (unsigned)kvSlotCount,
                (unsigned)filledThrough,
                (unsigned long long)std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
            std::fflush(stdout);
        }
    }

    if (outConvertUs != nullptr) *outConvertUs = (NnUint)convertUsTotal;
    return convertedAny;
}

bool NnExecutor::promoteShadowKvLayer(NnUint layerIndex, NnFloatType targetKvType, NnUint filledThrough, NnUint *outConvertUs) {
    // A caller that does not know the fill cursor must not hand the conversion
    // a zero window: that would promote the K/V layout but leave every token
    // behind. Fall back to the shadow bookkeeping, then to the execution cursor.
    if (filledThrough == 0u && netExecution != nullptr) {
        if ((size_t)layerIndex < shadowFilledThrough_.size())
            filledThrough = shadowFilledThrough_[(size_t)layerIndex];
        const NnUint cursor = netExecution->position + std::max<NnUint>(netExecution->batchSize, 1u);
        if (cursor > filledThrough) filledThrough = cursor;
    }
    NnUint convertUs = 0u;
    std::vector<NnUint> touched;
    const bool any = convertExecutorKvBuffers(nodeConfig, segments, layerIndex, targetKvType, filledThrough, &convertUs, true, &touched);
    if (any) {
        refreshTouchedSegmentPointers(touched);
        kvConvertUsTotal_ += (unsigned long long)convertUs;
        kvConvertCount_ += 1u;
    }
    if (outConvertUs != nullptr) *outConvertUs = convertUs;
    return any;
}

bool NnExecutor::demotePrimaryKvToShadow(NnUint layerIndex, NnFloatType shadowKvType) {
    if (nodeConfig == nullptr) return false;
    // The primary cache does not track its own fill cursor; prefer the shadow
    // fill bookkeeping for this layer and fall back to the execution cursor.
    NnUint filledThrough = 0u;
    if ((size_t)layerIndex < shadowFilledThrough_.size())
        filledThrough = shadowFilledThrough_[(size_t)layerIndex];
    if (netExecution != nullptr) {
        const NnUint cursor = netExecution->position + netExecution->batchSize;
        if (cursor > filledThrough)
            filledThrough = cursor;
    }
    NnUint convertUs = 0u;
    // onlyRedundant: a layer this stage still owns has a primary "k"/"v" pair
    // that must keep running at the primary precision. Only the "red_*" spare
    // is rolled back, so the same call is safe on every rollback / rejoin path.
    std::vector<NnUint> touched;
    const bool any = convertExecutorKvBuffers(nodeConfig, segments, layerIndex, shadowKvType, filledThrough, &convertUs, true, &touched);
    if (any) {
        refreshTouchedSegmentPointers(touched);
        kvConvertUsTotal_ += (unsigned long long)convertUs;
        kvConvertCount_ += 1u;
    }
    return any;
}

NnUint NnExecutor::getTotalTime(NnExecutorStepType type) {
    assert((NnUint)type < N_STEP_TYPES);
    return context.totalTime[type];
}
