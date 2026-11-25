#ifndef NN_QUANTS_H
#define NN_QUANTS_H

#include <cstdint>
#include <cstring>
#if defined(__ARM_NEON)
    #include <arm_neon.h>
#elif defined(__AVX2__) || defined(__F16C__)
    #include <immintrin.h>
#endif

typedef std::uint8_t NnByte;
typedef std::uint32_t NnUint;
typedef std::size_t NnSize;
typedef std::uint16_t NnFp16;

float convertF16toF32Impl(const NnFp16 value);
NnFp16 convertF32ToF16Impl(const float x);

#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
    inline float convertF16ToF32Neon(const NnFp16 value) {
        __fp16 fp;
        std::memcpy(&fp, &value, sizeof(fp));
        return (float)fp;
    }

    inline NnFp16 convertF32ToF16Neon(const float x) {
        __fp16 h = x;
        return *(NnFp16 *)&h;
    }

    #define CONVERT_F16_TO_F32(value) convertF16ToF32Neon(value)
    #define CONVERT_F32_TO_F16(value) convertF32ToF16Neon(value)
#elif defined(__F16C__)
    #define CONVERT_F32_TO_F16(v) _cvtss_sh((v), _MM_FROUND_TO_NEAREST_INT)
#endif

#if !defined(CONVERT_F16_TO_F32)
    extern float f16ToF32Lookup[65536];

    inline static float convertF16ToF32Lookup(const NnFp16 value) {
        return f16ToF32Lookup[value];
    }

    #define CONVERT_F16_TO_F32_LOOKUP
    #define CONVERT_F16_TO_F32(value) convertF16ToF32Lookup(value)
#endif

#if !defined(CONVERT_F32_TO_F16)
    #define CONVERT_F32_TO_F16(value) convertF32ToF16Impl(value)
#endif

#define Q40_BLOCK_SIZE 32
#define Q80_BLOCK_SIZE 32

// KIVI-style KV cache quantization: asymmetric per-group (V) / per-channel
// (K) quantization over KV_QUANT_GROUP_SIZE elements with fp16 scale/min.
#define KV_QUANT_GROUP_SIZE 32u

enum NnFloatType {
    F_UNK = -1,
    F_32 = 0,
    F_16 = 1,
    F_Q40 = 2,
    F_Q80 = 3,
    F_Q4_KV = 4,
    F_Q2_KV = 5,
};

typedef struct {
    std::uint16_t d;
    std::uint8_t qs[Q40_BLOCK_SIZE / 2];
} NnBlockQ40;

typedef struct {
    std::uint16_t d;
    std::int8_t qs[Q80_BLOCK_SIZE];
} NnBlockQ80;

// Q4_KV block: 32 elements, fp16 scale (d) + fp16 min (m), 4-bit codes.
// Even indices occupy the low nibble, odd indices the high nibble.
typedef struct {
    std::uint16_t d;
    std::uint16_t m;
    std::uint8_t qs[KV_QUANT_GROUP_SIZE / 2];
} NnBlockQ4Kv;
static_assert(sizeof(NnBlockQ4Kv) == 20, "NnBlockQ4Kv must be 20 bytes");

// Q2_KV block: 32 elements, fp16 scale (d) + fp16 min (m), 2-bit codes.
// Byte j holds codes for indices 4j..4j+3 at bit offsets 0/2/4/6.
typedef struct {
    std::uint16_t d;
    std::uint16_t m;
    std::uint8_t qs[KV_QUANT_GROUP_SIZE / 4];
} NnBlockQ2Kv;
static_assert(sizeof(NnBlockQ2Kv) == 12, "NnBlockQ2Kv must be 12 bytes");

void initQuants();
void quantizeF32toQ80(const float *input, NnBlockQ80 *output, const NnUint k, const NnUint nThreads, const NnUint threadIndex);
void dequantizeQ80toF32(const NnBlockQ80 *input, float* output, const NnUint k, const NnUint nThreads, const NnUint threadIndex);
void quantizeF32toQ40(const float *x, NnBlockQ40 *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex);
void dequantizeQ40toF32(const NnBlockQ40 *x, float *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex);

// Scalar fp16 <-> fp32 converters (bit-exact with convertF32ToF16Impl /
// convertF16toF32Impl, shared with the SIMD paths via the CONVERT macros).
inline static std::uint16_t nnFloatToHalf(float v) {
    return (std::uint16_t)CONVERT_F32_TO_F16(v);
}

inline static float nnHalfToFloat(std::uint16_t h) {
    return CONVERT_F16_TO_F32((NnFp16)h);
}

// ======================================================================================
// KIVI-style V quantization (per-token, groups of 32 along headDim)
// ======================================================================================

void quantizeF32ToQ4KvV(const float *x, NnBlockQ4Kv *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex);
void dequantizeQ4KvVToF32(const NnBlockQ4Kv *x, float *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex);
void quantizeF32ToQ2KvV(const float *x, NnBlockQ2Kv *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex);
void dequantizeQ2KvVToF32(const NnBlockQ2Kv *x, float *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex);

// Direct Q2 -> Q4 block conversion (32 floats of scratch per block, on stack).
void convertQ2KvVToQ4KvV(const NnBlockQ2Kv *input, NnBlockQ4Kv *output, NnUint n);

// ======================================================================================
// KIVI-style K quantization (per-channel, groups of 32 tokens, SoA layout)
// ======================================================================================
//
// One K group covers KV_QUANT_GROUP_SIZE tokens x groupWidth channels in a
// structure-of-arrays layout:
//   offset 0:                std::uint16_t d[groupWidth]
//   offset groupWidth * 2:   std::uint16_t m[groupWidth]
//   offset groupWidth * 4:   std::uint32_t qs[wordsPerGroup * groupWidth]
// where wordsPerGroup is 4 for Q4 and 2 for Q2. Token t (0..31) lives in word
// w = t / 8 (Q4) or w = t / 16 (Q2) at bit offset (t % 8) * 4 / (t % 16) * 2,
// within word qs[w * groupWidth + channel].

NnSize kvCacheKGroupBytes(NnFloatType kvType, NnUint rowWidth);
NnSize kvCacheKResidualBytes(NnUint rowWidth);
NnSize kvCacheKMetaBytes();
NnSize kvCacheKSlotBytes(NnFloatType kvType, NnUint seqLen, NnUint rowWidth);

// Seal one group of 32 tokens from a FP32 residual buffer (rows = tokens with
// residualRowStride floats per row) into the quantized SoA group layout, for
// channels [colStart, colStart + nCols) of the group. The residual must be
// zeroed (or otherwise valid) for all 32 token rows.
void sealKGroupF32ToQ4Kv(const float *residual, NnUint residualRowStride, NnByte *groupPtr, NnUint groupWidth, NnUint colStart, NnUint nCols);
void sealKGroupF32ToQ2Kv(const float *residual, NnUint residualRowStride, NnByte *groupPtr, NnUint groupWidth, NnUint colStart, NnUint nCols);

// Unseal one quantized K group back into a FP32 residual buffer (channels
// [colStart, colStart + nCols), all 32 tokens).
void unsealKGroupKvToF32(NnFloatType kvType, const NnByte *groupPtr, NnUint groupWidth, NnUint colStart, NnUint nCols, float *residual, NnUint residualRowStride);

// Dequantize a single token row (tInGroup in 0..31) of one K group for channels
// [colStart, colStart + nCols) into output[0..nCols).
void dequantizeKRowFromGroup(NnFloatType kvType, const NnByte *groupPtr, NnUint groupWidth, NnUint colStart, NnUint nCols, NnUint tInGroup, float *output);

// Direct Q2 -> Q4 conversion of one K group for channels [0, nCols). Uses a
// 32-float stack scratch per channel; never allocates a full FP32 tensor.
void convertKGroupQ2ToQ4(const NnByte *srcGroupQ2, NnUint srcWidth, NnByte *dstGroupQ4, NnUint dstWidth, NnUint nCols);

// Expand one quantized K group into FP32 rows (dstF32Rows[t * dstRowStride + c])
// for tokens [0, maxTokensInGroup) and channels [0, nCols).
void convertKGroupKvToF32(NnFloatType srcType, const NnByte *srcGroup, NnUint srcWidth, float *dstF32Rows, NnUint dstRowStride, NnUint nCols, NnUint maxTokensInGroup);

const char *floatTypeToString(NnFloatType type);

#define SPLIT_THREADS(varStart, varEnd, rangeLen, nThreads, threadIndex) \
    const NnUint rangeSlice = rangeLen / nThreads; \
    const NnUint rangeRest = rangeLen % nThreads; \
    const NnUint varStart = threadIndex * rangeSlice + (threadIndex < rangeRest ? threadIndex : rangeRest); \
    const NnUint varEnd = varStart + rangeSlice + (threadIndex < rangeRest ? 1 : 0);

#endif