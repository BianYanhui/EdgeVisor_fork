#include "nn-quants.hpp"
#include <cassert>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <string>

#if defined(CONVERT_F16_TO_F32_LOOKUP)
float f16ToF32Lookup[65536];
#endif

void initQuants() {
#if defined(CONVERT_F16_TO_F32_LOOKUP)
    for (NnUint i = 0; i < 65536; i++)
        f16ToF32Lookup[i] = convertF16toF32Impl((NnFp16)i);
#endif
}

float convertF16toF32Impl(const NnFp16 value) {
    union Fl32 {
        uint32_t u;
        float f;
    };
    const Fl32 magic = { (254U - 15U) << 23 };
    const Fl32 infNan = { (127U + 16U) << 23 };
    Fl32 result;
    result.u = (value & 0x7FFFU) << 13;
    result.f *= magic.f;
    if (result.f >= infNan.f)
        result.u |= 255U << 23;
    result.u |= (value & 0x8000U) << 16;
    return result.f;
}

NnFp16 convertF32ToF16Impl(const float x) {
    int i = *(int *)&x;
    int s = (i >> 16) & 0x00008000;
    int e = ((i >> 23) & 0x000000ff) - (127 - 15);
    int m = i & 0x007fffff;
    if (e <= 0) {
        if (e < -10) {
            return s;
        }
        m = m | 0x00800000;
        int t = 14 - e;
        int a = (1 << (t - 1)) - 1;
        int b = (m >> t) & 1;
        m = (m + a + b) >> t;
        return s | m;
    }
    if (e == 0xff - (127 - 15)) {
        if (m == 0) {
            return s | 0x7c00;
        }
        m >>= 13;
        return s | 0x7c00 | m | (m == 0);
    }
    m = m + 0x00000fff + ((m >> 13) & 1);
    if (m & 0x00800000) {
        m =  0;
        e += 1;
    }
    assert(e <= 30);
    return s | (e << 10) | (m >> 13);
}

void quantizeF32toQ80(const float *input, NnBlockQ80 *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    assert(n % Q80_BLOCK_SIZE == 0);
    const NnUint nBlocks = n / Q80_BLOCK_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

#if defined(__ARM_NEON)
    for (NnUint i = start; i < end; i++) {
        const float *x = &input[i * Q80_BLOCK_SIZE];
        NnBlockQ80 *y = &output[i];

        float32x4_t amaxVec = vdupq_n_f32(0.0f);
        for (NnUint j = 0; j < Q80_BLOCK_SIZE; j += 4) {
            const float32x4_t vec = vld1q_f32(&x[j]);
            const float32x4_t abs_vec = vabsq_f32(vec);
            amaxVec = vmaxq_f32(amaxVec, abs_vec);
        }

        float amax = vmaxvq_f32(amaxVec);

        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        
        y->d = CONVERT_F32_TO_F16(d);

        const float32x4_t vid_vec = vdupq_n_f32(id);

        for (NnUint j = 0; j < Q80_BLOCK_SIZE; j += 4) {
            float32x4_t vec = vld1q_f32(&x[j]);
            vec = vmulq_f32(vec, vid_vec);

            const uint32x4_t sign_mask = vcgeq_f32(vec, vdupq_n_f32(0.0f));
            const float32x4_t half = vbslq_f32(sign_mask, vdupq_n_f32(0.5f), vdupq_n_f32(-0.5f));
            vec = vaddq_f32(vec, half);
            
            const int32x4_t vec_i32 = vcvtq_s32_f32(vec);
            const int16x4_t vec_i16 = vqmovn_s32(vec_i32);
            const int8x8_t vec_i8 = vqmovn_s16(vcombine_s16(vec_i16, vec_i16));

            vst1_lane_s32((int32_t *)(y->qs + j), vreinterpret_s32_s8(vec_i8), 0);
        }
    }
#elif defined(__AVX2__)
    for (NnUint i = start; i < end; ++i) {
        const float *x = input + i * Q80_BLOCK_SIZE;
        NnBlockQ80 *y = output + i;

        __m256 max_abs = _mm256_setzero_ps();
        for (int j = 0; j < Q80_BLOCK_SIZE; j += 8) {
            __m256 vec = _mm256_loadu_ps(x + j);
            __m256 abs_vec = _mm256_and_ps(vec, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
            max_abs = _mm256_max_ps(max_abs, abs_vec);
        }
        __m128 max_hi = _mm256_extractf128_ps(max_abs, 1);
        __m128 max_lo = _mm256_castps256_ps128(max_abs);
        __m128 max_128 = _mm_max_ps(max_hi, max_lo);
        max_128 = _mm_max_ps(max_128, _mm_movehl_ps(max_128, max_128));
        max_128 = _mm_max_ss(max_128, _mm_shuffle_ps(max_128, max_128, _MM_SHUFFLE(1, 1, 1, 1)));
        float amax = _mm_cvtss_f32(max_128);

        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        y->d = CONVERT_F32_TO_F16(d);

        const __m256 id_vec = _mm256_set1_ps(id);
        const __m128i shuffle_mask = _mm_set_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, 12, 8, 4, 0
        );

        for (int j = 0; j < Q80_BLOCK_SIZE; j += 8) {
            __m256 vec = _mm256_loadu_ps(x + j);
            __m256 scaled = _mm256_mul_ps(vec, id_vec);
            __m256 rounded = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256i integers = _mm256_cvtps_epi32(rounded);

            __m128i low = _mm256_extracti128_si256(integers, 0);
            __m128i high = _mm256_extracti128_si256(integers, 1);

            __m128i low_bytes = _mm_shuffle_epi8(low, shuffle_mask);
            __m128i high_bytes = _mm_shuffle_epi8(high, shuffle_mask);

            uint32_t low_part = _mm_extract_epi32(low_bytes, 0);
            uint32_t high_part = _mm_extract_epi32(high_bytes, 0);
            uint64_t packed = (static_cast<uint64_t>(high_part) << 32) | low_part;
            std::memcpy(y->qs + j, &packed, sizeof(packed));
        }
    }
#else
    for (NnUint i = start; i < end; i++) {
        const float *x = &input[i * Q80_BLOCK_SIZE];
        NnBlockQ80 *y = &output[i];

        float amax = 0.0f;
        for (NnUint j = 0; j < Q80_BLOCK_SIZE; j++) {
            const float v = fabsf(x[j]);
            amax = amax > v ? amax : v;
        }

        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f / d : 0.0f;
        y->d = CONVERT_F32_TO_F16(d);
        for (NnUint j = 0; j < Q80_BLOCK_SIZE; ++j) {
            y->qs[j] = roundf(x[j] * id);
        }
    }
#endif
}

void dequantizeQ80toF32(const NnBlockQ80 *input, float* output, const NnUint k, const NnUint nThreads, const NnUint threadIndex) {
    assert(k % Q80_BLOCK_SIZE == 0);
    const int nBlocks = k / Q80_BLOCK_SIZE;
    const int blocksPerThread = nBlocks / nThreads;
    const int sk = blocksPerThread * Q80_BLOCK_SIZE;
    const int currentThreadBlocks = blocksPerThread + (threadIndex == nThreads - 1 ? nBlocks % nThreads : 0);

    const NnBlockQ80 *x = &input[blocksPerThread * threadIndex];
    float* y = &output[sk * threadIndex];

    for (int i = 0; i < currentThreadBlocks; i++) {
        const float d = CONVERT_F16_TO_F32(x[i].d);
        for (int j = 0; j < Q80_BLOCK_SIZE; j++) {
            y[i * Q80_BLOCK_SIZE + j] = x[i].qs[j] * d;
        }
    }
}

void quantizeF32toQ40(const float *x, NnBlockQ40 *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    assert(n % Q40_BLOCK_SIZE == 0);
    const NnUint nBlocks = n / Q40_BLOCK_SIZE;
    const NnUint halfSize = Q40_BLOCK_SIZE / 2;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

    for (NnUint i = start; i < end; i++) {
        float amax = 0.0f;
        float max = 0.0f;
        for (NnUint j = 0; j < Q40_BLOCK_SIZE; j++) {
            float v = x[i * Q40_BLOCK_SIZE + j];
            if (amax < fabsf(v)) {
                amax = fabsf(v);
                max = v;
            }
        }

        const float d = max / -8.0f;
        const float id = d ? 1.0f / d : 0.0f;

        NnBlockQ40 *o = &output[i];
        o->d = CONVERT_F32_TO_F16(d);
        for (NnUint j = 0; j < halfSize; j++) {
            const float x0 = x[i * Q40_BLOCK_SIZE + j] * id;
            const float x1 = x[i * Q40_BLOCK_SIZE + halfSize + j] * id;
    
            uint8_t xi0 = (int8_t)(x0 + 8.5f);
            uint8_t xi1 = (int8_t)(x1 + 8.5f);
            if (xi0 > 15) xi0 = 15;
            if (xi1 > 15) xi1 = 15;

            o->qs[j] = xi0 | (xi1 << 4);
        }
    }
}

void dequantizeQ40toF32(const NnBlockQ40 *x, float *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    assert(n % Q40_BLOCK_SIZE == 0);
    const NnUint nBlocks = n / Q40_BLOCK_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

    for (NnUint i = start; i < end; i++) {
        const NnBlockQ40 *b = &x[i];
        const float d = CONVERT_F16_TO_F32(b->d);

        for (int j = 0; j < Q40_BLOCK_SIZE / 2; ++j) {
            const int x0 = (b->qs[j] & 0x0F) - 8;
            const int x1 = (b->qs[j] >> 4) - 8;

            output[i * Q40_BLOCK_SIZE + j] = x0 * d;
            output[i * Q40_BLOCK_SIZE + j + Q40_BLOCK_SIZE / 2] = x1 * d;
        }
    }
}

// ======================================================================================
// KIVI-style KV quantization helpers
// ======================================================================================

namespace {

const float KV_Q4_QMAX = 15.0f;
const float KV_Q2_QMAX = 3.0f;

NnUint kvBitsForType(NnFloatType kvType) {
    return kvType == F_Q4_KV ? 4u : 2u;
}

// Asymmetric min/max quantization of one 32-element group. Produces fp16
// scale/min plus 32 clamped integer codes (0..qmax). Degenerate groups
// (range < 1e-8 or non-positive fp16 scale) keep a zero scale and zero codes,
// so dequantization falls back to the stored min.
void quantizeKvCodes(const float *x, const NnUint bits, std::uint16_t *dOut, std::uint16_t *mOut, std::uint8_t *codes) {
    const float qmax = bits == 4 ? KV_Q4_QMAX : KV_Q2_QMAX;
    float vmin = x[0];
    float vmax = x[0];
    for (NnUint j = 1; j < KV_QUANT_GROUP_SIZE; j++) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    *dOut = 0;
    *mOut = 0;
    for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE; j++)
        codes[j] = 0;

    if (vmax - vmin < 1e-8f) {
        *mOut = nnFloatToHalf(vmin);
        return;
    }

    *mOut = nnFloatToHalf(vmin);
    const float mVal = nnHalfToFloat(*mOut);
    *dOut = nnFloatToHalf((vmax - mVal) / qmax);
    const float scale = nnHalfToFloat(*dOut);
    if (scale <= 0.0f)
        return; // degenerate scale: keep all codes at zero

    for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE; j++) {
        float q = roundf((x[j] - mVal) / scale);
        if (q < 0.0f) q = 0.0f;
        if (q > qmax) q = qmax;
        codes[j] = (std::uint8_t)q;
    }
}

// V block packing: even indices in the low nibble, odd indices in the high
// nibble (Q4); four 2-bit codes per byte at bit offsets 0/2/4/6 (Q2).
void packKvBlockCodes(const NnUint bits, const std::uint8_t *codes, std::uint8_t *qs) {
    if (bits == 4) {
        for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE / 2; j++)
            qs[j] = (std::uint8_t)((codes[2 * j] & 0xF) | ((codes[2 * j + 1] & 0xF) << 4));
    } else {
        for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE / 4; j++)
            qs[j] = (std::uint8_t)((codes[4 * j] & 0x3) | ((codes[4 * j + 1] & 0x3) << 2) |
                                   ((codes[4 * j + 2] & 0x3) << 4) | ((codes[4 * j + 3] & 0x3) << 6));
    }
}

void unpackKvBlockCodes(const NnUint bits, const std::uint8_t *qs, std::uint8_t *codes) {
    if (bits == 4) {
        for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE / 2; j++) {
            codes[2 * j] = qs[j] & 0xF;
            codes[2 * j + 1] = (qs[j] >> 4) & 0xF;
        }
    } else {
        for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE / 4; j++) {
            codes[4 * j] = qs[j] & 0x3;
            codes[4 * j + 1] = (qs[j] >> 2) & 0x3;
            codes[4 * j + 2] = (qs[j] >> 4) & 0x3;
            codes[4 * j + 3] = (qs[j] >> 6) & 0x3;
        }
    }
}

void dequantizeKvCodes(const std::uint16_t d, const std::uint16_t m, const std::uint8_t *codes, float *x) {
    const float dVal = nnHalfToFloat(d);
    const float mVal = nnHalfToFloat(m);
    for (NnUint j = 0; j < KV_QUANT_GROUP_SIZE; j++)
        x[j] = mVal + (float)codes[j] * dVal;
}

// K group SoA accessors (memcpy-based to stay alignment/aliasing safe).
std::uint16_t kvGroupGetU16(const NnByte *groupPtr, const NnSize byteOffset) {
    std::uint16_t v;
    std::memcpy(&v, groupPtr + byteOffset, sizeof(v));
    return v;
}

void kvGroupSetU16(NnByte *groupPtr, const NnSize byteOffset, const std::uint16_t v) {
    std::memcpy(groupPtr + byteOffset, &v, sizeof(v));
}

std::uint32_t kvGroupGetU32(const NnByte *groupPtr, const NnSize byteOffset) {
    std::uint32_t v;
    std::memcpy(&v, groupPtr + byteOffset, sizeof(v));
    return v;
}

void kvGroupSetU32(NnByte *groupPtr, const NnSize byteOffset, const std::uint32_t v) {
    std::memcpy(groupPtr + byteOffset, &v, sizeof(v));
}

std::uint8_t kvGroupGetTokenCode(NnFloatType kvType, const NnByte *groupPtr, const NnUint groupWidth, const NnUint channel, const NnUint token) {
    const NnUint bits = kvBitsForType(kvType);
    const NnUint w = bits == 4 ? token / 8u : token / 16u;
    const NnUint shift = bits == 4 ? (token % 8u) * 4u : (token % 16u) * 2u;
    const NnSize offset = (NnSize)groupWidth * 4u + ((NnSize)w * groupWidth + channel) * 4u;
    const std::uint32_t word = kvGroupGetU32(groupPtr, offset);
    return (std::uint8_t)((word >> shift) & (bits == 4 ? 0xFu : 0x3u));
}

void kvGroupSetTokenCode(NnFloatType kvType, NnByte *groupPtr, const NnUint groupWidth, const NnUint channel, const NnUint token, const std::uint8_t code) {
    const NnUint bits = kvBitsForType(kvType);
    const NnUint w = bits == 4 ? token / 8u : token / 16u;
    const NnUint shift = bits == 4 ? (token % 8u) * 4u : (token % 16u) * 2u;
    const std::uint32_t mask = bits == 4 ? 0xFu : 0x3u;
    const NnSize offset = (NnSize)groupWidth * 4u + ((NnSize)w * groupWidth + channel) * 4u;
    std::uint32_t word = kvGroupGetU32(groupPtr, offset);
    word = (word & ~(mask << shift)) | (((std::uint32_t)code & mask) << shift);
    kvGroupSetU32(groupPtr, offset, word);
}

void sealKGroupF32(NnFloatType kvType, const float *residual, const NnUint residualRowStride, NnByte *groupPtr, const NnUint groupWidth, const NnUint colStart, const NnUint nCols) {
    const NnUint bits = kvBitsForType(kvType);
    for (NnUint c = 0; c < nCols; c++) {
        float group[KV_QUANT_GROUP_SIZE];
        for (NnUint t = 0; t < KV_QUANT_GROUP_SIZE; t++)
            group[t] = residual[t * residualRowStride + c];

        std::uint16_t d;
        std::uint16_t m;
        std::uint8_t codes[KV_QUANT_GROUP_SIZE];
        quantizeKvCodes(group, bits, &d, &m, codes);

        const NnUint channel = colStart + c;
        kvGroupSetU16(groupPtr, (NnSize)channel * 2u, d);
        kvGroupSetU16(groupPtr, (NnSize)groupWidth * 2u + (NnSize)channel * 2u, m);
        for (NnUint t = 0; t < KV_QUANT_GROUP_SIZE; t++)
            kvGroupSetTokenCode(kvType, groupPtr, groupWidth, channel, t, codes[t]);
    }
}

} // namespace

void quantizeF32ToQ4KvV(const float *x, NnBlockQ4Kv *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    assert(n % KV_QUANT_GROUP_SIZE == 0);
    const NnUint nBlocks = n / KV_QUANT_GROUP_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

    for (NnUint i = start; i < end; i++) {
        NnBlockQ4Kv *o = &output[i];
        std::uint8_t codes[KV_QUANT_GROUP_SIZE];
        quantizeKvCodes(&x[i * KV_QUANT_GROUP_SIZE], 4, &o->d, &o->m, codes);
        packKvBlockCodes(4, codes, o->qs);
    }
}

void dequantizeQ4KvVToF32(const NnBlockQ4Kv *x, float *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    assert(n % KV_QUANT_GROUP_SIZE == 0);
    const NnUint nBlocks = n / KV_QUANT_GROUP_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

    for (NnUint i = start; i < end; i++) {
        const NnBlockQ4Kv *b = &x[i];
        std::uint8_t codes[KV_QUANT_GROUP_SIZE];
        unpackKvBlockCodes(4, b->qs, codes);
        dequantizeKvCodes(b->d, b->m, codes, &output[i * KV_QUANT_GROUP_SIZE]);
    }
}

void quantizeF32ToQ2KvV(const float *x, NnBlockQ2Kv *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    assert(n % KV_QUANT_GROUP_SIZE == 0);
    const NnUint nBlocks = n / KV_QUANT_GROUP_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

    for (NnUint i = start; i < end; i++) {
        NnBlockQ2Kv *o = &output[i];
        std::uint8_t codes[KV_QUANT_GROUP_SIZE];
        quantizeKvCodes(&x[i * KV_QUANT_GROUP_SIZE], 2, &o->d, &o->m, codes);
        packKvBlockCodes(2, codes, o->qs);
    }
}

void dequantizeQ2KvVToF32(const NnBlockQ2Kv *x, float *output, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    assert(n % KV_QUANT_GROUP_SIZE == 0);
    const NnUint nBlocks = n / KV_QUANT_GROUP_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

    for (NnUint i = start; i < end; i++) {
        const NnBlockQ2Kv *b = &x[i];
        std::uint8_t codes[KV_QUANT_GROUP_SIZE];
        unpackKvBlockCodes(2, b->qs, codes);
        dequantizeKvCodes(b->d, b->m, codes, &output[i * KV_QUANT_GROUP_SIZE]);
    }
}

void convertQ2KvVToQ4KvV(const NnBlockQ2Kv *input, NnBlockQ4Kv *output, NnUint n) {
    assert(n % KV_QUANT_GROUP_SIZE == 0);
    const NnUint nBlocks = n / KV_QUANT_GROUP_SIZE;

    for (NnUint i = 0; i < nBlocks; i++) {
        const NnBlockQ2Kv *src = &input[i];
        NnBlockQ4Kv *dst = &output[i];

        std::uint8_t codes[KV_QUANT_GROUP_SIZE];
        unpackKvBlockCodes(2, src->qs, codes);

        float group[KV_QUANT_GROUP_SIZE];
        dequantizeKvCodes(src->d, src->m, codes, group);

        std::uint8_t codesQ4[KV_QUANT_GROUP_SIZE];
        quantizeKvCodes(group, 4, &dst->d, &dst->m, codesQ4);
        packKvBlockCodes(4, codesQ4, dst->qs);
    }
}

NnSize kvCacheKGroupBytes(NnFloatType kvType, NnUint rowWidth) {
    if (kvType == F_Q4_KV)
        return (NnSize)rowWidth * 20u;
    if (kvType == F_Q2_KV)
        return (NnSize)rowWidth * 12u;
    throw std::invalid_argument("Unsupported K group float type: " + std::to_string(kvType));
}

NnSize kvCacheKResidualBytes(NnUint rowWidth) {
    return 32u * rowWidth * sizeof(float);
}

NnSize kvCacheKMetaBytes() {
    return 64u;
}

NnSize kvCacheKSlotBytes(NnFloatType kvType, NnUint seqLen, NnUint rowWidth) {
    if (kvType == F_32)
        return (NnSize)seqLen * rowWidth * sizeof(float);
    const NnUint nGroups = (seqLen + KV_QUANT_GROUP_SIZE - 1u) / KV_QUANT_GROUP_SIZE;
    return (NnSize)nGroups * kvCacheKGroupBytes(kvType, rowWidth);
}

void sealKGroupF32ToQ4Kv(const float *residual, NnUint residualRowStride, NnByte *groupPtr, NnUint groupWidth, NnUint colStart, NnUint nCols) {
    sealKGroupF32(F_Q4_KV, residual, residualRowStride, groupPtr, groupWidth, colStart, nCols);
}

void sealKGroupF32ToQ2Kv(const float *residual, NnUint residualRowStride, NnByte *groupPtr, NnUint groupWidth, NnUint colStart, NnUint nCols) {
    sealKGroupF32(F_Q2_KV, residual, residualRowStride, groupPtr, groupWidth, colStart, nCols);
}

void unsealKGroupKvToF32(NnFloatType kvType, const NnByte *groupPtr, NnUint groupWidth, NnUint colStart, NnUint nCols, float *residual, NnUint residualRowStride) {
    for (NnUint c = 0; c < nCols; c++) {
        const NnUint channel = colStart + c;
        const std::uint16_t d = kvGroupGetU16(groupPtr, (NnSize)channel * 2u);
        const std::uint16_t m = kvGroupGetU16(groupPtr, (NnSize)groupWidth * 2u + (NnSize)channel * 2u);
        const float dVal = nnHalfToFloat(d);
        const float mVal = nnHalfToFloat(m);
        for (NnUint t = 0; t < KV_QUANT_GROUP_SIZE; t++) {
            const std::uint8_t code = kvGroupGetTokenCode(kvType, groupPtr, groupWidth, channel, t);
            residual[t * residualRowStride + c] = mVal + (float)code * dVal;
        }
    }
}

void dequantizeKRowFromGroup(NnFloatType kvType, const NnByte *groupPtr, NnUint groupWidth, NnUint colStart, NnUint nCols, NnUint tInGroup, float *output) {
    for (NnUint c = 0; c < nCols; c++) {
        const NnUint channel = colStart + c;
        const std::uint16_t d = kvGroupGetU16(groupPtr, (NnSize)channel * 2u);
        const std::uint16_t m = kvGroupGetU16(groupPtr, (NnSize)groupWidth * 2u + (NnSize)channel * 2u);
        const float dVal = nnHalfToFloat(d);
        const float mVal = nnHalfToFloat(m);
        const std::uint8_t code = kvGroupGetTokenCode(kvType, groupPtr, groupWidth, channel, tInGroup);
        output[c] = mVal + (float)code * dVal;
    }
}

void convertKGroupQ2ToQ4(const NnByte *srcGroupQ2, NnUint srcWidth, NnByte *dstGroupQ4, NnUint dstWidth, NnUint nCols) {
    for (NnUint c = 0; c < nCols; c++) {
        const std::uint16_t d = kvGroupGetU16(srcGroupQ2, (NnSize)c * 2u);
        const std::uint16_t m = kvGroupGetU16(srcGroupQ2, (NnSize)srcWidth * 2u + (NnSize)c * 2u);
        const float dVal = nnHalfToFloat(d);
        const float mVal = nnHalfToFloat(m);

        float group[KV_QUANT_GROUP_SIZE];
        for (NnUint t = 0; t < KV_QUANT_GROUP_SIZE; t++) {
            const std::uint8_t code = kvGroupGetTokenCode(F_Q2_KV, srcGroupQ2, srcWidth, c, t);
            group[t] = mVal + (float)code * dVal;
        }

        std::uint16_t dOut;
        std::uint16_t mOut;
        std::uint8_t codes[KV_QUANT_GROUP_SIZE];
        quantizeKvCodes(group, 4, &dOut, &mOut, codes);

        kvGroupSetU16(dstGroupQ4, (NnSize)c * 2u, dOut);
        kvGroupSetU16(dstGroupQ4, (NnSize)dstWidth * 2u + (NnSize)c * 2u, mOut);
        for (NnUint t = 0; t < KV_QUANT_GROUP_SIZE; t++)
            kvGroupSetTokenCode(F_Q4_KV, dstGroupQ4, dstWidth, c, t, codes[t]);
    }
}

void convertKGroupKvToF32(NnFloatType srcType, const NnByte *srcGroup, NnUint srcWidth, float *dstF32Rows, NnUint dstRowStride, NnUint nCols, NnUint maxTokensInGroup) {
    const NnUint nTokens = maxTokensInGroup < KV_QUANT_GROUP_SIZE ? maxTokensInGroup : KV_QUANT_GROUP_SIZE;
    for (NnUint c = 0; c < nCols; c++) {
        const std::uint16_t d = kvGroupGetU16(srcGroup, (NnSize)c * 2u);
        const std::uint16_t m = kvGroupGetU16(srcGroup, (NnSize)srcWidth * 2u + (NnSize)c * 2u);
        const float dVal = nnHalfToFloat(d);
        const float mVal = nnHalfToFloat(m);
        for (NnUint t = 0; t < nTokens; t++) {
            const std::uint8_t code = kvGroupGetTokenCode(srcType, srcGroup, srcWidth, c, t);
            dstF32Rows[t * dstRowStride + c] = mVal + (float)code * dVal;
        }
    }
}

const char *floatTypeToString(NnFloatType type) {
    if (type == F_UNK) return "F_UNK";
    if (type == F_32) return "F_32";
    if (type == F_16) return "F_16";
    if (type == F_Q40) return "F_Q40";
    if (type == F_Q80) return "F_Q80";
    if (type == F_Q4_KV) return "F_Q4_KV";
    if (type == F_Q2_KV) return "F_Q2_KV";
    throw std::invalid_argument("Unknown float type");
}
