#include "nn-cuda.hpp"
#include "nn-cpu.hpp"
#include "nn-quants.hpp"
#include "plan-command.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void usage(const char *prog) {
    std::fprintf(stderr, "Usage: %s [--gpu-index <index>]\n", prog);
}

static std::vector<NnByte> pattern(NnSize nBytes, NnUint seed) {
    std::vector<NnByte> out(nBytes);
    for (NnSize i = 0; i < nBytes; ++i) {
        out[i] = (NnByte)((i * 37u + seed * 17u + (i >> 3)) & 0xffu);
    }
    return out;
}

static void expectBytes(const char *name, const std::vector<NnByte> &actual, const std::vector<NnByte> &expected) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(std::string(name) + " size mismatch");
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s mismatch at byte %zu: got=%u expected=%u", name, i, (unsigned)actual[i], (unsigned)expected[i]);
            throw std::runtime_error(msg);
        }
    }
}

static void expectF32Near(const char *name, const std::vector<float> &actual, const std::vector<float> &expected, float maxAbsError) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(std::string(name) + " size mismatch");
    }
    float maxAbs = 0.0f;
    float maxRel = 0.0f;
    size_t maxIndex = 0u;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        const float denom = std::max(std::fabs(expected[i]), 1.0e-12f);
        const float rel = diff / denom;
        if (diff > maxAbs) {
            maxAbs = diff;
            maxRel = rel;
            maxIndex = i;
        }
    }
    if (maxAbs > maxAbsError) {
        char msg[512];
        std::snprintf(msg, sizeof(msg),
            "%s max_abs_error=%g exceeds %g at %zu: got=%g expected=%g max_rel_error=%g",
            name, maxAbs, maxAbsError, maxIndex, actual[maxIndex], expected[maxIndex], maxRel);
        throw std::runtime_error(msg);
    }
    std::printf("%s: ok max_abs_error=%g max_rel_error=%g\n", name, maxAbs, maxRel);
}

static void expectF32NearAbsRel(const char *name, const std::vector<float> &actual, const std::vector<float> &expected, float maxAbsError, float maxRelError) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(std::string(name) + " size mismatch");
    }
    float maxAbs = 0.0f;
    float maxRel = 0.0f;
    size_t maxIndex = 0u;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        const float denom = std::max(std::fabs(expected[i]), 1.0e-6f);
        const float rel = diff / denom;
        if (diff > maxAbs || rel > maxRel) {
            if (diff > maxAbs) maxAbs = diff;
            if (rel > maxRel) maxRel = rel;
            maxIndex = i;
        }
    }
    if (maxAbs > maxAbsError || maxRel > maxRelError) {
        char msg[512];
        std::snprintf(msg, sizeof(msg),
            "%s max_abs_error=%g max_relative_error=%g exceeds abs=%g rel=%g at %zu: got=%g expected=%g",
            name, maxAbs, maxRel, maxAbsError, maxRelError, maxIndex, actual[maxIndex], expected[maxIndex]);
        throw std::runtime_error(msg);
    }
    std::printf("%s: ok max_abs_error=%g max_relative_error=%g\n", name, maxAbs, maxRel);
}

static void expectAllFinite(const char *name, const std::vector<float> &actual) {
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s non-finite value at %zu: %g", name, i, actual[i]);
            throw std::runtime_error(msg);
        }
    }
    std::printf("%s: ok all finite\n", name);
}

static void expectQ80DequantNear(
    const char *name,
    const std::vector<NnBlockQ80> &actual,
    const std::vector<NnBlockQ80> &expected,
    NnUint logicalElements,
    float maxAbsError) {
    std::vector<float> actualF32(logicalElements);
    std::vector<float> expectedF32(logicalElements);
    dequantizeQ80toF32(actual.data(), actualF32.data(), logicalElements, 1u, 0u);
    dequantizeQ80toF32(expected.data(), expectedF32.data(), logicalElements, 1u, 0u);
    expectF32Near(name, actualF32, expectedF32, maxAbsError);
}

static bool isPowerOfTwo(NnUint v) {
    return v != 0u && (v & (v - 1u)) == 0u;
}

static void expectLaunchBlock(const char *name, NnUint value, NnUint maxValue) {
    if (!isPowerOfTwo(value) || value < 32u || value > maxValue) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s invalid launch block size: value=%u max=%u", name, value, maxValue);
        throw std::runtime_error(msg);
    }
}

static void runCudaLaunchConfigTest(NnUint gpuIndex, NnCudaDevice &device) {
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, (int)gpuIndex);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceProperties failed in launch config test: ") + cudaGetErrorString(err));
    }
    const NnCudaLaunchConfig &cfg = device.getLaunchConfig();
    const int sm = prop.major * 10 + prop.minor;
    if (cfg.computeCapabilityMajor != prop.major || cfg.computeCapabilityMinor != prop.minor || cfg.sm != sm) {
        throw std::runtime_error("CUDA launch config compute capability mismatch");
    }
    if (cfg.maxThreadsPerBlock != (NnUint)prop.maxThreadsPerBlock || cfg.warpSize != (NnUint)prop.warpSize) {
        throw std::runtime_error("CUDA launch config device property mismatch");
    }
    expectLaunchBlock("CUDA launch elementwise", cfg.elementwiseBlockSize, cfg.maxThreadsPerBlock);
    expectLaunchBlock("CUDA launch reduction", cfg.reductionBlockSize, std::min<NnUint>(cfg.maxThreadsPerBlock, 256u));
    expectLaunchBlock("CUDA launch attention", cfg.attentionBlockSize, std::min<NnUint>(cfg.maxThreadsPerBlock, 256u));
    expectLaunchBlock("CUDA launch q80q40 small-K", cfg.q80q40SmallKBlockSize, std::min<NnUint>(cfg.maxThreadsPerBlock, 512u));
    expectLaunchBlock("CUDA launch q80q40 large-K", cfg.q80q40LargeKBlockSize, std::min<NnUint>(cfg.maxThreadsPerBlock, 256u));
    expectLaunchBlock("CUDA launch softmax", cfg.softmaxBlockSize, std::min<NnUint>(cfg.maxThreadsPerBlock, 256u));
    expectLaunchBlock("CUDA launch moe gate", cfg.moeGateBlockSize, std::min<NnUint>(cfg.maxThreadsPerBlock, 256u));
    if (cfg.q80q40SmallKMaxBlocks == 0u) {
        throw std::runtime_error("CUDA launch config small-K threshold is zero");
    }
    std::printf("CUDA hardware launch config test: ok %s\n", device.launchConfigInfo().c_str());
}

static NnSize f32Index(const NnSize3D &size, NnUint z, NnUint y, NnUint x) {
    return ((NnSize)z * size.y + y) * size.x + x;
}

static NnSize q80Index(const NnSize3D &size, NnUint z, NnUint y, NnUint block) {
    return ((NnSize)z * size.y + y) * (size.x / Q80_BLOCK_SIZE) + block;
}

static std::vector<float> f32Pattern(NnSize n, float scale, float bias) {
    std::vector<float> out(n);
    for (NnSize i = 0; i < n; ++i) {
        const int v = (int)((i * 17u + 11u) % 97u) - 48;
        out[i] = (float)v * scale + bias;
    }
    return out;
}

static void applyMatmulExpected(
    std::vector<float> &output,
    const NnSize3D &outputSize,
    const std::vector<float> &input,
    const NnSize3D &inputSize,
    const std::vector<float> &weight,
    const NnSize3D &weightSize,
    const NnMatmulOpConfig &config,
    const std::vector<float> &activeExpertIndexes,
    NnUint activeExpertRowStride,
    NnUint batchSize) {
    const NnUint nActiveExpertsOr1 = config.nActiveExperts == 0u ? 1u : config.nActiveExperts;
    const NnUint aOffset = config.aView.offset;
    const NnUint cOffset = config.cView.offset;
    const NnUint aLen = config.aView.sizeX == 0u ? inputSize.x : config.aView.sizeX;
    const NnUint cLen = config.cView.sizeX == 0u ? outputSize.x : config.cView.sizeX;
    const NnUint kTotal = weightSize.y;
    const NnUint dTotal = weightSize.x;
    for (NnUint y = 0u; y < batchSize; ++y) {
        for (NnUint e = 0u; e < nActiveExpertsOr1; ++e) {
            const NnUint activeExpert = config.nActiveExperts == 0u
                ? 0u
                : (NnUint)activeExpertIndexes[(NnSize)y * activeExpertRowStride + e];
            for (NnUint i = 0u; i < cLen; ++i) {
                float sum = 0.0f;
                for (NnUint j = 0u; j < aLen; ++j) {
                    const float x = input[f32Index(inputSize, e, y, aOffset + j)];
                    NnUint wOut = i;
                    NnUint wIn = j;
                    if (config.view == 1u) {
                        wOut = config.outStart + i;
                    } else if (config.view == 2u) {
                        wOut = config.outStart + i;
                        wIn = config.inStart + j;
                    }
                    sum += weight[((NnSize)activeExpert * kTotal * dTotal) + (NnSize)wOut * kTotal + wIn] * x;
                }
                output[f32Index(outputSize, e, y, cOffset + i)] = sum;
            }
        }
    }
}

static float q80q40BlockDotHost(const NnBlockQ80 *xb, const NnBlockQ40 *wb) {
    int acc = 0;
    for (NnUint k = 0u; k < Q40_BLOCK_SIZE / 2u; ++k) {
        const int w0 = (int)(wb->qs[k] & 0x0fu) - 8;
        const int w1 = (int)(wb->qs[k] >> 4) - 8;
        const int x0 = (int)xb->qs[k];
        const int x1 = (int)xb->qs[k + Q80_BLOCK_SIZE / 2u];
        acc += w0 * x0 + w1 * x1;
    }
    return (float)acc * CONVERT_F16_TO_F32(xb->d) * CONVERT_F16_TO_F32(wb->d);
}

static void applyMatmulQ80Q40Expected(
    std::vector<float> &output,
    const NnSize3D &outputSize,
    const std::vector<NnBlockQ80> &input,
    const NnSize3D &inputSize,
    const std::vector<NnBlockQ40> &weight,
    const NnSize3D &weightSize,
    const NnMatmulOpConfig &config,
    const std::vector<float> &activeExpertIndexes,
    NnUint activeExpertRowStride,
    NnUint batchSize) {
    const NnUint nActiveExpertsOr1 = config.nActiveExperts == 0u ? 1u : config.nActiveExperts;
    const NnUint aOffset = config.aView.offset;
    const NnUint cOffset = config.cView.offset;
    const NnUint aLen = config.aView.sizeX == 0u ? inputSize.x : config.aView.sizeX;
    const NnUint cLen = config.cView.sizeX == 0u ? outputSize.x : config.cView.sizeX;
    const NnUint aOffsetBlocks = aOffset / Q80_BLOCK_SIZE;
    const NnUint aBlocks = aLen / Q80_BLOCK_SIZE;
    const NnUint inputBlocksPerRow = inputSize.x / Q80_BLOCK_SIZE;
    const NnUint weightBlocksPerRow = weightSize.y / Q40_BLOCK_SIZE;
    const NnUint inStartBlocks = config.inStart / Q40_BLOCK_SIZE;
    for (NnUint y = 0u; y < batchSize; ++y) {
        for (NnUint e = 0u; e < nActiveExpertsOr1; ++e) {
            const NnUint activeExpert = config.nActiveExperts == 0u
                ? 0u
                : (NnUint)activeExpertIndexes[(NnSize)y * activeExpertRowStride + e];
            const NnBlockQ80 *x = input.data() + ((NnSize)e * inputSize.y + y) * inputBlocksPerRow + aOffsetBlocks;
            for (NnUint i = 0u; i < cLen; ++i) {
                const NnUint row = config.view == 0u ? i : config.outStart + i;
                const NnUint firstBlock = config.view == 2u ? inStartBlocks : 0u;
                const NnBlockQ40 *w = weight.data() + ((NnSize)activeExpert * weightSize.x + row) * weightBlocksPerRow + firstBlock;
                float sum = 0.0f;
                for (NnUint b = 0u; b < aBlocks; ++b) {
                    sum += q80q40BlockDotHost(x + b, w + b);
                }
                output[f32Index(outputSize, e, y, cOffset + i)] = sum;
            }
        }
    }
}

static std::vector<float> qPattern(NnSize n, NnUint mode, float scale, float bias) {
    std::vector<float> out(n);
    for (NnSize i = 0u; i < n; ++i) {
        if (mode == 0u) {
            const int v = (int)((i * 29u + 7u) % 101u) - 50;
            out[i] = (float)v * scale + bias;
        } else if (mode == 1u) {
            out[i] = 0.0f;
        } else if (mode == 2u) {
            const float sign = (i % 2u) == 0u ? 1.0f : -1.0f;
            out[i] = sign * (2.0f + (float)(i % 17u) * scale);
        } else {
            out[i] = ((i % 2u) == 0u ? 1.0f : -1.0f) * (0.25f + (float)(i % 5u) * scale);
        }
    }
    return out;
}

static void applyRopeExpected(std::vector<float> &x, const NnSize3D &size, const std::vector<float> &positions, const NnRopeOpConfig &config, NnUint batchSize) {
    std::vector<float> cache(config.slice.cacheSize.length, 0.0f);
    fullfillRopeCache(&config, cache.data());
    const bool isQ = config.isQ == 1u;
    const NnUint offset = config.view.offset;
    const NnUint len = config.view.sizeX == 0u ? size.x : config.view.sizeX;

    for (NnUint y = 0u; y < batchSize; ++y) {
        const NnUint pos = (NnUint)positions[y];
        float *row = &x[f32Index(size, 0u, y, 0u)];
        if (config.type == ROPE_LLAMA || config.type == ROPE_LLAMA3_1) {
            const NnUint shift = isQ ? config.slice.qShift : 0u;
            const float *posCache = cache.data() + (NnSize)pos * config.slice.sliceDim + shift + offset;
            for (NnUint i = 0u; i < len; i += 2u) {
                const float fcr = posCache[i];
                const float fci = posCache[i + 1u];
                const float v0 = row[offset + i];
                const float v1 = row[offset + i + 1u];
                row[offset + i] = v0 * fcr - v1 * fci;
                row[offset + i + 1u] = v0 * fci + v1 * fcr;
            }
        } else if (config.type == ROPE_FALCON) {
            const NnUint headDim = config.slice.headDim;
            const float *posCache = cache.data() + (NnSize)pos * headDim;
            for (NnUint h = 0u; h < len / headDim; ++h) {
                const NnUint base = offset + h * headDim;
                for (NnUint j = 0u; j < headDim / 2u; ++j) {
                    const float fcr = posCache[j];
                    const float fci = posCache[j + headDim / 2u];
                    const float v0 = row[base + j];
                    const float v1 = row[base + j + headDim / 2u];
                    row[base + j] = v0 * fcr - v1 * fci;
                    row[base + j + headDim / 2u] = v0 * fci + v1 * fcr;
                }
            }
        }
    }
}

static void applySoftmaxExpected(std::vector<float> &x, const NnSize3D &size, NnUint batchSize, NnUint offset, NnUint len, NnUint stride) {
    for (NnUint y = 0u; y < batchSize; ++y) {
        float *row = &x[f32Index(size, 0u, y, 0u)];
        float maxv = -std::numeric_limits<float>::infinity();
        for (NnUint i = 0u; i < len; ++i) {
            maxv = std::max(maxv, row[offset + i * stride]);
        }
        float sum = 0.0f;
        for (NnUint i = 0u; i < len; ++i) {
            sum += std::exp(row[offset + i * stride] - maxv);
        }
        for (NnUint i = 0u; i < len; ++i) {
            const NnUint idx = offset + i * stride;
            row[idx] = std::exp(row[idx] - maxv) / sum;
        }
    }
}

static void applyMoeGateExpected(
    const std::vector<float> &input,
    const NnSize3D &inputSize,
    NnUint k,
    NnUint normTopk,
    std::vector<float> &output,
    const NnSize3D &outputSize,
    std::vector<float> &indexes,
    NnUint indexRowStride,
    NnUint batchSize) {
    for (NnUint y = 0u; y < batchSize; ++y) {
        float sum = 0.0f;
        for (NnUint rank = 0u; rank < k; ++rank) {
            float bestVal = -std::numeric_limits<float>::max();
            NnUint bestIdx = 0u;
            for (NnUint i = 0u; i < inputSize.x; ++i) {
                bool alreadySelected = false;
                for (NnUint prev = 0u; prev < rank; ++prev) {
                    if ((NnUint)indexes[(NnSize)y * indexRowStride + prev] == i) {
                        alreadySelected = true;
                        break;
                    }
                }
                const float v = input[f32Index(inputSize, 0u, y, i)];
                if (!alreadySelected && v > bestVal) {
                    bestVal = v;
                    bestIdx = i;
                }
            }
            indexes[(NnSize)y * indexRowStride + rank] = (float)bestIdx;
            output[f32Index(outputSize, rank, y, 0u)] = bestVal;
            sum += bestVal;
        }
        const float denom = normTopk == 1u ? sum : 1.0f;
        for (NnUint rank = 0u; rank < k; ++rank) {
            output[f32Index(outputSize, rank, y, 0u)] /= denom;
        }
    }
}

static void applyMultiheadAttExpected(
    std::vector<float> &output,
    const NnSize3D &outputSize,
    const std::vector<float> &query,
    const std::vector<float> &keyCache,
    const std::vector<float> &valueCache,
    const std::vector<float> &positions,
    NnMultiHeadAttOpConfig config,
    NnUint batchSize) {
    config.qStride = config.qStride == 0u ? config.qSliceD0 : config.qStride;
    config.kvStride = config.kvStride == 0u ? config.kvDim0 : config.kvStride;
    const NnUint kvMul = config.nHeads / config.nKvHeads;
    const NnUint qHeadStart = config.qStart / config.headDim;
    const NnUint kvHeadStart = config.kvStart / config.headDim;
    const float invHeadDimRoot = 1.0f / std::sqrt((float)config.headDim);
    std::vector<float> scores(config.seqLen, 0.0f);
    for (NnUint y = 0u; y < batchSize; ++y) {
        const NnUint pos = (NnUint)positions[y];
        for (NnUint h = 0u; h < config.nHeads0; ++h) {
            const NnUint globalQHead = qHeadStart + h;
            const NnUint globalKvHead = globalQHead / kvMul;
            const NnUint localKvHead = globalKvHead - kvHeadStart;
            const NnUint qOffset = y * config.qStride + config.qStart + h * config.headDim;
            const NnUint kvOffset = config.kvStart + localKvHead * config.headDim;
            float maxScore = -std::numeric_limits<float>::infinity();
            for (NnUint p = 0u; p <= pos; ++p) {
                float score = 0.0f;
                const NnUint kOffset = p * config.kvStride + kvOffset;
                for (NnUint i = 0u; i < config.headDim; ++i) {
                    score += query[qOffset + i] * keyCache[kOffset + i];
                }
                score *= invHeadDimRoot;
                scores[p] = score;
                maxScore = std::max(maxScore, score);
            }
            float sum = 0.0f;
            for (NnUint p = 0u; p <= pos; ++p) {
                scores[p] = std::exp(scores[p] - maxScore);
                sum += scores[p];
            }
            for (NnUint i = 0u; i < config.headDim; ++i) {
                float acc = 0.0f;
                const NnUint vOffset = kvOffset + i;
                for (NnUint p = 0u; p <= pos; ++p) {
                    acc += (scores[p] / sum) * valueCache[p * config.kvStride + vOffset];
                }
                output[f32Index(outputSize, 0u, y, h * config.headDim + i)] = acc;
            }
        }
    }
}

static void runMemoryDataPathTest(NnUint gpuIndex) {
    NnPipeConfig pipes[5];
    pipes[0] = {(char *)"input_pipe", size2D(F_32, 4u, 8u)};
    pipes[1] = {(char *)"output_pipe", size2D(F_32, 4u, 8u)};
    pipes[2] = {(char *)"position_pipe", size1D(F_32, 4u)};
    pipes[3] = {(char *)"input_pipe_2", size2D(F_32, 4u, 8u)};
    pipes[4] = {(char *)"output_pipe_2", size2D(F_32, 4u, 8u)};

    NnPreSyncConfig preSyncs[1];
    preSyncs[0] = {2u};

    NnBufferConfig buffers[3];
    buffers[0] = {(char *)"f32_buffer", size2D(F_32, 4u, 8u)};
    buffers[1] = {(char *)"q40_buffer", size1D(F_Q40, 64u)};
    buffers[2] = {(char *)"q80_buffer", size1D(F_Q80, 64u)};

    NnCastOpCodeConfig castConfig{};

    NnOpConfig ops[3];
    std::memset(ops, 0, sizeof(ops));
    ops[0].code = OP_CAST;
    ops[0].name = (char *)"cuda_data_path_0";
    ops[0].index = 0u;
    ops[0].input = pointerBatchConfig(SRC_PIPE, 0u);
    ops[0].output = pointerBatchConfig(SRC_PIPE, 1u);
    ops[0].weightSize = size1D(F_32, 64u);
    ops[0].config = (NnByte *)&castConfig;
    ops[0].configSize = sizeof(castConfig);

    ops[1].code = OP_CAST;
    ops[1].name = (char *)"cuda_data_path_1_same_pipe";
    ops[1].index = 1u;
    ops[1].input = pointerBatchConfig(SRC_PIPE, 0u);
    ops[1].output = pointerBatchConfig(SRC_PIPE, 1u);
    ops[1].weightSize = size0();
    ops[1].config = (NnByte *)&castConfig;
    ops[1].configSize = sizeof(castConfig);

    ops[2].code = OP_CAST;
    ops[2].name = (char *)"cuda_data_path_2_second_pipe";
    ops[2].index = 2u;
    ops[2].input = pointerBatchConfig(SRC_PIPE, 3u);
    ops[2].output = pointerBatchConfig(SRC_PIPE, 4u);
    ops[2].weightSize = size0();
    ops[2].config = (NnByte *)&castConfig;
    ops[2].configSize = sizeof(castConfig);

    NnSegmentConfig segments[1];
    segments[0].nOps = 3u;
    segments[0].ops = ops;
    segments[0].nSyncs = 0u;
    segments[0].syncs = nullptr;

    NnNetConfig netConfig{};
    netConfig.nBatches = 4u;
    netConfig.nNodes = 1u;
    netConfig.nPipes = 5u;
    netConfig.pipes = pipes;
    netConfig.nPreSyncs = 1u;
    netConfig.preSyncs = preSyncs;

    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u;
    nodeConfig.nBuffers = 3u;
    nodeConfig.buffers = buffers;
    nodeConfig.nSegments = 1u;
    nodeConfig.segments = segments;

    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(2u);

    NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, &execution, nullptr);

    for (NnUint i = 0u; i < nodeConfig.nBuffers; ++i) {
        const NnSize nBytes = nodeConfig.buffers[i].size.nBytes;
        std::vector<NnByte> src = pattern(nBytes, 10u + i);
        std::vector<NnByte> got(nBytes, 0u);
        device.writeBuffer(i, src.data(), 0u, nBytes);
        device.readBuffer(i, got.data(), 0u, nBytes);
        expectBytes(nodeConfig.buffers[i].name, got, src);
    }
    std::printf("CUDA F32/Q40/Q80 buffer upload/download: ok\n");

    for (NnUint i = 0u; i < netConfig.nPipes; ++i) {
        const NnSize nBytes = netConfig.pipes[i].size.nBytes;
        std::vector<NnByte> src = pattern(nBytes, 20u + i);
        std::vector<NnByte> got(nBytes, 0u);
        device.writePipe(i, src.data(), 0u, nBytes);
        device.readPipe(i, got.data(), 0u, nBytes);
        expectBytes(netConfig.pipes[i].name, got, src);
    }
    std::printf("CUDA multiple pipe upload/download: ok\n");

    std::unique_ptr<NnDeviceSegment> baseSegment(device.createSegment(0u));
    NnCudaDeviceSegment *segment = dynamic_cast<NnCudaDeviceSegment *>(baseSegment.get());
    if (segment == nullptr) throw std::runtime_error("createSegment did not return NnCudaDeviceSegment");

    const NnSize weightBytes = ops[0].weightSize.nBytes;
    std::vector<NnByte> weight = pattern(weightBytes, 30u);
    segment->loadWeight(0u, 0u, 17u, weight.data());
    segment->loadWeight(0u, 17u, 111u, weight.data() + 17u);
    segment->loadWeight(0u, 128u, weightBytes - 128u, weight.data() + 128u);
    std::vector<NnByte> gotWeight(weightBytes, 0u);
    segment->readWeight(0u, 0u, weightBytes, gotWeight.data());
    expectBytes("chunked weight", gotWeight, weight);
    std::printf("CUDA chunked weight load/readback: ok\n");

    std::vector<NnByte> input = pattern(pipes[0].size.nBytes, 40u);
    std::vector<NnByte> input2 = pattern(pipes[3].size.nBytes, 43u);
    std::vector<NnByte> pos = pattern(pipes[2].size.nBytes, 41u);
    std::memcpy(execution.pipes[0], input.data(), input.size());
    std::memcpy(execution.pipes[3], input2.data(), input2.size());
    std::memcpy(execution.pipes[2], pos.data(), pos.size());

    std::vector<NnByte> deviceOutput = pattern(pipes[1].size.nBytes, 42u);
    std::vector<NnByte> deviceOutput2 = pattern(pipes[4].size.nBytes, 44u);
    device.writePipe(1u, deviceOutput.data(), 0u, deviceOutput.size());
    device.writePipe(4u, deviceOutput2.data(), 0u, deviceOutput2.size());
    std::memset(execution.pipes[1], 0, pipes[1].size.nBytes);
    std::memset(execution.pipes[4], 0, pipes[4].size.nBytes);

    segment->forward(0u, 1u, 0u, 2u);

    const NnSize activeInputBytes = device.data.resolvePipe(0u)->calcSliceSize(2u, netConfig.nBatches);
    std::vector<NnByte> gotInput(activeInputBytes, 0u);
    device.readPipe(0u, gotInput.data(), 0u, activeInputBytes);
    std::vector<NnByte> expectedInput(input.begin(), input.begin() + activeInputBytes);
    expectBytes("segment input upload", gotInput, expectedInput);

    const NnSize activeInput2Bytes = device.data.resolvePipe(3u)->calcSliceSize(2u, netConfig.nBatches);
    std::vector<NnByte> gotInput2(activeInput2Bytes, 0u);
    device.readPipe(3u, gotInput2.data(), 0u, activeInput2Bytes);
    std::vector<NnByte> expectedInput2(input2.begin(), input2.begin() + activeInput2Bytes);
    expectBytes("segment second input upload", gotInput2, expectedInput2);

    const NnSize activePosBytes = device.data.resolvePipe(2u)->calcSliceSize(2u, netConfig.nBatches);
    std::vector<NnByte> gotPos(activePosBytes, 0u);
    device.readPipe(2u, gotPos.data(), 0u, activePosBytes);
    std::vector<NnByte> expectedPos(pos.begin(), pos.begin() + activePosBytes);
    expectBytes("segment pre-sync upload", gotPos, expectedPos);

    const NnSize activeOutputBytes = device.data.resolvePipe(1u)->calcSliceSize(2u, netConfig.nBatches);
    std::vector<NnByte> hostOutput(activeOutputBytes, 0u);
    std::memcpy(hostOutput.data(), execution.pipes[1], activeOutputBytes);
    std::vector<NnByte> expectedOutput(input.begin(), input.begin() + activeInputBytes);
    expectBytes("segment output download", hostOutput, expectedOutput);

    const NnSize activeOutput2Bytes = device.data.resolvePipe(4u)->calcSliceSize(2u, netConfig.nBatches);
    std::vector<NnByte> hostOutput2(activeOutput2Bytes, 0u);
    std::memcpy(hostOutput2.data(), execution.pipes[4], activeOutput2Bytes);
    std::vector<NnByte> expectedOutput2(input2.begin(), input2.begin() + activeInput2Bytes);
    expectBytes("segment second output download", hostOutput2, expectedOutput2);
    std::printf("CUDA segment boundary multi-input/multi-output transfer: ok\n");

    std::vector<NnByte> beforeNoop(activeInputBytes, 0u);
    device.readPipe(0u, beforeNoop.data(), 0u, activeInputBytes);
    std::vector<NnByte> changedInput = pattern(pipes[0].size.nBytes, 77u);
    std::memcpy(execution.pipes[0], changedInput.data(), changedInput.size());
    segment->forward(1u, 1u, 0u, 2u);
    std::vector<NnByte> afterNoop(activeInputBytes, 0u);
    device.readPipe(0u, afterNoop.data(), 0u, activeInputBytes);
    expectBytes("opIndex nonzero no-op", afterNoop, beforeNoop);
    std::printf("CUDA opIndex nonzero no-op: ok\n");

    size_t freeBefore = 0u;
    size_t totalBefore = 0u;
    if (cudaSetDevice((int)gpuIndex) != cudaSuccess ||
        cudaMemGetInfo(&freeBefore, &totalBefore) != cudaSuccess) {
        throw std::runtime_error("cudaMemGetInfo before stress loop failed");
    }
    for (int i = 0; i < 1000; ++i) {
        segment->forward(0u, 1u, 0u, 2u);
    }
    size_t freeAfter = 0u;
    size_t totalAfter = 0u;
    if (cudaMemGetInfo(&freeAfter, &totalAfter) != cudaSuccess) {
        throw std::runtime_error("cudaMemGetInfo after stress loop failed");
    }
    if (totalBefore != totalAfter || freeAfter + (1u << 20) < freeBefore) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "CUDA forward loop memory grew unexpectedly: freeBefore=%zu freeAfter=%zu totalBefore=%zu totalAfter=%zu",
            freeBefore, freeAfter, totalBefore, totalAfter);
        throw std::runtime_error(msg);
    }
    std::printf("CUDA 1000-forward memory stability: ok freeBefore=%zu freeAfter=%zu\n", freeBefore, freeAfter);

    std::printf("CUDA memory/data-path tests: ok\n");
}

static void runPr4ElementwiseOpsTest(NnUint gpuIndex) {
    const NnUint nBatches = 4u;

    NnPipeConfig pipes[18];
    pipes[0] = {(char *)"cast_f32_in", size3D(F_32, 2u, nBatches, 13u)};
    pipes[1] = {(char *)"cast_f32_out", size3D(F_32, 2u, nBatches, 13u)};
    pipes[2] = {(char *)"silu_io", size3D(F_32, 2u, nBatches, 17u)};
    pipes[3] = {(char *)"gelu_io", size3D(F_32, 1u, nBatches, 17u)};
    pipes[4] = {(char *)"mul_in", size3D(F_32, 2u, nBatches, 17u)};
    pipes[5] = {(char *)"mul_out", size3D(F_32, 2u, nBatches, 17u)};
    pipes[6] = {(char *)"scale_in", size3D(F_32, 2u, nBatches, 17u)};
    pipes[7] = {(char *)"scale_out", size3D(F_32, 2u, nBatches, 17u)};
    pipes[8] = {(char *)"merge_add_in", size3D(F_32, 1u, nBatches, 15u)};
    pipes[9] = {(char *)"merge_add_out", size3D(F_32, 1u, nBatches, 5u)};
    pipes[10] = {(char *)"merge_sum_in", size3D(F_32, 3u, nBatches, 11u)};
    pipes[11] = {(char *)"merge_sum_out", size3D(F_32, 1u, nBatches, 11u)};
    pipes[12] = {(char *)"cast_q80_in", size3D(F_32, 2u, nBatches, 96u)};
    pipes[13] = {(char *)"cast_q80_out", size3D(F_Q80, 2u, nBatches, 96u)};
    pipes[14] = {(char *)"repeat_z_in", size3D(F_32, 1u, nBatches, 64u)};
    pipes[15] = {(char *)"repeat_z_out", size3D(F_Q80, 3u, nBatches, 64u)};
    pipes[16] = {(char *)"view2d_in", size3D(F_32, 1u, nBatches, 20u)};
    pipes[17] = {(char *)"view2d_out", size3D(F_32, 1u, nBatches, 20u)};

    NnBufferConfig buffers[2];
    buffers[0] = {(char *)"mul_multiplier", size3D(F_32, 2u, nBatches, 17u)};
    buffers[1] = {(char *)"scale_values", size1D(F_32, 2u * nBatches)};

    NnCastOpCodeConfig castF32Cfg{NnTensorView{2u, 0u, 9u, 0u, 1u}};
    NnSiluOpCodeConfig siluCfg{NnTensorView{3u, 0u, 11u, 0u, 1u}};
    NnGeluOpCodeConfig geluCfg{NnTensorView{1u, 0u, 13u, 0u, 1u}};
    NnMulOpCodeConfig mulCfg{0u, NnTensorView{2u, 0u, 13u, 0u, 1u}};
    NnScaleOpCodeConfig scaleCfg{1u, NnTensorView{1u, 0u, 15u, 0u, 1u}};
    NnCastOpCodeConfig castQ80Cfg{NnTensorView{32u, 0u, 64u, 0u, 1u}};
    NnRepeatZOpCodeConfig repeatCfg{};
    NnCastOpCodeConfig view2dCfg{NnTensorView{1u, 2u, 3u, 7u, 2u}};

    NnOpConfig ops[10];
    std::memset(ops, 0, sizeof(ops));
    ops[0].code = OP_CAST; ops[0].name = (char *)"cast_f32_f32_view"; ops[0].index = 0u;
    ops[0].input = pointerBatchConfig(SRC_PIPE, 0u); ops[0].output = pointerBatchConfig(SRC_PIPE, 1u);
    ops[0].config = (NnByte *)&castF32Cfg; ops[0].configSize = sizeof(castF32Cfg);
    ops[1].code = OP_SILU; ops[1].name = (char *)"silu_inplace"; ops[1].index = 1u;
    ops[1].input = pointerBatchConfig(SRC_PIPE, 2u); ops[1].output = pointerBatchConfig(SRC_PIPE, 2u);
    ops[1].config = (NnByte *)&siluCfg; ops[1].configSize = sizeof(siluCfg);
    ops[2].code = OP_GELU; ops[2].name = (char *)"gelu_inplace"; ops[2].index = 2u;
    ops[2].input = pointerBatchConfig(SRC_PIPE, 3u); ops[2].output = pointerBatchConfig(SRC_PIPE, 3u);
    ops[2].config = (NnByte *)&geluCfg; ops[2].configSize = sizeof(geluCfg);
    ops[3].code = OP_MUL; ops[3].name = (char *)"mul_view"; ops[3].index = 3u;
    ops[3].input = pointerBatchConfig(SRC_PIPE, 4u); ops[3].output = pointerBatchConfig(SRC_PIPE, 5u);
    ops[3].config = (NnByte *)&mulCfg; ops[3].configSize = sizeof(mulCfg);
    ops[4].code = OP_SCALE; ops[4].name = (char *)"scale_view"; ops[4].index = 4u;
    ops[4].input = pointerBatchConfig(SRC_PIPE, 6u); ops[4].output = pointerBatchConfig(SRC_PIPE, 7u);
    ops[4].config = (NnByte *)&scaleCfg; ops[4].configSize = sizeof(scaleCfg);
    ops[5].code = OP_MERGE_ADD; ops[5].name = (char *)"merge_add"; ops[5].index = 5u;
    ops[5].input = pointerBatchConfig(SRC_PIPE, 8u); ops[5].output = pointerBatchConfig(SRC_PIPE, 9u);
    ops[6].code = OP_MERGE_SUM; ops[6].name = (char *)"merge_sum"; ops[6].index = 6u;
    ops[6].input = pointerBatchConfig(SRC_PIPE, 10u); ops[6].output = pointerBatchConfig(SRC_PIPE, 11u);
    ops[7].code = OP_CAST; ops[7].name = (char *)"cast_f32_q80_view"; ops[7].index = 7u;
    ops[7].input = pointerBatchConfig(SRC_PIPE, 12u); ops[7].output = pointerBatchConfig(SRC_PIPE, 13u);
    ops[7].config = (NnByte *)&castQ80Cfg; ops[7].configSize = sizeof(castQ80Cfg);
    ops[8].code = OP_REPEAT_Z; ops[8].name = (char *)"repeat_z_f32_q80"; ops[8].index = 8u;
    ops[8].input = pointerBatchConfig(SRC_PIPE, 14u); ops[8].output = pointerBatchConfig(SRC_PIPE, 15u);
    ops[8].config = (NnByte *)&repeatCfg; ops[8].configSize = sizeof(repeatCfg);
    ops[9].code = OP_CAST; ops[9].name = (char *)"cast_f32_f32_2d_view"; ops[9].index = 9u;
    ops[9].input = pointerBatchConfig(SRC_PIPE, 16u); ops[9].output = pointerBatchConfig(SRC_PIPE, 17u);
    ops[9].config = (NnByte *)&view2dCfg; ops[9].configSize = sizeof(view2dCfg);

    NnSegmentConfig segments[1];
    segments[0].nOps = 10u;
    segments[0].ops = ops;
    segments[0].nSyncs = 0u;
    segments[0].syncs = nullptr;

    NnNetConfig netConfig{};
    netConfig.nBatches = nBatches;
    netConfig.nNodes = 1u;
    netConfig.nPipes = 18u;
    netConfig.pipes = pipes;
    netConfig.nPreSyncs = 0u;
    netConfig.preSyncs = nullptr;

    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u;
    nodeConfig.nBuffers = 2u;
    nodeConfig.buffers = buffers;
    nodeConfig.nSegments = 1u;
    nodeConfig.segments = segments;

    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(nBatches);
    NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, &execution, nullptr);

    std::vector<std::vector<float> > hostF32(18);
    for (NnUint i = 0u; i < 18u; ++i) {
        if (pipes[i].size.floatType == F_32) {
            hostF32[i] = f32Pattern(pipes[i].size.length, 0.03125f + (float)i * 0.001f, -0.25f + (float)i * 0.01f);
            std::memcpy(execution.pipes[i], hostF32[i].data(), pipes[i].size.nBytes);
        }
    }

    std::vector<NnBlockQ80> castQ80Initial(pipes[13].size.length / Q80_BLOCK_SIZE);
    std::vector<float> castQ80InitialF32(pipes[13].size.length, 0.0f);
    quantizeF32toQ80(castQ80InitialF32.data(), castQ80Initial.data(), (NnUint)castQ80InitialF32.size(), 1u, 0u);
    std::memcpy(execution.pipes[13], castQ80Initial.data(), pipes[13].size.nBytes);
    device.writePipe(13u, (const NnByte *)castQ80Initial.data(), 0u, pipes[13].size.nBytes);

    std::vector<NnBlockQ80> repeatInitial(pipes[15].size.length / Q80_BLOCK_SIZE);
    std::vector<float> repeatInitialF32(pipes[15].size.length, 0.0f);
    quantizeF32toQ80(repeatInitialF32.data(), repeatInitial.data(), (NnUint)repeatInitialF32.size(), 1u, 0u);
    std::memcpy(execution.pipes[15], repeatInitial.data(), pipes[15].size.nBytes);
    device.writePipe(15u, (const NnByte *)repeatInitial.data(), 0u, pipes[15].size.nBytes);

    const NnUint outputPipes[] = {1u, 5u, 7u, 9u, 11u, 17u};
    for (size_t i = 0; i < sizeof(outputPipes) / sizeof(outputPipes[0]); ++i) {
        const NnUint p = outputPipes[i];
        device.writePipe(p, (const NnByte *)hostF32[p].data(), 0u, pipes[p].size.nBytes);
    }

    std::vector<float> mulMultiplier = f32Pattern(buffers[0].size.length, 0.015f, 1.125f);
    std::vector<float> scaleValues = f32Pattern(buffers[1].size.length, 0.02f, 0.75f);
    device.writeBuffer(0u, (const NnByte *)mulMultiplier.data(), 0u, buffers[0].size.nBytes);
    device.writeBuffer(1u, (const NnByte *)scaleValues.data(), 0u, buffers[1].size.nBytes);

    std::vector<float> expectedCast = hostF32[1];
    for (NnUint z = 0u; z < pipes[0].size.z; ++z)
        for (NnUint y = 0u; y < nBatches; ++y)
            for (NnUint x = 2u; x < 11u; ++x)
                expectedCast[f32Index(pipes[1].size, z, y, x)] = hostF32[0][f32Index(pipes[0].size, z, y, x)];

    std::vector<float> expectedSilu = hostF32[2];
    for (NnUint z = 0u; z < pipes[2].size.z; ++z)
        for (NnUint y = 0u; y < nBatches; ++y)
            for (NnUint x = 3u; x < 14u; ++x) {
                const NnSize idx = f32Index(pipes[2].size, z, y, x);
                const float v = expectedSilu[idx];
                expectedSilu[idx] = v / (1.0f + std::exp(-v));
            }

    std::vector<float> expectedGelu = hostF32[3];
    for (NnUint y = 0u; y < nBatches; ++y)
        for (NnUint x = 1u; x < 14u; ++x) {
            const NnSize idx = f32Index(pipes[3].size, 0u, y, x);
            const float v = expectedGelu[idx];
            expectedGelu[idx] = 0.5f * v * (1.0f + std::tanh(0.79788456080286535587989211986876f * v * (1.0f + 0.044715f * v * v)));
        }

    std::vector<float> expectedMul = hostF32[5];
    for (NnUint z = 0u; z < pipes[4].size.z; ++z)
        for (NnUint y = 0u; y < nBatches; ++y)
            for (NnUint x = 2u; x < 15u; ++x) {
                const NnSize idx = f32Index(pipes[5].size, z, y, x);
                expectedMul[idx] = hostF32[4][f32Index(pipes[4].size, z, y, x)] * mulMultiplier[f32Index(buffers[0].size, z, y, x)];
            }

    std::vector<float> expectedScale = hostF32[7];
    for (NnUint z = 0u; z < pipes[6].size.z; ++z)
        for (NnUint y = 0u; y < nBatches; ++y)
            for (NnUint x = 1u; x < 16u; ++x) {
                const NnSize idx = f32Index(pipes[7].size, z, y, x);
                expectedScale[idx] = hostF32[6][f32Index(pipes[6].size, z, y, x)] * scaleValues[z * nBatches + y];
            }

    std::vector<float> expectedMergeAdd = hostF32[9];
    for (NnUint y = 0u; y < nBatches; ++y)
        for (NnUint x = 0u; x < pipes[9].size.x; ++x) {
            float v = expectedMergeAdd[f32Index(pipes[9].size, 0u, y, x)];
            for (NnUint s = 0u; s < 3u; ++s) v += hostF32[8][f32Index(pipes[8].size, 0u, y, s * pipes[9].size.x + x)];
            expectedMergeAdd[f32Index(pipes[9].size, 0u, y, x)] = v;
        }

    std::vector<float> expectedMergeSum = hostF32[11];
    for (NnUint y = 0u; y < nBatches; ++y)
        for (NnUint x = 0u; x < pipes[11].size.x; ++x) {
            float v = 0.0f;
            for (NnUint z = 0u; z < pipes[10].size.z; ++z) v += hostF32[10][f32Index(pipes[10].size, z, y, x)];
            expectedMergeSum[f32Index(pipes[11].size, 0u, y, x)] = v;
        }

    std::vector<NnBlockQ80> expectedCastQ80 = castQ80Initial;
    for (NnUint z = 0u; z < pipes[12].size.z; ++z)
        for (NnUint y = 0u; y < nBatches; ++y) {
            const NnSize src = f32Index(pipes[12].size, z, y, 32u);
            const NnSize dst = q80Index(pipes[13].size, z, y, 1u);
            quantizeF32toQ80(&hostF32[12][src], &expectedCastQ80[dst], 64u, 1u, 0u);
        }

    std::vector<NnBlockQ80> expectedRepeat(pipes[15].size.length / Q80_BLOCK_SIZE);
    for (NnUint y = 0u; y < nBatches; ++y) {
        NnBlockQ80 row[2];
        quantizeF32toQ80(&hostF32[14][f32Index(pipes[14].size, 0u, y, 0u)], row, 64u, 1u, 0u);
        for (NnUint z = 0u; z < pipes[15].size.z; ++z) {
            expectedRepeat[q80Index(pipes[15].size, z, y, 0u)] = row[0];
            expectedRepeat[q80Index(pipes[15].size, z, y, 1u)] = row[1];
        }
    }

    std::vector<float> expectedView2d = hostF32[17];
    for (NnUint y = 0u; y < nBatches; ++y)
        for (NnUint vy = 0u; vy < 2u; ++vy)
            for (NnUint vx = 0u; vx < 3u; ++vx) {
                const NnUint x = 1u + vy * 7u + vx * 2u;
                expectedView2d[f32Index(pipes[17].size, 0u, y, x)] = hostF32[16][f32Index(pipes[16].size, 0u, y, x)];
            }

    std::unique_ptr<NnDeviceSegment> segment(device.createSegment(0u));
    segment->forward(0u, 1u, 0u, nBatches);

    std::vector<float> got;
    got.resize(expectedCast.size()); std::memcpy(got.data(), execution.pipes[1], pipes[1].size.nBytes);
    expectF32Near("CUDA CAST F32->F32 oracle", got, expectedCast, 1.0e-5f);
    got.resize(expectedSilu.size()); std::memcpy(got.data(), execution.pipes[2], pipes[2].size.nBytes);
    expectF32Near("CUDA SILU oracle", got, expectedSilu, 2.0e-5f);
    got.resize(expectedGelu.size()); std::memcpy(got.data(), execution.pipes[3], pipes[3].size.nBytes);
    expectF32Near("CUDA GELU oracle", got, expectedGelu, 2.0e-5f);
    got.resize(expectedMul.size()); std::memcpy(got.data(), execution.pipes[5], pipes[5].size.nBytes);
    expectF32Near("CUDA MUL oracle", got, expectedMul, 1.0e-5f);
    got.resize(expectedScale.size()); std::memcpy(got.data(), execution.pipes[7], pipes[7].size.nBytes);
    expectF32Near("CUDA SCALE oracle", got, expectedScale, 1.0e-5f);
    got.resize(expectedMergeAdd.size()); std::memcpy(got.data(), execution.pipes[9], pipes[9].size.nBytes);
    expectF32Near("CUDA MERGE_ADD oracle", got, expectedMergeAdd, 1.0e-5f);
    got.resize(expectedMergeSum.size()); std::memcpy(got.data(), execution.pipes[11], pipes[11].size.nBytes);
    expectF32Near("CUDA MERGE_SUM oracle", got, expectedMergeSum, 1.0e-5f);

    std::vector<NnBlockQ80> gotCastQ80(expectedCastQ80.size());
    std::memcpy(gotCastQ80.data(), execution.pipes[13], pipes[13].size.nBytes);
    expectQ80DequantNear("CUDA CAST F32->Q80 oracle", gotCastQ80, expectedCastQ80, (NnUint)pipes[13].size.length, 1.0e-6f);

    std::vector<NnBlockQ80> gotRepeat(expectedRepeat.size());
    std::memcpy(gotRepeat.data(), execution.pipes[15], pipes[15].size.nBytes);
    expectQ80DequantNear("CUDA REPEAT_Z F32->Q80 oracle", gotRepeat, expectedRepeat, (NnUint)pipes[15].size.length, 1.0e-6f);

    got.resize(expectedView2d.size()); std::memcpy(got.data(), execution.pipes[17], pipes[17].size.nBytes);
    expectF32Near("CUDA NnTensorView 2D oracle", got, expectedView2d, 1.0e-5f);

    std::printf("CUDA PR4 elementwise/cast/aggregate tests: ok\n");
}

// F32 -> Q80 -> F32 round trip, which is exactly the PP activation path: the
// sender quantizes the F_32 stage output, the receiver dequantizes it back into
// F_32. Two views are covered, a whole row (offset 0, full width) and an
// aligned slice, because pp_cast_in runs on a 32-element block boundary and the
// Q80 -> F32 dispatch has to honour the view offset on both sides.
static void runPpActivationCastRoundTripTest(NnUint gpuIndex) {
    const NnUint nBatches = 3u;
    const NnUint dim = 128u;      // 4 Q80 blocks
    const NnUint sliceOffset = 32u;
    const NnUint sliceLen = 64u;

    NnPipeConfig pipes[4];
    pipes[0] = {(char *)"x_f32", size2D(F_32, nBatches, dim)};
    pipes[1] = {(char *)"x_q80", size2D(F_Q80, nBatches, dim)};
    pipes[2] = {(char *)"x_slice_q80", size2D(F_Q80, nBatches, dim)};
    pipes[3] = {(char *)"x_roundtrip", size2D(F_32, nBatches, dim)};

    // Segment 0: full-row F32 -> Q80 -> F32. Segment 1: an aligned slice of the
    // same source, cast into the middle of a Q80 row and back out.
    NnCastOpCodeConfig fullCfg{};
    NnCastOpCodeConfig sliceCfg{NnTensorView{sliceOffset, 0u, sliceLen, 0u, 1u}};

    NnOpConfig ops[4];
    std::memset(ops, 0, sizeof(ops));
    ops[0].code = OP_CAST; ops[0].name = (char *)"pp_cast_out"; ops[0].index = 0u;
    ops[0].input = pointerBatchConfig(SRC_PIPE, 0u); ops[0].output = pointerBatchConfig(SRC_PIPE, 1u);
    ops[0].config = (NnByte *)&fullCfg; ops[0].configSize = sizeof(fullCfg);
    ops[1].code = OP_CAST; ops[1].name = (char *)"pp_cast_in"; ops[1].index = 0u;
    ops[1].input = pointerBatchConfig(SRC_PIPE, 1u); ops[1].output = pointerBatchConfig(SRC_PIPE, 3u);
    ops[1].config = (NnByte *)&fullCfg; ops[1].configSize = sizeof(fullCfg);
    ops[2].code = OP_CAST; ops[2].name = (char *)"pp_cast_out_slice"; ops[2].index = 1u;
    ops[2].input = pointerBatchConfig(SRC_PIPE, 0u); ops[2].output = pointerBatchConfig(SRC_PIPE, 2u);
    ops[2].config = (NnByte *)&sliceCfg; ops[2].configSize = sizeof(sliceCfg);
    ops[3].code = OP_CAST; ops[3].name = (char *)"pp_cast_in_slice"; ops[3].index = 1u;
    ops[3].input = pointerBatchConfig(SRC_PIPE, 2u); ops[3].output = pointerBatchConfig(SRC_PIPE, 0u);
    ops[3].config = (NnByte *)&sliceCfg; ops[3].configSize = sizeof(sliceCfg);

    NnSegmentConfig segments[2];
    segments[0].nOps = 2u;
    segments[0].ops = ops;
    segments[0].nSyncs = 0u;
    segments[0].syncs = nullptr;
    segments[1].nOps = 2u;
    segments[1].ops = &ops[2];
    segments[1].nSyncs = 0u;
    segments[1].syncs = nullptr;

    NnNetConfig netConfig{};
    netConfig.nBatches = nBatches;
    netConfig.nNodes = 1u;
    netConfig.nPipes = 4u;
    netConfig.pipes = pipes;
    netConfig.nPreSyncs = 0u;
    netConfig.preSyncs = nullptr;

    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u;
    nodeConfig.nBuffers = 0u;
    nodeConfig.buffers = nullptr;
    nodeConfig.nSegments = 2u;
    nodeConfig.segments = segments;

    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(nBatches);
    NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, &execution, nullptr);

    // Source activation, deterministic and wide enough to exercise both the
    // fp16 scale and the full int8 range of a block.
    std::vector<float> source(pipes[0].size.length);
    for (NnUint z = 0u; z < pipes[0].size.z; ++z)
        for (NnUint y = 0u; y < nBatches; ++y)
            for (NnUint x = 0u; x < dim; ++x) {
                const float v = 0.37f * (float)(((int)((z * 131u + y * 71u + x * 19u) % 251u)) - 125)
                    + 0.011f * (float)y;
                source[f32Index(pipes[0].size, z, y, x)] = v;
            }
    std::memcpy(execution.pipes[0], source.data(), pipes[0].size.nBytes);
    device.writePipe(0u, (const NnByte *)source.data(), 0u, pipes[0].size.nBytes);

    // Whole-row round trip, compared against the CPU oracle.
    {
        std::unique_ptr<NnDeviceSegment> segment(device.createSegment(0u));
        segment->forward(0u, 1u, 0u, nBatches);
    }
    std::vector<float> gotRoundTrip(pipes[3].size.length);
    std::memcpy(gotRoundTrip.data(), execution.pipes[3], pipes[3].size.nBytes);

    std::vector<NnBlockQ80> oracleQ80(pipes[1].size.length / Q80_BLOCK_SIZE);
    std::vector<float> oracleRoundTrip(pipes[3].size.length);
    for (NnUint y = 0u; y < nBatches; ++y) {
        quantizeF32toQ80(
            &source[f32Index(pipes[0].size, 0u, y, 0u)],
            &oracleQ80[q80Index(pipes[1].size, 0u, y, 0u)],
            dim, 1u, 0u);
        dequantizeQ80toF32(
            &oracleQ80[q80Index(pipes[1].size, 0u, y, 0u)],
            &oracleRoundTrip[f32Index(pipes[3].size, 0u, y, 0u)],
            dim, 1u, 0u);
    }
    expectF32Near("CUDA PP CAST F32->Q80->F32 full row", gotRoundTrip, oracleRoundTrip, 1.0e-6f);

    // Q80 wire bytes are the block layout: a 2-byte fp16 scale plus 32 int8
    // codes per 32 elements, so 34/32 of a byte per element against 4 for FP32.
    // For the 3072-dim Llama 3.2 3B activation that is the 12288 -> 3264 B/tok
    // the [pp-comm] line reports.
    const NnSize q80RowBytes = getBytes(F_Q80, dim);
    const NnSize f32RowBytes = getBytes(F_32, dim);
    const NnSize expectedQ80RowBytes = (NnSize)(dim / Q80_BLOCK_SIZE) * sizeof(NnBlockQ80);
    if (q80RowBytes != expectedQ80RowBytes || q80RowBytes >= f32RowBytes) {
        throw std::runtime_error("CUDA PP CAST Q80 wire size is not the expected block layout");
    }

    // Sliced round trip: the Q80 pipe holds the whole row quantized, so the
    // slice has to land at block index sliceOffset / 32 and come back at the
    // same element offset.
    {
        std::unique_ptr<NnDeviceSegment> segment(device.createSegment(1u));
        segment->forward(0u, 1u, 0u, nBatches);
    }
    std::vector<float> gotSlice(pipes[0].size.length);
    std::memcpy(gotSlice.data(), execution.pipes[0], pipes[0].size.nBytes);

    std::vector<NnBlockQ80> oracleSliceQ80(pipes[2].size.length / Q80_BLOCK_SIZE, NnBlockQ80{});
    std::vector<float> oracleSlice(pipes[0].size.length, 0.0f);
    for (NnUint y = 0u; y < nBatches; ++y) {
        quantizeF32toQ80(
            &source[f32Index(pipes[0].size, 0u, y, sliceOffset)],
            &oracleSliceQ80[q80Index(pipes[2].size, 0u, y, sliceOffset / Q80_BLOCK_SIZE)],
            sliceLen, 1u, 0u);
        dequantizeQ80toF32(
            &oracleSliceQ80[q80Index(pipes[2].size, 0u, y, sliceOffset / Q80_BLOCK_SIZE)],
            &oracleSlice[f32Index(pipes[0].size, 0u, y, sliceOffset)],
            sliceLen, 1u, 0u);
    }
    // Only the sliced window is written back; everything outside it must be the
    // original source, which proves the view offset did not spill.
    for (NnUint y = 0u; y < nBatches; ++y) {
        for (NnUint x = 0u; x < dim; ++x) {
            const NnSize idx = f32Index(pipes[0].size, 0u, y, x);
            const bool inSlice = (x >= sliceOffset && x < sliceOffset + sliceLen);
            const float expected = inSlice ? oracleSlice[idx] : source[idx];
            const float diff = std::fabs(gotSlice[idx] - expected);
            if (!(diff <= 1.0e-6f)) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                    "CUDA PP CAST sliced round trip mismatch at y=%u x=%u: got %g expected %g",
                    (unsigned)y, (unsigned)x, gotSlice[idx], expected);
                throw std::runtime_error(msg);
            }
        }
    }

    std::printf("CUDA PP activation CAST F32->Q80->F32 tests: ok\n");
}

static void runPr5EmbeddingNormRopeShiftSoftmaxTest(NnUint gpuIndex) {
    const NnUint nBatches = 4u;
    const NnUint activeBatches = 3u;
    const NnUint seqLen = 8u;
    const NnUint kvStride = 8u;
    const float sentinel = -77.0f;

    NnRopeSlice llamaSlice = sliceRope(ROPE_LLAMA, 16u, 8u, 1u, 1u, 16u, 8u, 10000.0f, 0u);
    NnRopeSlice falconSlice = sliceRope(ROPE_FALCON, 16u, 8u, 1u, 1u, 16u, 8u, 10000.0f, 0u);
    NnRopeSlice llama31Slice = sliceRope(ROPE_LLAMA3_1, 16u, 8u, 1u, 1u, 16u, 8u, 500000.0f, 0u);

    NnPipeConfig pipes[11];
    pipes[0] = {(char *)"token", size2D(F_32, nBatches, 1u)};
    pipes[1] = {(char *)"embedding_out", size2D(F_32, nBatches, 6u)};
    pipes[2] = {(char *)"rms_in", size2D(F_32, nBatches, 8u)};
    pipes[3] = {(char *)"rms_out", size2D(F_32, nBatches, 8u)};
    pipes[4] = {(char *)"rope_llama", size2D(F_32, nBatches, 16u)};
    pipes[5] = {(char *)"rope_falcon", size2D(F_32, nBatches, 16u)};
    pipes[6] = {(char *)"rope_llama31", size2D(F_32, nBatches, 16u)};
    pipes[7] = {(char *)"position", size2D(F_32, nBatches, 1u)};
    pipes[8] = {(char *)"shift_in", size2D(F_32, nBatches, 4u)};
    pipes[9] = {(char *)"shift_index", size2D(F_32, nBatches, 1u)};
    pipes[10] = {(char *)"softmax", size2D(F_32, nBatches, 9u)};

    NnBufferConfig buffers[5];
    buffers[0] = {(char *)"inv_rms", size2D(F_32, nBatches, 2u)};
    buffers[1] = {(char *)"rope_cache_llama", llamaSlice.cacheSize};
    buffers[2] = {(char *)"rope_cache_falcon", falconSlice.cacheSize};
    buffers[3] = {(char *)"rope_cache_llama31", llama31Slice.cacheSize};
    buffers[4] = {(char *)"kv_cache", size1D(F_32, seqLen * kvStride)};

    NnEmbeddingOpConfig embeddingCfg{};
    NnInvRmsOpConfig invRmsCfg{1.0e-5f, 2u, NnTensorView{}};
    NnRmsNormOpConfig rmsNormCfg{0u, 2u, NnTensorView{}};
    NnRopeOpConfig ropeLlamaCfg{ROPE_LLAMA, 1u, 7u, 1u, 1.0f, 1.0f, 4.0f, 8192u, llamaSlice, NnTensorView{}};
    NnRopeOpConfig ropeFalconCfg{ROPE_FALCON, 1u, 7u, 2u, 1.0f, 1.0f, 4.0f, 8192u, falconSlice, NnTensorView{8u, 0u, 8u, 0u, 1u}};
    NnRopeOpConfig ropeLlama31Cfg{ROPE_LLAMA3_1, 1u, 7u, 3u, 8.0f, 1.0f, 4.0f, 8192u, llama31Slice, NnTensorView{}};
    NnShiftOpCodeConfig shiftCfg{9u, 2u, kvStride, 2u};
    NnSoftmaxOpCodeConfig softmaxCfg{NnTensorView{1u, 0u, 7u, 0u, 1u}};

    NnOpConfig ops[8];
    std::memset(ops, 0, sizeof(ops));
    ops[0].code = OP_EMBEDDING; ops[0].name = (char *)"embedding"; ops[0].index = 0u;
    ops[0].input = pointerBatchConfig(SRC_PIPE, 0u); ops[0].output = pointerBatchConfig(SRC_PIPE, 1u);
    ops[0].weightSize = size2D(F_32, 5u, 6u); ops[0].config = (NnByte *)&embeddingCfg; ops[0].configSize = sizeof(embeddingCfg);
    ops[1].code = OP_INV_RMS; ops[1].name = (char *)"inv_rms"; ops[1].index = 1u;
    ops[1].input = pointerBatchConfig(SRC_PIPE, 2u); ops[1].output = pointerBatchConfig(SRC_BUFFER, 0u);
    ops[1].config = (NnByte *)&invRmsCfg; ops[1].configSize = sizeof(invRmsCfg);
    ops[2].code = OP_RMS_NORM; ops[2].name = (char *)"rms_norm"; ops[2].index = 2u;
    ops[2].input = pointerBatchConfig(SRC_PIPE, 2u); ops[2].output = pointerBatchConfig(SRC_PIPE, 3u);
    ops[2].weightSize = size1D(F_32, 4u); ops[2].config = (NnByte *)&rmsNormCfg; ops[2].configSize = sizeof(rmsNormCfg);
    ops[3].code = OP_ROPE; ops[3].name = (char *)"rope_llama"; ops[3].index = 3u;
    ops[3].input = pointerBatchConfig(SRC_PIPE, 4u); ops[3].output = pointerBatchConfig(SRC_PIPE, 4u);
    ops[3].config = (NnByte *)&ropeLlamaCfg; ops[3].configSize = sizeof(ropeLlamaCfg);
    ops[4].code = OP_ROPE; ops[4].name = (char *)"rope_falcon"; ops[4].index = 4u;
    ops[4].input = pointerBatchConfig(SRC_PIPE, 5u); ops[4].output = pointerBatchConfig(SRC_PIPE, 5u);
    ops[4].config = (NnByte *)&ropeFalconCfg; ops[4].configSize = sizeof(ropeFalconCfg);
    ops[5].code = OP_ROPE; ops[5].name = (char *)"rope_llama31"; ops[5].index = 5u;
    ops[5].input = pointerBatchConfig(SRC_PIPE, 6u); ops[5].output = pointerBatchConfig(SRC_PIPE, 6u);
    ops[5].config = (NnByte *)&ropeLlama31Cfg; ops[5].configSize = sizeof(ropeLlama31Cfg);
    ops[6].code = OP_SHIFT; ops[6].name = (char *)"shift_strided_kv"; ops[6].index = 6u;
    ops[6].input = pointerBatchConfig(SRC_PIPE, 8u); ops[6].output = pointerRawConfig(SRC_BUFFER, 4u);
    ops[6].config = (NnByte *)&shiftCfg; ops[6].configSize = sizeof(shiftCfg);
    ops[7].code = OP_SOFTMAX; ops[7].name = (char *)"softmax"; ops[7].index = 7u;
    ops[7].input = pointerBatchConfig(SRC_PIPE, 10u); ops[7].output = pointerBatchConfig(SRC_PIPE, 10u);
    ops[7].config = (NnByte *)&softmaxCfg; ops[7].configSize = sizeof(softmaxCfg);

    NnSegmentConfig segments[1];
    segments[0].nOps = 8u;
    segments[0].ops = ops;
    segments[0].nSyncs = 0u;
    segments[0].syncs = nullptr;

    NnNetConfig netConfig{};
    netConfig.nBatches = nBatches;
    netConfig.nNodes = 1u;
    netConfig.nPipes = 11u;
    netConfig.pipes = pipes;
    netConfig.nPreSyncs = 0u;
    netConfig.preSyncs = nullptr;

    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u;
    nodeConfig.nBuffers = 5u;
    nodeConfig.buffers = buffers;
    nodeConfig.nSegments = 1u;
    nodeConfig.segments = segments;

    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(activeBatches);
    NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, &execution, nullptr);
    std::unique_ptr<NnCudaDeviceSegment> segment((NnCudaDeviceSegment *)device.createSegment(0u));

    std::vector<float> embeddingWeight(ops[0].weightSize.length);
    for (NnUint token = 0u; token < 5u; ++token)
        for (NnUint x = 0u; x < 6u; ++x)
            embeddingWeight[token * 6u + x] = (float)(token * 100u + x);
    segment->loadWeight(0u, 0u, ops[0].weightSize.nBytes, (NnByte *)embeddingWeight.data());

    std::vector<float> rmsWeight = {0.5f, 0.75f, 1.0f, 1.25f};
    segment->loadWeight(2u, 0u, ops[2].weightSize.nBytes, (NnByte *)rmsWeight.data());

    std::vector<float> tokens(nBatches, 0.0f);
    tokens[0] = 0.0f; tokens[1] = 3.0f; tokens[2] = 4.0f;
    std::memcpy(execution.pipes[0], tokens.data(), pipes[0].size.nBytes);

    std::vector<float> rmsIn = f32Pattern(pipes[2].size.length, 0.043f, 0.3f);
    std::memcpy(execution.pipes[2], rmsIn.data(), pipes[2].size.nBytes);

    std::vector<float> ropeLlama = f32Pattern(pipes[4].size.length, 0.017f, -0.2f);
    std::vector<float> ropeFalcon = f32Pattern(pipes[5].size.length, 0.019f, 0.1f);
    std::vector<float> ropeLlama31 = f32Pattern(pipes[6].size.length, 0.021f, -0.15f);
    std::memcpy(execution.pipes[4], ropeLlama.data(), pipes[4].size.nBytes);
    std::memcpy(execution.pipes[5], ropeFalcon.data(), pipes[5].size.nBytes);
    std::memcpy(execution.pipes[6], ropeLlama31.data(), pipes[6].size.nBytes);

    std::vector<float> positions(nBatches, 0.0f);
    positions[0] = 0.0f; positions[1] = 1.0f; positions[2] = 2.0f;
    std::memcpy(execution.pipes[7], positions.data(), pipes[7].size.nBytes);

    std::vector<float> shiftIn = f32Pattern(pipes[8].size.length, 0.11f, 2.0f);
    std::vector<float> shiftIndex(nBatches, 0.0f);
    shiftIndex[0] = 0.0f; shiftIndex[1] = 1.0f; shiftIndex[2] = 2.0f;
    std::memcpy(execution.pipes[8], shiftIn.data(), pipes[8].size.nBytes);
    std::memcpy(execution.pipes[9], shiftIndex.data(), pipes[9].size.nBytes);

    std::vector<float> softmax = f32Pattern(pipes[10].size.length, 0.067f, -1.0f);
    std::memcpy(execution.pipes[10], softmax.data(), pipes[10].size.nBytes);

    std::vector<float> kvExpected(seqLen * kvStride, sentinel);
    device.writeBuffer(4u, (const NnByte *)kvExpected.data(), 0u, buffers[4].size.nBytes);

    std::vector<float> expectedEmbedding(pipes[1].size.length, 0.0f);
    for (NnUint y = 0u; y < activeBatches; ++y) {
        const NnUint token = (NnUint)tokens[y];
        for (NnUint x = 0u; x < 6u; ++x) {
            expectedEmbedding[f32Index(pipes[1].size, 0u, y, x)] = embeddingWeight[token * 6u + x];
        }
    }

    std::vector<float> expectedInvRms(buffers[0].size.length, 0.0f);
    std::vector<float> expectedRmsOut(pipes[3].size.length, 0.0f);
    for (NnUint y = 0u; y < activeBatches; ++y) {
        for (NnUint col = 0u; col < 2u; ++col) {
            float ss = 0.0f;
            for (NnUint x = 0u; x < 4u; ++x) {
                const float v = rmsIn[f32Index(pipes[2].size, 0u, y, col * 4u + x)];
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(ss / 4.0f + invRmsCfg.epsilon);
            expectedInvRms[f32Index(buffers[0].size, 0u, y, col)] = inv;
            for (NnUint x = 0u; x < 4u; ++x) {
                const NnUint globalX = col * 4u + x;
                expectedRmsOut[f32Index(pipes[3].size, 0u, y, globalX)] =
                    rmsWeight[x] * inv * rmsIn[f32Index(pipes[2].size, 0u, y, globalX)];
            }
        }
    }

    std::vector<float> expectedRopeLlama = ropeLlama;
    std::vector<float> expectedRopeFalcon = ropeFalcon;
    std::vector<float> expectedRopeLlama31 = ropeLlama31;
    applyRopeExpected(expectedRopeLlama, pipes[4].size, positions, ropeLlamaCfg, activeBatches);
    applyRopeExpected(expectedRopeFalcon, pipes[5].size, positions, ropeFalconCfg, activeBatches);
    applyRopeExpected(expectedRopeLlama31, pipes[6].size, positions, ropeLlama31Cfg, activeBatches);

    for (NnUint y = 0u; y < activeBatches; ++y) {
        const NnUint row = (NnUint)shiftIndex[y];
        for (NnUint x = 0u; x < 4u; ++x) {
            kvExpected[row * kvStride + shiftCfg.dstColStart + x] = shiftIn[f32Index(pipes[8].size, 0u, y, x)];
        }
    }

    std::vector<float> expectedSoftmax = softmax;
    applySoftmaxExpected(expectedSoftmax, pipes[10].size, activeBatches, 1u, 7u, 1u);

    segment->forward(0u, 1u, 0u, activeBatches);

    std::vector<float> got;
    got.resize(expectedEmbedding.size()); std::memcpy(got.data(), execution.pipes[1], pipes[1].size.nBytes);
    expectF32Near("CUDA EMBEDDING oracle", got, expectedEmbedding, 1.0e-5f);
    got.assign(expectedInvRms.size(), 0.0f);
    device.readBuffer(0u, (NnByte *)got.data(), 0u, buffers[0].size.nBytes);
    expectF32Near("CUDA INV_RMS oracle", got, expectedInvRms, 1.0e-4f);
    got.resize(expectedRmsOut.size()); std::memcpy(got.data(), execution.pipes[3], pipes[3].size.nBytes);
    expectF32Near("CUDA RMS_NORM oracle", got, expectedRmsOut, 1.0e-4f);
    got.resize(expectedRopeLlama.size()); std::memcpy(got.data(), execution.pipes[4], pipes[4].size.nBytes);
    expectF32Near("CUDA ROPE Llama oracle", got, expectedRopeLlama, 1.0e-4f);
    got.resize(expectedRopeFalcon.size()); std::memcpy(got.data(), execution.pipes[5], pipes[5].size.nBytes);
    expectF32Near("CUDA ROPE Falcon oracle", got, expectedRopeFalcon, 1.0e-4f);
    got.resize(expectedRopeLlama31.size()); std::memcpy(got.data(), execution.pipes[6], pipes[6].size.nBytes);
    expectF32Near("CUDA ROPE Llama3.1 oracle", got, expectedRopeLlama31, 1.0e-4f);
    got.resize(expectedSoftmax.size()); std::memcpy(got.data(), execution.pipes[10], pipes[10].size.nBytes);
    expectF32Near("CUDA SOFTMAX oracle", got, expectedSoftmax, 1.0e-4f);

    std::vector<float> gotKv(kvExpected.size(), 0.0f);
    device.readBuffer(4u, (NnByte *)gotKv.data(), 0u, buffers[4].size.nBytes);
    expectF32Near("CUDA SHIFT prefill strided KV oracle", gotKv, kvExpected, 1.0e-5f);

    std::vector<float> kvBeforeDecode = kvExpected;
    std::vector<float> decodeShiftIn(pipes[8].size.length, 0.0f);
    decodeShiftIn[0] = 9.25f; decodeShiftIn[1] = -3.5f; decodeShiftIn[2] = 4.75f; decodeShiftIn[3] = 8.5f;
    std::vector<float> decodeShiftIndex(nBatches, 0.0f);
    decodeShiftIndex[0] = 3.0f;
    positions[0] = 3.0f;
    std::memcpy(execution.pipes[7], positions.data(), pipes[7].size.nBytes);
    std::memcpy(execution.pipes[8], decodeShiftIn.data(), pipes[8].size.nBytes);
    std::memcpy(execution.pipes[9], decodeShiftIndex.data(), pipes[9].size.nBytes);

    for (NnUint x = 0u; x < 4u; ++x) {
        kvExpected[3u * kvStride + shiftCfg.dstColStart + x] = decodeShiftIn[x];
    }
    segment->forward(0u, 1u, 0u, 1u);
    gotKv.assign(kvExpected.size(), 0.0f);
    device.readBuffer(4u, (NnByte *)gotKv.data(), 0u, buffers[4].size.nBytes);
    expectF32Near("CUDA SHIFT decode strided KV oracle", gotKv, kvExpected, 1.0e-5f);
    for (NnUint row = 0u; row < 3u; ++row) {
        for (NnUint col = 0u; col < kvStride; ++col) {
            if (gotKv[row * kvStride + col] != kvBeforeDecode[row * kvStride + col]) {
                throw std::runtime_error("CUDA SHIFT decode modified prefill KV row");
            }
        }
    }
    std::printf("CUDA SHIFT prefill+decode KV preservation: ok\n");
    std::printf("CUDA PR5 embedding/norm/rope/shift/softmax tests: ok\n");
}

static void runPr6F32MatmulTest(NnUint gpuIndex) {
    const NnUint nBatches = 3u;

    NnPipeConfig pipes[10];
    pipes[0] = {(char *)"mm_small_a", size2D(F_32, nBatches, 5u)};
    pipes[1] = {(char *)"mm_small_c", size2D(F_32, nBatches, 7u)};
    pipes[2] = {(char *)"mm_large_k_a", size2D(F_32, nBatches, 257u)};
    pipes[3] = {(char *)"mm_large_k_c", size2D(F_32, nBatches, 9u)};
    pipes[4] = {(char *)"mm_row_slice_a", size2D(F_32, nBatches, 6u)};
    pipes[5] = {(char *)"mm_row_slice_c", size2D(F_32, nBatches, 8u)};
    pipes[6] = {(char *)"mm_col_slice_a", size2D(F_32, nBatches, 9u)};
    pipes[7] = {(char *)"mm_col_slice_c", size2D(F_32, nBatches, 6u)};
    pipes[8] = {(char *)"mm_moe_a", size3D(F_32, 2u, nBatches, 4u)};
    pipes[9] = {(char *)"mm_moe_c", size3D(F_32, 2u, nBatches, 3u)};

    NnBufferConfig buffers[1];
    buffers[0] = {(char *)"active_expert_indexes", size2D(F_32, nBatches, 2u)};

    NnMatmulOpConfig cfgSmall{};
    cfgSmall.activeExpertIndexesBufferIndex = 0u;
    cfgSmall.view = 0u;
    cfgSmall.aView = NnTensorView{0u, 0u, 5u, 0u, 1u};
    cfgSmall.cView = NnTensorView{0u, 0u, 7u, 0u, 1u};

    NnMatmulOpConfig cfgLarge{};
    cfgLarge.activeExpertIndexesBufferIndex = 0u;
    cfgLarge.view = 0u;
    cfgLarge.aView = NnTensorView{0u, 0u, 257u, 0u, 1u};
    cfgLarge.cView = NnTensorView{0u, 0u, 9u, 0u, 1u};

    NnMatmulOpConfig cfgRow{};
    cfgRow.activeExpertIndexesBufferIndex = 0u;
    cfgRow.view = 1u;
    cfgRow.outStart = 4u;
    cfgRow.outResidentStart = 2u;
    cfgRow.aView = NnTensorView{0u, 0u, 6u, 0u, 1u};
    cfgRow.cView = NnTensorView{2u, 0u, 3u, 0u, 1u};

    NnMatmulOpConfig cfgCol{};
    cfgCol.activeExpertIndexesBufferIndex = 0u;
    cfgCol.view = 2u;
    cfgCol.inStart = 2u;
    cfgCol.outStart = 1u;
    cfgCol.inResidentStart = 1u;
    cfgCol.aView = NnTensorView{2u, 0u, 4u, 0u, 1u};
    cfgCol.cView = NnTensorView{1u, 0u, 4u, 0u, 1u};

    NnMatmulOpConfig cfgMoe{};
    cfgMoe.nExperts = 4u;
    cfgMoe.nActiveExperts = 2u;
    cfgMoe.activeExpertIndexesBufferIndex = 0u;
    cfgMoe.view = 0u;
    cfgMoe.aView = NnTensorView{0u, 0u, 4u, 0u, 1u};
    cfgMoe.cView = NnTensorView{0u, 0u, 3u, 0u, 1u};

    NnOpConfig ops[5];
    std::memset(ops, 0, sizeof(ops));
    ops[0].code = OP_MATMUL; ops[0].name = (char *)"matmul_small_non_square"; ops[0].index = 0u;
    ops[0].input = pointerBatchConfig(SRC_PIPE, 0u); ops[0].output = pointerBatchConfig(SRC_PIPE, 1u);
    ops[0].weightSize = size2D(F_32, 5u, 7u); ops[0].config = (NnByte *)&cfgSmall; ops[0].configSize = sizeof(cfgSmall);
    ops[1].code = OP_MATMUL; ops[1].name = (char *)"matmul_large_k"; ops[1].index = 1u;
    ops[1].input = pointerBatchConfig(SRC_PIPE, 2u); ops[1].output = pointerBatchConfig(SRC_PIPE, 3u);
    ops[1].weightSize = size2D(F_32, 257u, 9u); ops[1].config = (NnByte *)&cfgLarge; ops[1].configSize = sizeof(cfgLarge);
    ops[2].code = OP_MATMUL; ops[2].name = (char *)"matmul_row_slice_view1"; ops[2].index = 2u;
    ops[2].input = pointerBatchConfig(SRC_PIPE, 4u); ops[2].output = pointerBatchConfig(SRC_PIPE, 5u);
    ops[2].weightSize = size2D(F_32, 6u, 8u); ops[2].config = (NnByte *)&cfgRow; ops[2].configSize = sizeof(cfgRow);
    ops[3].code = OP_MATMUL; ops[3].name = (char *)"matmul_col_slice_view2"; ops[3].index = 3u;
    ops[3].input = pointerBatchConfig(SRC_PIPE, 6u); ops[3].output = pointerBatchConfig(SRC_PIPE, 7u);
    ops[3].weightSize = size2D(F_32, 9u, 6u); ops[3].config = (NnByte *)&cfgCol; ops[3].configSize = sizeof(cfgCol);
    ops[4].code = OP_MATMUL; ops[4].name = (char *)"matmul_moe_expert"; ops[4].index = 4u;
    ops[4].input = pointerBatchConfig(SRC_PIPE, 8u); ops[4].output = pointerBatchConfig(SRC_PIPE, 9u);
    ops[4].weightSize = size3D(F_32, 4u, 4u, 3u); ops[4].config = (NnByte *)&cfgMoe; ops[4].configSize = sizeof(cfgMoe);

    NnSegmentConfig segments[1];
    segments[0].nOps = 5u;
    segments[0].ops = ops;
    segments[0].nSyncs = 0u;
    segments[0].syncs = nullptr;

    NnNetConfig netConfig{};
    netConfig.nBatches = nBatches;
    netConfig.nNodes = 1u;
    netConfig.nPipes = 10u;
    netConfig.pipes = pipes;
    netConfig.nPreSyncs = 0u;
    netConfig.preSyncs = nullptr;

    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u;
    nodeConfig.nBuffers = 1u;
    nodeConfig.buffers = buffers;
    nodeConfig.nSegments = 1u;
    nodeConfig.segments = segments;

    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(nBatches);
    NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, &execution, nullptr);
    std::unique_ptr<NnCudaDeviceSegment> segment((NnCudaDeviceSegment *)device.createSegment(0u));

    std::vector<std::vector<float> > inputs(10);
    std::vector<std::vector<float> > expected(10);
    for (NnUint i = 0u; i < 10u; ++i) {
        inputs[i] = f32Pattern(pipes[i].size.length, 0.006f + 0.001f * i, 0.35f + 0.03f * i);
        expected[i] = inputs[i];
        std::memcpy(execution.pipes[i], inputs[i].data(), pipes[i].size.nBytes);
        device.writePipe(i, (const NnByte *)inputs[i].data(), 0u, pipes[i].size.nBytes);
    }

    std::vector<float> weightSmall = f32Pattern(ops[0].weightSize.length, 0.004f, 0.2f);
    std::vector<float> weightLarge = f32Pattern(ops[1].weightSize.length, 0.0015f, 0.15f);
    std::vector<float> weightRow = f32Pattern(ops[2].weightSize.length, 0.005f, 0.25f);
    std::vector<float> weightCol = f32Pattern(ops[3].weightSize.length, 0.0045f, 0.3f);
    std::vector<float> weightMoe = f32Pattern(ops[4].weightSize.length, 0.0035f, 0.4f);
    segment->loadWeight(0u, 0u, ops[0].weightSize.nBytes, (NnByte *)weightSmall.data());
    segment->loadWeight(1u, 0u, ops[1].weightSize.nBytes, (NnByte *)weightLarge.data());
    segment->loadWeight(2u, 0u, ops[2].weightSize.nBytes, (NnByte *)weightRow.data());
    segment->loadWeight(3u, 0u, ops[3].weightSize.nBytes, (NnByte *)weightCol.data());
    segment->loadWeight(4u, 0u, ops[4].weightSize.nBytes, (NnByte *)weightMoe.data());

    std::vector<float> expertIndexes(buffers[0].size.length, 0.0f);
    for (NnUint y = 0u; y < nBatches; ++y) {
        for (NnUint e = 0u; e < 2u; ++e) {
            expertIndexes[y * 2u + e] = (float)((y + e * 2u) % 4u);
        }
    }
    device.writeBuffer(0u, (const NnByte *)expertIndexes.data(), 0u, buffers[0].size.nBytes);

    const std::vector<float> noExperts;
    applyMatmulExpected(expected[1], pipes[1].size, inputs[0], pipes[0].size, weightSmall, ops[0].weightSize, cfgSmall, noExperts, 0u, nBatches);
    applyMatmulExpected(expected[3], pipes[3].size, inputs[2], pipes[2].size, weightLarge, ops[1].weightSize, cfgLarge, noExperts, 0u, nBatches);
    applyMatmulExpected(expected[5], pipes[5].size, inputs[4], pipes[4].size, weightRow, ops[2].weightSize, cfgRow, noExperts, 0u, nBatches);
    applyMatmulExpected(expected[7], pipes[7].size, inputs[6], pipes[6].size, weightCol, ops[3].weightSize, cfgCol, noExperts, 0u, nBatches);
    applyMatmulExpected(expected[9], pipes[9].size, inputs[8], pipes[8].size, weightMoe, ops[4].weightSize, cfgMoe, expertIndexes, buffers[0].size.x, nBatches);

    segment->forward(0u, 1u, 0u, nBatches);

    std::vector<float> got;
    got.resize(expected[1].size()); std::memcpy(got.data(), execution.pipes[1], pipes[1].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL F32 view0 small/non-square oracle", got, expected[1], 1.0e-4f, 1.0e-4f);
    got.resize(expected[3].size()); std::memcpy(got.data(), execution.pipes[3], pipes[3].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL F32 view0 large-K oracle", got, expected[3], 1.0e-4f, 1.0e-4f);
    got.resize(expected[5].size()); std::memcpy(got.data(), execution.pipes[5], pipes[5].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL F32 view1 row-slice oracle", got, expected[5], 1.0e-4f, 1.0e-4f);
    got.resize(expected[7].size()); std::memcpy(got.data(), execution.pipes[7], pipes[7].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL F32 view2 col-slice oracle", got, expected[7], 1.0e-4f, 1.0e-4f);
    got.resize(expected[9].size()); std::memcpy(got.data(), execution.pipes[9], pipes[9].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL F32 MoE expert-Z oracle", got, expected[9], 1.0e-4f, 1.0e-4f);

    std::printf("CUDA PR6 F32 matmul/cuBLAS tests: ok\n");
}

static void runPr7Q80Q40MatmulTest(NnUint gpuIndex) {
    const NnUint nBatches = 3u;

    NnPipeConfig pipes[12];
    pipes[0] = {(char *)"q_random_small_a", size2D(F_Q80, nBatches, 64u)};
    pipes[1] = {(char *)"q_random_small_c", size2D(F_32, nBatches, 5u)};
    pipes[2] = {(char *)"q_zero_a", size2D(F_Q80, nBatches, 32u)};
    pipes[3] = {(char *)"q_zero_c", size2D(F_32, nBatches, 4u)};
    pipes[4] = {(char *)"q_extreme_large_a", size2D(F_Q80, nBatches, 512u)};
    pipes[5] = {(char *)"q_extreme_large_c", size2D(F_32, nBatches, 7u)};
    pipes[6] = {(char *)"q_row_slice_a", size2D(F_Q80, nBatches, 64u)};
    pipes[7] = {(char *)"q_row_slice_c", size2D(F_32, nBatches, 8u)};
    pipes[8] = {(char *)"q_col_slice_a", size2D(F_Q80, nBatches, 128u)};
    pipes[9] = {(char *)"q_col_slice_c", size2D(F_32, nBatches, 7u)};
    pipes[10] = {(char *)"q_moe_a", size3D(F_Q80, 2u, nBatches, 64u)};
    pipes[11] = {(char *)"q_moe_c", size3D(F_32, 2u, nBatches, 3u)};

    NnBufferConfig buffers[1];
    buffers[0] = {(char *)"q_active_expert_indexes", size2D(F_32, nBatches, 2u)};

    NnMatmulOpConfig cfgRandom{};
    cfgRandom.activeExpertIndexesBufferIndex = 0u;
    cfgRandom.view = 0u;
    cfgRandom.aView = NnTensorView{0u, 0u, 64u, 0u, 1u};
    cfgRandom.cView = NnTensorView{0u, 0u, 5u, 0u, 1u};

    NnMatmulOpConfig cfgZero{};
    cfgZero.activeExpertIndexesBufferIndex = 0u;
    cfgZero.view = 0u;
    cfgZero.aView = NnTensorView{0u, 0u, 32u, 0u, 1u};
    cfgZero.cView = NnTensorView{0u, 0u, 4u, 0u, 1u};

    NnMatmulOpConfig cfgLarge{};
    cfgLarge.activeExpertIndexesBufferIndex = 0u;
    cfgLarge.view = 0u;
    cfgLarge.aView = NnTensorView{0u, 0u, 512u, 0u, 1u};
    cfgLarge.cView = NnTensorView{0u, 0u, 7u, 0u, 1u};

    NnMatmulOpConfig cfgRow{};
    cfgRow.activeExpertIndexesBufferIndex = 0u;
    cfgRow.view = 1u;
    cfgRow.outStart = 3u;
    cfgRow.outResidentStart = 2u;
    cfgRow.aView = NnTensorView{0u, 0u, 64u, 0u, 1u};
    cfgRow.cView = NnTensorView{2u, 0u, 4u, 0u, 1u};

    NnMatmulOpConfig cfgCol{};
    cfgCol.activeExpertIndexesBufferIndex = 0u;
    cfgCol.view = 2u;
    cfgCol.inStart = 32u;
    cfgCol.outStart = 2u;
    cfgCol.inResidentStart = 32u;
    cfgCol.aView = NnTensorView{32u, 0u, 64u, 0u, 1u};
    cfgCol.cView = NnTensorView{1u, 0u, 5u, 0u, 1u};

    NnMatmulOpConfig cfgMoe{};
    cfgMoe.nExperts = 4u;
    cfgMoe.nActiveExperts = 2u;
    cfgMoe.activeExpertIndexesBufferIndex = 0u;
    cfgMoe.view = 0u;
    cfgMoe.aView = NnTensorView{0u, 0u, 64u, 0u, 1u};
    cfgMoe.cView = NnTensorView{0u, 0u, 3u, 0u, 1u};

    NnOpConfig ops[6];
    std::memset(ops, 0, sizeof(ops));
    ops[0].code = OP_MATMUL; ops[0].name = (char *)"q80q40_random_small"; ops[0].index = 0u;
    ops[0].input = pointerBatchConfig(SRC_PIPE, 0u); ops[0].output = pointerBatchConfig(SRC_PIPE, 1u);
    ops[0].weightSize = size2D(F_Q40, 64u, 5u); ops[0].config = (NnByte *)&cfgRandom; ops[0].configSize = sizeof(cfgRandom);
    ops[1].code = OP_MATMUL; ops[1].name = (char *)"q80q40_zero"; ops[1].index = 1u;
    ops[1].input = pointerBatchConfig(SRC_PIPE, 2u); ops[1].output = pointerBatchConfig(SRC_PIPE, 3u);
    ops[1].weightSize = size2D(F_Q40, 32u, 4u); ops[1].config = (NnByte *)&cfgZero; ops[1].configSize = sizeof(cfgZero);
    ops[2].code = OP_MATMUL; ops[2].name = (char *)"q80q40_extreme_large"; ops[2].index = 2u;
    ops[2].input = pointerBatchConfig(SRC_PIPE, 4u); ops[2].output = pointerBatchConfig(SRC_PIPE, 5u);
    ops[2].weightSize = size2D(F_Q40, 512u, 7u); ops[2].config = (NnByte *)&cfgLarge; ops[2].configSize = sizeof(cfgLarge);
    ops[3].code = OP_MATMUL; ops[3].name = (char *)"q80q40_row_slice_view1"; ops[3].index = 3u;
    ops[3].input = pointerBatchConfig(SRC_PIPE, 6u); ops[3].output = pointerBatchConfig(SRC_PIPE, 7u);
    ops[3].weightSize = size2D(F_Q40, 64u, 10u); ops[3].config = (NnByte *)&cfgRow; ops[3].configSize = sizeof(cfgRow);
    ops[4].code = OP_MATMUL; ops[4].name = (char *)"q80q40_col_slice_view2"; ops[4].index = 4u;
    ops[4].input = pointerBatchConfig(SRC_PIPE, 8u); ops[4].output = pointerBatchConfig(SRC_PIPE, 9u);
    ops[4].weightSize = size2D(F_Q40, 128u, 9u); ops[4].config = (NnByte *)&cfgCol; ops[4].configSize = sizeof(cfgCol);
    ops[5].code = OP_MATMUL; ops[5].name = (char *)"q80q40_moe_expert"; ops[5].index = 5u;
    ops[5].input = pointerBatchConfig(SRC_PIPE, 10u); ops[5].output = pointerBatchConfig(SRC_PIPE, 11u);
    ops[5].weightSize = size3D(F_Q40, 4u, 64u, 3u); ops[5].config = (NnByte *)&cfgMoe; ops[5].configSize = sizeof(cfgMoe);

    NnSegmentConfig segments[1];
    segments[0].nOps = 6u;
    segments[0].ops = ops;
    segments[0].nSyncs = 0u;
    segments[0].syncs = nullptr;

    NnNetConfig netConfig{};
    netConfig.nBatches = nBatches;
    netConfig.nNodes = 1u;
    netConfig.nPipes = 12u;
    netConfig.pipes = pipes;
    netConfig.nPreSyncs = 0u;
    netConfig.preSyncs = nullptr;

    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u;
    nodeConfig.nBuffers = 1u;
    nodeConfig.buffers = buffers;
    nodeConfig.nSegments = 1u;
    nodeConfig.segments = segments;

    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(nBatches);
    NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, &execution, nullptr);
    std::unique_ptr<NnCudaDeviceSegment> segment((NnCudaDeviceSegment *)device.createSegment(0u));

    std::vector<std::vector<NnBlockQ80> > qInputs(12);
    std::vector<std::vector<float> > outputInitial(12);
    std::vector<std::vector<float> > expected(12);
    const NnUint inputModes[6] = {0u, 1u, 2u, 3u, 0u, 3u};
    const NnUint inputPipeForOp[6] = {0u, 2u, 4u, 6u, 8u, 10u};
    const NnUint outputPipeForOp[6] = {1u, 3u, 5u, 7u, 9u, 11u};
    for (NnUint opi = 0u; opi < 6u; ++opi) {
        const NnUint p = inputPipeForOp[opi];
        std::vector<float> src = qPattern(pipes[p].size.length, inputModes[opi], 0.031f + 0.003f * opi, 0.05f * opi);
        qInputs[p].resize(pipes[p].size.length / Q80_BLOCK_SIZE);
        quantizeF32toQ80(src.data(), qInputs[p].data(), (NnUint)src.size(), 1u, 0u);
        std::memcpy(execution.pipes[p], qInputs[p].data(), pipes[p].size.nBytes);
    }
    for (NnUint opi = 0u; opi < 6u; ++opi) {
        const NnUint p = outputPipeForOp[opi];
        outputInitial[p] = f32Pattern(pipes[p].size.length, 0.011f + 0.001f * opi, -0.4f + 0.02f * opi);
        expected[p] = outputInitial[p];
        std::memcpy(execution.pipes[p], outputInitial[p].data(), pipes[p].size.nBytes);
        device.writePipe(p, (const NnByte *)outputInitial[p].data(), 0u, pipes[p].size.nBytes);
    }

    std::vector<std::vector<NnBlockQ40> > qWeights(6);
    const NnUint weightModes[6] = {0u, 1u, 2u, 3u, 0u, 3u};
    for (NnUint opi = 0u; opi < 6u; ++opi) {
        std::vector<float> w = qPattern(ops[opi].weightSize.length, weightModes[opi], 0.027f + 0.002f * opi, -0.03f * opi);
        qWeights[opi].resize(ops[opi].weightSize.length / Q40_BLOCK_SIZE);
        quantizeF32toQ40(w.data(), qWeights[opi].data(), (NnUint)w.size(), 1u, 0u);
        segment->loadWeight(opi, 0u, ops[opi].weightSize.nBytes, (NnByte *)qWeights[opi].data());
    }

    std::vector<float> expertIndexes(buffers[0].size.length, 0.0f);
    for (NnUint y = 0u; y < nBatches; ++y) {
        for (NnUint e = 0u; e < 2u; ++e) {
            expertIndexes[y * 2u + e] = (float)((y * 2u + e) % 4u);
        }
    }
    device.writeBuffer(0u, (const NnByte *)expertIndexes.data(), 0u, buffers[0].size.nBytes);

    const std::vector<float> noExperts;
    applyMatmulQ80Q40Expected(expected[1], pipes[1].size, qInputs[0], pipes[0].size, qWeights[0], ops[0].weightSize, cfgRandom, noExperts, 0u, nBatches);
    applyMatmulQ80Q40Expected(expected[3], pipes[3].size, qInputs[2], pipes[2].size, qWeights[1], ops[1].weightSize, cfgZero, noExperts, 0u, nBatches);
    applyMatmulQ80Q40Expected(expected[5], pipes[5].size, qInputs[4], pipes[4].size, qWeights[2], ops[2].weightSize, cfgLarge, noExperts, 0u, nBatches);
    applyMatmulQ80Q40Expected(expected[7], pipes[7].size, qInputs[6], pipes[6].size, qWeights[3], ops[3].weightSize, cfgRow, noExperts, 0u, nBatches);
    applyMatmulQ80Q40Expected(expected[9], pipes[9].size, qInputs[8], pipes[8].size, qWeights[4], ops[4].weightSize, cfgCol, noExperts, 0u, nBatches);
    applyMatmulQ80Q40Expected(expected[11], pipes[11].size, qInputs[10], pipes[10].size, qWeights[5], ops[5].weightSize, cfgMoe, expertIndexes, buffers[0].size.x, nBatches);

    segment->forward(0u, 1u, 0u, nBatches);

    std::vector<float> got;
    got.resize(expected[1].size()); std::memcpy(got.data(), execution.pipes[1], pipes[1].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL Q80xQ40 random small-K oracle", got, expected[1], 2.0e-3f, 1.0e-2f);
    got.resize(expected[3].size()); std::memcpy(got.data(), execution.pipes[3], pipes[3].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL Q80xQ40 all-zero oracle", got, expected[3], 2.0e-3f, 1.0e-2f);
    got.resize(expected[5].size()); std::memcpy(got.data(), execution.pipes[5], pipes[5].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL Q80xQ40 extreme large-K oracle", got, expected[5], 2.0e-3f, 1.0e-2f);
    got.resize(expected[7].size()); std::memcpy(got.data(), execution.pipes[7], pipes[7].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL Q80xQ40 view1 row-slice oracle", got, expected[7], 2.0e-3f, 1.0e-2f);
    got.resize(expected[9].size()); std::memcpy(got.data(), execution.pipes[9], pipes[9].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL Q80xQ40 view2 non-uniform col-slice oracle", got, expected[9], 2.0e-3f, 1.0e-2f);
    got.resize(expected[11].size()); std::memcpy(got.data(), execution.pipes[11], pipes[11].size.nBytes);
    expectF32NearAbsRel("CUDA MATMUL Q80xQ40 MoE expert-Z oracle", got, expected[11], 2.0e-3f, 1.0e-2f);

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&stop) == cudaSuccess) {
        cudaEventRecord(start, (cudaStream_t)device.getStream());
        segment->forward(0u, 1u, 0u, nBatches);
        cudaEventRecord(stop, (cudaStream_t)device.getStream());
        cudaEventSynchronize(stop);
        float elapsedMs = 0.0f;
        cudaEventElapsedTime(&elapsedMs, start, stop);
        std::printf("CUDA Q80xQ40 repeated forward without weight reload: ok elapsed_ms=%g\n", elapsedMs);
    }
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);

    {
        NnPipeConfig badPipes[2];
        badPipes[0] = {(char *)"bad_q_in", size2D(F_Q80, 1u, 64u)};
        badPipes[1] = {(char *)"bad_out", size2D(F_32, 1u, 2u)};
        NnBufferConfig badBuffers[1];
        badBuffers[0] = {(char *)"bad_idx", size2D(F_32, 1u, 1u)};
        NnMatmulOpConfig badCfg{};
        badCfg.activeExpertIndexesBufferIndex = 0u;
        badCfg.view = 0u;
        badCfg.aView = NnTensorView{1u, 0u, 32u, 0u, 1u};
        badCfg.cView = NnTensorView{0u, 0u, 2u, 0u, 1u};
        NnOpConfig badOp{};
        badOp.code = OP_MATMUL;
        badOp.name = (char *)"bad_q80q40_unaligned";
        badOp.input = pointerBatchConfig(SRC_PIPE, 0u);
        badOp.output = pointerBatchConfig(SRC_PIPE, 1u);
        badOp.weightSize = size2D(F_Q40, 32u, 2u);
        badOp.config = (NnByte *)&badCfg;
        badOp.configSize = sizeof(badCfg);
        NnSegmentConfig badSegment{};
        badSegment.nOps = 1u;
        badSegment.ops = &badOp;
        NnNetConfig badNet{};
        badNet.nBatches = 1u;
        badNet.nNodes = 1u;
        badNet.nPipes = 2u;
        badNet.pipes = badPipes;
        NnNodeConfig badNode{};
        badNode.nodeIndex = 0u;
        badNode.nBuffers = 1u;
        badNode.buffers = badBuffers;
        badNode.nSegments = 1u;
        badNode.segments = &badSegment;
        NnNetExecution badExecution(1u, &badNet);
        NnCudaDevice badDevice(gpuIndex, &badNet, &badNode, &badExecution, nullptr);
        bool rejected = false;
        try {
            std::unique_ptr<NnDeviceSegment> badCreated(badDevice.createSegment(0u));
        } catch (const std::exception &) {
            rejected = true;
        }
        if (!rejected) throw std::runtime_error("CUDA Q80xQ40 unaligned matmul was not rejected at segment creation");
        std::printf("CUDA Q80xQ40 block-alignment rejection at segment creation: ok\n");
    }

    std::printf("CUDA PR7 Q80xQ40 custom matmul tests: ok\n");
}

static void runPr8MultiheadAttentionTest(NnUint gpuIndex) {
    const NnUint maxBatch = 128u;
    const NnUint prefillTokens = 128u;
    const NnUint decodeTokens = 32u;
    const NnUint seqLen = prefillTokens + decodeTokens;
    const NnUint nHeads = 8u;
    const NnUint nHeads0 = 4u;
    const NnUint nKvHeads = 2u;
    const NnUint headDim = 8u;
    const NnUint qStart = 4u * headDim;
    const NnUint qSliceD0 = nHeads0 * headDim;
    const NnUint qStride = nHeads * headDim + 16u;
    const NnUint kvStart = 1u * headDim;
    const NnUint kvDim0 = headDim;
    const NnUint kvStride = nKvHeads * headDim + 8u;
    const float sentinel = -123.0f;

    NnPipeConfig pipes[4];
    pipes[0] = {(char *)"mha_out", size2D(F_32, maxBatch, qSliceD0)};
    pipes[1] = {(char *)"mha_position", size2D(F_32, maxBatch, 1u)};
    pipes[2] = {(char *)"mha_k_in", size2D(F_32, maxBatch, kvDim0)};
    pipes[3] = {(char *)"mha_v_in", size2D(F_32, maxBatch, kvDim0)};

    NnBufferConfig buffers[4];
    buffers[0] = {(char *)"mha_query", size2D(F_32, maxBatch, qStride)};
    buffers[1] = {(char *)"mha_key_cache", size1D(F_32, seqLen * kvStride)};
    buffers[2] = {(char *)"mha_value_cache", size1D(F_32, seqLen * kvStride)};
    buffers[3] = {(char *)"mha_att", size1D(F_32, maxBatch * nHeads0 * seqLen)};

    NnShiftOpCodeConfig shiftKCfg{1u, kvStart, kvStride, headDim};
    NnShiftOpCodeConfig shiftVCfg{1u, kvStart, kvStride, headDim};
    NnMultiHeadAttOpConfig mhaCfg{
        nHeads,
        nHeads0,
        nKvHeads,
        headDim,
        seqLen,
        qSliceD0,
        kvDim0,
        qStart,
        qStride,
        kvStart,
        kvStride,
        1u,
        0u,
        1u,
        2u,
        3u};

    NnOpConfig ops[3];
    std::memset(ops, 0, sizeof(ops));
    ops[0].code = OP_SHIFT; ops[0].name = (char *)"mha_shift_k"; ops[0].index = 0u;
    ops[0].input = pointerBatchConfig(SRC_PIPE, 2u); ops[0].output = pointerRawConfig(SRC_BUFFER, 1u);
    ops[0].weightSize = size0(); ops[0].config = (NnByte *)&shiftKCfg; ops[0].configSize = sizeof(shiftKCfg);
    ops[1].code = OP_SHIFT; ops[1].name = (char *)"mha_shift_v"; ops[1].index = 1u;
    ops[1].input = pointerBatchConfig(SRC_PIPE, 3u); ops[1].output = pointerRawConfig(SRC_BUFFER, 2u);
    ops[1].weightSize = size0(); ops[1].config = (NnByte *)&shiftVCfg; ops[1].configSize = sizeof(shiftVCfg);
    ops[2].code = OP_MULTIHEAD_ATT; ops[2].name = (char *)"mha"; ops[2].index = 2u;
    ops[2].input = pointerBatchConfig(SRC_PIPE, 0u); ops[2].output = pointerBatchConfig(SRC_PIPE, 0u);
    ops[2].weightSize = size0(); ops[2].config = (NnByte *)&mhaCfg; ops[2].configSize = sizeof(mhaCfg);

    NnSegmentConfig segments[1];
    segments[0].nOps = 3u;
    segments[0].ops = ops;
    segments[0].nSyncs = 0u;
    segments[0].syncs = nullptr;

    NnNetConfig netConfig{};
    netConfig.nBatches = maxBatch;
    netConfig.nNodes = 1u;
    netConfig.nPipes = 4u;
    netConfig.pipes = pipes;
    netConfig.nPreSyncs = 0u;
    netConfig.preSyncs = nullptr;

    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u;
    nodeConfig.nBuffers = 4u;
    nodeConfig.buffers = buffers;
    nodeConfig.nSegments = 1u;
    nodeConfig.segments = segments;

    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(maxBatch);
    NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, &execution, nullptr);
    std::unique_ptr<NnCudaDeviceSegment> segment((NnCudaDeviceSegment *)device.createSegment(0u));

    std::vector<float> query(buffers[0].size.length, sentinel);
    std::vector<float> keyExpected(buffers[1].size.length, sentinel);
    std::vector<float> valueExpected(buffers[2].size.length, sentinel);
    std::vector<float> keyInitial = keyExpected;
    std::vector<float> valueInitial = valueExpected;
    std::vector<float> positions(maxBatch, 0.0f);
    std::vector<float> kIn(pipes[2].size.length, 0.0f);
    std::vector<float> vIn(pipes[3].size.length, 0.0f);
    std::vector<float> outInitial(pipes[0].size.length, sentinel);
    std::vector<float> expectedOut(pipes[0].size.length, sentinel);
    std::vector<float> gotOut(pipes[0].size.length, 0.0f);

    device.writeBuffer(1u, (const NnByte *)keyInitial.data(), 0u, buffers[1].size.nBytes);
    device.writeBuffer(2u, (const NnByte *)valueInitial.data(), 0u, buffers[2].size.nBytes);
    std::memcpy(execution.pipes[0], outInitial.data(), pipes[0].size.nBytes);

    for (NnUint y = 0u; y < prefillTokens; ++y) {
        positions[y] = (float)y;
        for (NnUint i = 0u; i < qStride; ++i) {
            const int v = (int)((y * 31u + i * 7u + 3u) % 67u) - 33;
            query[y * qStride + i] = (float)v * 0.013f;
        }
        for (NnUint i = 0u; i < kvDim0; ++i) {
            const float k = (float)((int)((y * 19u + i * 5u + 11u) % 53u) - 26) * 0.017f;
            const float v = (float)((int)((y * 23u + i * 3u + 17u) % 59u) - 29) * 0.015f;
            kIn[y * kvDim0 + i] = k;
            vIn[y * kvDim0 + i] = v;
            keyExpected[y * kvStride + kvStart + i] = k;
            valueExpected[y * kvStride + kvStart + i] = v;
        }
    }
    std::memcpy(execution.pipes[1], positions.data(), pipes[1].size.nBytes);
    std::memcpy(execution.pipes[2], kIn.data(), pipes[2].size.nBytes);
    std::memcpy(execution.pipes[3], vIn.data(), pipes[3].size.nBytes);
    device.writeBuffer(0u, (const NnByte *)query.data(), 0u, buffers[0].size.nBytes);

    expectedOut = outInitial;
    applyMultiheadAttExpected(expectedOut, pipes[0].size, query, keyExpected, valueExpected, positions, mhaCfg, prefillTokens);
    segment->forward(0u, 1u, 0u, prefillTokens);
    std::memcpy(gotOut.data(), execution.pipes[0], pipes[0].size.nBytes);
    expectF32Near("CUDA MULTIHEAD_ATT prefill oracle", gotOut, expectedOut, 2.0e-4f);
    expectAllFinite("CUDA MULTIHEAD_ATT prefill output finite", gotOut);

    std::vector<float> gotKey(buffers[1].size.length, 0.0f);
    std::vector<float> gotValue(buffers[2].size.length, 0.0f);
    device.readBuffer(1u, (NnByte *)gotKey.data(), 0u, buffers[1].size.nBytes);
    device.readBuffer(2u, (NnByte *)gotValue.data(), 0u, buffers[2].size.nBytes);
    expectF32Near("CUDA MULTIHEAD_ATT KV prefill key cache", gotKey, keyExpected, 1.0e-6f);
    expectF32Near("CUDA MULTIHEAD_ATT KV prefill value cache", gotValue, valueExpected, 1.0e-6f);

    for (NnUint step = 0u; step < decodeTokens; ++step) {
        const NnUint pos = prefillTokens + step;
        std::fill(positions.begin(), positions.end(), 0.0f);
        positions[0] = (float)pos;
        std::fill(kIn.begin(), kIn.end(), 0.0f);
        std::fill(vIn.begin(), vIn.end(), 0.0f);
        for (NnUint i = 0u; i < qStride; ++i) {
            const int v = (int)((pos * 37u + i * 11u + 5u) % 71u) - 35;
            query[i] = (float)v * 0.012f;
        }
        for (NnUint i = 0u; i < kvDim0; ++i) {
            const float k = (float)((int)((pos * 13u + i * 7u + 19u) % 61u) - 30) * 0.014f;
            const float v = (float)((int)((pos * 17u + i * 5u + 23u) % 73u) - 36) * 0.011f;
            kIn[i] = k;
            vIn[i] = v;
            keyExpected[pos * kvStride + kvStart + i] = k;
            valueExpected[pos * kvStride + kvStart + i] = v;
        }
        std::memcpy(execution.pipes[0], outInitial.data(), pipes[0].size.nBytes);
        std::memcpy(execution.pipes[1], positions.data(), pipes[1].size.nBytes);
        std::memcpy(execution.pipes[2], kIn.data(), pipes[2].size.nBytes);
        std::memcpy(execution.pipes[3], vIn.data(), pipes[3].size.nBytes);
        device.writeBuffer(0u, (const NnByte *)query.data(), 0u, getBytes(F_32, qStride));

        expectedOut = outInitial;
        applyMultiheadAttExpected(expectedOut, pipes[0].size, query, keyExpected, valueExpected, positions, mhaCfg, 1u);
        segment->forward(0u, 1u, 0u, 1u);
        std::memcpy(gotOut.data(), execution.pipes[0], pipes[0].size.nBytes);
        expectF32Near("CUDA MULTIHEAD_ATT decode oracle", gotOut, expectedOut, 2.0e-4f);
        expectAllFinite("CUDA MULTIHEAD_ATT decode output finite", gotOut);
    }

    device.readBuffer(1u, (NnByte *)gotKey.data(), 0u, buffers[1].size.nBytes);
    device.readBuffer(2u, (NnByte *)gotValue.data(), 0u, buffers[2].size.nBytes);
    expectF32Near("CUDA MULTIHEAD_ATT KV prefill+decode key cache", gotKey, keyExpected, 1.0e-6f);
    expectF32Near("CUDA MULTIHEAD_ATT KV prefill+decode value cache", gotValue, valueExpected, 1.0e-6f);
    std::printf("CUDA PR8 multihead attention tests: ok\n");
}

static void runPr9Qwen3MoeChainTest(NnUint gpuIndex) {
    const NnUint nBatches = 3u;
    const NnUint nExperts = 5u;
    const NnUint k = 2u;
    const NnUint inDim = 64u;
    const NnUint hiddenDim = 64u;
    const NnUint outDim = 4u;

    NnPipeConfig pipes[3];
    pipes[0] = {(char *)"moe_y", size2D(F_32, nBatches, inDim)};
    pipes[1] = {(char *)"moe_gate_logits", size2D(F_32, nBatches, nExperts)};
    pipes[2] = {(char *)"moe_out", size2D(F_32, nBatches, outDim)};

    NnBufferConfig buffers[8];
    buffers[0] = {(char *)"act_exp_ix", size2D(F_32, nBatches, k)};
    buffers[1] = {(char *)"moe_yq", size3D(F_Q80, k, nBatches, inDim)};
    buffers[2] = {(char *)"moe_s", size3D(F_32, k, nBatches, 1u)};
    buffers[3] = {(char *)"moe_w1", size3D(F_32, k, nBatches, hiddenDim)};
    buffers[4] = {(char *)"moe_w3", size3D(F_32, k, nBatches, hiddenDim)};
    buffers[5] = {(char *)"moe_dq", size3D(F_Q80, k, nBatches, hiddenDim)};
    buffers[6] = {(char *)"moe_w2", size3D(F_32, k, nBatches, outDim)};
    buffers[7] = {(char *)"unused", size1D(F_32, 1u)};

    NnRepeatZOpCodeConfig repeatCfg{};
    NnSoftmaxOpCodeConfig softmaxCfg{};
    NnMoeGateOpCodeConfig gateCfg{k, 1u, 0u};
    NnMatmulOpConfig w1Cfg{};
    w1Cfg.nExperts = nExperts;
    w1Cfg.nActiveExperts = k;
    w1Cfg.activeExpertIndexesBufferIndex = 0u;
    NnMatmulOpConfig w3Cfg = w1Cfg;
    NnSiluOpCodeConfig siluCfg{};
    NnMulOpCodeConfig mulCfg{4u};
    NnCastOpCodeConfig castCfg{};
    NnMatmulOpConfig w2Cfg{};
    w2Cfg.nExperts = nExperts;
    w2Cfg.nActiveExperts = k;
    w2Cfg.activeExpertIndexesBufferIndex = 0u;
    NnScaleOpCodeConfig scaleCfg{2u};
    NnMergeSumOpCodeConfig mergeCfg{};

    NnOpConfig ops[11];
    std::memset(ops, 0, sizeof(ops));
    ops[0].code = OP_REPEAT_Z; ops[0].name = (char *)"moe_repeat_z"; ops[0].index = 0u;
    ops[0].input = pointerBatchConfig(SRC_PIPE, 0u); ops[0].output = pointerBatchConfig(SRC_BUFFER, 1u);
    ops[0].weightSize = size0(); ops[0].config = (NnByte *)&repeatCfg; ops[0].configSize = sizeof(repeatCfg);
    ops[1].code = OP_SOFTMAX; ops[1].name = (char *)"moe_softmax"; ops[1].index = 1u;
    ops[1].input = pointerBatchConfig(SRC_PIPE, 1u); ops[1].output = pointerBatchConfig(SRC_PIPE, 1u);
    ops[1].weightSize = size0(); ops[1].config = (NnByte *)&softmaxCfg; ops[1].configSize = sizeof(softmaxCfg);
    ops[2].code = OP_MOE_GATE; ops[2].name = (char *)"moe_gate"; ops[2].index = 2u;
    ops[2].input = pointerBatchConfig(SRC_PIPE, 1u); ops[2].output = pointerBatchConfig(SRC_BUFFER, 2u);
    ops[2].weightSize = size0(); ops[2].config = (NnByte *)&gateCfg; ops[2].configSize = sizeof(gateCfg);
    ops[3].code = OP_MATMUL; ops[3].name = (char *)"moe_w1"; ops[3].index = 3u;
    ops[3].input = pointerBatchConfig(SRC_BUFFER, 1u); ops[3].output = pointerBatchConfig(SRC_BUFFER, 3u);
    ops[3].weightSize = size3D(F_Q40, nExperts, inDim, hiddenDim); ops[3].config = (NnByte *)&w1Cfg; ops[3].configSize = sizeof(w1Cfg);
    ops[4].code = OP_MATMUL; ops[4].name = (char *)"moe_w3"; ops[4].index = 4u;
    ops[4].input = pointerBatchConfig(SRC_BUFFER, 1u); ops[4].output = pointerBatchConfig(SRC_BUFFER, 4u);
    ops[4].weightSize = size3D(F_Q40, nExperts, inDim, hiddenDim); ops[4].config = (NnByte *)&w3Cfg; ops[4].configSize = sizeof(w3Cfg);
    ops[5].code = OP_SILU; ops[5].name = (char *)"moe_silu"; ops[5].index = 5u;
    ops[5].input = pointerBatchConfig(SRC_BUFFER, 3u); ops[5].output = pointerBatchConfig(SRC_BUFFER, 3u);
    ops[5].weightSize = size0(); ops[5].config = (NnByte *)&siluCfg; ops[5].configSize = sizeof(siluCfg);
    ops[6].code = OP_MUL; ops[6].name = (char *)"moe_mul"; ops[6].index = 6u;
    ops[6].input = pointerBatchConfig(SRC_BUFFER, 3u); ops[6].output = pointerBatchConfig(SRC_BUFFER, 3u);
    ops[6].weightSize = size0(); ops[6].config = (NnByte *)&mulCfg; ops[6].configSize = sizeof(mulCfg);
    ops[7].code = OP_CAST; ops[7].name = (char *)"moe_cast_q80"; ops[7].index = 7u;
    ops[7].input = pointerBatchConfig(SRC_BUFFER, 3u); ops[7].output = pointerBatchConfig(SRC_BUFFER, 5u);
    ops[7].weightSize = size0(); ops[7].config = (NnByte *)&castCfg; ops[7].configSize = sizeof(castCfg);
    ops[8].code = OP_MATMUL; ops[8].name = (char *)"moe_w2"; ops[8].index = 8u;
    ops[8].input = pointerBatchConfig(SRC_BUFFER, 5u); ops[8].output = pointerBatchConfig(SRC_BUFFER, 6u);
    ops[8].weightSize = size3D(F_Q40, nExperts, hiddenDim, outDim); ops[8].config = (NnByte *)&w2Cfg; ops[8].configSize = sizeof(w2Cfg);
    ops[9].code = OP_SCALE; ops[9].name = (char *)"moe_scale"; ops[9].index = 9u;
    ops[9].input = pointerBatchConfig(SRC_BUFFER, 6u); ops[9].output = pointerBatchConfig(SRC_BUFFER, 6u);
    ops[9].weightSize = size0(); ops[9].config = (NnByte *)&scaleCfg; ops[9].configSize = sizeof(scaleCfg);
    ops[10].code = OP_MERGE_SUM; ops[10].name = (char *)"moe_merge_sum"; ops[10].index = 10u;
    ops[10].input = pointerBatchConfig(SRC_BUFFER, 6u); ops[10].output = pointerBatchConfig(SRC_PIPE, 2u);
    ops[10].weightSize = size0(); ops[10].config = (NnByte *)&mergeCfg; ops[10].configSize = sizeof(mergeCfg);

    NnSegmentConfig segments[1];
    segments[0].nOps = 11u;
    segments[0].ops = ops;
    segments[0].nSyncs = 0u;
    segments[0].syncs = nullptr;

    NnNetConfig netConfig{};
    netConfig.nBatches = nBatches;
    netConfig.nNodes = 1u;
    netConfig.nPipes = 3u;
    netConfig.pipes = pipes;
    netConfig.nPreSyncs = 0u;
    netConfig.preSyncs = nullptr;

    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u;
    nodeConfig.nBuffers = 8u;
    nodeConfig.buffers = buffers;
    nodeConfig.nSegments = 1u;
    nodeConfig.segments = segments;

    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(nBatches);
    NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, &execution, nullptr);
    std::unique_ptr<NnCudaDeviceSegment> segment((NnCudaDeviceSegment *)device.createSegment(0u));

    std::vector<float> input = qPattern(pipes[0].size.length, 0u, 0.017f, -0.05f);
    std::vector<float> gateLogits(pipes[1].size.length, 0.0f);
    const float rawGate[nBatches][nExperts] = {
        {1.7f, -0.2f, 0.9f, 2.4f, 0.1f},
        {-0.5f, 1.3f, 2.1f, 0.4f, 1.8f},
        {0.2f, 2.8f, -0.7f, 1.6f, 0.9f}
    };
    for (NnUint y = 0u; y < nBatches; ++y)
        for (NnUint x = 0u; x < nExperts; ++x)
            gateLogits[f32Index(pipes[1].size, 0u, y, x)] = rawGate[y][x];
    std::vector<float> outInitial(pipes[2].size.length, -77.0f);

    std::memcpy(execution.pipes[0], input.data(), pipes[0].size.nBytes);
    std::memcpy(execution.pipes[1], gateLogits.data(), pipes[1].size.nBytes);
    std::memcpy(execution.pipes[2], outInitial.data(), pipes[2].size.nBytes);

    std::vector<NnBlockQ40> w1(ops[3].weightSize.length / Q40_BLOCK_SIZE);
    std::vector<NnBlockQ40> w3(ops[4].weightSize.length / Q40_BLOCK_SIZE);
    std::vector<NnBlockQ40> w2(ops[8].weightSize.length / Q40_BLOCK_SIZE);
    std::vector<float> w1F = qPattern(ops[3].weightSize.length, 0u, 0.019f, 0.03f);
    std::vector<float> w3F = qPattern(ops[4].weightSize.length, 3u, 0.015f, -0.01f);
    std::vector<float> w2F = qPattern(ops[8].weightSize.length, 2u, 0.013f, 0.02f);
    quantizeF32toQ40(w1F.data(), w1.data(), (NnUint)w1F.size(), 1u, 0u);
    quantizeF32toQ40(w3F.data(), w3.data(), (NnUint)w3F.size(), 1u, 0u);
    quantizeF32toQ40(w2F.data(), w2.data(), (NnUint)w2F.size(), 1u, 0u);
    segment->loadWeight(3u, 0u, ops[3].weightSize.nBytes, (NnByte *)w1.data());
    segment->loadWeight(4u, 0u, ops[4].weightSize.nBytes, (NnByte *)w3.data());
    segment->loadWeight(8u, 0u, ops[8].weightSize.nBytes, (NnByte *)w2.data());

    std::vector<float> expectedGate = gateLogits;
    applySoftmaxExpected(expectedGate, pipes[1].size, nBatches, 0u, nExperts, 1u);
    std::vector<float> expectedIdx(buffers[0].size.length, 0.0f);
    std::vector<float> expectedScale(buffers[2].size.length, 0.0f);
    applyMoeGateExpected(expectedGate, pipes[1].size, k, 1u, expectedScale, buffers[2].size, expectedIdx, buffers[0].size.x, nBatches);

    std::vector<NnBlockQ80> expectedYq(buffers[1].size.length / Q80_BLOCK_SIZE);
    for (NnUint y = 0u; y < nBatches; ++y) {
        NnBlockQ80 row[inDim / Q80_BLOCK_SIZE];
        quantizeF32toQ80(&input[f32Index(pipes[0].size, 0u, y, 0u)], row, inDim, 1u, 0u);
        for (NnUint z = 0u; z < k; ++z) {
            std::memcpy(
                &expectedYq[q80Index(buffers[1].size, z, y, 0u)],
                row,
                sizeof(row));
        }
    }

    std::vector<float> expectedW1(buffers[3].size.length, 0.0f);
    std::vector<float> expectedW3(buffers[4].size.length, 0.0f);
    applyMatmulQ80Q40Expected(expectedW1, buffers[3].size, expectedYq, buffers[1].size, w1, ops[3].weightSize, w1Cfg, expectedIdx, buffers[0].size.x, nBatches);
    applyMatmulQ80Q40Expected(expectedW3, buffers[4].size, expectedYq, buffers[1].size, w3, ops[4].weightSize, w3Cfg, expectedIdx, buffers[0].size.x, nBatches);
    for (NnUint z = 0u; z < k; ++z)
        for (NnUint y = 0u; y < nBatches; ++y)
            for (NnUint x = 0u; x < hiddenDim; ++x) {
                const NnSize idx = f32Index(buffers[3].size, z, y, x);
                expectedW1[idx] = expectedW1[idx] / (1.0f + std::exp(-expectedW1[idx])) * expectedW3[idx];
            }

    std::vector<NnBlockQ80> expectedDq(buffers[5].size.length / Q80_BLOCK_SIZE);
    for (NnUint z = 0u; z < k; ++z)
        for (NnUint y = 0u; y < nBatches; ++y)
            quantizeF32toQ80(
                &expectedW1[f32Index(buffers[3].size, z, y, 0u)],
                &expectedDq[q80Index(buffers[5].size, z, y, 0u)],
                hiddenDim,
                1u,
                0u);

    std::vector<float> expectedW2(buffers[6].size.length, 0.0f);
    applyMatmulQ80Q40Expected(expectedW2, buffers[6].size, expectedDq, buffers[5].size, w2, ops[8].weightSize, w2Cfg, expectedIdx, buffers[0].size.x, nBatches);
    for (NnUint z = 0u; z < k; ++z)
        for (NnUint y = 0u; y < nBatches; ++y)
            for (NnUint x = 0u; x < outDim; ++x)
                expectedW2[f32Index(buffers[6].size, z, y, x)] *= expectedScale[f32Index(buffers[2].size, z, y, 0u)];

    std::vector<float> expectedOut(pipes[2].size.length, 0.0f);
    for (NnUint y = 0u; y < nBatches; ++y)
        for (NnUint x = 0u; x < outDim; ++x)
            for (NnUint z = 0u; z < k; ++z)
                expectedOut[f32Index(pipes[2].size, 0u, y, x)] += expectedW2[f32Index(buffers[6].size, z, y, x)];

    segment->forward(0u, 1u, 0u, nBatches);

    std::vector<float> gotIdx(expectedIdx.size(), 0.0f);
    std::vector<float> gotScale(expectedScale.size(), 0.0f);
    std::vector<float> gotOut(expectedOut.size(), 0.0f);
    device.readBuffer(0u, (NnByte *)gotIdx.data(), 0u, buffers[0].size.nBytes);
    device.readBuffer(2u, (NnByte *)gotScale.data(), 0u, buffers[2].size.nBytes);
    std::memcpy(gotOut.data(), execution.pipes[2], pipes[2].size.nBytes);

    expectF32Near("CUDA MOE_GATE active expert indexes oracle", gotIdx, expectedIdx, 0.0f);
    expectF32Near("CUDA MOE_GATE top-k weights oracle", gotScale, expectedScale, 1.0e-6f);
    expectF32NearAbsRel("CUDA Qwen3-MoE repeat/gate/expert/scale/merge chain oracle", gotOut, expectedOut, 3.0e-3f, 1.5e-2f);
    expectAllFinite("CUDA Qwen3-MoE chain output finite", gotOut);
    std::printf("CUDA PR9 Qwen3-MoE gate and expert chain tests: ok\n");
}

class InspectSync : public NnNodeSynchronizer {
public:
    NnNetExecution *execution;
    NnSize3D pipeSize;
    std::vector<float> expected;
    bool inspected;
    InspectSync(NnNetExecution *execution, const NnSize3D &pipeSize, const std::vector<float> &expected)
        : execution(execution), pipeSize(pipeSize), expected(expected), inspected(false) {}
    void sync(NnUint segmentIndex, NnUint nThreads, NnUint threadIndex) override {
        (void)nThreads;
        if (threadIndex != 0u || segmentIndex != 0u) return;
        std::vector<float> got(expected.size(), 0.0f);
        std::memcpy(got.data(), execution->pipes[1], pipeSize.nBytes);
        expectF32Near("CUDA PR10 segment output visible before host sync", got, expected, 0.0f);
        inspected = true;
    }
};

static void initSplit(NnDimSplit &split, const std::vector<NnUint> &starts, const std::vector<NnUint> &lengths) {
    split.starts = new NnUint[starts.size()];
    split.lengths = new NnUint[lengths.size()];
    for (size_t i = 0u; i < starts.size(); ++i) split.starts[i] = starts[i];
    for (size_t i = 0u; i < lengths.size(); ++i) split.lengths[i] = lengths[i];
}

static void initTwoNodePlan(NnUnevenPartitionPlan &plan) {
    plan.nNodes = 2u;
    plan.nStages = 1u;
    plan.stages = new NnStageConfig[1];
    plan.stages[0].stageIndex = 0u;
    plan.stages[0].startLayer = 0u;
    plan.stages[0].endLayer = 1u;
    plan.stages[0].nLayers = 1u;
    plan.stages[0].rootNodeIndex = 0u;
    plan.stages[0].nNodes = 2u;
    plan.stages[0].nodeIndices = new NnUint[2]{0u, 1u};
    initSplit(plan.headSplit, {0u, 2u}, {2u, 2u});
    initSplit(plan.kvHeadSplit, {0u, 2u}, {2u, 2u});
    initSplit(plan.headComputeSplit, {0u, 2u}, {2u, 2u});
    initSplit(plan.kvHeadComputeSplit, {0u, 2u}, {2u, 2u});
    initSplit(plan.vocabSplit, {0u, 8u}, {8u, 8u});
    initSplit(plan.ffnSplit, {0u, 4u}, {4u, 4u});
    initSplit(plan.dimSplit, {0u, 8u}, {8u, 8u});
}

static void runPr10StaticMixedExecutorTest(NnUint gpuIndex) {
    const NnUint nBatches = 2u;
    NnPipeConfig pipes[3];
    pipes[0] = {(char *)"mixed_in", size2D(F_32, nBatches, 4u)};
    pipes[1] = {(char *)"mixed_mid", size2D(F_32, nBatches, 4u)};
    pipes[2] = {(char *)"mixed_out", size2D(F_32, nBatches, 4u)};

    NnCastOpCodeConfig castCfg0{};
    NnCastOpCodeConfig castCfg1{};
    NnOpConfig ops0[1]{};
    ops0[0].code = OP_CAST; ops0[0].name = (char *)"cuda_cast"; ops0[0].index = 0u;
    ops0[0].input = pointerBatchConfig(SRC_PIPE, 0u); ops0[0].output = pointerBatchConfig(SRC_PIPE, 1u);
    ops0[0].weightSize = size0(); ops0[0].config = (NnByte *)&castCfg0; ops0[0].configSize = sizeof(castCfg0);
    NnSyncConfig sync0[1] = {{1u, SYNC_WITH_ROOT}};

    NnOpConfig ops1[1]{};
    ops1[0].code = OP_CAST; ops1[0].name = (char *)"cpu_cast"; ops1[0].index = 0u;
    ops1[0].input = pointerBatchConfig(SRC_PIPE, 1u); ops1[0].output = pointerBatchConfig(SRC_PIPE, 2u);
    ops1[0].weightSize = size0(); ops1[0].config = (NnByte *)&castCfg1; ops1[0].configSize = sizeof(castCfg1);

    NnSegmentConfig segments[2];
    segments[0].nOps = 1u; segments[0].ops = ops0; segments[0].nSyncs = 1u; segments[0].syncs = sync0;
    segments[1].nOps = 1u; segments[1].ops = ops1; segments[1].nSyncs = 0u; segments[1].syncs = nullptr;

    NnNetConfig netConfig{};
    netConfig.nBatches = nBatches;
    netConfig.nNodes = 2u;
    netConfig.nPipes = 3u;
    netConfig.pipes = pipes;
    netConfig.nPreSyncs = 0u;
    netConfig.preSyncs = nullptr;

    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u;
    nodeConfig.nBuffers = 0u;
    nodeConfig.buffers = nullptr;
    nodeConfig.nSegments = 2u;
    nodeConfig.segments = segments;

    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(nBatches);
    std::vector<float> input = f32Pattern(pipes[0].size.length, 0.125f, -1.0f);
    std::memcpy(execution.pipes[0], input.data(), pipes[0].size.nBytes);

    InspectSync sync(&execution, pipes[1].size, input);
    std::vector<NnExecutorDevice> devices;
    devices.push_back(NnExecutorDevice(new NnCudaDevice(gpuIndex, &netConfig, &nodeConfig, &execution, nullptr), 0, 0));
    devices.push_back(NnExecutorDevice(new NnCpuDevice(&netConfig, &nodeConfig, &execution, nullptr), -1, -1));
    NnExecutor executor(&netConfig, &nodeConfig, &devices, &execution, &sync, false);
    executor.forward();

    if (!sync.inspected) throw std::runtime_error("CUDA PR10 sync inspection did not run");
    std::vector<float> got(input.size(), 0.0f);
    std::memcpy(got.data(), execution.pipes[2], pipes[2].size.nBytes);
    expectF32Near("CUDA PR10 CPU/CUDA mixed segment output", got, input, 0.0f);
    std::printf("CUDA PR10 static mixed executor host-pipe semantics: ok\n");
}

static void runPr11PlanRefreshTest(NnUint gpuIndex) {
    const NnUint nBatches = 1u;
    NnPipeConfig pipes[3];
    pipes[0] = {(char *)"pos", size2D(F_32, nBatches, 1u)};
    pipes[1] = {(char *)"plan", size2D(F_32, nBatches, 8u)};
    pipes[2] = {(char *)"dummy", size2D(F_32, nBatches, 8u)};

    NnBufferConfig buffers[6];
    buffers[0] = {(char *)"query", size2D(F_32, nBatches, 32u)};
    buffers[1] = {(char *)"key", size2D(F_32, 4u, 32u)};
    buffers[2] = {(char *)"value", size2D(F_32, 4u, 32u)};
    buffers[3] = {(char *)"att", size1D(F_32, 64u)};
    buffers[4] = {(char *)"mul", size2D(F_32, nBatches, 8u)};
    buffers[5] = {(char *)"inv", size2D(F_32, nBatches, 4u)};

    NnPlanBarrierOpCodeConfig barrierCfg{0u, 1u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 1u, 1u, PLAN_CMD_KIND_BOTH, 2u, 0u};
    NnPlanApplyOpCodeConfig applyCfg{1u, 0u};
    NnOpConfig planOps[2]{};
    planOps[0].code = OP_PLAN_BARRIER; planOps[0].name = (char *)"plan_barrier"; planOps[0].index = 0u;
    planOps[0].input = pointerBatchConfig(SRC_PIPE, 0u); planOps[0].output = pointerBatchConfig(SRC_PIPE, 1u);
    planOps[0].weightSize = size0(); planOps[0].config = (NnByte *)&barrierCfg; planOps[0].configSize = sizeof(barrierCfg);
    planOps[1].code = OP_PLAN_APPLY; planOps[1].name = (char *)"plan_apply"; planOps[1].index = 0u;
    planOps[1].input = pointerBatchConfig(SRC_PIPE, 1u); planOps[1].output = pointerBatchConfig(SRC_PIPE, 1u);
    planOps[1].weightSize = size0(); planOps[1].config = (NnByte *)&applyCfg; planOps[1].configSize = sizeof(applyCfg);

    NnMultiHeadAttOpConfig mhaCfg{4u, 2u, 4u, 8u, 4u, 16u, 16u, 0u, 16u, 0u, 16u, 0u, 0u, 1u, 2u, 3u};
    NnShiftOpCodeConfig shiftCfg{0u, 0u, 32u, 8u};
    NnMatmulOpConfig rowCfg{}; rowCfg.view = 1u; rowCfg.outSliceTag = NN_SLICE_FFN; rowCfg.outStartUnit = 1u; rowCfg.cView = NnTensorView{0u, 0u, 1u, 0u, 1u};
    NnMatmulOpConfig colCfg{}; colCfg.view = 2u; colCfg.inSliceTag = NN_SLICE_FFN; colCfg.inStartUnit = 1u; colCfg.aView = NnTensorView{0u, 0u, 1u, 0u, 1u};
    NnMulOpCodeConfig mulCfg{4u, NnTensorView{0u, 0u, 4u, 0u, 1u}};
    NnInvRmsOpConfig invCfg{1.0e-5f, 2u, NnTensorView{}};
    NnRmsNormOpConfig rmsCfg{5u, 2u, NnTensorView{}};
    NnOpConfig refreshOps[7]{};
    refreshOps[0].code = OP_MULTIHEAD_ATT; refreshOps[0].name = (char *)"mha"; refreshOps[0].index = 0u;
    refreshOps[0].input = pointerBatchedSliceConfigTagged(SRC_BUFFER, 0u, NN_SLICE_HEAD); refreshOps[0].output = pointerBatchedSliceConfigTagged(SRC_PIPE, 2u, NN_SLICE_HEAD);
    refreshOps[0].weightSize = size0(); refreshOps[0].config = (NnByte *)&mhaCfg; refreshOps[0].configSize = sizeof(mhaCfg);
    refreshOps[1].code = OP_SHIFT; refreshOps[1].name = (char *)"shift"; refreshOps[1].index = 0u;
    refreshOps[1].input = pointerBatchConfig(SRC_PIPE, 2u); refreshOps[1].output = pointerRawConfig(SRC_BUFFER, 1u);
    refreshOps[1].weightSize = size0(); refreshOps[1].config = (NnByte *)&shiftCfg; refreshOps[1].configSize = sizeof(shiftCfg);
    refreshOps[2].code = OP_MATMUL; refreshOps[2].name = (char *)"row_mm"; refreshOps[2].index = 0u;
    refreshOps[2].input = pointerBatchConfig(SRC_PIPE, 2u); refreshOps[2].output = pointerBatchConfig(SRC_PIPE, 2u);
    refreshOps[2].weightSize = size2D(F_32, 8u, 8u); refreshOps[2].config = (NnByte *)&rowCfg; refreshOps[2].configSize = sizeof(rowCfg);
    refreshOps[3].code = OP_MATMUL; refreshOps[3].name = (char *)"col_mm"; refreshOps[3].index = 0u;
    refreshOps[3].input = pointerBatchConfig(SRC_PIPE, 2u); refreshOps[3].output = pointerBatchConfig(SRC_PIPE, 2u);
    refreshOps[3].weightSize = size2D(F_32, 8u, 8u); refreshOps[3].config = (NnByte *)&colCfg; refreshOps[3].configSize = sizeof(colCfg);
    refreshOps[4].code = OP_MUL; refreshOps[4].name = (char *)"mul"; refreshOps[4].index = 0u;
    refreshOps[4].input = pointerBatchConfig(SRC_PIPE, 2u); refreshOps[4].output = pointerBatchConfig(SRC_PIPE, 2u);
    refreshOps[4].weightSize = size0(); refreshOps[4].config = (NnByte *)&mulCfg; refreshOps[4].configSize = sizeof(mulCfg);
    refreshOps[5].code = OP_INV_RMS; refreshOps[5].name = (char *)"inv"; refreshOps[5].index = 0u;
    refreshOps[5].input = pointerBatchConfig(SRC_PIPE, 2u); refreshOps[5].output = pointerBatchConfig(SRC_BUFFER, 5u);
    refreshOps[5].weightSize = size0(); refreshOps[5].config = (NnByte *)&invCfg; refreshOps[5].configSize = sizeof(invCfg);
    refreshOps[6].code = OP_RMS_NORM; refreshOps[6].name = (char *)"rms"; refreshOps[6].index = 0u;
    refreshOps[6].input = pointerBatchConfig(SRC_PIPE, 2u); refreshOps[6].output = pointerBatchConfig(SRC_PIPE, 2u);
    refreshOps[6].weightSize = size1D(F_32, 4u); refreshOps[6].config = (NnByte *)&rmsCfg; refreshOps[6].configSize = sizeof(rmsCfg);

    NnSegmentConfig segments[2];
    segments[0].nOps = 2u; segments[0].ops = planOps; segments[0].nSyncs = 0u; segments[0].syncs = nullptr;
    segments[1].nOps = 7u; segments[1].ops = refreshOps; segments[1].nSyncs = 0u; segments[1].syncs = nullptr;

    NnNetConfig netConfig{};
    netConfig.nBatches = nBatches; netConfig.nNodes = 2u; netConfig.nPipes = 3u; netConfig.pipes = pipes;
    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u; nodeConfig.nBuffers = 6u; nodeConfig.buffers = buffers; nodeConfig.nSegments = 2u; nodeConfig.segments = segments;
    NnUnevenPartitionPlan plan;
    initTwoNodePlan(plan);
    nodeConfig.partitionPlan = &plan;
    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(nBatches);
    ((float *)execution.pipes[0])[0] = 0.0f;

    PlanCommand cmd = makeEmptyPlanCommand();
    cmd.seq = 1001u;
    cmd.mode = PLAN_CMD_MODE_NEXT_BARRIER;
    cmd.stageIndex = 0u;
    cmd.nMoves = 1u;
    cmd.moves[0].fromNodeIndex = 0u;
    cmd.moves[0].toNodeIndex = 1u;
    cmd.moves[0].headMove = 1u;
    cmd.moves[0].ffnMove = 2u;
    cmd.moves[0].cmdKind = PLAN_CMD_KIND_BOTH;
    planCommandCache().store(cmd);

    NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, &execution, &plan);
    std::unique_ptr<NnCudaDeviceSegment> planSegment((NnCudaDeviceSegment *)device.createSegment(0u));
    std::unique_ptr<NnCudaDeviceSegment> refreshSegment((NnCudaDeviceSegment *)device.createSegment(1u));
    planSegment->forward(0u, 1u, 0u, nBatches);
    if (plan.headSplit.lengths[0] != 1u || plan.headSplit.lengths[1] != 3u ||
        plan.ffnSplit.lengths[0] != 2u || plan.ffnSplit.lengths[1] != 6u) {
        throw std::runtime_error("CUDA PR11 plan apply did not update head/ffn splits");
    }
    refreshSegment->refreshPointers();
    if (mhaCfg.nHeads0 != 1u || mhaCfg.qSliceD0 != 8u || mhaCfg.kvDim0 != 16u ||
        shiftCfg.dstColStart != 0u ||
        rowCfg.outStart != 0u || rowCfg.cView.sizeX != 8u ||
        colCfg.inStart != 0u || colCfg.aView.sizeX != 8u ||
        mulCfg.view.offset != 0u || mulCfg.view.sizeX != 2u ||
        invCfg.nColumns != 2u || rmsCfg.nColumns != 2u) {
        throw std::runtime_error("CUDA PR11 refreshPointers did not update op configs as expected");
    }
    planCommandCache().clear();
    std::printf("CUDA PR11 plan barrier/apply and refreshPointers tests: ok epoch=%u\n", device.getPlanEpoch());
}

static void runPr12CudaKvTransferTest(NnUint gpuIndex) {
    const NnUint nBatches = 1u;
    const NnUint seqLen = 4u;
    const NnUint kvStride = 8u;
    NnPipeConfig pipes[1];
    pipes[0] = {(char *)"dummy", size2D(F_32, nBatches, 8u)};
    NnBufferConfig buffers[4];
    buffers[0] = {(char *)"query", size2D(F_32, nBatches, 8u)};
    buffers[1] = {(char *)"key", size2D(F_32, seqLen, kvStride)};
    buffers[2] = {(char *)"value", size2D(F_32, seqLen, kvStride)};
    buffers[3] = {(char *)"att", size1D(F_32, 32u)};
    NnMultiHeadAttOpConfig mhaCfg{1u, 1u, 1u, 4u, seqLen, 4u, 4u, 0u, 4u, 2u, kvStride, 0u, 0u, 1u, 2u, 3u};
    NnOpConfig op{};
    op.code = OP_MULTIHEAD_ATT; op.name = (char *)"mha_kv"; op.index = 7u;
    op.input = pointerBatchConfig(SRC_PIPE, 0u); op.output = pointerBatchConfig(SRC_PIPE, 0u);
    op.weightSize = size0(); op.config = (NnByte *)&mhaCfg; op.configSize = sizeof(mhaCfg);
    NnSegmentConfig segment{};
    segment.nOps = 1u; segment.ops = &op; segment.nSyncs = 0u; segment.syncs = nullptr;
    NnNetConfig netConfig{};
    netConfig.nBatches = nBatches; netConfig.nNodes = 1u; netConfig.nPipes = 1u; netConfig.pipes = pipes;
    NnNodeConfig nodeConfig{};
    nodeConfig.nodeIndex = 0u; nodeConfig.nBuffers = 4u; nodeConfig.buffers = buffers; nodeConfig.nSegments = 1u; nodeConfig.segments = &segment;
    NnNetExecution execution(1u, &netConfig);
    execution.setBatchSize(nBatches);
    NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, &execution, nullptr);
    std::unique_ptr<NnCudaDeviceSegment> cudaSegment((NnCudaDeviceSegment *)device.createSegment(0u));

    std::vector<float> key = f32Pattern(buffers[1].size.length, 0.25f, 1.0f);
    std::vector<float> val = f32Pattern(buffers[2].size.length, -0.125f, 2.0f);
    device.writeBuffer(1u, (const NnByte *)key.data(), 0u, buffers[1].size.nBytes);
    device.writeBuffer(2u, (const NnByte *)val.data(), 0u, buffers[2].size.nBytes);

    std::vector<float> kRow;
    std::vector<float> vRow;
    if (!cudaSegment->exportLayerKvRow(7u, 2u, kvStride, kRow, vRow)) {
        throw std::runtime_error("CUDA PR12 full KV export returned false");
    }
    std::vector<float> expectedK(kvStride, 0.0f), expectedV(kvStride, 0.0f);
    for (NnUint i = 0u; i < 4u; ++i) {
        expectedK[2u + i] = key[2u * kvStride + 2u + i];
        expectedV[2u + i] = val[2u * kvStride + 2u + i];
    }
    expectF32Near("CUDA PR12 full KV export key", kRow, expectedK, 0.0f);
    expectF32Near("CUDA PR12 full KV export value", vRow, expectedV, 0.0f);

    std::vector<float> partK;
    std::vector<float> partV;
    if (!cudaSegment->exportLayerKvRow(7u, 2u, kvStride, partK, partV, 3u, 2u)) {
        throw std::runtime_error("CUDA PR12 partial KV export returned false");
    }
    expectF32Near("CUDA PR12 partial KV export key", partK, std::vector<float>{key[2u * kvStride + 3u], key[2u * kvStride + 4u]}, 0.0f);
    expectF32Near("CUDA PR12 partial KV export value", partV, std::vector<float>{val[2u * kvStride + 3u], val[2u * kvStride + 4u]}, 0.0f);

    std::vector<float> newK{9.5f, 10.5f};
    std::vector<float> newV{-9.5f, -10.5f};
    if (!cudaSegment->applyTransferredKvRow(7u, 1u, newK, newV, 4u, 2u)) {
        throw std::runtime_error("CUDA PR12 partial KV apply returned false");
    }
    std::vector<float> gotK(buffers[1].size.length, 0.0f), gotV(buffers[2].size.length, 0.0f);
    device.readBuffer(1u, (NnByte *)gotK.data(), 0u, buffers[1].size.nBytes);
    device.readBuffer(2u, (NnByte *)gotV.data(), 0u, buffers[2].size.nBytes);
    key[1u * kvStride + 4u] = 9.5f; key[1u * kvStride + 5u] = 10.5f;
    val[1u * kvStride + 4u] = -9.5f; val[1u * kvStride + 5u] = -10.5f;
    expectF32Near("CUDA PR12 partial KV apply key", gotK, key, 0.0f);
    expectF32Near("CUDA PR12 partial KV apply value", gotV, val, 0.0f);
    std::printf("CUDA PR12 KV export/apply tests: ok\n");
}

// ======================================================================================
// PR13/PR14: mixed-precision (F_Q4_KV / F_Q2_KV) KV quantization on CUDA
// ======================================================================================

static float kvqValue(NnUint pos, NnUint c, NnUint salt) {
    std::uint32_t x = 2166136261u ^ salt ^ (pos * 2654435761u) ^ (c * 40503u);
    x ^= x >> 13;
    x *= 1274126177u;
    x ^= x >> 16;
    return ((float)(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
}

// Analytic attention reference over full-precision token rows with per-slot
// caches and head slicing (GQA mapping mirrors the device kernels).
static void applyMultiheadAttKvExpected(
    std::vector<float> &output,
    const NnSize3D &outputSize,
    const std::vector<float> &query,
    const std::vector<std::vector<float>> &kRows,
    const std::vector<std::vector<float>> &vRows,
    const std::vector<float> &positions,
    const std::vector<float> &slots,
    const NnMultiHeadAttOpConfig &config,
    NnUint kvSlotStrideV,
    NnUint batchSize) {
    NnMultiHeadAttOpConfig cfg = config;
    cfg.qStride = cfg.qStride == 0u ? cfg.qSliceD0 : cfg.qStride;
    cfg.kvStride = cfg.kvStride == 0u ? cfg.kvDim0 : cfg.kvStride;
    const NnUint kvMul = cfg.nHeads / cfg.nKvHeads;
    const NnUint qHeadStart = cfg.qStart / cfg.headDim;
    const NnUint kvHeadStart = cfg.kvStart / cfg.headDim;
    const float invHeadDimRoot = 1.0f / std::sqrt((float)cfg.headDim);
    const NnUint kvWidth = cfg.kvStride;
    std::vector<float> scores(cfg.seqLen, 0.0f);
    for (NnUint y = 0u; y < batchSize; ++y) {
        const NnUint pos = (NnUint)positions[y];
        const NnUint slotId = (kvSlotStrideV != 0u) ? (NnUint)slots[y] : 0u;
        for (NnUint h = 0u; h < cfg.nHeads0; ++h) {
            const NnUint globalQHead = qHeadStart + h;
            const NnUint globalKvHead = globalQHead / kvMul;
            const NnUint localKvHead = globalKvHead - kvHeadStart;
            const NnUint qOffset = y * cfg.qStride + cfg.qStart + h * cfg.headDim;
            const NnUint kvOffset = cfg.kvStart + localKvHead * cfg.headDim;
            float maxScore = -std::numeric_limits<float>::infinity();
            for (NnUint p = 0u; p <= pos; ++p) {
                float score = 0.0f;
                const std::vector<float> &row = kRows[slotId * cfg.seqLen + p];
                for (NnUint i = 0u; i < cfg.headDim; ++i) {
                    score += query[qOffset + i] * row[kvOffset + i];
                }
                score *= invHeadDimRoot;
                scores[p] = score;
                maxScore = std::max(maxScore, score);
            }
            float sum = 0.0f;
            for (NnUint p = 0u; p <= pos; ++p) {
                scores[p] = std::exp(scores[p] - maxScore);
                sum += scores[p];
            }
            for (NnUint i = 0u; i < cfg.headDim; ++i) {
                float acc = 0.0f;
                for (NnUint p = 0u; p <= pos; ++p) {
                    acc += (scores[p] / sum) * vRows[slotId * cfg.seqLen + p][kvOffset + i];
                }
                output[f32Index(outputSize, 0u, y, h * cfg.headDim + i)] = acc;
            }
        }
    }
}

// One-node CUDA graph: shift_k -> shift_v -> multihead_att over a quantized KV
// cache pair, driven directly through NnCudaDeviceSegment::forward.
struct CudaKvQuantNet {
    NnFloatType kvType = F_Q4_KV;
    bool headSliced = false;
    static const NnUint SeqLen = 80u;
    NnUint headDim = 32u;
    NnUint nHeads = 4u;
    NnUint nKvHeads = 2u;
    NnUint nHeads0 = 0u, qSliceD0 = 0u, qStart = 0u, qStride = 0u, kvDim0 = 0u, kvStart = 0u, kvStride = 0u;
    NnUint nSlots = 2u;
    NnUint maxBatch = 8u;
    NnUint posPipe = 0u, slotPipe = 0u, xkPipe = 0u, xvPipe = 0u, outPipe = 0u;
    NnUint qBuf = 0u, attBuf = 0u, kBuf = 0u, vBuf = 0u;
    // Config storage must outlive build(): the device/execution objects keep
    // pointers into these arrays.
    NnPipeConfig pipesMem[5];
    NnBufferConfig buffersMem[4];
    NnOpConfig opsMem[3];
    NnSegmentConfig segmentsMem[1];
    NnShiftOpCodeConfig shiftKCfg{};
    NnShiftOpCodeConfig shiftVCfg{};
    NnMultiHeadAttOpConfig mhaCfg{};
    NnNetConfig net{};
    NnNodeConfig node{};
    NnNetExecution *execution = nullptr;
    NnCudaDevice *device = nullptr;
    std::unique_ptr<NnCudaDeviceSegment> segment;
    std::vector<float> lastPositions;
    std::vector<float> lastSlots;
    bool built = false;

    NnUint kvWidth() const { return nKvHeads * headDim; }

    void build(NnFloatType kvType_, bool headSliced_) {
        kvType = kvType_;
        headSliced = headSliced_;
        const NnUint width = kvWidth();
        if (headSliced) {
            nHeads0 = 2u;
            qSliceD0 = nHeads0 * headDim;
            qStart = (nHeads - nHeads0) * headDim;
            qStride = nHeads * headDim;
            kvDim0 = 1u * headDim;
            kvStart = (nKvHeads - 1u) * headDim;
            kvStride = width;
        } else {
            nHeads0 = nHeads;
            qSliceD0 = nHeads0 * headDim;
            qStart = 0u;
            qStride = nHeads * headDim;
            kvDim0 = width;
            kvStart = 0u;
            kvStride = width;
        }

        NnPipeConfig pipes[5];
        pipes[0] = {(char *)"kvq_out", size2D(F_32, maxBatch, qSliceD0)};
        pipes[1] = {(char *)"kvq_pos", size2D(F_32, maxBatch, 1u)};
        pipes[2] = {(char *)"kvq_slot", size2D(F_32, maxBatch, 1u)};
        pipes[3] = {(char *)"kvq_xk", size2D(F_32, maxBatch, kvDim0)};
        pipes[4] = {(char *)"kvq_xv", size2D(F_32, maxBatch, kvDim0)};
        posPipe = 1u; slotPipe = 2u; xkPipe = 3u; xvPipe = 4u; outPipe = 0u;
        std::memcpy(pipesMem, pipes, sizeof(pipesMem));

        NnBufferConfig buffers[4];
        buffers[0] = {(char *)"kvq_query", size2D(F_32, maxBatch, qStride)};
        buffers[1] = {(char *)"kvq_k_cache", sizeKvCacheK(kvType, nSlots, SeqLen, width)};
        buffers[2] = {(char *)"kvq_v_cache", sizeKvCacheV(kvType, nSlots, SeqLen, width)};
        buffers[3] = {(char *)"kvq_att", size2D(F_32, maxBatch, nHeads0 * SeqLen)};
        qBuf = 0u; kBuf = 1u; vBuf = 2u; attBuf = 3u;
        std::memcpy(buffersMem, buffers, sizeof(buffersMem));

        const NnUint kSlotStride = (NnUint)sizeKvCacheK(kvType, nSlots, SeqLen, width).nBytesXY;
        const NnUint vSlotStride = SeqLen; // quantized V: rows per slot
        const NnUint dstRowStride = headSliced ? kvStride : 0u;
        const NnUint dstColStart = headSliced ? kvStart : 0u;

        NnShiftOpCodeConfig shiftKCfg{posPipe, dstColStart, dstRowStride, headDim, slotPipe, kSlotStride, (NnUint)KV_ROLE_K};
        NnShiftOpCodeConfig shiftVCfg{posPipe, dstColStart, dstRowStride, headDim, slotPipe, vSlotStride, (NnUint)KV_ROLE_V};
        NnMultiHeadAttOpConfig mhaCfg{
            nHeads, nHeads0, nKvHeads, headDim, SeqLen,
            qSliceD0, kvDim0,
            qStart, qStride,
            kvStart, kvStride,
            posPipe, qBuf, kBuf, vBuf, attBuf, slotPipe, vSlotStride};
        this->shiftKCfg = shiftKCfg;
        this->shiftVCfg = shiftVCfg;
        this->mhaCfg = mhaCfg;

        NnOpConfig ops[3];
        std::memset(ops, 0, sizeof(ops));
        ops[0].code = OP_SHIFT; ops[0].name = (char *)"kvq_shift_k"; ops[0].index = 0u;
        ops[0].input = pointerBatchConfig(SRC_PIPE, xkPipe);
        ops[0].output = pointerRawConfig(SRC_BUFFER, kBuf);
        ops[0].weightSize = size0(); ops[0].config = (NnByte *)&this->shiftKCfg; ops[0].configSize = sizeof(NnShiftOpCodeConfig);
        ops[1].code = OP_SHIFT; ops[1].name = (char *)"kvq_shift_v"; ops[1].index = 1u;
        ops[1].input = pointerBatchConfig(SRC_PIPE, xvPipe);
        ops[1].output = pointerRawConfig(SRC_BUFFER, vBuf);
        ops[1].weightSize = size0(); ops[1].config = (NnByte *)&this->shiftVCfg; ops[1].configSize = sizeof(NnShiftOpCodeConfig);
        ops[2].code = OP_MULTIHEAD_ATT; ops[2].name = (char *)"kvq_att"; ops[2].index = 2u;
        ops[2].input = pointerBatchConfig(SRC_PIPE, outPipe);
        ops[2].output = pointerBatchConfig(SRC_PIPE, outPipe);
        ops[2].weightSize = size0(); ops[2].config = (NnByte *)&this->mhaCfg; ops[2].configSize = sizeof(NnMultiHeadAttOpConfig);
        std::memcpy(opsMem, ops, sizeof(opsMem));

        NnSegmentConfig segments[1];
        segments[0].nOps = 3u;
        segments[0].ops = opsMem;
        segments[0].nSyncs = 0u;
        segments[0].syncs = nullptr;
        std::memcpy(segmentsMem, segments, sizeof(segmentsMem));

        net.nBatches = maxBatch;
        net.nNodes = 1u;
        net.nPipes = 5u;
        net.pipes = pipesMem;
        net.nPreSyncs = 0u;
        net.preSyncs = nullptr;

        node.nodeIndex = 0u;
        node.nBuffers = 4u;
        node.buffers = buffersMem;
        node.nSegments = 1u;
        node.segments = segmentsMem;
        built = true;
    }

    void start(NnUint gpuIndex) {
        assert(built);
        execution = new NnNetExecution(1u, &net);
        execution->setBatchSize(maxBatch);
        device = new NnCudaDevice(gpuIndex, &net, &node, execution, nullptr);
        segment.reset((NnCudaDeviceSegment *)device->createSegment(0u));
    }

    void release() {
        segment.reset();
        if (device != nullptr) {
            delete device;
            device = nullptr;
        }
        if (execution != nullptr) {
            delete execution;
            execution = nullptr;
        }
        built = false;
    }

    // Runs one forward step over `batch` rows. kRows/vRows are the full
    // precision references kept in sync with the cache contents.
    void runStep(
        const std::vector<float> &positions,
        const std::vector<float> &slots,
        NnUint batch,
        std::vector<std::vector<float>> &kRows,
        std::vector<std::vector<float>> &vRows) {
        std::vector<float> posPipeData(maxBatch, 0.0f);
        std::vector<float> slotPipeData(maxBatch, 0.0f);
        std::vector<float> xk(maxBatch * kvDim0, 0.0f);
        std::vector<float> xv(maxBatch * kvDim0, 0.0f);
        for (NnUint y = 0u; y < batch; ++y) {
            const NnUint pos = (NnUint)positions[y];
            const NnUint slotId = (NnUint)slots[y];
            posPipeData[y] = (float)pos;
            slotPipeData[y] = (float)slotId;
            for (NnUint c = 0u; c < kvDim0; ++c) {
                xk[y * kvDim0 + c] = kvqValue(pos, c, 1u);
                xv[y * kvDim0 + c] = kvqValue(pos, c, 2u);
                kRows[slotId * SeqLen + pos][kvStart + c] = xk[y * kvDim0 + c];
                vRows[slotId * SeqLen + pos][kvStart + c] = xv[y * kvDim0 + c];
            }
        }
        std::memcpy(execution->pipes[posPipe], posPipeData.data(), maxBatch * sizeof(float));
        std::memcpy(execution->pipes[slotPipe], slotPipeData.data(), maxBatch * sizeof(float));
        std::memcpy(execution->pipes[xkPipe], xk.data(), xk.size() * sizeof(float));
        std::memcpy(execution->pipes[xvPipe], xv.data(), xv.size() * sizeof(float));
        segment->forward(0u, 1u, 0u, batch);
    }

    void readOutput(std::vector<float> &out) {
        out.assign(maxBatch * qSliceD0, 0.0f);
        std::memcpy(out.data(), execution->pipes[outPipe], maxBatch * qSliceD0 * sizeof(float));
    }

    void fillQuery(const std::vector<float> &q) {
        device->writeBuffer(qBuf, (const NnByte *)q.data(), 0u, node.buffers[qBuf].size.nBytes);
    }
};

// Runs the token sequence across seal boundaries plus rollback replays and
// compares every checkpoint against the FP32 analytic reference.
static void runKvQuantAttentionScenario(NnUint gpuIndex, NnFloatType kvType, bool headSliced, float maxAbsError) {
    const NnUint seqLen = CudaKvQuantNet::SeqLen;
    const NnUint kvWidth = 2u * 32u;
    std::vector<std::vector<float>> kRows(2u * seqLen), vRows(2u * seqLen);
    for (NnUint i = 0u; i < kRows.size(); ++i) {
        kRows[i].assign(kvWidth, 0.0f);
        vRows[i].assign(kvWidth, 0.0f);
    }

    CudaKvQuantNet g;
    g.build(kvType, headSliced);
    g.start(gpuIndex);

    // Query buffer: deterministic values over the full qStride.
    std::vector<float> query(g.maxBatch * g.qStride, 0.0f);
    for (NnUint y = 0u; y < g.maxBatch; ++y) {
        for (NnUint i = 0u; i < g.qStride; ++i) {
            query[y * g.qStride + i] = kvqValue(y, i, 3u);
        }
    }
    g.fillQuery(query);

    const NnMultiHeadAttOpConfig cfg{
        g.nHeads, g.nHeads0, g.nKvHeads, g.headDim, g.SeqLen,
        g.qSliceD0, g.kvDim0, g.qStart, g.qStride, g.kvStart, g.kvStride,
        g.posPipe, g.qBuf, g.kBuf, g.vBuf, g.attBuf, g.slotPipe, g.SeqLen};

    auto check = [&](NnUint batch, const std::vector<float> &positions, const std::vector<float> &slots, const char *name) {
        std::vector<float> got;
        g.readOutput(got);
        std::vector<float> expected(g.maxBatch * g.qSliceD0, 0.0f);
        applyMultiheadAttKvExpected(expected, size2D(F_32, g.maxBatch, g.qSliceD0),
            query, kRows, vRows, positions, slots, cfg, g.SeqLen, batch);
        std::vector<float> gotRows(batch * g.qSliceD0), expectedRows(batch * g.qSliceD0);
        for (NnUint y = 0u; y < batch; ++y) {
            std::memcpy(&gotRows[y * g.qSliceD0], &got[y * g.qSliceD0], g.qSliceD0 * sizeof(float));
            std::memcpy(&expectedRows[y * g.qSliceD0], &expected[y * g.qSliceD0], g.qSliceD0 * sizeof(float));
        }
        expectF32Near(name, gotRows, expectedRows, maxAbsError);
        expectAllFinite(name, gotRows);
    };

    auto step = [&](NnUint pos, NnUint slot, const char *name) {
        std::vector<float> positions(1u, (float)pos);
        std::vector<float> slots1(1u, (float)slot);
        g.runStep(positions, slots1, 1u, kRows, vRows);
        if (name != nullptr) check(1u, positions, slots1, name);
    };

    // Prefill chunk: positions 0..7 in one multi-batch forward, then the rest
    // token by token.
    {
        std::vector<float> positions(8u), slots(8u, 0.0f);
        for (NnUint y = 0u; y < 8u; ++y) positions[y] = (float)y;
        g.runStep(positions, slots, 8u, kRows, vRows);
        check(8u, positions, slots, "CUDA PR13 KV prefill chunk oracle");
    }
    for (NnUint pos = 8u; pos <= 69u; ++pos) {
        if (pos == 31u || pos == 40u || pos == 63u || pos == 69u) {
            char name[96];
            std::snprintf(name, sizeof(name), "CUDA PR13 KV decode pos=%u oracle", (unsigned)pos);
            step(pos, 0u, name);
        } else {
            step(pos, 0u, nullptr);
        }
    }

    // Rollback replay across the first seal boundary (30/31), then re-run the
    // rewritten window.
    step(30u, 0u, nullptr);
    step(31u, 0u, nullptr);
    for (NnUint pos = 32u; pos <= 46u; ++pos) {
        step(pos, 0u, nullptr);
    }
    check(1u, std::vector<float>(1u, 46.0f), std::vector<float>(1u, 0.0f),
        "CUDA PR13 KV replay oracle pos=46");

    // Rollback replay across the second seal boundary (62/63).
    step(62u, 0u, nullptr);
    step(63u, 0u, nullptr);
    for (NnUint pos = 64u; pos <= 70u; ++pos) {
        step(pos, 0u, nullptr);
    }
    check(1u, std::vector<float>(1u, 70.0f), std::vector<float>(1u, 0.0f),
        "CUDA PR13 KV replay oracle pos=70");

    // Multi-slot batch step: slot 0 continues at 71, slot 1 starts at 0.
    {
        std::vector<float> positions(2u), slots(2u);
        positions[0] = 71.0f; slots[0] = 0.0f;
        positions[1] = 0.0f; slots[1] = 1.0f;
        g.runStep(positions, slots, 2u, kRows, vRows);
        check(2u, positions, slots, "CUDA PR13 KV multi-slot oracle");
    }

    g.release();
    std::printf("CUDA PR13 %s KV attention tests (%s): ok\n",
        kvType == F_Q4_KV ? "Q4" : "Q2", headSliced ? "head-sliced" : "full");
}

static void runPr13CudaMixedKvTest(NnUint gpuIndex) {
    runKvQuantAttentionScenario(gpuIndex, F_Q4_KV, false, 0.06f);
    runKvQuantAttentionScenario(gpuIndex, F_Q2_KV, false, 0.45f);
    runKvQuantAttentionScenario(gpuIndex, F_Q4_KV, true, 0.06f);
    runKvQuantAttentionScenario(gpuIndex, F_Q2_KV, true, 0.45f);
}

static void runPr14CudaKvConvertRowTransferTest(NnUint gpuIndex) {
    const NnUint seqLen = CudaKvQuantNet::SeqLen;
    const NnUint kvWidth = 2u * 32u;

    // ---- Part 1: single-row export / import across precisions (Q2 -> Q4) --
    std::vector<std::vector<float>> kRows(2u * seqLen), vRows(2u * seqLen);
    for (NnUint i = 0u; i < kRows.size(); ++i) {
        kRows[i].assign(kvWidth, 0.0f);
        vRows[i].assign(kvWidth, 0.0f);
    }

    CudaKvQuantNet src;
    src.build(F_Q2_KV, false);
    src.start(gpuIndex);
    std::vector<float> query(src.maxBatch * src.qStride, 0.0f);
    for (NnUint y = 0u; y < src.maxBatch; ++y)
        for (NnUint i = 0u; i < src.qStride; ++i)
            query[y * src.qStride + i] = kvqValue(y, i, 3u);
    src.fillQuery(query);
    {
        std::vector<float> positions(8u), slots(8u, 0.0f);
        for (NnUint y = 0u; y < 8u; ++y) positions[y] = (float)y;
        src.runStep(positions, slots, 8u, kRows, vRows);
    }
    for (NnUint pos = 8u; pos <= 40u; ++pos) {
        std::vector<float> positions(1u, (float)pos);
        std::vector<float> slots(1u, 0.0f);
        src.runStep(positions, slots, 1u, kRows, vRows);
    }

    // Export every row of the Q2 cache and compare with the FP32 originals.
    for (NnUint p = 0u; p <= 40u; ++p) {
        std::vector<float> kRow, vRow;
        if (!src.segment->exportLayerKvRow(2u, p, kvWidth, kRow, vRow)) {
            throw std::runtime_error("CUDA PR14 Q2 KV export returned false");
        }
        std::vector<float> expK(kvWidth), expV(kvWidth);
        for (NnUint c = 0u; c < kvWidth; ++c) {
            expK[c] = kRows[p][c];
            expV[c] = vRows[p][c];
        }
        expectF32Near("CUDA PR14 Q2 KV export key", kRow, expK, 0.30f);
        expectF32Near("CUDA PR14 Q2 KV export value", vRow, expV, 0.30f);
    }

    // Apply the exported rows into a fresh Q4 cache, then keep running.
    CudaKvQuantNet dst;
    dst.build(F_Q4_KV, false);
    dst.start(gpuIndex);
    dst.fillQuery(query);
    for (NnUint p = 0u; p <= 40u; ++p) {
        std::vector<float> kRow, vRow;
        if (!src.segment->exportLayerKvRow(2u, p, kvWidth, kRow, vRow)) {
            throw std::runtime_error("CUDA PR14 Q2 KV export (2nd pass) returned false");
        }
        if (!dst.segment->applyTransferredKvRow(2u, p, kRow, vRow)) {
            throw std::runtime_error("CUDA PR14 Q4 KV apply returned false");
        }
    }
    {
        std::vector<float> positions(8u), slots(8u, 0.0f);
        for (NnUint y = 0u; y < 8u; ++y) positions[y] = (float)(41u + y);
        dst.runStep(positions, slots, 8u, kRows, vRows);
        std::vector<float> expected(dst.maxBatch * dst.qSliceD0, 0.0f);
        NnMultiHeadAttOpConfig cfg{
            dst.nHeads, dst.nHeads0, dst.nKvHeads, dst.headDim, dst.SeqLen,
            dst.qSliceD0, dst.kvDim0, dst.qStart, dst.qStride, dst.kvStart, dst.kvStride,
            dst.posPipe, dst.qBuf, dst.kBuf, dst.vBuf, dst.attBuf, dst.slotPipe, dst.SeqLen};
        std::vector<float> posV(positions.begin(), positions.begin() + 8u);
        std::vector<float> slotV(8u, 0.0f);
        applyMultiheadAttKvExpected(expected, size2D(F_32, dst.maxBatch, dst.qSliceD0),
            query, kRows, vRows, posV, slotV, cfg, dst.SeqLen, 8u);
        std::vector<float> got;
        dst.readOutput(got);
        std::vector<float> gotRows(8u * dst.qSliceD0), expectedRows(8u * dst.qSliceD0);
        for (NnUint y = 0u; y < 8u; ++y) {
            std::memcpy(&gotRows[y * dst.qSliceD0], &got[y * dst.qSliceD0], dst.qSliceD0 * sizeof(float));
            std::memcpy(&expectedRows[y * dst.qSliceD0], &expected[y * dst.qSliceD0], dst.qSliceD0 * sizeof(float));
        }
        expectF32Near("CUDA PR14 Q4-from-Q2 attention", gotRows, expectedRows, 0.05f);
    }

    // ---- Part 2: GPU in-place conversion (Q2 -> Q4 -> F32) ----------------
    {
        NnUint filled = 41u;
        const NnUint kSlotBytes = (NnUint)sizeKvCacheK(F_Q2_KV, src.nSlots, seqLen, kvWidth).nBytesXY;
        (void)kSlotBytes;
        const bool okQ4 = src.device->convertKvBufferPair(
            src.kBuf, src.vBuf,
            sizeKvCacheK(F_Q4_KV, src.nSlots, seqLen, kvWidth),
            sizeKvCacheV(F_Q4_KV, src.nSlots, seqLen, kvWidth),
            kvWidth, src.nSlots, filled);
        if (!okQ4) throw std::runtime_error("CUDA PR14 Q2->Q4 convertKvBufferPair returned false");
        if (src.node.buffers[src.kBuf].size.floatType != F_Q4_KV ||
            src.node.buffers[src.vBuf].size.floatType != F_Q4_KV) {
            throw std::runtime_error("CUDA PR14 Q2->Q4 conversion did not update buffer types");
        }
        src.segment->refreshPointers();
        std::printf("CUDA PR14 convert Q2->Q4: ok\n");
        for (NnUint pos = 41u; pos <= 50u; ++pos) {
            std::vector<float> positions(1u, (float)pos);
            std::vector<float> slots(1u, 0.0f);
            src.lastPositions = positions;
            src.lastSlots = slots;
            src.runStep(positions, slots, 1u, kRows, vRows);
        }
        {
            std::vector<float> positions(1u, 50.0f);
            std::vector<float> slots(1u, 0.0f);
            std::vector<float> expected(src.maxBatch * src.qSliceD0, 0.0f);
            NnMultiHeadAttOpConfig cfg{
                src.nHeads, src.nHeads0, src.nKvHeads, src.headDim, src.SeqLen,
                src.qSliceD0, src.kvDim0, src.qStart, src.qStride, src.kvStart, src.kvStride,
                src.posPipe, src.qBuf, src.kBuf, src.vBuf, src.attBuf, src.slotPipe, src.SeqLen};
            applyMultiheadAttKvExpected(expected, size2D(F_32, src.maxBatch, src.qSliceD0),
                query, kRows, vRows, positions, slots, cfg, src.SeqLen, 1u);
            std::vector<float> got;
            src.readOutput(got);
            std::vector<float> gotRow(got.begin(), got.begin() + src.qSliceD0);
            std::vector<float> expectedRow(expected.begin(), expected.begin() + src.qSliceD0);
            expectF32Near("CUDA PR14 Q4-converted attention pos=50", gotRow, expectedRow, 0.05f);
        }
        filled = 51u;
        const bool okF32 = src.device->convertKvBufferPair(
            src.kBuf, src.vBuf,
            size2D(F_32, seqLen * src.nSlots, kvWidth),
            size2D(F_32, seqLen * src.nSlots, kvWidth),
            kvWidth, src.nSlots, filled);
        if (!okF32) throw std::runtime_error("CUDA PR14 Q4->F32 convertKvBufferPair returned false");
        if (src.node.buffers[src.kBuf].size.floatType != F_32) {
            throw std::runtime_error("CUDA PR14 Q4->F32 conversion did not update buffer types");
        }
        src.segment->refreshPointers();
        std::printf("CUDA PR14 convert Q4->F32: ok\n");
        for (NnUint pos = 51u; pos <= 54u; ++pos) {
            std::vector<float> positions(1u, (float)pos);
            std::vector<float> slots(1u, 0.0f);
            src.lastPositions = positions;
            src.lastSlots = slots;
            src.runStep(positions, slots, 1u, kRows, vRows);
        }
        {
            std::vector<float> positions(1u, 54.0f);
            std::vector<float> slots(1u, 0.0f);
            std::vector<float> expected(src.maxBatch * src.qSliceD0, 0.0f);
            NnMultiHeadAttOpConfig cfg{
                src.nHeads, src.nHeads0, src.nKvHeads, src.headDim, src.SeqLen,
                src.qSliceD0, src.kvDim0, src.qStart, src.qStride, src.kvStart, src.kvStride,
                src.posPipe, src.qBuf, src.kBuf, src.vBuf, src.attBuf, src.slotPipe, src.SeqLen};
            applyMultiheadAttKvExpected(expected, size2D(F_32, src.maxBatch, src.qSliceD0),
                query, kRows, vRows, positions, slots, cfg, src.SeqLen, 1u);
            std::vector<float> got;
            src.readOutput(got);
            std::vector<float> gotRow(got.begin(), got.begin() + src.qSliceD0);
            std::vector<float> expectedRow(expected.begin(), expected.begin() + src.qSliceD0);
            expectF32Near("CUDA PR14 F32-promoted attention pos=54", gotRow, expectedRow, 0.05f);
        }
    }
    src.release();
    dst.release();

    // ---- Part 3: F32 -> Q2 demotion + rollback replay ---------------------
    {
        CudaKvQuantNet g;
        g.build(F_32, false);
        g.start(gpuIndex);
        g.fillQuery(query);
        {
            std::vector<float> positions(8u), slots(8u, 0.0f);
            for (NnUint y = 0u; y < 8u; ++y) positions[y] = (float)y;
            g.runStep(positions, slots, 8u, kRows, vRows);
        }
        for (NnUint pos = 8u; pos <= 40u; ++pos) {
            std::vector<float> positions(1u, (float)pos);
            std::vector<float> slots(1u, 0.0f);
            g.runStep(positions, slots, 1u, kRows, vRows);
        }
        const bool okQ2 = g.device->convertKvBufferPair(
            g.kBuf, g.vBuf,
            sizeKvCacheK(F_Q2_KV, g.nSlots, seqLen, kvWidth),
            sizeKvCacheV(F_Q2_KV, g.nSlots, seqLen, kvWidth),
            kvWidth, g.nSlots, 41u);
        if (!okQ2) throw std::runtime_error("CUDA PR14 F32->Q2 convertKvBufferPair returned false");
        if (g.node.buffers[g.kBuf].size.floatType != F_Q2_KV) {
            throw std::runtime_error("CUDA PR14 F32->Q2 conversion did not update buffer types");
        }
        g.segment->refreshPointers();
        std::printf("CUDA PR14 convert F32->Q2: ok\n");
        // Rollback replay across the seal boundary, then continue.
        for (int step = 0; step < 2; ++step) {
            const NnUint pos = step == 0 ? 30u : 31u;
            std::vector<float> positions(1u, (float)pos);
            std::vector<float> slots(1u, 0.0f);
            g.lastPositions = positions;
            g.lastSlots = slots;
            g.runStep(positions, slots, 1u, kRows, vRows);
        }
        for (NnUint pos = 32u; pos <= 46u; ++pos) {
            std::vector<float> positions(1u, (float)pos);
            std::vector<float> slots(1u, 0.0f);
            g.lastPositions = positions;
            g.lastSlots = slots;
            g.runStep(positions, slots, 1u, kRows, vRows);
        }
        {
            std::vector<float> positions(1u, 46.0f);
            std::vector<float> slots(1u, 0.0f);
            std::vector<float> expected(g.maxBatch * g.qSliceD0, 0.0f);
            NnMultiHeadAttOpConfig cfg{
                g.nHeads, g.nHeads0, g.nKvHeads, g.headDim, g.SeqLen,
                g.qSliceD0, g.kvDim0, g.qStart, g.qStride, g.kvStart, g.kvStride,
                g.posPipe, g.qBuf, g.kBuf, g.vBuf, g.attBuf, g.slotPipe, g.SeqLen};
            applyMultiheadAttKvExpected(expected, size2D(F_32, g.maxBatch, g.qSliceD0),
                query, kRows, vRows, positions, slots, cfg, g.SeqLen, 1u);
            std::vector<float> got;
            g.readOutput(got);
            std::vector<float> gotRow(got.begin(), got.begin() + g.qSliceD0);
            std::vector<float> expectedRow(expected.begin(), expected.begin() + g.qSliceD0);
            expectF32Near("CUDA PR14 Q2-demoted attention pos=46", gotRow, expectedRow, 0.05f);
        }
        g.release();
    }

    std::printf("CUDA PR14 KV convert/row-transfer tests: ok\n");
}

int main(int argc, char **argv) {
    NnUint gpuIndex = 0u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu-index") == 0 && i + 1 < argc) {
            gpuIndex = (NnUint)std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return EXIT_SUCCESS;
        } else {
            usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    try {
        initQuants();
        const int count = nnCudaDeviceCount();
        std::printf("CUDA devices: %d\n", count);
        nnCudaPrintDeviceInfo(gpuIndex);
        NnNetConfig netConfig{};
        NnNodeConfig nodeConfig{};
        NnCudaDevice device(gpuIndex, &netConfig, &nodeConfig, nullptr, nullptr);
        std::printf("CUDA device lifecycle: ok\n");
        runCudaLaunchConfigTest(gpuIndex, device);
        runMemoryDataPathTest(gpuIndex);
        runPr4ElementwiseOpsTest(gpuIndex);
        runPpActivationCastRoundTripTest(gpuIndex);
        runPr5EmbeddingNormRopeShiftSoftmaxTest(gpuIndex);
        runPr6F32MatmulTest(gpuIndex);
        runPr7Q80Q40MatmulTest(gpuIndex);
        runPr8MultiheadAttentionTest(gpuIndex);
        runPr9Qwen3MoeChainTest(gpuIndex);
        runPr10StaticMixedExecutorTest(gpuIndex);
        runPr11PlanRefreshTest(gpuIndex);
        runPr12CudaKvTransferTest(gpuIndex);
        runPr13CudaMixedKvTest(gpuIndex);
        runPr14CudaKvConvertRowTransferTest(gpuIndex);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "CUDA test failed: %s\n", e.what());
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
