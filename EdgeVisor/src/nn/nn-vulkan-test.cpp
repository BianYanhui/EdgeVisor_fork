#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <limits>
#include <vector>
#include "nn-config-builder.hpp"
#include "nn-quants.hpp"
#include "nn-test-utils.hpp"
#include "nn-vulkan.hpp"

#define N_BATCHES 4

void printOk(const char *name) {
    printf("✅ %24s passed\n", name);
}

// GPU selection: EDGEVISOR_VULKAN_GPU_INDEX wins, otherwise the discrete-GPU
// heuristic (nnVulkanPreferredDeviceIndex) picks the best available adapter.
static NnUint resolveVulkanTestGpuIndex() {
    const char *env = std::getenv("EDGEVISOR_VULKAN_GPU_INDEX");
    if (env != nullptr && env[0] != '\0') {
        const int index = std::atoi(env);
        if (index >= 0) return (NnUint)index;
    }
    return (NnUint)nnVulkanPreferredDeviceIndex();
}

void assertFloat(NnUint position, const float value, const float expectedValue, const float tolerance) {
    char name[64];
    std::snprintf(name, sizeof(name), "vulkan[%u]", position);
    nn_test::requireClose(name, &value, &expectedValue, 1u, tolerance);
}

static void expectNear(const char *name, const std::vector<float> &actual, const std::vector<float> &expected, float tolerance) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string(name) + ": size mismatch");
    nn_test::requireClose(name, actual.data(), expected.data(), actual.size(), tolerance);
}

static float kvqValue(NnUint pos, NnUint c, NnUint salt) {
    std::uint32_t x = 2166136261u ^ salt ^ (pos * 2654435761u) ^ (c * 40503u);
    x ^= x >> 13;
    x *= 1274126177u;
    x ^= x >> 16;
    return ((float)(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
}

void execute(
    void (*build)(NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder),
    void (*execute)(NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device)
) {
    NnUint nNodes = 1;
    NnNetConfigBuilder netBuilder(nNodes, N_BATCHES);
    NnNodeConfigBuilder nodeBuilder(0);
    NnSegmentConfigBuilder segmentBuilder;
    build(&netBuilder, &nodeBuilder, &segmentBuilder);
    nodeBuilder.addSegment(segmentBuilder.build());

    NnNetConfig netConfig = netBuilder.build();
    NnNodeConfig nodeConfig = nodeBuilder.build();
    std::unique_ptr<NnNetConfig, void(*)(NnNetConfig *)> netConfigPtr(&netConfig, releaseNetConfig);
    std::unique_ptr<NnNodeConfig, void(*)(NnNodeConfig *)> nodeConfigPtr(&nodeConfig, releaseNodeConfig);

    NnNetExecution execution(1, &netConfig);

    NnUint gpuIndex = resolveVulkanTestGpuIndex();
    std::vector<NnExecutorDevice> devices;
    NnVulkanDevice *device = new NnVulkanDevice(gpuIndex, &netConfig, &nodeConfig, &execution);
    devices.push_back(NnExecutorDevice(device, -1, -1));
    NnFakeNodeSynchronizer synchronizer;
    NnExecutor executor(&netConfig, &nodeConfig, &devices, &execution, &synchronizer, false);

    execute(&executor, &execution, device);
}

template <NnUint dim>
void testRmsNorm_F32_F32_F32() {
    #define TEST_RMS_NORM_EPS 1e-5f
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_32, N_BATCHES, dim));
            NnUint invRmsBufferIndex = nodeBuilder->addBuffer("inv_rms", size2D(F_32, N_BATCHES, 1));
            segmentBuilder->addOp(OP_INV_RMS, "inv_rms", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_BUFFER, invRmsBufferIndex),
                size0(),
                NnInvRmsOpConfig{TEST_RMS_NORM_EPS, 1});
            segmentBuilder->addOp(OP_RMS_NORM, "rms_norm", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                size1D(F_32, dim),
                NnRmsNormOpConfig{invRmsBufferIndex, 1});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            const NnUint batchSize = 2;
            execution->setBatchSize(batchSize);

            std::vector<float> normWeight(dim);
            for (NnUint i = 0; i < dim; i++)
                normWeight[i] = (0.25f + (float)i) / (float)dim;
            executor->loadWeight("rms_norm", 0u, 0u, normWeight.size() * sizeof(float), (NnByte *)normWeight.data());

            float *xPipe = (float *)execution->pipes[0];
            float expectedS[batchSize];
            for (NnUint b = 0; b < batchSize; b++) {
                float *xBatchPipe = &xPipe[b * dim];
                float s = 0.0f;
                for (NnUint i = 0; i < dim; i++) {
                    float u = (float)(dim - i + b) / (float)(dim / 2);
                    xBatchPipe[i] = u;
                    s += u * u;
                }
                s /= (float)dim;
                expectedS[b] = 1.0f / sqrtf(s + TEST_RMS_NORM_EPS);
            }

            // act
            executor->forward();

            // assert
            float invRmsBuffer[N_BATCHES];
            device->data.buffers[0].get()->read((NnByte *)invRmsBuffer);

            for (NnUint b = 0; b < batchSize; b++) {
                float *xBatchPipe = &xPipe[b * dim];

                const float t = 0.0000019f;
                assertFloat(b, invRmsBuffer[b], expectedS[b], t);
                const float s = invRmsBuffer[b];
                for (NnUint i = 0; i < dim; i++) {
                    float u = (float)(dim - i + b) / (float)(dim / 2);
                    assertFloat(b * dim + i, xBatchPipe[i], (u * s) * normWeight[i], t);
                }
            }
            printOk("testRmsNorm_F32_F32_F32");
        });
}

template <NnUint dim>
void testSilu_F32_F32() {
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_32, N_BATCHES, dim));
            segmentBuilder->addOp(OP_SILU, "silu", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                size0(),
                NnSiluOpCodeConfig{});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);

            float expectedOutput[dim * N_BATCHES];
            float *xPipe = (float *)execution->pipes[0];
    
            for (NnUint b = 0; b < N_BATCHES; b++) {
                const NnUint offset = b * dim;
                for (NnUint i = 0; i < dim; i++) {
                    const float v = i / (float)dim + (float)(b + 1);
                    xPipe[offset + i] = v;
                    expectedOutput[offset + i] = v / (1.0 + expf(-v));
                }
            }

            // act
            executor->forward();

            // assert
            float t = 0.00001f;
            for (NnUint b = 0; b < N_BATCHES; b++) {
                const NnUint offset = b * dim;
                for (NnUint i = 0; i < dim; i++)
                    assertFloat(offset + i, xPipe[offset + i], expectedOutput[offset + i], t);
            }

            printOk("testSilu_F32_F32");
        });
}

template <NnUint dim, NnUint nZ>
void testMul_F32_F32() {
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size3D(F_32, nZ, N_BATCHES, dim));
            NnUint sBufferIndex = nodeBuilder->addBuffer("s", size3D(F_32, nZ, N_BATCHES, dim));
            segmentBuilder->addOp(OP_MUL, "mul", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                size0(),
                NnMulOpCodeConfig{sBufferIndex, NnTensorView{0u, 0u, 0u, 0u, 1u}});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);

            float *xPipe = (float *)execution->pipes[0];
            float sBuffer[nZ * N_BATCHES * dim];
            for (NnUint i = 0; i < nZ * N_BATCHES * dim; i++) {
                xPipe[i] = (float)i;
                sBuffer[i] = (i % 8) / 10.0f;
            }

            device->data.buffers[0].get()->write((NnByte *)sBuffer);

            // act
            executor->forward();

            // assert
            for (NnUint i = 0; i < nZ * N_BATCHES * dim; i++)
                assertFloat(i, xPipe[i], i * ((i % 8) / 10.0f), 0.000001f);
            printOk("testMul_F32_F32");
        });
}

void testMergeAdd_F32_F32() {
    #define MERGE_ADD_F32_NODES 2
    #define MERGE_ADD_F32_DIM 64
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint zPipeIndex = netBuilder->addPipe("Z", size2D(F_32, N_BATCHES, MERGE_ADD_F32_DIM * MERGE_ADD_F32_NODES));
            NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_32, N_BATCHES, MERGE_ADD_F32_DIM));
            segmentBuilder->addOp(OP_MERGE_ADD, "mergeAdd", 0,
                pointerBatchConfig(SRC_PIPE, zPipeIndex),
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                size0(),
                NnMergeAddOpCodeConfig{});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);

            float *zPipe = (float *)execution->pipes[0];
            float *xPipe = (float *)execution->pipes[1];
            for (NnUint b = 0; b < N_BATCHES; b++) {
                for (NnUint n = 0; n < MERGE_ADD_F32_NODES; n++) {
                    for (NnUint i = 0; i < MERGE_ADD_F32_DIM; i++)
                        zPipe[b * MERGE_ADD_F32_NODES * MERGE_ADD_F32_DIM + n * MERGE_ADD_F32_DIM + i] = (float)(b + 1);
                }
            }

            // act
            executor->forward();

            // assert
            for (NnUint b = 0; b < N_BATCHES; b++) {
                for (NnUint i = 0; i < MERGE_ADD_F32_DIM; i++) {
                    NnUint j = b * MERGE_ADD_F32_DIM + i;
                    assertFloat(j, xPipe[j], (float)(2 * b + 2), 0.00001f);
                }
            }
            printOk("testMergeAdd_F32_F32");
        });
}

void testMergeSum_F32_F32() {
    #define MERGE_SUM_F32_N_Z 2
    #define MERGE_SUM_F32_DIM 4
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size3D(F_32, MERGE_SUM_F32_N_Z, N_BATCHES, MERGE_SUM_F32_DIM));
            NnUint yPipeIndex = netBuilder->addPipe("Y", size3D(F_32, 1u, N_BATCHES, MERGE_SUM_F32_DIM));
            segmentBuilder->addOp(OP_MERGE_SUM, "merge_sum", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, yPipeIndex),
                size0(),
                NnMergeSumOpCodeConfig{});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(2);

            float *xPipe = (float *)execution->pipes[0];
            float *xPipeZ0 = &xPipe[0];
            float *xPipeZ1 = &xPipe[N_BATCHES * MERGE_SUM_F32_DIM];
            float *yPipe = (float *)execution->pipes[1];
            xPipeZ0[0] = 1.0f;
            xPipeZ0[1] = 1.1f;
            xPipeZ0[2] = 1.2f;
            xPipeZ0[3] = 1.3f;

            xPipeZ0[4] = 2.0f;
            xPipeZ0[5] = 2.1f;
            xPipeZ0[6] = 2.2f;
            xPipeZ0[7] = 2.3f;

            xPipeZ1[0] = 0.5f;
            xPipeZ1[1] = 0.1f;
            xPipeZ1[2] = 0.2f;
            xPipeZ1[3] = 0.3f;

            xPipeZ1[4] = 0.4f;
            xPipeZ1[5] = 0.3f;
            xPipeZ1[6] = 0.2f;
            xPipeZ1[7] = 0.1f;

            // act
            executor->forward();

            const float t = 0.00001f;
            assertFloat(0, yPipe[0], 1.5f, t);
            assertFloat(1, yPipe[1], 1.2f, t);
            assertFloat(2, yPipe[2], 1.4f, t);
            assertFloat(3, yPipe[3], 1.6f, t);

            assertFloat(4, yPipe[4], 2.4f, t);
            assertFloat(5, yPipe[5], 2.4f, t);
            assertFloat(6, yPipe[6], 2.4f, t);
            assertFloat(7, yPipe[7], 2.4f, t);

            printOk("testMergeSum_F32_F32");
        });
}

template <NnUint nNodes, NnUint dim>
static void testMergeAdd_Q80_F32() {
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            const NnUint zPipeIndex = netBuilder->addPipe("Z", size2D(F_Q80, N_BATCHES, dim * nNodes));
            const NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_32, N_BATCHES, dim));
            segmentBuilder->addOp(OP_MERGE_ADD, "mergeAdd", 0,
                pointerBatchConfig(SRC_PIPE, zPipeIndex),
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                size0(),
                NnMergeAddOpCodeConfig{});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);

            float z[N_BATCHES * dim * nNodes];
            for (NnUint b = 0; b < N_BATCHES; b++) {
                for (NnUint n = 0; n < nNodes; n++) {
                    for (NnUint i = 0; i < dim; i++)
                        z[b * nNodes * dim + n * dim + i] = (float)(b + 1);
                }
            }

            NnBlockQ80 *zPipe = (NnBlockQ80 *)execution->pipes[0];
            const float *xPipe = (float *)execution->pipes[1];
            quantizeF32toQ80(z, zPipe, N_BATCHES * dim * nNodes, 1, 0);

            // act
            executor->forward();

            // assert
            for (NnUint b = 0; b < N_BATCHES; b++) {
                for (NnUint i = 0; i < dim; i++) {
                    float expectedValue = (float)((b + 1) * nNodes);
                    NnUint j = b * dim + i;
                    assertFloat(j, xPipe[j], expectedValue, 0.001f);
                }
            }
            printOk("testMergeAdd_Q80_F32");
        });
}

void testEmbedding_F32_F32() {
    #define EMBEDDING_DIM 16
    #define EMBEDDING_LEN 8
    assert(EMBEDDING_LEN > N_BATCHES);
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint posPipeIndex = netBuilder->addPipe("POS", size2D(F_32, N_BATCHES, 1));
            NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_32, N_BATCHES, EMBEDDING_DIM));
            segmentBuilder->addOp(OP_EMBEDDING, "embedding", 0,
                pointerBatchConfig(SRC_PIPE, posPipeIndex),
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                size2D(F_32, EMBEDDING_LEN, EMBEDDING_DIM),
                NnEmbeddingOpConfig{});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);

            float embedding[EMBEDDING_DIM * EMBEDDING_LEN];
            for (NnUint l = 0; l < EMBEDDING_LEN; l++) {
                for (NnUint i = 0; i < EMBEDDING_DIM; i++)
                    embedding[l * EMBEDDING_DIM + i] = (float)(l + 4);
            }
            float *posPipe = (float *)execution->pipes[0];
            for (NnUint b = 0; b < N_BATCHES; b++)
                posPipe[b] = (float)b;

            executor->loadWeight("embedding", 0u, 0u, EMBEDDING_DIM * EMBEDDING_LEN * sizeof(float), (NnByte *)embedding);

            // act
            executor->forward();

            // assert
            float *xPipe = (float *)execution->pipes[1];
            for (NnUint b = 0; b < N_BATCHES; b++) {
                for (NnUint i = 0; i < EMBEDDING_DIM; i++) {
                    NnUint j = b * EMBEDDING_DIM + i;
                    assertFloat(j, xPipe[j], (float)(b + 4), 0.00001f);
                }
            }

            printOk("testEmbedding_F32_F32");
        });
}

template <NnUint dim>
void testShift_F32_F32() {
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint posPipeIndex = netBuilder->addPipe("POS", size2D(F_32, N_BATCHES, 1));
            NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_32, N_BATCHES, dim));
            NnUint yPipeIndex = netBuilder->addPipe("Y", size2D(F_32, 1, N_BATCHES * dim));
            segmentBuilder->addOp(
                OP_SHIFT, "shift", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerRawConfig(SRC_PIPE, yPipeIndex),
                size0(),
                NnShiftOpCodeConfig{posPipeIndex});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);
            float *xPipe = (float *)execution->pipes[1];
            float *yPipe = (float *)execution->pipes[2];

            float pos[N_BATCHES];
            for (NnUint b = 0; b < N_BATCHES; b++) {
                pos[b] = (float)b;
                for (NnUint i = 0; i < dim; i++)
                    xPipe[b * dim + i] = (float)(b * 100 + i);
            }

            device->data.pipes[0].get()->write((NnByte *)pos);

            // act
            executor->forward();

            // assert
            for (NnUint b = 0; b < N_BATCHES; b++) {
                for (NnUint i = 0; i < dim; i++) {
                    NnUint j = b * dim + i;
                    assertFloat(j, yPipe[j], (float)(b * 100 + i), 0.00001f);
                }
            }
            printOk("testShift_F32_F32");
        });
}

template <NnUint dim, NnUint nZ>
void testCast_F32_F32() {
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size3D(F_32, nZ, N_BATCHES, dim));
            NnUint yPipeIndex = netBuilder->addPipe("Y", size3D(F_32, nZ, N_BATCHES, dim));
            segmentBuilder->addOp(
                OP_CAST, "cast", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, yPipeIndex),
                size0(),
                NnCastOpCodeConfig{});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);
            float *xPipe = (float *)execution->pipes[0];
            float *yPipe = (float *)execution->pipes[1];

            for (NnUint i = 0; i < nZ * N_BATCHES * dim; i++)
                xPipe[i] = (float)(i + 1);

            // act
            executor->forward();

            // assert
            for (NnUint i = 0; i < nZ * N_BATCHES * dim; i++)
                assertFloat(i, yPipe[i], (float)(i + 1), 0.00001f);
            printOk("testCast_F32_F32");
        });
}

template <NnUint dim, NnUint nZ>
void testCast_F32_Q80() {
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size3D(F_32, nZ, N_BATCHES, dim));
            NnUint yPipeIndex = netBuilder->addPipe("Y", size3D(F_Q80, nZ, N_BATCHES, dim));
            segmentBuilder->addOp(
                OP_CAST, "cast", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, yPipeIndex),
                size0(),
                NnCastOpCodeConfig{});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);
            float *xPipe = (float *)execution->pipes[0];
            NnBlockQ80 *yPipe = (NnBlockQ80 *)execution->pipes[1];

            for (NnUint i = 0; i < nZ * N_BATCHES * dim; i++)
                xPipe[i] = (float)(i + 1);

            // act
            executor->forward();

            float yF32[nZ * N_BATCHES * dim];
            dequantizeQ80toF32(yPipe, yF32, nZ * N_BATCHES * dim, 1, 0);

            for (NnUint i = 0; i < nZ * N_BATCHES * dim; i++) {
                const float expectedV = (float)(i + 1);
                const float change = (yF32[i] - expectedV) / expectedV;
                assertFloat(i, change, 0.0, 0.009f);
            }
            printOk("testCast_F32_Q80");
        });
}

// F32 -> Q80 -> F32 round trip: the PP activation wire path. The shader pair is
// cast-forward-f32-q80 (quantize on the sender) and cast-forward-q80-f32
// (dequantize on the receiver), and after both the activation has to land back
// on the original FP32 values within Q80's per-block error.
template <NnUint dim, NnUint nZ>
void testCast_F32_Q80_F32_RoundTrip() {
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size3D(F_32, nZ, N_BATCHES, dim));
            NnUint qPipeIndex = netBuilder->addPipe("X_PP", size3D(F_Q80, nZ, N_BATCHES, dim));
            NnUint yPipeIndex = netBuilder->addPipe("Y", size3D(F_32, nZ, N_BATCHES, dim));
            segmentBuilder->addOp(
                OP_CAST, "pp_cast_out", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, qPipeIndex),
                size0(),
                NnCastOpCodeConfig{});
            segmentBuilder->addOp(
                OP_CAST, "pp_cast_in", 0,
                pointerBatchConfig(SRC_PIPE, qPipeIndex),
                pointerBatchConfig(SRC_PIPE, yPipeIndex),
                size0(),
                NnCastOpCodeConfig{});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);
            float *xPipe = (float *)execution->pipes[0];
            float *yPipe = (float *)execution->pipes[2];

            for (NnUint i = 0; i < nZ * N_BATCHES * dim; i++)
                xPipe[i] = (float)(i + 1);

            // act
            executor->forward();

            // assert: the round trip is the CPU oracle applied to the same row
            for (NnUint i = 0; i < nZ * N_BATCHES * dim; i++) {
                const float expectedV = (float)(i + 1);
                const float change = (yPipe[i] - expectedV) / expectedV;
                assertFloat(i, change, 0.0, 0.009f);
            }
            printOk("testCast_F32_Q80_F32_RoundTrip");
        });
}

template <NnRopeType ropeType, void (*assertOutput)(float *x0, float *x1)>
void testRope_F32_F32() {
    #define ROPE_DIM 2048
    #define ROPE_KV_DIM 512
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            const NnUint nHeads = 32;
            const NnUint seqLen = 4096;
            const NnRopeSlice slice = sliceRope(ropeType, ROPE_DIM, ROPE_KV_DIM, 8, 1, seqLen, ROPE_DIM / nHeads, 500000.0f, 0);

            NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_32, N_BATCHES, ROPE_DIM));
            NnUint posPipeIndex = netBuilder->addPipe("POS", size2D(F_32, N_BATCHES, 1));
            NnUint ropeCacheBufferIndex = nodeBuilder->addBuffer("ropeCache", slice.cacheSize);
            NnUint isQ = 1;

            segmentBuilder->addOp(
                OP_ROPE, "rope_llama", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                size0(),
                NnRopeOpConfig{ropeType, isQ, posPipeIndex, ropeCacheBufferIndex, 32.0f, 1.0f, 4.0f, 8192, slice});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(2);

            float *xPipe = (float *)execution->pipes[0];
            float pos[N_BATCHES];
            pos[0] = (float)6;
            pos[1] = (float)31;

            for (NnUint b = 0; b < N_BATCHES; b++) {
                for (NnUint i = 0; i < ROPE_DIM; i++)
                    xPipe[b * ROPE_DIM + i] = 1.0f;
            }

            device->data.pipes[1].get()->write((NnByte *)pos);

            // act
            executor->forward();

            // assert
            float *x0 = &xPipe[0 * ROPE_DIM];
            float *x1 = &xPipe[1 * ROPE_DIM];
            assertOutput(x0, x1);
        });
}

void assertRopeLlama_F32_F32(float *x0, float *x1) {
    const float t = 0.000001f;

    assertFloat(0, x0[0], 1.239586f, t);
    assertFloat(1, x0[1], 0.680755f, t);
    assertFloat(2, x0[2], 0.077202f, t);
    assertFloat(3, x0[3], -1.412105f, t);
    assertFloat(1988, x0[1988], -1.356766f, t);
    assertFloat(2022, x0[2022], 0.999923f, t);
    assertFloat(2023, x0[2023], 1.000077f, t);

    assertFloat(0, x1[0], 1.318780f, t);
    assertFloat(1, x1[1], 0.510705f, t);
    assertFloat(1078, x1[1078], 0.999985f, t);
    assertFloat(1078, x1[1079], 1.000015f, t);
}

void assertRopeFalcon_F32_F32(float *x0, float *x1) {
    const float t = 0.000001f;

    assertFloat(0, x0[0], 1.239586f, t);
    assertFloat(1, x0[1], 0.077202f, t);
    assertFloat(2, x0[2], -1.356766f, t);
    assertFloat(3, x0[3], -1.164938f, t);
    assertFloat(1988, x0[1988], -0.522115f, t);
    assertFloat(1988, x0[1989], 0.018772f, t);
    assertFloat(2022, x0[2022], 1.361834f, t);
    assertFloat(2023, x0[2023], 1.276253f, t);

    assertFloat(0, x1[0], 1.318780f, t);
    assertFloat(1, x1[1], -1.139289f, t);
    assertFloat(1, x1[2], -0.417384f, t);
    assertFloat(1, x1[3], -1.291486f, t);
    assertFloat(1078, x1[1078], 1.003737f, t);
    assertFloat(1078, x1[1079], 1.002481f, t);
}

void testRopeLlama_F32_F32() {
    testRope_F32_F32<NnRopeType::ROPE_LLAMA, assertRopeLlama_F32_F32>();
    printOk("testRopeLlama_F32_F32");
}

void testRopeFalcon_F32_F32() {
    testRope_F32_F32<NnRopeType::ROPE_FALCON, assertRopeFalcon_F32_F32>();
    printOk("testRopeFalcon_F32_F32");
}

template <NnUint N, NnUint D>
void testMatmul_F32_F32_F32() {
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_32, N_BATCHES, N));
            NnUint yPipeIndex = netBuilder->addPipe("Y", size2D(F_32, N_BATCHES, D));
            NnUint nullBufferIndex = nodeBuilder->addBuffer("null", size1D(F_32, 1u));
            segmentBuilder->addOp(
                OP_MATMUL, "matmul", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, yPipeIndex),
                size2D(F_32, N, D),
                NnMatmulOpConfig{0u, 0u, nullBufferIndex});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);
            float *xPipe = (float *)execution->pipes[0];
            float *yPipe = (float *)execution->pipes[1];

            float weight[N * D];
            for (NnUint i = 0; i < N_BATCHES * N; i++)
                xPipe[i] = i * 0.0001f;
            for (NnUint i = 0; i < N * D; i++)
                weight[i] = i * 0.000001f;
            executor->loadWeight("matmul", 0u, 0u, N * D * sizeof(float), (NnByte *)weight);

            // act
            executor->forward();

            // assert
            for (NnUint b = 0; b < N_BATCHES; b++) {
                for (NnUint d = 0; d < D; d++) {
                    float sum = 0.0f;
                    for (NnUint n = 0; n < N; n++)
                        sum += xPipe[b * N + n] * weight[d * N + n];

                    const NnUint p = b * D + d;
                    assertFloat(p, yPipe[p], sum, 0.0002f);
                }
            }
            printOk("testMatmul_F32_F32_F32");
        });
}

void testMatmul_F32_F32_F32_expert() {
    #define MATMUL_F32_N 4
    #define MATMUL_F32_D 1
    #define MATMUL_F32_E 4
    #define MATMUL_F32_A 2
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size3D(F_32, MATMUL_F32_A, N_BATCHES, MATMUL_F32_N));
            NnUint yPipeIndex = netBuilder->addPipe("Y", size3D(F_32, MATMUL_F32_A, N_BATCHES, MATMUL_F32_D));
            NnUint activeExpertIndexesIndex = nodeBuilder->addBuffer("indexes", size2D(F_32, N_BATCHES, MATMUL_F32_A));
            segmentBuilder->addOp(
                OP_MATMUL, "matmul", 0u,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, yPipeIndex),
                size3D(F_32, MATMUL_F32_E, MATMUL_F32_N, MATMUL_F32_D),
                NnMatmulOpConfig{MATMUL_F32_E, MATMUL_F32_A, activeExpertIndexesIndex});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);
            float *xPipe = (float *)execution->pipes[0]; // (A, N_BATCHES, N)
            float *yPipe = (float *)execution->pipes[1]; // (A, N_BATCHES, D)

            constexpr NnUint wSize = MATMUL_F32_N * MATMUL_F32_D;
            constexpr NnUint wSizeBytes = wSize * sizeof(float);
            float weight[wSize];
            float indexes[N_BATCHES * MATMUL_F32_A];

            for (NnUint e = 0u; e < MATMUL_F32_E; e++) {
                for (NnUint i = 0u; i < wSize; i++)
                    weight[i] = 0.1f * (float)(e + 1);
                executor->loadWeight("matmul", 0u, wSizeBytes * e, wSizeBytes, (NnByte *)weight);
            }

            for (NnUint i = 0u; i < MATMUL_F32_A * N_BATCHES; i++)
                indexes[i] = (float)(i % MATMUL_F32_E); // 0, 1, 2, 3, 0, 1, 2, 3, ...
            for (NnUint i = 0; i < MATMUL_F32_A * N_BATCHES * MATMUL_F32_N; i++)
                xPipe[i] = (float)(i / MATMUL_F32_N + 1); // 1.0, 1.0, ... 2.0, 2.0, ...

            device->data.buffers[0].get()->write((NnByte *)indexes);

            executor->forward();

            float t = 0.0001f;
            assertFloat(0, yPipe[0], 0.1f /* index=0, e=0 */ * (4 * 1.0f), t);
            assertFloat(1, yPipe[1], 0.3f /* index=2, e=2 */ * (4 * 2.0f), t);
            assertFloat(2, yPipe[2], 0.1f /* index=4, e=0 */ * (4 * 3.0f), t);
            assertFloat(3, yPipe[3], 0.3f /* index=6, e=2 */ * (4 * 4.0f), t);

            assertFloat(4, yPipe[4], 0.2f /* index=1, e=1 */ * (4 * 5.0f), t);
            assertFloat(5, yPipe[5], 0.4f /* index=3, e=3 */ * (4 * 6.0f), t);
            assertFloat(6, yPipe[6], 0.2f /* index=5, e=1 */ * (4 * 7.0f), t);
            assertFloat(7, yPipe[7], 0.4f /* index=7, e=3 */ * (4 * 8.0f), t);

            printOk("testMatmul_F32_F32_F32_expert");
        });
}

template <NnUint N, NnUint D>
void testMatmul_Q80_Q40_F32() {
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_Q80, N_BATCHES, N));
            NnUint yPipeIndex = netBuilder->addPipe("Y", size2D(F_32, N_BATCHES, D));
            NnUint nullBufferIndex = nodeBuilder->addBuffer("null", size1D(F_32, 1u));
            segmentBuilder->addOp(
                OP_MATMUL, "matmul", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, yPipeIndex),
                size2D(F_Q40, N, D),
                NnMatmulOpConfig{0u, 0u, nullBufferIndex});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);
            NnBlockQ80 *xPipe = (NnBlockQ80 *)execution->pipes[0];
            float *yPipe = (float *)execution->pipes[1];

            constexpr NnUint xSize = N_BATCHES * N;
            constexpr NnUint weightSize = N * D;
            constexpr NnUint weightBlocks = weightSize / Q40_BLOCK_SIZE;

            std::unique_ptr<float[]> x(new float[xSize]);
            std::unique_ptr<float[]> weight(new float[weightSize]);
            std::unique_ptr<NnBlockQ40[]> weightQ40(new NnBlockQ40[weightBlocks]);

            for (NnUint i = 0; i < xSize; i++)
                x[i] = 0.1f + (i / (float)N - 0.5f) * 0.0005f;
            for (NnUint i = 0; i < weightSize; i++)
                weight[i] = 0.1f + (i / (float)D - 0.5f) * 0.0005f;

            quantizeF32toQ80(x.get(), xPipe, xSize, 1, 0);
            quantizeF32toQ40(weight.get(), weightQ40.get(), weightSize, 1, 0);

            executor->loadWeight("matmul", 0u, 0u, weightBlocks * sizeof(NnBlockQ40), (NnByte *)weightQ40.get());

            // act
            executor->forward();

            // assert
            for (NnUint b = 0; b < N_BATCHES; b++) {
                for (NnUint d = 0; d < D; d++) {
                    float sum = 0.0f;
                    for (NnUint n = 0; n < N; n++)
                        sum += x[b * N + n] * weight[d * N + n];
                    const NnUint p = b * D + d;

                    const float err = sum == 0.0 ? (yPipe[p] - sum) : (yPipe[p] - sum) / sum;
                    // printf("[%d] %f %f (%f)\n", b, yPipe[p], sum, err);
                    assertFloat(p, err, 0.0f, 0.009f);
                }
            }
            printOk("testMatmul_Q80_Q40_F32");
        });
}

void testMultiheadAtt_F32_F32() {
    #define MULTIHEAD_ATT_DIM 128
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            const NnUint nHeads = 32;
            const NnUint nKvHeads = 8;
            const NnUint headDim = MULTIHEAD_ATT_DIM / nHeads;
            const NnUint seqLen = 4096;
            const NnUint qSliceD0 = 2048;
            const NnUint kvDim0 = 512;
            const NnKvCacheSlice kvCacheSlice = sliceKvCache(kvDim0, seqLen, 1);
            const NnMultiHeadAttSlice multiHeadAttSlice = sliceMultiHeadAtt(nHeads, seqLen, 1, N_BATCHES);

            NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_32, N_BATCHES, MULTIHEAD_ATT_DIM));
            NnUint posPipeIndex = netBuilder->addPipe("POS", size2D(F_32, N_BATCHES, 1));
            NnUint qBufferIndex = nodeBuilder->addBuffer("POS", size2D(F_32, N_BATCHES, qSliceD0));
            NnUint kCacheBufferIndex = nodeBuilder->addBuffer("kCache", kvCacheSlice.keySize);
            NnUint vCacheBufferIndex = nodeBuilder->addBuffer("vCache", kvCacheSlice.valueSize);
            NnUint attCacheBufferIndex = nodeBuilder->addBuffer("vCache", multiHeadAttSlice.attSize);

            segmentBuilder->addOp(
                OP_MULTIHEAD_ATT, "multihead_att", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                size0(),
                NnMultiHeadAttOpConfig{nHeads, nHeads, nKvHeads, headDim, seqLen, qSliceD0, kvDim0,
                    0u, qSliceD0, 0u, kvDim0,
                    posPipeIndex, qBufferIndex, kCacheBufferIndex, vCacheBufferIndex, attCacheBufferIndex});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // TODO: for now this is a smoke test
            execution->setBatchSize(N_BATCHES);
            executor->forward();
            printOk("testMultiheadAtt_F32_F32");
        });
}

template <NnUint dim, NnUint nZ>
void testSoftmax_F32_F32() {
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size3D(F_32, nZ, N_BATCHES, dim));
            segmentBuilder->addOp(OP_SOFTMAX, "softmax", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                size0(),
                NnSoftmaxOpCodeConfig{});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);

            float *xPipe = (float *)execution->pipes[0];

            for (NnUint z = 0u; z < nZ; z++) {
                float *xPipeZ = &xPipe[z * N_BATCHES * dim];
                for (NnUint b = 0; b < N_BATCHES; b++) {
                    const NnUint offset = b * dim;
                    for (NnUint i = 0u; i < dim; i++)
                        xPipeZ[offset + i] = i / (float)dim + (float)b;
                }
            }

            // act
            executor->forward();

            // assert
            float t = 0.00001f;
            for (NnUint z = 0u; z < nZ; z++) {
                float *xPipeZ = &xPipe[z * N_BATCHES * dim];
                for (NnUint b = 0; b < N_BATCHES; b++) {
                    const NnUint offset = b * dim;
                    float max = ((dim - 1) / (float)dim) + (float)b;
                    for (NnUint i = 0u; i < dim; i++) {
                        const float v = i / (float)dim + (float)b;
                        const float expectedOutput = expf(v - max);
                        assertFloat(offset + i, xPipeZ[offset + i], expectedOutput, t);
                    }
                }
            }

            printOk("testSoftmax_F32_F32");
        });
}

void testScale_F32_F32() {
    #define SCALE_F32_N_Z 4
    #define SCALE_F32_DIM 64
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size3D(F_32, SCALE_F32_N_Z, N_BATCHES, SCALE_F32_DIM));
            NnUint scaleBufferIndex = nodeBuilder->addBuffer("scale", size3D(F_32, SCALE_F32_N_Z, SCALE_F32_DIM, 1u));
            segmentBuilder->addOp(OP_SCALE, "scale", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                size0(),
                NnScaleOpCodeConfig{scaleBufferIndex, NnTensorView{0u, 0u, 0u, 0u, 1u}});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);

            float *xPipe = (float *)execution->pipes[0];
            float scale[SCALE_F32_N_Z * SCALE_F32_DIM];

            for (NnUint z = 0u; z < SCALE_F32_N_Z; z++) {
                const NnUint zOffset = z * N_BATCHES * SCALE_F32_DIM;
                for (NnUint y = 0u; y < N_BATCHES; y++) {
                    scale[z * N_BATCHES + y] = 0.5f * (float)(z * 100 + y);
                    for (NnUint i = 0; i < SCALE_F32_DIM; i++)
                        xPipe[zOffset + y * SCALE_F32_DIM + i] = (float)(z * 10000 + y * 100 + i);
                }
            }

            device->data.buffers[0].get()->write((NnByte *)scale);

            // act
            executor->forward();

            // assert
            for (NnUint z = 0u; z < SCALE_F32_N_Z; z++) {
                const NnUint zOffset = z * N_BATCHES * SCALE_F32_DIM;
                for (NnUint y = 0u; y < N_BATCHES; y++) {
                    for (NnUint i = 0; i < SCALE_F32_DIM; i++) {
                        const NnUint p = zOffset + y * SCALE_F32_DIM + i;
                        const float v = xPipe[p];
                        const float expectedOutput = (float)(z * 10000 + y * 100 + i) * 0.5f * (float)(z * 100 + y);
                        assertFloat(p, v, expectedOutput, 0.00001f);
                    }
                }
            }

            printOk("testScale_F32_F32");
        });
}

void testMoeGate_F32_F32() {
    #define MOE_GATE_F32_DIM 8
    #define MOE_GATE_F32_K 4
    execute(
        [](NnNetConfigBuilder *netBuilder, NnNodeConfigBuilder *nodeBuilder, NnSegmentConfigBuilder *segmentBuilder) {
            NnUint xPipeIndex = netBuilder->addPipe("X", size2D(F_32, N_BATCHES, MOE_GATE_F32_DIM));
            NnUint gPipeIndex = netBuilder->addPipe("g", size3D(F_32, MOE_GATE_F32_K, N_BATCHES, 1u));
            NnUint indexesBufferIndex = nodeBuilder->addBuffer("i", size2D(F_32, N_BATCHES, MOE_GATE_F32_K));
            segmentBuilder->addOp(OP_MOE_GATE, "moe_gate", 0,
                pointerBatchConfig(SRC_PIPE, xPipeIndex),
                pointerBatchConfig(SRC_PIPE, gPipeIndex),
                size0(),
                NnMoeGateOpCodeConfig{MOE_GATE_F32_K, 0u, indexesBufferIndex});
        },
        [](NnExecutor *executor, NnNetExecution *execution, NnVulkanDevice *device) {
            // arrange
            execution->setBatchSize(N_BATCHES);

            float *xPipe = (float *)execution->pipes[0];
            float *gPipe = (float *)execution->pipes[1];
            xPipe[0] = 3.0f;
            xPipe[1] = 1.0f;
            xPipe[2] = 6.0f;
            xPipe[3] = 5.0f;
            xPipe[4] = 8.0f;
            xPipe[5] = 4.0f;
            xPipe[6] = 2.0f;
            xPipe[7] = 7.0f;

            // act
            executor->forward();

            float pos[N_BATCHES * MOE_GATE_F32_K];
            device->data.buffers[0].get()->read((NnByte *)pos);

            // assert
            const float t = 0.00001f;
            assertFloat(0, gPipe[0 * N_BATCHES], 8.0f, t);
            assertFloat(1, gPipe[1 * N_BATCHES], 7.0f, t);
            assertFloat(2, gPipe[2 * N_BATCHES], 6.0f, t);
            assertFloat(3, gPipe[3 * N_BATCHES], 5.0f, t);

            assertFloat(100, pos[0], 4.0f, t);
            assertFloat(101, pos[1], 7.0f, t);
            assertFloat(102, pos[2], 2.0f, t);
            assertFloat(103, pos[3], 3.0f, t);

            printOk("testMoeGate_F32_F32");
        });
}

// ======================================================================================
// Mixed-precision (F_Q4_KV / F_Q2_KV) KV cache on Vulkan
// ======================================================================================

// One-node Vulkan graph: shift_k -> shift_v -> multihead_att over a quantized KV
// cache pair, driven straight through NnVulkanDeviceSegment::forward so the test
// can control positions / slots / batch composition per step.
struct VulkanKvQuantNet {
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

    // Config storage must outlive build(): the device keeps pointers into it.
    NnPipeConfig pipesMem[5];
    NnBufferConfig buffersMem[4];
    NnOpConfig opsMem[3];
    NnSegmentConfig segmentsMem[1];
    NnPreSyncConfig preSyncsMem[2];
    NnShiftOpCodeConfig shiftKCfg{};
    NnShiftOpCodeConfig shiftVCfg{};
    NnMultiHeadAttOpConfig mhaCfg{};
    NnNetConfig net{};
    NnNodeConfig node{};
    NnNetExecution *execution = nullptr;
    NnVulkanDevice *device = nullptr;
    std::unique_ptr<NnVulkanDeviceSegment> segment;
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
        if (isKvQuantFloatType(kvType)) {
            buffers[1] = {(char *)"kvq_k_cache", sizeKvCacheK(kvType, nSlots, SeqLen, width)};
            buffers[2] = {(char *)"kvq_v_cache", sizeKvCacheV(kvType, nSlots, SeqLen, width)};
        } else {
            buffers[1] = {(char *)"kvq_k_cache", size2D(F_32, nSlots * SeqLen, width)};
            buffers[2] = {(char *)"kvq_v_cache", size2D(F_32, nSlots * SeqLen, width)};
        }
        buffers[3] = {(char *)"kvq_att", size2D(F_32, maxBatch, nHeads0 * SeqLen)};
        qBuf = 0u; kBuf = 1u; vBuf = 2u; attBuf = 3u;
        std::memcpy(buffersMem, buffers, sizeof(buffersMem));

        const bool quant = isKvQuantFloatType(kvType);
        // kvSlotStride: quantized K counts bytes per slot, quantized V counts
        // token rows, F_32 caches keep the plain element stride.
        const NnUint kSlotStride = quant
            ? (NnUint)sizeKvCacheK(kvType, nSlots, SeqLen, width).nBytesXY
            : SeqLen * width;
        const NnUint vSlotStride = quant ? SeqLen : SeqLen * width;
        const NnUint dstRowStride = headSliced ? kvStride : 0u;
        const NnUint dstColStart = headSliced ? kvStart : 0u;

        shiftKCfg = NnShiftOpCodeConfig{posPipe, dstColStart, dstRowStride, headDim, slotPipe, kSlotStride, (NnUint)KV_ROLE_K};
        shiftVCfg = NnShiftOpCodeConfig{posPipe, dstColStart, dstRowStride, headDim, slotPipe, vSlotStride, (NnUint)KV_ROLE_V};
        mhaCfg = NnMultiHeadAttOpConfig{
            nHeads, nHeads0, nKvHeads, headDim, SeqLen,
            qSliceD0, kvDim0,
            qStart, qStride,
            kvStart, kvStride,
            posPipe, qBuf, kBuf, vBuf, attBuf, slotPipe, vSlotStride};

        NnOpConfig ops[3];
        std::memset(ops, 0, sizeof(ops));
        ops[0].code = OP_SHIFT; ops[0].name = (char *)"kvq_shift_k"; ops[0].index = 0u;
        ops[0].input = pointerBatchConfig(SRC_PIPE, xkPipe);
        ops[0].output = pointerRawConfig(SRC_BUFFER, kBuf);
        ops[0].weightSize = size0(); ops[0].config = (NnByte *)&shiftKCfg; ops[0].configSize = sizeof(NnShiftOpCodeConfig);
        ops[1].code = OP_SHIFT; ops[1].name = (char *)"kvq_shift_v"; ops[1].index = 1u;
        ops[1].input = pointerBatchConfig(SRC_PIPE, xvPipe);
        ops[1].output = pointerRawConfig(SRC_BUFFER, vBuf);
        ops[1].weightSize = size0(); ops[1].config = (NnByte *)&shiftVCfg; ops[1].configSize = sizeof(NnShiftOpCodeConfig);
        ops[2].code = OP_MULTIHEAD_ATT; ops[2].name = (char *)"kvq_att"; ops[2].index = 2u;
        ops[2].input = pointerBatchConfig(SRC_PIPE, outPipe);
        ops[2].output = pointerBatchConfig(SRC_PIPE, outPipe);
        ops[2].weightSize = size0(); ops[2].config = (NnByte *)&mhaCfg; ops[2].configSize = sizeof(NnMultiHeadAttOpConfig);
        std::memcpy(opsMem, ops, sizeof(opsMem));

        segmentsMem[0].nOps = 3u;
        segmentsMem[0].ops = opsMem;
        segmentsMem[0].nSyncs = 0u;
        segmentsMem[0].syncs = nullptr;

        net.nBatches = maxBatch;
        net.nNodes = 1u;
        net.nPipes = 5u;
        net.pipes = pipesMem;
        // POS and SLOT reach the shaders only through the op configs, so the
        // segment never uploads them as a primary input; declaring them as
        // pre-sync pipes is exactly how llm.cpp feeds them.
        net.nPreSyncs = 2u;
        preSyncsMem[0] = {(NnUint)posPipe};
        preSyncsMem[1] = {(NnUint)slotPipe};
        net.preSyncs = preSyncsMem;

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
        device = new NnVulkanDevice(gpuIndex, &net, &node, execution, nullptr);
        segment.reset((NnVulkanDeviceSegment *)device->createSegment(0u));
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

    // Runs one forward over `batch` rows. kRows / vRows are the FP32 references
    // kept in sync with the cache contents (indexed slot * SeqLen + pos).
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
        device->data.buffers[qBuf].get()->write((const NnByte *)q.data());
    }
};

// Analytic attention reference over FP32 token rows with per-slot caches and
// head slicing (the GQA mapping mirrors the device shaders).
static void applyMultiheadAttKvExpected(
    std::vector<float> &output,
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
    std::vector<float> scores(cfg.seqLen, 0.0f);
    for (NnUint y = 0u; y < batchSize; ++y) {
        const NnUint pos = (NnUint)positions[y];
        const NnUint slotId = (kvSlotStrideV != 0u) ? (NnUint)slots[y] : 0u;
        for (NnUint h = 0u; h < cfg.nHeads0; ++h) {
            const NnUint globalQHead = qHeadStart + h;
            const NnUint localKvHead = globalQHead / kvMul - kvHeadStart;
            const NnUint qOffset = y * cfg.qStride + cfg.qStart + h * cfg.headDim;
            const NnUint kvOffset = cfg.kvStart + localKvHead * cfg.headDim;
            float maxScore = -std::numeric_limits<float>::infinity();
            for (NnUint p = 0u; p <= pos; ++p) {
                float score = 0.0f;
                const std::vector<float> &row = kRows[slotId * cfg.seqLen + p];
                for (NnUint i = 0u; i < cfg.headDim; ++i)
                    score += query[qOffset + i] * row[kvOffset + i];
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
                for (NnUint p = 0u; p <= pos; ++p)
                    acc += (scores[p] / sum) * vRows[slotId * cfg.seqLen + p][kvOffset + i];
                output[y * cfg.qSliceD0 + h * cfg.headDim + i] = acc;
            }
        }
    }
}

// Crosses both seal boundaries (32 / 64) with a multi-token prefill, replays
// pos 30/31 and 62/63, and drives a two-slot batch step, comparing every
// checkpoint against the FP32 analytic reference.
static void runKvQuantAttentionScenario(NnUint gpuIndex, NnFloatType kvType, bool headSliced, float maxAbsError) {
    const NnUint seqLen = VulkanKvQuantNet::SeqLen;
    const NnUint kvWidth = 2u * 32u;
    std::vector<std::vector<float>> kRows(2u * seqLen), vRows(2u * seqLen);
    for (NnUint i = 0u; i < kRows.size(); ++i) {
        kRows[i].assign(kvWidth, 0.0f);
        vRows[i].assign(kvWidth, 0.0f);
    }

    VulkanKvQuantNet g;
    g.build(kvType, headSliced);
    g.start(gpuIndex);

    std::vector<float> query(g.maxBatch * g.qStride, 0.0f);
    for (NnUint y = 0u; y < g.maxBatch; ++y)
        for (NnUint i = 0u; i < g.qStride; ++i)
            query[y * g.qStride + i] = kvqValue(y, i, 3u);
    g.fillQuery(query);

    auto check = [&](NnUint batch, const std::vector<float> &positions, const std::vector<float> &slots, const char *name) {
        std::vector<float> got;
        g.readOutput(got);
        std::vector<float> expected(g.maxBatch * g.qSliceD0, 0.0f);
        applyMultiheadAttKvExpected(expected, query, kRows, vRows, positions, slots, g.mhaCfg, g.SeqLen, batch);
        std::vector<float> gotRows(batch * g.qSliceD0), expectedRows(batch * g.qSliceD0);
        for (NnUint y = 0u; y < batch; ++y) {
            std::memcpy(&gotRows[y * g.qSliceD0], &got[y * g.qSliceD0], g.qSliceD0 * sizeof(float));
            std::memcpy(&expectedRows[y * g.qSliceD0], &expected[y * g.qSliceD0], g.qSliceD0 * sizeof(float));
        }
        expectNear(name, gotRows, expectedRows, maxAbsError);
    };

    auto step = [&](NnUint pos, NnUint slot, const char *name) {
        std::vector<float> positions(1u, (float)pos);
        std::vector<float> slots1(1u, (float)slot);
        g.runStep(positions, slots1, 1u, kRows, vRows);
        if (name != nullptr) check(1u, positions, slots1, name);
    };

    // Prefill chunk (positions 0..7 in one forward), then token by token.
    {
        std::vector<float> positions(8u), slots(8u, 0.0f);
        for (NnUint y = 0u; y < 8u; ++y) positions[y] = (float)y;
        g.runStep(positions, slots, 8u, kRows, vRows);
        char name[128];
        std::snprintf(name, sizeof(name), "Vulkan %s KV prefill oracle (%s)",
            floatTypeToString(kvType), headSliced ? "head-sliced" : "full");
        check(8u, positions, slots, name);
    }
    for (NnUint pos = 8u; pos <= 69u; ++pos) {
        if (pos == 31u || pos == 40u || pos == 63u || pos == 69u) {
            char name[128];
            std::snprintf(name, sizeof(name), "Vulkan %s KV decode pos=%u oracle (%s)",
                floatTypeToString(kvType), (unsigned)pos, headSliced ? "head-sliced" : "full");
            step(pos, 0u, name);
        } else {
            step(pos, 0u, nullptr);
        }
    }

    // Rollback replay across the first seal boundary, then rewrite the window.
    step(30u, 0u, nullptr);
    step(31u, 0u, nullptr);
    for (NnUint pos = 32u; pos <= 46u; ++pos) step(pos, 0u, nullptr);
    check(1u, std::vector<float>(1u, 46.0f), std::vector<float>(1u, 0.0f),
        "Vulkan KV replay oracle pos=46");

    // Rollback replay across the second seal boundary.
    step(62u, 0u, nullptr);
    step(63u, 0u, nullptr);
    for (NnUint pos = 64u; pos <= 70u; ++pos) step(pos, 0u, nullptr);
    check(1u, std::vector<float>(1u, 70.0f), std::vector<float>(1u, 0.0f),
        "Vulkan KV replay oracle pos=70");

    // Two-slot batch: slot 0 continues at 71, slot 1 starts at 0.
    {
        std::vector<float> positions(2u), slots(2u);
        positions[0] = 71.0f; slots[0] = 0.0f;
        positions[1] = 0.0f; slots[1] = 1.0f;
        g.runStep(positions, slots, 2u, kRows, vRows);
        check(2u, positions, slots, "Vulkan KV multi-slot oracle");
    }

    g.release();
    std::printf("Vulkan %s KV attention tests (%s): ok\n",
        floatTypeToString(kvType), headSliced ? "head-sliced" : "full");
}

static void testKvQuantShiftAndMha(NnUint gpuIndex) {
    // The F_32 pass exercises the same graph and step sequence through the
    // legacy shaders, so a plumbing regression cannot hide behind the
    // quantization tolerance.
    runKvQuantAttentionScenario(gpuIndex, F_32, false, 0.001f);
    runKvQuantAttentionScenario(gpuIndex, F_Q4_KV, false, 0.06f);
    runKvQuantAttentionScenario(gpuIndex, F_Q2_KV, false, 0.45f);
    runKvQuantAttentionScenario(gpuIndex, F_Q4_KV, true, 0.06f);
    runKvQuantAttentionScenario(gpuIndex, F_Q2_KV, true, 0.45f);
    printOk("testKvQuantShiftAndMha");
}

static void testKvQuantConvertAndRowTransfer(NnUint gpuIndex) {
    const NnUint seqLen = VulkanKvQuantNet::SeqLen;
    const NnUint kvWidth = 2u * 32u;

    std::vector<std::vector<float>> kRows(2u * seqLen), vRows(2u * seqLen);
    for (NnUint i = 0u; i < kRows.size(); ++i) {
        kRows[i].assign(kvWidth, 0.0f);
        vRows[i].assign(kvWidth, 0.0f);
    }

    // ---- Part 1: single-row export / import across precisions (Q2 -> Q4) ----
    VulkanKvQuantNet src;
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

    for (NnUint p = 0u; p <= 40u; ++p) {
        std::vector<float> kRow, vRow;
        if (!src.segment->exportLayerKvRow(2u, p, kvWidth, kRow, vRow))
            throw std::runtime_error("Vulkan Q2 KV export returned false");
        std::vector<float> expK(kvWidth), expV(kvWidth);
        for (NnUint c = 0u; c < kvWidth; ++c) {
            expK[c] = kRows[p][c];
            expV[c] = vRows[p][c];
        }
        expectNear("Vulkan Q2 KV export key", kRow, expK, 0.30f);
        expectNear("Vulkan Q2 KV export value", vRow, expV, 0.30f);
    }

    // Import those rows into a fresh Q4 cache and keep decoding on it.
    VulkanKvQuantNet dst;
    dst.build(F_Q4_KV, false);
    dst.start(gpuIndex);
    dst.fillQuery(query);
    for (NnUint p = 0u; p <= 40u; ++p) {
        std::vector<float> kRow, vRow;
        if (!src.segment->exportLayerKvRow(2u, p, kvWidth, kRow, vRow))
            throw std::runtime_error("Vulkan Q2 KV export (2nd pass) returned false");
        if (!dst.segment->applyTransferredKvRow(2u, p, kRow, vRow))
            throw std::runtime_error("Vulkan Q4 KV apply returned false");
    }
    {
        std::vector<float> positions(8u), slots(8u, 0.0f);
        for (NnUint y = 0u; y < 8u; ++y) positions[y] = (float)(41u + y);
        dst.runStep(positions, slots, 8u, kRows, vRows);
        std::vector<float> expected(dst.maxBatch * dst.qSliceD0, 0.0f);
        std::vector<float> posV(positions.begin(), positions.begin() + 8u);
        std::vector<float> slotV(8u, 0.0f);
        applyMultiheadAttKvExpected(expected, query, kRows, vRows, posV, slotV, dst.mhaCfg, dst.SeqLen, 8u);
        std::vector<float> got;
        dst.readOutput(got);
        std::vector<float> gotRows(8u * dst.qSliceD0), expectedRows(8u * dst.qSliceD0);
        for (NnUint y = 0u; y < 8u; ++y) {
            std::memcpy(&gotRows[y * dst.qSliceD0], &got[y * dst.qSliceD0], dst.qSliceD0 * sizeof(float));
            std::memcpy(&expectedRows[y * dst.qSliceD0], &expected[y * dst.qSliceD0], dst.qSliceD0 * sizeof(float));
        }
        expectNear("Vulkan Q4-from-Q2 attention", gotRows, expectedRows, 0.05f);
    }

    // ---- Part 2: in-place GPU conversion (Q2 -> Q4 -> F_32) ---------------
    {
        NnUint filled = 41u;
        const bool okQ4 = src.device->convertKvBufferPair(
            src.kBuf, src.vBuf,
            sizeKvCacheK(F_Q4_KV, src.nSlots, seqLen, kvWidth),
            sizeKvCacheV(F_Q4_KV, src.nSlots, seqLen, kvWidth),
            kvWidth, src.nSlots, filled);
        if (!okQ4) throw std::runtime_error("Vulkan Q2->Q4 convertKvBufferPair returned false");
        if (src.node.buffers[src.kBuf].size.floatType != F_Q4_KV ||
            src.node.buffers[src.vBuf].size.floatType != F_Q4_KV)
            throw std::runtime_error("Vulkan Q2->Q4 conversion did not update buffer types");
        src.segment->refreshPointers();
        std::printf("Vulkan convert Q2->Q4: ok\n");
        for (NnUint pos = 41u; pos <= 50u; ++pos) {
            std::vector<float> positions(1u, (float)pos);
            std::vector<float> slots(1u, 0.0f);
            src.runStep(positions, slots, 1u, kRows, vRows);
        }
        {
            std::vector<float> positions(1u, 50.0f);
            std::vector<float> slots(1u, 0.0f);
            std::vector<float> expected(src.maxBatch * src.qSliceD0, 0.0f);
            applyMultiheadAttKvExpected(expected, query, kRows, vRows, positions, slots, src.mhaCfg, src.SeqLen, 1u);
            std::vector<float> got;
            src.readOutput(got);
            std::vector<float> gotRow(got.begin(), got.begin() + src.qSliceD0);
            std::vector<float> expectedRow(expected.begin(), expected.begin() + src.qSliceD0);
            expectNear("Vulkan Q4-converted attention pos=50", gotRow, expectedRow, 0.05f);
        }
        filled = 51u;
        const bool okF32 = src.device->convertKvBufferPair(
            src.kBuf, src.vBuf,
            size2D(F_32, seqLen * src.nSlots, kvWidth),
            size2D(F_32, seqLen * src.nSlots, kvWidth),
            kvWidth, src.nSlots, filled);
        if (!okF32) throw std::runtime_error("Vulkan Q4->F32 convertKvBufferPair returned false");
        if (src.node.buffers[src.kBuf].size.floatType != F_32)
            throw std::runtime_error("Vulkan Q4->F32 conversion did not update buffer types");
        src.segment->refreshPointers();
        std::printf("Vulkan convert Q4->F32: ok\n");
        for (NnUint pos = 51u; pos <= 54u; ++pos) {
            std::vector<float> positions(1u, (float)pos);
            std::vector<float> slots(1u, 0.0f);
            src.runStep(positions, slots, 1u, kRows, vRows);
        }
        {
            std::vector<float> positions(1u, 54.0f);
            std::vector<float> slots(1u, 0.0f);
            std::vector<float> expected(src.maxBatch * src.qSliceD0, 0.0f);
            applyMultiheadAttKvExpected(expected, query, kRows, vRows, positions, slots, src.mhaCfg, src.SeqLen, 1u);
            std::vector<float> got;
            src.readOutput(got);
            std::vector<float> gotRow(got.begin(), got.begin() + src.qSliceD0);
            std::vector<float> expectedRow(expected.begin(), expected.begin() + src.qSliceD0);
            expectNear("Vulkan F32-promoted attention pos=54", gotRow, expectedRow, 0.05f);
        }
    }
    src.release();
    dst.release();

    // ---- Part 3: F32 -> Q2 demotion plus a rollback replay ----------------
    {
        VulkanKvQuantNet g;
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
        if (!okQ2) throw std::runtime_error("Vulkan F32->Q2 convertKvBufferPair returned false");
        if (g.node.buffers[g.kBuf].size.floatType != F_Q2_KV)
            throw std::runtime_error("Vulkan F32->Q2 conversion did not update buffer types");
        g.segment->refreshPointers();
        std::printf("Vulkan convert F32->Q2: ok\n");
        // Rollback replay across the seal boundary, then continue.
        for (int step = 0; step < 2; ++step) {
            const NnUint pos = step == 0 ? 30u : 31u;
            std::vector<float> positions(1u, (float)pos);
            std::vector<float> slots(1u, 0.0f);
            g.runStep(positions, slots, 1u, kRows, vRows);
        }
        for (NnUint pos = 32u; pos <= 46u; ++pos) {
            std::vector<float> positions(1u, (float)pos);
            std::vector<float> slots(1u, 0.0f);
            g.runStep(positions, slots, 1u, kRows, vRows);
        }
        {
            std::vector<float> positions(1u, 46.0f);
            std::vector<float> slots(1u, 0.0f);
            std::vector<float> expected(g.maxBatch * g.qSliceD0, 0.0f);
            applyMultiheadAttKvExpected(expected, query, kRows, vRows, positions, slots, g.mhaCfg, g.SeqLen, 1u);
            std::vector<float> got;
            g.readOutput(got);
            std::vector<float> gotRow(got.begin(), got.begin() + g.qSliceD0);
            std::vector<float> expectedRow(expected.begin(), expected.begin() + g.qSliceD0);
            expectNear("Vulkan Q2-demoted attention pos=46", gotRow, expectedRow, 0.05f);
        }
        g.release();
    }

    std::printf("Vulkan KV convert/row-transfer tests: ok\n");
    printOk("testKvQuantConvertAndRowTransfer");
}

int main() {
    initQuants();

    const NnUint gpuIndex = resolveVulkanTestGpuIndex();
    std::printf("Vulkan test adapter: %s\n", nnVulkanDeviceInfo(gpuIndex).c_str());

    testRmsNorm_F32_F32_F32<4>();
    testRmsNorm_F32_F32_F32<1024>();
    testRmsNorm_F32_F32_F32<3196>();

    testSilu_F32_F32<4>();
    testSilu_F32_F32<32>();
    testSilu_F32_F32<104>();

    testMul_F32_F32<32, 1>();
    testMul_F32_F32<48, 4>();

    testMergeAdd_F32_F32();

    testMergeSum_F32_F32();

    testMergeAdd_Q80_F32<2, 64>();
    testMergeAdd_Q80_F32<4, 128>();
    testMergeAdd_Q80_F32<4, 160>();

    testEmbedding_F32_F32();

    testShift_F32_F32<32>();
    testShift_F32_F32<9>();

    testCast_F32_F32<128, 1>();
    testCast_F32_F32<32, 2>();
    testCast_F32_F32<8, 4>();

    testCast_F32_Q80<256, 1>();
    testCast_F32_Q80<64, 4>();

    // PP activation wire path: quantize on the sender, dequantize on the
    // receiver, including the aligned-view slice the graph builder can produce.
    testCast_F32_Q80_F32_RoundTrip<256, 1>();
    testCast_F32_Q80_F32_RoundTrip<128, 4>();

    testRopeLlama_F32_F32();
    testRopeFalcon_F32_F32();

    testMatmul_F32_F32_F32<64, 96>();
    testMatmul_F32_F32_F32<3191, 109>();

    testMatmul_F32_F32_F32_expert();

    testMatmul_Q80_Q40_F32<14336, 4096>();
    testMatmul_Q80_Q40_F32<4096, 14336>();
    testMatmul_Q80_Q40_F32<4096, 4096>();
    testMatmul_Q80_Q40_F32<64, 48>();
    testMatmul_Q80_Q40_F32<64, 64>();
    testMatmul_Q80_Q40_F32<192, 16>();

    testMultiheadAtt_F32_F32();

    testSoftmax_F32_F32<256, 1>();
    testSoftmax_F32_F32<512, 4>();

    testScale_F32_F32();

    testMoeGate_F32_F32();

    testKvQuantShiftAndMha(gpuIndex);
    testKvQuantConvertAndRowTransfer(gpuIndex);
    return 0;
}
