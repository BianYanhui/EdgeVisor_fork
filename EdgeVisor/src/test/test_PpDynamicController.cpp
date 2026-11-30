// Unit tests for the bandwidth-adaptive PP activation controller
// (--pp-float-type dynamic).
//
// These drive NnNetwork's decision functions directly, with no sockets and no
// model: the controller is a pure hysteresis state machine over
// (sample bandwidth, delivery rate), and that is exactly what is tested here.
//
// What is pinned:
//   1. A fresh controller starts in the configured mode (f32 by default).
//   2. A slow sample drops F32 -> Q80, and it does so on the very first sample
//      when the sample is a cliff (below half the low watermark).
//   3. Climbing back to F32 needs the EWMA *and* the instantaneous sample above
//      the high watermark, twice running. One fast sample is not enough, and a
//      stale high EWMA with a slow sample never switches back.
//   4. The counters the [pp-dynamic-summary] line reports match the traffic.
//   5. A static (non-dynamic) network never leaves F32 and records nothing.
#include "nn/nn-network.hpp"
#include "nn/nn-core.hpp"

#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>

// NnNetwork's constructor needs a socket table; the controller never touches it
// in these tests, so empty ones are enough. NnNetwork holds atomics (and so is
// not copyable), which is why these are heap objects.
struct NetworkFixture {
    std::vector<NnSocket> sockets;
    std::vector<NnUint> peers;
    std::unique_ptr<NnNetwork> net;
    NetworkFixture() {
        net.reset(new NnNetwork(&sockets, &peers));
        net->setPpDynamicPipes(/*f32Pipe=*/0u, /*q80Pipe=*/1u, /*dim=*/256u);
    }
    NnNetwork &operator*() { return *net; }
    NnNetwork *operator->() { return net.get(); }
};

static void enableDynamic(NnNetwork &net, bool dynamic) {
    net.setPpDynamicMode(dynamic);
}

static double mbpsForBytes(NnSize bytes, double elapsedUs) {
    return ((double)bytes * 8.0) / (elapsedUs * 1.0e-6) / 1.0e6;
}

static void testDefaultMode() {
    NetworkFixture fixture;
    NnNetwork &net = *fixture;
    enableDynamic(net, true);
    assert(net.ppDynamicMode());
    assert(net.ppDynamicPipesReady());
    assert(net.getPpSendWireMode() == (NnUint)NN_PP_WIRE_F32);
    assert(net.getLastRecvPpWireMode() == (NnUint)NN_PP_WIRE_F32);
    std::cout << "  [通过] dynamic PP starts in F32" << std::endl;
}

static void testCliffDropsImmediately() {
    NetworkFixture fixture;
    NnNetwork &net = *fixture;
    enableDynamic(net, true);
    // A sample far below half the low watermark (400 Mbps -> cliff below 200).
    // 1024 bytes in 10 ms is ~0.8 Mbps.
    const NnSize bytes = 1024u;
    const double us = 10000.0;
    const NnUint next = net.notePpSendSample(
        0u, (NnUint)NN_PP_WIRE_F32, bytes, us, /*deliveryRateBps=*/0.0, /*rttUs=*/500.0);
    assert(next == (NnUint)NN_PP_WIRE_Q80);
    assert(net.getPpSendWireMode() == (NnUint)NN_PP_WIRE_Q80);
    const NnNetwork::NnPpDynamicStats stats = net.getPpDynamicStats();
    assert(stats.downSwitches == 1u);
    assert(stats.upSwitches == 0u);
    assert(stats.f32Sends == 1u);
    std::cout << "  [通过] a cliff sample switches F32->Q80 on the first token" << std::endl;
}

static void testGradualDropUsesEwma() {
    NetworkFixture fixture;
    NnNetwork &net = *fixture;
    enableDynamic(net, true);
    // ~150 Mbps: below the 400 low watermark but well above the cliff, so this
    // only switches because the EWMA (which starts at the first sample) is low.
    const NnSize bytes = 1024u;
    const double desiredMbps = 150.0;
    const double us = ((double)bytes * 8.0) / (desiredMbps * 1.0e6) * 1.0e6;
    assert(std::fabs(mbpsForBytes(bytes, us) - desiredMbps) < 1.0);
    const NnUint next = net.notePpSendSample(
        1u, (NnUint)NN_PP_WIRE_F32, bytes, us, 0.0, 800.0);
    assert(next == (NnUint)NN_PP_WIRE_Q80);
    std::cout << "  [通过] a sub-low-watermark sample switches F32->Q80 via the EWMA" << std::endl;
}

static void testUpSwitchNeedsTwoSamples() {
    NetworkFixture fixture;
    NnNetwork &net = *fixture;
    enableDynamic(net, true);
    // Drop to Q80 first.
    const NnSize bytes = 1024u;
    (void)net.notePpSendSample(0u, (NnUint)NN_PP_WIRE_F32, bytes, 10000.0, 0.0, 500.0);
    assert(net.getPpSendWireMode() == (NnUint)NN_PP_WIRE_Q80);

    // 2000 Mbps: above the 700 high watermark.
    const double fastUs = ((double)bytes * 8.0) / (2000.0 * 1.0e6) * 1.0e6;
    // One fast sample is not enough: the streak needs two.
    NnUint next = net.notePpSendSample(1u, (NnUint)NN_PP_WIRE_Q80, bytes, fastUs, 0.0, 100.0);
    assert(next == (NnUint)NN_PP_WIRE_Q80);
    // The second one completes the streak.
    next = net.notePpSendSample(2u, (NnUint)NN_PP_WIRE_Q80, bytes, fastUs, 0.0, 100.0);
    assert(next == (NnUint)NN_PP_WIRE_F32);
    const NnNetwork::NnPpDynamicStats stats = net.getPpDynamicStats();
    assert(stats.upSwitches == 1u);
    assert(stats.downSwitches == 1u);
    std::cout << "  [通过] Q80->F32 needs two consecutive samples above the high watermark" << std::endl;
}

static void testStaleEwmaCannotSwitchUp() {
    NetworkFixture fixture;
    NnNetwork &net = *fixture;
    enableDynamic(net, true);
    const NnSize bytes = 1024u;
    // Build a high EWMA on a fast link while still in F32.
    const double fastUs = ((double)bytes * 8.0) / (2000.0 * 1.0e6) * 1.0e6;
    for (NnUint i = 0u; i < 8u; ++i) {
        (void)net.notePpSendSample(i, (NnUint)NN_PP_WIRE_F32, bytes, fastUs, 0.0, 100.0);
    }
    assert(net.getPpSendWireMode() == (NnUint)NN_PP_WIRE_F32);
    // Now the link collapses but the EWMA is still high. A slow sample must not
    // be read as "fast enough to go back up" -- it is the *down* direction.
    (void)net.notePpSendSample(9u, (NnUint)NN_PP_WIRE_F32, bytes, 10000.0, 0.0, 5000.0);
    assert(net.getPpSendWireMode() == (NnUint)NN_PP_WIRE_Q80);
    // And with the EWMA lagging, a single fast sample still must not flip back:
    // the EWMA has to clear the high watermark too.
    (void)net.notePpSendSample(10u, (NnUint)NN_PP_WIRE_Q80, bytes, fastUs, 0.0, 100.0);
    assert(net.getPpSendWireMode() == (NnUint)NN_PP_WIRE_Q80);
    std::cout << "  [通过] a stale high EWMA with a slow sample switches down, never up" << std::endl;
}

static void testDeliveryRateIsThePessimisticBound() {
    NetworkFixture fixture;
    NnNetwork &net = *fixture;
    enableDynamic(net, true);
    const NnSize bytes = 1024u;
    // The wall clock says 5000 Mbps (a buffered write returns instantly), but
    // TCP_INFO says the kernel is only delivering 50 Mbps. The pessimistic
    // number wins, so the link is treated as slow.
    const double instantUs = ((double)bytes * 8.0) / (5000.0 * 1.0e6) * 1.0e6;
    const double tcpBps = 50.0 * 1.0e6 / 8.0;
    const NnUint next = net.notePpSendSample(
        0u, (NnUint)NN_PP_WIRE_F32, bytes, instantUs, tcpBps, 400.0);
    assert(next == (NnUint)NN_PP_WIRE_Q80);
    std::cout << "  [通过] TCP_INFO delivery rate overrides an optimistically fast send" << std::endl;
}

static void testByteAccounting() {
    NetworkFixture fixture;
    NnNetwork &net = *fixture;
    enableDynamic(net, true);
    // dim 256: F32 payload 1024 B, Q80 payload (256/32)*34 = 272 B.
    const NnSize f32Bytes = 1024u;
    const NnSize q80Bytes = 272u;
    // Two Q80 sends then one F32 send, with the framing header counted.
    net.notePpSendWire((NnSize)sizeof(NnPpDynamicHeader) + q80Bytes);
    net.notePpSendWire((NnSize)sizeof(NnPpDynamicHeader) + q80Bytes);
    net.notePpSendWire((NnSize)sizeof(NnPpDynamicHeader) + f32Bytes);
    net.notePpRecvWire((NnSize)sizeof(NnPpDynamicHeader) + q80Bytes);
    const double slowUs = ((double)q80Bytes * 8.0) / (100.0 * 1.0e6) * 1.0e6;
    (void)net.notePpSendSample(0u, (NnUint)NN_PP_WIRE_Q80, q80Bytes, slowUs, 0.0, 1000.0);
    (void)net.notePpSendSample(1u, (NnUint)NN_PP_WIRE_Q80, q80Bytes, slowUs, 0.0, 1000.0);
    (void)net.notePpSendSample(2u, (NnUint)NN_PP_WIRE_Q80, q80Bytes, slowUs, 0.0, 1000.0);

    const NnNetwork::NnPpCommStats comm = net.getPpCommStats();
    assert(comm.sendCalls == 3u);
    assert(comm.sendWireBytes == 2u * ((NnSize)sizeof(NnPpDynamicHeader) + q80Bytes) +
                                 ((NnSize)sizeof(NnPpDynamicHeader) + f32Bytes));
    assert(comm.recvCalls == 1u);

    const NnNetwork::NnPpDynamicStats stats = net.getPpDynamicStats();
    assert(stats.q80Sends == 3u);
    assert(stats.q80WireBytes == 3u * (unsigned long long)q80Bytes);
    assert(stats.samples == 3u);
    std::cout << "  [通过] wire byte accounting matches the framed payloads" << std::endl;
}

static void testStaticRunNeverEntersController() {
    NetworkFixture fixture;
    NnNetwork &net = *fixture;
    // Not enabled: exactly what a --pp-float-type f32/q80 run does.
    assert(!net.ppDynamicMode());
    const NnUint next = net.notePpSendSample(
        0u, (NnUint)NN_PP_WIRE_F32, 1024u, 10000.0, 0.0, 500.0);
    assert(next == (NnUint)NN_PP_WIRE_F32);
    const NnNetwork::NnPpDynamicStats stats = net.getPpDynamicStats();
    assert(stats.samples == 0u);
    assert(stats.f32Sends == 0u);
    assert(stats.downSwitches == 0u);
    // The summary printer is silent for a static run.
    net.printPpDynamicSummary("test", 0u);
    std::cout << "  [通过] a static run never records dynamic samples or switches" << std::endl;
}

static void testGetStatsDoesNotResetPpCounters() {
    NetworkFixture fixture;
    NnNetwork &net = *fixture;
    enableDynamic(net, true);
    net.notePpSendWire(1234u);
    // getStats() is the per-token UI progress call. It must report and clear
    // only the interval byte counters, never the session PP totals.
    NnSize sent = 0u, recv = 0u;
    net.getStats(&sent, &recv);
    net.getStats(&sent, &recv);
    const NnNetwork::NnPpCommStats comm = net.getPpCommStats();
    assert(comm.sendCalls == 1u);
    assert(comm.sendWireBytes == 1234u);
    std::cout << "  [通过] getStats() leaves the PP session counters alone" << std::endl;
}

int main() {
    std::cout << "--- [pp-dynamic] bandwidth-adaptive PP activation controller ---" << std::endl;
    try {
        testDefaultMode();
        testCliffDropsImmediately();
        testGradualDropUsesEwma();
        testUpSwitchNeedsTwoSamples();
        testStaleEwmaCannotSwitchUp();
        testDeliveryRateIsThePessimisticBound();
        testByteAccounting();
        testStaticRunNeverEntersController();
        testGetStatsDoesNotResetPpCounters();
    } catch (const std::exception &e) {
        std::cerr << "测试失败: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "\n--- 所有 [pp-dynamic] 控制器测试通过 ---" << std::endl;
    return 0;
}
