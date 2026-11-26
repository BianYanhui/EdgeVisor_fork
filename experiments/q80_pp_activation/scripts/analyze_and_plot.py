#!/usr/bin/env python3
"""Unified analysis, summary statistics, and publication plots for Q80 PP activation.

Reads the measured CSVs in ../data (both 4x Tesla T4 and 5-node Jetson+ROG Edge):
  - t4_pp_perf.csv, t4_pp_op_timing.csv, t4_pp_quality.csv, t4_pp_migration.csv
  - edge_pp_perf.csv, edge_pp_op_timing.csv, edge_pp_migration.csv

Outputs under ../plots:
  - fig1_wire_and_comm.png
  - fig2_latency_t4_vs_edge.png
  - fig3_op_cost_vs_comm.png
  - fig4_quality_and_boundaries.png
  - fig5_migration_and_failover.png
  - summary_stats.txt

Usage:
  python3 analyze_and_plot.py [--data-dir PATH] [--plots-dir PATH]
"""

import argparse
import csv
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
DEFAULT_PLOTS = os.path.normpath(os.path.join(HERE, "..", "plots"))

COL_F32 = "#3B6998"
COL_Q80 = "#D94E4E"
COL_ACCENT1 = "#2A9D8F"
COL_ACCENT2 = "#E9A03B"
COL_ACCENT3 = "#7E6B9E"

SHORT = {"llama3.2-3b": "Llama 3.2 3B", "qwen3-8b": "Qwen3 8B"}


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def num(v):
    if v in ("", None):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def stdev(vals):
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def median(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    return statistics.median(vals)


def agg(rows, filters, field):
    vals = []
    for r in rows:
        if all(str(r.get(k, "")) == str(v) for k, v in filters.items()):
            x = num(r.get(field))
            if x is not None:
                vals.append(x)
    if not vals:
        return None
    return mean(vals), stdev(vals), median(vals), vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA)
    ap.add_argument("--plots-dir", default=DEFAULT_PLOTS)
    args = ap.parse_args()

    os.makedirs(args.plots_dir, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 12.5,
        "figure.titleweight": "bold",
    })

    t4_perf = read_csv(os.path.join(args.data_dir, "t4_pp_perf.csv"))
    t4_ops = read_csv(os.path.join(args.data_dir, "t4_pp_op_timing.csv"))
    t4_qual = read_csv(os.path.join(args.data_dir, "t4_pp_quality.csv"))
    t4_mig = read_csv(os.path.join(args.data_dir, "t4_pp_migration.csv"))

    edge_perf = read_csv(os.path.join(args.data_dir, "edge_pp_perf.csv"))
    edge_ops = read_csv(os.path.join(args.data_dir, "edge_pp_op_timing.csv"))
    edge_mig = read_csv(os.path.join(args.data_dir, "edge_pp_migration.csv"))

    lines = []

    def emit(s=""):
        lines.append(s)
        print(s)

    emit("EdgeVisor Q80 PP Activation — Unified Summary Statistics (4x Tesla T4 & 5-Node Edge)")
    emit("=" * 86)

    # ------------------------------------------------------------------
    # 1. Wire bytes & compression
    # ------------------------------------------------------------------
    emit("\n1. PP Activation Wire Bytes & Compression")
    emit("-" * 86)
    for m, dim in (("llama3.2-3b", 3072), ("qwen3-8b", 4096)):
        nblocks = dim // 32
        fp32_b = dim * 4
        q80_payload_b = dim
        q80_scale_b = nblocks * 2
        q80_b = q80_payload_b + q80_scale_b
        emit("%-12s dim=%d blocks=%d: FP32=%d B/tok -> Q80=%d B/tok "
             "(payload=%d B + fp16_scales=%d B [%.2f%%]; ratio=%.6f, %.4fx smaller, -%.2f%%)" % (
                 m, dim, nblocks, fp32_b, q80_b, q80_payload_b, q80_scale_b,
                 100.0 * q80_scale_b / q80_b, q80_b / fp32_b, fp32_b / q80_b,
                 100.0 * (1.0 - q80_b / fp32_b)))
    emit()
    for env_name, rows, key_cols in (
        ("4xT4", t4_perf, [("seq_len", 512), ("seq_len", 2048)]),
        ("Edge-Wired", [r for r in edge_perf if r["net"] == "wired"], [("seq_len", 1024)]),
        ("Edge-HybridWiFi", [r for r in edge_perf if r["net"] == "hybrid_wifi"], [("seq_len", 1024)]),
    ):
        for m in ("llama3.2-3b", "qwen3-8b"):
            for kcol, kval in key_cols:
                rf = next((r for r in rows if r["model"] == m and r["arm"] == "f32" and str(r[kcol]) == str(kval)), None)
                rq = next((r for r in rows if r["model"] == m and r["arm"] == "q80" and str(r[kcol]) == str(kval)), None)
                if not (rf and rq):
                    continue
                sf = num(rf["send_wire_bytes_total"])
                sq = num(rq["send_wire_bytes_total"])
                hf = num(rf["bytes_per_hop_observed"])
                hq = num(rq["bytes_per_hop_observed"])
                emit("%-15s %-12s seq=%-4s total_sent: %9.2f -> %7.2f MB (%.4fx) | hop_avg: %8.0f -> %6.0f B" % (
                    env_name, m, kval, sf / 1e6, sq / 1e6, sf / sq, hf, hq))

    # ------------------------------------------------------------------
    # 2. 4x T4 Latency
    # ------------------------------------------------------------------
    emit("\n2. 4x Tesla T4 Latency (3 interleaved repeats, mean +- sd)")
    emit("-" * 86)
    for m in ("llama3.2-3b", "qwen3-8b"):
        for seq in (512, 2048):
            for field, label in (
                ("ttft_with_load_ms", "TTFT(load+prefill)"),
                ("ttft_prefill_steady_ms", "Prefill(steady)"),
                ("tpot_median_ms", "TPOT(median)"),
                ("p95_itl_ms", "P95 ITL"),
                ("pp_send_ms_per_fwd", "ppSend/fwd"),
                ("pp_recv_ms_per_fwd", "ppRecv/fwd"),
            ):
                af = agg(t4_perf, {"model": m, "arm": "f32", "seq_len": seq}, field)
                aq = agg(t4_perf, {"model": m, "arm": "q80", "seq_len": seq}, field)
                if not (af and aq):
                    continue
                delta = aq[0] - af[0]
                pct = 100.0 * delta / af[0] if af[0] else 0.0
                emit("T4 %-12s s=%-4d %-18s f32=%9.2f+-%6.2f q80=%9.2f+-%6.2f delta=%+8.2f ms (%+6.2f%%)" % (
                    m, seq, label, af[0], af[1], aq[0], aq[1], delta, pct))
            emit()

    # ------------------------------------------------------------------
    # 3. 5-Node Edge Latency
    # ------------------------------------------------------------------
    emit("3. 5-Node Edge (Jetson + ROG) Latency (2 interleaved repeats, mean [r1, r2])")
    emit("-" * 86)
    for net in ("wired", "hybrid_wifi"):
        for m in ("llama3.2-3b", "qwen3-8b"):
            for field, label in (
                ("ttft_with_load_ms", "TTFT(load+prefill)"),
                ("ttft_prefill_steady_ms", "Prefill(steady)"),
                ("tpot_median_ms", "TPOT(median)"),
                ("p95_itl_ms", "P95 ITL"),
                ("pp_send_ms_per_fwd", "ppSend/fwd"),
                ("pp_recv_ms_per_fwd", "ppRecv/fwd"),
            ):
                af = agg(edge_perf, {"model": m, "net": net, "arm": "f32"}, field)
                aq = agg(edge_perf, {"model": m, "net": net, "arm": "q80"}, field)
                if not (af and aq):
                    continue
                delta = aq[0] - af[0]
                pct = 100.0 * delta / af[0] if af[0] else 0.0
                r_f = "/".join("%.1f" % v for v in af[3])
                r_q = "/".join("%.1f" % v for v in aq[3])
                emit("Edge %-11s %-12s %-18s f32=%8.2f [%s]  q80=%8.2f [%s]  delta=%+8.2f ms (%+6.2f%%)" % (
                    net, m, label, af[0], r_f, aq[0], r_q, delta, pct))
            emit()

    # ------------------------------------------------------------------
    # 4. Quant / Dequant Op Timing
    # ------------------------------------------------------------------
    emit("4. Quantization & Dequantization Op Timing (EDGEVISOR_PP_OP_TIMING=1)")
    emit("-" * 86)
    for env_name, ops in (("4xT4", t4_ops), ("Edge", edge_ops)):
        for m in ("llama3.2-3b", "qwen3-8b"):
            for arm in ("f32", "q80"):
                sel = [r for r in ops if r["model"] == m and r["arm"] == arm]
                if not sel:
                    continue
                q_us = sum(num(r["quant_us"]) or 0 for r in sel)
                d_us = sum(num(r["dequant_us"]) or 0 for r in sel)
                q_n = sum(num(r["quant_count"]) or 0 for r in sel)
                d_n = sum(num(r["dequant_count"]) or 0 for r in sel)
                q_fwd = sum(num(r["quant_us_per_fwd"]) or 0 for r in sel)
                d_fwd = sum(num(r["dequant_us_per_fwd"]) or 0 for r in sel)
                emit("%-5s %-12s %-3s out: %3.0f casts %6.0f us (%6.1f us/cast, %7.1f us/fwd sum) | "
                     "in: %3.0f casts %6.0f us (%6s us/cast, %7.1f us/fwd sum)" % (
                         env_name, m, arm, q_n, q_us, (q_us / q_n) if q_n else 0.0, q_fwd,
                         d_n, d_us, ("%.1f" % (d_us / d_n)) if d_n else "n/a", d_fwd))
                for r in sel:
                    dev = r.get("device") or ("t4:%s" % r["node"])
                    emit("      node=%s %-13s quant=%.1f us/cast  dequant=%s us/cast" % (
                        r["node"], dev, num(r["quant_per_cast_us"]) or 0.0,
                        r["dequant_per_cast_us"] or "-"))

    # ------------------------------------------------------------------
    # 5. Numerical quality & boundary shift
    # ------------------------------------------------------------------
    emit("\n5. Numerical Quality & PP Boundary Placement (4xT4, seq=1024, 64 eval tokens)")
    emit("-" * 86)
    for r in t4_qual:
        emit("%-12s %-6s %-3s PPL=%8.4f (%+6.2f%% vs even_f32)  MSE=%-10s  cos=%-10s  KL=%-10s  top1=%-6s (%s/64)  prefix=%s" % (
            r["model"], r["split"], r["arm"], num(r["eval_ppl"]), num(r["ppl_rel_pct_vs_even_f32"]),
            r["logits_mse"], r["logits_cosine"], r["kl_div_vs_armsplit_f32"],
            r["top1_match_rate"], r["top1_matches"], r["greedy_prefix_chars_vs_armsplit_f32"]))

    # ------------------------------------------------------------------
    # 6. Migration & Failover
    # ------------------------------------------------------------------
    emit("\n6. Online Migration (M1) & Dropout/Rejoin (M2)")
    emit("-" * 86)
    for r in t4_mig:
        if r["experiment"] == "M1":
            emit("T4-M1 %-3s rc=%s layers=%s recover=%s stall=%.2fms TPOT %.2f->%.2f (%+.2f) B/tok=%s exact_vs_other=%s (%s chars)" % (
                r["arm"], r["rc"], r["migration_layers"], r["recover_status"],
                num(r["recover_stall_ms"]), num(r["tpot_before_median_ms"]),
                num(r["tpot_after_median_ms"]), num(r["tpot_delta_ms"]),
                r["wire_bytes_per_tok"], r["text_exact_vs_other_arm"], r["text_prefix_chars_vs_other_arm"]))
        else:
            emit("T4-M2 %-3s rc=%s kill@%s rejoin@%s catchup=%s/%s takeover=%.1fms rejoin=%.1fms TPOT %.2f->%.2f B/tok=%s exact=%s (%s chars)" % (
                r["arm"], r["rc"], r["kill_pos"], r["rejoin_pos"], r["catchup_sealed"], r["catchup_steps"],
                num(r["takeover_latency_ms"]), num(r["rejoin_latency_ms"]),
                num(r["tpot_before_median_ms"]), num(r["tpot_after_median_ms"]),
                r["wire_bytes_per_tok"], r["text_exact_vs_other_arm"], r["text_prefix_chars_vs_other_arm"]))
    for r in edge_mig:
        emit("Edge-M1 %-3s rc=%s layers=%s (CUDA<->Vulkan) recover=%s stall=%.3fms TPOT %.2f->%.2f (%+.2f) B/tok=%s exact_vs_f32=%s (%s chars)" % (
            r["arm"], r["rc"], r["migration_layers"], r["recover_status"],
            num(r["recover_stall_ms"]), num(r["tpot_before_median_ms"]),
            num(r["tpot_after_median_ms"]), num(r["tpot_delta_ms"]),
            r["wire_bytes_per_tok"], r["text_exact_vs_f32"], r["text_prefix_agree_chars_vs_f32"]))

    # ==================================================================
    # Helper to save plots
    # ==================================================================
    def save(fig, name):
        path = os.path.join(args.plots_dir, name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("[plot] -> %s" % path)

    # ------------------------------------------------------------------
    # Fig 1: Wire bytes per token & session wire traffic
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.6))
    models_f1 = ["llama3.2-3b", "qwen3-8b"]
    fp32_tok = [12288, 16384]
    q80_pay = [3072, 4096]
    q80_meta = [192, 256]
    x = np.arange(len(models_f1))
    w = 0.34
    axes[0].bar(x - w / 2, fp32_tok, w, label="FP32 wire (dim × 4 B)", color=COL_F32)
    axes[0].bar(x + w / 2, q80_pay, w, label="Q80 payload (dim × 1 B)", color=COL_Q80)
    axes[0].bar(x + w / 2, q80_meta, w, bottom=q80_pay, label="Q80 FP16 scale d (6.25%)", color=COL_ACCENT2)
    for i in range(2):
        tot_q = q80_pay[i] + q80_meta[i]
        axes[0].text(x[i] - w / 2, fp32_tok[i] + 350, "%d B" % fp32_tok[i], ha="center", va="bottom", fontsize=8, fontweight="bold")
        axes[0].text(x[i] + w / 2, tot_q + 350, "%d B\n(3.76× smaller)" % tot_q, ha="center", va="bottom", fontsize=8, fontweight="bold", color="#9C2B2B")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SHORT[m] for m in models_f1])
    axes[0].set_ylim(0, 19500)
    axes[0].set_ylabel("Wire Bytes / Token / Hop")
    axes[0].set_title("(a) Per-Token Activation Wire Format & Metadata")
    axes[0].grid(axis="y", alpha=0.28)
    axes[0].legend(loc="upper left")

    sess_labels = [
        "T4 Llama\ns512\n(3 hops)", "T4 Llama\ns2048\n(3 hops)",
        "T4 Qwen\ns512\n(3 hops)", "T4 Qwen\ns2048\n(3 hops)",
        "Edge Llama\ns1024\n(4 hops)", "Edge Qwen\ns1024\n(4 hops)",
    ]
    sess_specs = [
        (t4_perf, {"model": "llama3.2-3b", "seq_len": 512}),
        (t4_perf, {"model": "llama3.2-3b", "seq_len": 2048}),
        (t4_perf, {"model": "qwen3-8b", "seq_len": 512}),
        (t4_perf, {"model": "qwen3-8b", "seq_len": 2048}),
        ([r for r in edge_perf if r["net"] == "wired"], {"model": "llama3.2-3b"}),
        ([r for r in edge_perf if r["net"] == "wired"], {"model": "qwen3-8b"}),
    ]
    sf_mb, sq_mb = [], []
    for src, flt in sess_specs:
        rf = next(r for r in src if all(str(r[k]) == str(v) for k, v in flt.items()) and r["arm"] == "f32")
        rq = next(r for r in src if all(str(r[k]) == str(v) for k, v in flt.items()) and r["arm"] == "q80")
        sf_mb.append(num(rf["send_wire_bytes_total"]) / 1e6)
        sq_mb.append(num(rq["send_wire_bytes_total"]) / 1e6)
    x2 = np.arange(len(sess_labels))
    axes[1].bar(x2 - w / 2, sf_mb, w, label="FP32 wire", color=COL_F32)
    axes[1].bar(x2 + w / 2, sq_mb, w, label="Q80 wire", color=COL_Q80)
    for i in range(len(sess_labels)):
        axes[1].text(x2[i] - w / 2, sf_mb[i] + 0.6, "%.1f" % sf_mb[i], ha="center", va="bottom", fontsize=7.5)
        axes[1].text(x2[i] + w / 2, sq_mb[i] + 0.6, "%.1f" % sq_mb[i], ha="center", va="bottom", fontsize=7.5, color="#9C2B2B")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(sess_labels, fontsize=7.5)
    axes[1].set_ylim(0, 41)
    axes[1].set_ylabel("Total PP Wire Traffic Sent (MB)")
    axes[1].set_title("(b) Measured Total Session PP Traffic (3.765× Reduction)")
    axes[1].grid(axis="y", alpha=0.28)
    axes[1].legend(loc="upper left")

    fig.suptitle("Q80 PP Activation: Wire Payload Compression Across 4× T4 and 5-Node Edge", y=1.01)
    save(fig, "fig1_wire_and_comm.png")

    # ------------------------------------------------------------------
    # Fig 2: Latency across 4xT4 vs Edge Wired vs Edge Hybrid Wi-Fi
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))
    groups = [
        ("T4\nLlama\ns512", t4_perf, {"model": "llama3.2-3b", "seq_len": 512}),
        ("T4\nLlama\ns2048", t4_perf, {"model": "llama3.2-3b", "seq_len": 2048}),
        ("T4\nQwen\ns512", t4_perf, {"model": "qwen3-8b", "seq_len": 512}),
        ("T4\nQwen\ns2048", t4_perf, {"model": "qwen3-8b", "seq_len": 2048}),
        ("Edge\nWired\nLlama", edge_perf, {"model": "llama3.2-3b", "net": "wired"}),
        ("Edge\nWi-Fi\nLlama", edge_perf, {"model": "llama3.2-3b", "net": "hybrid_wifi"}),
        ("Edge\nWired\nQwen", edge_perf, {"model": "qwen3-8b", "net": "wired"}),
        ("Edge\nWi-Fi*\nQwen", edge_perf, {"model": "qwen3-8b", "net": "hybrid_wifi"}),
    ]
    g_labels = [g[0] for g in groups]
    xx = np.arange(len(groups))
    w = 0.36

    panels = [
        (axes[0], "ttft_with_load_ms", "(a) TTFT incl. Weight Load (s)", 1000.0, "Seconds"),
        (axes[1], "tpot_median_ms", "(b) Median TPOT (ms/tok)", 1.0, "ms / token"),
        (axes[2], "pp_recv_ms_per_fwd", "(c) PP Recv Stall per Forward (ms)", 1.0, "ms / forward"),
    ]
    for ax, field, title, scale, ylab in panels:
        fv, qv, ferr, qerr = [], [], [], []
        for _, src, flt in groups:
            f_flt = dict(flt); f_flt["arm"] = "f32"
            q_flt = dict(flt); q_flt["arm"] = "q80"
            af = agg(src, f_flt, field)
            aq = agg(src, q_flt, field)
            fv.append(af[0] / scale); ferr.append(af[1] / scale)
            qv.append(aq[0] / scale); qerr.append(aq[1] / scale)
        ax.bar(xx - w / 2, fv, w, yerr=ferr, capsize=2.5, label="FP32 wire", color=COL_F32)
        ax.bar(xx + w / 2, qv, w, yerr=qerr, capsize=2.5, label="Q80 wire", color=COL_Q80)
        ymax = max(max(f + fe, q + qe) for f, fe, q, qe in zip(fv, ferr, qv, qerr))
        ax.set_ylim(0, ymax * 1.24)
        for i in range(len(groups)):
            pct = 100.0 * (qv[i] - fv[i]) / fv[i] if fv[i] else 0.0
            top = max(fv[i] + ferr[i], qv[i] + qerr[i])
            col = "#1B7A43" if pct < -1.0 else ("#B22222" if pct > 3.0 else "#444444")
            ax.text(xx[i], top + ymax * 0.02, "%+.1f%%" % pct, ha="center", va="bottom",
                    fontsize=7, fontweight="bold", color=col)
        ax.axvline(3.5, color="#888888", linestyle="--", linewidth=0.9)
        ax.set_xticks(xx)
        ax.set_xticklabels(g_labels, fontsize=7.2)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.28)
        ax.legend(loc="upper left")

    fig.suptitle("End-to-End Latency: 4× T4 Loopback vs 5-Node Edge (Wired & Hybrid Wi-Fi)\n"
                 "(*Qwen Hybrid Wi-Fi Q80 r2 experienced external GPU contention during decode; ppRecv & TTFT still improved -11.3% / -15.8%)",
                 fontsize=11, y=1.03)
    fig.subplots_adjust(top=0.84, wspace=0.22)
    save(fig, "fig2_latency_t4_vs_edge.png")

    # ------------------------------------------------------------------
    # Fig 3: Quant / Dequant Op Timing & Net Per-Forward Trade-off
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.7))
    op_labels, q_cast, d_cast = [], [], []
    # T4 CUDA averages + Edge Rog Vulkan + Edge Jetson CUDA averages
    for env_name, m, dev_filter, lbl in (
        ("T4", "llama3.2-3b", None, "T4 CUDA\nLlama 3B"),
        ("T4", "qwen3-8b", None, "T4 CUDA\nQwen 8B"),
        ("Edge", "llama3.2-3b", "vulkan", "Edge Vulkan\nLlama 3B\n(ROG Stg0)"),
        ("Edge", "llama3.2-3b", "cuda", "Edge CUDA\nLlama 3B\n(Jetson)"),
        ("Edge", "qwen3-8b", "vulkan", "Edge Vulkan\nQwen 8B\n(ROG Stg2)"),
        ("Edge", "qwen3-8b", "cuda", "Edge CUDA\nQwen 8B\n(Jetson)"),
    ):
        src = t4_ops if env_name == "T4" else edge_ops
        sel = [r for r in src if r["model"] == m and r["arm"] == "q80"
               and (dev_filter is None or r.get("backend") == dev_filter)]
        q_vals = [num(r["quant_per_cast_us"]) for r in sel if num(r["quant_per_cast_us"]) is not None]
        d_vals = [num(r["dequant_per_cast_us"]) for r in sel if num(r["dequant_per_cast_us"]) is not None]
        op_labels.append(lbl)
        q_cast.append(mean(q_vals) or 0.0)
        d_cast.append(mean(d_vals) or 0.0)

    x3 = np.arange(len(op_labels))
    axes[0].bar(x3 - w / 2, q_cast, w, label="pp_cast_out (F32→Q80 quant)", color=COL_ACCENT1)
    axes[0].bar(x3 + w / 2, d_cast, w, label="pp_cast_in (Q80→F32 dequant)", color=COL_ACCENT3)
    for i in range(len(op_labels)):
        axes[0].text(x3[i] - w / 2, q_cast[i] + 25, "%.0f" % q_cast[i], ha="center", va="bottom", fontsize=7.5)
        if d_cast[i] > 0:
            axes[0].text(x3[i] + w / 2, d_cast[i] + 25, "%.0f" % d_cast[i], ha="center", va="bottom", fontsize=7.5)
        else:
            axes[0].text(x3[i] + w / 2, 25, "n/a", ha="center", va="bottom", fontsize=7.0, color="#666666")
    axes[0].set_xticks(x3)
    axes[0].set_xticklabels(op_labels, fontsize=7.5)
    axes[0].set_ylim(0, max(d_cast) * 1.18)
    axes[0].set_ylabel("Microseconds per Cast (µs)")
    axes[0].set_title("(a) Mean Quant & Dequant Cost per Cast (Q80 Arm)")
    axes[0].grid(axis="y", alpha=0.28)
    axes[0].legend(loc="upper left")

    # Panel B: Compute cost added vs Network ppRecv saved per forward (ms/fwd)
    trade_labels = [
        "T4 Llama\n(s2048)", "T4 Qwen\n(s2048)",
        "Edge Wired\nLlama", "Edge Wi-Fi\nLlama",
        "Edge Wired\nQwen", "Edge Wi-Fi\nQwen",
    ]
    # Compute delta per stage (last stage pays max dequant; root replaces f32 copy with faster quant)
    t4_l_dq = max(num(r["dequant_per_cast_us"]) or 0 for r in t4_ops if r["model"] == "llama3.2-3b" and r["arm"] == "q80") / 1000.0
    t4_q_dq = max(num(r["dequant_per_cast_us"]) or 0 for r in t4_ops if r["model"] == "qwen3-8b" and r["arm"] == "q80") / 1000.0
    ed_l_dq = mean([num(r["dequant_per_cast_us"]) for r in edge_ops if r["model"] == "llama3.2-3b" and r["arm"] == "q80" and num(r["dequant_per_cast_us"])]) / 1000.0
    ed_q_dq = mean([num(r["dequant_per_cast_us"]) for r in edge_ops if r["model"] == "qwen3-8b" and r["arm"] == "q80" and num(r["dequant_per_cast_us"])]) / 1000.0
    comp_cost_ms = [t4_l_dq, t4_q_dq, ed_l_dq, ed_l_dq, ed_q_dq, ed_q_dq]

    recv_saved_ms = []
    for src, flt in (
        (t4_perf, {"model": "llama3.2-3b", "seq_len": 2048}),
        (t4_perf, {"model": "qwen3-8b", "seq_len": 2048}),
        (edge_perf, {"model": "llama3.2-3b", "net": "wired"}),
        (edge_perf, {"model": "llama3.2-3b", "net": "hybrid_wifi"}),
        (edge_perf, {"model": "qwen3-8b", "net": "wired"}),
        (edge_perf, {"model": "qwen3-8b", "net": "hybrid_wifi"}),
    ):
        ff = dict(flt); ff["arm"] = "f32"
        qf = dict(flt); qf["arm"] = "q80"
        af = agg(src, ff, "pp_recv_ms_per_fwd")[0]
        aq = agg(src, qf, "pp_recv_ms_per_fwd")[0]
        recv_saved_ms.append(af - aq)

    x4 = np.arange(len(trade_labels))
    axes[1].bar(x4 - w / 2, comp_cost_ms, w, label="Added dequant per hop (ms/cast)", color=COL_Q80)
    axes[1].bar(x4 + w / 2, recv_saved_ms, w, label="Network ppRecv saved per fwd (ms)", color=COL_ACCENT1)
    for i in range(len(trade_labels)):
        axes[1].text(x4[i] - w / 2, comp_cost_ms[i] + 0.8, "%.2f" % comp_cost_ms[i], ha="center", va="bottom", fontsize=7.5)
        axes[1].text(x4[i] + w / 2, max(recv_saved_ms[i], 0) + 0.8, "%+.1f" % recv_saved_ms[i], ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x4)
    axes[1].set_xticklabels(trade_labels, fontsize=7.5)
    axes[1].set_ylim(-2, max(recv_saved_ms) * 1.18)
    axes[1].set_ylabel("Milliseconds (ms)")
    axes[1].set_title("(b) Dequant Overhead vs Network Savings (Loopback vs Edge)")
    axes[1].grid(axis="y", alpha=0.28)
    axes[1].legend(loc="upper left")

    fig.suptitle("Q80 PP Activation: Quant/Dequant Overhead vs Network Communication Savings")
    save(fig, "fig3_op_cost_vs_comm.png")

    # ------------------------------------------------------------------
    # Fig 4: Quality & Boundary Placement
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    q_labels, kl_vals, cos_err, top1_vals, ppl_pct = [], [], [], [], []
    for m in ("llama3.2-3b", "qwen3-8b"):
        for split in ("even", "uneven"):
            r = next(x for x in t4_qual if x["model"] == m and x["arm"] == "q80" and x["split"] == split)
            q_labels.append("%s\n%s" % (SHORT[m], "uniform" if split == "even" else "shifted"))
            kl_vals.append(num(r["kl_div_vs_armsplit_f32"]))
            cos_err.append(1.0 - num(r["logits_cosine"]))
            top1_vals.append(100.0 * num(r["top1_match_rate"]))
            ppl_pct.append(num(r["ppl_rel_pct_vs_even_f32"]))

    x5 = np.arange(len(q_labels))
    axes[0].bar(x5 - w / 2, [v * 1e3 for v in kl_vals], w, label="KL(FP32 || Q80) × 10⁻³", color=COL_Q80)
    axes[0].bar(x5 + w / 2, [v * 1e3 for v in cos_err], w, label="(1 − Cosine Sim) × 10⁻³", color=COL_ACCENT2)
    for i in range(len(q_labels)):
        axes[0].text(x5[i] - w / 2, kl_vals[i] * 1e3 + 0.12, "%.2fe-3" % (kl_vals[i] * 1e3), ha="center", va="bottom", fontsize=7)
        axes[0].text(x5[i] + w / 2, cos_err[i] * 1e3 + 0.12, "%.2fe-4" % (cos_err[i] * 1e4), ha="center", va="bottom", fontsize=7)
    axes[0].set_xticks(x5)
    axes[0].set_xticklabels(q_labels)
    axes[0].set_ylim(0, max(kl_vals) * 1e3 * 1.24)
    axes[0].set_ylabel("Divergence / Cosine Error (× 10⁻³)")
    axes[0].set_title("(a) Per-Token Logits Divergence (FP32 Boundary Shift = 0.0)")
    axes[0].grid(axis="y", alpha=0.28)
    axes[0].legend(loc="upper left")

    axes[1].bar(x5, top1_vals, 0.45, color=COL_F32, label="Top-1 Token Agreement (%)")
    for i in range(len(q_labels)):
        axes[1].text(x5[i], top1_vals[i] + 0.25, "%.2f%%\n(ΔPPL %+.2f%%)" % (top1_vals[i], ppl_pct[i]),
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[1].set_xticks(x5)
    axes[1].set_xticklabels(q_labels)
    axes[1].set_ylim(90, 102.8)
    axes[1].set_ylabel("Top-1 Match Rate (%)")
    axes[1].set_title("(b) Top-1 Token Agreement & PPL Delta vs Uniform FP32")
    axes[1].grid(axis="y", alpha=0.28)
    axes[1].legend(loc="lower left")

    fig.suptitle("Numerical Fidelity Across Uniform & Shifted PP Boundaries (4× T4, seq=1024, 64 eval tokens)")
    save(fig, "fig4_quality_and_boundaries.png")

    # ------------------------------------------------------------------
    # Fig 5: Online Migration & Dropout/Rejoin Compatibility
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    m_labels = ["T4 M1\nFP32", "T4 M1\nQ80", "Edge M1\nFP32", "Edge M1\nQ80"]
    t4_m1_f = next(r for r in t4_mig if r["experiment"] == "M1" and r["arm"] == "f32")
    t4_m1_q = next(r for r in t4_mig if r["experiment"] == "M1" and r["arm"] == "q80")
    ed_m1_f = next(r for r in edge_mig if r["arm"] == "f32")
    ed_m1_q = next(r for r in edge_mig if r["arm"] == "q80")
    m1_rows = [t4_m1_f, t4_m1_q, ed_m1_f, ed_m1_q]
    tp_before = [num(r["tpot_before_median_ms"]) for r in m1_rows]
    tp_after = [num(r["tpot_after_median_ms"]) for r in m1_rows]
    stalls = [num(r["recover_stall_ms"]) for r in m1_rows]

    x6 = np.arange(len(m_labels))
    axes[0].bar(x6 - w / 2, tp_before, w, label="TPOT before migration", color=COL_F32)
    axes[0].bar(x6 + w / 2, tp_after, w, label="TPOT after migration", color=COL_ACCENT1)
    for i in range(4):
        axes[0].text(x6[i], max(tp_before[i], tp_after[i]) + 2.0,
                     "stall=%.1fms\n(%s)" % (stalls[i], m1_rows[i]["recover_status"]),
                     ha="center", va="bottom", fontsize=7.2)
    axes[0].set_xticks(x6)
    axes[0].set_xticklabels(m_labels)
    axes[0].set_ylim(0, max(tp_after) * 1.25)
    axes[0].set_ylabel("Median TPOT (ms)")
    axes[0].set_title("(a) M1 Online Layer Migration (T4 & Edge CUDA↔Vulkan)")
    axes[0].grid(axis="y", alpha=0.28)
    axes[0].legend(loc="upper left")

    t4_m2_f = next(r for r in t4_mig if r["experiment"] == "M2" and r["arm"] == "f32")
    t4_m2_q = next(r for r in t4_mig if r["experiment"] == "M2" and r["arm"] == "q80")
    x7 = np.arange(2)
    tk = [num(t4_m2_f["takeover_latency_ms"]), num(t4_m2_q["takeover_latency_ms"])]
    rj = [num(t4_m2_f["rejoin_latency_ms"]), num(t4_m2_q["rejoin_latency_ms"])]
    axes[1].bar(x7 - w / 2, tk, w, label="Shadow takeover latency (ms)", color=COL_Q80)
    axes[1].bar(x7 + w / 2, rj, w, label="Node rejoin + catch-up (ms)", color=COL_F32)
    axes[1].set_yscale("log")
    for i in range(2):
        axes[1].text(x7[i] - w / 2, tk[i] * 1.15, "%.1f ms" % tk[i], ha="center", va="bottom", fontsize=8)
        axes[1].text(x7[i] + w / 2, rj[i] * 1.15, "%.0f ms\n(sealed=1)" % rj[i], ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x7)
    axes[1].set_xticklabels(["M2 FP32 Wire\n(12288 B/tok)", "M2 Q80 Wire\n(3264 B/tok, 3.76×)"])
    axes[1].set_ylim(30, 16000)
    axes[1].set_ylabel("Latency (ms, log scale)")
    axes[1].set_title("(b) M2 Real Dropout Takeover & Rejoin (4× T4, Shadow KV)")
    axes[1].grid(axis="y", alpha=0.28)
    axes[1].legend(loc="upper left")

    fig.suptitle("Compatibility with Online Layer Migration, Shadow KV, Takeover & Rejoin")
    save(fig, "fig5_migration_and_failover.png")

    stats_path = os.path.join(args.plots_dir, "summary_stats.txt")
    with open(stats_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("[plot] -> %s" % stats_path)


if __name__ == "__main__":
    main()
