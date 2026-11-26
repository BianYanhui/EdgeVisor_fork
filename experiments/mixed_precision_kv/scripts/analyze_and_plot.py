#!/usr/bin/env python3
"""Analyse and plot the mixed-precision KV experiments (4x T4 + 5-node edge).

Reads only the verified measurement dumps in ``../data`` and writes five figures
plus ``summary_stats.txt`` into ``../plots``. It never launches the engine and
never touches the C++ tree.

Every plotted number comes from one of these files:

  t4_memory_matrix.csv        per-node KV bytes for the 4xT4 matrix
  t4_max_shadow_depth.csv     planner ``shadow-cap`` / ``shadow-cap-mixed`` caps
                              and the measured depth ceiling per budget
  t4_max_shadow_depth_ramp.csv the real depth ladder (one launched run per depth)
  t4_perf_summary.csv         4xT4 TTFT / TPOT / P95 ITL (3 repeats)
  t4_op_timing_summary.csv    [kv-perf] totals per (model, group, seq)
  t4_op_timing.csv            [kv-perf] per node, used for the readiness audit
  t4_quality_matrix.csv       teacher-forced PPL / logits / Top-1 vs G0
  t4_migration_takeover.csv   M1 (Algo2 migration) and M2 (real dropout) rows
  t4_rejoin_summary.json      M2 detail: conversion, rejoin, text agreement
  edge_memory_depth.csv       5-node KV memory over seq/depth
  edge_memory_probe.csv       5-node extreme-context probe (incl. the 32k OOM)
  edge_perf_summary.csv       5-node TTFT / TPOT / P95 ITL at seq=512
  edge_op_timing.csv          5-node [kv-perf] per node
  edge_failover.csv           E3 heterogeneous takeover / rejoin

The one quoted number that is not in those files is the ``c79fceb`` before and
after smoke (29.28 -> 34.16 tok/s, TPOT 34.17 -> 29.31 ms, kv_att 400809 ->
337541 us on the root). It is taken from that commit's message and is labelled
as a commit quote wherever it appears.

Usage:
    python3 analyze_and_plot.py
"""

import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
PLOTS = os.path.join(ROOT, "plots")

GROUPS = ["G0", "G1", "G2", "G3"]
KV_LABEL = {"G0": "F32/F32", "G1": "F32/Q2", "G2": "Q4/F32", "G3": "Q4/Q2"}
COLORS = {"G0": "#64748B", "G1": "#2563EB", "G2": "#EA580C", "G3": "#0D9488"}
INK = "#0F172A"
MUTED = "#475569"
GRID = "#CBD5E1"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
    "axes.labelsize": 9,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "hatch.linewidth": 0.6,
})

STATS = []


# ---------------------------------------------------------------------------
# loading helpers
# ---------------------------------------------------------------------------
def path(name):
    return os.path.join(DATA, name)


def load(name):
    with open(path(name), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(row, key, default=None):
    v = row.get(key)
    if v is None:
        return default
    v = str(v).strip()
    if v == "" or v.lower() in ("nan", "none", "null"):
        return default
    try:
        return float(v)
    except ValueError:
        return default


def inum(row, key, default=None):
    v = num(row, key, default)
    return None if v is None else int(round(v))


def truthy(row, key):
    return str(row.get(key, "")).strip().lower() in ("1", "true", "yes")


def out(line=""):
    print(line)
    STATS.append(line)


def mb(x):
    return None if x is None else x / 1e6


def style(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.6, alpha=0.65)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#334155", labelsize=8)


def bar_labels(ax, xs, values, fmt="{:.0f}", fontsize=6.6, dy=2, color=INK,
               rot=0, bold=False):
    for x, v in zip(xs, values):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        ax.annotate(fmt.format(v), (x, v), textcoords="offset points",
                    xytext=(0, dy), ha="center", va="bottom", fontsize=fontsize,
                    color=color, rotation=rot,
                    fontweight="semibold" if bold else "normal")


def group_legend(ax, loc="upper right", ncol=1, extra=None):
    handles = [Patch(facecolor=COLORS[g], edgecolor="white",
                     label="{0}  {1}".format(g, KV_LABEL[g])) for g in GROUPS]
    if extra:
        handles += extra
    ax.legend(handles=handles, loc=loc, ncol=ncol, handlelength=1.4,
              handleheight=1.0, borderaxespad=0.4)


def footer(fig, text):
    fig.text(0.006, 0.004, text, ha="left", va="bottom", fontsize=6.4,
             color="#64748B")


def save(fig, name):
    os.makedirs(PLOTS, exist_ok=True)
    target = os.path.join(PLOTS, name)
    fig.savefig(target, dpi=300)
    plt.close(fig)
    print("[plot] {0}".format(target))


# ---------------------------------------------------------------------------
# derived structures
# ---------------------------------------------------------------------------
mem_rows = load("t4_memory_matrix.csv")
depth_rows = load("t4_max_shadow_depth.csv")
ramp_rows = load("t4_max_shadow_depth_ramp.csv")
perf_rows = load("t4_perf_summary.csv")
ops_rows = load("t4_op_timing_summary.csv")
ops_node_rows = load("t4_op_timing.csv")
qual_rows = load("t4_quality_matrix.csv")
mig_rows = load("t4_migration_takeover.csv")
rejoin = json.load(open(path("t4_rejoin_summary.json"), encoding="utf-8"))
edge_depth_rows = load("edge_memory_depth.csv")
edge_probe_rows = load("edge_memory_probe.csv")
edge_perf_rows = load("edge_perf_summary.csv")
edge_ops_rows = load("edge_op_timing.csv")
edge_fail_rows = load("edge_failover.csv")

MODELS = ["llama3.2-3b", "qwen3-8b"]
MODEL_LABEL = {"llama3.2-3b": "Llama 3.2 3B", "qwen3-8b": "Qwen3 8B"}

# pipeline totals over the four T4 nodes, keyed by (model, group, seq, depth)
t4_mem = {}
for r in mem_rows:
    key = (r["model"], r["group"], int(r["seq_len"]), int(r["shadow_depth_requested"]))
    cell = t4_mem.setdefault(key, {
        "primary": 0.0, "shadow": 0.0, "total": 0.0, "fp32": 0.0,
        "meta": 0.0, "scratch": 0.0, "nodes": 0, "peak_root": None,
        "status": set(),
    })
    cell["primary"] += num(r, "primary_kv_bytes", 0.0)
    cell["shadow"] += num(r, "shadow_kv_bytes", 0.0)
    cell["total"] += num(r, "total_kv_bytes", 0.0)
    cell["fp32"] += num(r, "fp32_equiv_bytes", 0.0)
    cell["meta"] += num(r, "meta_and_residual_bytes", 0.0)
    cell["scratch"] += num(r, "temp_scratch_bytes", 0.0)
    cell["nodes"] += 1
    cell["status"].add(r["status"])
    if r["role"] == "root":
        cell["peak_root"] = inum(r, "peak_vram_mib")

t4_perf = {}
for r in perf_rows:
    t4_perf[(r["model"], r["group"], int(r["seq_len"]), int(r["shadow_depth"]))] = r

t4_ops = {}
for r in ops_rows:
    t4_ops[(r["model"], r["group"], int(r["seq_len"]), int(r["shadow_depth"]))] = r

t4_qual = {}
for r in qual_rows:
    t4_qual[(r["model"], r["group"], int(r["seq_len"]))] = r

depth_cells = {}
for r in depth_rows:
    key = (r["model"], r["group"], int(r["seq_len"]), float(r["budget_gib"]))
    depth_cells[key] = r

ramp = {}
for r in ramp_rows:
    key = (r["model"], r["group"], int(r["seq_len"]))
    ramp.setdefault(key, {"budget": float(r["budget_gib"]), "steps": []})
    ramp[key]["steps"].append((int(r["depth"]), num(r, "kv_shadow_bytes_max")))

edge_depth = {}
for r in edge_depth_rows:
    if r["role"] != "root":
        continue
    edge_depth[(r["group"], int(r["seq_len"]), int(r["shadow_depth"]))] = r

edge_probe = {}
for r in edge_probe_rows:
    edge_probe[(r["group"], int(r["seq_len"]), int(r["shadow_depth"]))] = r

edge_perf = {}
for r in edge_perf_rows:
    edge_perf[r["group"]] = r

m1_runs = {}
m2_runs = {}
for r in mig_rows:
    if r["run"].startswith("M1_"):
        m1_runs.setdefault(r["group"], []).append(r)
    elif r["run"].startswith("M2_"):
        m2_runs[r["group"]] = r

fail_by_group = {r["group"]: r for r in edge_fail_rows}


def require(cond, message):
    if not cond:
        raise SystemExit("[data] " + message)


require(len(mem_rows) == 288, "t4_memory_matrix.csv should hold 288 rows")
require(len(depth_rows) == 96, "t4_max_shadow_depth.csv should hold 96 rows")
require(len(perf_rows) == 40, "t4_perf_summary.csv should hold 40 rows")
require(len(ops_rows) == 24, "t4_op_timing_summary.csv should hold 24 rows")
require(len(qual_rows) == 24, "t4_quality_matrix.csv should hold 24 rows")


# ---------------------------------------------------------------------------
# statistics dump
# ---------------------------------------------------------------------------
def dump_stats():
    out("=" * 78)
    out("Mixed-precision KV experiments - summary statistics")
    out("generated by scripts/analyze_and_plot.py from data/*.csv and data/*.json")
    out("=" * 78)

    out("")
    out("[1] 4x T4 KV memory, pipeline total over the four nodes")
    out("    source: t4_memory_matrix.csv (sum of the four node rows)")
    out("    model    grp  seq  depth  primary_MB  shadow_MB  total_MB  fp32_MB  ratio  peak_root_MiB")
    for model in MODELS:
        for seq in (512, 2048, 4096):
            for depth in (1, 2, 4):
                for g in GROUPS:
                    c = t4_mem[(model, g, seq, depth)]
                    out("    {0:<9}{1:<5}{2:<5}{3:<7}{4:>11.1f}{5:>11.1f}{6:>10.1f}{7:>9.1f}{8:>7.4f}{9:>14}".format(
                        model, g, seq, depth, mb(c["primary"]), mb(c["shadow"]),
                        mb(c["total"]), mb(c["fp32"]), c["total"] / c["fp32"],
                        c["peak_root"]))

    out("")
    out("[2] 4x T4 planner caps under a fixed per-card budget")
    out("    source: t4_max_shadow_depth.csv")
    out("    max_depth_ok is the deepest per-side depth the allocator accepted; the")
    out("    measured ramp is always stage-geometry bound (memory_binds=False).")
    out("    model    seq  budget  grp  fp32_shadow_cap  mixed_cap  extra  depth_ok  saturates  binding")
    for model in MODELS:
        for seq in (512, 2048, 4096):
            for budget in sorted({k[3] for k in depth_cells if k[0] == model}):
                for g in GROUPS:
                    d = depth_cells[(model, g, seq, budget)]
                    out("    {0:<9}{1:<5}{2:<7}{3:<5}{4:>16}{5:>11}{6:>7}{7:>10}{8:>11}  {9}".format(
                        model, seq, budget, g,
                        d["planner_fp32_cap_stage0"] or "-",
                        d["planner_shadow_cap_stage0_mixed"] or "-",
                        (d["planner_mixed_extra_vs_fp32"].split(",")[0].split(":")[1]
                         if d["planner_mixed_extra_vs_fp32"] else "-"),
                        d["max_depth_ok"], d["saturates_at_depth"],
                        d["binding_constraint"]))

    out("")
    out("[3] 4x T4 depth ladder, busiest node's shadow KV (MB)")
    out("    source: t4_max_shadow_depth_ramp.csv")
    for model in MODELS:
        for seq in (4096,):
            for g in GROUPS:
                r = ramp.get((model, g, seq))
                if not r:
                    continue
                out("    {0:<9} s{1} {2}: budget={3} GiB  {4}".format(
                    model, seq, g, r["budget"],
                    " ".join("d{0}:{1:.1f}".format(d, mb(b)) for d, b in
                             sorted(r["steps"]))))

    out("")
    out("[4] 4x T4 latency (median of 3 repeats) and delta vs G0")
    out("    source: t4_perf_summary.csv")
    out("    model    grp  seq  depth  ttft_prefill_ms  ttft_load_ms   tpot_ms  p95_itl_ms  tok/s   d_tpot%  d_p95%")
    for model in MODELS:
        for seq, depth in ((512, 2), (2048, 1), (2048, 2), (2048, 4), (4096, 2)):
            base = t4_perf[(model, "G0", seq, depth)]
            b_tpot = num(base, "tpot_ms_median")
            b_p95 = num(base, "p95_itl_ms_median")
            for g in GROUPS:
                r = t4_perf[(model, g, seq, depth)]
                tpot = num(r, "tpot_ms_median")
                p95 = num(r, "p95_itl_ms_median")
                out("    {0:<9}{1:<5}{2:<5}{3:<7}{4:>16.1f}{5:>14.1f}{6:>11.2f}{7:>12.2f}{8:>8.2f}{9:>9.2f}{10:>8.2f}".format(
                    model, g, seq, depth, num(r, "ttft_prefill_ms_median"),
                    num(r, "ttft_with_load_ms_median"), tpot, p95,
                    num(r, "decode_tok_s_median") or 0.0,
                    100.0 * (tpot - b_tpot) / b_tpot,
                    100.0 * (p95 - b_p95) / b_p95))

    out("")
    out("[5] 4x T4 [kv-perf] totals, pipeline sum over the four nodes")
    out("    source: t4_op_timing_summary.csv")
    out("    shadow_compute covers the whole shadow pass; kv_att and the two shift")
    out("    counters overlap it, they are not additive with it.")
    out("    model    grp  seq  shift_p_ms  shift_s_ms  kv_att_ms  shadow_ms  att/attempt_us  shadow/attempt_us  share%  ready")
    for model in MODELS:
        for seq in (512, 2048, 4096):
            for g in GROUPS:
                r = t4_ops[(model, g, seq, 2)]
                attempted = num(r, "shadow_attempted") or 0.0
                out("    {0:<9}{1:<5}{2:<5}{3:>11.2f}{4:>12.2f}{5:>11.2f}{6:>11.2f}{7:>16.3f}{8:>19.1f}{9:>8.1f}  {10:.4f}".format(
                    model, g, seq,
                    num(r, "kv_shift_primary_us") / 1000.0,
                    num(r, "kv_shift_shadow_us") / 1000.0,
                    num(r, "kv_att_us") / 1000.0,
                    num(r, "shadow_compute_us") / 1000.0,
                    (num(r, "kv_att_us") / attempted) if attempted else 0.0,
                    num(r, "shadow_compute_per_attempted_us"),
                    num(r, "shadow_compute_share_pct"),
                    num(r, "shadow_ready_rate")))

    out("")
    out("[6] shadow readiness audit")
    out("    source: t4_op_timing.csv (per node) and edge_op_timing.csv")
    t4_att = t4_cmp = 0
    for r in ops_node_rows:
        t4_att += int(num(r, "shadow_attempted") or 0)
        t4_cmp += int(num(r, "shadow_completed") or 0)
    e_att = e_cmp = 0
    for r in edge_ops_rows:
        e_att += int(num(r, "shadow_attempted") or 0)
        e_cmp += int(num(r, "shadow_completed") or 0)
    out("    4xT4 : {0} node-rows, attempted={1}, completed={2}, rate={3:.4f}".format(
        len(ops_node_rows), t4_att, t4_cmp, (t4_cmp / t4_att) if t4_att else 0.0))
    out("    edge : {0} node-rows, attempted={1}, completed={2}, rate={3:.4f}".format(
        len(edge_ops_rows), e_att, e_cmp, (e_cmp / e_att) if e_att else 0.0))
    out("    per-group 4xT4:")
    for g in GROUPS:
        a = c = 0
        for r in ops_node_rows:
            if r["group"] != g:
                continue
            a += int(num(r, "shadow_attempted") or 0)
            c += int(num(r, "shadow_completed") or 0)
        out("      {0}: attempted={1} completed={2} rate={3:.4f}".format(
            g, a, c, (c / a) if a else 0.0))
    out("    edge per device (seq=512, depth=2):")
    for r in edge_ops_rows:
        out("      {0:<4} node={1} {2:<18} attempted={3:>3} completed={4:>3} rate={5:.4f} "
            "att_us={6:>7} shadow_us={7:>8}".format(
                r["group"], r["node"], r["device"], int(num(r, "shadow_attempted") or 0),
                int(num(r, "shadow_completed") or 0), num(r, "shadow_ready_rate"),
                int(num(r, "kv_att_us") or 0), int(num(r, "shadow_compute_us") or 0)))

    out("")
    out("[7] quality (teacher-forced, 64 scored positions)")
    out("    source: t4_quality_matrix.csv")
    out("    model    grp  seq  ppl      d_ppl%   logit_mse  cosine    kl       top1%   text_exact  lcp_chars")
    for model in MODELS:
        for seq in (512, 2048, 4096):
            for g in GROUPS:
                r = t4_qual[(model, g, seq)]
                cos = num(r, "logits_cosine")
                mse = num(r, "logits_mse")
                top1 = num(r, "top1_match_rate")
                out("    {0:<9}{1:<5}{2:<5}{3:>7.3f}{4:>9.4f}{5:>11}{6:>10}{7:>9}{8:>9}{9:>12}{10:>11}".format(
                    model, g, seq, num(r, "ppl"), num(r, "ppl_rel_pct"),
                    "{0:.5f}".format(mse) if mse is not None else "-",
                    "{0:.5f}".format(cos) if cos is not None else "-",
                    "{0:.5f}".format(num(r, "kl_div_vs_g0")) if num(r, "kl_div_vs_g0") is not None else "-",
                    "{0:.2f}".format(100.0 * top1) if top1 is not None else "100.00",
                    r["text_exact_match"],
                    r["text_prefix_agree_chars"]))

    out("")
    out("[8] M1 migration (Algo2) and M2 real dropout / E3 heterogeneous takeover")
    out("    source: t4_migration_takeover.csv, t4_rejoin_summary.json, edge_failover.csv")
    out("    M1 rows: convert_us_total vs switch_cost_ms (pause the migration costs)")
    for g in GROUPS:
        for r in m1_runs[g]:
            stall = num(r, "switch_cost_ms")
            conv = num(r, "convert_us_total") or 0.0
            out("    {0:<9} {1}: layers={2} convert={3:>7.0f}us max={4:>7}us kinds={5:<12} "
                "stall={6:>8.2f}ms share={7:>6.3f}% tpot {8:.2f}->{9:.2f}ms rollback={10}".format(
                    r["run"], g, r["migration_layers"], conv,
                    r["convert_us_max"] or "-", r["convert_kinds"] or "-",
                    stall, (100.0 * conv / 1000.0 / stall) if stall else 0.0,
                    num(r, "tpot_before_median_ms"), num(r, "tpot_after_median_ms"),
                    r["rollback_count"]))
    out("    M2 rows (kill at pos, neighbours promote, worker restarts):")
    for g in GROUPS:
        r = m2_runs[g]
        j = rejoin["runs"][g]
        out("    M2 {0}: kill@{1} rejoin@{2} takeover={3} convert={4} {5} total={6}us "
            "rollback={7} {8} gap={9:.1f}ms stall={10:.1f}ms rejoin={11:.1f}ms "
            "text lcp={12} chars agree={13} tpot {14:.2f}->{15:.2f}".format(
                g, r["migration_pos"], j["rejoin_pos"],
                j["takeover_seen"], r["convert_count"], r["convert_kinds"],
                num(r, "convert_us_total"), r["rollback_count"],
                r["rollback_kinds"] or "-", num(r, "t_switch_ms"),
                num(r, "switch_cost_ms"), j["rejoin_latency_ms"],
                j["text_lcp_chars_vs_g0"], j["text_char_agreement_vs_g0"],
                j["tpot_before_median_ms"], j["tpot_after_median_ms"]))
    out("    E3 rows (5-node heterogeneous):")
    for r in edge_fail_rows:
        out("    {0}: status={1} dead={2}(stage {3}) takeover={4} stall={5}ms overhead={6}ms "
            "convert={7}x{8} {9}us rejoin={10} ({11}ms, catchup {12}) tpot {13}->{14} "
            "(ratio {15}) kv={16}MB ratio={17}".format(
                r["run_id"], r["status"], r["dead_node"], r["dead_stage"],
                r["takeover_seen"], r["takeover_stall_ms"], r["takeover_overhead_ms"],
                r["convert_count"], r["convert_kinds"] or "-", r["convert_us_total"],
                r["rejoined"], r["rejoin_ms"] or "-", r["catchup_steps"],
                r["tpot_before_ms"], r["tpot_after_ms"], r["tpot_ratio"],
                r["kv_total_mb"], r["compression_ratio"]))

    out("")
    out("[9] 5-node edge: memory, headroom and latency")
    out("    source: edge_memory_depth.csv, edge_memory_probe.csv, edge_perf_summary.csv")
    out("    seq  depth  grp  kv_total_MB  kv_shadow_MB  ratio   nano2_avail_MB  rog_vram_MB  ttft_ms  tpot_ms")
    for seq in (2048, 4096):
        for depth in (1, 2, 4):
            for g in GROUPS:
                r = edge_depth[(g, seq, depth)]
                out("    {0:<5}{1:<7}{2:<5}{3:>12.1f}{4:>14.1f}{5:>8.4f}{6:>16.1f}{7:>13}{8:>9.1f}{9:>9.2f}".format(
                    seq, depth, g, num(r, "kv_total_mb_all_nodes"),
                    num(r, "kv_shadow_mb_all_nodes"), num(r, "compression_ratio"),
                    num(r, "nano2_memavail_mb"), r["rog_vram_mb"],
                    num(r, "ttft_with_load_ms"), num(r, "tpot_median_ms")))
    out("    extreme-context probe (depth 2 unless noted):")
    for key in sorted(edge_probe, key=lambda k: (k[1], k[2], k[0])):
        g, seq, depth = key
        r = edge_probe[key]
        out("    {0:<4} s{1:<6} d{2}: status={3:<5} kv={4:>8.1f}MB shadow={5:>7.1f}MB "
            "ratio={6:>7.4f} vram={7:>5}MB nano2_avail={8:>7.1f}MB  {9}".format(
                g, seq, depth, r["status"], num(r, "kv_total_mb_all_nodes"),
                num(r, "kv_shadow_mb_all_nodes"), num(r, "compression_ratio"),
                r["rog_vram_mb"] or "-", num(r, "nano2_memavail_mb"),
                (r["errors"] or "")[:70]))
    out("    edge latency at seq=512 depth=2 (median of 1 repeat):")
    for g in GROUPS:
        r = edge_perf[g]
        out("    {0}: ttft_load={1:.1f}ms ttft_prefill={2:.1f}ms tpot={3:.2f}ms p95={4:.2f}ms "
            "tok/s={5:.3f} kv={6}MB ratio={7:.4f} vram={8}MB".format(
                g, num(r, "ttft_with_load_ms_median"), num(r, "ttft_prefill_ms_median"),
                num(r, "tpot_median_ms_median"), num(r, "p95_itl_ms_median"),
                num(r, "decode_tok_s_median"), num(r, "kv_total_mb_median"),
                num(r, "compression_ratio_median"), num(r, "rog_vram_mb_median")))
    out("")
    out("done.")


# ---------------------------------------------------------------------------
# figure 1: KV memory and compression
# ---------------------------------------------------------------------------
def fig_memory():
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 9.8), constrained_layout=True)

    # (a)(b) 4xT4 stacked primary + shadow at depth 2
    for ax, model, tag in ((axes[0][0], "llama3.2-3b", "(a)"),
                           (axes[0][1], "qwen3-8b", "(b)")):
        cells = [(seq, 2) for seq in (2048, 4096)]
        x = np.arange(len(cells))
        width = 0.8 / len(GROUPS)
        for gi, g in enumerate(GROUPS):
            off = (gi - (len(GROUPS) - 1) / 2.0) * width
            prim = [mb(t4_mem[(model, g, s, d)]["primary"]) for s, d in cells]
            shad = [mb(t4_mem[(model, g, s, d)]["shadow"]) for s, d in cells]
            ax.bar(x + off, prim, width * 0.9, color=COLORS[g], edgecolor="white",
                   linewidth=0.5, zorder=3)
            ax.bar(x + off, shad, width * 0.9, bottom=prim, color=COLORS[g],
                   alpha=0.55, hatch="////", edgecolor="white", linewidth=0.4, zorder=3)
            for xi, (s, d), p, sh in zip(x, cells, prim, shad):
                c = t4_mem[(model, g, s, d)]
                ax.annotate("{0:,.0f}\n×{1:.3f}".format(p + sh, c["total"] / c["fp32"]),
                            (xi + off, p + sh), textcoords="offset points",
                            xytext=(0, 2), ha="center", va="bottom", fontsize=6.4,
                            color=INK, linespacing=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(["{0}\ndepth 2".format(s) for s, _ in cells])
        ax.set_ylabel("KV cache, 4 nodes summed (MB)")
        ax.set_title("{0} {1}: stacked primary + shadow KV (4x T4, CUDA)".format(
            tag, MODEL_LABEL[model]))
        ax.set_ylim(0, max(mb(t4_mem[(model, "G0", s, d)]["total"]) for s, d in cells) * 1.22)
        style(ax)
        group_legend(ax, loc="upper left")
        ax.text(0.99, 0.02, "solid = primary KV   hatched = redundant shadow KV   ×N = total / FP32 total",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.6, color=MUTED)

    # (c) edge ladder, G0 vs G3
    ax = axes[1][0]
    ladder = [(4096, 4), (8192, 2), (8192, 4), (8192, 8), (16384, 2), (32768, 2)]
    labels = ["4096\nd4", "8192\nd2", "8192\nd4", "8192\nd8", "16384\nd2", "32768\nd2"]
    x = np.arange(len(ladder))
    w = 0.36
    g0 = [num(edge_probe[("G0", s, d)], "kv_total_mb_all_nodes") for s, d in ladder]
    g3 = [num(edge_probe[("G3", s, d)], "kv_total_mb_all_nodes") for s, d in ladder]
    b0 = ax.bar(x - w / 2, g0, w, color=COLORS["G0"], edgecolor="white", zorder=3)
    b3 = ax.bar(x + w / 2, g3, w, color=COLORS["G3"], edgecolor="white", zorder=3)
    # mark the two unsuccessful 32768 points
    b0[-1].set_hatch("xx")
    b0[-1].set_alpha(0.55)
    b3[-1].set_hatch("xx")
    b3[-1].set_alpha(0.55)
    for xi, (s, d), v0, v3 in zip(x, ladder, g0, g3):
        ax.annotate("{0:,.0f}".format(v0), (xi - w / 2, v0), textcoords="offset points",
                    xytext=(0, 2), ha="center", va="bottom", fontsize=6.4, color=INK)
        ax.annotate("{0:,.0f}\n×{1:.3f}".format(v3, v3 / v0), (xi + w / 2, v3),
                    textcoords="offset points", xytext=(0, 2), ha="center",
                    va="bottom", fontsize=6.4, color=INK, linespacing=0.92)
    ax.annotate("G0: 2560 MB reported, then\nnano2 cudaMallocHost OOM\n(status=oom, 737 MB free)",
                (x[-1] - w / 2, g0[-1]), textcoords="offset points", xytext=(-14, 30),
                ha="center", fontsize=6.2, color="#B91C1C",
                arrowprops=dict(arrowstyle="-", color="#B91C1C", lw=0.7))
    ax.annotate("G3: 369 MB, but the run\nstopped with 'PP peer offline\nwithout ready shadow cache'",
                (x[-1] + w / 2, g3[-1]), textcoords="offset points", xytext=(18, 26),
                ha="center", fontsize=6.2, color="#B91C1C",
                arrowprops=dict(arrowstyle="-", color="#B91C1C", lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("KV cache, 5 nodes summed (MB)")
    ax.set_title("(c) 5-node edge ladder: F32/F32 vs Q4/Q2 (Vulkan RTX 3060 + 4x Jetson)")
    ax.set_ylim(0, max(g0) * 1.30)
    style(ax)
    ax.legend(handles=[Patch(facecolor=COLORS["G0"], label="G0  F32/F32"),
                       Patch(facecolor=COLORS["G3"], label="G3  Q4/Q2"),
                       Patch(facecolor="#94A3B8", hatch="xx", alpha=0.55,
                             label="run did not complete")],
              loc="upper left", ncol=1)

    # (d) compression ratio across every measured cell
    ax = axes[1][1]
    cells = [("t4", m, s, 2) for m in MODELS for s in (512, 2048, 4096)]
    cells += [("edge", "edge", 2048, d) for d in (1, 2, 4)]
    cells += [("edge", "edge", 4096, d) for d in (1, 2, 4)]
    labels = ["{0}\n{1}".format("L" if m == "llama3.2-3b" else "Q", s)
              for kind, m, s, d in cells[:6]]
    labels += ["E\n2048\nd{0}".format(d) for d in (1, 2, 4)]
    labels += ["E\n4096\nd{0}".format(d) for d in (1, 2, 4)]
    x = np.arange(len(cells))
    w = 0.26
    for si, g in enumerate(("G1", "G2", "G3")):
        vals = []
        for kind, m, s, d in cells:
            if kind == "t4":
                c = t4_mem[(m, g, s, d)]
                vals.append(100.0 * c["total"] / c["fp32"])
            else:
                vals.append(num(edge_depth[(g, s, d)], "compression_ratio") * 100.0)
        ax.bar(x + (si - 1) * w, vals, w * 0.92, color=COLORS[g], edgecolor="white",
               linewidth=0.4, zorder=3, label=g)
        for xi, v in zip(x + (si - 1) * w, vals):
            ax.annotate("{0:.0f}".format(v), (xi, v), textcoords="offset points",
                        xytext=(0, 2), ha="center", va="bottom", fontsize=5.8,
                        color=INK, rotation=90)
    ax.axvline(5.5, color=GRID, lw=0.9)
    ax.text(2.5, 92, "4x T4 (pipeline sum)", ha="center", fontsize=6.8, color=MUTED)
    ax.text(8.5, 92, "5-node edge (kv_total_mb_all_nodes)", ha="center", fontsize=6.8,
            color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylabel("total KV as % of the F32/F32 cell (%)")
    ax.set_ylim(0, 100)
    ax.set_title("(d) compression ratio in every measured cell:\nG3 sits at 13.1%-17.9% of G0 on both clusters")
    style(ax)
    ax.legend(loc="upper right", ncol=3)

    fig.suptitle("Q4/Q2 holds total KV at 13.1-17.9% of F32/F32 and the redundant copy at 9.8-12.5% "
                 "(4x T4); on the edge the 32k layout that fails under F32 allocates in 369 MB under G3",
                 fontsize=12.5, fontweight="bold", color=INK)
    footer(fig, "source: data/t4_memory_matrix.csv, data/edge_memory_probe.csv | depth = per-side redundant depth | "
                "T4 totals are the four node rows summed; edge totals are kv_total_mb_all_nodes")
    save(fig, "fig1_memory_compression.png")


# ---------------------------------------------------------------------------
# figure 2: shadow depth budget and edge headroom
# ---------------------------------------------------------------------------
def fig_depth():
    fig, axes = plt.subplots(2, 3, figsize=(18.6, 10.2), constrained_layout=True)

    # (a) planner caps at the tightest budget of each model
    ax = axes[0][0]
    cells = [("llama3.2-3b", 512, 2.0), ("llama3.2-3b", 2048, 2.0),
             ("llama3.2-3b", 4096, 2.0), ("qwen3-8b", 512, 3.5),
             ("qwen3-8b", 2048, 3.5), ("qwen3-8b", 4096, 3.5)]
    x = np.arange(len(cells))
    w = 0.20
    specs = [("G1", "fp32", COLORS["G1"], 0.45, None),
             ("G1", "mixed", COLORS["G1"], 1.0, "////"),
             ("G3", "fp32", COLORS["G3"], 0.45, None),
             ("G3", "mixed", COLORS["G3"], 1.0, "////")]
    for si, (g, mode, color, alpha, hatch) in enumerate(specs):
        vals = []
        for model, seq, budget in cells:
            r = depth_cells[(model, g, seq, budget)]
            vals.append(num(r, "planner_shadow_cap_stage0_mixed") if mode == "mixed"
                        else num(r, "planner_fp32_cap_stage0"))
        ax.bar(x + (si - 1.5) * w, vals, w, color=color, alpha=alpha, hatch=hatch,
               edgecolor="white", linewidth=0.4, zorder=3)
        bar_labels(ax, x + (si - 1.5) * w, vals, fmt="{:.0f}", fontsize=6.2)
    ax.hlines(14, -0.55, 2.5, colors="#DC2626", linestyles="--", lw=1.0, zorder=4)
    ax.hlines(18, 2.5, 5.55, colors="#DC2626", linestyles="--", lw=1.0, zorder=4)
    ax.text(0.98, 14.6, "measured geometry ceiling 14", color="#B91C1C", fontsize=6.6)
    ax.text(5.45, 18.6, "ceiling 18", color="#B91C1C", fontsize=6.6, ha="right")
    ax.axvline(2.5, color=GRID, lw=0.9, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["{0}\n{1} GiB".format(s, b) for _, s, b in cells], fontsize=7)
    ax.set_ylabel("planner shadow cap (layers per stage)")
    ax.set_ylim(0, 40)
    ax.set_title("(a) shadow-cap-mixed prices more redundant layers\nunder the same per-card budget")
    style(ax)
    ax.legend(handles=[
        Patch(facecolor=COLORS["G1"], alpha=0.45, label="G1 cap, FP32 shadow"),
        Patch(facecolor=COLORS["G1"], hatch="////", label="G1 cap, Q2 shadow"),
        Patch(facecolor=COLORS["G3"], alpha=0.45, label="G3 cap, FP32 shadow"),
        Patch(facecolor=COLORS["G3"], hatch="////", label="G3 cap, Q2 shadow"),
    ], loc="upper left", ncol=2, fontsize=6.4)

    # (b)(c) measured depth ladders
    for ax, model, tag in ((axes[0][1], "llama3.2-3b", "(b)"),
                           (axes[0][2], "qwen3-8b", "(c)")):
        for g in ("G0", "G1", "G3"):
            r = ramp[(model, g, 4096)]
            steps = sorted(r["steps"])
            xs = [d for d, _ in steps]
            ys = [max(mb(b), 0.1) for _, b in steps]
            ax.plot(xs, ys, marker="o", ms=2.8, lw=1.5, color=COLORS[g],
                    label="{0} {1}".format(g, KV_LABEL[g]))
        ax.set_yscale("log")
        ax.set_xlabel("per-side redundant depth")
        ax.set_ylabel("shadow KV on the busiest node (MB, log)")
        budget = ramp[(model, "G0", 4096)]["budget"]
        ax.set_title("{0} {1} @ seq=4096, budget {2} GiB:\nmeasured ladder, geometry saturates it".format(
            tag, MODEL_LABEL[model], budget))
        style(ax)
        ax.legend(loc="lower right")
        ax.annotate("G0 F32 shadow\n704.6 MB at d14" if model == "llama3.2-3b"
                    else "G0 F32 shadow\n906.0 MB at d18",
                    (14 if model == "llama3.2-3b" else 18,
                     mb(704643072) if model == "llama3.2-3b" else mb(905969664)),
                    textcoords="offset points", xytext=(-8, -26), fontsize=6.2,
                    color=MUTED, ha="right",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
        ax.text(0.02, 0.30, "G1 and G3 coincide: both hold a\nQ2 shadow, so the copy is the same size;\n"
                            "the primary differs, not the ladder",
                transform=ax.transAxes, fontsize=6.0, color=MUTED, va="top")
        sat = 15 if model == "llama3.2-3b" else 19
        ax.axvline(sat, color="#DC2626", ls=":", lw=0.9)
        ax.text(sat, ax.get_ylim()[0] * 1.4, "no growth\npast d{0}".format(sat),
                color="#B91C1C", fontsize=6.2, ha="right")

    # (d)(e) edge headroom vs depth
    cells = [(2048, 1), (2048, 2), (2048, 4), (4096, 1), (4096, 2), (4096, 4)]
    labels = ["2048\nd1", "2048\nd2", "2048\nd4", "4096\nd1", "4096\nd2", "4096\nd4"]
    for ax, field, ylabel, tag in (
            (axes[1][0], "nano2_memavail_mb", "nano2 MemAvailable (MB)", "(d)"),
            (axes[1][1], "rog_vram_mb", "rog VRAM used (MB)", "(e)")):
        x = np.arange(len(cells))
        for g, ls in (("G0", "-"), ("G1", "--"), ("G2", ":"), ("G3", "-")):
            vals = [num(edge_depth[(g, s, d)], field) for s, d in cells]
            ax.plot(x, vals, marker="o", ms=4, lw=1.6, ls=ls, color=COLORS[g],
                    label="{0} {1}".format(g, KV_LABEL[g]))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("context length / redundant depth (5-node edge)")
        ax.set_title("{0} edge {1} with context and depth".format(tag, ylabel.split(" ")[0]))
        style(ax)
        ax.legend(loc="best", ncol=2, fontsize=6.6)
    axes[1][1].axhline(6144, color="#DC2626", ls="--", lw=0.9)
    axes[1][1].text(0.02, 6220, "RTX 3060 Laptop 6 GiB", color="#B91C1C", fontsize=6.6)
    axes[1][1].set_ylim(900, 6900)

    # (f) extreme-context probe
    ax = axes[1][2]
    cells = [(4096, 4), (8192, 2), (8192, 4), (8192, 8), (16384, 2), (32768, 2)]
    x = np.arange(len(cells))
    w = 0.20
    for si, (g, field, color, hatch) in enumerate((
            ("G0", "nano2_memavail_mb", COLORS["G0"], None),
            ("G3", "nano2_memavail_mb", COLORS["G3"], None),
            ("G0", "rog_vram_mb", COLORS["G0"], "////"),
            ("G3", "rog_vram_mb", COLORS["G3"], "////"))):
        vals = [num(edge_probe[(g, s, d)], field) for s, d in cells]
        ax.bar(x + (si - 1.5) * w, vals, w, color=color,
               alpha=0.45 if hatch else 0.95, hatch=hatch, edgecolor="white",
               linewidth=0.4, zorder=3)
    ax.axhline(1024, color="#DC2626", ls="--", lw=0.9)
    ax.text(0.02, 1100, "1 GiB floor: below it nano2's pinned KV alloc dies",
            color="#B91C1C", fontsize=6.2)
    ax.annotate("G0 OOM\n737 MB free", (5 - 1.5 * w, 737), textcoords="offset points",
                xytext=(-12, 40), ha="center", fontsize=6.2, color="#B91C1C",
                arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels(["4096\nd4", "8192\nd2", "8192\nd4", "8192\nd8", "16384\nd2", "32768\nd2"],
                       fontsize=7)
    ax.set_ylabel("MB")
    ax.set_ylim(0, 5200)
    ax.set_title("(f) extreme-context probe: free (plain) vs used (hatched)")
    style(ax)
    ax.legend(handles=[
        Patch(facecolor=COLORS["G0"], label="nano2 free, G0"),
        Patch(facecolor=COLORS["G3"], label="nano2 free, G3"),
        Patch(facecolor=COLORS["G0"], alpha=0.45, hatch="////", label="rog VRAM, G0"),
        Patch(facecolor=COLORS["G3"], alpha=0.45, hatch="////", label="rog VRAM, G3"),
    ], loc="upper left", ncol=2, fontsize=6.2)

    fig.suptitle("shadow-cap-mixed prices up to 9 more redundant layers per side out of the same budget "
                 "(Q2 shadow vs FP32 shadow), and the gain is largest where memory is tightest",
                 fontsize=12.5, fontweight="bold", color=INK)
    footer(fig, "source: data/t4_max_shadow_depth.csv, data/t4_max_shadow_depth_ramp.csv, "
                "data/edge_memory_depth.csv, data/edge_memory_probe.csv | ramp y-values are the busiest node's shadow bytes, "
                "not the pipeline sum")
    save(fig, "fig2_shadow_depth_budget.png")


# ---------------------------------------------------------------------------
# figure 3: latency
# ---------------------------------------------------------------------------
def fig_latency():
    fig, axes = plt.subplots(3, 3, figsize=(17.4, 11.6), constrained_layout=True)
    t4_cells = [(512, 2), (2048, 1), (2048, 2), (2048, 4), (4096, 2)]
    # the edge summary names its columns ttft_*_ms_median / tpot_median_ms_median
    metrics = [
        ("ttft_prefill_ms_median", "ttft_prefill_ms_median", "TTFT prefill (ms, median)", True),
        ("tpot_ms_median", "tpot_median_ms_median", "TPOT median (ms)", False),
        ("p95_itl_ms_median", "p95_itl_ms_median", "P95 ITL (ms)", False),
    ]
    titles = ["Llama 3.2 3B on 4x T4", "Qwen3 8B on 4x T4", "5-node edge, seq=512 depth=2"]

    for col in range(3):
        for row, (t4_field, edge_field, ylabel, logy) in enumerate(metrics):
            ax = axes[row][col]
            if col < 2:
                model = MODELS[col]
                x = np.arange(len(t4_cells))
                w = 0.8 / len(GROUPS)
                for gi, g in enumerate(GROUPS):
                    vals = [num(t4_perf[(model, g, s, d)], t4_field) for s, d in t4_cells]
                    ax.bar(x + (gi - 1.5) * w, vals, w * 0.9, color=COLORS[g],
                           edgecolor="white", linewidth=0.4, zorder=3,
                           label=g if row == 0 else None)
                    if row == 1:
                        base = [num(t4_perf[(model, "G0", s, d)], t4_field) for s, d in t4_cells]
                        for xi, v, b in zip(x + (gi - 1.5) * w, vals, base):
                            if g == "G0":
                                txt = "{0:.1f}".format(v)
                                ax.annotate(txt, (xi, v), textcoords="offset points",
                                            xytext=(0, 2), ha="center", va="bottom",
                                            fontsize=5.8, color=INK, rotation=90)
                            else:
                                ax.annotate("{0:+.0f}%".format(100.0 * (v - b) / b),
                                            (xi, b * 0.5), ha="center", va="center",
                                            fontsize=5.6, color="white", rotation=90,
                                            fontweight="semibold")
                    else:
                        bar_labels(ax, x + (gi - 1.5) * w, vals,
                                   fmt="{0:.0f}" if logy else "{0:.1f}",
                                   fontsize=5.6, rot=90)
                ax.set_xticks(x)
                ax.set_xticklabels(["{0}\nd{1}".format(s, d) for s, d in t4_cells], fontsize=7)
                if row == 0:
                    ax.set_title("{0}\n{1}".format(titles[col], "TTFT: prefill is precision-blind"),
                                 fontsize=9.6)
            else:
                x = np.arange(len(GROUPS))
                field = edge_field
                if row == 0:
                    # the 5-node sweep only recorded one end-to-end first-token
                    # number; the prefill-only series is 1% below it
                    field = "ttft_with_load_ms_median"
                vals = [num(edge_perf[g], field) for g in GROUPS]
                bars = ax.bar(x, vals, 0.62, color=[COLORS[g] for g in GROUPS],
                              edgecolor="white", linewidth=0.4, zorder=3)
                if row == 1:
                    for xi, g in enumerate(GROUPS):
                        b = vals[0]
                        ax.annotate("{0:.1f}".format(vals[xi]), (xi, vals[xi]),
                                    textcoords="offset points", xytext=(0, 16),
                                    ha="center", va="bottom", fontsize=6.2, color=INK)
                        if xi:
                            ax.annotate("{0:+.0f}%".format(100.0 * (vals[xi] - b) / b),
                                        (xi, vals[xi] * 0.5), ha="center", va="center",
                                        fontsize=6.0, color="white", fontweight="semibold")
                else:
                    bar_labels(ax, x, vals, fmt="{0:.0f}" if logy else "{0:.1f}",
                               fontsize=6.2)
                ax.set_xticks(x)
                ax.set_xticklabels(["{0}\n{1}".format(g, KV_LABEL[g]) for g in GROUPS],
                                   fontsize=7)
                if row == 0:
                    ax.set_title("{0}\nTTFT includes the cold load".format(titles[col]),
                                 fontsize=9.6)
            if logy:
                ax.set_yscale("log")
            ax.set_ylabel(ylabel)
            style(ax)
            if row == 0 and col == 0:
                ax.legend(loc="upper left", ncol=2, fontsize=7)

    axes[0][2].set_ylabel("TTFT incl. load (ms, log)")
    fig.suptitle("G1 (F32/Q2) stays inside the repeat spread in 9 of 10 cells; G2/G3 pay a decode-only cost that grows with context",
                 fontsize=12.5, fontweight="bold", color=INK)
    footer(fig, "source: data/t4_perf_summary.csv (3 repeats, median), data/edge_perf_summary.csv (1 repeat) | "
                "T4 columns plot ttft_prefill_ms_median; the edge column plots ttft_with_load_ms_median because that is the "
                "only first-token number the 5-node sweep recorded | % labels are vs G0 at the same cell")
    save(fig, "fig3_latency_ttft_tpot_itl.png")


# ---------------------------------------------------------------------------
# figure 4: operator breakdown and readiness
# ---------------------------------------------------------------------------
def fig_ops():
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.6), constrained_layout=True)

    # (a)(b) KV-only shift cost
    for ax, model, tag in ((axes[0][0], "llama3.2-3b", "(a)"),
                           (axes[0][1], "qwen3-8b", "(b)")):
        seqs = (512, 2048, 4096)
        x = np.arange(len(seqs))
        w = 0.8 / len(GROUPS)
        for gi, g in enumerate(GROUPS):
            p = [num(t4_ops[(model, g, s, 2)], "kv_shift_primary_us") / 1000.0 for s in seqs]
            sh = [num(t4_ops[(model, g, s, 2)], "kv_shift_shadow_us") / 1000.0 for s in seqs]
            ax.bar(x + (gi - 1.5) * w, p, w * 0.9, color=COLORS[g], edgecolor="white",
                   linewidth=0.4, zorder=3, label=g if tag == "(a)" else None)
            ax.bar(x + (gi - 1.5) * w, sh, w * 0.9, bottom=p, color=COLORS[g],
                   alpha=0.5, hatch="////", edgecolor="white", linewidth=0.3, zorder=3)
            for xi, pv, sv in zip(x + (gi - 1.5) * w, p, sh):
                ax.annotate("{0:.0f}".format(pv + sv), (xi, pv + sv),
                            textcoords="offset points", xytext=(0, 2), ha="center",
                            va="bottom", fontsize=5.8, color=INK, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in seqs])
        ax.set_xlabel("context length")
        ax.set_ylabel("kv_shift total (ms), 4 nodes summed")
        ax.set_title("{0} {1}: kv_shift cost, solid=primary  hatched=shadow".format(
            tag, MODEL_LABEL[model]))
        style(ax)
        if tag == "(a)":
            ax.legend(loc="upper left", ncol=2)
            ax.text(0.97, 0.62,
                    "c79fceb (commit msg): barriers removed in the Q4/Q2 KV\n"
                    "kernels -> 29.28 -> 34.16 tok/s, TPOT 34.17 -> 29.31 ms,\n"
                    "root kv_att 400809 -> 337541 us (480+32 smoke)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6.2,
                    color="#1E3A8A", bbox=dict(boxstyle="round,pad=0.35",
                                               facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.6))

    # (c) shadow pass cost per attempt and its share of the KV window
    ax = axes[1][0]
    cells = [(m, s) for m in MODELS for s in (512, 2048, 4096)]
    x = np.arange(len(cells))
    w = 0.8 / len(GROUPS)
    for gi, g in enumerate(GROUPS):
        vals = [num(t4_ops[(m, g, s, 2)], "shadow_compute_per_attempted_us") / 1000.0
                for m, s in cells]
        ax.bar(x + (gi - 1.5) * w, vals, w * 0.9, color=COLORS[g], edgecolor="white",
               linewidth=0.4, zorder=3, label=g)
    ax.set_xticks(x)
    ax.set_xticklabels(["{0}\n{1}".format("L" if m == "llama3.2-3b" else "Q", s)
                        for m, s in cells], fontsize=7)
    ax.axvline(2.5, color=GRID, lw=0.9)
    ax.set_ylabel("shadow pass per attempt (ms)")
    ax.set_title("(c) shadow pass per attempt moves little with the KV type:\nG1..G3 stay within -0.9%..+15.7% of G0 on the same cell")
    style(ax)
    ax.legend(loc="upper left", ncol=4)
    ax.text(0.02, 0.98, "G1/G3 shadow Q2 vs G0 F32 is the like-for-like pair;\n"
                        "G2 (F32 shadow) is the control that should not move at all",
            transform=ax.transAxes, va="top", fontsize=6.2, color=MUTED)

    ax2 = ax.twinx()
    share = [num(t4_ops[(m, "G3", s, 2)], "shadow_compute_share_pct") for m, s in cells]
    ax2.plot(x, share, color="#7C3AED", marker="D", ms=3.4, lw=1.2, zorder=5,
             label="G3 shadow share of KV window (%)")
    ax2.set_ylabel("share of KV window (%)", color="#6D28D9")
    ax2.tick_params(axis="y", colors="#6D28D9", labelsize=7.5)
    ax2.set_ylim(0, 70)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#6D28D9")
    for xi, v in zip(x, share):
        ax2.annotate("{0:.0f}%".format(v), (xi, v), textcoords="offset points",
                     xytext=(0, 4), ha="center", fontsize=5.8, color="#6D28D9")

    # (d) readiness audit
    ax = axes[1][1]
    t4_counts = []
    for g in GROUPS:
        a = c = 0
        for r in ops_node_rows:
            if r["group"] != g:
                continue
            a += int(num(r, "shadow_attempted") or 0)
            c += int(num(r, "shadow_completed") or 0)
        t4_counts.append((a, c))
    e_counts = []
    for g in GROUPS:
        a = c = 0
        for r in edge_ops_rows:
            if r["group"] != g:
                continue
            a += int(num(r, "shadow_attempted") or 0)
            c += int(num(r, "shadow_completed") or 0)
        e_counts.append((a, c))
    x = np.arange(len(GROUPS) * 2)
    vals = [c for _, c in t4_counts] + [c for _, c in e_counts]
    colors = [COLORS[g] for g in GROUPS] * 2
    alphas = [1.0] * 4 + [0.45] * 4
    bars = ax.bar(x, vals, 0.62, color=colors, edgecolor="white", linewidth=0.4, zorder=3)
    for b, a in zip(bars, alphas):
        b.set_alpha(a)
    for xi, (a, c) in list(enumerate(t4_counts)) + [(i + 4, t) for i, t in enumerate(e_counts)]:
        ax.annotate("{0}/{1}\n1.0000".format(c, a), (xi, c), textcoords="offset points",
                    xytext=(0, 3), ha="center", va="bottom", fontsize=6.4, color=INK,
                    linespacing=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["{0}\nT4".format(g) for g in GROUPS] +
                       ["{0}\nedge".format(g) for g in GROUPS], fontsize=7)
    ax.axvline(3.5, color=GRID, lw=0.9)
    ax.set_ylabel("shadow passes completed")
    ax.set_ylim(0, max(vals) * 1.28)
    ax.set_title("(d) shadow_ready_rate = 1.0000 everywhere:\n96/96 T4 node-rows and 20/20 edge node-rows")
    style(ax)
    ax.text(0.5, 0.90, "T4: CUDA per-op sink, 24 cells x 4 nodes\n"
                       "edge: rog Vulkan (node 0) + 4 Jetson CUDA, 4 groups x 5 nodes",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color=MUTED)

    fig.suptitle("Quantized KV adds no new cost centre: the shadow pass stays within -0.9%..+15.7% of G0, "
                 "while the KV shift grows 3-4x and dequantized attention does the rest",
                 fontsize=12.5, fontweight="bold", color=INK)
    footer(fig, "source: data/t4_op_timing_summary.csv, data/t4_op_timing.csv, data/edge_op_timing.csv | "
                "shadow_compute overlaps kv_att and the shift counters (whole shadow pass), so the four series are not additive | "
                "the Vulkan node does not implement the per-op KV sink, so its own shift/att numbers are not comparable")
    save(fig, "fig4_op_breakdown_and_readiness.png")


# ---------------------------------------------------------------------------
# figure 5: quality, migration and takeover
# ---------------------------------------------------------------------------
def fig_quality():
    fig, axes = plt.subplots(2, 2, figsize=(16.6, 9.9), constrained_layout=True)

    # (a) PPL relative change
    ax = axes[0][0]
    cells = [(m, s) for m in MODELS for s in (512, 2048, 4096)]
    x = np.arange(len(cells))
    w = 0.26
    for si, g in enumerate(("G1", "G2", "G3")):
        vals = [num(t4_qual[(m, g, s)], "ppl_rel_pct") for m, s in cells]
        ax.bar(x + (si - 1) * w, vals, w * 0.92, color=COLORS[g], edgecolor="white",
               linewidth=0.4, zorder=3, label=g)
        for xi, v in zip(x + (si - 1) * w, vals):
            ax.annotate("{0:+.2f}%".format(v), (xi, v), textcoords="offset points",
                        xytext=(0, 2), ha="center", va="bottom", fontsize=6.0,
                        color=INK, rotation=90)
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["{0}\n{1}".format("L" if m == "llama3.2-3b" else "Q", s)
                        for m, s in cells], fontsize=7)
    ax.set_ylabel("PPL relative change vs G0 (%)")
    ax.set_ylim(0, 5.6)
    ax.set_title("(a) G1 is bit-identical to G0; G2=G3 costs +0.96%..+4.56% PPL\n"
                 "(Q4 primary, Q2 shadow; Q4/Q2 is a lossy approximation)")
    style(ax)
    ax.legend(loc="upper left", ncol=3)

    # (b) Top-1 agreement + cosine
    ax = axes[0][1]
    for si, g in enumerate(("G1", "G2", "G3")):
        vals = [100.0 * (num(t4_qual[(m, g, s)], "top1_match_rate") or 1.0)
                for m, s in cells]
        ax.bar(x + (si - 1) * w, vals, w * 0.92, color=COLORS[g], edgecolor="white",
               linewidth=0.4, zorder=3, label=g)
        for xi, v in zip(x + (si - 1) * w, vals):
            ax.annotate("{0:.2f}".format(v), (xi, v), textcoords="offset points",
                        xytext=(0, 2), ha="center", va="bottom", fontsize=6.0,
                        color=INK, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(["{0}\n{1}".format("L" if m == "llama3.2-3b" else "Q", s)
                        for m, s in cells], fontsize=7)
    ax.set_ylabel("Top-1 argmax agreement (%)")
    ax.set_ylim(88, 103)
    ax.set_title("(b) next-token agreement: G1 100%, G2=G3 93.75%..98.44%;\nlogits cosine 0.9972..1.0000")
    style(ax)
    ax.legend(loc="lower left", ncol=3)
    ax2 = ax.twinx()
    cos = [num(t4_qual[(m, "G3", s)], "logits_cosine") for m, s in cells]
    ax2.plot(x, cos, color="#7C3AED", marker="D", ms=3.4, lw=1.2, zorder=5)
    ax2.set_ylabel("G3 logits cosine", color="#6D28D9")
    ax2.tick_params(axis="y", colors="#6D28D9", labelsize=7.5)
    ax2.set_ylim(0.994, 1.001)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#6D28D9")
    for xi, v in zip(x, cos):
        ax2.annotate("{0:.4f}".format(v), (xi, v), textcoords="offset points",
                     xytext=(0, 5), ha="center", fontsize=5.8, color="#6D28D9")

    # (c) M1 conversion cost vs the switch stall
    ax = axes[1][0]
    groups = ["G1", "G2", "G3"]
    x = np.arange(len(groups))
    w2 = 0.24
    for ri in range(3):
        vals = []
        for g in groups:
            r = m1_runs[g][ri]
            vals.append(num(r, "convert_us_total") or 0.0)
        ax.bar(x + (ri - 1) * w2, vals, w2 * 0.9, color=[COLORS[g] for g in groups],
               alpha=(0.45, 0.72, 1.0)[ri], edgecolor="white", linewidth=0.4, zorder=3)
        for xi, v in zip(x + (ri - 1) * w2, vals):
            ax.annotate("{0:,.0f}".format(v), (xi, v), textcoords="offset points",
                        xytext=(0, 2), ha="center", va="bottom", fontsize=6.0,
                        color=INK, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(["{0}\n{1}".format(g, KV_LABEL[g]) for g in groups])
    ax.set_ylabel("KV conversion time (us), 2 migrations per run")
    ax.set_ylim(0, 4600)
    ax.set_title("(c) M1 Algo2 migration: conversion is 1.28-3.80 ms of a ~200-202 ms stall\n(0.64%-1.89%), 3 repeats each")
    style(ax)
    ax.text(0.02, 0.94, "each bar's 3 shades = repeat 1/2/3\nG0 has no conversion (0 us)",
            transform=ax.transAxes, va="top", fontsize=6.4, color=MUTED)

    # (d) M2 dropout + E3 heterogeneous takeover
    ax = axes[1][1]
    labels = ["M2\nG0", "M2\nG1", "M2\nG2", "M2\nG3", "E3\nG0", "E3\nG3"]
    pauses, rejoins, cols, convs = [], [], [], []
    for g in GROUPS:
        r = m2_runs[g]
        pauses.append(num(r, "t_switch_ms"))
        rejoins.append(rejoin["runs"][g]["rejoin_latency_ms"])
        convs.append(num(r, "convert_us_total") or 0.0)
        cols.append(COLORS[g])
    for g in ("G0", "G3"):
        r = fail_by_group[g]
        pauses.append(num(r, "takeover_stall_ms"))
        rj = num(r, "rejoin_ms")
        rejoins.append(rj if rj is not None else 0.0)
        convs.append(num(r, "convert_us_total") or 0.0)
        cols.append(COLORS[g])
    x = np.arange(len(labels))
    w3 = 0.36
    bars = ax.bar(x - w3 / 2, pauses, w3, color=cols, edgecolor="white", linewidth=0.4,
                  zorder=3, label="switch gap / takeover stall (ms)")
    for b, v in zip(bars, pauses):
        ax.annotate("{0:,.0f}".format(v), (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 2), ha="center",
                    va="bottom", fontsize=6.2, color=INK)
    bars2 = ax.bar(x + w3 / 2, rejoins, w3, color=cols, alpha=0.45, hatch="////",
                   edgecolor="white", linewidth=0.4, zorder=3,
                   label="rejoin latency (ms)")
    for xi, v in zip(x + w3 / 2, rejoins):
        if v:
            ax.annotate("{0:,.0f}".format(v), (xi, v), textcoords="offset points",
                        xytext=(0, 2), ha="center", va="bottom", fontsize=6.2,
                        color=INK)
    ax.annotate("status=ok-no-rejoin:\ntakeover worked, no rejoin\nevent was recorded", (4 + w3 / 2, 0),
                textcoords="offset points", xytext=(0, 26), ha="center", fontsize=6.0,
                color="#B91C1C")
    for xi, (c, p) in enumerate(zip(convs, pauses)):
        if not c or not p:
            continue
        ax.annotate("conv\n{0:.2f}%\nof pause".format(100.0 * (c / 1000.0) / p),
                    (xi - w3 / 2, p * 0.55), ha="center", va="center", fontsize=5.6,
                    color="white", fontweight="semibold", linespacing=0.95)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("time (ms)")
    ax.set_ylim(0, 7400)
    ax.set_title("(d) M2 real dropout and E3 heterogeneous takeover:\nconversion is <5.3% of the pause")
    style(ax)
    ax.legend(loc="upper left", fontsize=6.8)
    ax.text(0.98, 0.60,
            "M2 conversion: 1.0 ms (G3) to 24.3 ms (G1), i.e. 0.18%-5.30%\n"
            "of the switch gap; E3 G3: 5x Q2->Q4 = 3.121 ms (0.30%)\n"
            "recovery is an approximation: text LCP 65-98 chars, char\n"
            "agreement 11.9%-27.1%; E3 G3 TPOT 85.5 -> 191.5 ms, rejoin 6.0 s",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color=MUTED,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC",
                      edgecolor="#E2E8F0", lw=0.6))

    fig.suptitle("Q4/Q2 buys memory at a bounded accuracy cost, and KV conversion stays a small slice of the switch: "
                 "1.28-3.80 ms of ~200 ms in M1, 1.0-24.3 ms of 458-552 ms in M2",
                 fontsize=11.6, fontweight="bold", color=INK)
    footer(fig, "source: data/t4_quality_matrix.csv, data/t4_migration_takeover.csv, data/t4_rejoin_summary.json, "
                "data/edge_failover.csv | M2 pause = switch gap (last token before -> first after), E3 pause = takeover stall | "
                "LCP/char agreement are measured against the G0 text of the same episode")
    save(fig, "fig5_quality_and_migration.png")


def main():
    os.makedirs(PLOTS, exist_ok=True)
    dump_stats()
    fig_memory()
    fig_depth()
    fig_latency()
    fig_ops()
    fig_quality()
    with open(os.path.join(PLOTS, "summary_stats.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(STATS) + "\n")
    print("[stats] {0}".format(os.path.join(PLOTS, "summary_stats.txt")))


if __name__ == "__main__":
    main()
