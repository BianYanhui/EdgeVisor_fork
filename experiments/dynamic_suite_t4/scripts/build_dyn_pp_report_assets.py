#!/usr/bin/env python3
"""Build analysis summaries and publication figures for Package 1
(Bandwidth-Adaptive Dynamic PP Activation Quantization) of the dynamic PP suite.

Inputs (read-only):
  experiments/dynamic_suite_t4/data/t4_dyn_pp_{adapt,trace,quality,14b_perf}.csv
  experiments/dynamic_suite_edge/data/edge_dyn_pp_{perf,perf_nodes,adapt,trace}.csv

Outputs (only these two directories are written):
  experiments/dynamic_suite_t4/reports/dyn_pp/analysis/*.csv
  experiments/dynamic_suite_t4/reports/dyn_pp/figures/*.png   (300 dpi)

Conventions, kept identical between the CSVs and the figures:
  * `first_switch_pos` / `switch_back_pos` / `first_down_pos` are the switch
    positions recorded in the adapt CSVs, i.e. the decode position at which the
    adaptive policy commits the new wire mode.  The first token *actually sent*
    under the new mode is the following position (the trace shows the new `wire`
    value one row later), so figures mark the recorded switch position, exactly
    as the summary CSVs report it.
  * Decode wire is converted with 1 KB = 1000 B and 1 MB = 1e6 B.
  * Aggregates are medians over repeats unless a mean is explicitly requested.

Usage:
    python3 build_dyn_pp_report_assets.py
"""

import csv
import hashlib
import statistics
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path("/home/byh/B01/EdgeVisor-wansongcc")
T4_DATA = ROOT / "experiments/dynamic_suite_t4/data"
EDGE_DATA = ROOT / "experiments/dynamic_suite_edge/data"
OUT_ROOT = ROOT / "experiments/dynamic_suite_t4/reports/dyn_pp"
ANALYSIS_DIR = OUT_ROOT / "analysis"
FIGURE_DIR = OUT_ROOT / "figures"

T4_ADAPT = T4_DATA / "t4_dyn_pp_adapt.csv"
T4_TRACE = T4_DATA / "t4_dyn_pp_trace.csv"
T4_QUALITY = T4_DATA / "t4_dyn_pp_quality.csv"
T4_14B = T4_DATA / "t4_dyn_pp_14b_perf.csv"
EDGE_PERF = EDGE_DATA / "edge_dyn_pp_perf.csv"
EDGE_NODES = EDGE_DATA / "edge_dyn_pp_perf_nodes.csv"
EDGE_ADAPT = EDGE_DATA / "edge_dyn_pp_adapt.csv"
EDGE_TRACE = EDGE_DATA / "edge_dyn_pp_trace.csv"

INPUTS = [T4_ADAPT, T4_TRACE, T4_QUALITY, T4_14B, EDGE_PERF, EDGE_NODES, EDGE_ADAPT, EDGE_TRACE]

# --------------------------------------------------------------------------- #
# Presentation constants
# --------------------------------------------------------------------------- #
MODELS = ["llama3.2-3b", "qwen3-8b", "qwen3-14b"]
ARMS = ["f32", "dynamic", "q80"]
NETS = ["wired", "hybrid_wifi"]

MODEL_LABEL = {
    "llama3.2-3b": "Llama 3.2 3B",
    "qwen3-8b": "Qwen3 8B",
    "qwen3-14b": "Qwen3 14B",
}
MODEL_SHORT = {"llama3.2-3b": "3B", "qwen3-8b": "8B", "qwen3-14b": "14B"}

ARM_COLOR = {"f32": "#1f77b4", "dynamic": "#d62728", "q80": "#2ca02c"}
ARM_HATCH = {"f32": "", "dynamic": "//", "q80": ".."}
ARM_LABEL = {"f32": "F32", "dynamic": "Dynamic (adaptive)", "q80": "Q80 (static)"}
ARM_LABEL_SHORT = {"f32": "F32", "dynamic": "Dynamic", "q80": "Q80"}

NET_LABEL = {"wired": "All-Wired", "hybrid_wifi": "Hybrid Wi-Fi"}
PHASE_B_COLOR = "#f4b6b6"
GRID_KW = dict(color="#9a9a9a", alpha=0.25, linewidth=0.6)


def apply_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": "#9a9a9a",
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "axes.unicode_minus": True,
        }
    )


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(row, key, default=float("nan")):
    raw = row.get(key, "")
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def med(values):
    clean = [v for v in values if v == v]  # drop NaN
    return statistics.median(clean) if clean else float("nan")


def mean(values):
    clean = [v for v in values if v == v]
    return sum(clean) / len(clean) if clean else float("nan")


def fmt(value):
    """Compact text for the summary CSVs (blank for NaN)."""
    if value is None or value != value:
        return ""
    if isinstance(value, int):
        return str(value)
    if value == 0:
        return "0"
    if abs(value - round(value)) < 1e-9 and abs(value) >= 1.0:
        return str(int(round(value)))
    if abs(value) < 0.01:
        return "%.6e" % value
    if abs(value) < 1.0:
        return "%.6f" % value
    return "%.4f" % value


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow([fmt(v) if not isinstance(v, str) else v for v in row])
    return len(rows)


def group_by(rows, fields):
    buckets = OrderedDict()
    for row in rows:
        key = tuple(row[f] for f in fields)
        buckets.setdefault(key, []).append(row)
    return buckets


def sort_key(key):
    """Stable model -> arm -> net ordering for the summary tables."""
    parts = []
    for value in key:
        if value in MODELS:
            parts.append(MODELS.index(value))
        elif value in ARMS:
            parts.append(ARMS.index(value))
        elif value in NETS:
            parts.append(NETS.index(value))
        else:
            parts.append(0)
    return tuple(parts)


# --------------------------------------------------------------------------- #
# Y-axis helper that keeps outliers from crushing the interesting range
# --------------------------------------------------------------------------- #
def set_ylim_with_clip(ax, series_values, low_pad=0.88, high_pad=1.10, pct=98.0):
    """Set a readable y-range; return (top, true_max) if outliers were cut."""
    stacked = np.concatenate([np.asarray(v, dtype=float) for v in series_values if len(v)])
    stacked = stacked[np.isfinite(stacked)]
    lo, hi = float(np.min(stacked)), float(np.max(stacked))
    cut = float(np.percentile(stacked, pct)) * 1.30
    if hi > cut:
        ax.set_ylim(lo * low_pad, cut)
        return (cut, hi)
    ax.set_ylim(lo * low_pad, hi * high_pad)
    return None


def mark_clipped(ax, xs, ys, top, color, label, ha="left", xytext=(7, -9)):
    """Flag off-scale peaks with a marker plus a callout placed inside the axes."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    off = ys > top
    if not np.any(off):
        return
    ax.plot(xs[off], np.full(off.sum(), top * 0.985), linestyle="none", marker="^",
            markersize=4.5, color=color, markeredgecolor="white", markeredgewidth=0.5,
            zorder=6, clip_on=False)
    idx = int(np.argmax(ys))
    ax.annotate(
        "%s peak %.0f ms\n(off-scale)" % (label, ys[idx]),
        xy=(xs[idx], top * 0.985),
        xytext=xytext,
        textcoords="offset points",
        ha=ha,
        va="top",
        fontsize=6.5,
        color=color,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9),
        zorder=7,
    )


# --------------------------------------------------------------------------- #
# Summary builders
# --------------------------------------------------------------------------- #
ADAPT_METRICS = [
    "ttft_prefill_ms",
    "tpot_ms",
    "tpot_phase_a_ms",
    "tpot_phase_b_ms",
    "tpot_phase_c_ms",
    "p95_itl_ms",
    "wire_bytes_per_tok",
    "decode_wire_bytes_per_tok",
    "f32_sends",
    "q80_sends",
    "down_switches",
    "up_switches",
]


def build_t4_adapt_summary(rows):
    header = ["model", "arm", "n_repeats"]
    for metric in ADAPT_METRICS:
        header += [metric + "_median", metric + "_mean"]
    header += [
        "q80_share_pct_median",
        "q80_share_pct_mean",
        "first_switch_pos_median",
        "switch_back_pos_median",
        "phase_b_speedup_pct_vs_f32",
    ]

    buckets = group_by(rows, ["model", "arm"])
    stats = {}
    for key, group in buckets.items():
        entry = {"n_repeats": len(group)}
        for metric in ADAPT_METRICS:
            vals = [num(r, metric) for r in group]
            entry[metric + "_median"] = med(vals)
            entry[metric + "_mean"] = mean(vals)
        share = [num(r, "q80_share_pct") for r in group]
        entry["q80_share_pct_median"] = med(share)
        entry["q80_share_pct_mean"] = mean(share)
        entry["first_switch_pos_median"] = med([num(r, "first_switch_pos") for r in group])
        entry["switch_back_pos_median"] = med([num(r, "switch_back_pos") for r in group])
        stats[key] = entry

    out = []
    for key in sorted(stats, key=sort_key):
        model, arm = key
        entry = stats[key]
        ref = stats.get((model, "f32"), {}).get("tpot_phase_b_ms_median", float("nan"))
        cur = entry["tpot_phase_b_ms_median"]
        speedup = (ref - cur) / ref * 100.0 if ref and ref == ref and cur == cur else float("nan")
        row = [model, arm, entry["n_repeats"]]
        for metric in ADAPT_METRICS:
            row += [entry[metric + "_median"], entry[metric + "_mean"]]
        row += [
            entry["q80_share_pct_median"],
            entry["q80_share_pct_mean"],
            entry["first_switch_pos_median"],
            entry["switch_back_pos_median"],
            speedup,
        ]
        out.append(row)
        entry["phase_b_speedup_pct_vs_f32"] = speedup
    return header, out, stats


QUALITY_FIELDS = [
    "model",
    "arm",
    "seq_len",
    "tokens_eval",
    "mean_nll",
    "eval_ppl",
    "ppl_rel_pct_vs_f32",
    "logits_mse",
    "logits_cosine",
    "kl_div_vs_f32",
    "top1_match_rate",
    "greedy_exact",
    "f32_sends",
    "q80_sends",
    "down_switches",
    "wire_bytes_total",
]


def build_t4_quality_summary(rows):
    numeric = set(QUALITY_FIELDS) - {"model", "arm"}
    out = []
    for row in sorted(rows, key=lambda r: (MODELS.index(r["model"]), ARMS.index(r["arm"]))):
        out.append([num(row, f) if f in numeric else row[f] for f in QUALITY_FIELDS])
    return list(QUALITY_FIELDS), out


PERF_14B_METRICS = [
    "ttft_prefill_ms",
    "tpot_ms",
    "p95_itl_ms",
    "wire_bytes_per_tok",
    "send_wire_bytes_total",
]


def build_t4_14b_summary(rows):
    header = ["model", "arm", "n_repeats"]
    for metric in PERF_14B_METRICS:
        header += [metric + "_median", metric + "_mean"]
    header += ["compression_vs_f32"]

    buckets = group_by(rows, ["model", "arm"])
    stats = {}
    for key, group in buckets.items():
        entry = {"n_repeats": len(group)}
        for metric in PERF_14B_METRICS:
            vals = [num(r, metric) for r in group]
            entry[metric + "_median"] = med(vals)
            entry[metric + "_mean"] = mean(vals)
        stats[key] = entry

    out = []
    for key in sorted(stats, key=sort_key):
        model, arm = key
        entry = stats[key]
        ref = stats.get((model, "f32"), {}).get("send_wire_bytes_total_median", float("nan"))
        cur = entry["send_wire_bytes_total_median"]
        compression = ref / cur if ref and ref == ref and cur and cur == cur else float("nan")
        row = [model, arm, entry["n_repeats"]]
        for metric in PERF_14B_METRICS:
            row += [entry[metric + "_median"], entry[metric + "_mean"]]
        row.append(compression)
        out.append(row)
        entry["compression_vs_f32"] = compression
    return header, out, stats


EDGE_PERF_METRICS = [
    "ttft_prefill_ms",
    "tpot_median_ms",
    "p95_itl_ms",
    "send_wire_bytes_total",
    "f32_sends_total",
    "q80_sends_total",
    "down_switches_total",
    "ewma_mbps_last",
    "rtt_us_mean",
    "greedy_text_match",
]


def build_edge_perf_summary(rows):
    header = ["model", "net", "arm", "n_repeats"] + EDGE_PERF_METRICS
    header += ["greedy_text_match_all", "q80_send_share_pct"]
    header += [
        "ttft_reduction_pct_vs_f32",
        "tpot_reduction_pct_vs_f32",
        "wire_reduction_pct_vs_f32",
    ]

    buckets = group_by(rows, ["model", "net", "arm"])
    stats = {}
    for key, group in buckets.items():
        entry = {"n_repeats": len(group)}
        for metric in EDGE_PERF_METRICS:
            entry[metric] = med([num(r, metric) for r in group])
        matches = [num(r, "greedy_text_match") for r in group]
        entry["greedy_text_match_all"] = int(all(m == 1 for m in matches)) if matches else float("nan")
        f32_sends = entry["f32_sends_total"]
        q80_sends = entry["q80_sends_total"]
        total = f32_sends + q80_sends
        entry["q80_send_share_pct"] = 100.0 * q80_sends / total if total else float("nan")
        stats[key] = entry

    out = []
    for key in sorted(stats, key=sort_key):
        model, net, arm = key
        entry = stats[key]
        row = [model, net, arm, entry["n_repeats"]] + [entry[m] for m in EDGE_PERF_METRICS]
        row += [entry["greedy_text_match_all"], entry["q80_send_share_pct"]]
        ref = stats.get((model, net, "f32"), {})
        for metric, out_field in (
            ("ttft_prefill_ms", "ttft_reduction_pct_vs_f32"),
            ("tpot_median_ms", "tpot_reduction_pct_vs_f32"),
            ("send_wire_bytes_total", "wire_reduction_pct_vs_f32"),
        ):
            base = ref.get(metric, float("nan"))
            cur = entry[metric]
            row.append((base - cur) / base * 100.0 if base == base and cur == cur and base else float("nan"))
        out.append(row)
        entry.update(
            {
                "ttft_reduction_pct_vs_f32": row[-3],
                "tpot_reduction_pct_vs_f32": row[-2],
                "wire_reduction_pct_vs_f32": row[-1],
            }
        )
    return header, out, stats


EDGE_ADAPT_METRICS = [
    "tpot_a_ms",
    "tpot_b_ms",
    "tpot_c_ms",
    "tpot_ratio_b_over_a",
    "tpot_recovery_c_over_a",
    "f32_sends",
    "q80_sends",
    "down_switches",
    "up_switches",
    "first_down_pos",
    "greedy_text_match",
]


def build_edge_adapt_summary(rows):
    header = ["model", "arm", "n_repeats"] + EDGE_ADAPT_METRICS + ["greedy_text_match_all"]
    buckets = group_by(rows, ["model", "arm"])
    out = []
    for key in sorted(buckets, key=sort_key):
        group = buckets[key]
        row = [key[0], key[1], len(group)]
        row += [med([num(r, m) for r in group]) for m in EDGE_ADAPT_METRICS]
        matches = [num(r, "greedy_text_match") for r in group]
        row.append(int(all(m == 1 for m in matches)) if matches else float("nan"))
        out.append(row)
    return header, out


# --------------------------------------------------------------------------- #
# Figure helpers
# --------------------------------------------------------------------------- #
def style_axes(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, **GRID_KW)
    ax.set_axisbelow(True)


def bar_labels(ax, bars, texts, fontsize=7, weight="normal", offset=3, color="#1a1a1a"):
    """Value labels above bars; returns the annotations for later collision fixing."""
    made = []
    for bar, text in zip(bars, texts):
        if text is None or text == "":
            continue
        height = bar.get_height()
        below = height < 0
        made.append(
            ax.annotate(
                text,
                xy=(bar.get_x() + bar.get_width() / 2.0, height),
                xytext=(0, -offset if below else offset),
                textcoords="offset points",
                ha="center",
                va="top" if below else "bottom",
                fontsize=fontsize,
                fontweight=weight,
                color=color,
                clip_on=False,
            )
        )
    return made


def stagger_above(fig, annotations, gap_px=8.0, max_iter=24):
    """Lift each of `annotations` until it clears every other label it overlaps.

    Only the labels passed in are moved, so the pass cannot oscillate. A fixed
    lift is not enough because the Dynamic and Q80 bars have different heights:
    the same offset clears the labels in one model group but not another. This
    raises each label by exactly the pixels needed, re-measuring after each step.
    """
    moving = [a for a in annotations if a is not None and a.get_text().strip()]
    if not moving:
        return 0
    moving_ids = {id(a) for a in moving}

    px_to_pt = 72.0 / float(fig.dpi)
    moved = 0
    for _ in range(max_iter):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        obstacles = []
        for ax in fig.axes:
            for t in ax.texts:
                if not t.get_text().strip() or id(t) in moving_ids:
                    continue
                try:
                    obstacles.append((t, t.get_window_extent(renderer=renderer)))
                except Exception:
                    continue
        dirty = False
        for ann in moving:
            try:
                ba = ann.get_window_extent(renderer=renderer)
            except Exception:
                continue
            need = 0.0
            for _, bo in obstacles:
                if ba.x1 + gap_px <= bo.x0 or bo.x1 + gap_px <= ba.x0:
                    continue  # no horizontal overlap
                if ba.y1 + gap_px <= bo.y0 or bo.y1 + gap_px <= ba.y0:
                    continue  # already vertically clear
                need = max(need, (bo.y1 + gap_px) - ba.y0)
            if need > 0:
                x, y = ann.get_position()
                ann.set_position((x, y + need * px_to_pt))
                moved += 1
                dirty = True
        if not dirty:
            break
    return moved


def resolve_label_overlaps(fig, annotations, pad_px=4.0, max_iter=14):
    """Nudge labels apart until no two bounding boxes intersect.

    Grouped-bar callouts sit above neighbouring bars, so a wide label can reach
    into its neighbour even when the bars themselves are separated. Rather than
    hand-tuning offsets per panel, this lifts the right-hand label of any
    colliding pair by exactly the number of pixels needed, then re-measures.
    Labels stay anchored to their own bar's x-centre, so the association between
    a label and its bar is never ambiguous.
    """
    anns = [a for a in annotations if a is not None and a.get_text().strip()]
    if not anns:
        return 0

    def boxes():
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        out = []
        for ann in anns:
            try:
                out.append((ann, ann.get_window_extent(renderer=renderer)))
            except Exception:
                continue
        return out

    px_to_pt = 72.0 / float(fig.dpi)
    moved = 0
    for _ in range(max_iter):
        pairs = sorted(boxes(), key=lambda p: (p[1].x0 + p[1].x1) / 2.0)
        dirty = False
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                a, ba = pairs[i]
                b, bb = pairs[j]
                if ba.x1 + pad_px <= bb.x0 or bb.x1 + pad_px <= ba.x0:
                    continue
                if ba.y1 + pad_px <= bb.y0 or bb.y1 + pad_px <= ba.y0:
                    continue
                need = max((ba.y1 + pad_px) - bb.y0, pad_px)
                dx, dy = b.get_position()
                b.set_position((dx, dy + need * px_to_pt))
                moved += 1
                dirty = True
        if not dirty:
            break
    return moved


def phase_windows(trace_rows, model, repeat="1"):
    """Per-phase decode-position windows for one model/repeat."""
    windows = {}
    for row in trace_rows:
        if row["model"] != model or row["repeat"] != str(repeat):
            continue
        pos = int(row["pos"])
        windows.setdefault(row["phase"], []).append(pos)
    return {k: (min(v), max(v)) for k, v in windows.items()}


def trace_series(trace_rows, model, arm, repeat="1", y_field="wall_ms"):
    pts = [(int(r["pos"]), float(r[y_field])) for r in trace_rows
           if r["model"] == model and r["arm"] == arm and r["repeat"] == str(repeat)]
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts]


# --------------------------------------------------------------------------- #
# Figure 1: T4 bandwidth-adaptation timeline
# --------------------------------------------------------------------------- #
def fig1_t4_timeline(trace_rows, adapt_stats, path):
    fig, axes = plt.subplots(3, 1, figsize=(10.0, 9.6), sharex=True)
    fig.subplots_adjust(top=0.885, hspace=0.22)

    for ax, model in zip(axes, MODELS):
        windows = phase_windows(trace_rows, model)
        b_lo, b_hi = windows["B"]
        ax.axvspan(b_lo - 0.5, b_hi + 0.5, color=PHASE_B_COLOR, alpha=0.45, linewidth=0, zorder=0)

        plotted = []
        for arm in ["f32", "dynamic", "q80"]:
            xs, ys = trace_series(trace_rows, model, arm)
            ax.plot(xs, ys, color=ARM_COLOR[arm], linewidth=1.25,
                    linestyle="-" if arm != "q80" else (0, (5, 2)),
                    label=ARM_LABEL[arm], zorder=4 if arm == "dynamic" else 3,
                    solid_capstyle="round")
            plotted.append(ys)

        ax.set_title(MODEL_LABEL[model], loc="left", pad=6)
        ax.set_ylabel("Per-token latency (ms)")
        style_axes(ax)
        set_ylim_with_clip(ax, plotted, low_pad=0.80, high_pad=1.16, pct=99.0)

        # Phase band captions along the bottom of each panel.
        y_cap = 0.035
        for phase, text in (
            ("A", "Phase A  \u00b7  5000 Mbps"),
            ("B", "Phase B  \u00b7  15 Mbps"),
            ("C", "Phase C  \u00b7  5000 Mbps"),
        ):
            lo, hi = windows[phase]
            ax.text((lo + hi) / 2.0, y_cap, text,
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7.5,
                    color="#4d4d4d" if phase != "B" else "#a83232",
                    fontweight="bold" if phase == "B" else "normal",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                              edgecolor="none", alpha=0.75),
                    zorder=6)

        # Exact recorded switch positions from the adapt CSV, marked both as a
        # guide line and as a marker sitting on the Dynamic curve itself.
        entry = adapt_stats.get((model, "dynamic"), {})
        tx_in = entry.get("first_switch_pos_median", float("nan"))
        tx_out = entry.get("switch_back_pos_median", float("nan"))
        dyn_x, dyn_y = trace_series(trace_rows, model, "dynamic")
        for tx, marker, color in ((tx_in, "v", "#8c2d04"), (tx_out, "^", "#3b6ea5")):
            if tx != tx:
                continue
            ax.axvline(tx, color="#333333", linestyle=(0, (4, 2)), linewidth=0.9,
                       alpha=0.85, zorder=5)
            if tx in dyn_x:
                ax.plot([tx], [dyn_y[dyn_x.index(tx)]], marker=marker, markersize=7,
                        color=color, markeredgecolor="white", markeredgewidth=0.7,
                        zorder=8, clip_on=False)
        if tx_in == tx_in:
            ax.text(tx_in + 0.8, 0.965, "F32 \u2192 Q80  (pos %d)" % tx_in,
                    transform=ax.get_xaxis_transform(),
                    ha="left", va="top", fontsize=7, color="#8c2d04",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor="none", alpha=0.9), zorder=7)
        if tx_out == tx_out:
            ax.text(tx_out - 0.8, 0.965, "Q80 \u2192 F32  (pos %d)" % tx_out,
                    transform=ax.get_xaxis_transform(),
                    ha="right", va="top", fontsize=7, color="#3b6ea5",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor="none", alpha=0.9), zorder=7)

    axes[-1].set_xlabel("Decode position (token index)")
    axes[-1].set_xlim(125, 224)

    handles = [
        Line2D([], [], color=ARM_COLOR["f32"], linewidth=1.6, label=ARM_LABEL["f32"]),
        Line2D([], [], color=ARM_COLOR["q80"], linewidth=1.6, linestyle=(0, (5, 2)),
               label=ARM_LABEL["q80"]),
        Line2D([], [], color=ARM_COLOR["dynamic"], linewidth=1.6, label=ARM_LABEL["dynamic"]),
        Patch(facecolor=PHASE_B_COLOR, alpha=0.6, label="Phase B window (15 Mbps)"),
        Line2D([], [], color="#333333", linewidth=0.9, linestyle=(0, (4, 2)),
               label="Recorded wire switch"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.935),
               columnspacing=1.4, handlelength=2.0)
    fig.suptitle("T4: bandwidth-adaptive PP activation quantization under a 5000 \u2192 15 \u2192 5000 Mbps link",
                 fontsize=11, fontweight="bold", y=0.985)
    fig.savefig(path, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 2: Phase B TPOT and decode wire per token
# --------------------------------------------------------------------------- #
def fig2_phase_b(adapt_stats, path):
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.4, 5.2),
                                     gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(top=0.80, wspace=0.24, bottom=0.235)

    groups = np.arange(len(MODELS), dtype=float)
    width = 0.26
    # Intra-group pitch is deliberately wider than the bar width: the two-line
    # callouts above the Dynamic and Q80 bars are wider than the bars are apart
    # at 300 dpi, so the bars need this clearance for the labels to sit side by
    # side on one row instead of being staggered.
    offsets = {"f32": -0.46, "dynamic": 0.0, "q80": 0.46}

    # ---- Left: Phase B TPOT -------------------------------------------------
    left_labels = {}
    for arm in ARMS:
        vals = [adapt_stats[(m, arm)]["tpot_phase_b_ms_median"] for m in MODELS]
        bars = ax_l.bar(groups + offsets[arm], vals, width=width,
                        color=ARM_COLOR[arm], edgecolor="white", linewidth=0.6,
                        label=ARM_LABEL[arm], zorder=3)
        ref = [adapt_stats[(m, "f32")]["tpot_phase_b_ms_median"] for m in MODELS]
        if arm == "f32":
            left_labels[arm] = bar_labels(ax_l, bars, ["%.1f ms" % v for v in vals],
                                          fontsize=7.5)
        else:
            # Compact two-line form keeps the Dynamic and Q80 callouts narrow.
            texts = ["\u2212%.1f%%\n(%.1f ms)" % ((r - v) / r * 100.0, v)
                     for r, v in zip(ref, vals)]
            left_labels[arm] = bar_labels(ax_l, bars, texts, fontsize=7.5, weight="bold")

    ax_l.set_xticks(groups)
    ax_l.set_xticklabels([MODEL_LABEL[m] for m in MODELS], fontsize=8.5)
    ax_l.set_xlim(-0.72, len(MODELS) - 1 + 0.72)
    ax_l.set_ylabel("Phase B decode TPOT (ms)")
    ax_l.set_title("(a) Throttled-window decode TPOT (15 Mbps)", loc="left")
    ax_l.set_ylim(0, max(adapt_stats[(m, "f32")]["tpot_phase_b_ms_median"] for m in MODELS) * 1.46)
    style_axes(ax_l)
    ax_l.legend(loc="upper left", ncol=1, handlelength=1.6)
    ax_l.text(0.0, -0.175, "Callouts on Dynamic / Q80: TPOT reduction vs F32 and absolute ms.",
              transform=ax_l.transAxes, ha="left", va="top", fontsize=7, color="#4d4d4d")

    # ---- Right: decode wire per token --------------------------------------
    right_labels = []
    for arm in ARMS:
        vals = [adapt_stats[(m, arm)]["decode_wire_bytes_per_tok_median"] / 1000.0 for m in MODELS]
        bars = ax_r.bar(groups + offsets[arm], vals, width=width,
                        color=ARM_COLOR[arm], edgecolor="white", linewidth=0.6,
                        label=ARM_LABEL_SHORT[arm], zorder=3)
        ref = [adapt_stats[(m, "f32")]["decode_wire_bytes_per_tok_median"] / 1000.0 for m in MODELS]
        if arm == "f32":
            right_labels += bar_labels(ax_r, bars, ["%.1f KB" % v for v in vals], fontsize=7.5)
        elif arm == "dynamic":
            # Single short line at a smaller size so the label stays inside the
            # red bar's own horizontal footprint.
            texts = ["\u2212%.1f%%" % ((r - v) / r * 100.0) for r, v in zip(ref, vals)]
            right_labels += bar_labels(ax_r, bars, texts, fontsize=7, weight="bold")
        else:
            right_labels += bar_labels(ax_r, bars, ["3.765\u00d7"] * len(vals), fontsize=8,
                                       weight="bold", color="#1d6b1d")

    ax_r.set_xticks(groups)
    ax_r.set_xticklabels([MODEL_LABEL[m] for m in MODELS], fontsize=8.5)
    ax_r.set_xlim(-0.72, len(MODELS) - 1 + 0.72)
    ax_r.set_ylabel("Decode wire bytes per token (KB/tok)")
    ax_r.set_title("(b) Per-token decode wire cost", loc="left")
    ax_r.set_ylim(0, max(adapt_stats[(m, "f32")]["decode_wire_bytes_per_tok_median"] for m in MODELS) / 1000.0 * 1.30)
    style_axes(ax_r)
    ax_r.text(0.0, -0.175,
              "Dynamic = phase-weighted average over A/B/C;  3.765\u00d7 = static Q80 compression.",
              transform=ax_r.transAxes, ha="left", va="top", fontsize=7, color="#4d4d4d")
    resolve_label_overlaps(fig, right_labels)

    fig.suptitle("T4: Dynamic PP activation quantization trades wire for latency only while the link is throttled",
                 fontsize=11, fontweight="bold", y=0.965)
    fig.savefig(path, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 3: edge wired vs hybrid Wi-Fi
# --------------------------------------------------------------------------- #
def fig3_edge_wired_vs_wifi(edge_stats, path):
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8))
    fig.subplots_adjust(top=0.83, hspace=0.46, wspace=0.26, bottom=0.10)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    block_starts = {"wired": 0.0, "hybrid_wifi": 4.0}
    offsets = {"f32": -0.27, "dynamic": 0.0, "q80": 0.27}
    width = 0.25

    def positions(net):
        base = block_starts[net]
        return np.array([base + i for i in range(len(MODELS))], dtype=float)

    def panel(ax, field, scale, ylabel, title, fmt_val, pct_field=None, pct_suffix=""):
        for net in NETS:
            xg = positions(net)
            for arm in ARMS:
                vals = [edge_stats.get((m, net, arm), {}).get(field, float("nan")) * scale for m in MODELS]
                bars = ax.bar(xg + offsets[arm], vals, width=width,
                              color=ARM_COLOR[arm], edgecolor="white", linewidth=0.6,
                              zorder=3)
                if arm == "dynamic":
                    texts = []
                    for m, v in zip(MODELS, vals):
                        extra = ""
                        if pct_field:
                            pct = edge_stats.get((m, net, arm), {}).get(pct_field, float("nan"))
                            if pct == pct:
                                extra = "\n%.0f%% Q80" % pct
                        texts.append(fmt_val % v + extra)
                    bar_labels(ax, bars, texts, fontsize=6.6, weight="bold")
        ax.set_xticks(list(np.arange(len(MODELS))) + list(np.arange(len(MODELS)) + 4))
        ax.set_xticklabels([MODEL_SHORT[m] for m in MODELS] * 2, fontsize=8.5)
        ax.axvline(3.0, color="#b0b0b0", linewidth=0.8, zorder=1)
        for net, xc in (("wired", 1.0), ("hybrid_wifi", 5.0)):
            ax.text(xc, -0.155, NET_LABEL[net], transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=9, fontweight="bold", color="#333333")
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        style_axes(ax)
        ymax = max(
            edge_stats.get((m, net, arm), {}).get(field, float("nan")) * scale
            for m in MODELS for net in NETS for arm in ARMS
        )
        ax.set_ylim(0, ymax * 1.36)

    panel(ax_a, "ttft_prefill_ms", 1e-3, "TTFT prefill (s)",
          "(a) Time to first token (prefill)", "%.1f s")
    panel(ax_b, "tpot_median_ms", 1.0, "TPOT median (ms)",
          "(b) Median inter-token latency", "%.0f ms")
    panel(ax_c, "send_wire_bytes_total", 1e-6, "Total sent wire bytes (MB)",
          "(c) Total prefill+decode wire volume", "%.1f MB", pct_field="q80_send_share_pct")

    # ---- (d) share of Dynamic sends completed in Q80 -----------------------
    xg = np.arange(len(MODELS), dtype=float)
    w = 0.32
    for i, (net, face, hatch) in enumerate(
        (("wired", "#4d4d4d", ""), ("hybrid_wifi", "#b3b3b3", "//"))
    ):
        vals = [edge_stats.get((m, net, "dynamic"), {}).get("q80_send_share_pct", float("nan")) for m in MODELS]
        bars = ax_d.bar(xg + (i - 0.5) * w, vals, width=w, color=face, hatch=hatch,
                        edgecolor="#333333" if hatch else "white", linewidth=0.7,
                        zorder=3, label=NET_LABEL[net])
        bar_labels(ax_d, bars, ["%.0f%%" % v for v in vals], fontsize=7.5, weight="bold")
    ax_d.set_xticks(xg)
    ax_d.set_xticklabels([MODEL_LABEL[m] for m in MODELS], fontsize=8.5)
    ax_d.set_ylabel("Share of Dynamic sends in Q80 (%)")
    ax_d.set_title("(d) Where the adaptive policy lands", loc="left")
    ax_d.set_ylim(0, 118)
    style_axes(ax_d)
    ax_d.legend(loc="upper left", handlelength=1.6)

    handles = [Patch(facecolor=ARM_COLOR[a], label=ARM_LABEL[a]) for a in ARMS]
    fig.suptitle("5-node heterogeneous edge: All-Wired vs Hybrid Wi-Fi (F32 vs Dynamic vs Q80)",
                 fontsize=11, fontweight="bold", y=0.985)
    fig.text(0.5, 0.952, "Bars are medians over 2 repeats per cell; labels on Dynamic bars give the "
                         "Q80 share of its sends in panel (c).",
             ha="center", va="top", fontsize=7.5, color="#4d4d4d")
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.922),
               handlelength=1.6, columnspacing=1.6)
    fig.savefig(path, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 4: edge bandwidth drop adaptation
# --------------------------------------------------------------------------- #
def fig4_edge_bandwidth_drop(trace_rows, edge_adapt_stats, path):
    fig = plt.figure(figsize=(13.0, 7.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], hspace=0.42, wspace=0.22)
    ax_top = fig.add_subplot(grid[0, 0])
    ax_bot = fig.add_subplot(grid[1, 0])
    ax_ratio = fig.add_subplot(grid[:, 1])
    fig.subplots_adjust(top=0.845, left=0.075, right=0.985, bottom=0.11)

    edge_models = ["llama3.2-3b", "qwen3-8b"]

    for ax, model, panel_tag in ((ax_top, edge_models[0], "(a)"), (ax_bot, edge_models[1], "(b)")):
        windows = phase_windows(trace_rows, model)
        b_lo, b_hi = windows["B"]
        ax.axvspan(b_lo - 0.5, b_hi + 0.5, color=PHASE_B_COLOR, alpha=0.45, linewidth=0, zorder=0)

        series = []
        for arm in ["f32", "dynamic", "q80"]:
            xs, ys = trace_series(trace_rows, model, arm)
            ax.plot(xs, ys, color=ARM_COLOR[arm], linewidth=1.3,
                    linestyle="-" if arm != "q80" else (0, (5, 2)),
                    label=ARM_LABEL["f32"] if arm == "f32" else ARM_LABEL[arm],
                    zorder=4 if arm == "dynamic" else 3, solid_capstyle="round")
            series.append(ys)

        clip = set_ylim_with_clip(ax, series, low_pad=0.80, high_pad=1.14, pct=96.0)
        if clip:
            top, _ = clip
            xs, ys = trace_series(trace_rows, model, "q80")
            # Callout sits inside the axes, to the right of the spike, so it never
            # collides with the y-axis tick labels.
            mark_clipped(ax, xs, ys, top, ARM_COLOR["q80"], "Q80",
                         ha="left", xytext=(9, -6))

        entry = edge_adapt_stats.get((model, "dynamic"), {})
        first_down = entry.get("first_down_pos", float("nan"))
        back = windows["C"][0]
        if first_down == first_down:
            ax.text(first_down + 0.7, 0.945, "pos %d \u2192 Q80" % first_down,
                    transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=7,
                    color="#8c2d04",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor="none", alpha=0.92), zorder=7)
        ax.text(back + 0.7, 0.945, "pos %d \u2192 F32" % back,
                transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=7,
                color="#3b6ea5",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none", alpha=0.92), zorder=7)

        ax.text((windows["A"][0] + windows["A"][1]) / 2.0, 0.035,
                "Phase A \u00b7 1000 Mbps", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7.5, color="#4d4d4d",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75))
        ax.text((b_lo + b_hi) / 2.0, 0.035, "Phase B \u00b7 15 Mbps",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5,
                color="#a83232", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75))
        ax.text((windows["C"][0] + windows["C"][1]) / 2.0, 0.035,
                "Phase C \u00b7 1000 Mbps", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7.5, color="#4d4d4d",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75))

        ax.set_title("%s %s, wired, 1000 \u2192 15 \u2192 1000 Mbps" % (panel_tag, MODEL_LABEL[model]), loc="left")
        ax.set_ylabel("Per-token latency (ms)")
        ax.set_xlabel("Decode position (token index)")
        style_axes(ax)

    ax_top.legend(loc="lower center", ncol=3, fontsize=7.5, handlelength=1.8,
                  bbox_to_anchor=(0.5, 1.02), columnspacing=1.6)

    # ---- Phase B / Phase A slowdown ratio ---------------------------------
    xg = np.arange(len(edge_models), dtype=float)
    width = 0.26
    offsets = {"f32": -width, "dynamic": 0.0, "q80": width}
    for arm in ARMS:
        vals = [edge_adapt_stats.get((m, arm), {}).get("tpot_ratio_b_over_a", float("nan"))
                for m in edge_models]
        bars = ax_ratio.bar(xg + offsets[arm], vals, width=width, color=ARM_COLOR[arm],
                            edgecolor="white", linewidth=0.6, label=ARM_LABEL_SHORT[arm], zorder=3)
        ref = [edge_adapt_stats.get((m, "f32"), {}).get("tpot_ratio_b_over_a", float("nan"))
               for m in edge_models]
        if arm == "f32":
            texts = ["%.2f\u00d7" % v for v in vals]
        else:
            texts = ["%.2f\u00d7\n(\u2212%.0f%%)" % (v, (r - v) / (r - 1.0) * 100.0)
                     for r, v in zip(ref, vals)]
        bar_labels(ax_ratio, bars, texts, fontsize=7.5, weight="bold" if arm != "f32" else "normal")

    ax_ratio.axhline(1.0, color="#666666", linestyle=(0, (3, 2)), linewidth=0.9, zorder=2)
    ax_ratio.text(-0.38, 1.02, "no slowdown", fontsize=7, color="#666666",
                  ha="left", va="bottom")
    ax_ratio.set_xticks(xg)
    ax_ratio.set_xticklabels([MODEL_LABEL[m] for m in edge_models], fontsize=8.5)
    ax_ratio.set_ylabel("Phase B / Phase A TPOT ratio")
    ax_ratio.set_title("(c) Throttled-window slowdown", loc="left")
    ax_ratio.set_ylim(0, 1.75)
    style_axes(ax_ratio)
    ax_ratio.legend(loc="upper left", handlelength=1.6)

    fig.suptitle("Edge: adaptive quantization absorbs a 1000 \u2192 15 \u2192 1000 Mbps bandwidth drop",
                 fontsize=11, fontweight="bold", y=0.965)
    fig.text(0.5, 0.90, "Per-token traces are repeat 1; ratios are medians over 2 repeats.",
             ha="center", fontsize=7.5, color="#4d4d4d")
    fig.savefig(path, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 5: quality preservation on 4x T4
# --------------------------------------------------------------------------- #
def fig5_quality(quality_rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8),
                             gridspec_kw={"width_ratios": [1.0, 1.25, 1.0]})
    fig.subplots_adjust(top=0.80, wspace=0.28, bottom=0.235)
    ax_ppl, ax_kl, ax_top1 = axes

    q = {(r["model"], r["arm"]): r for r in quality_rows}
    xg = np.arange(len(MODELS), dtype=float)

    # ---- (a) relative PPL change ------------------------------------------
    width = 0.32
    for i, arm in enumerate(["dynamic", "q80"]):
        vals = [num(q[(m, arm)], "ppl_rel_pct_vs_f32") for m in MODELS]
        bars = ax_ppl.bar(xg + (i - 0.5) * width, vals, width=width, color=ARM_COLOR[arm],
                          edgecolor="white", linewidth=0.6, label=ARM_LABEL_SHORT[arm], zorder=3)
        texts = [("%+.3f%%" % v) if abs(v) < 0.01 else ("%+.2f%%" % v) for v in vals]
        bar_labels(ax_ppl, bars, texts, fontsize=7.2, weight="bold")
    ax_ppl.axhline(1.0, color="#666666", linestyle=(0, (3, 2)), linewidth=0.9, zorder=2)
    ax_ppl.text(-0.48, 1.045, "1% tolerance", fontsize=7, color="#666666", ha="left", va="bottom")
    ax_ppl.axhline(0.0, color="#333333", linewidth=0.8, zorder=2)
    ax_ppl.set_xticks(xg)
    ax_ppl.set_xticklabels([MODEL_LABEL[m] for m in MODELS], fontsize=8.5)
    ax_ppl.set_ylabel("Relative PPL change vs F32 (%)")
    ax_ppl.set_title("(a) Perplexity drift", loc="left")
    ax_ppl.set_ylim(-0.18, 1.35)
    style_axes(ax_ppl)
    ax_ppl.legend(loc="upper left", handlelength=1.4, ncol=2, fontsize=7.5)

    # ---- (b) KL divergence and 1 - cosine ---------------------------------
    offs = [-0.33, -0.11, 0.11, 0.33]
    specs = [
        ("dynamic", "kl_div_vs_f32", "", "KL div"),
        ("q80", "kl_div_vs_f32", "", "KL div"),
        ("dynamic", "cosine_gap", "//", "1 \u2212 cos"),
        ("q80", "cosine_gap", "//", "1 \u2212 cos"),
    ]
    for off, (arm, field, hatch, _kind) in zip(offs, specs):
        vals = []
        for m in MODELS:
            row = q[(m, arm)]
            vals.append(num(row, field) if field != "cosine_gap"
                        else 1.0 - num(row, "logits_cosine"))
        bars = ax_kl.bar(xg + off, vals, width=0.20, color=ARM_COLOR[arm], hatch=hatch,
                         edgecolor="white", linewidth=0.5, zorder=3)
        texts = ["%.2e" % v for v in vals]
        for bar, text in zip(bars, texts):
            ax_kl.annotate(text, xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                           xytext=(0, 2), textcoords="offset points", rotation=90,
                           ha="center", va="bottom", fontsize=5.8, color="#1a1a1a")
    ax_kl.set_yscale("log")
    ax_kl.set_ylim(6e-5, 6e-3)
    ax_kl.set_xticks(xg)
    ax_kl.set_xticklabels([MODEL_LABEL[m] for m in MODELS], fontsize=8.5)
    ax_kl.set_ylabel("Divergence vs F32 (log scale)")
    ax_kl.set_title("(b) Distribution distance to F32", loc="left")
    style_axes(ax_kl)
    handles = [
        Patch(facecolor=ARM_COLOR["dynamic"], label="Dynamic: KL"),
        Patch(facecolor=ARM_COLOR["q80"], label="Q80: KL"),
        Patch(facecolor=ARM_COLOR["dynamic"], hatch="//", label="Dynamic: 1 \u2212 cos"),
        Patch(facecolor=ARM_COLOR["q80"], hatch="//", label="Q80: 1 \u2212 cos"),
    ]
    ax_kl.legend(handles=handles, loc="upper left", fontsize=6.6, ncol=2, handlelength=1.2,
                 columnspacing=0.9)

    # ---- (c) top-1 match rate ---------------------------------------------
    # The callouts are shortened to "100%" (all values are exactly 100.0) so the
    # Dynamic and Q80 labels fit side by side on one row with clear whitespace
    # at the 300 dpi output size.
    w_c = 0.34
    pitch = 1.30  # wider than the default 1.0 so callouts clear across groups too
    xg_c = np.arange(len(MODELS), dtype=float) * pitch
    top1_labels = {}
    for i, arm in enumerate(["dynamic", "q80"]):
        vals = [num(q[(m, arm)], "top1_match_rate") * 100.0 for m in MODELS]
        bars = ax_top1.bar(xg_c + (i - 0.5) * 0.62, vals, width=w_c, color=ARM_COLOR[arm],
                           edgecolor="white", linewidth=0.6, label=ARM_LABEL_SHORT[arm], zorder=3)
        top1_labels[arm] = bar_labels(ax_top1, bars, ["%d%%" % round(v) for v in vals],
                                      fontsize=7.5, weight="bold")
    ax_top1.axhline(100.0, color="#666666", linestyle=(0, (3, 2)), linewidth=0.9, zorder=2)
    n_greedy = {a: sum(1 for m in MODELS if num(q[(m, a)], "greedy_exact") == 1) for a in ("dynamic", "q80")}
    ax_top1.text(
        0.5,
        -0.235,
        "Greedy decode exact match vs F32:  Dynamic %d/%d,  Q80 %d/%d"
        % (n_greedy["dynamic"], len(MODELS), n_greedy["q80"], len(MODELS)),
        transform=ax_top1.transAxes,
        ha="center",
        va="top",
        fontsize=7,
        color="#333333",
    )
    ax_top1.set_xticks(xg_c)
    ax_top1.set_xticklabels([MODEL_LABEL[m] for m in MODELS], fontsize=8.5)
    ax_top1.set_ylabel("Top-1 token match vs F32 (%)")
    ax_top1.set_title("(c) Argmax agreement", loc="left")
    ax_top1.set_ylim(0, 132)
    style_axes(ax_top1)
    ax_top1.legend(loc="upper center", ncol=2, handlelength=1.4, fontsize=7.5,
                   columnspacing=1.2)

    fig.suptitle("Quality preservation on 4x T4: 64-token teacher-forced eval at 1024-token context",
                 fontsize=11, fontweight="bold", y=0.965)
    fig.savefig(path, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    apply_style()
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    before = {p: sha256(p) for p in INPUTS}

    t4_adapt = read_rows(T4_ADAPT)
    t4_trace = read_rows(T4_TRACE)
    t4_quality = read_rows(T4_QUALITY)
    t4_14b = read_rows(T4_14B)
    edge_perf = read_rows(EDGE_PERF)
    edge_nodes = read_rows(EDGE_NODES)
    edge_adapt = read_rows(EDGE_ADAPT)
    edge_trace = read_rows(EDGE_TRACE)

    print("input rows: t4_adapt=%d t4_trace=%d t4_quality=%d t4_14b=%d "
          "edge_perf=%d edge_nodes=%d edge_adapt=%d edge_trace=%d"
          % (len(t4_adapt), len(t4_trace), len(t4_quality), len(t4_14b),
             len(edge_perf), len(edge_nodes), len(edge_adapt), len(edge_trace)))

    # ---------------- summaries ----------------
    header, rows, t4_adapt_stats = build_t4_adapt_summary(t4_adapt)
    n1 = write_csv(ANALYSIS_DIR / "t4_adapt_summary.csv", header, rows)

    header, rows = build_t4_quality_summary(t4_quality)
    n2 = write_csv(ANALYSIS_DIR / "t4_quality_summary.csv", header, rows)

    header, rows, _ = build_t4_14b_summary(t4_14b)
    n3 = write_csv(ANALYSIS_DIR / "t4_14b_perf_summary.csv", header, rows)

    header, rows, edge_stats = build_edge_perf_summary(edge_perf)
    n4 = write_csv(ANALYSIS_DIR / "edge_perf_summary.csv", header, rows)

    header, rows = build_edge_adapt_summary(edge_adapt)
    n5 = write_csv(ANALYSIS_DIR / "edge_adapt_summary.csv", header, rows)

    print("summary rows: t4_adapt=%d t4_quality=%d t4_14b=%d edge_perf=%d edge_adapt=%d"
          % (n1, n2, n3, n4, n5))

    # ---------------- figures ----------------
    figs = [
        (FIGURE_DIR / "fig1_t4_bandwidth_adapt_timeline.png",
         lambda p: fig1_t4_timeline(t4_trace, t4_adapt_stats, p)),
        (FIGURE_DIR / "fig2_t4_phase_b_tpot_and_wire.png",
         lambda p: fig2_phase_b(t4_adapt_stats, p)),
        (FIGURE_DIR / "fig3_edge_wired_vs_wifi_perf.png",
         lambda p: fig3_edge_wired_vs_wifi(edge_stats, p)),
        (FIGURE_DIR / "fig4_edge_bandwidth_drop_adapt.png",
         lambda p: fig4_edge_bandwidth_drop(edge_trace, edge_adapt_stats_dict(edge_adapt), p)),
        (FIGURE_DIR / "fig5_t4_dyn_pp_quality.png",
         lambda p: fig5_quality(t4_quality, p)),
    ]
    for path, builder in figs:
        builder(path)
        size = path.stat().st_size
        print("figure: %-40s %8.1f KiB" % (path.name, size / 1024.0))

    after = {p: sha256(p) for p in INPUTS}
    changed = [str(p) for p in INPUTS if before[p] != after[p]]
    print("inputs unchanged: %s" % ("yes" if not changed else "NO -> " + ", ".join(changed)))

    # ---------------- cross-checks against the per-node breakdown -------------
    # edge_dyn_pp_perf_nodes.csv is the per-hop decomposition of the same runs.
    # Two wrinkles: (a) every node reports the bytes it forwards, so the run-level
    # `send_wire_bytes_total` equals the sum over the non-root (worker) hops, and
    # (b) a handful of run_ids were re-executed and therefore appear as more than
    # one block of rows, so only the last block per run_id is used.
    blocks = OrderedDict()
    for row in edge_nodes:
        blocks.setdefault(row["run_id"], []).append(row)
    node_wire = {}
    multi_block = 0
    for run_id, group in blocks.items():
        if sum(1 for r in group if r["node"] == "0") > 1:
            multi_block += 1
        last = OrderedDict()
        for row in group:
            last[row["node"]] = row  # later rows for the same node win
        node_wire[run_id] = sum(
            num(r, "send_wire_bytes") for r in last.values() if r["role"] != "root"
        )
    deltas = []
    for row in edge_perf:
        total = num(row, "send_wire_bytes_total")
        if row["run_id"] not in node_wire or total != total or total <= 0:
            continue
        deltas.append(abs(node_wire[row["run_id"]] - total) / total * 100.0)
    if deltas:
        print("cross-check node-vs-run wire totals: n=%d max_delta=%.4f%% "
              "(runs with re-executed node blocks: %d)"
              % (len(deltas), max(deltas), multi_block))
        if max(deltas) > 1.0:
            raise SystemExit("node/run wire totals disagree")

    # ---------------- verification ----------------
    ok = True
    expected = {
        "t4_adapt_summary.csv": 9,
        "t4_quality_summary.csv": 9,
        "t4_14b_perf_summary.csv": 3,
        "edge_perf_summary.csv": 18,
        "edge_adapt_summary.csv": 6,
    }
    for name, want in expected.items():
        got = len(read_rows(ANALYSIS_DIR / name))
        flag = "ok" if got == want else "MISMATCH"
        ok &= got == want
        print("verify %-26s rows=%2d expected=%2d  %s" % (name, got, want, flag))

    for path, _ in figs:
        exists = path.exists() and path.stat().st_size > 20_000
        ok &= exists
        print("verify %-42s exists=%s bytes=%d" % (path.name, path.exists(),
                                                   path.stat().st_size if path.exists() else -1))
    if not ok:
        raise SystemExit("verification failed")


def edge_adapt_stats_dict(rows):
    buckets = group_by(rows, ["model", "arm"])
    out = {}
    for key, group in buckets.items():
        entry = {}
        for field in EDGE_ADAPT_METRICS:
            entry[field] = med([num(r, field) for r in group])
        out[key] = entry
    return out


if __name__ == "__main__":
    main()
