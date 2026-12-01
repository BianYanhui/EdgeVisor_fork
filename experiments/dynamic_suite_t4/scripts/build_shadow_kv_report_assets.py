#!/usr/bin/env python3
"""Package 2 report assets: low-precision (Q4 / Q2) redundant "shadow" KV.

Reads the completed 4x T4 and 5-node Edge shadow-KV measurements and writes

    reports/shadow_kv/analysis/shadow_kv_memory_summary.csv
    reports/shadow_kv/analysis/shadow_kv_coverage_summary.csv
    reports/shadow_kv/analysis/t4_takeover_summary.csv
    reports/shadow_kv/analysis/edge_takeover_paired_summary.csv
    reports/shadow_kv/figures/fig1_shadow_kv_memory_compression.png
    reports/shadow_kv/figures/fig2_shadow_kv_coverage_scaling.png
    reports/shadow_kv/figures/fig3_t4_takeover_quality.png
    reports/shadow_kv/figures/fig4_edge_takeover_quality_and_cost.png

Every input CSV is opened read-only; nothing outside reports/shadow_kv/ is
touched.

Data conventions that this script refuses to paper over
-------------------------------------------------------
* T4 memory rows are per node (node 0..3) -> cluster totals are the sum over
  the four nodes.  Edge memory rows carry an explicit scope=="sum" row that
  already holds the cluster total over the five nodes.
* meta_and_residual_bytes is a *subset* of shadow_kv_bytes (the fp32 K meta +
  residual tail that KIVI keeps per group), so
  total_kv_bytes == primary_kv_bytes + shadow_kv_bytes, not + meta.
* shadow_bytes_per_layer already means "bytes of one shadow *copy* of one
  layer", not a cluster sum: on T4 node 1 at seq 1024 it is 1441856 while that
  node holds 4 copies (5767424).  The Edge scope=="sum" row instead reports
  copies * bytes, so per-copy size is recomputed as
  shadow_kv_bytes / number_of_copies parsed from depth_spec.
* T4 planner_caps_all_stages prices every redundant layer at
  shape.kvFloatType == F32, which is exactly what installAutoBoundaryDepths()
  uses for automatic placement.  planner_mixed_caps_all_stages /
  shadow_cap_mixed recompute the same memory-only budget with the exact Q4/Q2
  per-layer width.  Both are reported; neither replaces the other.  The saving
  therefore shows up as allocator headroom, which the T4
  pinned-above-f32-cap rows turn into real 24 / 18 / 30 layer placements.
* Edge post_ppl_rel_pct_vs_f32 / post48_ppl_rel_pct_vs_f32 in the raw CSV are
  unpaired: they compare rows whose depth_spec or split_pos differ.  This
  script recomputes deltas only against an F32 row of the same model, the same
  depth_spec and the same pre_n/split_pos.
* Edge post_top1_rate is ground-truth corpus next-token match (~31-40 %,
  identical for F32/Q4/Q2), NOT logits agreement with F32.  T4 top1_rate *is*
  agreement with the F32 shadow.
* Edge qwen3-14b b2560 / b3072 rows are alloc-failed-on-node: nano1 (7.6 GiB
  physical RAM ceiling) and are flagged as such, not silently averaged.
* Edge qwen3-14b latency runs all ended rc=1 (Socket offline) while its quality
  runs succeeded, so 14B promotion cost comes from the quality runs.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #

EXP = Path("/home/byh/B01/EdgeVisor-wansongcc/experiments")
T4_DIR = EXP / "dynamic_suite_t4" / "data"
EDGE_DIR = EXP / "dynamic_suite_edge" / "data"
REPORT = EXP / "dynamic_suite_t4" / "reports" / "shadow_kv"
ANA = REPORT / "analysis"
FIG = REPORT / "figures"

T4_MEM = T4_DIR / "t4_shadow_kv_memory.csv"
T4_COV = T4_DIR / "t4_shadow_kv_coverage.csv"
T4_TAKE = T4_DIR / "t4_shadow_kv_takeover.csv"
T4_RUNS = T4_DIR / "t4_shadow_kv_takeover_runs.csv"
EDGE_MEM = EDGE_DIR / "edge_shadow_kv_memory.csv"
EDGE_COV = EDGE_DIR / "edge_shadow_kv_coverage.csv"
EDGE_TAKE = EDGE_DIR / "edge_shadow_kv_takeover.csv"

# --------------------------------------------------------------------------- #
# style
# --------------------------------------------------------------------------- #

C_F32 = "#1f77b4"
C_Q4 = "#ff7f0e"
C_Q2 = "#2ca02c"
COLOR = {"f32": C_F32, "q4": C_Q4, "q2": C_Q2}
LABEL = {"f32": "F32", "q4": "Q4 (4-bit)", "q2": "Q2 (2-bit)"}
C_PRIMARY = "#b9c0c8"
C_INK = "#1b1b1b"
C_NOTE = "#4a4a4a"
CLUSTER_COL = {"4x T4": "#1f4e79", "5-Node Edge": "#7a4b12"}

MIB = 1024.0 * 1024.0
MB = 1e6
DASHES = (0, (4.5, 2.5))
DOTTED = (0, (1.7, 1.7))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "axes.edgecolor": "0.35",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.framealpha": 0.95,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def style_axes(ax: plt.Axes, ygrid: bool = True) -> None:
    ax.set_axisbelow(True)
    if ygrid:
        ax.yaxis.grid(True, color="0.88", linewidth=0.7)
    ax.xaxis.grid(False)
    ax.tick_params(length=3, width=0.8, colors="0.2")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("0.35")
        ax.spines[side].set_linewidth(0.8)


def footnote(fig: plt.Figure, lines, y0: float = 0.008, dy: float = 0.0205,
             size: float = 7.4) -> None:
    """Left-aligned multi-line caption under a figure (never overlaps axes)."""
    for i, text in enumerate(lines):
        fig.text(0.008, y0 + dy * (len(lines) - 1 - i), text,
                 ha="left", va="bottom", fontsize=size, color=C_NOTE)


def legend_band(fig: plt.Figure, handles, y: float = 0.128, ncol: int = 4,
                size: float = 8.6, handlelength: float = 1.3,
                columnspacing: float = 1.6) -> None:
    """One horizontal legend row in its own figure band, below every axes."""
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y),
               ncol=ncol, fontsize=size, frameon=False, handlelength=handlelength,
               columnspacing=columnspacing, handletextpad=0.55, borderaxespad=0.0)


# --------------------------------------------------------------------------- #
# csv writing
# --------------------------------------------------------------------------- #


def fmt_cell(name: str, value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return ""
        low = name.lower()
        if "cosine" in low or low.startswith("kl_") or "mse" in low:
            return f"{v:.8f}"
        if "pct" in low or "savings" in low or "share" in low:
            return f"{v:.3f}"
        if "ratio" in low:
            return f"{v:.4f}"
        if low.endswith("_mib") or low.endswith("_mb") or low.endswith("_ms") or low.endswith("_us"):
            return f"{v:.4f}"
        return f"{v:.4f}"
    return str(value)


def write_csv(df: pd.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({col: [fmt_cell(col, v) for v in df[col]] for col in df.columns})
    out.to_csv(path, index=False)
    return len(out)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def count_copies(spec: str) -> int:
    """'2,2;2,2;2,2' -> 12 redundant layer copies (one per boundary pair)."""
    if not isinstance(spec, str):
        return 0
    total = 0
    for group in spec.split(";"):
        for tok in group.split(","):
            tok = tok.strip()
            if tok.isdigit():
                total += int(tok)
    return total


def parse_stage_caps(text: str) -> list[int]:
    """'0:3,1:3,2:3,3:3' -> [3, 3, 3, 3]."""
    if not isinstance(text, str) or not text.strip():
        return []
    caps = []
    for part in text.split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        caps.append(int(part.split(":", 1)[1]))
    return caps


STAGE_RE = re.compile(r"(\d+)\s+shadow_mem_cap=(\d+)\s+fp32=(\d+)")
PRIMARY_RE = re.compile(r"fp32_equiv_ratio=primary=([0-9.]+)\s+shadow=([0-9.]+)")


def parse_edge_caps(text: str):
    """Parse the printed 'shadow-cap-mixed:' line -> (mixed, fp32, p_ratio, s_ratio)."""
    if not isinstance(text, str) or "shadow_mem_cap" not in text:
        return None
    rows = STAGE_RE.findall(text)
    if not rows:
        return None
    mixed = [int(r[1]) for r in rows]
    fp32 = [int(r[2]) for r in rows]
    pr = PRIMARY_RE.search(text)
    return (mixed, fp32,
            float(pr.group(1)) if pr else float("nan"),
            float(pr.group(2)) if pr else float("nan"))


MODEL_ORDER = ["llama3.2-3b", "qwen3-8b", "qwen3-14b"]
PREC_ORDER = ["f32", "q4", "q2"]


def model_short(name: str) -> str:
    return {"llama3.2-3b": "3B", "qwen3-8b": "8B", "qwen3-14b": "14B"}.get(name, name)


# --------------------------------------------------------------------------- #
# 1. memory summary
# --------------------------------------------------------------------------- #


def build_memory_summary():
    t4 = pd.read_csv(T4_MEM)
    for col in ("node", "seq_len", "shadow_depth_requested", "shadow_layers"):
        t4[col] = pd.to_numeric(t4[col], errors="coerce")

    # T4 rows are per node: the cluster total is the sum over nodes 0..3.
    t4c = (t4.groupby(["model", "seq_len", "shadow_depth_requested", "shadow_kv_type"],
                      as_index=False)
             .agg(primary_kv_bytes=("primary_kv_bytes", "sum"),
                  shadow_kv_bytes=("shadow_kv_bytes", "sum"),
                  meta_and_residual_bytes=("meta_and_residual_bytes", "sum"),
                  total_kv_bytes=("total_kv_bytes", "sum"),
                  temp_scratch_bytes=("temp_scratch_bytes", "sum"),
                  n_nodes=("node", "nunique"),
                  depth_spec=("shadow_depth_spec", "first"),
                  # shadow_bytes_per_layer is already "bytes of one shadow copy
                  # of one layer"; take the max so node 0 (fewer copies) cannot
                  # shrink it.
                  per_copy_bytes=("shadow_bytes_per_layer", "max")))
    t4c["cluster"] = "4x T4"
    t4c["depth"] = t4c.pop("shadow_depth_requested")

    edge = pd.read_csv(EDGE_MEM)
    es = edge[edge["scope"] == "sum"].copy()
    ec = pd.DataFrame({
        "model": es["model"],
        "seq_len": es["seq_len"].astype(int),
        "depth": es["depth"].astype(int),
        "shadow_kv_type": es["shadow_kv_type"],
        "primary_kv_bytes": es["primary_kv_bytes"].astype(float),
        "shadow_kv_bytes": es["shadow_kv_bytes"].astype(float),
        "meta_and_residual_bytes": es["meta_and_residual_bytes"].astype(float),
        "total_kv_bytes": es["total_kv_bytes"].astype(float),
        "temp_scratch_bytes": es["temp_scratch_bytes"].astype(float),
        "n_nodes": es["n_nodes_reported"].astype(float),
        "depth_spec": es["depth_spec"],
        # The Edge sum row reports copies*bytes, so divide by the copy count.
        "per_copy_bytes": es["shadow_kv_bytes"].astype(float)
        / es["depth_spec"].map(count_copies).astype(float),
    })
    ec["cluster"] = "5-Node Edge"

    mem = pd.concat([t4c, ec], ignore_index=True)
    mem["n_copies"] = mem["depth_spec"].map(count_copies)

    # total_kv_bytes == primary + shadow (meta is a subset of shadow)
    resid = mem["total_kv_bytes"] - (mem["primary_kv_bytes"] + mem["shadow_kv_bytes"])
    if (resid.abs() > 1.0).any():
        bad = mem[resid.abs() > 1.0][["cluster", "model", "seq_len", "depth", "shadow_kv_type"]]
        print(f"[warn] total_kv_bytes != primary + shadow for {len(bad)} cells:")
        print(bad.to_string(index=False))
    meta_resid = mem["shadow_kv_bytes"] - (mem["per_copy_bytes"] * mem["n_copies"])
    if (meta_resid.abs() > 1.0).any():
        print(f"[warn] per_copy_bytes * n_copies != shadow_kv_bytes for "
              f"{int((meta_resid.abs() > 1.0).sum())} cells")

    base = mem[mem["shadow_kv_type"] == "f32"].set_index(
        ["cluster", "model", "seq_len", "depth"])

    rows = []
    for _, r in mem.iterrows():
        b = base.loc[(r["cluster"], r["model"], int(r["seq_len"]), int(r["depth"]))]
        shadow_mib = r["shadow_kv_bytes"] / MIB
        meta_mib = r["meta_and_residual_bytes"] / MIB
        total_mib = r["total_kv_bytes"] / MIB
        base_shadow_mib = b["shadow_kv_bytes"] / MIB
        base_total_mib = b["total_kv_bytes"] / MIB
        rows.append({
            "cluster": r["cluster"],
            "model": r["model"],
            "seq_len": int(r["seq_len"]),
            "depth": int(r["depth"]),
            "depth_spec": r["depth_spec"],
            "n_redundant_copies": int(r["n_copies"]),
            "shadow_kv_type": r["shadow_kv_type"],
            "n_nodes": int(r["n_nodes"]),
            "primary_kv_mib": r["primary_kv_bytes"] / MIB,
            "shadow_kv_mib": shadow_mib,
            "meta_and_residual_mib": meta_mib,
            "total_kv_mib": total_mib,
            "fp32_shadow_kv_mib": base_shadow_mib,
            "shadow_ratio_vs_f32": base_shadow_mib / shadow_mib,
            "shadow_savings_pct": 100.0 * (1.0 - shadow_mib / base_shadow_mib),
            "total_kv_savings_pct": 100.0 * (1.0 - total_mib / base_total_mib),
            "meta_share_of_shadow_pct": 100.0 * meta_mib / shadow_mib,
            "per_copy_kv_mib": r["per_copy_bytes"] / MIB,
            "per_copy_kv_bytes": r["per_copy_bytes"],
            "temp_scratch_mib": r["temp_scratch_bytes"] / MIB,
            "note": ("meta_and_residual_bytes is a subset of shadow_kv_bytes "
                     "(fp32 K meta + residual tail), not an addend"),
        })
    out = pd.DataFrame(rows)

    out["_c"] = out["cluster"].map({"4x T4": 0, "5-Node Edge": 1})
    out["_m"] = out["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    out["_p"] = out["shadow_kv_type"].map({p: i for i, p in enumerate(PREC_ORDER)})
    out = (out.sort_values(["_c", "_m", "seq_len", "depth", "_p"])
              .drop(columns=["_c", "_m", "_p"]).reset_index(drop=True))
    return out


# --------------------------------------------------------------------------- #
# 2. coverage summary
# --------------------------------------------------------------------------- #


PLANNER_NOTE = (
    "planner prices every redundant layer at shape.kvFloatType (F32), which is "
    "what installAutoBoundaryDepths uses for automatic placement"
)
MIXED_NOTE = (
    "shadow-cap-mixed recomputes the same memory-only budget with the exact "
    "per-layer KV width of this precision; reported next to the F32 figure"
)


def build_coverage_summary(mem: pd.DataFrame):
    t4 = pd.read_csv(T4_COV)
    edge = pd.read_csv(EDGE_COV)
    rows = []

    # ---- T4 planner sweep ---------------------------------------------------
    for _, r in t4[t4["depth_mode"] == "planner"].iterrows():
        f32_caps = parse_stage_caps(r["planner_caps_all_stages"])
        mixed_caps = parse_stage_caps(r.get("planner_mixed_caps_all_stages"))
        mixed_f32_caps = parse_stage_caps(r.get("planner_mixed_fp32_all_stages"))
        has_mixed = bool(mixed_caps)
        rows.append({
            "section": "planner_sweep",
            "cluster": "4x T4",
            "model": r["model"],
            "shadow_kv_type": r["shadow_kv_type"],
            "seq_len": int(r["seq_len"]),
            "budget_mib": int(r["budget_mib"]),
            "depth_mode": "planner",
            "planned_redundant_layers": int(r["total_redundant_layers"]),
            "stage_cap_sum_f32": sum(f32_caps) if f32_caps else np.nan,
            "stage_cap_sum_mixed": sum(mixed_caps) if has_mixed else np.nan,
            "stage_cap_sum_mixed_fp32_field": sum(mixed_f32_caps) if mixed_f32_caps else np.nan,
            "stage_cap_gain_layers": (sum(mixed_caps) - sum(f32_caps)) if has_mixed else np.nan,
            "stage_cap_gain_pct": (100.0 * (sum(mixed_caps) - sum(f32_caps)) / sum(f32_caps))
                                  if has_mixed and sum(f32_caps) else np.nan,
            "max_covered_layers": np.nan,
            "mean_coverage_pct": float(r["mean_coverage_pct"]),
            "cap_source": ("planner_mixed_caps_all_stages" if has_mixed
                           else "planner_caps_all_stages (F32 priced)"),
            "alloc_failed": 0,
            "note": MIXED_NOTE if has_mixed else PLANNER_NOTE,
        })

    # ---- Edge planner sweep -------------------------------------------------
    ep = edge.copy()
    for col in ("seq_len", "budget_mib", "total_redundant_layers", "max_covered_layers"):
        ep[col] = pd.to_numeric(ep[col], errors="coerce")
    # The fp32= field is precision independent, so a cell's F32-priced capacity
    # can be read from any Q4/Q2 sibling that printed shadow-cap-mixed.
    fp32_by_cell = {}
    for _, r in ep.iterrows():
        parsed = parse_edge_caps(r.get("shadow_cap_mixed"))
        if parsed:
            fp32_by_cell[(r["model"], int(r["seq_len"]), int(r["budget_mib"]))] = sum(parsed[1])

    for _, r in ep.iterrows():
        parsed = parse_edge_caps(r.get("shadow_cap_mixed"))
        key = (r["model"], int(r["seq_len"]), int(r["budget_mib"]))
        f32_sum = fp32_by_cell.get(key, np.nan)
        mixed_sum = sum(parsed[0]) if parsed else np.nan
        err = r.get("errors")
        alloc_failed = 1 if isinstance(err, str) and "alloc-failed" in err else 0
        # The 14B sweep holds one genuinely interesting counter-example: at
        # b2560 the F32 run died on nano1 while Q4 / Q2 completed, because the
        # quantized shadow copy is what did not fit.  Recorded as a win, not
        # averaged into the failures.
        sib = ep[(ep["model"] == r["model"]) & (ep["seq_len"] == r["seq_len"]) &
                 (ep["budget_mib"] == r["budget_mib"])]
        sib_ok = sib[(sib["rc"] == 0) & (sib["shadow_kv_type"] != "f32")]
        quant_fits_where_f32_failed = (
            r["shadow_kv_type"] == "f32" and alloc_failed == 1 and len(sib_ok) > 0)
        if alloc_failed:
            note = ("alloc-failed-on-node: nano1 (7.6 GiB physical RAM ceiling) -> "
                    "pipeline died; per-stage caps are planner output, the KV byte "
                    "totals of this cell are not usable")
        elif parsed:
            note = MIXED_NOTE
        else:
            note = ("Edge F32 run prints no shadow-cap-mixed; F32-priced capacity "
                    "taken from the fp32= field of the matching Q4/Q2 row")
        if quant_fits_where_f32_failed:
            note = ("F32-priced plan died on nano1 (7.6 GiB ceiling) while "
                    f"{'/'.join(sorted(sib_ok['shadow_kv_type'].unique())).upper()} "
                    "completed at the same budget: the quantized shadow copy is "
                    "what made this budget fit")
        rows.append({
            "section": "planner_sweep",
            "cluster": "5-Node Edge",
            "model": r["model"],
            "shadow_kv_type": r["shadow_kv_type"],
            "seq_len": int(r["seq_len"]),
            "budget_mib": int(r["budget_mib"]),
            "depth_mode": "planner",
            "planned_redundant_layers": int(r["total_redundant_layers"]),
            "stage_cap_sum_f32": f32_sum,
            "stage_cap_sum_mixed": mixed_sum,
            "stage_cap_sum_mixed_fp32_field": f32_sum if parsed else np.nan,
            "stage_cap_gain_layers": (mixed_sum - f32_sum) if parsed else np.nan,
            "stage_cap_gain_pct": (100.0 * (mixed_sum - f32_sum) / f32_sum)
                                  if parsed and f32_sum else np.nan,
            "max_covered_layers": float(r["max_covered_layers"]),
            "mean_coverage_pct": float(r["coverage_pct"]),
            "cap_source": ("shadow_cap_mixed shadow_mem_cap=" if parsed
                           else "shadow_cap_mixed fp32="),
            "alloc_failed": alloc_failed,
            "quant_fits_where_f32_failed": 1 if quant_fits_where_f32_failed else 0,
            "run_rc": int(r["rc"]),
            "note": note,
        })

    # ---- T4 pinned allocator verification -----------------------------------
    for _, r in t4[t4["depth_mode"] == "pinned-above-f32-cap"].iterrows():
        n = int(r["total_redundant_layers"])
        rows.append({
            "section": "pinned_allocator",
            "cluster": "4x T4",
            "model": r["model"],
            "shadow_kv_type": r["shadow_kv_type"],
            "seq_len": int(r["seq_len"]),
            "budget_mib": int(r["budget_mib"]),
            "depth_mode": "pinned-above-f32-cap",
            "planned_redundant_layers": n,
            "stage_cap_sum_f32": np.nan,
            "stage_cap_sum_mixed": np.nan,
            "stage_cap_sum_mixed_fp32_field": np.nan,
            "stage_cap_gain_layers": np.nan,
            "stage_cap_gain_pct": np.nan,
            "max_covered_layers": np.nan,
            "mean_coverage_pct": np.nan,
            "cap_source": "measured max_shadow_kv_bytes",
            "alloc_failed": 0 if int(r["alloc_ok"]) == 1 else 1,
            "pinned_depth": int(r["pinned_depth"]),
            "peak_node_shadow_kv_mib": float(r["max_shadow_kv_bytes"]) / MIB,
            "peak_node_shadow_kv_mb": float(r["max_shadow_kv_bytes"]) / MB,
            "peak_node_total_kv_mib": float(r["max_total_kv_bytes"]) / MIB,
            "note": (f"alloc_ok={int(r['alloc_ok'])}: {n} redundant layers really "
                     "allocated and ran above the F32 planner cap; footprint is the "
                     "peak single node"),
        })

    cov = pd.DataFrame(rows)
    for col in ("pinned_depth", "peak_node_shadow_kv_mib", "peak_node_shadow_kv_mb",
                "peak_node_total_kv_mib"):
        if col not in cov:
            cov[col] = np.nan

    # ---- fixed spare-KV budget capacity (KV bytes only) ---------------------
    # A redundant layer == one shadow copy of one layer on one extra node, and
    # shadow_bytes_per_layer is exactly that cost, independent of how many
    # copies a given depth spec asks for.  So one row per
    # (cluster, model, seq, precision); depth only records which cell supplied
    # the measurement.
    cells = (mem.sort_values("depth")
                .drop_duplicates(["cluster", "model", "seq_len", "shadow_kv_type"],
                                 keep="last"))
    fixed = []
    for budget_mib in (16, 32, 64, 128):
        for _, m in cells.iterrows():
            per_copy = m["per_copy_kv_bytes"]
            if not per_copy or pd.isna(per_copy):
                continue
            seq_note = ("KV bytes only (no layer weights): "
                        "floor(spare KV bytes / measured KV bytes of one shadow copy)")
            if m["cluster"] == "5-Node Edge" and m["model"] == "qwen3-14b":
                seq_note += "; this cluster was only measured at seq 512, depth 1"
            fixed.append({
                "section": "fixed_kv_budget",
                "cluster": m["cluster"],
                "model": m["model"],
                "shadow_kv_type": m["shadow_kv_type"],
                "seq_len": int(m["seq_len"]),
                "depth": int(m["depth"]),
                "budget_mib": budget_mib,
                "depth_mode": "kv-only capacity",
                "kv_layers_in_budget": int(math.floor(budget_mib * MIB / per_copy)),
                "kv_capacity_gain_vs_f32": np.nan,
                "per_copy_kv_mib": per_copy / MIB,
                "cap_source": "measured per-copy shadow bytes",
                "alloc_failed": 0,
                "note": seq_note,
            })
    fx = pd.DataFrame(fixed)
    base_cap = (fx[fx["shadow_kv_type"] == "f32"]
                .set_index(["cluster", "model", "seq_len", "depth", "budget_mib"])["kv_layers_in_budget"])
    fx["kv_capacity_gain_vs_f32"] = [
        (row["kv_layers_in_budget"] / base_cap.loc[(row["cluster"], row["model"],
                                                    row["seq_len"], row["depth"],
                                                    row["budget_mib"])])
        for _, row in fx.iterrows()
    ]
    cov = pd.concat([cov, fx], ignore_index=True)

    cov["_s"] = cov["section"].map({"planner_sweep": 0, "pinned_allocator": 1,
                                    "fixed_kv_budget": 2})
    cov["_c"] = cov["cluster"].map({"4x T4": 0, "5-Node Edge": 1})
    cov["_m"] = cov["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    cov["_p"] = cov["shadow_kv_type"].map({p: i for i, p in enumerate(PREC_ORDER)})
    cov["_d"] = cov["depth"].fillna(0)
    cov = (cov.sort_values(["_s", "_c", "_m", "seq_len", "_d", "_p", "budget_mib"])
              .drop(columns=["_s", "_c", "_m", "_p", "_d"]).reset_index(drop=True))

    cols = ["section", "cluster", "model", "shadow_kv_type", "seq_len", "depth",
            "budget_mib", "depth_mode", "planned_redundant_layers",
            "stage_cap_sum_f32", "stage_cap_sum_mixed",
            "stage_cap_sum_mixed_fp32_field", "stage_cap_gain_layers",
            "stage_cap_gain_pct", "max_covered_layers", "mean_coverage_pct",
            "pinned_depth", "peak_node_shadow_kv_mib", "peak_node_shadow_kv_mb",
            "peak_node_total_kv_mib", "quant_fits_where_f32_failed", "run_rc",
            "kv_layers_in_budget",
            "kv_capacity_gain_vs_f32", "per_copy_kv_mib", "cap_source",
            "alloc_failed", "note"]
    return cov[cols]


# --------------------------------------------------------------------------- #
# 3. T4 takeover summary
# --------------------------------------------------------------------------- #


T4_METRICS = ["ppl", "ppl_rel_pct_vs_s0", "logits_cosine", "kl_vs_s0", "logits_mse",
              "top1_rate", "convert_us_total", "takeover_latency_ms",
              "tpot_before_ms", "tpot_after_ms"]


def build_t4_takeover_summary():
    t = pd.read_csv(T4_TAKE)
    for col in T4_METRICS + ["n_positions", "repeat", "seq_len"]:
        t[col] = pd.to_numeric(t[col], errors="coerce")
    at = t[t["window"] == "after_takeover"].copy()
    at["abs_ppl_rel_pct_vs_s0"] = at["ppl_rel_pct_vs_s0"].abs()
    at["tpot_delta_ms"] = at["tpot_after_ms"] - at["tpot_before_ms"]

    runs = pd.read_csv(T4_RUNS)
    rows = []
    for (model, prec), g in at.groupby(["model", "shadow_kv_type"]):
        row = {
            "model": model,
            "shadow_kv_type": prec,
            "n_repeats": len(g),
            "seq_len": int(g["seq_len"].iloc[0]),
            "n_positions_per_repeat": int(g["n_positions"].iloc[0]),
            "rc_values": ";".join(str(int(x)) for x in g["rc"].dropna()),
        }
        for m in T4_METRICS + ["abs_ppl_rel_pct_vs_s0", "tpot_delta_ms"]:
            row[f"{m}_median"] = g[m].median()
            row[f"{m}_mean"] = g[m].mean()
        row["logits_cosine_min"] = g["logits_cosine"].min()
        row["kl_vs_s0_max"] = g["kl_vs_s0"].max()
        row["top1_rate_min"] = g["top1_rate"].min()
        row["takeover_latency_ms_min"] = g["takeover_latency_ms"].min()
        row["takeover_latency_ms_max"] = g["takeover_latency_ms"].max()
        row["convert_count_median"] = runs[
            (runs["model"] == model) & (runs["arm"] == prec)]["convert_count"].median()
        row["note"] = ("SIGKILL mid-decode; rc=-15 is the expected kill, not a "
                       "failure. Every metric is relative to the F32 shadow of the "
                       "same run.")
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_m"] = out["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    out["_p"] = out["shadow_kv_type"].map({p: i for i, p in enumerate(PREC_ORDER)})
    out = out.sort_values(["_m", "_p"]).drop(columns=["_m", "_p"]).reset_index(drop=True)
    return out, at


# --------------------------------------------------------------------------- #
# 4. Edge paired summary
# --------------------------------------------------------------------------- #


EDGE_COLS = ("seq_len", "pre_n", "pre_ppl", "post_n", "post_ppl", "post48_n",
             "post48_ppl", "post_top1_rate", "convert_us_total", "convert_count",
             "tpot_before_ms", "tpot_after_ms", "split_pos", "repeat", "rc")


def build_edge_paired_summary():
    t = pd.read_csv(EDGE_TAKE)
    for col in EDGE_COLS:
        t[col] = pd.to_numeric(t[col], errors="coerce")

    q = t[(t["kind"] == "quality") & (t["rc"] == 0)].copy()
    f32 = q[q["shadow_kv_type"] == "f32"]
    if f32.empty:
        sys.exit("no F32 quality rows in edge_shadow_kv_takeover.csv")

    rows, pair_log = [], []
    for (model, spec, quant), g in q.groupby(["model", "depth_spec", "shadow_kv_type"]):
        per_post, per_post48, pairs = [], [], []
        for _, r in g.iterrows():
            if quant == "f32":
                per_post.append(0.0)
                per_post48.append(0.0)
                pairs.append(f"r{int(r['repeat'])}=self")
                continue
            pool = f32[(f32["model"] == model) & (f32["depth_spec"] == spec) &
                       (f32["pre_n"] == r["pre_n"])]
            if pool.empty:
                print(f"[warn] no F32 baseline for {model} {spec} {quant} "
                      f"r{int(r['repeat'])} (pre_n={r['pre_n']:g})")
                continue
            same_rep = pool[pool["repeat"] == r["repeat"]]
            b = (same_rep if not same_rep.empty else pool).iloc[0]
            d_post = 100.0 * (r["post_ppl"] - b["post_ppl"]) / b["post_ppl"]
            d_post48 = 100.0 * (r["post48_ppl"] - b["post48_ppl"]) / b["post48_ppl"]
            per_post.append(d_post)
            per_post48.append(d_post48)
            pairs.append(f"r{int(r['repeat'])}\u2192f32r{int(b['repeat'])}")
            if abs(r["split_pos"] - b["split_pos"]) > 0.5:
                print(f"[warn] split_pos mismatch {model} {quant} "
                      f"r{int(r['repeat'])}: {r['split_pos']} vs {b['split_pos']}")
            pair_log.append({
                "model": model, "depth_spec": spec, "shadow_kv_type": quant,
                "repeat": int(r["repeat"]), "baseline_repeat": int(b["repeat"]),
                "pre_n": r["pre_n"], "split_pos": r["split_pos"],
                "post_ppl": r["post_ppl"], "baseline_post_ppl": b["post_ppl"],
                "post48_ppl": r["post48_ppl"], "baseline_post48_ppl": b["post48_ppl"],
                "post_rel_pct": d_post, "post48_rel_pct": d_post48,
                "raw_unpaired_post_rel_pct": r["post_ppl_rel_pct_vs_f32"],
                "raw_unpaired_post48_rel_pct": r["post48_ppl_rel_pct_vs_f32"],
            })

        # -- promotion cost: prefer quality runs (same measurement mode for all
        #    arms), fall back to latency runs that actually converted.
        cost_source, conv_med, conv_min, conv_max = "", np.nan, np.nan, np.nan
        lat = t[(t["kind"] == "latency") & (t["model"] == model) &
                (t["depth_spec"] == spec) & (t["shadow_kv_type"] == quant)]
        gq = g[g["convert_us_total"] > 0]
        if not gq.empty:
            conv_med = float(gq["convert_us_total"].median())
            conv_min = float(gq["convert_us_total"].min())
            conv_max = float(gq["convert_us_total"].max())
            cost_source = f"quality ({len(gq)} runs, {int(gq['convert_count'].median())} layers)"
        else:
            gl = lat[(lat["rc"] == 0) & (lat["convert_count"] > 0) &
                     (lat["convert_us_total"] > 0)]
            if not gl.empty:
                conv_med = float(gl["convert_us_total"].median())
                conv_min = float(gl["convert_us_total"].min())
                conv_max = float(gl["convert_us_total"].max())
                cost_source = (f"latency ({len(gl)} runs, "
                               f"{int(gl['convert_count'].median())} layers)")
            else:
                cost_source = "none recorded"

        lat_ok = lat[lat["rc"] == 0]
        notes = []
        if quant != "f32":
            notes.append("raw post_ppl_rel_pct_vs_f32 is unpaired (different "
                         "depth_spec/split_pos); these deltas are paired on "
                         "model + depth_spec + pre_n")
        if model == "qwen3-14b":
            notes.append("all Edge 14B latency runs rc=1 (Socket offline), so its "
                         "promotion cost comes from the rc=0 quality runs")
        if model == "llama3.2-3b" and quant != "f32" and not lat.empty:
            gl3 = lat[(lat["rc"] == 0) & (lat["convert_count"] > 0)]
            if not gl3.empty:
                notes.append("latency-kind runs promoted only "
                             f"{int(gl3['convert_count'].median())} layers locally in "
                             f"{gl3['convert_us_total'].median() / 1000:.1f} ms; the "
                             "quality-kind figure above is the cross-node promotion")

        rows.append({
            "cluster": "5-Node Edge",
            "model": model,
            "depth_spec": spec,
            "split_pos": float(g["split_pos"].iloc[0]),
            "pre_n": float(g["pre_n"].iloc[0]),
            "shadow_kv_type": quant,
            "n_quality_runs": len(g),
            "n_pairs": len(per_post),
            "pre_ppl": g["pre_ppl"].median(),
            "post_ppl": g["post_ppl"].median(),
            "post48_ppl": g["post48_ppl"].median(),
            "post_ppl_each": "; ".join(f"{v:.4f}" for v in g["post_ppl"]),
            "post48_ppl_each": "; ".join(f"{v:.4f}" for v in g["post48_ppl"]),
            "paired_post_ppl_rel_pct_vs_f32": float(np.median(per_post)) if per_post else np.nan,
            "paired_post48_ppl_rel_pct_vs_f32": float(np.median(per_post48)) if per_post48 else np.nan,
            "paired_post_ppl_rel_pct_mean": float(np.mean(per_post)) if per_post else np.nan,
            "paired_post48_ppl_rel_pct_mean": float(np.mean(per_post48)) if per_post48 else np.nan,
            "per_pair_rel_pct_post/post48": "; ".join(
                f"{a:.4f}/{b:.4f}" for a, b in zip(per_post, per_post48)),
            "pairing": "; ".join(pairs),
            "post_top1_gt_rate": g["post_top1_rate"].median(),
            "post_top1_gt_rate_each": "; ".join(f"{v:.4f}" for v in g["post_top1_rate"]),
            "convert_us_total": conv_med,
            "convert_ms_total": conv_med / 1000.0 if not pd.isna(conv_med) else np.nan,
            "convert_ms_min": conv_min / 1000.0 if not pd.isna(conv_min) else np.nan,
            "convert_ms_max": conv_max / 1000.0 if not pd.isna(conv_max) else np.nan,
            "convert_source": cost_source,
            "latency_rc": ";".join(str(int(x)) for x in lat["rc"].dropna()) if not lat.empty else "",
            "n_latency_ok": int(len(lat_ok)),
            "n_latency_total": int(len(lat)),
            "tpot_before_ms": lat_ok["tpot_before_ms"].median() if not lat_ok.empty else np.nan,
            "tpot_after_ms": lat_ok["tpot_after_ms"].median() if not lat_ok.empty else np.nan,
            "tpot_available": "yes" if not lat_ok.empty else
                                   ("no: all latency runs rc=1 (Socket offline)" if not lat.empty
                                    else "no latency run exists"),
            "note": "; ".join(notes),
        })

    out = pd.DataFrame(rows)
    out["_m"] = out["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    out["_p"] = out["shadow_kv_type"].map({p: i for i, p in enumerate(PREC_ORDER)})
    out = (out.sort_values(["_m", "depth_spec", "_p"]).drop(columns=["_m", "_p"])
              .reset_index(drop=True))
    return out, pd.DataFrame(pair_log)


# --------------------------------------------------------------------------- #
# lookups
# --------------------------------------------------------------------------- #


def mem_lookup(mem: pd.DataFrame):
    return {(r["cluster"], r["model"], int(r["seq_len"]), int(r["depth"]),
             r["shadow_kv_type"]): r for _, r in mem.iterrows()}


def pick(df: pd.DataFrame, model: str, prec: str):
    sel = df[(df["model"] == model) & (df["shadow_kv_type"] == prec)]
    return sel.iloc[0] if not sel.empty else None


# --------------------------------------------------------------------------- #
# figure 1 - shadow KV memory compression
# --------------------------------------------------------------------------- #


# (cluster, model, seq, depth, two-line compact tick)
# The tick is deliberately short and stacked on two lines: eight groups per
# panel leave only ~2 cm of horizontal pitch at this width, so anything wider
# than "Edge s1024 d2" would collide with its neighbour.
FIG1_GROUPS = [
    ("4x T4", "llama3.2-3b", 1024, 2, "3B\nT4 s1024 d2"),
    ("4x T4", "qwen3-8b", 1024, 2, "8B\nT4 s1024 d2"),
    ("4x T4", "qwen3-14b", 1024, 2, "14B\nT4 s1024 d2"),
    ("5-Node Edge", "llama3.2-3b", 512, 2, "3B\nEdge s512 d2"),
    ("5-Node Edge", "llama3.2-3b", 1024, 2, "3B\nEdge s1024 d2"),
    ("5-Node Edge", "qwen3-8b", 512, 2, "8B\nEdge s512 d2"),
    ("5-Node Edge", "qwen3-8b", 1024, 2, "8B\nEdge s1024 d2"),
    ("5-Node Edge", "qwen3-14b", 512, 1, "14B\nEdge s512 d1"),
]


def fig1(mem: pd.DataFrame) -> Path:
    """Shadow-KV compression and total-KV saving, T4 vs Edge."""
    idx = mem_lookup(mem)
    precs = ["f32", "q4", "q2"]
    width = 0.25
    offs = [-width, 0.0, width]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.6))
    ax_l, ax_r = axes

    xs = np.arange(len(FIG1_GROUPS))
    ticks, ratios = [], {}
    for i, (cluster, model, seq, depth, tick) in enumerate(FIG1_GROUPS):
        ticks.append(tick)
        rows = {p: idx[(cluster, model, seq, depth, p)] for p in precs}
        base_shadow = rows["f32"]["shadow_kv_mib"]
        base_total = rows["f32"]["total_kv_mib"]
        ratios[i] = {p: base_shadow / rows[p]["shadow_kv_mib"] for p in precs}

        for p, o in zip(precs, offs):
            h = rows[p]["shadow_kv_mib"]
            ax_l.bar(i + o, h, width * 0.92, color=COLOR[p], edgecolor="white",
                     linewidth=0.6, zorder=3)
            ax_l.annotate(f"{h:.1f}", (i + o, h), textcoords="offset points",
                          xytext=(0, 2.8), ha="center", va="bottom",
                          fontsize=7.7, color=C_INK)

        # compression label: lifted well clear of the "96.0"-style bar labels
        # (max-height based, so it stays put for both 24 MiB and 128 MiB groups)
        top = max(rows[p]["shadow_kv_mib"] for p in precs)
        ax_l.text(i + offs[0], top * 1.45,
                  f"{ratios[i]['q4']:.1f}\u00d7 / {ratios[i]['q2']:.1f}\u00d7",
                  ha="center", va="bottom", fontsize=7.5, color=C_INK,
                  fontweight="bold", zorder=5)
        for p, o in zip(precs, offs):
            prim = rows[p]["primary_kv_mib"]
            shad = rows[p]["shadow_kv_mib"]
            ax_r.bar(i + o, prim, width * 0.92, color=C_PRIMARY, edgecolor="white",
                     linewidth=0.6, zorder=3)
            ax_r.bar(i + o, shad, width * 0.92, bottom=prim, color=COLOR[p],
                     edgecolor="white", linewidth=0.6, zorder=3)
            total = prim + shad
            if p == "f32":
                ax_r.annotate(f"{total:.0f}", (i + o, total), textcoords="offset points",
                              xytext=(0, 2.8), ha="center", va="bottom",
                              fontsize=7.7, color=C_INK)
            else:
                # rotated single-line label: adjacent bars are only 0.25 apart,
                # so a horizontal "241\n-24.8 %" would collide with its neighbour
                ax_r.annotate(f"\u2212{100.0 * (1.0 - total / base_total):.1f}%",
                              (i + o, total), textcoords="offset points",
                              xytext=(0, 3.4), ha="center", va="bottom",
                              fontsize=7.5, color=C_INK, rotation=90)

    r1k, r512, r2k = ratios[0], ratios[3], ratios[6]
    box = (f"shadow-KV compression vs F32 shadow, Q4 / Q2\n"
           f"4x T4  seq 1024 : {r1k['q4']:.2f}\u00d7 / {r1k['q2']:.2f}\u00d7"
           f"     4x T4  seq 2048 : 6.10\u00d7 / 9.85\u00d7\n"
           f"Edge   seq 512    : {r512['q4']:.2f}\u00d7 / {r512['q2']:.2f}\u00d7"
           f"     Edge   seq 1024 : {r2k['q4']:.2f}\u00d7 / {r2k['q2']:.2f}\u00d7")
    ax_l.text(0.015, 0.985, box, transform=ax_l.transAxes, ha="left", va="top",
              fontsize=8.0, color=C_INK, family="DejaVu Sans Mono", linespacing=1.65,
              bbox=dict(boxstyle="round,pad=0.42", facecolor="white",
                        edgecolor="0.70", linewidth=0.7, alpha=0.96))

    ax_l.set_ylabel("Shadow KV footprint (MiB, cluster total)")
    ax_l.set_title("(a) Cost of one redundant copy: shadow KV only", pad=27)
    ax_r.set_ylabel("Total KV = primary + shadow (MiB, cluster total)")
    ax_r.set_title("(b) Total KV, with saving against the F32 shadow", pad=27)

    for ax in (ax_l, ax_r):
        ax.set_xticks(xs)
        ax.set_xticklabels(ticks, fontsize=7.5, linespacing=1.25)
        ax.set_xlim(-0.62, len(xs) - 0.38)
        ax.axvline(2.5, color="0.70", linestyle=(0, (2, 2)), linewidth=0.9, zorder=1)
        style_axes(ax)
        ax.text(1.0, 1.012, "4\u00d7 T4 (4 nodes)",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=9.2, color=CLUSTER_COL["4x T4"])
        ax.text(5.5, 1.012, "5-node heterogeneous Edge",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=9.2, color=CLUSTER_COL["5-Node Edge"])

    ax_l.set_ylim(0, 232)
    ax_r.set_ylim(0, 545)

    # Legend sits in its own band *below* the two-line tick labels, and the
    # axes bottom is raised so the tick labels, legend row and footnote block
    # each get a clear horizontal stripe with no shared rows.
    legend_band(fig, [Patch(facecolor=COLOR[p], edgecolor="white", label=LABEL[p])
                      for p in precs]
                + [Patch(facecolor=C_PRIMARY, edgecolor="white", label="Primary KV (F32)")],
                y=0.104, ncol=4)

    fig.suptitle("Package 2 \u00b7 Low-precision redundant (shadow) KV: Q4 / Q2 vs F32",
                 x=0.008, ha="left", fontsize=13.5, fontweight="bold", y=0.987)
    fig.text(0.008, 0.943,
             "Measured KV bytes, cluster summed: T4 rows added over nodes 0-3, Edge rows taken from the scope=sum row over 5 nodes.   "
             "Panel (a): labels above each group are Q4x / Q2x compression.   Panel (b): labels are \u2212% total KV vs the F32-shadow bar.",
             ha="left", va="bottom", fontsize=8.6, color=C_NOTE)

    footnote(fig, [
        f"The saving is capped by the fp32 block metadata and residual tail KIVI keeps inside every quantized copy, which is {idx[('4x T4', 'llama3.2-3b', 1024, 2, 'q4')]['meta_share_of_shadow_pct']:.1f} % of the shadow bytes for Q4 and {idx[('4x T4', 'llama3.2-3b', 1024, 2, 'q2')]['meta_share_of_shadow_pct']:.1f} % for Q2 at seq 1024; that share shrinks as the sequence grows, hence 6.10x / 9.85x at seq 2048.",
        "meta_and_residual_bytes is already inside shadow_kv_bytes (total_kv = primary + shadow), so it is not added again; it is reported separately in shadow_kv_memory_summary.csv.",
        "Total-KV saving is (1 - total_kv / total_kv_F32) per cell. It is smaller than the shadow saving because the F32 primary cache is unchanged, and it is bounded by primary : shadow.",
        "Edge 14B exists only at seq 512 / depth 1 (6 redundant copies); every other T4 cell is depth 2 (12 copies) and every other Edge cell is depth 2 (16 copies), so Edge totals exceed T4 totals at equal seq and depth.",
    ], y0=0.006, dy=0.0196, size=7.25)

    fig.subplots_adjust(left=0.050, right=0.995, top=0.850, bottom=0.232, wspace=0.148)
    path = FIG / "fig1_shadow_kv_memory_compression.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# figure 2 - coverage scaling
# --------------------------------------------------------------------------- #


def fig2(cov: pd.DataFrame) -> Path:
    """KV-only capacity per fixed spare budget, plus the whole-layer cap sweep."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.6, 8.2),
                                     gridspec_kw={"width_ratios": [1.0, 1.06]})

    # ---------------- (a) KV-only capacity at seq 1024 ----------------------
    # One redundant copy of one layer costs the same KV bytes in 3B / 8B / 14B
    # (all share kv-dim 1024), so capacity is a function of the budget, not of
    # the model; the model axis is covered by the pinned allocator box.
    precs = ["f32", "q4", "q2"]
    fb = cov[(cov["section"] == "fixed_kv_budget") & (cov["cluster"] == "4x T4") &
             (cov["seq_len"] == 1024) & (cov["model"] == "llama3.2-3b")]
    budgets = [16, 32, 64, 128]
    width = 0.25
    offs = [-width, 0.0, width]
    xs = np.arange(len(budgets))
    ticks = [f"{b} MiB" + ("\n(reported)" if b == 64 else "") for b in budgets]
    for i, b in enumerate(budgets):
        base_v = int(fb[(fb["budget_mib"] == b) &
                        (fb["shadow_kv_type"] == "f32")]["kv_layers_in_budget"].iloc[0])
        for p, o in zip(precs, offs):
            v = int(fb[(fb["budget_mib"] == b) &
                       (fb["shadow_kv_type"] == p)]["kv_layers_in_budget"].iloc[0])
            ax_l.bar(i + o, v, width * 0.90, color=COLOR[p], edgecolor="white",
                     linewidth=0.6, zorder=3, alpha=1.0 if b == 64 else 0.58)
            lab = f"{v}" if p == "f32" else f"{v}\n{v / base_v:.1f}\u00d7"
            ax_l.annotate(lab, (i + o, v), textcoords="offset points", xytext=(0, 2.8),
                          ha="center", va="bottom", fontsize=8.0, color=C_INK,
                          linespacing=1.05,
                          fontweight="bold" if p != "f32" else "normal")

    pinned = cov[cov["section"] == "pinned_allocator"]
    lines = ["4x T4 pinned-depth allocator check",
             "real run, alloc_ok=1, peak-node shadow KV"]
    for model, n_layers in (("llama3.2-3b", 24), ("qwen3-8b", 18), ("qwen3-14b", 30)):
        blk = pinned[pinned["model"] == model]
        v = {p: float(blk[blk["shadow_kv_type"] == p]["peak_node_shadow_kv_mb"].iloc[0])
             for p in precs}
        lines.append(f"{model_short(model):>4}  {n_layers:>2} layers  "
                     f"{v['f32']:5.1f} \u2192 {v['q4']:4.1f} \u2192 "
                     f"{v['q2']:3.1f} MB")
    ax_l.text(0.5, 0.985, "\n".join(lines), transform=ax_l.transAxes, ha="center",
              va="top", fontsize=7.5, color=C_INK, family="DejaVu Sans Mono",
              linespacing=1.6,
              bbox=dict(boxstyle="round,pad=0.46", facecolor="#f5f6f8",
                        edgecolor="0.66", linewidth=0.7, alpha=0.98))

    ax_l.set_ylabel("Redundant KV layer copies that fit the budget")
    ax_l.set_title("(a) KV-only layer capacity, seq 1024 (same for 3B / 8B / 14B)", pad=26)
    ax_l.set_xticks(xs)
    ax_l.set_xticklabels(ticks, fontsize=9.4, linespacing=1.2)
    ax_l.set_xlim(-0.62, len(xs) - 0.38)
    ax_l.set_ylim(0, 196)
    style_axes(ax_l)
    ax_l.annotate("64 MiB of spare KV buys 5.8\u00d7 more Q4 and 9.1\u00d7 more\n"
                  "Q2 redundant layer copies than an F32 shadow,\n"
                  "tracking the 5.82\u00d7 / 9.14\u00d7 per-copy compression",
                  xy=(2.10, 62.0), xytext=(0.02, 0.47), textcoords="axes fraction",
                  ha="left", va="bottom", fontsize=8.1, color=C_INK,
                  linespacing=1.55, zorder=8,
                  arrowprops=dict(arrowstyle="-|>", color="0.45", linewidth=0.9,
                                  shrinkA=4, shrinkB=4,
                                  connectionstyle="arc3,rad=-0.14"),
                  bbox=dict(boxstyle="round,pad=0.42", facecolor="white",
                            edgecolor="0.75", linewidth=0.7, alpha=0.97))

    # ---------------- (b) whole-layer cap sums across the budget ------------
    sweep = cov[cov["section"] == "planner_sweep"]
    series = {}
    for model in MODEL_ORDER:
        t4m = sweep[(sweep["cluster"] == "4x T4") & (sweep["model"] == model)]
        if not t4m.empty:
            d = {}
            for p, col in (("f32", "stage_cap_sum_f32"),
                           ("q4", "stage_cap_sum_mixed"),
                           ("q2", "stage_cap_sum_mixed")):
                g = t4m[t4m["shadow_kv_type"] == p].sort_values("budget_mib")
                d[p] = (g["budget_mib"].to_numpy(dtype=float), g[col].to_numpy(dtype=float))
            series[("4x T4", model)] = d
    for model in MODEL_ORDER:
        em = sweep[(sweep["cluster"] == "5-Node Edge") & (sweep["model"] == model)]
        # panel (b) is specified for Edge 3B / 8B; Edge 14B exists only at
        # seq 512 and its b2560 / b3072 cells died on nano1, so it is described
        # in the footnote instead of being plotted on a different seq basis.
        if em.empty or model == "qwen3-14b":
            continue
        d = {}
        for p in ("q4", "q2"):
            g = em[em["shadow_kv_type"] == p].sort_values("budget_mib")
            d[p] = (g["budget_mib"].to_numpy(dtype=float),
                    g["stage_cap_sum_mixed"].to_numpy(dtype=float))
            if p == "q4":
                d["f32"] = (g["budget_mib"].to_numpy(dtype=float),
                            g["stage_cap_sum_mixed_fp32_field"].to_numpy(dtype=float))
        series[("5-Node Edge", model)] = d

    # End-of-line labels. Placement is per series because a single global
    # offset put "Edge 8B" straight onto the T4 8B curve: both end near
    # x ~ 3-4 GiB, and the T4 8B segment rises right through that spot.
    # key -> (dx_pt, dy_pt, ha)
    LABEL_POS = {
        ("5-Node Edge", "qwen3-8b"): (-7, 7, "right"),   # up-left into whitespace
        ("4x T4", "qwen3-8b"): (8, -1, "left"),
        ("5-Node Edge", "llama3.2-3b"): (-7, 7, "right"),
    }
    label_x = 0
    for (cluster, model), d in series.items():
        mk = "o" if cluster == "4x T4" else "s"
        xf, yf = d["f32"]
        ax_r.plot(xf, yf, color=C_F32, linestyle=DOTTED, linewidth=1.4, marker=mk,
                  markersize=3.4, markerfacecolor="white", markeredgewidth=1.0, zorder=3)
        x4, y4 = d["q4"]
        ax_r.plot(x4, y4, color=C_Q4, linestyle="-", linewidth=2.1, marker=mk,
                  markersize=4.4, markerfacecolor=C_Q4, markeredgecolor="white",
                  markeredgewidth=0.8, zorder=5)
        x2, y2 = d["q2"]
        ax_r.plot(x2, y2, color=C_Q2, linestyle=DASHES, linewidth=1.55, marker=mk,
                  markersize=3.8, markerfacecolor="white", markeredgewidth=1.2, zorder=4)
        label_x = max(label_x, float(np.nanmax(np.r_[x4, x2, xf])))
        dx, dy, ha = LABEL_POS.get((cluster, model), (8, 1, "left"))
        ax_r.annotate(f"{'T4' if cluster == '4x T4' else 'Edge'} {model_short(model)}",
                      (x4[-1], float(y4[-1])), textcoords="offset points",
                      xytext=(dx, dy), ha=ha, va="center", fontsize=8.0,
                      color=CLUSTER_COL[cluster], fontweight="bold",
                      annotation_clip=False,
                      bbox=dict(boxstyle="round,pad=0.16", facecolor="white",
                                edgecolor="none", alpha=0.82))

    ax_r.set_xscale("log")
    ax_r.set_xlim(500, label_x * 2.05)
    ax_r.set_ylim(-3, 104)
    ax_r.set_xticks([512, 1024, 2048, 4096, 8192])
    ax_r.set_xticklabels(["512", "1024", "2048", "4096", "8192"])
    ax_r.set_xlabel("Spare-KV budget over the whole cluster (MiB, log scale)")
    ax_r.set_ylabel("Shadow layer slots, summed over all stages")
    ax_r.set_title("(b) Whole-layer (weights + KV) shadow_cap_mixed, stage sum", pad=26)
    style_axes(ax_r, ygrid=False)
    ax_r.yaxis.grid(True, color="0.88", linewidth=0.7)

    legend_band(fig, [
        Line2D([], [], color=C_F32, linestyle=DOTTED, linewidth=1.4,
               label="F32-priced cap (planner, fp32 field)"),
        Line2D([], [], color=C_Q4, linestyle="-", linewidth=2.1, label="Q4 mixed cap"),
        Line2D([], [], color=C_Q2, linestyle=DASHES, linewidth=1.55, label="Q2 mixed cap"),
        Line2D([], [], color="0.35", linestyle="none", marker="o", markersize=4.6,
               label="4x T4 cluster"),
        Line2D([], [], color="0.35", linestyle="none", marker="s", markersize=4.6,
               label="5-node Edge cluster"),
    ], y=0.108, ncol=5, size=8.4, columnspacing=1.4)
    # Precision legend for panel (a). Drawn as explicit swatches rather than a
    # titled legend box: a legend title is placed above the whole box and kept
    # colliding with the two-line "64 MiB / (reported)" tick, whereas this sits
    # strictly below the tick band.
    sw_y, sw_x0, sw_step = 0.212, 0.128, 0.062
    fig.text(sw_x0 - 0.012, sw_y, "panel (a) bar colours:", ha="right", va="center",
             fontsize=8.2, color=C_NOTE)
    for k, p in enumerate(precs):
        x = sw_x0 + k * sw_step
        fig.add_artist(Rectangle((x, sw_y - 0.0105), 0.0115, 0.021,
                                 transform=fig.transFigure, facecolor=COLOR[p],
                                 edgecolor="0.75", linewidth=0.5, zorder=5))
        fig.text(x + 0.0155, sw_y, LABEL[p], ha="left", va="center",
                 fontsize=8.4, color=C_INK)

    fig.suptitle("Package 2 \u00b7 Redundant KV capacity: what a fixed spare-KV budget buys",
                 x=0.008, ha="left", fontsize=13.5, fontweight="bold", y=0.987)
    fig.text(0.008, 0.945,
             "Left: measured per-copy KV bytes. Right: what the allocator reports when the same spare memory is priced at Q4 / Q2 instead of F32.",
             ha="left", va="bottom", fontsize=9, color=C_NOTE)

    footnote(fig, [
        "T4 planner_caps_all_stages prices every redundant layer at shape.kvFloatType = F32, which is what installAutoBoundaryDepths uses for automatic placement, so the mixed-precision saving does not by itself deepen the automatic plan.",
        "shadow_cap_mixed reports the exact mixed-precision capacity of the same spare memory; that headroom is real, and the T4 pinned-above-f32-cap runs convert it into 24 / 18 / 30 allocated redundant layers on 3B / 8B / 14B.",
        "Panel (b) includes layer weights, which dominate at these model sizes, so the Q4 and Q2 mixed curves nearly coincide; the KV-only capacity in panel (a) is where the 5.8x / 9.1x reduction appears.",
        "Edge qwen3-14b b3072 fails on all three arms (alloc-failed-on-node: nano1, 7.6 GiB physical RAM ceiling); at b2560 only the F32 arm dies while Q4 and Q2 complete, i.e. quantization turns a plan that did not fit into one that did. Both cells are excluded from panel (b).",
    ], y0=0.006, dy=0.0192, size=7.2)

    fig.subplots_adjust(left=0.047, right=0.978, top=0.842, bottom=0.268, wspace=0.17)
    path = FIG / "fig2_shadow_kv_coverage_scaling.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# figure 3 - T4 post-takeover quality
# --------------------------------------------------------------------------- #


def fig3(summary: pd.DataFrame, raw: pd.DataFrame) -> Path:
    """Post-takeover quality of Q4 / Q2 shadows against the F32 shadow, 4x T4."""
    precs = ["f32", "q4", "q2"]
    models = MODEL_ORDER
    width = 0.25
    offs = [-width, 0.0, width]
    xs = np.arange(len(models))
    ticks = [f"{model_short(m)}\nseq {int(pick(summary, m, 'f32')['seq_len'])}"
             for m in models]

    fig, axes = plt.subplots(1, 3, figsize=(16.4, 6.35))
    ax_a, ax_b, ax_c = axes

    # ---- (a) |dPPL| --------------------------------------------------------
    for i, model in enumerate(models):
        for p, o in zip(precs, offs):
            r = pick(summary, model, p)
            if r is None:
                continue
            v = float(r["abs_ppl_rel_pct_vs_s0_mean"])
            ax_a.bar(i + o, v, width * 0.92, color=COLOR[p], edgecolor="white",
                     linewidth=0.6, zorder=3)
            reps = raw[(raw["model"] == model) & (raw["shadow_kv_type"] == p)][
                "abs_ppl_rel_pct_vs_s0"].to_numpy()
            ax_a.scatter(np.full(len(reps), i + o), reps, s=17, facecolor="white",
                         edgecolor="#1a1a1a", linewidth=0.9, zorder=6)
            # label clears the hollow repeat dots (they sit at ~the bar top when
            # both repeats agree), so it is lifted past the marker radius
            ax_a.annotate(f"{v:.2f}", (i + o, max(v, float(np.max(reps)) if len(reps) else v)),
                          textcoords="offset points",
                          xytext=(0, 6.2), ha="center", va="bottom", fontsize=8.0,
                          color=C_INK)

    ax_a.set_ylabel("|$\\Delta$PPL| vs F32 shadow (%)")
    ax_a.set_title("(a) Perplexity drift after takeover", pad=24)
    ax_a.set_ylim(0, 13.6)
    ax_a.text(0.5, 0.975,
              "Q4 max 1.80 % (3B), Q2 max 8.89 % (3B)\n"
              "worst single repeat: Q2 9.92 % (3B)",
              transform=ax_a.transAxes, ha="center", va="top", fontsize=8.4,
              color=C_INK, linespacing=1.45,
              bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                        edgecolor="0.75", linewidth=0.7))

    # ---- (b) cosine + KL ---------------------------------------------------
    lo = 0.9955
    ax_b2 = ax_b.twinx()
    for i, model in enumerate(models):
        for p, o in zip(precs, offs):
            r = pick(summary, model, p)
            if r is None:
                continue
            v = float(r["logits_cosine_mean"])
            ax_b.bar(i + o, v - lo, width * 0.90, bottom=lo, color=COLOR[p],
                     edgecolor="white", linewidth=0.6, zorder=3)
            # value above the bar top: rotated text inside a 0.15-wide bar would
            # collide with the neighbouring bar, and a horizontal label at this
            # scale collides with the next label, so it goes above with a
            # vertical offset scaled to the tiny 0.9955-1.0018 range
            ax_b.annotate(f"{v:.4f}", (i + o, v), textcoords="offset points",
                          xytext=(0, 3.0), ha="center", va="bottom",
                          fontsize=6.9, color=COLOR[p], rotation=90)
    kl_x, kl_y = [], []
    for i, model in enumerate(models):
        for p, o in zip(precs, offs):
            r = pick(summary, model, p)
            if r is None:
                continue
            kl_x.append(i + o)
            kl_y.append(float(r["kl_vs_s0_mean"]))
    ax_b2.plot(kl_x, kl_y, color="#3a3a3a", linestyle=DOTTED, linewidth=1.1,
               marker="D", markersize=3.7, markerfacecolor="white",
               markeredgewidth=1.0, zorder=7)
    ax_b2.set_ylim(0, 0.0300)
    ax_b2.set_ylabel("KL divergence vs F32 shadow", color="0.25", fontsize=9.5)
    ax_b2.tick_params(labelsize=8, colors="0.25")
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color("0.55")

    ax_b.set_ylim(lo, 1.0018)
    ax_b.set_yticks([0.996, 0.997, 0.998, 0.999, 1.000])
    ax_b.set_ylabel("Logits cosine similarity vs F32 shadow")
    ax_b.set_title("(b) Logits agreement with the F32 shadow", pad=24)
    ax_b.text(0.5, 0.975,
              "per-arm mean: Q4 $\\geq$ 0.99962, Q2 $\\geq$ 0.99651\n"
              "worst single repeat: Q2 0.99642 (3B)",
              transform=ax_b.transAxes, ha="center", va="top", fontsize=8.4,
              color=C_INK, linespacing=1.45,
              bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                        edgecolor="0.75", linewidth=0.7))

    # ---- (c) top-1 agreement ----------------------------------------------
    lo_c = 85.0
    for i, model in enumerate(models):
        for p, o in zip(["q4", "q2"], [-width * 0.62, width * 0.62]):
            r = pick(summary, model, p)
            if r is None:
                continue
            v = 100.0 * float(r["top1_rate_mean"])
            ax_c.bar(i + o, v - lo_c, bottom=lo_c, width=width * 0.72, color=COLOR[p],
                     edgecolor="white", linewidth=0.6, zorder=3)
            reps = 100.0 * raw[(raw["model"] == model) &
                               (raw["shadow_kv_type"] == p)]["top1_rate"].to_numpy()
            ax_c.scatter(np.full(len(reps), i + o), reps, s=17, facecolor="white",
                         edgecolor="#1a1a1a", linewidth=0.9, zorder=6)
            ax_c.annotate(f"{v:.1f}", (i + o, max(v, float(np.max(reps)) if len(reps) else v)),
                          textcoords="offset points",
                          xytext=(0, 6.2), ha="center", va="bottom", fontsize=8.0,
                          color=C_INK)
    ax_c.axhline(100.0, color=C_F32, linestyle=(0, (3, 2)), linewidth=1.2, zorder=2)
    ax_c.text(0.5, 0.975,
              "per-arm mean: Q4 98.4 - 100 %, Q2 92.9 - 96.8 %\n"
              "axis starts at 85 %; hollow dots = individual repeats",
              transform=ax_c.transAxes, ha="center", va="top", fontsize=8.4,
              color=C_INK, linespacing=1.45,
              bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                        edgecolor="0.75", linewidth=0.7))
    ax_c.set_ylim(lo_c, 106.5)
    ax_c.set_yticks([85, 90, 95, 100])
    ax_c.set_ylabel("Top-1 agreement vs F32 shadow (%)")
    ax_c.set_title("(c) Top-1 next-token agreement", pad=24)

    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(ticks, fontsize=9.2, linespacing=1.2)
        ax.set_xlim(-0.62, len(xs) - 0.38)
        style_axes(ax)

    legend_band(fig, [Patch(facecolor=COLOR[p], edgecolor="white", label=LABEL[p])
                      for p in precs]
                + [Line2D([], [], color="#3a3a3a", linestyle=DOTTED, linewidth=1.1,
                          marker="D", markersize=3.7, markerfacecolor="white",
                          label="KL divergence (panel b, right axis)")],
                y=0.085, ncol=4, size=8.4)

    fig.suptitle("Package 2 \u00b7 4\u00d7 T4 post-takeover quality: Q4 / Q2 shadow KV vs the F32 shadow",
                 x=0.008, ha="left", fontsize=13.5, fontweight="bold", y=0.982)
    fig.text(0.008, 0.928,
             "SIGKILL mid-decode, resume from the shadow copy; every metric is computed against the F32 shadow of the same run (rc = -15 is the expected kill).",
             ha="left", va="bottom", fontsize=9, color=C_NOTE)

    footnote(fig, [
        "3B and 8B run at seq 1024, 14B at seq 512; 2 repeats per arm, 63 (3B, 8B) and 47 (14B) post-takeover positions scored per repeat.",
        "The ranges quoted on the panels are per-arm means across the 2 repeats, which is what the package specification reports; the worst single repeat is slightly outside them in two places (Q2 cosine 0.99642, Q2 top-1 92.06 % on 3B) and the hollow dots show those points.",
        "T4 top1_rate is agreement with the F32 shadow logits, unlike the Edge CSV whose post_top1_rate is ground-truth corpus next-token match.",
        "Q4 and Q2 keep the same F32 primary KV; only the redundant copy promoted during takeover is quantized, so the F32 bar is the same run's unquantized shadow.",
    ], y0=0.006, dy=0.0208, size=7.3)

    fig.subplots_adjust(left=0.043, right=0.955, top=0.812, bottom=0.262, wspace=0.325)
    path = FIG / "fig3_t4_takeover_quality.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# figure 4 - Edge paired quality + promotion cost
# --------------------------------------------------------------------------- #


FIG4_GROUPS = [
    ("3B\n3,0;0,3", "llama3.2-3b", "3,0;0,3;0,0;0,0"),
    ("8B\n5,0;0,5", "qwen3-8b", "5,0;0,5;0,0;0,0"),
    ("8B\n10,0;0,0", "qwen3-8b", "10,0;0,0;0,0;0,0"),
    ("14B\n10,0;0,0", "qwen3-14b", "10,0;0,0;0,0;0,0"),
]


def fig4(edge_summary: pd.DataFrame, t4_summary: pd.DataFrame) -> Path:
    """Paired Edge quality, plus promotion cost on T4 / CUDA / Vulkan+CUDA."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16.6, 7.9),
                                     gridspec_kw={"width_ratios": [1.0, 1.12]})

    # ---------------- (a) paired dPPL ---------------------------------------
    slot_w = 0.19
    slots = [("q4", "post", -1.5 * slot_w), ("q4", "post48", -0.5 * slot_w),
             ("q2", "post", 0.5 * slot_w), ("q2", "post48", 1.5 * slot_w)]
    for i, (_lab, model, spec) in enumerate(FIG4_GROUPS):
        for prec, win, off in slots:
            sel = edge_summary[(edge_summary["model"] == model) &
                               (edge_summary["depth_spec"] == spec) &
                               (edge_summary["shadow_kv_type"] == prec)]
            if sel.empty:
                continue
            col = ("paired_post_ppl_rel_pct_vs_f32" if win == "post"
                   else "paired_post48_ppl_rel_pct_vs_f32")
            v = float(sel[col].iloc[0])
            if pd.isna(v):
                continue
            ax_a.bar(i + off, v, slot_w * 0.88, color=COLOR[prec],
                     edgecolor="white", linewidth=0.6, zorder=3,
                     hatch="///" if win == "post48" else None,
                     alpha=0.98 if win == "post" else 0.70)
            ax_a.annotate(f"{v:+.1f}", (i + off, v), textcoords="offset points",
                          xytext=(0, 2.6 if v >= 0 else -2.6), ha="center",
                          va="bottom" if v >= 0 else "top", fontsize=7.6, color=C_INK)

    ax_a.axhline(0.0, color="0.30", linewidth=0.9, zorder=4)
    ax_a.set_xticks(np.arange(len(FIG4_GROUPS)))
    ax_a.set_xticklabels([g[0] for g in FIG4_GROUPS], fontsize=9.2, linespacing=1.25)
    ax_a.set_xlim(-0.62, len(FIG4_GROUPS) - 0.38)
    ax_a.set_ylim(-10.8, 17.0)
    ax_a.set_ylabel("Paired $\\Delta$PPL vs the F32 shadow of the same split (%)")
    ax_a.set_title("(a) Paired perplexity change, Edge takeover", pad=26)
    style_axes(ax_a)
    ax_a.text(0.5, 0.975,
              "Each Q4/Q2 run is paired with the F32 run sharing its model,\n"
              "depth_spec, split_pos and pre_n - not the CSV's unpaired column",
              transform=ax_a.transAxes, ha="center", va="top", fontsize=8.2,
              color=C_INK, linespacing=1.45,
              bbox=dict(boxstyle="round,pad=0.38", facecolor="white",
                        edgecolor="0.75", linewidth=0.7))

    # ---------------- (b) promotion cost ------------------------------------
    rows = [
        ("4x T4 \u00b7 3B", "t4", "llama3.2-3b", ""),
        ("4x T4 \u00b7 8B", "t4", "qwen3-8b", ""),
        ("4x T4 \u00b7 14B", "t4", "qwen3-14b", ""),
        ("Edge 14B \u00b7 nx1 CUDA", "edge", "qwen3-14b", "10,0;0,0;0,0;0,0"),
        ("Edge 8B \u00b7 nx1 CUDA", "edge", "qwen3-8b", "10,0;0,0;0,0;0,0"),
        ("Edge 8B \u00b7 rog Vulkan path", "edge", "qwen3-8b", "5,0;0,5;0,0;0,0"),
        ("Edge 3B \u00b7 rog Vulkan path", "edge", "llama3.2-3b", "3,0;0,3;0,0;0,0"),
    ]
    ys = np.arange(len(rows))
    h = 0.25
    poff = {"f32": -h, "q4": 0.0, "q2": h}
    missing = []

    for yi, (_lab, kind, model, spec) in enumerate(rows):
        for prec in ("f32", "q4", "q2"):
            med = vmin = vmax = None
            if kind == "t4":
                r = pick(t4_summary, model, prec)
                if r is None:
                    continue
                med = float(r["takeover_latency_ms_median"])
                vmin = float(r["takeover_latency_ms_min"])
                vmax = float(r["takeover_latency_ms_max"])
            else:
                if prec == "f32":
                    continue
                sel = edge_summary[(edge_summary["model"] == model) &
                                   (edge_summary["depth_spec"] == spec) &
                                   (edge_summary["shadow_kv_type"] == prec)]
                if sel.empty or pd.isna(sel["convert_ms_total"].iloc[0]):
                    missing.append((_lab, prec))
                    continue
                med = float(sel["convert_ms_total"].iloc[0])
                vmin = float(sel["convert_ms_min"].iloc[0])
                vmax = float(sel["convert_ms_max"].iloc[0])
            ax_b.barh(yi + poff[prec], med, height=h * 0.84, color=COLOR[prec],
                      edgecolor="white", linewidth=0.6, zorder=3, alpha=0.95)
            if vmax > vmin * 1.03:
                ax_b.plot([vmin, vmax], [yi + poff[prec]] * 2, color=C_INK,
                          linewidth=1.0, zorder=6, solid_capstyle="butt")
                for x in (vmin, vmax):
                    ax_b.plot([x, x], [yi + poff[prec] - h * 0.24,
                                       yi + poff[prec] + h * 0.24],
                              color=C_INK, linewidth=1.0, zorder=6)
            lab = f"{med:.1f} ms" if med < 100 else f"{med / 1000:.2f} s"
            ax_b.annotate(lab, (vmax if vmax else med, yi + poff[prec]),
                          textcoords="offset points", xytext=(7, 0), ha="left",
                          va="center", fontsize=8.0, color=C_INK)

    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([r[0] for r in rows], fontsize=8.7)
    ax_b.set_ylim(-0.60, len(rows) - 0.40)
    ax_b.invert_yaxis()
    ax_b.set_xscale("log")
    ax_b.set_xlim(6.0, 14000)
    ax_b.set_xticks([10, 30, 100, 300, 1000, 3000])
    ax_b.set_xticklabels(["10 ms", "30 ms", "100 ms", "300 ms", "1 s", "3 s"])
    ax_b.set_xlabel("Promotion (shadow \u2192 F32) conversion latency, log scale")
    ax_b.set_title("(b) What the promotion costs: T4 vs CUDA-only vs Vulkan+CUDA Edge", pad=26)
    style_axes(ax_b, ygrid=False)
    ax_b.xaxis.grid(True, color="0.88", linewidth=0.7)
    ax_b.axvline(1000.0, color="0.62", linestyle=(0, (2, 2)), linewidth=0.9, zorder=1)
    ax_b.axhline(2.5, color="0.80", linewidth=0.8, zorder=1)

    ax_b.text(0.985, 0.955,
              "4x T4: 10.4 - 71.9 ms   |   nx1 CUDA-only: 15.5 - 36.8 ms\n"
              "rog Vulkan path: 1.79 - 3.05 s",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=7.9,
              color=C_INK, linespacing=1.5,
              bbox=dict(boxstyle="round,pad=0.40", facecolor="white",
                        edgecolor="0.75", linewidth=0.7))
    if missing:
        ax_b.text(0.012, 0.012,
                  "no conversion recorded: " + ", ".join(f"{m} {p.upper()}" for m, p in missing),
                  transform=ax_b.transAxes, ha="left", va="bottom", fontsize=7.6,
                  color=C_NOTE)

    legend_band(fig, [
        Patch(facecolor=COLOR["q4"], edgecolor="white", label="Q4 \u00b7 post-takeover"),
        Patch(facecolor=COLOR["q2"], edgecolor="white", label="Q2 \u00b7 post-takeover"),
        Patch(facecolor="white", edgecolor="0.5", hatch="///", label="post-48-token window"),
        Patch(facecolor=COLOR["f32"], edgecolor="white", label="F32 (no conversion)"),
        Line2D([], [], color=C_INK, linewidth=1.0, label="whisker = min-max over runs"),
    ], y=0.122, ncol=5, size=8.3, columnspacing=1.5)

    fig.suptitle("Package 2 \u00b7 5-node heterogeneous Edge: paired takeover quality and promotion cost",
                 x=0.008, ha="left", fontsize=13.5, fontweight="bold", y=0.983)
    fig.text(0.008, 0.930,
             "Panel (a) pairs within identical depth_spec and split_pos; the raw post_ppl_rel_pct_vs_f32 column compares different depth_spec values and is not used.",
             ha="left", va="bottom", fontsize=9, color=C_NOTE)

    footnote(fig, [
        "Edge conversion cost comes from the rc=0 quality runs for every arm, so CUDA-only and Vulkan+CUDA are measured the same way: 14B and 8B on nx1 convert 10 layers in 15.5-36.8 ms, the Vulkan path converts 6 layers in 1.79-3.05 s.",
        "All Edge qwen3-14b latency runs ended rc=1 (Socket offline), so no 14B TPOT pair exists; its quality runs still promoted all 10 redundant layers on nx1, which is what panel (b) shows.",
        "Edge post_top1_rate is ground-truth corpus next-token match, not agreement with F32: 3B is 31.25 % and 14B 39.58 % on every arm, while 8B lands anywhere in 33.3-39.6 % because only 48 positions are scored, so the spread is sampling noise on the corpus, not a quantization effect.",
    ], y0=0.006, dy=0.0200, size=7.25)

    fig.subplots_adjust(left=0.052, right=0.980, top=0.838, bottom=0.202, wspace=0.295)
    path = FIG / "fig4_edge_takeover_quality_and_cost.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #


def main() -> int:
    ANA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    mem = build_memory_summary()
    n1 = write_csv(mem, ANA / "shadow_kv_memory_summary.csv")

    cov = build_coverage_summary(mem)
    n2 = write_csv(cov, ANA / "shadow_kv_coverage_summary.csv")

    t4_summary, t4_raw = build_t4_takeover_summary()
    n3 = write_csv(t4_summary, ANA / "t4_takeover_summary.csv")

    edge_summary, pair_log = build_edge_paired_summary()
    n4 = write_csv(edge_summary, ANA / "edge_takeover_paired_summary.csv")

    p1 = fig1(mem)
    p2 = fig2(cov)
    p3 = fig3(t4_summary, t4_raw)
    p4 = fig4(edge_summary, t4_summary)

    print("\n=== analysis CSVs ===")
    for name, n, frame in (
        ("shadow_kv_memory_summary.csv", n1, mem),
        ("shadow_kv_coverage_summary.csv", n2, cov),
        ("t4_takeover_summary.csv", n3, t4_summary),
        ("edge_takeover_paired_summary.csv", n4, edge_summary),
    ):
        print(f"  {name:38s} {n:4d} rows x {frame.shape[1]:2d} cols")
    print(f"  coverage sections: {dict(cov['section'].value_counts().sort_index())}")

    print("\n=== figures ===")
    for p in (p1, p2, p3, p4):
        print(f"  {p.name:50s} {p.stat().st_size / 1024.0:9.1f} KiB")

    print("\n=== paired Edge deltas (audit) ===")
    if not pair_log.empty:
        cols = ["model", "shadow_kv_type", "repeat", "baseline_repeat", "pre_n",
                "post_rel_pct", "post48_rel_pct", "raw_unpaired_post_rel_pct",
                "raw_unpaired_post48_rel_pct"]
        print(pair_log[cols].to_string(index=False, float_format=lambda x: f"{x:9.3f}"))

    print("\n=== 64 MiB KV-only capacity ===")
    fb = cov[(cov["section"] == "fixed_kv_budget") & (cov["budget_mib"] == 64)]
    print(fb[["cluster", "model", "seq_len", "depth", "shadow_kv_type",
              "per_copy_kv_mib", "kv_layers_in_budget", "kv_capacity_gain_vs_f32"]]
          .to_string(index=False, float_format=lambda x: f"{x:8.3f}"))

    print("\n=== headline checks ===")
    for model in MODEL_ORDER:
        for prec in ("q4", "q2"):
            r = pick(t4_summary, model, prec)
            if r is None:
                continue
            print(f"  T4 {model_short(model):>3} {prec}: |dPPL| mean "
                  f"{r['abs_ppl_rel_pct_vs_s0_mean']:6.3f}%  cos mean "
                  f"{r['logits_cosine_mean']:.6f}  top1 mean "
                  f"{100 * r['top1_rate_mean']:6.2f}%  "
                  f"takeover {r['takeover_latency_ms_min']:.1f}-"
                  f"{r['takeover_latency_ms_max']:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
