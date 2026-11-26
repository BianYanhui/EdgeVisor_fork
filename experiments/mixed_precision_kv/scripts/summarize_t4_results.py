#!/usr/bin/env python3
"""Roll the Part A / Part B CSVs up into the tables the report quotes.

Reads only what the measurement scripts already wrote; it never launches the
binary. Every number it prints is either a direct CSV value or an aggregate of
repeated runs, so the report can be regenerated without touching the GPUs.

Usage:
    python3 summarize_t4_results.py            # human-readable digest
    python3 summarize_t4_results.py --json     # machine-readable digest
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_common as C

GROUP_ORDER = ("G0", "G1", "G2", "G3")


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def num(value, default=None):
    if value in ("", None):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Part A: compression
# ---------------------------------------------------------------------------

def compression_digest():
    rows = read_csv(os.path.join(C.DATA_DIR, "t4_memory_matrix.csv"))
    out = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        key = (row["model"], row["group"], int(row["seq_len"]),
               int(row["shadow_depth_requested"]))
        rec = out.setdefault(key, {"total": 0, "fp32": 0, "nodes": 0,
                                   "shadow": 0, "primary": 0, "meta": 0,
                                   "delta": 0, "peak": 0})
        rec["total"] += int(row["total_kv_bytes"])
        rec["fp32"] += int(row["fp32_equiv_bytes"])
        rec["shadow"] += int(row["shadow_kv_bytes"])
        rec["primary"] += int(row["primary_kv_bytes"])
        rec["meta"] += int(row["meta_and_residual_bytes"])
        rec["delta"] += int(row["device_vram_delta_bytes"])
        rec["peak"] = max(rec["peak"], int(row["peak_vram_mib"]))
        rec["nodes"] += 1
    table = []
    for key in sorted(out):
        rec = out[key]
        model, group, seq, depth = key
        ratio = rec["total"] / float(rec["fp32"]) if rec["fp32"] else None
        table.append({
            "model": model, "group": group, "seq_len": seq, "depth": depth,
            "primary_kv_type": C.GROUPS[group][0],
            "shadow_kv_type": C.GROUPS[group][1],
            "nodes": rec["nodes"],
            "total_kv_bytes": rec["total"],
            "fp32_equiv_bytes": rec["fp32"],
            "compression_ratio": round(ratio, 5) if ratio else None,
            "savings_pct": round(100.0 * (1.0 - ratio), 3) if ratio else None,
            "shadow_kv_bytes": rec["shadow"],
            "meta_and_residual_bytes": rec["meta"],
            "device_vram_delta_bytes": rec["delta"],
            "peak_vram_mib": rec["peak"],
        })
    return table


# ---------------------------------------------------------------------------
# Part A: depth
# ---------------------------------------------------------------------------

def depth_digest():
    rows = read_csv(os.path.join(C.DATA_DIR, "t4_max_shadow_depth.csv"))
    table = []
    for row in rows:
        table.append({
            "model": row["model"], "group": row["group"],
            "seq_len": int(row["seq_len"]),
            "budget_gib": float(row["budget_gib"]),
            "planner_shadow_cap_stage0_mixed": num(row.get("planner_shadow_cap_stage0_mixed")),
            "planner_caps_all_stages": row.get("planner_caps_all_stages", ""),
            "planner_shadow_ratio": num(row.get("planner_shadow_ratio")),
            "max_depth_ok": num(row.get("max_depth_ok")),
            "saturates_at_depth": num(row.get("saturates_at_depth")),
            "shadow_layers_at_max": num(row.get("shadow_layers_at_max")),
            "kv_shadow_bytes_at_max": num(row.get("kv_shadow_bytes_at_max")),
            "peak_vram_mib_at_max": row.get("peak_vram_mib_at_max", ""),
            "binding_constraint": row.get("binding_constraint", ""),
        })
    return table


# ---------------------------------------------------------------------------
# Part B: latency
# ---------------------------------------------------------------------------

def perf_digest():
    """Per (model, group, config): mean/median/std over the repeats."""
    rows = [r for r in read_csv(os.path.join(C.DATA_DIR, "t4_perf_runs.csv"))
            if r.get("rc") == "0"]
    groups = {}
    for row in rows:
        key = (row["model"], row["group"], int(row["seq_len"]),
               int(row["shadow_depth"]))
        groups.setdefault(key, []).append(row)
    metrics = ("ttft_prefill_ms", "ttft_with_load_ms", "tpot_ms", "tpot_median_ms",
               "tpot_exec_ms", "decode_tok_s", "decode_tok_s_exec",
               "p95_itl_ms", "p95_itl_arrival_ms", "p99_itl_ms",
               "per_tok_stage_sum_ms", "prefill_tokens", "decode_tokens")
    table = []
    for key in sorted(groups):
        model, group, seq, depth = key
        items = groups[key]
        rec = {"model": model, "group": group, "seq_len": seq, "depth": depth,
               "primary_kv_type": C.GROUPS[group][0],
               "shadow_kv_type": C.GROUPS[group][1],
               "repeats": len(items)}
        for m in metrics:
            vals = [num(r.get(m)) for r in items]
            vals = [v for v in vals if v is not None]
            rec[m + "_mean"] = round(C.mean(vals), 3) if vals else None
            rec[m + "_median"] = round(C.median(vals), 3) if vals else None
            rec[m + "_std"] = round(C.stdev(vals), 3) if vals else None
        table.append(rec)
    return table


def perf_deltas(table):
    """Percentage change of each group against G0 on the same config."""
    by_cfg = {}
    for rec in table:
        by_cfg.setdefault((rec["model"], rec["seq_len"], rec["depth"]), {})[rec["group"]] = rec
    out = []
    for key in sorted(by_cfg):
        groups = by_cfg[key]
        base = groups.get("G0")
        if not base:
            continue
        for group in GROUP_ORDER:
            rec = groups.get(group)
            if not rec or group == "G0":
                continue
            def pct(field):
                a, b = num(base.get(field)), num(rec.get(field))
                if a is None or b is None or a == 0:
                    return None
                return round(100.0 * (b - a) / a, 2)
            out.append({
                "model": key[0], "seq_len": key[1], "depth": key[2],
                "group": group,
                "tpot_pct_vs_G0": pct("tpot_ms_mean"),
                "p95_itl_pct_vs_G0": pct("p95_itl_ms_mean"),
                "ttft_prefill_pct_vs_G0": pct("ttft_prefill_ms_mean"),
                "ttft_load_pct_vs_G0": pct("ttft_with_load_ms_mean"),
            })
    return out


# ---------------------------------------------------------------------------
# Part B: KV op timing
# ---------------------------------------------------------------------------

def ops_digest():
    rows = [r for r in read_csv(os.path.join(C.DATA_DIR, "t4_op_timing.csv"))
            if r.get("node")]
    groups = {}
    for row in rows:
        key = (row["model"], row["group"], int(row["seq_len"]),
               int(row["shadow_depth"]))
        rec = groups.setdefault(key, {
            "model": key[0], "group": key[1], "seq_len": key[2], "depth": key[3],
            "primary_kv_type": row["primary_kv_type"],
            "shadow_kv_type": row["shadow_kv_type"],
            "nodes": 0, "shift_primary_us": 0, "shift_shadow_us": 0,
            "kv_att_us": 0, "shadow_compute_us": 0, "attempted": 0,
            "completed": 0, "convert_count": 0, "convert_us": 0,
            "ready_rates": [],
        })
        rec["nodes"] += 1
        for src, dst in (("kv_shift_primary_us", "shift_primary_us"),
                         ("kv_shift_shadow_us", "shift_shadow_us"),
                         ("kv_att_us", "kv_att_us"),
                         ("shadow_compute_us", "shadow_compute_us"),
                         ("shadow_attempted", "attempted"),
                         ("shadow_completed", "completed"),
                         ("convert_count", "convert_count"),
                         ("convert_us", "convert_us")):
            v = num(row.get(src))
            if v is not None:
                rec[dst] += int(v)
        rr = num(row.get("shadow_ready_rate"))
        if rr is not None:
            rec["ready_rates"].append(rr)
    table = []
    for key in sorted(groups):
        rec = groups[key]
        total = rec["shift_primary_us"] + rec["shift_shadow_us"] + rec["kv_att_us"]
        table.append({
            "model": rec["model"], "group": rec["group"], "seq_len": rec["seq_len"],
            "depth": rec["depth"],
            "primary_kv_type": rec["primary_kv_type"],
            "shadow_kv_type": rec["shadow_kv_type"],
            "nodes": rec["nodes"],
            "kv_shift_primary_us": rec["shift_primary_us"],
            "kv_shift_shadow_us": rec["shift_shadow_us"],
            "kv_att_us": rec["kv_att_us"],
            "shadow_compute_us": rec["shadow_compute_us"],
            "shadow_attempted": rec["attempted"],
            "shadow_completed": rec["completed"],
            "shadow_ready_rate": (round(rec["completed"] / float(rec["attempted"]), 5)
                                  if rec["attempted"] else None),
            "shadow_ready_rate_min": (round(min(rec["ready_rates"]), 5)
                                      if rec["ready_rates"] else None),
            "shadow_compute_per_attempted_us": (
                round(rec["shadow_compute_us"] / float(rec["attempted"]), 2)
                if rec["attempted"] else None),
            "shadow_compute_share_pct": (
                round(100.0 * rec["shadow_compute_us"] /
                      float(total + rec["shadow_compute_us"]), 2)
                if (total + rec["shadow_compute_us"]) else None),
            "convert_count": rec["convert_count"],
            "convert_us": rec["convert_us"],
        })
    return table


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render(digest):
    lines = []
    comp = digest["compression"]
    lines.append("== Part A: KV compression (4 nodes summed) ==")
    lines.append("%-13s %-3s %-6s %-3s %-9s %-8s %s" % (
        "model", "grp", "seq", "dep", "ratio", "saved%", "peakVRAM_MiB"))
    for rec in comp:
        if rec["depth"] != 2:
            continue
        lines.append("%-13s %-3s %-6d %-3d %-9s %-8s %d" % (
            rec["model"], rec["group"], rec["seq_len"], rec["depth"],
            "{0:.4f}".format(rec["compression_ratio"]),
            "{0:.2f}".format(rec["savings_pct"]), rec["peak_vram_mib"]))
    lines.append("")

    dep = digest["depth"]
    lines.append("== Part A: max shadow depth under a fixed budget ==")
    lines.append("%-13s %-3s %-6s %-6s %-9s %-7s %s" % (
        "model", "grp", "seq", "budget", "max_depth", "layers", "binding"))
    for rec in dep:
        lines.append("%-13s %-3s %-6d %-6.1f %-9s %-7s %s" % (
            rec["model"], rec["group"], rec["seq_len"], rec["budget_gib"],
            rec["max_depth_ok"], rec["shadow_layers_at_max"],
            rec["binding_constraint"]))
    lines.append("")

    perf = digest["perf"]
    lines.append("== Part B: latency (mean of repeats, ms) ==")
    lines.append("%-13s %-3s %-6s %-3s %-10s %-10s %-8s %-8s %-8s" % (
        "model", "grp", "seq", "dep", "TTFT_pre", "TTFT_load", "TPOT",
        "P95 ITL", "tok/s"))
    for rec in perf:
        lines.append("%-13s %-3s %-6d %-3d %-10s %-10s %-8s %-8s %-8s" % (
            rec["model"], rec["group"], rec["seq_len"], rec["depth"],
            fmt(rec["ttft_prefill_ms_mean"]), fmt(rec["ttft_with_load_ms_mean"]),
            fmt(rec["tpot_ms_mean"]), fmt(rec["p95_itl_ms_mean"]),
            fmt(rec["decode_tok_s_mean"])))
    lines.append("")

    deltas = digest["deltas"]
    lines.append("== Part B: change vs G0 (%) ==")
    lines.append("%-13s %-6s %-3s %-3s %-10s %-10s %-10s" % (
        "model", "seq", "dep", "grp", "TPOT", "P95 ITL", "TTFT_pre"))
    for rec in deltas:
        lines.append("%-13s %-6d %-3d %-3s %-10s %-10s %-10s" % (
            rec["model"], rec["seq_len"], rec["depth"], rec["group"],
            fmt(rec["tpot_pct_vs_G0"]), fmt(rec["p95_itl_pct_vs_G0"]),
            fmt(rec["ttft_prefill_pct_vs_G0"])))
    lines.append("")

    ops = digest["ops"]
    lines.append("== Part B: KV op timing (all 4 nodes summed, synced run) ==")
    lines.append("%-13s %-3s %-6s %-10s %-10s %-10s %-9s %-7s" % (
        "model", "grp", "seq", "shift_pri", "shift_sha", "shadow_cmp",
        "ready", "%of win"))
    for rec in ops:
        lines.append("%-13s %-3s %-6d %-10d %-10d %-10d %-9s %-7s" % (
            rec["model"], rec["group"], rec["seq_len"],
            rec["kv_shift_primary_us"], rec["kv_shift_shadow_us"],
            rec["shadow_compute_us"], fmt(rec["shadow_ready_rate"]),
            fmt(rec["shadow_compute_share_pct"])))
    return "\n".join(lines)


def fmt(value, digits=2):
    if value is None:
        return "-"
    return ("{0:." + str(digits) + "f}").format(value)


def build_digest():
    comp = compression_digest()
    dep = depth_digest()
    perf = perf_digest()
    return {
        "compression": comp,
        "depth": dep,
        "perf": perf,
        "deltas": perf_deltas(perf),
        "ops": ops_digest(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true",
                    help="print the digest as JSON instead of a table")
    ap.add_argument("--out", default=None,
                    help="also write the digest to this path (JSON)")
    args = ap.parse_args()
    digest = build_digest()
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(digest, fh, indent=2)
        print("wrote {0}".format(args.out))
    if args.json:
        print(json.dumps(digest, indent=2))
    else:
        print(render(digest))


if __name__ == "__main__":
    main()
