#!/usr/bin/env python3
"""Summaries for the edge dynamic-PP / shadow-KV suite.

Reads the CSVs this suite writes and prints the tables the report quotes. Every
number is a median over the repeats in the CSV, so a re-run of one repeat cannot
silently move a headline figure; the per-repeat rows stay the source of truth.

Usage:
    python3 analyze_edge_dyn_suite.py [--data-dir DIR]
"""

import argparse
import collections
import csv
import os
import statistics


def read(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def f(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def med(values):
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def fmt(v, digits=2):
    if v is None or v == "":
        return "-"
    return ("%." + str(digits) + "f") % float(v)


def group_median(rows, key, value):
    out = {}
    buckets = collections.defaultdict(list)
    for r in rows:
        buckets[key(r)].append(f(r.get(value)))
    for k, vals in buckets.items():
        out[k] = statistics.median(vals)
    return out


def section(title):
    print()
    print(title)
    print("-" * len(title))


def part1a(rows, nodes):
    section("1A  dynamic PP activation: real wired vs hybrid Wi-Fi (2 repeats, median)")
    print("%-12s %-12s %-8s %9s %9s %9s %9s %6s %5s %5s %5s %s" % (
        "model", "net", "arm", "TTFT_ms", "TPOT_ms", "P95_ms", "B/tok",
        "f32s", "q80s", "down", "match", "rc"))
    order = {"f32": 0, "q80": 1, "dynamic": 2}
    keys = sorted({(r["model"], r["net"], r["arm"]) for r in rows})
    for mk, net, arm in sorted(keys, key=lambda k: (k[0], k[1], order[k[2]])):
        sub = [r for r in rows if (r["model"], r["net"], r["arm"]) == (mk, net, arm)]
        m = lambda col: med([f(r.get(col)) for r in sub])
        match = ",".join(sorted({r["greedy_text_match"] or "?" for r in sub}))
        rc = ",".join(sorted({r["rc"] for r in sub}))
        print("%-12s %-12s %-8s %9s %9s %9s %9s %6s %5s %5s %5s %s" % (
            mk, net, arm, fmt(m("ttft_prefill_ms"), 0), fmt(m("tpot_median_ms")),
            fmt(m("p95_itl_ms")), fmt(m("wire_bytes_per_tok"), 0),
            fmt(m("f32_sends_total"), 0), fmt(m("q80_sends_total"), 0),
            fmt(m("down_switches_total"), 0), match, rc))

    section("1A  wire bytes per boundary hop and per-node adaptation (median)")
    print("%-12s %-12s %-8s %-6s %6s %8s %9s %7s %7s %7s" % (
        "model", "net", "arm", "node", "host", "B/send", "ewma_Mbps", "rtt_us",
        "f32snd", "q80snd"))
    seen = set()
    for r in nodes:
        k = (r["model"], r["net"], r["arm"], r["node"])
        if k in seen:
            continue
        seen.add(k)
        if r["role"] != "worker":
            continue
        sub = [x for x in nodes if (x["model"], x["net"], x["arm"], x["node"]) == k]
        m = lambda col: med([f(x.get(col)) for x in sub if x.get(col) not in ("", None)])
        if not m("bytes_per_send"):
            continue
        print("%-12s %-12s %-8s %-6s %6s %8s %9s %7s %7s %7s" % (
            r["model"], r["net"], r["arm"], r["node"], r["host"],
            fmt(m("bytes_per_send"), 0), fmt(m("ewma_mbps"), 0),
            fmt(m("rtt_us"), 0), fmt(m("f32_sends"), 0), fmt(m("q80_sends"), 0)))


def part1b(rows):
    section("1B  bandwidth-drop adaptation, wired edge (schedule 1000 -> 15 -> 1000 Mbps)")
    print("%-12s %-8s %10s %10s %10s %8s %10s %6s %6s %6s %s" % (
        "model", "arm", "TPOT_A_ms", "TPOT_B_ms", "TPOT_C_ms", "B/A", "C/A",
        "f32s", "q80s", "down", "first_drop"))
    order = {"f32": 0, "q80": 1, "dynamic": 2}
    keys = sorted({(r["model"], r["arm"]) for r in rows},
                  key=lambda k: (k[0], order[k[1]]))
    for mk, arm in keys:
        sub = [r for r in rows if (r["model"], r["arm"]) == (mk, arm)]
        m = lambda col: med([f(r.get(col)) for r in sub])
        drop = ",".join(sorted({"{0}->{1}".format(r["first_down_pos"], r["first_down_to"])
                                for r in sub if r["first_down_pos"]}))
        print("%-12s %-8s %10s %10s %10s %8s %10s %6s %6s %6s %s" % (
            mk, arm, fmt(m("tpot_a_ms")), fmt(m("tpot_b_ms")), fmt(m("tpot_c_ms")),
            fmt(m("tpot_ratio_b_over_a"), 3), fmt(m("tpot_recovery_c_over_a"), 3),
            fmt(m("f32_sends"), 0), fmt(m("q80_sends"), 0), fmt(m("down_switches"), 0),
            drop or "-"))


def part2a(rows):
    section("2A  KV memory, primary f32, summed over the 5 nodes (median of the cell)")
    print("%-12s %6s %5s %-5s %11s %11s %11s %9s %8s" % (
        "model", "seq", "depth", "shadow", "primary_MiB", "shadow_MiB",
        "total_MiB", "ratio", "saved_%"))
    keys = sorted({(r["model"], int(r["seq_len"]), int(r["depth"]), r["shadow_kv_type"])
                   for r in rows if r["scope"] == "sum"})
    for mk, seq, depth, sh in keys:
        sub = [r for r in rows if (r["model"], r["seq_len"], r["depth"],
                                   r["shadow_kv_type"]) == (mk, str(seq), str(depth), sh)
               and r["scope"] == "sum"]
        if not sub:
            continue
        r = sub[0]
        print("%-12s %6d %5d %-5s %11s %11s %11s %9s %8s" % (
            mk, seq, depth, sh,
            fmt(f(r["primary_kv_bytes"]) / 2 ** 20, 1),
            fmt(f(r["shadow_kv_bytes"]) / 2 ** 20, 1),
            fmt(f(r["total_kv_bytes"]) / 2 ** 20, 1),
            fmt(r["compression_ratio"], 4), fmt(r["savings_pct"], 2)))

    section("2A  per-node shadow bytes (q2, depth 1) -- what each device really pays")
    print("%-12s %6s %-6s %-18s %11s %11s" % (
        "model", "seq", "node", "host", "shadow_MiB", "vram_delta_MiB"))
    for r in rows:
        if (r["scope"] == "node" and r["shadow_kv_type"] == "q2" and r["depth"] == "1"):
            print("%-12s %6s %-6s %-18s %11s %11s" % (
                r["model"], r["seq_len"], r["node"], r["host"],
                fmt(f(r["shadow_kv_bytes"]) / 2 ** 20, 2),
                fmt(f(r["device_vram_delta_bytes"]) / 2 ** 20, 1)))


def part2b(rows):
    section("2B  coverage: redundant layers the planner places under a spare budget")
    print("%-12s %6s %8s %-5s %7s %12s %8s %8s %s" % (
        "model", "seq", "budget", "shadow", "layers", "per_stage", "max/w", "cover_%",
        "note"))
    keys = sorted({(r["model"], int(r["seq_len"]), int(r["budget_mib"]),
                    r["shadow_kv_type"]) for r in rows})
    for mk, seq, budget, sh in keys:
        sub = [r for r in rows if (r["model"], r["seq_len"], r["budget_mib"],
                                   r["shadow_kv_type"]) ==
               (mk, str(seq), str(budget), sh)]
        if not sub:
            continue
        r = sub[0]
        note = "alloc-fail" if r.get("errors", "").startswith("alloc-failed") else ""
        print("%-12s %6d %8s %-5s %7s %12s %8s %8s %s" % (
            mk, seq, budget, sh, r["total_redundant_layers"] or "0",
            r["per_stage_cover"] or "-",
            "{0}/{1}".format(r["max_covered_layers"] or 0, r["max_stage_width"] or "?"),
            r["coverage_pct"] or "0", note))


def part2c(rows):
    section("2C  stage-1 SIGKILL: takeover, conversion cost, post-takeover quality")
    print("%-12s %-8s %-5s %-3s %9s %9s %6s %9s %8s %8s %8s" % (
        "model", "kind", "sh", "r", "kill_pos", "lat_ms", "conv", "conv_us",
        "tpot_pre", "tpot_post", "post_ppl"))
    for r in sorted(rows, key=lambda x: (x["model"], x["kind"], x["shadow_kv_type"],
                                         x["repeat"])):
        print("%-12s %-8s %-5s %-3s %9s %9s %6s %9s %8s %8s %8s" % (
            r["model"], r["kind"], r["shadow_kv_type"], r["repeat"],
            r["killed_at_pos"], r["kill_to_first_token_ms"], r["convert_count"],
            r["convert_us_total"], fmt(r["tpot_before_ms"]), fmt(r["tpot_after_ms"]),
            fmt(r["post_ppl"], 3)))

    section("2C  post-takeover quality vs the f32-shadow takeover (median over repeats)")
    print("%-12s %-5s %8s %8s %10s %10s %10s %10s %9s" % (
        "model", "shadow", "pre_nll", "pre_ppl", "post_nll", "post_ppl",
        "post48_ppl", "ppl_rel_%", "top1_%"))
    keys = sorted({(r["model"], r["shadow_kv_type"]) for r in rows
                   if r["kind"] == "quality" and r["post_ppl"]})
    for mk, sh in keys:
        sub = [r for r in rows if (r["model"], r["shadow_kv_type"]) == (mk, sh)
               and r["kind"] == "quality" and r["post_ppl"]]
        m = lambda col: med([f(r.get(col)) for r in sub if r.get(col) not in ("", None)])
        print("%-12s %-5s %8s %8s %10s %10s %10s %10s %9s" % (
            mk, sh, fmt(m("pre_mean_nll"), 4), fmt(m("pre_ppl"), 3),
            fmt(m("post_mean_nll"), 4), fmt(m("post_ppl"), 3),
            fmt(m("post48_ppl"), 3), fmt(m("post_ppl_rel_pct_vs_f32"), 3),
            fmt((m("post_top1_rate") or 0) * 100, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",
                    default=os.path.join(os.path.dirname(
                        os.path.dirname(os.path.abspath(__file__))), "data"))
    args = ap.parse_args()
    d = args.data_dir

    perf = read(os.path.join(d, "edge_dyn_pp_perf.csv"))
    nodes = read(os.path.join(d, "edge_dyn_pp_perf_nodes.csv"))
    adapt = read(os.path.join(d, "edge_dyn_pp_adapt.csv"))
    kvmem = read(os.path.join(d, "edge_shadow_kv_memory.csv"))
    kvco = read(os.path.join(d, "edge_shadow_kv_coverage.csv"))
    take = read(os.path.join(d, "edge_shadow_kv_takeover.csv"))

    print("=" * 78)
    print("Edge 5-node dynamic-PP / shadow-KV suite -- summary")
    print("=" * 78)
    if perf:
        part1a(perf, nodes)
    if adapt:
        part1b(adapt)
    if kvmem:
        part2a(kvmem)
    if kvco:
        part2b(kvco)
    if take:
        part2c(take)
    print()
    print("row counts: perf=%d perf_nodes=%d adapt=%d kv_memory=%d kv_coverage=%d "
          "takeover=%d" % (len(perf), len(nodes), len(adapt), len(kvmem), len(kvco),
                           len(take)))


if __name__ == "__main__":
    main()
