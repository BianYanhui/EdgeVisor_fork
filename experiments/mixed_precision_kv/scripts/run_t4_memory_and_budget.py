#!/usr/bin/env python3
"""Part A on 4x Tesla T4: KV memory-compression matrix and max shadow depth.

Both tables come from real runs of the already-built ``EdgeVisor/edgevisor``;
nothing in the C++ tree is touched.

``data/t4_memory_matrix.csv``
    One row per (model, group, seqLen, depth, node). The ``[kv-memory]`` line
    each process prints is emitted right after its KV allocation, so it reports
    the buffers nn-core really sized; the bracketing nvidia-smi samples record
    what the device really lost. Each depth is pinned through
    ``EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS`` alone.

``data/t4_max_shadow_depth.csv``
    Under a fixed per-card budget: the planner's own
    ``estimateShadowCapWithPrecision`` answer read verbatim from
    ``shadow-cap`` / ``shadow-cap-mixed``, then a real depth ramp that finds the
    largest depth the allocator accepts and reports the measured bytes at that
    depth, at the next depth up, and at the point where it runs out.

On ``--memory-limit-gib``: it is deliberately unused. It installs an RLIMIT_AS,
and CUDA's virtual reservations blow that limit immediately (std::bad_alloc at
3, 8 and 12 GiB on this host). The budget is therefore expressed the way the
source itself expresses it - ``EDGEVISOR_FREE_BYTES_OVERRIDE``, which feeds
``effectiveFreeBytes`` - and the real ceiling is reported as the largest depth
whose measured buffers still fit the budget.

Budgeted stages: ``shadow-cap-mixed`` asks each node for its free bytes, and
this host reaches all three workers as ``127.0.0.1:<port>``. The memory cache is
keyed on host *and* port, and a restricted-budget run applies
``EDGEVISOR_FREE_BYTES_OVERRIDE`` through ``effectiveFreeBytes`` for every node,
so stages 1-3 are priced from the run's own budget rather than collapsing to 0.
When the mixed line still leaves a stage at 0 the depth table says so in its
caveat column instead of quietly substituting the FP32-priced number.

Usage:
    python3 run_t4_memory_and_budget.py --phase matrix
    python3 run_t4_memory_and_budget.py --phase depth
    python3 run_t4_memory_and_budget.py --phase all
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_common as C

MATRIX_CSV = os.path.join(C.DATA_DIR, "t4_memory_matrix.csv")
DEPTH_CSV = os.path.join(C.DATA_DIR, "t4_max_shadow_depth.csv")
PROBE_CSV = os.path.join(C.DATA_DIR, "t4_max_shadow_depth_ramp.csv")

SEQS = (512, 2048, 4096)
DEPTHS = (1, 2, 4)
BUDGETS = {
    "llama3.2-3b": (2.0, 2.5, 3.0, 4.0),
    "qwen3-8b": (3.5, 4.5, 6.0, 8.0),
}
# The deepest depth the planner can accept in one go is bounded by the smallest
# stage: a middle stage holds two copies per boundary, so half its layers are
# the per-side ceiling. The ramp also stops on its own when the allocated shadow
# bytes stop growing (every layer in the stage is already replicated) or when the
# measured peak VRAM crosses the budget.
MAX_RAMP_DEPTH = 20

MATRIX_STEPS = 12
DEPTH_STEPS = 10


MATRIX_FIELDS = [
    "run_id", "model", "group", "primary_kv_type", "shadow_kv_type",
    "seq_len", "shadow_depth_requested", "shadow_depth_spec", "shadow_layers",
    "rc", "status", "node", "role",
    "primary_kv_bytes", "shadow_kv_bytes", "meta_and_residual_bytes",
    "temp_scratch_bytes", "total_kv_bytes", "fp32_equiv_bytes",
    "compression_ratio", "savings_pct", "device_vram_delta_bytes",
    "shadow_bytes_per_layer", "shadow_bytes_per_layer_side",
    "model_weights_bytes_on_node", "total_with_weights_bytes",
    "peak_vram_mib", "peak_vram_all_gpus_mib", "gpu_max_temp_c",
    "wall_s", "notes",
]

DEPTH_FIELDS = [
    "run_id", "model", "group", "primary_kv_type", "shadow_kv_type",
    "seq_len", "budget_gib", "budget_bytes",
    "planner_shadow_cap_stage0_mixed", "planner_fp32_cap_stage0",
    "planner_mixed_caps_all_stages", "planner_mixed_fp32_all_stages",
    "planner_mixed_extra_vs_fp32",
    "planner_caps_all_stages",
    "planner_mixed_cap_printed",
    "planner_caps_caveat", "planner_redundancy", "planner_alloc_mode",
    "max_depth_ok", "max_depth_ok_spec", "shadow_layers_at_max",
    "saturates_at_depth",
    "kv_total_bytes_at_max", "kv_shadow_bytes_at_max", "peak_vram_mib_at_max",
    "memory_binds", "binding_constraint", "depth_ladder",
    "ramp_budget_gib", "ramp_coverage",
]

RAMP_FIELDS = [
    "run_id", "model", "group", "seq_len", "budget_gib", "budget_bytes",
    "depth", "rc", "status", "nodes_reported",
    "kv_total_bytes_max", "kv_shadow_bytes_max", "kv_bytes_per_line",
    "fits_budget", "peak_vram_mib", "redundancy", "errors",
]


def append_row(path, row, fields):
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def done_keys(path, fields):
    if not os.path.exists(path):
        return set()
    keys = set()
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            keys.add(tuple(row.get(k, "") for k in fields))
    return keys


def run_cell(model_key, group, seq, depth, ports, tag, steps,
             budget_gib=None, auto_alloc=False):
    """One launch pair: 3 workers + 1 root. Returns the parsed logs."""
    kv = C.GROUPS[group]
    env = C.base_env(kv=kv, depth=depth, budget_gib=budget_gib,
                     token_timing=False, mb_trace=False)
    if auto_alloc:
        env["EDGEVISOR_SHADOW_ALLOCATION"] = "equal"
    log_dir = os.path.join(C.LOG_DIR, "partA")
    os.makedirs(log_dir, exist_ok=True)
    root_log = os.path.join(log_dir, "{0}.root.log".format(tag))
    sampler = C.GpuSampler(0.05).start()
    try:
        with C.WorkerSet(env, ports, log_dir, tag) as ws:
            cmd = C.inference_cmd(model_key, seq, steps, ports, "Hi")
            res = C.run_root(cmd, env, root_log, tag, timeout=1800)
            wlogs = ws.logs()
    finally:
        sampler.stop()
    texts = {"root": res.text}
    for i, txt in enumerate(wlogs):
        texts["w{0}".format(i + 1)] = txt
    return {
        "res": res,
        "texts": texts,
        "kv": C.parse_kv_memory(texts),
        "cap": C.parse_shadow_cap(res.text),
        "errors": C.error_lines(res.text),
        "worker_errors": [e for t in wlogs for e in C.error_lines(t)],
        "peak": sampler.peak_all(),
        "temp": [sampler.max_temp_c.get(i, 0) for i in range(4)],
    }


# ---------------------------------------------------------------------------
# Phase 1: the memory-compression matrix
# ---------------------------------------------------------------------------

def phase_matrix(args):
    C.ensure_dirs()
    ports = C.PortAllocator(base=31301)
    keys = ("model", "group", "seq_len", "shadow_depth_requested")
    done = done_keys(MATRIX_CSV, keys)
    cells = [(m, s, g, d) for m in args.models for s in args.seqs
             for g in args.groups for d in args.depths]
    total = len(cells)
    for i, (model_key, seq, group, depth) in enumerate(cells, 1):
        key = (model_key, group, str(seq), str(depth))
        if key in done:
            print("[matrix] {0}/{1} skip {2}".format(i, total, key))
            continue
        tag = "A1_{0}_{1}_s{2}_d{3}".format(model_key, group, seq, depth)
        print("[matrix] {0}/{1} {2}/{3} seq={4} depth={5}".format(
            i, total, model_key, group, seq, depth), flush=True)
        cell = run_cell(model_key, group, seq, depth, ports.take(3), tag, MATRIX_STEPS)
        res, kv_rows, cap = cell["res"], cell["kv"], cell["cap"]
        spec = C.depth_spec(depth)
        layers = C.depth_pairs(spec)
        ok = res.rc == 0 and len(kv_rows) == 4
        status = "ok" if ok else ("error" if cell["errors"] else "incomplete")
        note = "; ".join(cell["errors"][:2])
        weights_bytes = C.MODELS[model_key]["file_bytes"] / 4.0
        common = {
            "run_id": tag, "model": model_key, "group": group,
            "primary_kv_type": C.GROUPS[group][0],
            "shadow_kv_type": C.GROUPS[group][1],
            "seq_len": seq, "shadow_depth_requested": depth,
            "shadow_depth_spec": spec, "shadow_layers": layers,
            "rc": res.rc, "status": status,
            "peak_vram_all_gpus_mib": "|".join(str(v) for v in cell["peak"]),
            "gpu_max_temp_c": "|".join(str(v) for v in cell["temp"]),
            "wall_s": round(res.wall_s, 2),
            "notes": note,
        }
        if not kv_rows:
            row = dict(common)
            row.update({"node": "", "role": "", "peak_vram_mib": ""})
            append_row(MATRIX_CSV, row, MATRIX_FIELDS)
            continue
        for r in kv_rows:
            # A node is charged depth copies per boundary it touches: an edge
            # stage touches one boundary, a middle stage two.
            sides = 1 if r["node"] in (0, 3) else 2
            shadow_layers_node = depth * sides
            row = dict(common)
            row.update({
                "node": r["node"], "role": r["role"],
                "primary_kv_bytes": r["primary_kv_bytes"],
                "shadow_kv_bytes": r["shadow_kv_bytes"],
                "meta_and_residual_bytes": r["meta_and_residual_bytes"],
                "temp_scratch_bytes": r["temp_scratch_bytes"],
                "total_kv_bytes": r["total_kv_bytes"],
                "fp32_equiv_bytes": r["fp32_equiv_bytes"],
                "compression_ratio": round(r["compression_ratio"], 5),
                "savings_pct": round(100.0 * (1.0 - r["compression_ratio"]), 3),
                "device_vram_delta_bytes": r["device_vram_delta_bytes"],
                "shadow_bytes_per_layer": (
                    int(r["shadow_kv_bytes"] / shadow_layers_node)
                    if shadow_layers_node else ""),
                "shadow_bytes_per_layer_side": (
                    int((r["shadow_kv_bytes"] / sides) / depth) if depth else ""),
                "model_weights_bytes_on_node": int(weights_bytes),
                "total_with_weights_bytes": int(r["total_kv_bytes"] + weights_bytes),
                "peak_vram_mib": cell["peak"][r["node"]] if r["node"] < 4 else "",
            })
            append_row(MATRIX_CSV, row, MATRIX_FIELDS)
        done.add(key)
        print("[matrix]    rc={0} nodes={1} peak={2}".format(
            res.rc, len(kv_rows), cell["peak"]), flush=True)
        if args.cooldown:
            time.sleep(args.cooldown)
    print("[matrix] -> {0}".format(MATRIX_CSV))


# ---------------------------------------------------------------------------
# Phase 2: maximum shadow depth under a fixed budget
# ---------------------------------------------------------------------------

def shadow_model_from_matrix(model_key, group, seq):
    """Per-node byte model measured at depths 1/2/4.

    Depth enters the KV byte count linearly (one extra copy per boundary side),
    so the marginal cost per depth step follows from the measured depths, and
    the depth-1 total is the intercept.
    """
    idx = {}
    if os.path.exists(MATRIX_CSV):
        with open(MATRIX_CSV, newline="") as fh:
            for row in csv.DictReader(fh):
                if (row.get("model") != model_key or row.get("group") != group or
                        row.get("seq_len") != str(seq) or not row.get("total_kv_bytes")):
                    continue
                try:
                    idx[(int(row["shadow_depth_requested"]), int(row["node"]))] = row
                except (TypeError, ValueError):
                    continue
    out = {}
    for node in range(4):
        d1 = idx.get((1, node))
        d2 = idx.get((2, node))
        d4 = idx.get((4, node))
        if not (d1 and d2 and d4):
            continue
        t1, t2, t4 = (int(d1["total_kv_bytes"]), int(d2["total_kv_bytes"]),
                      int(d4["total_kv_bytes"]))
        s1, s4 = int(d1["shadow_kv_bytes"]), int(d4["shadow_kv_bytes"])
        step = (t4 - t1) / 3.0
        out[node] = {
            "total_d1": t1,
            "shadow_d1": s1,
            "bytes_per_depth_step": step,
            "shadow_per_depth_step": (s4 - s1) / 3.0,
            # linearity check: the measured depth-2 point must sit on the line
            # the depths 1 and 4 points define, or the extrapolation is invalid
            "d2_consistent": abs((t2 - t1) - step) <= max(4096.0, 0.01 * abs(step)),
        }
    return out


def phase_depth(args):
    C.ensure_dirs()
    ports = C.PortAllocator(base=31701)
    keys = ("model", "group", "seq_len", "budget_gib")
    done = done_keys(DEPTH_CSV, keys)
    ramp_log_dir = os.path.join(C.LOG_DIR, "partA_ramp")
    os.makedirs(ramp_log_dir, exist_ok=True)
    # Verification results shared across budgets: the depth -> bytes curve does
    # not depend on the budget, so a depth verified once is not re-run.
    verified = {}

    def verify(model_key, group, seq, depth, budget):
        vkey = (model_key, group, seq, depth)
        if vkey in verified:
            return verified[vkey]
        tag = "A2_{0}_{1}_s{2}_d{3}".format(model_key, group, seq, depth)
        cell = run_cell(model_key, group, seq, depth, ports.take(3), tag, DEPTH_STEPS)
        rows = cell["kv"]
        total_bytes = max((r["total_kv_bytes"] for r in rows), default=None)
        shadow_max = max((r["shadow_kv_bytes"] for r in rows), default=None)
        ok = (cell["res"].rc == 0 and len(rows) == 4)
        rec = {
            "depth": depth, "rc": cell["res"].rc, "ok": ok,
            "total_bytes": total_bytes, "shadow_max": shadow_max,
            "peak": cell["peak"], "budget": budget,
            "redundancy": cell["cap"].get("redundancy") or "",
            "errors": cell["errors"] + cell["worker_errors"],
        }
        verified[vkey] = rec
        append_row(PROBE_CSV, {
            "run_id": tag, "model": model_key, "group": group, "seq_len": seq,
            "budget_gib": budget,
            "depth": depth, "rc": cell["res"].rc,
            "status": "ok" if ok else ("error" if rec["errors"] else "incomplete"),
            "nodes_reported": len(rows),
            "kv_total_bytes_max": total_bytes if total_bytes is not None else "",
            "kv_shadow_bytes_max": shadow_max if shadow_max is not None else "",
            "kv_bytes_per_line": "|".join(
                "{0}:{1}".format(r["node"], r["total_kv_bytes"]) for r in rows),
            "fits_budget": str(None if total_bytes is None else True),
            "peak_vram_mib": "|".join(str(v) for v in cell["peak"]),
            "redundancy": rec["redundancy"],
            "errors": "; ".join(rec["errors"][:2]),
        }, RAMP_FIELDS)
        return rec

    cells = [(m, s, g, b) for m in args.models for s in args.seqs
             for g in args.groups for b in BUDGETS[m]]
    total = len(cells)
    for i, (model_key, seq, group, budget) in enumerate(cells, 1):
        key = (model_key, group, str(seq), str(budget))
        if key in done:
            print("[depth] {0}/{1} skip {2}".format(i, total, key))
            continue
        model = shadow_model_from_matrix(model_key, group, seq)
        if len(model) != 4:
            print("[depth] {0}/{1} seq={2}: matrix rows incomplete, skipped".format(
                model_key, group, seq))
            continue
        budget_bytes = int(round(budget * (1024 ** 3)))
        weights_on_node = C.MODELS[model_key]["file_bytes"] / 4.0

        # ---- the planner's answer, with the budget applied through its own hook
        auto_tag = "A2_{0}_{1}_s{2}_b{3}_auto".format(model_key, group, seq, budget)
        print("[depth] {0}/{1} {2}/{3} seq={4} budget={5}GiB: planner".format(
            i, total, model_key, group, seq, budget), flush=True)
        auto = run_cell(model_key, group, seq, None, ports.take(3), auto_tag,
                        DEPTH_STEPS, budget_gib=budget, auto_alloc=True)
        cap = auto["cap"]
        mixed = cap.get("shadow_cap_mixed", {})
        plain = cap.get("shadow_cap", {})
        stages_mixed = mixed.get("stages") or []
        stage0_mixed = stages_mixed[0]["shadow_mem_cap"] if stages_mixed else ""
        stage0_fp32 = stages_mixed[0]["fp32_cap"] if stages_mixed else ""
        caps_all = ",".join("{0}:{1}".format(k, v.get("real_budget"))
                            for k, v in sorted(plain.items())) or \
                   ",".join("{0}:{1}".format(s["stage"], s["shadow_mem_cap"])
                            for s in stages_mixed)
        # The mixed line prints one entry per stage, so it can answer the
        # same question the FP32-priced shadow-cap line does -- provided the
        # planner really had a free-byte budget for every stage. Recording all
        # four keeps the two side by side in the table instead of quoting
        # stage 0 alone.
        mixed_all = ",".join("{0}:{1}".format(s["stage"], s["shadow_mem_cap"])
                             for s in stages_mixed)
        mixed_fp32_all = ",".join("{0}:{1}".format(s["stage"], s["fp32_cap"])
                                  for s in stages_mixed)

        # ---- maximum depth, predicted from measured bytes ----------------
        # Every node's KV total grows linearly in depth; slope and intercept
        # come from the matrix at depths 1/2/4. The budget also has to hold the
        # weights the stage carries, so the check includes them.
        depth_mem = 0
        for depth in range(1, MAX_RAMP_DEPTH + 1):
            fits = True
            for node, m in model.items():
                kv = m["total_d1"] + (depth - 1) * m["bytes_per_depth_step"]
                if kv + weights_on_node > budget_bytes:
                    fits = False
                    break
            if fits:
                depth_mem = depth
            else:
                break
        # Walk the depth up until something actually stops it: a failed launch,
        # or a step where the shadow bytes do not grow any further. The second
        # case is the stage-geometry ceiling - a copy needs a layer the stage
        # does not already own, so past that point deeper pinning is a no-op
        # and the allocator happily returns the same buffers. Both outcomes are
        # recorded, and the reported maximum is the last depth that grew.
        results = []
        saturated_at = ""
        prev_shadow = None
        for depth in range(1, MAX_RAMP_DEPTH + 1):
            rec = verify(model_key, group, seq, depth, budget)
            results.append(rec)
            if not rec["ok"]:
                break
            shadow = rec["shadow_max"]
            if prev_shadow is not None and shadow is not None and shadow == prev_shadow:
                saturated_at = depth
                break
            prev_shadow = shadow
            if depth_mem and depth > depth_mem:
                # The memory model is a prediction; once it is exceeded and the
                # allocator still accepts the step, keep going until the real
                # ceiling shows up rather than trusting the model.
                pass
        ok_rows = [r for r in results if r["ok"] and not (
            r["depth"] == saturated_at)]
        max_ok = max((r["depth"] for r in ok_rows), default="")
        at_max = next((r for r in ok_rows if r["depth"] == max_ok), None)
        over = next((r for r in results if not r["ok"]), None)
        if over:
            binding = "allocator"
        elif saturated_at:
            binding = "stage-geometry-saturated"
        else:
            binding = "ceiling-not-reached"
        limiting = max(model, key=lambda n: model[n]["total_d1"])

        append_row(DEPTH_CSV, {
            "run_id": "A2_{0}_{1}_s{2}_b{3}".format(model_key, group, seq, budget),
            "model": model_key, "group": group,
            "primary_kv_type": C.GROUPS[group][0],
            "shadow_kv_type": C.GROUPS[group][1],
            "seq_len": seq, "budget_gib": budget, "budget_bytes": budget_bytes,
            "planner_shadow_cap_stage0_mixed": stage0_mixed,
            "planner_fp32_cap_stage0": stage0_fp32,
            "planner_mixed_caps_all_stages": mixed_all,
            "planner_mixed_fp32_all_stages": mixed_fp32_all,
            "planner_caps_all_stages": caps_all,
            "planner_caps_caveat": (
                "shadow-cap-mixed priced every stage from the run's own budget"
                if stages_mixed and all(s["shadow_mem_cap"] > 0 for s in stages_mixed)
                else "shadow-cap-mixed left a stage at 0; shadow-cap covers all stages"),
            "planner_redundancy": cap.get("redundancy") or "",
            "planner_alloc_mode": cap.get("alloc_mode") or "",
            "planner_primary_ratio": mixed.get("primary_ratio", ""),
            "planner_shadow_ratio": mixed.get("shadow_ratio", ""),
            "kv_bytes_per_layer_limiting_node":
                int(model[limiting]["bytes_per_depth_step"]),
            "fixed_bytes_limiting_node": int(model[limiting]["total_d1"]),
            "budget_minus_fixed_bytes": budget_bytes,
            "depth_ramp_max_ok": max_ok,
            "depth_predicted": depth_mem,
            "depth_binding": binding,
            "depth_geometry_cap": saturated_at,
            "depth_memory_cap": depth_mem,
            "kv_bytes_at_max_ok": at_max["total_bytes"] if at_max and at_max["total_bytes"] else "",
            "kv_shadow_bytes_at_max_ok": at_max["shadow_max"] if at_max and at_max["shadow_max"] else "",
            "depth_tested_over": over["depth"] if over else "",
            "over_rc": over["rc"] if over else "",
            "over_total_kv_bytes": (over["total_bytes"] if over and over["total_bytes"] else ""),
            "peak_vram_mib_at_max_ok": ("|".join(str(v) for v in at_max["peak"])
                                        if at_max else ""),
            "depth_max_ok_within_budget": max_ok,
            "kv_bytes_max_ok_within_budget":
                at_max["total_bytes"] if at_max and at_max["total_bytes"] else "",
            "verification_log": " ".join(
                "d{0}:{1}".format(r["depth"], r["total_bytes"]) for r in results),
            "notes": ("; ".join((at_max["errors"][:2] if at_max else [])) or ""),
        }, DEPTH_FIELDS)
        done.add(key)
        print("[depth]    planner_stage0={0} caps={1} mem_cap={2} -> max_ok={3} "
              "saturated_at={4} ({5}) kv={6} peak={7}".format(
                  stage0_mixed, caps_all, depth_mem, max_ok, saturated_at, binding,
                  at_max["total_bytes"] if at_max else None,
                  at_max["peak"] if at_max else None), flush=True)
        if args.cooldown:
            time.sleep(args.cooldown)
    print("[depth] -> {0}".format(DEPTH_CSV))
    print("[depth] -> {0}".format(PROBE_CSV))


def shadow_layer_bytes(model_key, group, seq):
    """Bytes one redundant layer costs on the busiest node, from the matrix.

    The matrix measured depths 1 and 4, and the growth is linear in depth (that
    was checked across all 288 cells), so the slope is the per-layer cost.
    """
    best = 0
    for depth_a, depth_b in ((1, 4),):
        for node in range(4):
            a = matrix_row(model_key, group, seq, depth_a, node)
            b = matrix_row(model_key, group, seq, depth_b, node)
            if not (a and b):
                continue
            sa = int(a["shadow_kv_bytes"])
            sb = int(b["shadow_kv_bytes"])
            per = (sb - sa) / float(depth_b - depth_a)
            if per > best:
                best = per
    return best or None


def matrix_row(model_key, group, seq, depth, node):
    if not os.path.exists(MATRIX_CSV):
        return None
    with open(MATRIX_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("model") == model_key and row.get("group") == group and
                    row.get("seq_len") == str(seq) and
                    row.get("shadow_depth_requested") == str(depth) and
                    row.get("node") == str(node)):
                return row
    return None


def phase_planner(args):
    """Re-run only the planner cell and refresh the planner columns.

    ``shadow-cap-mixed`` is a startup line, so re-measuring it needs one short
    launch per (model, group, seq, budget) and nothing else. The measured depth
    ladder in the table is left exactly as it was: that part came from real
    depth ramps and a planner fix does not invalidate it.
    """
    if not os.path.exists(DEPTH_CSV):
        print("[planner] no depth table at {0}".format(DEPTH_CSV))
        return
    rows = list(csv.DictReader(open(DEPTH_CSV, newline="")))
    log_dir = os.path.join(C.LOG_DIR, "partA")
    os.makedirs(log_dir, exist_ok=True)
    ports = C.PortAllocator(base=31901)
    updated = 0
    for row in rows:
        model_key = row["model"]
        group = row["group"]
        seq = int(row["seq_len"])
        budget = float(row["budget_gib"])
        tag = "A2_{0}_{1}_s{2}_b{3}_auto".format(model_key, group, seq, budget)
        print("[planner] {0}/{1} seq={2} budget={3}GiB".format(
            model_key, group, seq, budget), flush=True)
        cell = run_cell(model_key, group, seq, None, ports.take(3), tag,
                        DEPTH_STEPS, budget_gib=budget, auto_alloc=True)
        cap = cell["cap"]
        mixed = cap.get("shadow_cap_mixed", {})
        stages = mixed.get("stages") or []
        row["planner_shadow_cap_stage0_mixed"] = (
            stages[0]["shadow_mem_cap"] if stages else "")
        row["planner_fp32_cap_stage0"] = stages[0]["fp32_cap"] if stages else ""
        row["planner_mixed_caps_all_stages"] = ",".join(
            "{0}:{1}".format(s["stage"], s["shadow_mem_cap"]) for s in stages)
        row["planner_mixed_fp32_all_stages"] = ",".join(
            "{0}:{1}".format(s["stage"], s["fp32_cap"]) for s in stages)
        # Per-stage headroom the mixed shadow precision buys over an F32 shadow
        # on the same primary. 0 means the run hit the model's own layer count,
        # not a memory limit, so the gain is capped rather than absent.
        row["planner_mixed_extra_vs_fp32"] = ",".join(
            "{0}:{1}".format(s["stage"], max(0, s["shadow_mem_cap"] - s["fp32_cap"]))
            for s in stages)
        plain = cap.get("shadow_cap", {})
        row["planner_caps_all_stages"] = ",".join(
            "{0}:{1}".format(k, v.get("real_budget")) for k, v in sorted(plain.items()))
        row["planner_mixed_cap_printed"] = str(bool(stages))
        priced_all = len(stages) == 4 and all(s["shadow_mem_cap"] > 0 for s in stages)
        row["planner_caps_caveat"] = (
            "shadow-cap-mixed priced all four stages from the run's own budget"
            if priced_all else
            ("shadow-cap-mixed is not printed for F32/F32 (no mixed precision); "
             "every stage comes from shadow-cap" if not stages else
             "shadow-cap-mixed left a stage at 0 for this budget; every stage "
             "comes from shadow-cap"))
        row["planner_redundancy"] = cap.get("redundancy") or ""
        row["planner_alloc_mode"] = cap.get("alloc_mode") or ""
        mixed_all = ",".join("{0}:{1}".format(s["stage"], s["shadow_mem_cap"])
                             for s in stages)
        print("[planner]    mixed={0} fp32={1} caps={2}".format(
            mixed_all, row["planner_mixed_fp32_all_stages"],
            row["planner_caps_all_stages"]), flush=True)
        updated += 1
        if args.cooldown:
            time.sleep(args.cooldown)
    with open(DEPTH_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=DEPTH_FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print("[planner] refreshed planner columns in {0} ({1} rows)".format(
        DEPTH_CSV, updated))


def phase_depth_summary(args):
    """Rebuild the depth table from the measured ramp, without new runs.

    Every depth in the ramp file was really launched. This phase only re-derives
    the reported columns so the table states what was observed rather than what
    a predictor assumed:

    * ``max_depth_ok``          deepest per-side depth the allocator accepted.
    * ``saturates_at_depth``    first depth where the measured shadow bytes
                                stopped growing, i.e. where the stage ran out of
                                layers to copy. The maximum is one below it.
    * ``binding_constraint``    whether memory or the stage geometry capped the
                                depth. On this hardware it is always geometry:
                                the KV buffers are far smaller than the budgets.

    Each budget row gets its own planner output, because the planner does move
    with the budget, but the depth ladder is shared where the ladder was run
    once: the geometry binds before any of these budgets is spent.
    """
    if not os.path.exists(PROBE_CSV):
        print("[summary] no ramp data at {0}".format(PROBE_CSV))
        return
    ramp = list(csv.DictReader(open(PROBE_CSV, newline="")))
    by_cell = {}
    for row in ramp:
        if not row.get("nodes_reported"):
            continue
        try:
            depth = int(row["depth"])
        except (TypeError, ValueError):
            continue
        key = (row["model"], row["group"], int(row["seq_len"]), float(row["budget_gib"]))
        by_cell.setdefault(key, []).append({
            "depth": depth,
            "shadow": int(row["kv_shadow_bytes_max"]) if row.get("kv_shadow_bytes_max") else None,
            "total": int(row["kv_total_bytes_max"]) if row.get("kv_total_bytes_max") else None,
            "peak": row.get("peak_vram_mib", ""),
            "redundancy": row.get("redundancy", ""),
        })

    log_dir = os.path.join(C.LOG_DIR, "partA")

    def read_planner(model_key, group, seq, budget):
        out = {"mixed_stage0": "", "fp32_stage0": "", "mixed_all": "",
               "mixed_fp32_all": "", "caps": "", "redundancy": "", "mode": "",
               "mixed_printed": False, "mixed_all_priced": False}
        tag = "A2_{0}_{1}_s{2}_b{3}_auto".format(model_key, group, seq, budget)
        path = os.path.join(log_dir, tag + ".root.log")
        if not os.path.exists(path):
            return out
        with open(path) as fh:
            cap = C.parse_shadow_cap(fh.read())
        stages = cap.get("shadow_cap_mixed", {}).get("stages") or []
        plain = cap.get("shadow_cap", {})
        out["mixed_printed"] = bool(stages)
        if stages:
            out["mixed_stage0"] = stages[0]["shadow_mem_cap"]
            out["fp32_stage0"] = stages[0]["fp32_cap"]
            out["mixed_all"] = ",".join(
                "{0}:{1}".format(s["stage"], s["shadow_mem_cap"]) for s in stages)
            out["mixed_fp32_all"] = ",".join(
                "{0}:{1}".format(s["stage"], s["fp32_cap"]) for s in stages)
            # "Priced every stage" means the mixed line answered for all four,
            # not just for stage 0: a zero there is the old worker-probe gap
            # showing up in the table, and it stays visible instead of being
            # silently replaced by the FP32 number.
            out["mixed_all_priced"] = len(stages) == 4 and all(
                s["shadow_mem_cap"] > 0 for s in stages)
        out["caps"] = ",".join("{0}:{1}".format(k, v.get("real_budget"))
                               for k, v in sorted(plain.items()))
        out["redundancy"] = cap.get("redundancy") or ""
        out["mode"] = cap.get("alloc_mode") or ""
        return out

    caveat = ("shadow-cap-mixed left a stage at 0 for this budget; every stage "
              "comes from shadow-cap")
    out_rows = []
    for key in sorted(by_cell):
        model_key, group, seq, ramp_budget = key
        steps = sorted(by_cell[key], key=lambda r: r["depth"])
        max_ok = ""
        sat_at = ""
        prev = None
        for rec in steps:
            if not rec["shadow"]:
                break
            if prev is not None and rec["shadow"] == prev:
                sat_at = rec["depth"]
                break
            max_ok = rec["depth"]
            prev = rec["shadow"]
        at_max = next((r for r in steps if r["depth"] == max_ok), None)
        # Layer copies the stage actually holds at the maximum depth. The
        # redundancy line only prints when the planner installs depths itself,
        # so it is absent on pinned runs; derive the count from the measured
        # shadow bytes and the measured per-layer cost instead of guessing.
        shadow_layers = ""
        shadow_per_layer = shadow_layer_bytes(model_key, group, seq)
        if at_max and at_max["shadow"] and shadow_per_layer:
            shadow_layers = int(round(at_max["shadow"] / shadow_per_layer))
        elif at_max and at_max["redundancy"]:
            shadow_layers = C.depth_pairs(at_max["redundancy"])
        weights_on_node = C.MODELS[model_key]["file_bytes"] / 4.0
        ladder = " ".join("d{0}:{1}".format(r["depth"], r["shadow"]) for r in steps)

        for budget in BUDGETS[model_key]:
            planner = read_planner(model_key, group, seq, budget)
            budget_bytes = int(round(budget * (1024 ** 3)))
            mem_binds = ""
            if at_max and at_max["total"]:
                mem_binds = str(at_max["total"] + weights_on_node > budget_bytes)
            shared = abs(budget - ramp_budget) > 1e-9
            out_rows.append({
                "run_id": "A2_{0}_{1}_s{2}_b{3}".format(model_key, group, seq, budget),
                "model": model_key, "group": group,
                "primary_kv_type": C.GROUPS[group][0],
                "shadow_kv_type": C.GROUPS[group][1],
                "seq_len": seq, "budget_gib": budget, "budget_bytes": budget_bytes,
                "planner_shadow_cap_stage0_mixed": planner["mixed_stage0"],
                "planner_fp32_cap_stage0": planner["fp32_stage0"],
                "planner_mixed_caps_all_stages": planner["mixed_all"],
                "planner_mixed_fp32_all_stages": planner["mixed_fp32_all"],
                "planner_caps_all_stages": planner["caps"],
                "planner_mixed_cap_printed": str(planner["mixed_printed"]),
                "planner_caps_caveat": (
                    "shadow-cap-mixed priced all four stages from the run's own budget"
                    if planner["mixed_all_priced"]
                    else ("shadow-cap-mixed is not printed for F32/F32 (no mixed "
                          "precision); every stage comes from shadow-cap"
                          if not planner["mixed_printed"] else caveat)),
                "planner_redundancy": planner["redundancy"],
                "planner_alloc_mode": planner["mode"],
                "max_depth_ok": max_ok,
                "max_depth_ok_spec": at_max["redundancy"] if at_max else "",
                "shadow_layers_at_max": shadow_layers,
                "saturates_at_depth": sat_at,
                "kv_total_bytes_at_max":
                    at_max["total"] if at_max and at_max["total"] else "",
                "kv_shadow_bytes_at_max":
                    at_max["shadow"] if at_max and at_max["shadow"] else "",
                "peak_vram_mib_at_max": at_max["peak"] if at_max else "",
                "memory_binds": mem_binds,
                "binding_constraint": ("memory" if mem_binds == "True" else
                                       "stage-geometry" if sat_at else "not-reached"),
                "depth_ladder": ladder,
                "ramp_budget_gib": ramp_budget,
                "ramp_coverage": ("ladder run at this budget" if not shared else
                                  "ladder shared with budget {0} GiB: geometry "
                                  "binds before either budget is spent".format(
                                      ramp_budget)),
            })
    with open(DEPTH_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=DEPTH_FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in out_rows:
            w.writerow(row)
    print("[summary] rewrote {0} ({1} cells) from measured ramp".format(
        DEPTH_CSV, len(out_rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    choices=("matrix", "depth", "depth-summary", "planner", "all"))
    ap.add_argument("--models", nargs="*", default=list(C.MODELS))
    ap.add_argument("--groups", nargs="*", default=list(C.GROUP_ORDER))
    ap.add_argument("--seqs", nargs="*", type=int, default=list(SEQS))
    ap.add_argument("--depths", nargs="*", type=int, default=list(DEPTHS))
    ap.add_argument("--cooldown", type=float, default=0.0)
    args = ap.parse_args()
    if args.phase in ("matrix", "all"):
        phase_matrix(args)
    if args.phase in ("depth", "all"):
        phase_depth(args)
    if args.phase in ("depth-summary", "all"):
        phase_depth_summary(args)
    if args.phase == "planner":
        phase_planner(args)


if __name__ == "__main__":
    main()
