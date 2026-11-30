#!/usr/bin/env python3
"""2B addendum: does the shadow *width* actually buy depth at a fixed budget?

The planner-priced sweep in ``t4_shadow_kv_coverage.csv`` shows the redundancy
spec unchanged across f32/q4/q2. That is what the source says it should do:
``installAutoBoundaryDepths`` calls ``assignBoundaryOverlap(primary, caps, ...)``
with ``caps`` from ``memoryLayerCap`` -> ``estimateResidentLayerCap``, which
prices the KV at ``shape.kvFloatType`` (the primary, held at f32 here). The
``shadow-cap-mixed`` line is printed for comparison but is not fed back into the
placement.

So the honest question is not "what does the planner pick", it is "at the same
spare budget, does a narrower shadow let the *allocator* hold a deeper pinned
boundary". This phase answers that by pinning one depth beyond the planner's
f32-priced cap and measuring whether the run still fits, on f32/q4/q2 shadow.

Rows are appended to ``t4_shadow_kv_coverage.csv`` with depth_mode
``pinned-above-f32-cap`` so they sit next to the planner rows and cannot be
confused with them.
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_dyn_common as C
import run_dyn_suite as S

LOG = os.path.join(C.LOG_DIR, "2b_pinned")

# (model, budget MiB, pinned depth) chosen so the depth is one past what the
# FP32-priced planner cap admitted at this budget, per scripts/calib.py:
#   llama  1024M  fp32 cap 3 -> depth 4 must come from the narrow shadow
#   8B     2048M  fp32 cap 2 -> depth 3
#   14B    4096M  fp32 cap 4 -> depth 5
CASES = {
    "llama3.2-3b": (1024, 4),
    "qwen3-8b": (2048, 3),
    "qwen3-14b": (4096, 5),
}


def main():
    models = sys.argv[1:] or list(C.MODELS)
    C.ensure_dirs()
    os.makedirs(LOG, exist_ok=True)
    if not C.wait_gpus_idle(180):
        raise SystemExit("GPUs not idle")
    ports = C.PortAllocator(base=31701)
    seq = 1024
    rows = []
    for model_key in models:
        mib, depth = CASES[model_key]
        prompt, actual = S.prompt_for(model_key, seq - 64)
        for shadow in C.SHADOW_ARMS:
            tag = "CP_{0}_{1}_{2}M_d{3}".format(model_key, shadow, mib, depth)
            print("[pinned] {0} shadow={1} budget={2}M depth={3}".format(
                model_key, shadow, mib, depth), flush=True)
            env = C.base_env(token_timing=False, depth=depth, kv="f32", shadow=shadow,
                             budget_bytes=mib * 1024 * 1024)
            env["EDGEVISOR_BUBBLE_SHADOW_KV"] = "1"
            env["EDGEVISOR_COVERAGE_POLICY"] = "edgevisor"
            with C.WorkerSet(env, ports.take(3), LOG, tag) as ws:
                cmd = C.inference_cmd(model_key, seq, actual + 4, ws.ports, prompt,
                                      pp_type="f32", last_stage_sampling=False)
                res = C.run_root(cmd, env, os.path.join(LOG, tag + ".root.log"),
                                 tag, timeout=3600)
                wlogs = ws.logs()
            C.wait_gpus_idle(240)

            texts = {"root": res.text}
            for i, txt in enumerate(wlogs):
                texts["w{0}".format(i + 1)] = txt
            kv = C.parse_kv_memory(texts)
            cap = C.parse_shadow_cap(res.text)
            cover = C.parse_stage_coverage(res.text)
            # A pinned depth bypasses the planner, so it prints no `redundancy:`
            # line. The spec in force is the one this script passed, which is the
            # honest thing to record.
            red = C.parse_redundancy(res.text) or C.depth_spec(depth)
            mid = [c for c in cover if not c["edge"]]
            by_stage = {c["stage"]: c for c in mid}
            pcts = [c["coverage_pct"] for c in mid if c["coverage_pct"] is not None]
            # Pinning bypasses the planner, so there is no shadow-coverage line.
            # The placement is still fully determined: a depth-D pin holds D
            # layers on each side of every boundary, so a middle stage of width W
            # is covered by min(W, 2D) layers.
            if not pcts:
                width = C.MODELS[model_key]["n_layers"] // 4
                for stage in (1, 2):
                    covered = min(width, 2 * depth)
                    pct = 100.0 * covered / float(width)
                    pcts.append(pct)
                    by_stage[stage] = {
                        "stage": stage, "prefix": depth, "suffix": depth,
                        "coverage_pct": pct,
                        "placement_cover": "complete" if covered >= width else "gap",
                    }
            mixed = cap["mixed"]
            max_shadow = max((r["shadow_kv_bytes"] for r in kv), default=0)
            max_total = max((r["total_kv_bytes"] for r in kv), default=0)
            errors = C.error_lines(res.text)
            ok = res.rc == 0 and len(kv) == 4
            rows.append({
                "model": model_key, "shadow_kv_type": shadow, "seq_len": seq,
                "budget_mib": mib, "budget_bytes": mib * 1024 * 1024,
                "depth_mode": "pinned-above-f32-cap",
                "redundancy_spec": red,
                "redundant_boundary_layers": C.depth_pairs(red) if red else 0,
                "total_redundant_layers": C.parse_materialization(res.text)
                if C.parse_materialization(res.text) is not None
                else C.depth_pairs(red),
                "planner_caps_all_stages": ",".join(
                    "{0}:{1}".format(k, v["effective"])
                    for k, v in sorted(cap["shadow_cap"].items())),
                "planner_mixed_caps_all_stages": ",".join(
                    "{0}:{1}".format(x["stage"], x["shadow_mem_cap"])
                    for x in (mixed["stages"] if mixed else [])),
                "planner_mixed_fp32_all_stages": ",".join(
                    "{0}:{1}".format(x["stage"], x["fp32_cap"])
                    for x in (mixed["stages"] if mixed else [])),
                "planner_primary_ratio": mixed["primary_ratio"] if mixed else "",
                "planner_shadow_ratio": mixed["shadow_ratio"] if mixed else "",
                "stage1_prefix": by_stage.get(1, {}).get("prefix", ""),
                "stage1_suffix": by_stage.get(1, {}).get("suffix", ""),
                "stage2_prefix": by_stage.get(2, {}).get("prefix", ""),
                "stage2_suffix": by_stage.get(2, {}).get("suffix", ""),
                "stage1_coverage_pct": C.fmt(by_stage.get(1, {}).get("coverage_pct"), 2),
                "stage2_coverage_pct": C.fmt(by_stage.get(2, {}).get("coverage_pct"), 2),
                "mean_coverage_pct": C.fmt(C.mean(pcts), 2),
                "min_coverage_pct": C.fmt(min(pcts) if pcts else None, 2),
                "placement_cover_stage1": by_stage.get(1, {}).get("placement_cover", ""),
                "placement_cover_stage2": by_stage.get(2, {}).get("placement_cover", ""),
                "full_cover": 1 if (pcts and all(p >= 99.999 for p in pcts)) else 0,
                "shadow_alloc_bypass": cap["bypass"] or "",
                "rc": res.rc, "wall_s": "%.1f" % res.wall_s,
                "errors": "; ".join(errors[:2]),
            })
            # The allocator outcome is the point of this phase, so it is written
            # into the same row rather than left implicit in rc.
            rows[-1]["pinned_depth"] = depth
            rows[-1]["alloc_ok"] = 1 if ok else 0
            rows[-1]["max_shadow_kv_bytes"] = max_shadow
            rows[-1]["max_total_kv_bytes"] = max_total
            # EDGEVISOR_FREE_BYTES_OVERRIDE tells the planner what to believe; it
            # does not cap the allocator. So a pinned depth that loads here proves
            # the buffers fit the *card*, and the measured bytes are what a real
            # budget of this size would have to cover.
            rows[-1]["budget_note"] = (
                "override is a planner input, not an allocator cap; "
                "max_total_kv_bytes is the measured cost to compare against it")
            print("    rc={0} depth={1} ok={2} cover={3}% shadow_max={4} total_max={5}".format(
                res.rc, depth, ok, rows[-1]["mean_coverage_pct"], max_shadow, max_total),
                flush=True)

    # Merge into the coverage table, replacing any earlier pinned rows for the
    # same cell so a re-run cannot double-count.
    fields = list(S.COV_FIELDS) + ["pinned_depth", "alloc_ok",
                                   "max_shadow_kv_bytes", "max_total_kv_bytes",
                                   "budget_note"]
    existing = [r for r in C.read_csv(S.COV_CSV)
                if r.get("depth_mode") != "pinned-above-f32-cap"]
    merged = existing + rows
    for r in merged:
        for f in fields:
            r.setdefault(f, "")
    C.write_csv(S.COV_CSV, merged, fields)
    print("[pinned] appended {0} rows -> {1} (total {2})".format(
        len(rows), S.COV_CSV, len(merged)), flush=True)


if __name__ == "__main__":
    main()
