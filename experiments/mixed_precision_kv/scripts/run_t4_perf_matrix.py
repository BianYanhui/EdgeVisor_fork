#!/usr/bin/env python3
"""Part B on 4x Tesla T4: latency and shadow-op cost across KV precision groups.

Groups (primary KV / shadow KV):
    G0 f32/f32   G1 f32/q2   G2 q4/f32   G3 q4/q2

Two measurement families, kept strictly apart:

``data/t4_perf_runs.csv`` / ``data/t4_perf_summary.csv``
    G0..G3 alternated inside one loop, three independent repeats. Token timing
    printing is ON for every arm, because P95 inter-token latency has to come
    from the per-token lines; the print cost is therefore identical across
    groups, and the overhead-free per-token exec/sync numbers are recorded
    alongside from the stage profile block.

``data/t4_op_timing.csv``
    A separate sweep with ``EDGEVISOR_KV_OP_TIMING=1`` and
    ``EDGEVISOR_SYNC_ENV_VARS=EDGEVISOR_KV_OP_TIMING``. Timing the KV ops needs
    a device sync per op, which would pollute TPOT/ITL, so these runs are never
    mixed into the numbers above.

Two TTFT definitions are recorded on purpose:
    ttft_prefill_ms     pure prefill compute, summed from the [mb-trace]
                        forward_wall_us of the root node (pipelined, so it
                        includes the PP wait that prefill really pays).
    ttft_with_load_ms   wall clock from process spawn to the first decoded
                        token line, i.e. what a cold client actually sees.

Usage:
    python3 run_t4_perf_matrix.py --phase perf
    python3 run_t4_perf_matrix.py --phase ops
    python3 run_t4_perf_matrix.py --phase all
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_common as C

PERF_CSV = os.path.join(C.DATA_DIR, "t4_perf_runs.csv")
SUMMARY_CSV = os.path.join(C.DATA_DIR, "t4_perf_summary.csv")
OPS_CSV = os.path.join(C.DATA_DIR, "t4_op_timing.csv")
OPS_SUMMARY_CSV = os.path.join(C.DATA_DIR, "t4_op_timing_summary.csv")
CALIB_JSON = os.path.join(C.DATA_DIR, "t4_prompt_calibration.json")

# (seqLen, shadow depth) per model, in the order the task lists them.
CONFIGS = {
    "llama3.2-3b": ((512, 2), (2048, 1), (2048, 2), (2048, 4), (4096, 2)),
    "qwen3-8b": ((512, 2), (2048, 2), (4096, 2), (2048, 1), (2048, 4)),
}
REPEATS = 3
# Op-timing sweep covers the depth-2 configurations only.
OPS_CONFIGS = {
    "llama3.2-3b": ((512, 2), (2048, 2), (4096, 2)),
    "qwen3-8b": ((512, 2), (2048, 2), (4096, 2)),
}

CORPUS = (
    "A pipeline spreads one transformer over four devices, and every token has to "
    "cross all four of them before it can be read. The slowest stage sets the rhythm, "
    "so balance matters more than raw speed. When a device drops out, the surviving "
    "neighbours can only continue if they already hold a copy of the lost layers and "
    "the hidden state that went with them. Keeping such a copy costs memory, and on a "
    "rented accelerator memory is the scarce good. Engineers therefore compress the "
    "key and value cache that travels with each redundant layer, and they argue about "
    "which side of the pipe should carry the compressed copy. A quantised cache buys "
    "depth: the same spare bytes hold several times as many layers when each entry is "
    "packed into four bits instead of thirty two. The price is arithmetic on the "
    "critical path, because a quantised key has to be unpacked before attention can "
    "read it. This note measures both halves of that trade on four identical cards. "
    "It reports how much the cache shrinks, how deep the redundant boundary can go "
    "under a fixed budget, and what the compression costs in the time a client waits "
    "for the first token and in the steady spacing of the tokens that follow. Every "
    "figure below comes from a real run rather than an estimate, because the buffers "
    "a planner predicts and the buffers an allocator hands out are not always the same "
    "size. Repeated trials are interleaved so that a warm card cannot favour one "
    "configuration over another through clock drift alone. "
)

SUFFIX = ("\n\nQuestion: In one sentence, what does the note measure, and why does "
          "it interleave repeated trials?\nAnswer:")


def build_prompt(target_prefill_tokens, chars_per_token):
    """Repeat a natural-language corpus until the prompt is long enough.

    The body is sliced to an exact character count instead of being rounded to
    whole corpus repetitions: one repetition is ~293 tokens, so rounding would
    overshoot a 480-token prompt by more than half again. The token count is
    calibrated per model because the two tokenizers do not agree.
    """
    target_chars = int(target_prefill_tokens * chars_per_token)
    body_chars = max(0, target_chars - len(SUFFIX))
    if body_chars <= 0:
        return SUFFIX
    reps = body_chars // len(CORPUS) + 1
    return (CORPUS * reps)[:body_chars] + SUFFIX


def prefill_target(seq):
    """Prefill length that leaves room for the decode steps inside seqLen.

    --steps is a position budget, so the prefill cannot eat the whole window:
    seq=512 with 32 decode steps needs prefill <= 512-32-1 = 479, which is the
    480-token point the task asks for. The wider windows can keep the seq-48
    shape and still leave 48 positions for decode.
    """
    if seq <= 512:
        return 480
    return seq - 48


def load_calibration():
    if os.path.exists(CALIB_JSON):
        try:
            with open(CALIB_JSON) as fh:
                return json.load(fh)
        except ValueError:
            return {}
    return {}


def save_calibration(data):
    os.makedirs(os.path.dirname(CALIB_JSON), exist_ok=True)
    with open(CALIB_JSON, "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)


def measured_input_tokens(text):
    """Prompt length the tokenizer really produced.

    The first decoded position is nInputTokens-1, so this reads the count the
    run itself used instead of trusting a character-per-token estimate.
    """
    first = C.parse_tokens(text)
    if not first:
        return None
    return first[0]["pos"] + 1


def achieved_prefill(text):
    """How many positions the prefill actually evaluated."""
    for row in C.parse_tokens(text):
        return row["pos"]
    return None


def calibrate(model_key, ports):
    """Learn chars/token for this model's tokenizer (rough, then refined)."""
    calib = load_calibration()
    entry = calib.get(model_key) or {}
    if entry.get("chars_per_token"):
        print("[perf] calibration cached for {0}: {1:.4f} chars/token".format(
            model_key, entry["chars_per_token"]))
        return entry["chars_per_token"]
    seq = 2048
    guess = 5.1
    target = 1200
    tag = "B0_calib_{0}".format(model_key)
    log_dir = os.path.join(C.LOG_DIR, "partB")
    os.makedirs(log_dir, exist_ok=True)
    ratio = guess
    for _ in range(3):
        prompt = build_prompt(target, ratio)
        env = C.base_env(kv=C.GROUPS["G3"], depth=2, token_timing=True)
        with C.WorkerSet(env, ports.take(3), log_dir, tag) as ws:
            cmd = C.inference_cmd(model_key, seq, target + 64, ports_of(ws), prompt)
            res = C.run_root(cmd, env, os.path.join(log_dir, tag + ".root.log"),
                             tag, timeout=1800)
            _ = ws.logs()
        got = measured_input_tokens(res.text)
        if not got:
            raise RuntimeError("calibration run produced no token count: {0}".format(
                "; ".join(C.error_lines(res.text)[:2])))
        ratio = len(prompt) / float(got)
        print("[perf] calibration {0}: {1} chars -> {2} tokens ({3:.4f} chars/token)".format(
            model_key, len(prompt), got, ratio))
        if abs(got - target) <= max(6, target * 0.01):
            break
        target = target
    calib[model_key] = {"chars_per_token": ratio,
                        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    save_calibration(calib)
    return ratio


def sized_prompt(model_key, seq, target_prefill, ports, log_dir):
    """A prompt that really prefills `target_prefill` tokens on this model.

    The corpus is sliced to a character count, but a tokenizer does not map
    characters to tokens at a perfectly constant rate, so one correction pass
    measures the actual count and rescales. The result is cached per
    (model, seq) and reused by every group and repeat, so the cost is paid once.
    """
    calib = load_calibration()
    key = "{0}@prefill{1}".format(model_key, target_prefill)
    sizes = calib.get("prefill_sizes") or {}
    if key in sizes:
        return build_prompt(target_prefill, sizes[key]), sizes[key]
    cpt = calib.get(model_key, {}).get("chars_per_token", 5.1)
    # The first decode position equals nInputTokens-1, so a prompt of
    # target+1 tokens evaluates exactly `target` positions in prefill. The step
    # budget needs real headroom: the first attempt can overshoot the target by
    # a few percent, and a step budget that was sized to the target exactly
    # would fail the run before it could be corrected.
    want_tokens = target_prefill + 1
    tag = "B0_size_{0}_p{1}".format(model_key, target_prefill)
    for attempt in range(4):
        prompt = build_prompt(target_prefill, cpt)
        env = C.base_env(kv=C.GROUPS["G3"], depth=2, token_timing=True)
        with C.WorkerSet(env, ports.take(3), log_dir, tag) as ws:
            budget = min(seq, int(want_tokens * 1.12) + 24)
            cmd = C.inference_cmd(model_key, seq, budget, ports_of(ws), prompt)
            res = C.run_root(cmd, env, os.path.join(log_dir, tag + ".root.log"),
                             tag, timeout=1800)
            _ = ws.logs()
        got = measured_input_tokens(res.text)
        if not got:
            raise RuntimeError("prompt sizing run failed: {0}".format(
                "; ".join(C.error_lines(res.text)[:2])))
        print("[perf] sizing {0} seq={1}: {2} chars -> {3} tokens (want {4})".format(
            model_key, seq, len(prompt), got, want_tokens))
        if abs(got - want_tokens) <= 1:
            break
        cpt = cpt * (want_tokens / float(got))
    sizes[key] = cpt
    calib["prefill_sizes"] = sizes
    save_calibration(calib)
    return build_prompt(target_prefill, cpt), cpt


def ports_of(ws):
    return list(ws.ports)


# ---------------------------------------------------------------------------
# Parsing one perf run into a flat record
# ---------------------------------------------------------------------------

def analyse(res, texts, seq, decode_steps, sampler_peak, sampler_temp):
    text = res.text
    tokens = C.parse_tokens(text)
    stamped = C.parse_line_stamps_for_tokens(res)
    mb = C.parse_mb_trace(text)
    bench = C.parse_benchmark_summary(text)
    stages = C.parse_stage_profile(text)
    cap = C.parse_shadow_cap(text)
    kv_rows = C.parse_kv_memory(texts)

    prefill_tokens = tokens[0]["pos"] if tokens else None

    # --- TTFT, pure prefill ------------------------------------------------
    root_mb = [m for m in mb if m["node"] == 0]
    ttft_prefill_ms = (sum(m["forward_wall_us"] for m in root_mb) / 1000.0) if root_mb else None
    # Wall clock of the prefill phase itself. The first decode forward and its
    # token line are what close the phase, so the span runs from the first
    # microbatch trace line to the first [token-e2e] line: the same window the
    # ttft_prefill_ms sum covers, measured on the clock instead of summed.
    ttft_prefill_wall_ms = None
    mb_stamps = [rel for rel, line in res.stamps
                 if "[mb-trace]" in line and "node_id=0 " in line]
    if mb_stamps and root_mb and res.t_first_token is not None:
        # The [mb-trace] line is printed after its microbatch completes, so the
        # span from the first trace line to the first token covers microbatches
        # 2..N and the first decode step; adding the first microbatch's own
        # forward closes the whole prefill phase.
        ttft_prefill_wall_ms = ((res.t_first_token - mb_stamps[0]) * 1000.0
                                + root_mb[0]["forward_wall_us"] / 1000.0)
    ttft_with_load_ms = res.t_first_token * 1000.0 if res.t_first_token else None

    # --- decode series -----------------------------------------------------
    # The first [token-e2e] line is the token produced right after prefill, so
    # its wall time still carries prefill tail work; it is excluded from the
    # ITL and TPOT statistics and reported on its own.
    first_token_wall = tokens[0]["wall_ms"] if tokens else None
    decode = tokens[1:] if len(tokens) > 1 else []
    walls = [t["wall_ms"] for t in decode]
    arrivals = [s["t_rel_s"] for s in stamped[1:]] if len(stamped) > 1 else []
    deltas_ms = [1000.0 * (arrivals[i] - arrivals[i - 1]) for i in range(1, len(arrivals))]

    tpot = C.mean(walls)
    tpot_median = C.median(walls)
    p95_itl = C.percentile(walls, 95)
    p95_itl_arrival = C.percentile(deltas_ms, 95) if deltas_ms else None
    p99_itl = C.percentile(walls, 99)
    decode_tok_s = (1000.0 / tpot) if tpot else None

    # Overhead-free view from the benchmark block / stage profile.
    tpot_exec = bench.get("pred_ms_per_tok_exec")
    decode_tok_s_exec = bench.get("pred_tokens_per_s_exec")
    tpot_wall = bench.get("pred_ms_per_tok_wall")
    # Summed stage totals are a pipeline-latency estimate per token.
    per_tok_stage_sum = None
    if stages:
        per_tok_stage_sum = sum(s["per_tok_total_ms"] for s in stages)

    return {
        "prefill_tokens": prefill_tokens,
        "decode_tokens": len(decode),
        "ttft_prefill_ms": ttft_prefill_ms,
        "ttft_prefill_wall_ms": ttft_prefill_wall_ms,
        "ttft_with_load_ms": ttft_with_load_ms,
        "first_token_wall_ms": first_token_wall,
        "tpot_ms": tpot,
        "tpot_median_ms": tpot_median,
        "p95_itl_ms": p95_itl,
        "p95_itl_arrival_ms": p95_itl_arrival,
        "p99_itl_ms": p99_itl,
        "decode_tok_s": decode_tok_s,
        "tpot_exec_ms": tpot_exec,
        "decode_tok_s_exec": decode_tok_s_exec,
        "tpot_wall_ms": tpot_wall,
        "per_tok_stage_sum_ms": per_tok_stage_sum,
        "wall_s": res.wall_s,
        "rc": res.rc,
        "n_tokens_total": len(tokens),
        "microbatches": len(root_mb),
        "redundancy": cap.get("redundancy") or "",
        "alloc_mode": cap.get("alloc_mode") or "",
        "kv_total_bytes_max": max((r["total_kv_bytes"] for r in kv_rows), default=None),
        "kv_shadow_bytes_max": max((r["shadow_kv_bytes"] for r in kv_rows), default=None),
        "kv_compression_ratio": min((r["compression_ratio"] for r in kv_rows), default=None),
        "peak_vram_mib": "|".join(str(v) for v in sampler_peak),
        "gpu_max_temp_c": "|".join(str(v) for v in sampler_temp),
        "errors": "; ".join(C.error_lines(text)[:2]),
    }


PERF_FIELDS = [
    "run_id", "model", "group", "primary_kv_type", "shadow_kv_type",
    "seq_len", "shadow_depth", "repeat",
    "prefill_tokens_requested", "prefill_tokens", "decode_tokens",
    "ttft_prefill_ms", "ttft_prefill_wall_ms", "ttft_with_load_ms",
    "first_token_wall_ms",
    "tpot_ms", "tpot_median_ms", "tpot_exec_ms", "tpot_wall_ms",
    "decode_tok_s", "decode_tok_s_exec",
    "p95_itl_ms", "p95_itl_arrival_ms", "p99_itl_ms", "per_tok_stage_sum_ms",
    "n_tokens_total", "microbatches", "redundancy", "alloc_mode",
    "kv_total_bytes_max", "kv_shadow_bytes_max", "kv_compression_ratio",
    "peak_vram_mib", "gpu_max_temp_c", "wall_s", "rc", "errors",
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


# ---------------------------------------------------------------------------
# Phase 1: the interleaved perf matrix
# ---------------------------------------------------------------------------

def phase_perf(args):
    C.ensure_dirs()
    ports = C.PortAllocator(base=32301)
    key_fields = ("model", "group", "seq_len", "shadow_depth", "repeat")
    done = done_keys(PERF_CSV, key_fields)
    log_dir = os.path.join(C.LOG_DIR, "partB")
    os.makedirs(log_dir, exist_ok=True)

    models = args.models
    # One sizing pass per (model, seq) pins the prompt to the target prefill
    # length; every group and repeat reuses that prompt, so the four groups see
    # byte-identical input and only the KV precision differs.
    prompts = {}
    for model_key in models:
        calibrate(model_key, ports)
        for seq in sorted({s for m in (model_key,) for s, _ in CONFIGS[m]}):
            target = prefill_target(seq)
            prompt, cpt = sized_prompt(model_key, seq, target, ports, log_dir)
            prompts[(model_key, seq)] = prompt
            print("[perf] prompt for {0} seq={1}: target={2} chars={3} "
                  "chars/token={4:.3f}".format(model_key, seq, target, len(prompt), cpt))

    plan = []
    for repeat in range(1, REPEATS + 1):
        for model_key in models:
            for seq, depth in CONFIGS[model_key]:
                for group in C.GROUP_ORDER:
                    plan.append((repeat, model_key, seq, depth, group))
    total = len(plan)
    for i, (repeat, model_key, seq, depth, group) in enumerate(plan, 1):
        key = (model_key, group, str(seq), str(depth), str(repeat))
        if key in done:
            print("[perf] {0}/{1} skip {2}".format(i, total, key))
            continue
        target = prefill_target(seq)
        prompt = prompts[(model_key, seq)]
        decode_steps = C.MODELS[model_key]["decode_steps"]
        # --steps is the position budget, so it has to clear the prompt and leave
        # decode_steps positions inside the sequence window. The prompt is sized
        # to target+1 tokens, and the window caps the run at seqLen.
        steps = min(seq, target + 1 + decode_steps)
        tag = "B1_{0}_{1}_s{2}_d{3}_r{4}".format(model_key, group, seq, depth, repeat)
        print("[perf] {0}/{1} rep={2} {3}/{4} seq={5} depth={6} target_prefill={7}".format(
            i, total, repeat, model_key, group, seq, depth, target), flush=True)
        env = C.base_env(kv=C.GROUPS[group], depth=depth, token_timing=True,
                         mb_trace=True)
        sampler = C.GpuSampler(0.05).start()
        try:
            with C.WorkerSet(env, ports.take(3), log_dir, tag) as ws:
                cmd = C.inference_cmd(model_key, seq, steps, ports_of(ws), prompt)
                res = C.run_root(cmd, env, os.path.join(log_dir, tag + ".root.log"),
                                 tag, timeout=5400)
                wlogs = ws.logs()
        finally:
            sampler.stop()
        texts = {"root": res.text}
        for j, txt in enumerate(wlogs):
            texts["w{0}".format(j + 1)] = txt
        rec = analyse(res, texts, seq, decode_steps,
                      sampler.peak_all(),
                      [sampler.max_temp_c.get(k, 0) for k in range(4)])
        row = dict(rec)
        row.update({
            "run_id": tag, "model": model_key, "group": group,
            "primary_kv_type": C.GROUPS[group][0],
            "shadow_kv_type": C.GROUPS[group][1],
            "seq_len": seq, "shadow_depth": depth, "repeat": repeat,
            "prefill_tokens_requested": target,
        })
        append_row(PERF_CSV, row, PERF_FIELDS)
        done.add(key)
        print("[perf]    prefill={0} {1:.1f}ms(load {2:.1f}ms) tpot={3} p95itl={4} "
              "tok/s={5} peak={6} rc={7}".format(
                  rec["prefill_tokens"],
                  rec["ttft_prefill_ms"] or -1,
                  rec["ttft_with_load_ms"] or -1,
                  "{0:.2f}".format(rec["tpot_ms"]) if rec["tpot_ms"] else "n/a",
                  "{0:.2f}".format(rec["p95_itl_ms"]) if rec["p95_itl_ms"] else "n/a",
                  "{0:.2f}".format(rec["decode_tok_s"]) if rec["decode_tok_s"] else "n/a",
                  rec["peak_vram_mib"], rec["rc"]), flush=True)
        if args.cooldown:
            time.sleep(args.cooldown)
    summarise_perf()


def summarise_perf():
    """Mean / median / std of the repeats, per model x group x config."""
    if not os.path.exists(PERF_CSV):
        return
    rows = list(csv.DictReader(open(PERF_CSV, newline="")))
    metric_fields = ["ttft_prefill_ms", "ttft_with_load_ms",
                     "first_token_wall_ms", "tpot_ms", "tpot_median_ms",
                     "tpot_exec_ms", "decode_tok_s", "decode_tok_s_exec",
                     "p95_itl_ms", "p95_itl_arrival_ms", "p99_itl_ms",
                     "per_tok_stage_sum_ms", "prefill_tokens", "decode_tokens",
                     "kv_total_bytes_max", "wall_s"]
    groups = {}
    for row in rows:
        key = (row["model"], row["group"], row["seq_len"], row["shadow_depth"])
        groups.setdefault(key, []).append(row)
    fields = ["model", "group", "primary_kv_type", "shadow_kv_type",
              "seq_len", "shadow_depth", "repeats", "ok_repeats"]
    for m in metric_fields:
        fields += [m + "_mean", m + "_median", m + "_std"]
    out_rows = []
    for (model, group, seq, depth), items in sorted(groups.items()):
        ok = [r for r in items if r.get("rc") == "0"]
        rec = {
            "model": model, "group": group,
            "primary_kv_type": C.GROUPS[group][0],
            "shadow_kv_type": C.GROUPS[group][1],
            "seq_len": seq, "shadow_depth": depth,
            "repeats": len(items), "ok_repeats": len(ok),
        }
        src = ok if ok else items
        for m in metric_fields:
            vals = []
            for r in src:
                v = r.get(m, "")
                if v in ("", None):
                    continue
                try:
                    vals.append(float(v))
                except ValueError:
                    pass
            rec[m + "_mean"] = round(C.mean(vals), 4) if vals else ""
            rec[m + "_median"] = round(C.median(vals), 4) if vals else ""
            rec[m + "_std"] = round(C.stdev(vals), 4) if vals else ""
        out_rows.append(rec)
    with open(SUMMARY_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for rec in out_rows:
            w.writerow(rec)
    print("[perf] -> {0} ({1} cells)".format(SUMMARY_CSV, len(out_rows)))


# ---------------------------------------------------------------------------
# Phase 2: KV op timing (synced, kept out of the TPOT numbers)
# ---------------------------------------------------------------------------

OPS_FIELDS = [
    "run_id", "model", "group", "primary_kv_type", "shadow_kv_type",
    "seq_len", "shadow_depth", "node",
    "kv_shift_primary_us", "kv_shift_shadow_us", "kv_att_us",
    "shadow_compute_us", "shadow_attempted", "shadow_completed",
    "shadow_ready_rate", "convert_count", "convert_us",
    "shadow_compute_per_attempted_us", "shadow_compute_share_pct_node",
    "redundancy", "rc", "notes",
]


def phase_ops(args):
    C.ensure_dirs()
    ports = C.PortAllocator(base=32901)
    key_fields = ("model", "group", "seq_len", "shadow_depth")
    done = done_keys(OPS_CSV, key_fields)
    log_dir = os.path.join(C.LOG_DIR, "partB_ops")
    os.makedirs(log_dir, exist_ok=True)
    calib = load_calibration()

    plan = []
    for model_key in args.models:
        for seq, depth in OPS_CONFIGS[model_key]:
            for group in C.GROUP_ORDER:
                plan.append((model_key, seq, depth, group))
    total = len(plan)
    prompts = {}
    for model_key in args.models:
        for seq, _ in OPS_CONFIGS[model_key]:
            target = prefill_target(seq)
            if (model_key, seq) not in prompts:
                prompts[(model_key, seq)] = sized_prompt(
                    model_key, seq, target, ports, log_dir)[0]
    for i, (model_key, seq, depth, group) in enumerate(plan, 1):
        key = (model_key, group, str(seq), str(depth))
        if key in done:
            print("[ops] {0}/{1} skip {2}".format(i, total, key))
            continue
        target = prefill_target(seq)
        prompt = prompts[(model_key, seq)]
        decode_steps = C.MODELS[model_key]["decode_steps"]
        steps = min(seq, target + 1 + decode_steps)
        tag = "B2_{0}_{1}_s{2}_d{3}".format(model_key, group, seq, depth)
        print("[ops] {0}/{1} {2}/{3} seq={4} depth={5} (KV_OP_TIMING=1)".format(
            i, total, model_key, group, seq, depth), flush=True)
        env = C.base_env(kv=C.GROUPS[group], depth=depth, token_timing=False,
                         op_timing=True)
        with C.WorkerSet(env, ports.take(3), log_dir, tag) as ws:
            cmd = C.inference_cmd(model_key, seq, steps, ports_of(ws), prompt)
            res = C.run_root(cmd, env, os.path.join(log_dir, tag + ".root.log"),
                             tag, timeout=5400)
            wlogs = ws.logs()
        texts = {"root": res.text}
        for j, txt in enumerate(wlogs):
            texts["w{0}".format(j + 1)] = txt
        perf_rows = C.parse_kv_perf(texts)
        cap = C.parse_shadow_cap(res.text)
        if not perf_rows:
            print("[ops]    no [kv-perf] lines (rc={0}) {1}".format(
                res.rc, "; ".join(C.error_lines(res.text)[:2])))
            append_row(OPS_CSV, {
                "run_id": tag, "model": model_key, "group": group,
                "primary_kv_type": C.GROUPS[group][0],
                "shadow_kv_type": C.GROUPS[group][1],
                "seq_len": seq, "shadow_depth": depth, "node": "",
                "redundancy": cap.get("redundancy") or "",
                "rc": res.rc, "notes": "; ".join(C.error_lines(res.text)[:2]),
            }, OPS_FIELDS)
            continue
        for r in sorted(perf_rows, key=lambda x: x["node"]):
            attempted = r["shadow_attempted"]
            append_row(OPS_CSV, {
                "run_id": tag, "model": model_key, "group": group,
                "primary_kv_type": C.GROUPS[group][0],
                "shadow_kv_type": C.GROUPS[group][1],
                "seq_len": seq, "shadow_depth": depth, "node": r["node"],
                "kv_shift_primary_us": r["kv_shift_primary_us"],
                "kv_shift_shadow_us": r["kv_shift_shadow_us"],
                "kv_att_us": r["kv_att_us"],
                "shadow_compute_us": r["shadow_compute_us"],
                "shadow_attempted": attempted,
                "shadow_completed": r["shadow_completed"],
                "shadow_ready_rate": round(r["shadow_ready_rate"], 6),
                "convert_count": r["convert_count"],
                "convert_us": r["convert_us"],
                "shadow_compute_per_attempted_us":
                    round(r["shadow_compute_us"] / float(attempted), 3) if attempted else "",
                # Share of this node's whole measured KV window; the shadow
                # forward runs inside the attention step, so a share of the
                # attention subtotal alone can exceed 100%.
                "shadow_compute_share_pct_node":
                    round(100.0 * r["shadow_compute_us"] /
                          float(r["kv_att_us"] + r["shadow_compute_us"] +
                                r["kv_shift_primary_us"] + r["kv_shift_shadow_us"]), 3)
                    if (r["kv_att_us"] + r["shadow_compute_us"]) else "",
                "redundancy": cap.get("redundancy") or "",
                "rc": res.rc,
                "notes": "; ".join(C.error_lines(res.text)[:2]),
            }, OPS_FIELDS)
        done.add(key)
        tot_shift_p = sum(r["kv_shift_primary_us"] for r in perf_rows)
        tot_shift_s = sum(r["kv_shift_shadow_us"] for r in perf_rows)
        tot_att = sum(r["kv_att_us"] for r in perf_rows)
        tot_sc = sum(r["shadow_compute_us"] for r in perf_rows)
        att = sum(r["shadow_attempted"] for r in perf_rows)
        comp = sum(r["shadow_completed"] for r in perf_rows)
        print("[ops]    shift_primary={0}us shift_shadow={1}us kv_att={2}us "
              "shadow_compute={3}us ready={4}/{5}={6:.4f} rc={7}".format(
                  tot_shift_p, tot_shift_s, tot_att, tot_sc, comp, att,
                  (comp / float(att)) if att else 0.0, res.rc), flush=True)
        if args.cooldown:
            time.sleep(args.cooldown)
    summarise_ops()


def summarise_ops():
    if not os.path.exists(OPS_CSV):
        return
    rows = [r for r in csv.DictReader(open(OPS_CSV, newline="")) if r.get("node")]
    agg = {}
    for r in rows:
        key = (r["model"], r["group"], r["seq_len"], r["shadow_depth"])
        d = agg.setdefault(key, {
            "model": r["model"], "group": r["group"],
            "primary_kv_type": r["primary_kv_type"],
            "shadow_kv_type": r["shadow_kv_type"],
            "seq_len": r["seq_len"], "shadow_depth": r["shadow_depth"],
            "nodes": 0, "kv_shift_primary_us": 0, "kv_shift_shadow_us": 0,
            "kv_att_us": 0, "shadow_compute_us": 0,
            "shadow_attempted": 0, "shadow_completed": 0,
            "convert_count": 0, "convert_us": 0,
            "ready_rates": [], "redundancy": r.get("redundancy", ""),
        })
        d["nodes"] += 1
        for f in ("kv_shift_primary_us", "kv_shift_shadow_us", "kv_att_us",
                  "shadow_compute_us", "shadow_attempted", "shadow_completed",
                  "convert_count", "convert_us"):
            try:
                d[f] += int(r[f])
            except (KeyError, ValueError):
                pass
        try:
            d["ready_rates"].append(float(r["shadow_ready_rate"]))
        except (KeyError, ValueError):
            pass
    fields = ["model", "group", "primary_kv_type", "shadow_kv_type",
              "seq_len", "shadow_depth", "nodes",
              "kv_shift_primary_us", "kv_shift_shadow_us", "kv_att_us",
              "shadow_compute_us", "shadow_attempted", "shadow_completed",
              "shadow_ready_rate", "shadow_ready_rate_min",
              "shadow_compute_per_attempted_us", "convert_count", "convert_us",
              "kv_window_total_us", "shadow_compute_share_pct", "redundancy"]
    out = []
    for key in sorted(agg):
        d = agg[key]
        att = d["shadow_attempted"]
        rate = (d["shadow_completed"] / float(att)) if att else ""
        # shadow_compute overlaps the attention window (the shadow forward runs
        # inside the same step), so a share of the KV-op subtotal can exceed
        # 100%. The share of the whole measured window is the bounded number.
        kv_window = (d["kv_shift_primary_us"] + d["kv_shift_shadow_us"] +
                     d["kv_att_us"] + d["shadow_compute_us"])
        rec = dict(d)
        rec["shadow_ready_rate"] = round(rate, 6) if rate != "" else ""
        rec["shadow_ready_rate_min"] = round(min(d["ready_rates"]), 6) if d["ready_rates"] else ""
        rec["shadow_compute_per_attempted_us"] = round(d["shadow_compute_us"] / float(att), 3) if att else ""
        rec["kv_window_total_us"] = kv_window
        rec["shadow_compute_share_pct"] = (
            round(100.0 * d["shadow_compute_us"] / float(kv_window), 3)
            if kv_window else "")
        out.append(rec)
    with open(OPS_SUMMARY_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for rec in out:
            w.writerow(rec)
    print("[ops] -> {0} ({1} cells)".format(OPS_SUMMARY_CSV, len(out)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=("perf", "ops", "all", "summarise"))
    ap.add_argument("--models", nargs="*", default=list(C.MODELS))
    ap.add_argument("--cooldown", type=float, default=0.0)
    args = ap.parse_args()
    if args.phase == "summarise":
        summarise_perf()
        summarise_ops()
        return
    if args.phase in ("perf", "all"):
        phase_perf(args)
    if args.phase in ("ops", "all"):
        phase_ops(args)


if __name__ == "__main__":
    main()
