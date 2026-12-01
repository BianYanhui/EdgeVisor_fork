#!/usr/bin/env python3
"""4x Tesla T4 suite: dynamic PP activation quantisation + low-precision shadow KV.

Every number comes from a real launch of the already-built
``EdgeVisor/edgevisor``; nothing in the C++ tree is written.

Phases
------
``1a``  ``data/t4_dyn_pp_adapt.csv`` + ``data/t4_dyn_pp_trace.csv``
    Per model (seq=1024, prefill 128, decode 96, 2 interleaved repeats), three
    arms: static ``f32``, static ``q80`` and ``dynamic``.  The simulated link is
    identical for all three (``EDGEVISOR_PP_SIM_LINK_SCHEDULE``) and is anchored
    to the *measured* prefill length P so the drop lands inside decode:

        A  0 .. P+31      5000 Mbps      (f32 is affordable)
        B  P+32 .. P+63   15 Mbps        (dynamic has to fall back to Q80)
        C  P+64 .. end    5000 Mbps      (dynamic should climb back)

    Every decode token is written to ``t4_dyn_pp_trace.csv`` with its phase
    label, and the controller's own counters (``f32_sends``, ``q80_sends``,
    ``down_switches``, ``up_switches``, wire bytes, switch positions) come from
    ``[pp-dynamic]`` / ``[pp-dynamic-summary]`` / ``[pp-comm]``.

``1b``  ``data/t4_dyn_pp_quality.csv``
    Teacher-forced accuracy (seq=1024, 64 scored tokens) for
    ``f32`` / ``q80`` / ``dynamic``.  The dynamic arm's schedule holds the first
    half of the scored window at 5000 Mbps and the second half at 15 Mbps, so
    the scored logits really straddle the F32 -> Q80 switch.

``1c``  ``data/t4_dyn_pp_14b_perf.csv``
    Qwen3-14B, seq=1024, prefill 256, decode 48, two repeats, unpaced: f32 vs
    q80 vs dynamic latency plus per-token wire bytes.

``2a``  ``data/t4_shadow_kv_memory.csv``
    ``[kv-memory]`` per node for shadow f32/q4/q2 at depth 1 and 2, seq
    512/1024/2048 (14B at 512/1024).

``2b``  ``data/t4_shadow_kv_coverage.csv``
    Planner-chosen depth under a fixed ``EDGEVISOR_FREE_BYTES_OVERRIDE`` spare
    budget, recorded with the achieved ``total_redundant_layers`` and measured
    ``coverage_pct``.  The ladder is per model and calibrated from the planner's
    own ``shadow-cap`` response (scripts/calib.py), so every sweep spans
    0 -> partial -> complete cover.  A budget far below primary residency is
    kept in each ladder as the zero-coverage anchor.

``2c``  ``data/t4_shadow_kv_takeover.csv``
    A real stage-1 ``SIGKILL`` mid-decode, two repeats per arm, with pre-kill
    and post-takeover teacher-forced metrics scored against the same repeat's
    ``S0`` (f32 primary / f32 shadow) takeover run.

Usage:
    python3 run_dyn_suite.py --phase 1a
    python3 run_dyn_suite.py --phase all --models llama3.2-3b qwen3-8b
    python3 run_dyn_suite.py --report
"""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_dyn_common as C

REPEATS = 2
EVAL_LAST = 64
QUALITY_SEQ = 1024
QUALITY_PROMPT = QUALITY_SEQ - EVAL_LAST

ADAPT_CSV = os.path.join(C.DATA_DIR, "t4_dyn_pp_adapt.csv")
TRACE_CSV = os.path.join(C.DATA_DIR, "t4_dyn_pp_trace.csv")
PPQ_CSV = os.path.join(C.DATA_DIR, "t4_dyn_pp_quality.csv")
PPQ_RUNS_CSV = os.path.join(C.DATA_DIR, "t4_dyn_pp_quality_runs.csv")
P14_CSV = os.path.join(C.DATA_DIR, "t4_dyn_pp_14b_perf.csv")
MEM_CSV = os.path.join(C.DATA_DIR, "t4_shadow_kv_memory.csv")
COV_CSV = os.path.join(C.DATA_DIR, "t4_shadow_kv_coverage.csv")
TO_CSV = os.path.join(C.DATA_DIR, "t4_shadow_kv_takeover.csv")
TO_RUNS_CSV = os.path.join(C.DATA_DIR, "t4_shadow_kv_takeover_runs.csv")

LOG = C.LOG_DIR

ADAPT_CFG = {"seq": 1024, "prefill": 128, "decode": 96}
P14_CFG = {"seq": 1024, "prefill": 256, "decode": 48}

# Phase widths in decode tokens, exactly as the brief states them.
PHASE_B_OFFSET = 32
PHASE_C_OFFSET = 64

MEM_SEQS = {"llama3.2-3b": (512, 1024, 2048),
            "qwen3-8b": (512, 1024, 2048),
            "qwen3-14b": (512, 1024)}
MEM_DEPTHS = (1, 2)
MEM_STEPS = 12

# 2C geometry. kill = split_pos + TO_WARM, and the scored window is
# eval_last long, so `eval_last - TO_WARM` positions are post-takeover:
#   llama/8B  449 - 1 - 72 = 376  -> kill 384, 64 scored after it
#   14B       241 - 1 - 56 = 184  -> kill 192, 48 scored after it
TO_CFG = {
    "llama3.2-3b": {"seq": 1024, "prompt": 449, "eval_last": 72, "kill": 384},
    "qwen3-8b": {"seq": 1024, "prompt": 449, "eval_last": 72, "kill": 384},
    "qwen3-14b": {"seq": 512, "prompt": 241, "eval_last": 56, "kill": 192},
}
TO_WARM = 8
# Decode tokens collected after the takeover before the run is stopped.
DECODE_AFTER_TO = 16

# 2B spare-budget ladders calibrated at seq=1024 by scripts/calib.py. Each row
# starts at "no room at all" (redundancy all zero) and reaches full cover.
BUDGETS_MIB = {
    "llama3.2-3b": (512, 768, 1024, 1536, 2048),
    "qwen3-8b": (1024, 1536, 2048, 3072, 4096),
    "qwen3-14b": (2048, 3072, 4096, 6144, 8192),
}


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------

def decode_wire_per_tok(comm, mb, wire_per_tok):
    """Decode-only PP wire bytes per token on ONE hop.

    ``send_wire_bytes / send_calls`` mixes batched prefill forwards (one send
    carrying B tokens' worth of activation) with single-token decode forwards,
    so the mean understates the decode cost. A prefill microbatch of B tokens
    ships exactly B * wire_bytes_per_tok, which reconstructs the prefill share
    and leaves the decode share over the decode forward count.

    Only one hop is used: summing every sender multiplies both the byte total
    and the call count by the number of stages, which cancels in a mean but not
    once the prefill subtraction is applied to just one hop's worth.
    """
    senders = [r for r in comm if r["send_calls"] > 0]
    if not senders or not wire_per_tok:
        return None
    hop = next((r for r in senders if r["role"] == "worker"), senders[0])
    root_mb = [m for m in mb if m["node"] == 0]
    prefill_tokens = sum(m["batch_size"] for m in root_mb)
    prefill_fwds = len(root_mb)
    decode_fwds = hop["send_calls"] - prefill_fwds
    if decode_fwds <= 0:
        return None
    decode_bytes = hop["send_wire_bytes"] - prefill_tokens * wire_per_tok
    if decode_bytes <= 0:
        return None
    return decode_bytes / float(decode_fwds)


def schedule_abc(prefill):
    """Phase A / B / C anchored to the measured prefill length P."""
    a_end = prefill + PHASE_B_OFFSET
    c_start = prefill + PHASE_C_OFFSET
    return "0:5000,{0}:15,{1}:5000".format(a_end, c_start), a_end, c_start


def schedule_quality(prefill, eval_last):
    """F32 for the first half of the scored window, Q80 for the second half."""
    split_pos = prefill - 1 - eval_last
    mid = split_pos + eval_last // 2
    return "0:5000,{0}:15".format(mid), mid


def phase_of(pos, a_end, c_start):
    if pos < a_end:
        return "A"
    if pos < c_start:
        return "B"
    return "C"


def schedule_rate(pos, a_end, c_start):
    return 5000 if pos < a_end else (15 if pos < c_start else 5000)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def prompt_for(model_key, tokens):
    path, actual = C.sized_prompt(model_key, tokens)
    return path, actual


# ---------------------------------------------------------------------------
# Phase 1A: dynamic PP adaptation
# ---------------------------------------------------------------------------

ADAPT_FIELDS = [
    "run_id", "model", "arm", "seq_len", "prefill_tokens_requested",
    "decode_tokens_requested", "repeat", "ratios", "schedule", "phase_a_end",
    "phase_b_end", "prefill_tokens", "decode_tokens",
    "ttft_with_load_ms", "ttft_prefill_ms", "first_token_wall_ms",
    "tpot_ms", "tpot_median_ms", "p95_itl_ms", "max_itl_ms",
    "tpot_phase_a_ms", "tpot_phase_b_ms", "tpot_phase_c_ms",
    "n_phase_a", "n_phase_b", "n_phase_c",
    "wire_bytes_per_tok", "fp32_bytes_per_tok", "decode_wire_bytes_per_tok",
    "f32_sends", "q80_sends", "down_switches", "up_switches",
    "wire_bytes_total", "first_switch_pos", "first_switch_to",
    "switch_back_pos", "q80_share_pct", "decode_tok_s",
    "wall_s", "peak_vram_mib", "gpu_max_temp_c", "rc", "errors",
]

TRACE_FIELDS = [
    "run_id", "model", "arm", "repeat", "seq_len", "phase", "pos", "token",
    "wall_ms", "t_rel_s", "wire", "cum_f32_sends", "cum_q80_sends",
    "schedule_mbps",
]


def run_adapt_cell(model_key, arm, repeat, prompt, prefill_actual, ports):
    cfg = ADAPT_CFG
    seq, decode = cfg["seq"], cfg["decode"]
    sched, a_end, c_start = schedule_abc(prefill_actual)
    tag = "D1_{0}_{1}_r{2}".format(model_key, arm, repeat)
    log_dir = os.path.join(LOG, "1a")
    os.makedirs(log_dir, exist_ok=True)
    env = C.base_env(token_timing=True, mb_trace=True, schedule=sched,
                     extra={"EDGEVISOR_PP_DYNAMIC_TRACE": "1"})
    # The first [token-e2e] is the token produced right after prefill, so
    # `decode` more forwards after it need steps = prefill + decode.
    steps = min(seq, prefill_actual + decode)
    sampler = C.GpuSampler(0.05).start()
    try:
        with C.WorkerSet(env, ports.take(3), log_dir, tag) as ws:
            cmd = C.inference_cmd(model_key, seq, steps, ws.ports, prompt, pp_type=arm)
            res = C.run_root(cmd, env, os.path.join(log_dir, tag + ".root.log"),
                             tag, timeout=5400)
            wlogs = ws.logs()
    finally:
        sampler.stop()
    C.wait_gpus_idle(240)

    texts = {"root": res.text}
    for i, txt in enumerate(wlogs):
        texts["w{0}".format(i + 1)] = txt

    tokens = C.parse_tokens(res.text)
    mb = C.parse_mb_trace(res.text)
    comm = C.parse_pp_comm(texts)
    samples, switches, summaries = C.parse_pp_dynamic(texts)

    prefill_tokens = (tokens[0]["pos"] + 1) if tokens else None
    decode_tokens = tokens[1:] if len(tokens) > 1 else []
    walls = [t["wall_ms"] for t in decode_tokens]

    def phase_walls(ph):
        return [t["wall_ms"] for t in decode_tokens
                if phase_of(t["pos"], a_end, c_start) == ph]

    root_mb = [m for m in mb if m["node"] == 0]
    ttft_prefill = (sum(m["forward_wall_us"] for m in root_mb) / 1000.0) if root_mb else None

    senders = [r for r in comm if r["send_calls"] > 0]
    send_bytes_total = sum(r["send_wire_bytes"] for r in senders)
    wire_per_tok = next((r["wire_bytes_per_tok"] for r in senders if r["role"] == "worker"),
                        None) or (senders[0]["wire_bytes_per_tok"] if senders else None)
    fp32_per_tok = next((r["fp32_bytes_per_tok"] for r in senders if r["role"] == "worker"),
                        None) or (senders[0]["fp32_bytes_per_tok"] if senders else None)

    f32_sends = sum(s["f32_sends"] for s in summaries)
    q80_sends = sum(s["q80_sends"] for s in summaries)
    down = sum(s["down_switches"] for s in summaries)
    up = sum(s["up_switches"] for s in summaries)

    ordered = sorted(switches, key=lambda s: s["pos"])
    first_switch = ordered[0] if ordered else None
    back = next((s for s in ordered if s["from"] == "Q80" and s["to"] == "F32"), None)

    # Trace rows: the phase label is the one the schedule implies, and the
    # cumulative send counters come from the controller's own per-send samples.
    trace_rows = []
    rel_by_pos = {}
    for rel, line in res.stamps:
        for m in C.TOKEN_E2E_RE.finditer(line):
            pos = int(m.group("pos"))
            if pos not in rel_by_pos:
                rel_by_pos[pos] = rel
    sample_by_pos = {}
    for s in samples:
        sample_by_pos.setdefault(s["pos"], []).append(s["wire"])
    cum_f32 = cum_q80 = 0
    for t in tokens:
        p = t["pos"]
        wires = sample_by_pos.get(p, [])
        w = wires[0] if wires else ""
        if w == "F32":
            cum_f32 += 1
        elif w == "Q80":
            cum_q80 += 1
        trace_rows.append({
            "run_id": tag, "model": model_key, "arm": arm, "repeat": repeat,
            "seq_len": seq, "phase": phase_of(p, a_end, c_start),
            "pos": p, "token": t["token"], "wall_ms": "%.3f" % t["wall_ms"],
            "t_rel_s": "" if p not in rel_by_pos else "%.4f" % rel_by_pos[p],
            "wire": w, "cum_f32_sends": cum_f32, "cum_q80_sends": cum_q80,
            "schedule_mbps": schedule_rate(p, a_end, c_start),
        })

    pa, pb, pc = phase_walls("A"), phase_walls("B"), phase_walls("C")
    rec = {
        "run_id": tag, "model": model_key, "arm": arm, "seq_len": seq,
        "prefill_tokens_requested": cfg["prefill"],
        "decode_tokens_requested": decode, "repeat": repeat,
        "ratios": C.MODELS[model_key]["ratios"],
        "schedule": sched, "phase_a_end": a_end, "phase_b_end": c_start,
        "prefill_tokens": prefill_tokens,
        "decode_tokens": len(decode_tokens),
        "ttft_with_load_ms": "%.1f" % (res.t_first_token * 1000.0) if res.t_first_token else "",
        "ttft_prefill_ms": "" if ttft_prefill is None else "%.1f" % ttft_prefill,
        "first_token_wall_ms": "" if not tokens else "%.2f" % tokens[0]["wall_ms"],
        "tpot_ms": C.fmt(C.mean(walls), 3),
        "tpot_median_ms": C.fmt(C.median(walls), 3),
        "p95_itl_ms": C.fmt(C.percentile(walls, 95), 3),
        "max_itl_ms": C.fmt(max(walls) if walls else None, 2),
        "tpot_phase_a_ms": C.fmt(C.median(pa), 3),
        "tpot_phase_b_ms": C.fmt(C.median(pb), 3),
        "tpot_phase_c_ms": C.fmt(C.median(pc), 3),
        "n_phase_a": len(pa), "n_phase_b": len(pb), "n_phase_c": len(pc),
        "wire_bytes_per_tok": "" if wire_per_tok is None else wire_per_tok,
        "fp32_bytes_per_tok": "" if fp32_per_tok is None else fp32_per_tok,
        "decode_wire_bytes_per_tok": C.fmt(
            decode_wire_per_tok(comm, mb, wire_per_tok), 1),
        "f32_sends": f32_sends, "q80_sends": q80_sends,
        "down_switches": down, "up_switches": up,
        "wire_bytes_total": send_bytes_total,
        "first_switch_pos": "" if not first_switch else first_switch["pos"],
        "first_switch_to": "" if not first_switch else first_switch["to"],
        "switch_back_pos": "" if not back else back["pos"],
        "q80_share_pct": ("%.2f" % (100.0 * q80_sends / float(f32_sends + q80_sends))
                          if (f32_sends + q80_sends) else ""),
        "decode_tok_s": C.fmt(1000.0 / C.mean(walls), 2) if C.mean(walls) else "",
        "wall_s": "%.1f" % res.wall_s,
        "peak_vram_mib": "|".join(str(v) for v in sampler.peak_all()),
        "gpu_max_temp_c": "|".join(str(v) for v in sampler.temp_all()),
        "rc": res.rc,
        "errors": "; ".join(C.error_lines(res.text)[:2]),
    }
    return rec, trace_rows, res, texts


def phase_1a(args):
    C.ensure_dirs()
    os.makedirs(os.path.join(LOG, "1a"), exist_ok=True)
    ports = C.PortAllocator(base=31701)
    done = C.done_keys(ADAPT_CSV, ("model", "arm", "repeat"))
    prompts = {}
    for model_key in args.models:
        prompt, actual = prompt_for(model_key, ADAPT_CFG["prefill"])
        prompts[model_key] = (prompt, actual)
        print("[1a] {0} prompt tokens={1} chars={2}".format(
            model_key, actual, len(prompt)), flush=True)

    plan = []
    for repeat in range(1, REPEATS + 1):
        for model_key in args.models:
            for arm in C.PP_ARMS:
                plan.append((repeat, model_key, arm))

    for i, (repeat, model_key, arm) in enumerate(plan, 1):
        if (model_key, arm, str(repeat)) in done:
            print("[1a] {0}/{1} skip {2}/{3}/r{4}".format(
                i, len(plan), model_key, arm, repeat), flush=True)
            continue
        prompt, actual = prompts[model_key]
        print("[1a] {0}/{1} rep={2} {3}/{4}".format(i, len(plan), repeat, model_key, arm),
              flush=True)
        rec, trace, _res, _texts = run_adapt_cell(model_key, arm, repeat, prompt, actual, ports)
        C.append_row(ADAPT_CSV, rec, ADAPT_FIELDS)
        for row in trace:
            C.append_row(TRACE_CSV, row, TRACE_FIELDS)
        done.add((model_key, arm, str(repeat)))
        print("    prefill={0} dec={1} tpot={2} A={3} B={4} C={5} f32s={6} q80s={7} "
              "down={8} up={9} sw@{10} back@{11} wireB={12} rc={13}".format(
                  rec["prefill_tokens"], rec["decode_tokens"], rec["tpot_median_ms"],
                  rec["tpot_phase_a_ms"], rec["tpot_phase_b_ms"], rec["tpot_phase_c_ms"],
                  rec["f32_sends"], rec["q80_sends"], rec["down_switches"],
                  rec["up_switches"], rec["first_switch_pos"] or "-",
                  rec["switch_back_pos"] or "-", rec["wire_bytes_total"], rec["rc"]),
              flush=True)

    print("[1a] adapt rows={0} trace rows={1}".format(
        len(C.read_csv(ADAPT_CSV)), len(C.read_csv(TRACE_CSV))), flush=True)


# ---------------------------------------------------------------------------
# Phase 1B: dynamic PP quality
# ---------------------------------------------------------------------------

PPQ_FIELDS = [
    "model", "arm", "seq_len", "tokens_eval", "prompt_tokens", "schedule",
    "f32_half_until", "mean_nll", "eval_ppl", "ppl_rel_pct_vs_f32",
    "logits_mse", "logits_mae", "logits_max_abs", "logits_cosine",
    "kl_div_vs_f32", "top1_match_rate", "top1_matches",
    "greedy_prefix_chars", "greedy_exact",
    "f32_sends", "q80_sends", "down_switches", "up_switches",
    "wire_bytes_total", "rc", "wall_s", "gen_text",
]

PPQ_RUNS_FIELDS = [
    "run_id", "model", "arm", "seq_len", "tokens_eval", "prompt_tokens",
    "mean_nll", "eval_ppl", "schedule", "rc", "wall_s", "errors",
]


def run_ppq_cell(model_key, arm, prompt, prefill_actual, ports):
    tag = "Q2_{0}_{1}".format(model_key, arm)
    log_dir = os.path.join(LOG, "1b")
    bin_dir = os.path.join(LOG, "1b_bins")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(bin_dir, exist_ok=True)
    ppl_path = os.path.join(log_dir, tag + ".ppl.jsonl")
    bin_path = os.path.join(bin_dir, tag + ".logits.bin")
    for p in (ppl_path, bin_path):
        if os.path.exists(p):
            os.remove(p)

    sched, mid = schedule_quality(prefill_actual, EVAL_LAST)
    env = C.base_env(token_timing=False, schedule=sched)
    env["EDGEVISOR_TEACHER_FORCE_EVAL_LAST"] = str(EVAL_LAST)
    env["EDGEVISOR_EVAL_PPL_FILE"] = ppl_path
    env["EDGEVISOR_EVAL_LOGITS_BIN"] = bin_path

    sampler = C.GpuSampler(0.1).start()
    try:
        with C.WorkerSet(env, ports.take(3), log_dir, tag) as ws:
            cmd = C.inference_cmd(model_key, QUALITY_SEQ, QUALITY_SEQ, ws.ports, prompt,
                                  pp_type=arm, last_stage_sampling=False)
            res = C.run_root(cmd, env, os.path.join(log_dir, tag + ".root.log"),
                             tag, timeout=7200)
            wlogs = ws.logs()
    finally:
        sampler.stop()
    C.wait_gpus_idle(240)

    texts = {"root": res.text}
    for i, txt in enumerate(wlogs):
        texts["w{0}".format(i + 1)] = txt
    tokens_eval, mean_nll, ppl, _split, prompt_tokens = C.eval_summary(res)
    comm = C.parse_pp_comm(texts)
    _, _, summaries = C.parse_pp_dynamic(texts)
    senders = [r for r in comm if r["send_calls"] > 0]
    return {
        "tag": tag, "rc": res.rc, "wall_s": res.wall_s,
        "tokens_eval": tokens_eval, "mean_nll": mean_nll, "ppl": ppl,
        "prompt_tokens": prompt_tokens, "text": C.extract_eval_text(res, prompt),
        "bin_path": bin_path, "ppl_path": ppl_path, "log_path": res.log_path,
        "schedule": sched, "mid": mid,
        "f32_sends": sum(s["f32_sends"] for s in summaries),
        "q80_sends": sum(s["q80_sends"] for s in summaries),
        "down_switches": sum(s["down_switches"] for s in summaries),
        "up_switches": sum(s["up_switches"] for s in summaries),
        "wire_bytes_total": sum(r["send_wire_bytes"] for r in senders),
        "errors": "; ".join(C.error_lines(res.text)[:2]),
    }


def phase_1b(args):
    C.ensure_dirs()
    ports = C.PortAllocator(base=31701)
    rows = []
    for model_key in args.models:
        vocab = C.MODELS[model_key]["vocab"]
        prompt, actual = prompt_for(model_key, QUALITY_PROMPT)
        print("[1b] {0} prompt tokens={1}".format(model_key, actual), flush=True)
        cells = {}
        # f32 is the reference, so it runs first and its bin stays on disk
        # while every other arm is scored against it.
        for arm in ("f32", "q80", "dynamic"):
            print("[1b] {0}/{1}".format(model_key, arm), flush=True)
            cell = run_ppq_cell(model_key, arm, prompt, actual, ports)
            cells[arm] = cell
            C.append_row(PPQ_RUNS_CSV, {
                "run_id": cell["tag"], "model": model_key, "arm": arm,
                "seq_len": QUALITY_SEQ, "tokens_eval": cell["tokens_eval"],
                "prompt_tokens": cell["prompt_tokens"] or "",
                "mean_nll": "" if cell["mean_nll"] is None else "%.6f" % cell["mean_nll"],
                "eval_ppl": "" if cell["ppl"] is None else "%.6f" % cell["ppl"],
                "schedule": cell["schedule"], "rc": cell["rc"],
                "wall_s": "%.1f" % cell["wall_s"], "errors": cell["errors"],
            }, PPQ_RUNS_FIELDS)
            print("    rc={0} tokens={1} ppl={2} chars={3}".format(
                cell["rc"], cell["tokens_eval"], C.fmt(cell["ppl"], 4),
                len(cell["text"])), flush=True)

        ref = cells["f32"]
        for arm in ("f32", "q80", "dynamic"):
            cell = cells[arm]
            rec = {
                "model": model_key, "arm": arm, "seq_len": QUALITY_SEQ,
                "tokens_eval": cell["tokens_eval"],
                "prompt_tokens": cell["prompt_tokens"] or "",
                "schedule": cell["schedule"] if arm == "dynamic" else "",
                "f32_half_until": cell["mid"] if arm == "dynamic" else "",
                "mean_nll": "" if cell["mean_nll"] is None else "%.6f" % cell["mean_nll"],
                "eval_ppl": "" if cell["ppl"] is None else "%.6f" % cell["ppl"],
                "rc": cell["rc"], "wall_s": "%.1f" % cell["wall_s"],
                "gen_text": cell["text"],
                "f32_sends": cell["f32_sends"], "q80_sends": cell["q80_sends"],
                "down_switches": cell["down_switches"],
                "up_switches": cell["up_switches"],
                "wire_bytes_total": cell["wire_bytes_total"],
            }
            if cell["ppl"] is not None and ref["ppl"]:
                rec["ppl_rel_pct_vs_f32"] = "%.4f" % (
                    100.0 * (cell["ppl"] - ref["ppl"]) / ref["ppl"])
            if (ref["tokens_eval"] > 0 and cell["tokens_eval"] > 0
                    and os.path.exists(ref["bin_path"]) and os.path.exists(cell["bin_path"])):
                try:
                    a = C.read_logits(ref["bin_path"], vocab, cell["tokens_eval"])
                    b = C.read_logits(cell["bin_path"], vocab, cell["tokens_eval"])
                    m = C.compare_rows(a, b)
                    rec["logits_mse"] = "%.6e" % m["logits_mse"]
                    rec["logits_mae"] = "%.6e" % m["logits_mae"]
                    rec["logits_max_abs"] = "%.6f" % m["logits_max_abs"]
                    rec["logits_cosine"] = "%.8f" % m["logits_cosine"]
                    rec["kl_div_vs_f32"] = "%.6e" % m["kl_div"]
                    rec["top1_matches"] = m["top1_match"]
                    rec["top1_match_rate"] = "%.4f" % (
                        m["top1_match"] / float(cell["tokens_eval"]))
                except Exception as exc:              # noqa: BLE001
                    print("    !! logits compare failed: {0}".format(exc), flush=True)
            share, exact = C.text_prefix_agreement(ref["text"], cell["text"])
            rec["greedy_prefix_chars"] = share
            rec["greedy_exact"] = 1 if exact else 0
            rows.append(rec)
            print("    [{0}/{1}] ppl={2} rel={3}% kl={4} top1={5} prefix={6}".format(
                model_key, arm, C.fmt(rec.get("eval_ppl"), 4),
                rec.get("ppl_rel_pct_vs_f32", "-"), rec.get("kl_div_vs_f32", "-"),
                rec.get("top1_match_rate", "-"), share), flush=True)
        for arm in cells:
            try:
                os.remove(cells[arm]["bin_path"])
            except OSError:
                pass

    C.write_csv(PPQ_CSV, rows, PPQ_FIELDS)
    print("[1b] wrote {0} rows -> {1}".format(len(rows), PPQ_CSV), flush=True)


# ---------------------------------------------------------------------------
# Phase 1C: 14B unpaced perf
# ---------------------------------------------------------------------------

P14_FIELDS = [
    "run_id", "model", "arm", "repeat", "seq_len", "prefill_tokens_requested",
    "decode_tokens_requested", "paced", "prefill_tokens", "decode_tokens",
    "ttft_with_load_ms", "ttft_prefill_ms", "first_token_wall_ms",
    "tpot_ms", "tpot_median_ms", "p95_itl_ms", "max_itl_ms", "decode_tok_s",
    "wire_bytes_per_tok", "fp32_bytes_per_tok", "decode_wire_bytes_per_tok",
    "bytes_per_hop_observed",
    "send_wire_bytes_total", "pp_send_calls",
    "f32_sends", "q80_sends", "down_switches", "up_switches",
    "wall_s", "peak_vram_mib", "gpu_max_temp_c", "rc", "errors",
]


def phase_1c(args):
    C.ensure_dirs()
    os.makedirs(os.path.join(LOG, "1c"), exist_ok=True)
    ports = C.PortAllocator(base=31701)
    model_key = "qwen3-14b"
    prompt, actual = prompt_for(model_key, P14_CFG["prefill"])
    print("[1c] {0} prompt tokens={1}".format(model_key, actual), flush=True)
    done = C.done_keys(P14_CSV, ("arm", "repeat"))
    plan = [(r, a) for r in range(1, REPEATS + 1) for a in C.PP_ARMS]
    for i, (repeat, arm) in enumerate(plan, 1):
        if (arm, str(repeat)) in done:
            print("[1c] {0}/{1} skip {2} r{3}".format(i, len(plan), arm, repeat), flush=True)
            continue
        tag = "P14_{0}_r{1}".format(arm, repeat)
        print("[1c] {0}/{1} {2} repeat={3}".format(i, len(plan), arm, repeat), flush=True)
        # No schedule at all: this is the unpaced control, so the wire-format
        # decision cannot be driven by a simulated bottleneck.
        env = C.base_env(token_timing=True, mb_trace=True)
        sampler = C.GpuSampler(0.05).start()
        try:
            with C.WorkerSet(env, ports.take(3), os.path.join(LOG, "1c"), tag) as ws:
                cmd = C.inference_cmd(model_key, P14_CFG["seq"],
                                      actual + P14_CFG["decode"], ws.ports,
                                      prompt, pp_type=arm)
                res = C.run_root(cmd, env, os.path.join(LOG, "1c", tag + ".root.log"),
                                 tag, timeout=7200)
                wlogs = ws.logs()
        finally:
            sampler.stop()
        C.wait_gpus_idle(300)

        texts = {"root": res.text}
        for j, txt in enumerate(wlogs):
            texts["w{0}".format(j + 1)] = txt
        tokens = C.parse_tokens(res.text)
        decode = tokens[1:] if len(tokens) > 1 else []
        walls = [t["wall_ms"] for t in decode]
        mb = C.parse_mb_trace(res.text)
        root_mb = [m for m in mb if m["node"] == 0]
        comm = C.parse_pp_comm(texts)
        _, _, summaries = C.parse_pp_dynamic(texts)
        senders = [r for r in comm if r["send_calls"] > 0]
        send_bytes = sum(r["send_wire_bytes"] for r in senders)
        send_calls = sum(r["send_calls"] for r in senders)
        rec = {
            "run_id": tag, "model": model_key, "arm": arm, "repeat": repeat,
            "seq_len": P14_CFG["seq"],
            "prefill_tokens_requested": P14_CFG["prefill"],
            "decode_tokens_requested": P14_CFG["decode"], "paced": 0,
            "prefill_tokens": (tokens[0]["pos"] + 1) if tokens else "",
            "decode_tokens": len(decode),
            "ttft_with_load_ms": "%.1f" % (res.t_first_token * 1000.0) if res.t_first_token else "",
            "ttft_prefill_ms": "%.1f" % (sum(m["forward_wall_us"] for m in root_mb) / 1000.0)
            if root_mb else "",
            "first_token_wall_ms": "%.2f" % tokens[0]["wall_ms"] if tokens else "",
            "tpot_ms": C.fmt(C.mean(walls), 3),
            "tpot_median_ms": C.fmt(C.median(walls), 3),
            "p95_itl_ms": C.fmt(C.percentile(walls, 95), 3),
            "max_itl_ms": C.fmt(max(walls) if walls else None, 2),
            "decode_tok_s": C.fmt(1000.0 / C.mean(walls), 2) if C.mean(walls) else "",
            "wire_bytes_per_tok": next((r["wire_bytes_per_tok"] for r in senders
                                        if r["role"] == "worker"), ""),
            "fp32_bytes_per_tok": next((r["fp32_bytes_per_tok"] for r in senders
                                        if r["role"] == "worker"), ""),
            "decode_wire_bytes_per_tok": C.fmt(decode_wire_per_tok(
                comm, mb, next((r["wire_bytes_per_tok"] for r in senders
                                if r["role"] == "worker"), None)), 1),
            "bytes_per_hop_observed": C.fmt(send_bytes / float(send_calls), 1) if send_calls else "",
            "send_wire_bytes_total": send_bytes, "pp_send_calls": send_calls,
            "f32_sends": sum(s["f32_sends"] for s in summaries),
            "q80_sends": sum(s["q80_sends"] for s in summaries),
            "down_switches": sum(s["down_switches"] for s in summaries),
            "up_switches": sum(s["up_switches"] for s in summaries),
            "wall_s": "%.1f" % res.wall_s,
            "peak_vram_mib": "|".join(str(v) for v in sampler.peak_all()),
            "gpu_max_temp_c": "|".join(str(v) for v in sampler.temp_all()),
            "rc": res.rc,
            "errors": "; ".join(C.error_lines(res.text)[:2]),
        }
        C.append_row(P14_CSV, rec, P14_FIELDS)
        print("    tpot={0} wire/tok={1} bytes/hop={2} f32s={3} q80s={4} rc={5}".format(
            rec["tpot_median_ms"], rec["wire_bytes_per_tok"],
            rec["bytes_per_hop_observed"], rec["f32_sends"], rec["q80_sends"],
            rec["rc"]), flush=True)


# ---------------------------------------------------------------------------
# Phase 2A: shadow KV memory
# ---------------------------------------------------------------------------

MEM_FIELDS = [
    "run_id", "model", "primary_kv_type", "shadow_kv_type", "seq_len",
    "shadow_depth_requested", "shadow_depth_spec", "shadow_layers",
    "node", "role", "primary_kv_bytes", "shadow_kv_bytes",
    "meta_and_residual_bytes", "temp_scratch_bytes", "total_kv_bytes",
    "fp32_equiv_bytes", "compression_ratio", "savings_pct",
    "device_vram_delta_bytes", "shadow_bytes_per_layer",
    "shadow_bytes_per_layer_side", "total_kv_ratio_vs_shadow_f32",
    "peak_vram_mib", "peak_vram_all_gpus_mib", "rc", "status", "errors",
]


def phase_2a(args):
    C.ensure_dirs()
    os.makedirs(os.path.join(LOG, "2a"), exist_ok=True)
    ports = C.PortAllocator(base=31701)
    done = C.done_keys(MEM_CSV, ("model", "shadow_kv_type", "seq_len",
                                 "shadow_depth_requested"))
    cells = [(m, s, sh, d) for m in args.models for s in MEM_SEQS[m]
             for sh in C.SHADOW_ARMS for d in MEM_DEPTHS]

    for i, (model_key, seq, shadow, depth) in enumerate(cells, 1):
        if (model_key, shadow, str(seq), str(depth)) in done:
            print("[2a] {0}/{1} skip {2}/{3}/s{4}/d{5}".format(
                i, len(cells), model_key, shadow, seq, depth), flush=True)
            continue
        tag = "M_{0}_{1}_s{2}_d{3}".format(model_key, shadow, seq, depth)
        print("[2a] {0}/{1} {2} shadow={3} seq={4} depth={5}".format(
            i, len(cells), model_key, shadow, seq, depth), flush=True)
        env = C.base_env(token_timing=False, depth=depth, kv="f32", shadow=shadow)
        env["EDGEVISOR_BUBBLE_SHADOW_KV"] = "1"
        env["EDGEVISOR_COVERAGE_POLICY"] = "edgevisor"
        sampler = C.GpuSampler(0.05).start()
        try:
            with C.WorkerSet(env, ports.take(3), os.path.join(LOG, "2a"), tag) as ws:
                cmd = C.inference_cmd(model_key, seq, MEM_STEPS, ws.ports, "Hi",
                                      pp_type="f32", last_stage_sampling=False)
                res = C.run_root(cmd, env, os.path.join(LOG, "2a", tag + ".root.log"),
                                 tag, timeout=3600)
                wlogs = ws.logs()
        finally:
            sampler.stop()
        C.wait_gpus_idle(240)
        texts = {"root": res.text}
        for j, txt in enumerate(wlogs):
            texts["w{0}".format(j + 1)] = txt
        kv = C.parse_kv_memory(texts)
        spec = C.depth_spec(depth)
        layers = C.depth_pairs(spec)
        for r in kv:
            sides = 1 if r["node"] in (0, 3) else 2
            per_node_layers = depth * sides
            C.append_row(MEM_CSV, {
                "run_id": tag, "model": model_key,
                "primary_kv_type": "f32", "shadow_kv_type": shadow,
                "seq_len": seq, "shadow_depth_requested": depth,
                "shadow_depth_spec": spec, "shadow_layers": layers,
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
                "shadow_bytes_per_layer": int(r["shadow_kv_bytes"] / per_node_layers)
                if per_node_layers else "",
                "shadow_bytes_per_layer_side": int((r["shadow_kv_bytes"] / sides) / depth)
                if depth else "",
                "peak_vram_mib": sampler.peak_all()[r["node"]] if r["node"] < 4 else "",
                "peak_vram_all_gpus_mib": "|".join(str(v) for v in sampler.peak_all()),
                "rc": res.rc,
                "status": "ok" if res.rc == 0 and len(kv) == 4 else "incomplete",
                "errors": "; ".join(C.error_lines(res.text)[:2]),
            }, MEM_FIELDS)
        done.add((model_key, shadow, str(seq), str(depth)))
        print("    rc={0} nodes={1} total={2} shadow={3} ratio={4}".format(
            res.rc, len(kv),
            "/".join(str(r["total_kv_bytes"]) for r in kv),
            "/".join(str(r["shadow_kv_bytes"]) for r in kv),
            "/".join("%.3f" % r["compression_ratio"] for r in kv)), flush=True)

    # The f32-shadow row of the same cell is the like-for-like denominator for
    # "how much did the shadow compression actually save".
    rows = C.read_csv(MEM_CSV)
    base = {}
    for r in rows:
        if r.get("shadow_kv_type") == "f32" and r.get("status") == "ok":
            base[(r["model"], r["seq_len"], r["shadow_depth_requested"], r["node"])] = r
    for r in rows:
        b = base.get((r.get("model"), r.get("seq_len"),
                      r.get("shadow_depth_requested"), r.get("node")))
        if b and r.get("total_kv_bytes"):
            try:
                r["total_kv_ratio_vs_shadow_f32"] = "%.4f" % (
                    float(r["total_kv_bytes"]) / float(b["total_kv_bytes"]))
            except (TypeError, ValueError, ZeroDivisionError):
                pass
    C.write_csv(MEM_CSV, rows, MEM_FIELDS)
    print("[2a] rows={0} -> {1}".format(len(rows), MEM_CSV), flush=True)


# ---------------------------------------------------------------------------
# Phase 2B: planner-chosen depth under a fixed spare budget
# ---------------------------------------------------------------------------

COV_FIELDS = [
    "model", "shadow_kv_type", "seq_len", "budget_mib", "budget_bytes",
    "depth_mode", "redundancy_spec", "redundant_boundary_layers",
    "total_redundant_layers", "planner_caps_all_stages",
    "planner_mixed_caps_all_stages", "planner_mixed_fp32_all_stages",
    "planner_primary_ratio", "planner_shadow_ratio",
    "stage1_prefix", "stage1_suffix", "stage2_prefix", "stage2_suffix",
    "stage1_coverage_pct", "stage2_coverage_pct",
    "mean_coverage_pct", "min_coverage_pct",
    "placement_cover_stage1", "placement_cover_stage2",
    "full_cover", "shadow_alloc_bypass", "rc", "wall_s", "errors",
]


def phase_2b(args):
    C.ensure_dirs()
    os.makedirs(os.path.join(LOG, "2b"), exist_ok=True)
    ports = C.PortAllocator(base=31701)
    seq = 1024
    rows = []
    for model_key in args.models:
        prompt, actual = prompt_for(model_key, seq - 64)
        print("[2b] {0} prompt tokens={1}".format(model_key, actual), flush=True)
        for shadow in C.SHADOW_ARMS:
            for mib in BUDGETS_MIB[model_key]:
                tag = "C_{0}_{1}_{2}M".format(model_key, shadow, mib)
                print("[2b]   {0} shadow={1} budget={2}M".format(model_key, shadow, mib),
                      flush=True)
                env = C.base_env(token_timing=False, kv="f32", shadow=shadow,
                                 budget_bytes=mib * 1024 * 1024)
                env["EDGEVISOR_BUBBLE_SHADOW_KV"] = "1"
                env["EDGEVISOR_COVERAGE_POLICY"] = "edgevisor"
                # The planner answers at startup, but the run still has to be a
                # legal one: steps must clear the prompt or the root aborts.
                with C.WorkerSet(env, ports.take(3), os.path.join(LOG, "2b"), tag) as ws:
                    cmd = C.inference_cmd(model_key, seq, actual + 4, ws.ports, prompt,
                                          pp_type="f32", last_stage_sampling=False)
                    res = C.run_root(cmd, env, os.path.join(LOG, "2b", tag + ".root.log"),
                                     tag, timeout=3600)
                    _ = ws.logs()
                C.wait_gpus_idle(240)

                cap = C.parse_shadow_cap(res.text)
                cover = C.parse_stage_coverage(res.text)
                red = C.parse_redundancy(res.text) or ""
                mid = [c for c in cover if not c["edge"]]
                by_stage = {c["stage"]: c for c in mid}
                pcts = [c["coverage_pct"] for c in mid if c["coverage_pct"] is not None]
                # One admitted copy per (stage, boundary side) is one redundant
                # layer mark, so the boundary spec's sum is that count.
                per_boundary = C.depth_pairs(red) if red else 0
                mat = C.parse_materialization(res.text)
                mixed = cap["mixed"]
                full = bool(pcts) and all(p >= 99.999 for p in pcts)
                rows.append({
                    "model": model_key, "shadow_kv_type": shadow, "seq_len": seq,
                    "budget_mib": mib, "budget_bytes": mib * 1024 * 1024,
                    "depth_mode": "planner",
                    "redundancy_spec": red,
                    "redundant_boundary_layers": per_boundary,
                    "total_redundant_layers": mat if mat is not None else per_boundary,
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
                    "full_cover": 1 if full else 0,
                    "shadow_alloc_bypass": cap["bypass"] or "",
                    "rc": res.rc, "wall_s": "%.1f" % res.wall_s,
                    "errors": "; ".join(C.error_lines(res.text)[:2]),
                })
                print("      red={0} layers={1} mean_cov={2}% rc={3}".format(
                    red or "-", rows[-1]["total_redundant_layers"],
                    rows[-1]["mean_coverage_pct"], res.rc), flush=True)
    C.write_csv(COV_CSV, rows, COV_FIELDS)
    print("[2b] wrote {0} rows -> {1}".format(len(rows), COV_CSV), flush=True)


# ---------------------------------------------------------------------------
# Phase 2C: SIGKILL takeover with post-takeover quality
# ---------------------------------------------------------------------------

TO_FIELDS = [
    "model", "arm", "shadow_kv_type", "primary_kv_type", "seq_len",
    "prompt_tokens", "eval_last_requested", "repeat", "window", "n_positions",
    "mean_nll", "ppl", "ppl_rel_pct_vs_s0", "logits_mse", "logits_cosine",
    "kl_vs_s0", "top1_matches", "top1_rate",
    "takeover", "killed_after", "split_pos", "convert_count", "convert_us_total",
    "takeover_latency_ms", "tpot_before_ms", "tpot_after_ms",
    "tpot_decode_after_ms", "rc", "errors",
]

TO_RUNS_FIELDS = [
    "run_id", "model", "arm", "repeat", "seq_len", "prompt_tokens",
    "ppl_rows", "logits_bytes", "split_pos", "kill_at", "killed_after",
    "takeover", "takeover_stop_reason", "convert_count", "convert_us_total",
    "takeover_latency_ms", "tpot_before_ms", "tpot_after_ms", "n_tokens_before",
    "n_tokens_after", "tpot_decode_after_ms", "n_decode_after", "rc", "wall_s",
    "errors",
]


def _eval_from_stamps(stamps):
    tokens_eval, mean_nll, ppl, split_pos, prompt_tokens = 0, None, None, None, None
    for _ts, line in stamps:
        if "[ppl-eval] teacher_forced_last=" in line:
            m = re.search(r"split_pos=(\d+) prompt_tokens=(\d+)", line)
            if m:
                split_pos = int(m.group(1))
                prompt_tokens = int(m.group(2))
        elif "[ppl-eval] tokens=" in line:
            for part in line.split():
                if part.startswith("tokens="):
                    tokens_eval = int(part.split("=")[1])
                elif part.startswith("mean_nll="):
                    mean_nll = float(part.split("=")[1])
                elif part.startswith("ppl="):
                    ppl = float(part.split("=")[1])
    return tokens_eval, mean_nll, ppl, split_pos, prompt_tokens


def load_ppl_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_takeover(model_key, shadow, repeat, prompt, cfg, ports):
    """One SIGKILL takeover. shadow='f32' is the S0 reference arm."""
    seq = cfg["seq"]
    ratios = C.MODELS[model_key]["takeover_ratios"]
    tag = "T_{0}_{1}_r{2}".format(model_key, shadow, repeat)
    log_dir = os.path.join(LOG, "2c")
    bin_dir = os.path.join(LOG, "2c_bins")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(bin_dir, exist_ok=True)
    ppl_path = os.path.join(log_dir, tag + ".ppl.jsonl")
    bin_path = os.path.join(bin_dir, tag + ".logits.bin")
    for p in (ppl_path, bin_path):
        if os.path.exists(p):
            os.remove(p)

    # Token timing is on because the before/after TPOT split needs a per-token
    # wall clock; it does not touch the teacher-forced logits, which are read
    # from EDGEVISOR_EVAL_LOGITS_BIN rather than from the transcript.
    env = C.base_env(token_timing=True, mb_trace=True, kv="f32", shadow=shadow, depth=2)
    env["EDGEVISOR_BUBBLE_SHADOW_KV"] = "1"
    env["EDGEVISOR_COVERAGE_POLICY"] = "edgevisor"
    env["EDGEVISOR_TEACHER_FORCE_EVAL_LAST"] = str(cfg["eval_last"])
    env["EDGEVISOR_EVAL_PPL_FILE"] = ppl_path
    env["EDGEVISOR_EVAL_LOGITS_BIN"] = bin_path
    env["EDGEVISOR_MICROBATCH_RUN_ID"] = "to"
    # A dead peer has to be noticed in seconds, not the 20s default, or the
    # root waits on a socket long enough to blur the takeover latency.
    env["EDGEVISOR_TCP_KEEPIDLE_S"] = "2"
    env["EDGEVISOR_TCP_KEEPINTVL_S"] = "1"
    env["EDGEVISOR_TCP_KEEPCNT"] = "3"
    env["EDGEVISOR_TCP_USER_TIMEOUT_MS"] = "4000"
    env["EDGEVISOR_SYNC_ENV_VARS"] = "EDGEVISOR_TCP_USER_TIMEOUT_MS"

    log_path = os.path.join(log_dir, tag + ".root.log")
    t0 = time.time()
    ws = C.WorkerSet(env, ports.take(3), log_dir, tag).start()
    cmd = C.inference_cmd(model_key, seq, seq, ws.ports, prompt, ratios=ratios,
                          pp_type="f32", last_stage_sampling=False)

    stamps = []
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1,
                            start_new_session=True)
    fh = open(log_path, "w")

    def reader():
        for line in proc.stdout:
            fh.write(line)
            fh.flush()
            stamps.append((time.time() - t0, line.rstrip("\n")))

    th = threading.Thread(target=reader, daemon=True)
    th.start()

    kill_at = cfg["kill"]
    killed = False
    killed_ts = None
    takeover_ts = None
    saw_takeover = False
    stop_reason = ""
    split_pos = None
    summary = None
    deadline = t0 + 3000
    try:
        idx = 0
        while time.time() < deadline:
            if idx < len(stamps):
                now, line = stamps[idx]
                idx += 1
                h = re.search(r"\[ppl-eval\] teacher_forced_last=\d+ split_pos=(\d+)", line)
                if h:
                    split_pos = int(h.group(1))
                    kill_at = split_pos + TO_WARM
                if not killed:
                    mb = re.search(r"\[mb-trace\].*token_start=(\d+)", line)
                    if mb and int(mb.group(1)) >= kill_at:
                        if ws.kill_worker(0, signal.SIGKILL):
                            killed = True
                            killed_ts = now
                if "[failover] takeover deadNode=" in line:
                    saw_takeover = True
                    if takeover_ts is None:
                        takeover_ts = now
                if "[failover] stop deadNode=" in line:
                    stop_reason = line.strip()[:200]
                if "[ppl-eval] tokens=" in line:
                    summary = line.strip()
                continue
            # The eval summary is where the logits side channel is complete, but
            # the root keeps decoding afterwards; that free-running tail is what
            # makes a real post-takeover TPOT measurable.
            if summary:
                after_tokens = sum(1 for ts, l in stamps
                                   if takeover_ts is not None and ts > takeover_ts
                                   and C.TOKEN_E2E_RE.search(l))
                if after_tokens >= DECODE_AFTER_TO or proc.poll() is not None:
                    break
            if proc.poll() is not None and idx >= len(stamps):
                break
            time.sleep(0.02)
    finally:
        C.stop_proc(proc, grace=10)
        ws.close()
        fh.close()
        th.join(timeout=3)
        C.wait_gpus_idle(300)

    wall_s = time.time() - t0
    text = ""
    try:
        with open(log_path, errors="ignore") as f:
            text = f.read()
    except OSError:
        pass

    tokens_eval, mean_nll, ppl, _split, prompt_tokens = _eval_from_stamps(stamps)
    converts = [l for _ts, l in stamps if "[kv-takeover-convert]" in l]
    conv_us = 0
    for line in converts:
        m = re.search(r"convert_us=(\d+)", line)
        if m:
            conv_us += int(m.group(1))

    # Free-running decode walls around the takeover. The token whose forward was
    # in flight when the kill landed spans the recovery, so it is excluded.
    before, after = [], []
    for ts, line in stamps:
        m = C.TOKEN_E2E_RE.search(line)
        if not m:
            continue
        wall = float(m.group("wall"))
        if killed_ts is not None and ts >= killed_ts:
            after.append(wall)
        else:
            before.append(wall)
    # The teacher-forced tail is a single-token forward at every position, so
    # its mb-trace wall is the same measurement on the window the quality table
    # scores, and it exists even when the decode tail is short.
    eval_before, eval_after = [], []
    for _ts, line in stamps:
        # batch_size=1 keeps this to the teacher-forced tail: a batched prefill
        # chunk is one forward for many tokens and is not a per-token wall.
        if "node_id=0" not in line or "batch_size=1 " not in line:
            continue
        m = re.search(r"\[mb-trace\].*token_start=(\d+) .*?forward_wall_us=(\d+)", line)
        if not m:
            continue
        pos, wall_us = int(m.group(1)), int(m.group(2))
        if pos < kill_at:
            eval_before.append(wall_us / 1000.0)
        elif killed and pos > kill_at + TO_WARM:
            eval_after.append(wall_us / 1000.0)
    return {
        "tag": tag, "rc": proc.returncode, "wall_s": wall_s,
        "split_pos": split_pos, "kill_at": kill_at, "killed": killed,
        "takeover": saw_takeover, "stop_reason": stop_reason,
        "takeover_latency_ms": (1000.0 * (takeover_ts - killed_ts))
        if (takeover_ts is not None and killed_ts is not None) else None,
        "tokens_eval": tokens_eval, "mean_nll": mean_nll, "ppl": ppl,
        "prompt_tokens": prompt_tokens, "summary": summary,
        "convert_count": len(converts), "convert_us": conv_us,
        # Same workload, either side of the kill: one forward per scored
        # position, so the pair is a like-for-like TPOT comparison.
        "tpot_before_ms": C.median(eval_before),
        "tpot_after_ms": C.median(eval_after),
        "n_before": len(eval_before), "n_after": len(eval_after),
        # Free-running decode after the recovery drained, as a sanity check that
        # steady-state throughput came back.
        "tpot_decode_after_ms": C.median(after),
        "n_decode_after": len(after),
        "ppl_path": ppl_path, "bin_path": bin_path, "log_path": log_path,
        "errors": "; ".join(C.error_lines(text)[:2]),
    }


def phase_2c(args):
    C.ensure_dirs()
    os.makedirs(os.path.join(LOG, "2c"), exist_ok=True)
    ports = C.PortAllocator(base=31701)
    to_rows = []
    for model_key in args.models:
        cfg = TO_CFG[model_key]
        vocab = C.MODELS[model_key]["vocab"]
        prompt, actual = prompt_for(model_key, cfg["prompt"])
        print("[2c] {0} prompt tokens={1} seq={2} eval_last={3}".format(
            model_key, actual, cfg["seq"], cfg["eval_last"]), flush=True)
        runs = {}
        for repeat in range(1, REPEATS + 1):
            for shadow in C.SHADOW_ARMS:
                print("[2c]   {0} shadow={1} repeat={2}".format(
                    model_key, shadow, repeat), flush=True)
                run = run_takeover(model_key, shadow, repeat, prompt, cfg, ports)
                runs[(shadow, repeat)] = run
                C.append_row(TO_RUNS_CSV, {
                    "run_id": run["tag"], "model": model_key, "arm": shadow,
                    "repeat": repeat, "seq_len": cfg["seq"],
                    "prompt_tokens": run["prompt_tokens"] or actual,
                    "ppl_rows": len(load_ppl_rows(run["ppl_path"])),
                    "logits_bytes": os.path.getsize(run["bin_path"])
                    if os.path.exists(run["bin_path"]) else 0,
                    "split_pos": run["split_pos"], "kill_at": run["kill_at"],
                    "killed_after": 1 if run["killed"] else 0,
                    "takeover": 1 if run["takeover"] else 0,
                    "takeover_stop_reason": run["stop_reason"],
                    "convert_count": run["convert_count"],
                    "convert_us_total": run["convert_us"],
                    "takeover_latency_ms": C.fmt(run["takeover_latency_ms"], 1),
                    "tpot_before_ms": C.fmt(run["tpot_before_ms"], 3),
                    "tpot_after_ms": C.fmt(run["tpot_after_ms"], 3),
                    "n_tokens_before": run["n_before"],
                    "n_tokens_after": run["n_after"],
                    "tpot_decode_after_ms": C.fmt(run["tpot_decode_after_ms"], 3),
                    "n_decode_after": run["n_decode_after"],
                    "rc": run["rc"], "wall_s": "%.1f" % run["wall_s"],
                    "errors": run["errors"],
                }, TO_RUNS_FIELDS)
                print("      kill@{0} takeover={1} conv={2} conv_us={3} lat={4}ms "
                      "tpot {5}->{6}ms (n={7}/{8}) decode-after={9}ms "
                      "ppl={10} rc={11}".format(
                          run["kill_at"], int(run["takeover"]), run["convert_count"],
                          run["convert_us"], C.fmt(run["takeover_latency_ms"], 0),
                          C.fmt(run["tpot_before_ms"], 2), C.fmt(run["tpot_after_ms"], 2),
                          run["n_before"], run["n_after"],
                          C.fmt(run["tpot_decode_after_ms"], 2),
                          C.fmt(run["ppl"], 4), run["rc"]), flush=True)

        for repeat in range(1, REPEATS + 1):
            arm_runs = [runs[(s, repeat)] for s in C.SHADOW_ARMS]
            ref = runs[("f32", repeat)]
            ref_rows = load_ppl_rows(ref["ppl_path"])
            if not ref_rows:
                print("      !! no S0 rows for repeat {0}".format(repeat), flush=True)
                continue
            ref_mat = None
            if os.path.exists(ref["bin_path"]):
                try:
                    ref_mat = C.read_logits(ref["bin_path"], vocab, len(ref_rows))
                except Exception:                      # noqa: BLE001
                    ref_mat = None
            ref_by_pos = {int(r["pos"]): i for i, r in enumerate(ref_rows)}
            # Every arm killed at the same split-relative position, so the
            # shared floor is the largest one actually used.
            kill_floor = max(r["kill_at"] for r in arm_runs)
            after_pos = sorted(p for p in ref_by_pos if p > kill_floor)
            before_pos = sorted(p for p in ref_by_pos if p <= kill_floor)
            for shadow in C.SHADOW_ARMS:
                run = runs[(shadow, repeat)]
                rows = load_ppl_rows(run["ppl_path"])
                idx = {int(r["pos"]): i for i, r in enumerate(rows)}
                mat = None
                if os.path.exists(run["bin_path"]):
                    try:
                        mat = C.read_logits(run["bin_path"], vocab, len(rows))
                    except Exception:                  # noqa: BLE001
                        mat = None
                for window, positions in (("before_kill", before_pos),
                                          ("after_takeover", after_pos)):
                    shared = [p for p in positions if p in idx and p in ref_by_pos]
                    if not shared:
                        continue
                    alt_idx = [idx[p] for p in shared]
                    ref_idx = [ref_by_pos[p] for p in shared]
                    win_nll = C.mean([rows[i]["nll"] for i in alt_idx])
                    win_ppl = math.exp(win_nll) if win_nll is not None else None
                    ref_nll = C.mean([ref_rows[i]["nll"] for i in ref_idx])
                    ref_ppl = math.exp(ref_nll) if ref_nll is not None else None
                    rec = {
                        "model": model_key, "arm": shadow, "repeat": repeat,
                        "primary_kv_type": "f32", "shadow_kv_type": shadow,
                        "seq_len": cfg["seq"],
                        "prompt_tokens": run["prompt_tokens"] or actual,
                        "eval_last_requested": cfg["eval_last"],
                        "window": window, "n_positions": len(shared),
                        "mean_nll": "%.6f" % win_nll if win_nll is not None else "",
                        "ppl": "%.4f" % win_ppl if win_ppl is not None else "",
                        "takeover": 1 if run["takeover"] else 0,
                        "killed_after": kill_floor,
                        "split_pos": run["split_pos"] if run["split_pos"] is not None else "",
                        "convert_count": run["convert_count"],
                        "convert_us_total": run["convert_us"],
                        "takeover_latency_ms": C.fmt(run["takeover_latency_ms"], 1),
                        "tpot_before_ms": C.fmt(run["tpot_before_ms"], 3),
                        "tpot_after_ms": C.fmt(run["tpot_after_ms"], 3),
                        "rc": run["rc"], "errors": run["errors"],
                    }
                    if win_ppl is not None and ref_ppl:
                        rec["ppl_rel_pct_vs_s0"] = "%.4f" % (
                            100.0 * (win_ppl - ref_ppl) / ref_ppl)
                    if mat is not None and ref_mat is not None:
                        try:
                            m = C.compare_rows(ref_mat[ref_idx, :], mat[alt_idx, :])
                            rec["logits_mse"] = "%.6e" % m["logits_mse"]
                            rec["logits_cosine"] = "%.8f" % m["logits_cosine"]
                            rec["kl_vs_s0"] = "%.6e" % m["kl_div"]
                            rec["top1_matches"] = m["top1_match"]
                            rec["top1_rate"] = "%.4f" % (
                                m["top1_match"] / float(len(shared)))
                        except Exception as exc:        # noqa: BLE001
                            print("      !! compare failed: {0}".format(exc), flush=True)
                    to_rows.append(rec)
                    print("      [{0} r{1} {2}] n={3} ppl={4} rel={5}% cos={6} "
                          "top1={7}".format(
                              model_key, repeat, window, len(shared),
                              rec.get("ppl", "-"), rec.get("ppl_rel_pct_vs_s0", "-"),
                              rec.get("logits_cosine", "-"), rec.get("top1_rate", "-")),
                          flush=True)
        for run in runs.values():
            try:
                os.remove(run["bin_path"])
            except OSError:
                pass
    C.write_csv(TO_CSV, to_rows, TO_FIELDS)
    print("[2c] wrote {0} rows -> {1}".format(len(to_rows), TO_CSV), flush=True)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _md(hdr, rows):
    print("")
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


def report(_args=None):
    adapt = C.read_csv(ADAPT_CSV)
    if adapt:
        print("\n=== 1A dynamic PP adaptation (TPOT ms, schedule phase A/B/C) ===")
        rows = []
        for r in sorted(adapt, key=lambda x: (x["model"], x["arm"], x["repeat"])):
            rows.append((r["model"], r["arm"], r["repeat"],
                         C.fmt(r["tpot_phase_a_ms"], 2), C.fmt(r["tpot_phase_b_ms"], 2),
                         C.fmt(r["tpot_phase_c_ms"], 2), C.fmt(r["tpot_median_ms"], 2),
                         r["f32_sends"], r["q80_sends"], r["down_switches"],
                         r["up_switches"], r["first_switch_pos"] or "-",
                         r["switch_back_pos"] or "-",
                         r.get("decode_wire_bytes_per_tok", "-")))
        _md(("model", "arm", "rep", "A", "B", "C", "overall", "f32s", "q80s",
             "down", "up", "switch@", "back@", "decode B/tok"), rows)

    ppq = C.read_csv(PPQ_CSV)
    if ppq:
        print("\n=== 1B dynamic PP quality (64 scored tokens, schedule mid-window) ===")
        rows = [(r["model"], r["arm"], C.fmt(r.get("eval_ppl"), 4),
                 r.get("ppl_rel_pct_vs_f32", "-"), r.get("logits_mse", "-"),
                 r.get("logits_cosine", "-"), r.get("kl_div_vs_f32", "-"),
                 r.get("top1_match_rate", "-"), r.get("greedy_prefix_chars", "-"))
                for r in ppq]
        _md(("model", "arm", "ppl", "rel%", "mse", "cosine", "kl", "top1",
             "prefix"), rows)

    p14 = C.read_csv(P14_CSV)
    if p14:
        print("\n=== 1C Qwen3-14B unpaced perf ===")
        rows = [(r["arm"], r["repeat"], C.fmt(r["tpot_median_ms"], 2),
                 C.fmt(r["p95_itl_ms"], 2), r["wire_bytes_per_tok"],
                 r.get("decode_wire_bytes_per_tok", "-"),
                 r["bytes_per_hop_observed"], r["send_wire_bytes_total"])
                for r in sorted(p14, key=lambda x: (x["arm"], x["repeat"]))]
        _md(("arm", "rep", "tpot med", "p95", "wire B/tok", "decode B/tok",
             "mean B/hop", "wireB"), rows)

    mem = C.read_csv(MEM_CSV)
    if mem:
        print("\n=== 2A shadow KV memory (depth 2, middle stages 1+2) ===")
        rows = []
        seen = set()
        for r in mem:
            if r.get("shadow_depth_requested") != "2" or r.get("node") not in ("1", "2"):
                continue
            # Both middle stages hold the same depth*2 copies, so they report the
            # same byte counts; one row per (model, seq, shadow) keeps the table
            # readable without dropping a distinct configuration.
            key = (r["model"], r["seq_len"], r["shadow_kv_type"])
            if key in seen:
                continue
            seen.add(key)
            rows.append((r["model"], r["seq_len"], r["shadow_kv_type"],
                         r["primary_kv_bytes"], r["shadow_kv_bytes"],
                         r["total_kv_bytes"], r["fp32_equiv_bytes"],
                         r["compression_ratio"],
                         r.get("total_kv_ratio_vs_shadow_f32", "-"),
                         r.get("peak_vram_mib", "-")))
        _md(("model", "seq", "shadow", "primary B", "shadow B", "total B",
             "fp32 equiv", "ratio", "vs f32 shadow", "peak MiB"), rows)

    cov = C.read_csv(COV_CSV)
    planner = [r for r in cov if r.get("depth_mode", "planner") == "planner"]
    pinned = [r for r in cov if r.get("depth_mode") != "planner"]
    if planner:
        print("\n=== 2B planner-chosen coverage under a spare budget (seq=1024) ===")
        rows = [(r["model"], r["shadow_kv_type"], r["budget_mib"],
                 r["redundancy_spec"] or "-", r["total_redundant_layers"],
                 r["mean_coverage_pct"], r["min_coverage_pct"], r["full_cover"])
                for r in planner]
        _md(("model", "shadow", "budget MiB", "redundancy", "redundant layers",
             "mean cov%", "min cov%", "full"), rows)
        print("\nNote: the planner prices placement off the primary KV precision "
              "(`assignBoundaryOverlap` <- `memoryLayerCap`), so at a fixed budget "
              "the chosen depth is identical for f32/q4/q2 shadow. The "
              "`shadow-cap-mixed` line reports the wider cap that a narrow shadow "
              "would allow, but it is printed for comparison only and is not fed "
              "back into placement.")
    if pinned:
        print("\n=== 2B addendum: does shadow width buy depth at the same budget? ===")
        rows = [(r["model"], r["shadow_kv_type"], r["budget_mib"],
                 r.get("pinned_depth", ""), r.get("alloc_ok", ""),
                 r["mean_coverage_pct"], r.get("max_shadow_kv_bytes", ""),
                 r.get("max_total_kv_bytes", ""))
                for r in pinned]
        _md(("model", "shadow", "budget MiB", "pinned depth", "alloc ok",
             "mean cov%", "shadow B", "total B"), rows)
        print("\nNote: `EDGEVISOR_FREE_BYTES_OVERRIDE` is a *planner* input, not an "
              "allocator cap, so a pinned depth that loads proves the buffers fit "
              "the card, not the budget. The measured bytes are what a real budget "
              "of that size would have to cover.")

    to = C.read_csv(TO_CSV)
    if to:
        print("\n=== 2C post-takeover quality and latency ===")
        # One line per (model, shadow, window): the two repeats differ only by
        # run-to-run noise, and averaging them is what the 2-repeat design is for.
        agg = {}
        for r in to:
            key = (r["model"], r["shadow_kv_type"], r["window"])
            agg.setdefault(key, []).append(r)

        def num(rws, field):
            vals = []
            for x in rws:
                try:
                    vals.append(float(x.get(field) or "nan"))
                except (TypeError, ValueError):
                    pass
            vals = [v for v in vals if v == v]
            return C.mean(vals) if vals else None

        rows = []
        for (model, shadow, window) in sorted(agg):
            rws = agg[(model, shadow, window)]
            rows.append((model, shadow, window, rws[0]["n_positions"],
                         C.fmt(num(rws, "ppl"), 3), C.fmt(num(rws, "ppl_rel_pct_vs_s0"), 3),
                         C.fmt(num(rws, "logits_cosine"), 6),
                         C.fmt(num(rws, "kl_vs_s0"), 3) if num(rws, "kl_vs_s0") else "-",
                         C.fmt(num(rws, "top1_rate"), 4),
                         C.fmt(num(rws, "takeover_latency_ms"), 1),
                         C.fmt(num(rws, "tpot_before_ms"), 2),
                         C.fmt(num(rws, "tpot_after_ms"), 2)))
        _md(("model", "shadow", "window", "n", "ppl", "rel%", "cosine", "kl",
             "top1", "takeover ms", "tpot before", "tpot after"), rows)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    choices=["1a", "1b", "1c", "2a", "2b", "2c", "all", "report"])
    ap.add_argument("--models", nargs="+", default=list(C.MODELS),
                    choices=list(C.MODELS))
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    C.ensure_dirs()
    if args.report or args.phase == "report":
        report(args)
        return
    if args.phase in ("1a", "all"):
        phase_1a(args)
    if args.phase in ("1b", "all"):
        phase_1b(args)
    if args.phase in ("1c", "all"):
        phase_1c(args)
    if args.phase in ("2a", "all"):
        phase_2a(args)
    if args.phase in ("2b", "all"):
        phase_2b(args)
    if args.phase in ("2c", "all"):
        phase_2c(args)
    report(args)


if __name__ == "__main__":
    main()
