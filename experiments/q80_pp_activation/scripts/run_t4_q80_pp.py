#!/usr/bin/env python3
"""Q80 PP activation suite on 4x Tesla T4: perf, op timing, quality, M1/M2.

The single independent variable is the PP *activation* wire precision:

    arm f32   --pp-float-type f32   (baseline: 12288 B/token at dim=3072)
    arm q80   --pp-float-type q80   (quantised wire: 3264 B/token at dim=3072)

Everything else is pinned and identical inside a cell: the model, the PP
ratios, the prompt, the context window, the decode budget, the KV cache type
(FP32, the build default), the weight/TP buffer type (q80, the Q40 default) and
the sampling settings (temperature 0, fixed seed).  So a delta between the two
arms of a cell is attributable to the activation pipe.

Phases
------
perf     Interleaved f32 -> q80 -> f32 -> q80 ... 3 repeats per cell.  Token
         timing is ON for every arm (P95 ITL needs the per-token lines), so its
         print cost is identical across arms.
ops      A separate sweep with EDGEVISOR_PP_OP_TIMING=1 and
         EDGEVISOR_SYNC_ENV_VARS=EDGEVISOR_PP_OP_TIMING.  Timing each cast
         brackets the segment with a device sync, which would pollute TPOT, so
         these runs never contribute to the perf table.
quality  Teacher-forced PPL / logits on the last 64 prompt tokens, plus a greedy
         text comparison, at seq=1024, on the even AND the uneven PP split.
         The uneven split is what answers "does moving a stage boundary add
         numerical error": it is compared against the f32 run of its own split
         and against the even f32 reference.
migration  M1 (Algo2 online layer migration across a stage boundary) and
         M2 (worker dropout, shadow takeover, rejoin, rollback) for both arms.

Usage
-----
    python3 run_t4_q80_pp.py --phase perf
    python3 run_t4_q80_pp.py --phase ops
    python3 run_t4_q80_pp.py --phase quality
    python3 run_t4_q80_pp.py --phase migration
    python3 run_t4_q80_pp.py --phase all
"""

import argparse
import csv
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_q80_common as C

PERF_CSV = os.path.join(C.DATA_DIR, "t4_pp_perf.csv")
OPS_CSV = os.path.join(C.DATA_DIR, "t4_pp_op_timing.csv")
QUALITY_CSV = os.path.join(C.DATA_DIR, "t4_pp_quality.csv")
MIG_CSV = os.path.join(C.DATA_DIR, "t4_pp_migration.csv")
CALIB_JSON = os.path.join(C.DATA_DIR, "t4_pp_prompt_calibration.json")

REPEATS = 3
EVAL_LAST = 64
QUALITY_SEQ = 1024

# (seq_len, prefill tokens, decode tokens) per cell.
PERF_CONFIGS = ((512, 256, 64), (2048, 1024, 64))

SPLITS = {
    "llama3.2-3b": (("even", "1@7*1@7*1@7*1@7"),
                    ("uneven", "1@10*1@6*1@6*1@6")),
    "qwen3-8b": (("even", "1@9*1@9*1@9*1@9"),
                 ("uneven", "1@12*1@8*1@8*1@8")),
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


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def build_prompt(target_prefill_tokens, chars_per_token):
    target_chars = int(target_prefill_tokens * chars_per_token)
    body_chars = max(0, target_chars - len(SUFFIX))
    if body_chars <= 0:
        return SUFFIX
    reps = body_chars // len(CORPUS) + 1
    return (CORPUS * reps)[:body_chars] + SUFFIX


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
    first = C.parse_tokens(text)
    return first[0]["pos"] + 1 if first else None


def ports_of(ws):
    return list(ws.ports)


def sized_prompt(model_key, seq, target_prefill, ports, log_dir, arm="f32"):
    """A prompt that really prefills `target_prefill` tokens on this model.

    The character slice is corrected once by measuring the actual token count,
    then cached per (model, prefill) and reused by every arm and repeat — so
    both arms see a byte-identical prompt.
    """
    calib = load_calibration()
    key = "{0}@prefill{1}".format(model_key, target_prefill)
    sizes = calib.get("prefill_sizes") or {}
    if key in sizes:
        return build_prompt(target_prefill, sizes[key]), sizes[key]
    cpt = 5.1
    want = target_prefill + 1
    tag = "S0_size_{0}_p{1}".format(model_key, target_prefill)
    os.makedirs(log_dir, exist_ok=True)
    for _ in range(4):
        prompt = build_prompt(target_prefill, cpt)
        env = C.base_env(arm, token_timing=True)
        with C.WorkerSet(env, ports.take(3), log_dir, tag) as ws:
            budget = min(seq, int(want * 1.12) + 24)
            cmd = C.inference_cmd(model_key, seq, budget, ports_of(ws), prompt, arm)
            res = C.run_root(cmd, env, os.path.join(log_dir, tag + ".root.log"),
                             tag, timeout=1800)
            _ = ws.logs()
        C.wait_gpus_idle(60)
        got = measured_input_tokens(res.text)
        if not got:
            raise RuntimeError("prompt sizing run failed: {0}".format(
                "; ".join(C.error_lines(res.text)[:2])))
        print("[size] {0} seq={1}: {2} chars -> {3} tokens (want {4})".format(
            model_key, seq, len(prompt), got, want), flush=True)
        if abs(got - want) <= 1:
            break
        cpt = cpt * (want / float(got))
    sizes[key] = cpt
    calib["prefill_sizes"] = sizes
    save_calibration(calib)
    return build_prompt(target_prefill, cpt), cpt


# ---------------------------------------------------------------------------
# Per-run analysis
# ---------------------------------------------------------------------------

def analyse(res, texts, seq):
    text = res.text
    tokens = C.parse_tokens(text)
    stamped = C.parse_line_stamps_for_tokens(res)
    mb = C.parse_mb_trace(text)
    bench = C.parse_benchmark_summary(text)
    stages = C.parse_stage_profile(text)
    ppcomm = C.parse_pp_comm(texts)
    precision = C.parse_pp_precision(text)

    prefill_tokens = tokens[0]["pos"] if tokens else None

    # --- TTFT -------------------------------------------------------------
    root_mb = [m for m in mb if m["node"] == 0]
    ttft_prefill_ms = (sum(m["forward_wall_us"] for m in root_mb) / 1000.0) if root_mb else None
    # The first microbatch of stage 0 also carries the lazy weight upload, so a
    # sum over all of them mixes load time into "prefill". The steady figure
    # drops microbatch 0 and is the one comparable between arms; the full sum is
    # kept because it is what a cold client actually pays.
    steady_mb = [m for m in root_mb if m["microbatch"] > 0]
    ttft_prefill_steady_ms = (sum(m["forward_wall_us"] for m in steady_mb) / 1000.0
                              if steady_mb else None)
    ttft_with_load_ms = res.t_first_token * 1000.0 if res.t_first_token else None

    # --- decode series ----------------------------------------------------
    # The first [token-e2e] line is the token produced right after prefill, so
    # its wall time still carries prefill tail work; it is excluded from the
    # ITL/TPOT statistics.
    first_token_wall = tokens[0]["wall_ms"] if tokens else None
    decode = tokens[1:] if len(tokens) > 1 else []
    walls = [t["wall_ms"] for t in decode]

    tpot = C.mean(walls)
    tpot_median = C.median(walls)
    p95_itl = C.percentile(walls, 95)
    max_itl = max(walls) if walls else None
    decode_tok_s = (1000.0 / tpot) if tpot else None

    # --- PP wire traffic --------------------------------------------------
    # Workers are the senders; the root only receives (it never has an upstream).
    worker_sends = [r for r in ppcomm if r["role"] == "worker"]
    send_bytes_total = sum(r["send_wire_bytes"] for r in worker_sends)
    send_calls_total = sum(r["send_calls"] for r in worker_sends)
    wire_per_tok = precision["wire_bytes_per_tok"] if precision else (
        ppcomm[0]["wire_bytes_per_tok"] if ppcomm else None)
    fp32_per_tok = precision["fp32_bytes_per_tok"] if precision else (
        ppcomm[0]["fp32_bytes_per_tok"] if ppcomm else None)
    ratio = (float(wire_per_tok) / float(fp32_per_tok)) if (wire_per_tok and fp32_per_tok) else None
    # Per *hop* bytes, not per token per pipeline: with NS stages there are
    # NS-1 boundaries, so dividing the wire total by the call count is the
    # honest check that each hop really carried `wire_bytes_per_tok` bytes.
    bytes_per_hop = (float(send_bytes_total) / float(send_calls_total)
                     if send_calls_total else None)

    # --- PP comm cost per forward ----------------------------------------
    send_ms = [s["pp_send_ms_per_fwd"] for s in stages if s["pp_send_ms_per_fwd"] is not None]
    recv_ms = [s["pp_recv_ms_per_fwd"] for s in stages if s["pp_recv_ms_per_fwd"] is not None]

    return {
        "prefill_tokens": prefill_tokens,
        "decode_tokens": len(decode),
        "ttft_prefill_ms": ttft_prefill_ms,
        "ttft_prefill_steady_ms": ttft_prefill_steady_ms,
        "ttft_with_load_ms": ttft_with_load_ms,
        "first_token_wall_ms": first_token_wall,
        "tpot_ms": tpot,
        "tpot_median_ms": tpot_median,
        "p95_itl_ms": p95_itl,
        "max_itl_ms": max_itl,
        "decode_tok_s": decode_tok_s,
        "tpot_exec_ms": bench.get("pred_ms_per_tok_exec"),
        "tokens_per_s_exec": bench.get("pred_tokens_per_s_exec"),
        "wall_s": res.wall_s,
        "rc": res.rc,
        "n_tokens_total": len(tokens),
        "wire_bytes_per_tok": wire_per_tok,
        "fp32_bytes_per_tok": fp32_per_tok,
        "compression_ratio": ratio,
        "bytes_per_hop_observed": bytes_per_hop,
        "send_wire_bytes_total": send_bytes_total,
        "pp_send_calls": send_calls_total,
        "pp_send_ms_per_fwd": C.mean(send_ms),
        "pp_recv_ms_per_fwd": C.mean(recv_ms),
        "pp_send_ms_per_fwd_max": max(send_ms) if send_ms else None,
        "pp_recv_ms_per_fwd_max": max(recv_ms) if recv_ms else None,
        "per_tok_stage_sum_ms": (sum(s["per_tok_total_ms"] for s in stages) if stages else None),
        "errors": "; ".join(C.error_lines(text)[:2]),
    }


PERF_FIELDS = [
    "run_id", "model", "arm", "seq_len", "prefill_tokens_requested",
    "decode_tokens_requested", "repeat", "ratios",
    "prefill_tokens", "decode_tokens",
    "ttft_with_load_ms", "ttft_prefill_ms", "ttft_prefill_steady_ms",
    "first_token_wall_ms",
    "tpot_ms", "tpot_median_ms", "p95_itl_ms", "max_itl_ms", "decode_tok_s",
    "tpot_exec_ms", "tokens_per_s_exec",
    "wire_bytes_per_tok", "fp32_bytes_per_tok", "compression_ratio",
    "bytes_per_hop_observed", "send_wire_bytes_total", "pp_send_calls",
    "pp_send_ms_per_fwd", "pp_recv_ms_per_fwd",
    "pp_send_ms_per_fwd_max", "pp_recv_ms_per_fwd_max",
    "per_tok_stage_sum_ms", "n_tokens_total", "wall_s",
    "peak_vram_mib", "gpu_max_temp_c", "rc", "errors",
]


def run_perf_cell(model_key, seq, target_prefill, decode_tokens, arm, repeat,
                  prompt, ports, log_dir):
    tag = "P1_{0}_{1}_s{2}_r{3}".format(model_key, arm, seq, repeat)
    steps = min(seq, target_prefill + 1 + decode_tokens)
    env = C.base_env(arm, token_timing=True, mb_trace=True)
    sampler = C.GpuSampler(0.05).start()
    try:
        with C.WorkerSet(env, ports.take(3), log_dir, tag) as ws:
            cmd = C.inference_cmd(model_key, seq, steps, ports_of(ws), prompt, arm)
            res = C.run_root(cmd, env, os.path.join(log_dir, tag + ".root.log"),
                             tag, timeout=5400)
            wlogs = ws.logs()
    finally:
        sampler.stop()
    C.wait_gpus_idle(120)
    texts = {"root": res.text}
    for j, txt in enumerate(wlogs):
        texts["w{0}".format(j + 1)] = txt
    rec = analyse(res, texts, seq)
    rec.update({
        "run_id": tag, "model": model_key, "arm": arm, "seq_len": seq,
        "ratios": C.MODELS[model_key]["even_ratios"],
        "prefill_tokens_requested": target_prefill,
        "decode_tokens_requested": decode_tokens,
        "repeat": repeat,
        "peak_vram_mib": "|".join(str(v) for v in sampler.peak_all()),
        "gpu_max_temp_c": "|".join(str(v) for v in sampler.temp_all()),
    })
    return rec


def phase_perf(args):
    C.ensure_dirs()
    ports = C.PortAllocator(base=31501)
    log_dir = os.path.join(C.LOG_DIR, "perf")
    os.makedirs(log_dir, exist_ok=True)
    key_fields = ("model", "arm", "seq_len", "repeat", "prefill_tokens_requested",
                  "decode_tokens_requested")
    done = C.done_keys(PERF_CSV, key_fields)

    models = args.models
    prompts = {}
    for model_key in models:
        for seq, target, _decode in PERF_CONFIGS:
            prompt, cpt = sized_prompt(model_key, seq, target, ports, log_dir)
            prompts[(model_key, seq)] = prompt
            print("[perf] prompt {0} seq={1}: target={2} chars={3} cpt={4:.3f}".format(
                model_key, seq, target, len(prompt), cpt), flush=True)

    # Interleaved plan: within one repeat, each cell runs f32 then q80.  Across
    # repeats the alternation continues, so neither arm gets a cold or a hot
    # machine for all of its samples.
    plan = []
    for repeat in range(1, REPEATS + 1):
        for model_key in models:
            for seq, target, decode in PERF_CONFIGS:
                for arm in C.ARM_ORDER:
                    plan.append((repeat, model_key, seq, target, decode, arm))

    total = len(plan)
    for i, (repeat, model_key, seq, target, decode, arm) in enumerate(plan, 1):
        key = (model_key, arm, str(seq), str(repeat), str(target), str(decode))
        if key in done:
            print("[perf] {0}/{1} skip {2}".format(i, total, key), flush=True)
            continue
        print("[perf] {0}/{1} rep={2} {3}/{4} seq={5} prefill={6} decode={7}".format(
            i, total, repeat, model_key, arm, seq, target, decode), flush=True)
        rec = run_perf_cell(model_key, seq, target, decode, arm, repeat,
                            prompts[(model_key, seq)], ports, log_dir)
        C.append_row(PERF_CSV, rec, PERF_FIELDS)
        done.add(key)
        print("[perf]    prefill={0} ttft={1} ttft_steady={2} tpot={3} p95={4} max={5} "
              "bytes/tok={6} bytes/hop={7} ppSend={8} ppRecv={9} rc={10}".format(
                  rec["prefill_tokens"],
                  _f(rec["ttft_with_load_ms"]),
                  _f(rec["ttft_prefill_steady_ms"]),
                  _f(rec["tpot_median_ms"]),
                  _f(rec["p95_itl_ms"]), _f(rec["max_itl_ms"]),
                  rec["wire_bytes_per_tok"], _f(rec["bytes_per_hop_observed"], 1),
                  _f(rec["pp_send_ms_per_fwd"]), _f(rec["pp_recv_ms_per_fwd"]),
                  rec["rc"]), flush=True)
    print("[perf] rows={0} -> {1}".format(len(C.read_csv(PERF_CSV)), PERF_CSV))


def _f(v, nd=2):
    if v is None or v == "":
        return "n/a"
    try:
        return ("{0:." + str(nd) + "f}").format(float(v))
    except (TypeError, ValueError):
        return str(v)


# ---------------------------------------------------------------------------
# Phase 2: PP op timing (synced; kept out of the TPOT numbers)
# ---------------------------------------------------------------------------

OPS_FIELDS = [
    "run_id", "model", "arm", "seq_len", "prefill_tokens_requested",
    "node", "role",
    "quant_count", "quant_us", "dequant_count", "dequant_us",
    "quant_per_cast_us", "dequant_per_cast_us",
    "casts_per_fwd", "quant_us_per_fwd", "dequant_us_per_fwd",
    "wire_bytes_per_tok", "fp32_bytes_per_tok", "compression_ratio",
    "send_calls", "send_wire_bytes", "recv_calls", "recv_wire_bytes",
    "forwards", "tpot_median_ms", "rc", "notes",
]


def phase_ops(args):
    C.ensure_dirs()
    ports = C.PortAllocator(base=31701)
    log_dir = os.path.join(C.LOG_DIR, "ops")
    os.makedirs(log_dir, exist_ok=True)
    key_fields = ("model", "arm", "seq_len", "prefill_tokens_requested")
    done = C.done_keys(OPS_CSV, key_fields)

    # One cell per (model, arm) at the wide context: that is enough to price the
    # cast, and the cast cost per forward does not depend on seqLen because it
    # runs on one activation row per decode step.
    seq, target, decode = 2048, 1024, 64
    prompts = {}
    for model_key in args.models:
        prompts[model_key] = sized_prompt(model_key, seq, target, ports, log_dir)[0]

    plan = []
    for model_key in args.models:
        for arm in C.ARM_ORDER:
            plan.append((model_key, arm))
    total = len(plan)
    for i, (model_key, arm) in enumerate(plan, 1):
        key = (model_key, arm, str(seq), str(target))
        if key in done:
            print("[ops] {0}/{1} skip {2}".format(i, total, key), flush=True)
            continue
        tag = "P2_{0}_{1}_s{2}".format(model_key, arm, seq)
        print("[ops] {0}/{1} {2}/{3} seq={4} (PP_OP_TIMING=1)".format(
            i, total, model_key, arm, seq), flush=True)
        steps = min(seq, target + 1 + decode)
        env = C.base_env(arm, token_timing=True, mb_trace=True, op_timing=True)
        with C.WorkerSet(env, ports.take(3), log_dir, tag) as ws:
            cmd = C.inference_cmd(model_key, seq, steps, ports_of(ws),
                                  prompts[model_key], arm)
            res = C.run_root(cmd, env, os.path.join(log_dir, tag + ".root.log"),
                             tag, timeout=5400)
            wlogs = ws.logs()
        C.wait_gpus_idle(120)
        texts = {"root": res.text}
        for j, txt in enumerate(wlogs):
            texts["w{0}".format(j + 1)] = txt
        perf_rows = C.parse_pp_perf(texts)
        comm_rows = C.parse_pp_comm(texts)
        precision = C.parse_pp_precision(res.text)
        tokens = C.parse_tokens(res.text)
        decode_tok = tokens[1:] if len(tokens) > 1 else []
        tpot_med = C.median([t["wall_ms"] for t in decode_tok])
        forwards = None
        mb = C.parse_mb_trace(res.text)
        if mb:
            forwards = max(m["microbatch"] for m in mb) + 1
        comm_by_node = {r["node"]: r for r in comm_rows}

        if not perf_rows:
            print("[ops]    no [pp-perf] lines (rc={0}) {1}".format(
                res.rc, "; ".join(C.error_lines(res.text)[:2])), flush=True)
            C.append_row(OPS_CSV, {
                "run_id": tag, "model": model_key, "arm": arm, "seq_len": seq,
                "prefill_tokens_requested": target, "rc": res.rc,
                "notes": "; ".join(C.error_lines(res.text)[:2]),
            }, OPS_FIELDS)
            continue

        for r in sorted(perf_rows, key=lambda x: x["node"]):
            comm = comm_by_node.get(r["node"], {})
            qc, qu = r["quant_count"], r["quant_us"]
            dc, du = r["dequant_count"], r["dequant_us"]
            casts = max(qc, dc)
            C.append_row(OPS_CSV, {
                "run_id": tag, "model": model_key, "arm": arm,
                "seq_len": seq, "prefill_tokens_requested": target,
                "node": r["node"], "role": r["source"],
                "quant_count": qc, "quant_us": qu,
                "dequant_count": dc, "dequant_us": du,
                "quant_per_cast_us": round(float(qu) / qc, 3) if qc else "",
                "dequant_per_cast_us": round(float(du) / dc, 3) if dc else "",
                "casts_per_fwd": round(float(casts) / forwards, 3) if (forwards and casts) else "",
                "quant_us_per_fwd": round(float(qu) / forwards, 3) if forwards else "",
                "dequant_us_per_fwd": round(float(du) / forwards, 3) if forwards else "",
                "wire_bytes_per_tok": precision["wire_bytes_per_tok"] if precision else "",
                "fp32_bytes_per_tok": precision["fp32_bytes_per_tok"] if precision else "",
                "compression_ratio": precision["compression_ratio"] if precision else "",
                "send_calls": comm.get("send_calls", ""),
                "send_wire_bytes": comm.get("send_wire_bytes", ""),
                "recv_calls": comm.get("recv_calls", ""),
                "recv_wire_bytes": comm.get("recv_wire_bytes", ""),
                "forwards": forwards or "",
                "tpot_median_ms": round(tpot_med, 3) if tpot_med else "",
                "rc": res.rc,
                "notes": "; ".join(C.error_lines(res.text)[:2]),
            }, OPS_FIELDS)
        done.add(key)
        tot_q = sum(r["quant_us"] for r in perf_rows)
        tot_d = sum(r["dequant_us"] for r in perf_rows)
        print("[ops]    quant={0}us dequant={1}us casts={2} fwd={3} rc={4}".format(
            tot_q, tot_d,
            sum(max(r["quant_count"], r["dequant_count"]) for r in perf_rows),
            forwards, res.rc), flush=True)
    print("[ops] rows={0} -> {1}".format(len(C.read_csv(OPS_CSV)), OPS_CSV))


# ---------------------------------------------------------------------------
# Phase 3: quality — PPL / logits / token agreement at two PP splits
# ---------------------------------------------------------------------------

QUALITY_FIELDS = [
    "model", "arm", "split", "ratios", "seq_len", "tokens_eval", "prompt_tokens",
    "mean_nll", "eval_ppl",
    "ppl_delta_vs_armsplit_f32", "ppl_rel_pct_vs_armsplit_f32",
    "ppl_delta_vs_even_f32", "ppl_rel_pct_vs_even_f32",
    "logits_mse", "logits_mae", "logits_max_abs", "logits_cosine",
    "kl_div_vs_armsplit_f32", "kl_div_vs_even_f32",
    "top1_match_rate", "top1_matches",
    "greedy_exact_vs_armsplit_f32", "greedy_prefix_chars_vs_armsplit_f32",
    "greedy_exact_vs_even_f32", "greedy_prefix_chars_vs_even_f32",
    "text_len_chars", "rc", "gen_text",
]

QUALITY_DIR = os.path.join(C.LOG_DIR, "quality")
BIN_DIR = os.path.join(C.LOG_DIR, "quality_bins")


def _np():
    import numpy
    return numpy


def _log_softmax(m):
    np = _np()
    mx = m.max(axis=1, keepdims=True)
    shifted = m - mx
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def read_logits(path, vocab, rows):
    """FP32 [rows, vocab], newest rows last (the engine appends)."""
    np = _np()
    size = os.path.getsize(path)
    want = rows * vocab * 4
    if size < want:
        raise RuntimeError("logits file %s has %d bytes, need %d" % (path, size, want))
    with open(path, "rb") as fh:
        fh.seek(size - want)
        raw = fh.read(want)
    return np.frombuffer(raw, dtype=np.float32).reshape(rows, vocab).astype(np.float64)


def compare_rows(ref, alt):
    np = _np()
    diff = alt - ref
    mse = float((diff * diff).mean())
    mae = float(np.abs(diff).mean())
    max_abs = float(np.abs(diff).max())
    denom = float(np.linalg.norm(ref.ravel()) * np.linalg.norm(alt.ravel()))
    cos = float((ref.ravel() @ alt.ravel()) / denom) if denom > 0.0 else float("nan")
    logp = _log_softmax(ref)
    logq = _log_softmax(alt)
    kl = float((np.exp(logp) * (logp - logq)).sum(axis=1).mean())
    top1 = int((ref.argmax(axis=1) == alt.argmax(axis=1)).sum())
    return {"logits_mse": mse, "logits_mae": mae, "logits_max_abs": max_abs,
            "logits_cosine": cos, "kl_div": kl, "top1_match": top1}


def run_quality_cell(model_key, arm, split, ratios, seq, prompt, ports, force=False):
    tag = "Q1_{0}_{1}_{2}_s{3}".format(model_key, arm, split, seq)
    os.makedirs(QUALITY_DIR, exist_ok=True)
    os.makedirs(BIN_DIR, exist_ok=True)
    ppl_path = os.path.join(QUALITY_DIR, tag + ".ppl.jsonl")
    bin_path = os.path.join(BIN_DIR, tag + ".logits.bin")
    for p in (ppl_path, bin_path):
        if os.path.exists(p):
            os.remove(p)

    env = C.base_env(arm, token_timing=False)
    env["EDGEVISOR_TEACHER_FORCE_EVAL_LAST"] = str(EVAL_LAST)
    env["EDGEVISOR_EVAL_PPL_FILE"] = ppl_path
    env["EDGEVISOR_EVAL_LOGITS_BIN"] = bin_path

    sampler = C.GpuSampler(0.1).start()
    try:
        with C.WorkerSet(env, ports.take(3), QUALITY_DIR, tag) as ws:
            cmd = [
                C.BIN, "inference",
                "--model", C.MODELS[model_key]["path"],
                "--tokenizer", C.MODELS[model_key]["tokenizer"],
                "--prompt", prompt,
                "--steps", str(seq),
                "--ratios", ratios,
                "--workers", *["127.0.0.1:{0}".format(p) for p in ws.ports],
                "--gpu-index", "0", "--backend", "cuda", "--nthreads", "1",
                "--max-seq-len", str(seq),
                "--buffer-float-type", "q80",
                "--pp-float-type", arm,
                "--temperature", "0", "--seed", "42",
                "--enable-stage-full-weights", "--enable-pp-migration",
                # Teacher forcing needs root-side logits: last-stage sampling
                # would zero them and PPL degenerates to exactly vocab_size.
                "--last-stage-sampling", "0",
                "--benchmark",
            ]
            res = C.run_root(cmd, env, os.path.join(QUALITY_DIR, tag + ".root.log"),
                             tag, timeout=7200)
            wlogs = ws.logs()
    finally:
        sampler.stop()
    C.wait_gpus_idle(120)

    mean_nll = None
    tokens_eval = 0
    for line in res.lines:
        if "mean_nll=" in line and "ppl=" in line:
            for p in line.split():
                if p.startswith("tokens="):
                    tokens_eval = int(p.split("=")[1])
                elif p.startswith("mean_nll="):
                    mean_nll = float(p.split("=")[1])
    text = extract_quality_text(res, prompt)
    first = C.parse_tokens(res.text)
    prompt_tokens = (first[0]["pos"] + 1) if first else None
    if prompt_tokens is None:
        for line in res.lines:
            if "prompt_tokens=" in line:
                for p in line.split():
                    if p.startswith("prompt_tokens="):
                        prompt_tokens = int(p.split("=")[1])
                        break
    return {
        "tag": tag, "rc": res.rc, "wall_s": res.wall_s,
        "mean_nll": mean_nll, "tokens_eval": tokens_eval,
        "ppl": math.exp(mean_nll) if mean_nll is not None else None,
        "prompt_tokens": prompt_tokens,
        "text": text, "bin_path": bin_path, "ppl_path": ppl_path,
        "peak_mib": sampler.peak_all(),
        "errors": "; ".join(C.error_lines(res.text)[:2]),
    }


def extract_quality_text(res, prompt_text):
    """The generated continuation on the non-timing path.

    The quality runs keep per-token timing OFF (the reference did, and the print
    cost would otherwise land in the same transcript as the eval), so there are
    no `[token-e2e]` lines to rebuild the text from.  The layout is instead:

        ... [ppl-eval] tokens=N mean_nll=... ppl=...
        <decoded prompt echo><generated text>[e1-end] pos=<steps> ...

    so the continuation sits between the last `[ppl-eval]` line and `[e1-end]`,
    with the prompt echo cut off at the prompt's own tail.
    """
    lines = res.lines
    start = 0
    for i, line in enumerate(lines):
        if "[ppl-eval] tokens=" in line:
            start = i + 1
    out = []
    for line in lines[start:]:
        if "[e1-end]" in line:
            out.append(line.split("[e1-end]")[0])
            break
        if "tokens/s:" in line or "Stage/Node Profile Summary" in line:
            break
        if line.startswith("[token-prof]"):
            continue
        out.append(line)
    text = "".join(out)
    tail = prompt_text.strip()[-80:]
    idx = text.find(tail)
    if idx >= 0:
        text = text[idx + len(tail):]
    return text


def phase_quality(args):
    C.ensure_dirs()
    os.makedirs(QUALITY_DIR, exist_ok=True)
    os.makedirs(BIN_DIR, exist_ok=True)
    ports = C.PortAllocator(base=31901)
    seq = args.quality_seq

    # Cells in dependency order: for every model the even/f32 cell is the
    # global reference, and each split's f32 cell is that split's own reference.
    # Ordering them first means the reference logits are still on disk when the
    # q80 cell of the same split is scored.
    plan = []
    for model_key in args.models:
        plan.append((model_key, "f32", "even"))
        plan.append((model_key, "f32", "uneven"))
        plan.append((model_key, "q80", "even"))
        plan.append((model_key, "q80", "uneven"))

    prompts = {}
    for model_key in args.models:
        prompt, cpt = sized_prompt(model_key, seq, seq - 64, ports, QUALITY_DIR)
        prompts[model_key] = prompt
        print("[quality] {0} prompt chars={1} cpt={2:.3f}".format(
            model_key, len(prompt), cpt), flush=True)

    cells = {}
    for model_key, arm, split in plan:
        ratios = dict(SPLITS[model_key])[split]
        tag = "Q1_{0}_{1}_{2}_s{3}".format(model_key, arm, split, seq)
        print("[quality] {0} {1}/{2} ratios={3}".format(model_key, arm, split, ratios),
              flush=True)
        cell = run_quality_cell(model_key, arm, split, ratios, seq,
                                prompts[model_key], ports)
        cell["split"] = split
        cell["arm"] = arm
        cell["model"] = model_key
        cell["ratios"] = ratios
        cells[(model_key, arm, split)] = cell
        print("    rc={0} tokens_eval={1} ppl={2} chars={3}".format(
            cell["rc"], cell["tokens_eval"], _f(cell["ppl"], 4), len(cell["text"])),
            flush=True)

    rows = []
    for model_key in args.models:
        vocab = C.MODELS[model_key]["vocab"]
        ref_even = cells.get((model_key, "f32", "even"))
        for arm, split in (("f32", "even"), ("f32", "uneven"),
                           ("q80", "even"), ("q80", "uneven")):
            cell = cells[(model_key, arm, split)]
            own_ref = cells.get((model_key, "f32", split))
            row = {
                "model": model_key, "arm": arm, "split": split,
                "ratios": cell["ratios"], "seq_len": seq,
                "tokens_eval": cell["tokens_eval"],
                "prompt_tokens": cell["prompt_tokens"] if cell["prompt_tokens"] else "",
                "mean_nll": "" if cell["mean_nll"] is None else "%.6f" % cell["mean_nll"],
                "eval_ppl": "" if cell["ppl"] is None else "%.6f" % cell["ppl"],
                "text_len_chars": len(cell["text"]),
                "rc": cell["rc"],
                "gen_text": cell["text"],
            }
            if cell["ppl"] is not None and own_ref and own_ref["ppl"]:
                row["ppl_delta_vs_armsplit_f32"] = "%.6f" % (cell["ppl"] - own_ref["ppl"])
                row["ppl_rel_pct_vs_armsplit_f32"] = "%.4f" % (
                    100.0 * (cell["ppl"] - own_ref["ppl"]) / own_ref["ppl"])
            if cell["ppl"] is not None and ref_even and ref_even["ppl"]:
                row["ppl_delta_vs_even_f32"] = "%.6f" % (cell["ppl"] - ref_even["ppl"])
                row["ppl_rel_pct_vs_even_f32"] = "%.4f" % (
                    100.0 * (cell["ppl"] - ref_even["ppl"]) / ref_even["ppl"])

            # Logits metrics: against this split's own f32 run, and against the
            # even f32 run (which is what measures the boundary move itself).
            for label, ref_cell in (("armsplit_f32", own_ref), ("even_f32", ref_even)):
                if (ref_cell and cell["tokens_eval"] > 0
                        and os.path.exists(ref_cell["bin_path"])
                        and os.path.exists(cell["bin_path"])):
                    try:
                        a = read_logits(ref_cell["bin_path"], vocab, cell["tokens_eval"])
                        b = read_logits(cell["bin_path"], vocab, cell["tokens_eval"])
                        m = compare_rows(a, b)
                    except Exception as exc:            # noqa: BLE001
                        print("    !! logits compare failed ({0}): {1}".format(label, exc),
                              flush=True)
                        continue
                    if label == "armsplit_f32":
                        row["logits_mse"] = "%.6e" % m["logits_mse"]
                        row["logits_mae"] = "%.6e" % m["logits_mae"]
                        row["logits_max_abs"] = "%.6f" % m["logits_max_abs"]
                        row["logits_cosine"] = "%.8f" % m["logits_cosine"]
                        row["kl_div_vs_armsplit_f32"] = "%.6e" % m["kl_div"]
                        row["top1_matches"] = m["top1_match"]
                        row["top1_match_rate"] = "%.4f" % (
                            m["top1_match"] / float(cell["tokens_eval"]))
                    else:
                        row["kl_div_vs_even_f32"] = "%.6e" % m["kl_div"]

            # Greedy text agreement (temperature 0, so the comparison is exact).
            for label, ref_cell in (("armsplit_f32", own_ref), ("even_f32", ref_even)):
                if not ref_cell:
                    continue
                share, exact = C.text_prefix_agreement(ref_cell["text"], cell["text"])
                row["greedy_exact_vs_" + label] = 1 if exact else 0
                row["greedy_prefix_chars_vs_" + label] = share
            rows.append(row)
            print("    [{0}/{1}/{2}] ppl={3} kl(own f32)={4} kl(even f32)={5} "
                  "top1={6} greedy_prefix={7}".format(
                      model_key, arm, split, row.get("eval_ppl", "-"),
                      row.get("kl_div_vs_armsplit_f32", "-"),
                      row.get("kl_div_vs_even_f32", "-"),
                      row.get("top1_match_rate", "-"),
                      row.get("greedy_prefix_chars_vs_armsplit_f32", "-")), flush=True)

    tmp = QUALITY_CSV + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=QUALITY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    os.replace(tmp, QUALITY_CSV)
    print("[quality] wrote {0} rows -> {1}".format(len(rows), QUALITY_CSV))

    # The raw FP32 logits are ~33 MB (Llama) / ~39 MB (Qwen) per cell; once the
    # CSV holds the derived numbers the bins are dead weight.
    if not args.keep_bins:
        freed = 0
        for name in sorted(os.listdir(BIN_DIR)):
            if not name.endswith(".logits.bin"):
                continue
            path = os.path.join(BIN_DIR, name)
            try:
                freed += os.path.getsize(path)
                os.remove(path)
            except OSError:
                pass
        print("[quality] removed raw logits bins ({0:.1f} MiB)".format(freed / 1048576.0))


# ---------------------------------------------------------------------------
# Phase 4: M1 online layer migration + M2 dropout/rejoin
# ---------------------------------------------------------------------------

MIG_LOG = os.path.join(C.LOG_DIR, "migration")
MIG_MODEL = "llama3.2-3b"
# A small middle stage with a full-weight-capable neighbour on either side is
# what makes the two-sided split possible at all (same geometry as the
# mixed-precision-KV suite, which is the only split this build has validated).
MIG_RATIOS = "1@8*1@4*1@8*1@8"
MIG_PROMPT = (
    "<|start_header_id|>user<|end_header_id|>\n\n"
    "Describe how a pipeline parallel inference engine keeps serving tokens after "
    "one of its devices disappears, and what the surviving devices must already "
    "hold for that to work.<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n")

MIG_FIELDS = [
    "experiment", "run", "arm", "rc", "completed",
    "migration_pos", "second_migration_pos", "migration_layers", "migration_count",
    "recover_status", "recover_stall_ms", "recover_state_bytes",
    "kill_pos", "rejoin_pos", "takeover_seen", "rejoin_seen",
    "catchup_steps", "catchup_sealed",
    "convert_count", "convert_kinds", "convert_us_total", "convert_us_max",
    "rollback_count", "rollback_kinds",
    "tpot_before_median_ms", "tpot_after_median_ms", "tpot_delta_ms",
    "switch_cost_ms", "takeover_latency_ms", "rejoin_latency_ms",
    "tokens", "wire_bytes_per_tok", "fp32_bytes_per_tok", "compression_ratio",
    "send_wire_bytes_total", "text_len", "text_exact_vs_other_arm",
    "text_prefix_chars_vs_other_arm", "tail_tokens_per_s",
    "issued_ok", "issued_reason", "aborted_reason", "convert_detail", "gen_text",
]


def base_mig_env(arm, shadow=False):
    env = C.base_env(arm, token_timing=True)
    env["EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS"] = C.depth_spec(2)
    env["EDGEVISOR_TCP_KEEPIDLE_S"] = "2"
    env["EDGEVISOR_TCP_KEEPINTVL_S"] = "1"
    env["EDGEVISOR_TCP_KEEPCNT"] = "3"
    env["EDGEVISOR_TCP_USER_TIMEOUT_MS"] = "4000"
    if shadow:
        # Hot takeover is opt-in and needs a ready shadow cache covering the
        # whole failed stage. Depth 2 per side on the middle stage (which owns
        # layers [8,12) in MIG_RATIOS) puts its four layers on two copies on
        # each neighbour, which is what the failover gate checks for.
        env["EDGEVISOR_BUBBLE_SHADOW_KV"] = "1"
        env["EDGEVISOR_BUBBLE_SHADOW_KV_DURING_FORWARD"] = "1"
    return env


def start_worker(env, port, path, gpu_index=1):
    fh = open(path, "w")
    proc = subprocess.Popen(
        [C.BIN, "worker", "--backend", "cuda", "--port", str(port),
         "--nthreads", "1", "--gpu-index", str(gpu_index)],
        env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    return proc


def kill_proc(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def stop_all(procs):
    for p in procs:
        if p is None or p.poll() is not None:
            continue
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except OSError:
            pass
    time.sleep(1.5)
    for p in procs:
        if p is None or p.poll() is not None:
            continue
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except OSError:
            pass
    for p in procs:
        if p is not None:
            try:
                p.wait(timeout=10)
            except Exception:
                pass


def read_text(path):
    try:
        with open(path, errors="ignore") as fh:
            return fh.read()
    except OSError:
        return ""


def token_series(path):
    out = []
    for line in read_text(path).splitlines():
        m = C.TOKEN_E2E_RE.search(line)
        if m:
            out.append((int(m.group("pos")), float(m.group("wall"))))
    return out


def wait_position(root_log, target, timeout=180.0, poll=0.1):
    deadline = time.time() + timeout
    last = 0
    while time.time() < deadline:
        series = token_series(root_log)
        if series:
            last = max(last, series[-1][0])
        if last >= target:
            return last
        time.sleep(poll)
    return last


def wait_for_any(path, needles, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = read_text(path)
        for needle in needles:
            if needle in body:
                return needle
        time.sleep(0.15)
    return ""


def uds_send(sock_path, req, timeout=25.0):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(sock_path)
    s.sendall((json.dumps(req) + "\n").encode())
    buf = b""
    while b"\n" not in buf:
        chunk = s.recv(65536)
        if not chunk:
            break
        buf += chunk
    s.close()
    line = buf.decode(errors="replace").splitlines()
    return json.loads(line[0]) if line else {"ok": False, "reason": "empty response"}


M1_STEPS = 160
M1_MIGRATE_POS = 45
M1_SECOND_POS = 72


def run_m1(arm, ports):
    """One online layer migration episode: move layer 7 stage0->stage1, then back."""
    tag = "M1_{0}".format(arm)
    os.makedirs(MIG_LOG, exist_ok=True)
    sock_path = os.path.join(MIG_LOG, tag + ".plan.sock")
    if os.path.exists(sock_path):
        os.remove(sock_path)
    root_log = os.path.join(MIG_LOG, tag + ".root.log")
    env = base_mig_env(arm)
    three = ports.take(3)
    procs = []
    paths = {"root": root_log}
    for i, port in enumerate(three):
        p = os.path.join(MIG_LOG, "{0}.w{1}.log".format(tag, i + 1))
        procs.append(start_worker(env, port, p, gpu_index=i + 1))
        paths["w{0}".format(i + 1)] = p
    deadline = time.time() + 90
    while time.time() < deadline:
        if all(C.port_open(p) for p in three):
            break
        time.sleep(0.2)
    time.sleep(0.4)

    cmd = [C.BIN, "inference",
           "--model", C.MODELS[MIG_MODEL]["path"],
           "--tokenizer", C.MODELS[MIG_MODEL]["tokenizer"],
           "--prompt", MIG_PROMPT,
           "--steps", str(M1_STEPS),
           "--ratios", MIG_RATIOS,
           "--workers", *["127.0.0.1:%d" % p for p in three],
           "--gpu-index", "0", "--backend", "cuda", "--nthreads", "1",
           "--max-seq-len", "2048", "--buffer-float-type", "q80",
           "--pp-float-type", arm,
           "--temperature", "0", "--seed", "42",
           "--enable-stage-full-weights", "--enable-pp-migration",
           "--last-stage-sampling", "0", "--benchmark",
           "--jit-mode", "greedy",
           "--plan-ctrl-socket", sock_path]
    root = subprocess.Popen(cmd, env=env, stdout=open(root_log, "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    issued = []
    aborted = ""
    try:
        got = wait_position(root_log, M1_MIGRATE_POS, timeout=300.0)
        if got < M1_MIGRATE_POS:
            aborted = "decode never reached pos=%d (last=%d)" % (M1_MIGRATE_POS, got)
        else:
            issued.append(uds_send(sock_path, {
                "op": "set_pp_migration",
                "cmd": {"seq": 1, "mode": "next_barrier",
                        "fromNodeIndex": 0, "toNodeIndex": 1,
                        "layerCount": 1, "firstLayer": 7,
                        "predictedBenefitMs": 3.0, "predictedCostMs": 1.0,
                        "survivalProbability": 1.0, "safetyMarginMs": 0.0}}))
            got2 = wait_position(root_log, M1_SECOND_POS, timeout=240.0)
            if got2 < M1_SECOND_POS:
                aborted = aborted or "decode stalled at pos=%d before reverse" % got2
            else:
                issued.append(uds_send(sock_path, {
                    "op": "set_pp_migration",
                    "cmd": {"seq": 2, "mode": "next_barrier",
                            "fromNodeIndex": 1, "toNodeIndex": 0,
                            "layerCount": 1, "firstLayer": 7,
                            "predictedBenefitMs": 3.0, "predictedCostMs": 1.0,
                            "survivalProbability": 1.0, "safetyMarginMs": 0.0}}))
        root.wait(timeout=1200)
    except subprocess.TimeoutExpired:
        aborted = aborted or "root did not exit"
        kill_proc(root)
        try:
            root.wait(timeout=60)
        except Exception:
            pass
    finally:
        stop_all(procs)
    C.wait_gpus_idle(120)
    return finish_m1(tag, arm, root.returncode, paths, issued, aborted)


def finish_m1(tag, arm, rc, paths, issued, aborted):
    texts = {k: read_text(v) for k, v in paths.items()}
    body = texts["root"]
    series = token_series(paths["root"])
    convs = C.parse_conversions(texts)
    ppcomm = C.parse_pp_comm(texts)
    precision = C.parse_pp_precision(body)
    applies = [m.groupdict() for m in C.MIG_APPLY_RE.finditer(body)]
    recovers = [m.groupdict() for m in C.RECOVER_RE.finditer(body)]
    arms = [int(m.group(1)) for m in re.finditer(
        r"auto collect armed layer=\d+ pos=(\d+)", body)]
    mig_pos = arms[0] if arms else None
    second_pos = arms[1] if len(arms) > 1 else None

    takeover_convs = [c for c in convs if c["phase"] == "takeover" and c["convert_us"] is not None]
    rollback_convs = [c for c in convs if c["phase"] == "rollback"]

    before = [w for p, w in series if mig_pos is not None and mig_pos - 12 <= p < mig_pos]
    after = [w for p, w in series if mig_pos is not None and mig_pos < p <= mig_pos + 12]
    crossed = [w for p, w in series if mig_pos is not None and mig_pos < p <= mig_pos + 2]

    issued_list = issued if isinstance(issued, list) else ([issued] if issued else [])
    send_bytes = sum(r["send_wire_bytes"] for r in ppcomm if r["role"] == "worker")
    text = C.generated_text(body, MIG_PROMPT)
    tail = None
    m = re.search(r"tokens/s: ([\d.]+)", body)
    if m:
        tail = float(m.group(1))

    return {
        "experiment": "M1", "run": tag, "arm": arm, "rc": rc,
        "completed": 1 if "[e1-end]" in body else 0,
        "migration_pos": mig_pos, "second_migration_pos": second_pos,
        "migration_layers": "|".join(a["layers"] for a in applies),
        "migration_count": sum(int(a["count"]) for a in applies),
        "recover_status": "|".join(r["status"] for r in recovers),
        "recover_stall_ms": float(recovers[0]["stall"]) if recovers else "",
        "recover_state_bytes": int(recovers[0]["state"]) if recovers else "",
        "kill_pos": "", "rejoin_pos": "",
        "takeover_seen": "", "rejoin_seen": "",
        "catchup_steps": "", "catchup_sealed": "",
        "convert_count": len(takeover_convs),
        "convert_kinds": ",".join(sorted({c["kind"] for c in convs if c["phase"] == "takeover"})),
        "convert_us_total": sum(c["convert_us"] for c in takeover_convs),
        "convert_us_max": max((c["convert_us"] for c in takeover_convs), default=""),
        "rollback_count": len(rollback_convs),
        "rollback_kinds": ",".join(sorted({c["kind"] for c in rollback_convs})),
        "tpot_before_median_ms": C.median(before),
        "tpot_after_median_ms": C.median(after),
        "tpot_delta_ms": ((C.median(after) - C.median(before))
                          if before and after else ""),
        "switch_cost_ms": float(recovers[0]["stall"]) if recovers else "",
        "takeover_latency_ms": "", "rejoin_latency_ms": "",
        "tokens": len(series),
        "wire_bytes_per_tok": precision["wire_bytes_per_tok"] if precision else "",
        "fp32_bytes_per_tok": precision["fp32_bytes_per_tok"] if precision else "",
        "compression_ratio": precision["compression_ratio"] if precision else "",
        "send_wire_bytes_total": send_bytes,
        "text_len": len(text),
        "tail_tokens_per_s": tail if tail is not None else "",
        "issued_ok": all(bool(i.get("ok")) for i in issued_list) if issued_list else "",
        "issued_reason": "|".join(str(i.get("reason", "")) for i in issued_list),
        "aborted_reason": aborted,
        "convert_detail": ";".join(
            "{0}:n{1}L{2}:{3}us".format(c["kind"], c["node"], c["layer"], c["convert_us"])
            for c in takeover_convs),
        "gen_text": text,
    }


M2_KILL_POS = 42
M2_REJOIN_POS = 62
M2_SEQ = 1024
M2_STEPS = 160


def run_m2(arm, ports):
    """Dropout at pos 42, shadow takeover, restart+rejoin at pos 62."""
    tag = "M2_{0}".format(arm)
    os.makedirs(MIG_LOG, exist_ok=True)
    root_log = os.path.join(MIG_LOG, tag + ".root.log")
    env = base_mig_env(arm, shadow=True)
    three = ports.take(3)
    procs = []
    paths = {"root": root_log}
    for i, port in enumerate(three):
        p = os.path.join(MIG_LOG, "{0}.w{1}.log".format(tag, i + 1))
        procs.append(start_worker(env, port, p, gpu_index=i + 1))
        paths["w{0}".format(i + 1)] = p
    deadline = time.time() + 90
    while time.time() < deadline:
        if all(C.port_open(p) for p in three):
            break
        time.sleep(0.2)
    time.sleep(0.4)

    cmd = [C.BIN, "inference",
           "--model", C.MODELS[MIG_MODEL]["path"],
           "--tokenizer", C.MODELS[MIG_MODEL]["tokenizer"],
           "--prompt", MIG_PROMPT,
           "--steps", str(M2_STEPS),
           "--ratios", MIG_RATIOS,
           "--workers", *["127.0.0.1:%d" % p for p in three],
           "--gpu-index", "0", "--backend", "cuda", "--nthreads", "1",
           "--max-seq-len", str(M2_SEQ), "--buffer-float-type", "q80",
           "--pp-float-type", arm,
           "--temperature", "0", "--seed", "42",
           "--enable-stage-full-weights", "--enable-pp-migration",
           "--last-stage-sampling", "0", "--benchmark"]
    root = subprocess.Popen(cmd, env=env, stdout=open(root_log, "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    killed_at = rejoined_at = None
    t_kill = t_rejoin = t_takeover = t_rejoined = None
    aborted = ""
    try:
        got = wait_position(root_log, M2_KILL_POS, timeout=300.0)
        if got < M2_KILL_POS:
            aborted = "decode never reached pos=%d (last=%d)" % (M2_KILL_POS, got)
        else:
            killed_at = got
            t_kill = time.time()
            print("    SIGKILL worker1 at pos=%d" % got, flush=True)
            kill_proc(procs[0])
            landed = wait_for_any(root_log, ("[failover] takeover", "Critical error",
                                             "inference stopped"), 180.0)
            print("    after kill: %s" % (landed or "no marker"), flush=True)
            if landed == "[failover] takeover":
                resumed = wait_position(root_log, killed_at + 1, timeout=180.0, poll=0.02)
                if resumed > killed_at:
                    t_takeover = time.time()
                got2 = wait_position(root_log, M2_REJOIN_POS, timeout=300.0)
                if got2 >= M2_REJOIN_POS:
                    rejoined_at = got2
                    t_rejoin = time.time()
                    print("    restart worker1 at pos=%d" % got2, flush=True)
                    path = os.path.join(MIG_LOG, tag + ".w1b.log")
                    procs[0] = start_worker(env, three[0], path, gpu_index=1)
                    paths["w1b"] = path
                    outcome = wait_for_any(root_log, ("[pool] node=1 rejoined stage",
                                                      "[e1-end]",
                                                      "Critical error"), 300.0)
                    if outcome == "[pool] node=1 rejoined stage":
                        t_rejoined = time.time()
                    print("    after restart: %s" % (outcome or "no marker"), flush=True)
                else:
                    aborted = "decode stalled at pos=%d before rejoin" % got2
            else:
                aborted = landed or "pipeline did not survive the takeover"
        try:
            root.wait(timeout=1200)
        except subprocess.TimeoutExpired:
            aborted = aborted or "root did not exit"
            kill_proc(root)
            try:
                root.wait(timeout=60)
            except Exception:
                pass
    finally:
        stop_all(procs)
    C.wait_gpus_idle(120)
    return finish_m2(tag, arm, root.returncode, paths, killed_at, rejoined_at,
                     t_kill, t_rejoin, t_takeover, t_rejoined, aborted)


def finish_m2(tag, arm, rc, paths, killed_at, rejoined_at,
              t_kill, t_rejoin, t_takeover, t_rejoined, aborted):
    texts = {k: read_text(v) for k, v in paths.items()}
    body = texts["root"]
    series = token_series(paths["root"])
    convs = C.parse_conversions(texts)
    ppcomm = C.parse_pp_comm(texts)
    precision = C.parse_pp_precision(body)
    split = C.FAILOVER_SPLIT_RE.search(body)
    takeover = C.FAILOVER_TAKEOVER_RE.search(body)
    rejoined = C.REJOIN_RE.search(body)
    catchups = [m.groupdict() for m in C.CATCHUP_RE.finditer(body)]
    sealed = [c for c in catchups if c.get("seal") == "1"]
    text = C.generated_text(body, MIG_PROMPT)
    critical = [l.strip() for l in body.splitlines() if "Critical error" in l]

    takeover_convs = [c for c in convs if c["phase"] == "takeover" and c["convert_us"] is not None]
    rollback_convs = [c for c in convs if c["phase"] == "rollback"]

    before_tokens = [(p, w) for p, w in series if killed_at and p < killed_at]
    after_tokens = [(p, w) for p, w in series if killed_at and p > killed_at]
    takeover_token_ms = None
    takeover_overhead_ms = None
    if killed_at:
        first_after = next(((p, w) for p, w in series if p > killed_at), None)
        baseline = C.median([w for _, w in before_tokens])
        if first_after is not None:
            takeover_token_ms = first_after[1]
            if baseline is not None:
                takeover_overhead_ms = max(0.0, first_after[1] - baseline)

    send_bytes = sum(r["send_wire_bytes"] for r in ppcomm if r["role"] == "worker")
    tail = None
    m = re.search(r"tokens/s: ([\d.]+)", body)
    if m:
        tail = float(m.group(1))

    return {
        "experiment": "M2", "run": tag, "arm": arm, "rc": rc,
        "completed": 1 if "[e1-end]" in body else 0,
        "migration_pos": "", "second_migration_pos": "",
        "migration_layers": ("%d,%d" % (int(split.group("start")), int(split.group("end")))
                             if split else ""),
        "migration_count": "",
        "recover_status": "takeover" if takeover else "none",
        "recover_stall_ms": "",
        "recover_state_bytes": "",
        "kill_pos": killed_at or "", "rejoin_pos": rejoined_at or "",
        "takeover_seen": 1 if takeover else 0,
        "rejoin_seen": 1 if rejoined else 0,
        "catchup_steps": len(catchups) or "",
        "catchup_sealed": len(sealed) if catchups else "",
        "convert_count": len(takeover_convs),
        "convert_kinds": ",".join(sorted({c["kind"] for c in convs if c["phase"] == "takeover"})),
        "convert_us_total": sum(c["convert_us"] for c in takeover_convs),
        "convert_us_max": max((c["convert_us"] for c in takeover_convs), default=""),
        "rollback_count": len(rollback_convs),
        "rollback_kinds": ",".join(sorted({c["kind"] for c in rollback_convs})),
        "tpot_before_median_ms": C.median([w for _, w in before_tokens]),
        "tpot_after_median_ms": C.median([w for _, w in after_tokens]),
        "tpot_delta_ms": ((C.median([w for _, w in after_tokens])
                           - C.median([w for _, w in before_tokens]))
                          if before_tokens and after_tokens else ""),
        "switch_cost_ms": takeover_overhead_ms if takeover_overhead_ms is not None else "",
        "takeover_latency_ms": (1000.0 * (t_takeover - t_kill)) if (t_kill and t_takeover) else "",
        "rejoin_latency_ms": (1000.0 * (t_rejoined - t_rejoin)) if (t_rejoin and t_rejoined) else "",
        "tokens": len(series),
        "wire_bytes_per_tok": precision["wire_bytes_per_tok"] if precision else "",
        "fp32_bytes_per_tok": precision["fp32_bytes_per_tok"] if precision else "",
        "compression_ratio": precision["compression_ratio"] if precision else "",
        "send_wire_bytes_total": send_bytes,
        "text_len": len(text),
        "tail_tokens_per_s": tail if tail is not None else "",
        "issued_ok": "",
        "issued_reason": "dropout",
        "aborted_reason": aborted or ("; ".join(critical[:1]) if critical else ""),
        "convert_detail": ";".join(
            "{0}:n{1}L{2}:{3}us".format(c["kind"], c["node"], c["layer"], c["convert_us"])
            for c in takeover_convs),
        "gen_text": text,
    }


def phase_migration(args):
    C.ensure_dirs()
    os.makedirs(MIG_LOG, exist_ok=True)
    ports = C.PortAllocator(base=32101)
    rows = {}
    want = args.migration_experiments
    # A phase limited to M2 keeps the M1 rows already measured instead of
    # blanking the table: both experiments write into the same CSV.
    if want in ("all", "m2"):
        for r in C.read_csv(MIG_CSV):
            key = (r.get("experiment"), r.get("arm"))
            if r.get("experiment") == "M1":
                rows[key] = dict(r)
    if want in ("all", "m1"):
        for arm in C.ARM_ORDER:
            print("[M1] arm={0} migrate@{1} reverse@{2}".format(
                arm, M1_MIGRATE_POS, M1_SECOND_POS), flush=True)
            rec = run_m1(arm, ports)
            rows[("M1", arm)] = rec
            print("    rc={0} completed={1} conv={2} kinds={3} us={4} stall={5} "
                  "tpot {6}->{7} bytes/tok={8}".format(
                      rec["rc"], rec["completed"], rec["convert_count"],
                      rec["convert_kinds"], rec["convert_us_total"],
                      rec["recover_stall_ms"],
                      _f(rec["tpot_before_median_ms"]), _f(rec["tpot_after_median_ms"]),
                      rec["wire_bytes_per_tok"]), flush=True)
    if want in ("all", "m2"):
        for arm in C.ARM_ORDER:
            print("[M2] arm={0} kill@{1} rejoin@{2}".format(arm, M2_KILL_POS, M2_REJOIN_POS),
                  flush=True)
            rec = run_m2(arm, ports)
            rows[("M2", arm)] = rec
            print("    rc={0} completed={1} takeover={2} rejoin={3} catchup={4}/{5} "
                  "conv={6} kinds={7} rollback={8} bytes/tok={9}".format(
                      rec["rc"], rec["completed"], rec["takeover_seen"], rec["rejoin_seen"],
                      rec["catchup_sealed"], rec["catchup_steps"],
                      rec["convert_count"], rec["convert_kinds"], rec["rollback_count"],
                      rec["wire_bytes_per_tok"]), flush=True)

    # Cross-arm text comparison: f32 is the reference a q80 arm must be read
    # against, per experiment.
    for exp in ("M1", "M2"):
        ref = rows.get((exp, "f32"))
        for arm in C.ARM_ORDER:
            rec = rows.get((exp, arm))
            if rec is None:
                continue
            rec.setdefault("text_exact_vs_other_arm", "")
            rec.setdefault("text_prefix_chars_vs_other_arm", "")
            if ref is None or not rec.get("gen_text"):
                continue
            if arm == "f32":
                rec["text_exact_vs_other_arm"] = 1
                rec["text_prefix_chars_vs_other_arm"] = len(rec["gen_text"])
            else:
                share, exact = C.text_prefix_agreement(ref.get("gen_text", ""),
                                                       rec["gen_text"])
                rec["text_exact_vs_other_arm"] = 1 if exact else 0
                rec["text_prefix_chars_vs_other_arm"] = share

    tmp = MIG_CSV + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MIG_FIELDS, extrasaction="ignore")
        w.writeheader()
        for key in sorted(rows):
            w.writerow(rows[key])
    os.replace(tmp, MIG_CSV)
    print("[migration] wrote {0} rows -> {1}".format(len(rows), MIG_CSV))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    choices=("perf", "ops", "quality", "migration", "all"))
    ap.add_argument("--models", nargs="*", default=list(C.MODELS))
    ap.add_argument("--quality-seq", type=int, default=QUALITY_SEQ)
    ap.add_argument("--keep-bins", action="store_true")
    ap.add_argument("--migration-experiments", default="all",
                    choices=("all", "m1", "m2"))
    args = ap.parse_args()

    if not C.gpus_idle():
        print("!! GPUs are not idle before the run: {0}".format(C.gpu_snapshot()),
              flush=True)
    if args.phase in ("perf", "all"):
        phase_perf(args)
    if args.phase in ("ops", "all"):
        phase_ops(args)
    if args.phase in ("quality", "all"):
        phase_quality(args)
    if args.phase in ("migration", "all"):
        phase_migration(args)


if __name__ == "__main__":
    main()
