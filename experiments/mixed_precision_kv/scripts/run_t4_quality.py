#!/usr/bin/env python3
"""Part C-1: static inference quality matrix on 4x Tesla T4.

Groups (primary KV / shadow KV), all four measured against G0 as the FP32
reference:
    G0 f32/f32    G1 f32/q2    G2 q4/f32    G3 q4/q2

Two things are measured for every (model, group, seq_len) cell:

1. teacher-forced PPL / logits. The prompt is a long, semantically coherent
   technical corpus cut to an exact token count, and the last
   EDGEVISOR_TEACHER_FORCE_EVAL_LAST=64 positions are scored one token at a
   time with ``EDGEVISOR_EVAL_PPL_FILE`` (JSONL per position) and
   ``EDGEVISOR_EVAL_LOGITS_BIN`` (raw FP32 [64, vocab] rows). The FP32 logits
   let the script compute the reference-relative metrics itself instead of
   trusting a printed aggregate: MSE / MAE / MaxAbs / cosine / KL(G0||Gx) /
   Top-1 argmax agreement, all on the same 64 positions.

2. greedy text agreement. The same run continues to ``steps = max_seq_len``
   with temperature 0, and its generated text is compared byte-for-byte with
   the G0 text for the same (model, seq). A precision change that alters the
   distribution shows up as an earlier divergence in this string, which is why
   the prefix-agreement length is recorded next to the token match rate.

Run shape (the two hard-won details):

* ``--last-stage-sampling 0`` is mandatory. With last-stage sampling on, this
  build's root logits are zeroed, the scored rows become uniform, and PPL
  degenerates to exactly vocab_size (128256 / 151669). Verified before the
  matrix was run.
* ``--benchmark`` is mandatory too. Without it the eval's per-position logits
  are garbage (``mean_nll`` in the 2e8 range, ``ppl=inf``) because the root
  does not enable profiling and the logits pipe is not refreshed on the
  teacher-forced steps. Same command with ``--benchmark`` gives mean_nll ~1.0
  on the same prompt, repeatably. So the public Part A/B flags are kept and
  ``--benchmark`` is added; nothing else differs between the four groups.

Everything else matches Part A/B: ``--backend cuda --nthreads 1
--buffer-float-type q80 --temperature 0 --seed 42 --enable-stage-full-weights
--enable-pp-migration``, ``EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS='2,2;2,2;2,2'``
and ``EDGEVISOR_IGNORE_EOS=1``.

Usage:
    python3 run_t4_quality.py                       # full matrix
    python3 run_t4_quality.py --models llama3.2-3b  # one model
    python3 run_t4_quality.py --groups G0 G3 --seqs 512
    python3 run_t4_quality.py --report              # rewrite the CSV only
"""

import argparse
import csv
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_common as C

QUALITY_CSV = os.path.join(C.DATA_DIR, "t4_quality_matrix.csv")
RUNS_CSV = os.path.join(C.DATA_DIR, "t4_quality_runs.csv")
CALIB_JSON = os.path.join(C.DATA_DIR, "t4_quality_prompts.json")

QUALITY_DIR = os.path.join(C.LOG_DIR, "quality")
BIN_DIR = os.path.join(C.LOG_DIR, "quality_bins")

# Eval tail length the task fixes.
EVAL_LAST = 64
# Greedy continuation length used for the text-agreement check.
TEXT_STEPS = 32

SEQ_CONFIGS = (512, 2048, 4096)


def prompt_tokens_for(seq):
    """Exact prompt length for each window: 480 / 1984 / 3968 tokens.

    The 64 teacher-forced positions are the *last* 64 tokens of the prompt
    (``split_pos = nInputTokens - 1 - 64``), so the prompt itself must fit
    inside the window. Generation then starts at ``nInputTokens - 1`` and runs
    to ``steps = max_seq_len``, which leaves

        seq=512   prompt 480  -> 33 generated positions
        seq=2048  prompt 1984 -> 65 generated positions
        seq=4096  prompt 3968 -> 129 generated positions

    so a 32-token greedy continuation fits in every cell, and the scored tail
    is a real slice of the same long document in all three.
    """
    return {512: 480, 2048: 1984, 4096: 3968}[seq]


def build_prompt_for_tokens(tok, body, total_tokens, model_key):
    """Cut the corpus so the fully formatted prompt is exactly `total_tokens`.

    The corpus is sliced on token boundaries rather than character counts, so
    the count is exact instead of estimated: encode the body, cut to the wanted
    length, decode back. Total tokens are monotone in the body length but not
    strictly step-by-step (one body token can add two prompt tokens when the
    cut lands mid-word), so a bisect localises the answer and a short local
    scan finds the exact cut.
    """
    ids = tok.encode(body)
    if len(ids) < 16:
        raise RuntimeError("corpus too short for %s" % model_key)
    cache = {}

    def total_for(n):
        if n not in cache:
            text = tok.decode_tokens(ids[:n]).strip()
            wrapped = format_chat(model_key, text)
            cache[n] = (len(tok.encode(wrapped)), wrapped)
        return cache[n]

    lo, hi = 8, len(ids)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        total, _ = total_for(mid)
        if total == total_tokens:
            break
        if total < total_tokens:
            if best is None or total > best[1]:
                best = (mid, total)
            lo = mid + 1
        else:
            hi = mid - 1

    # Local scan: the mapping jumps, so the exact target may sit one or two
    # body tokens away from the bisect result.
    centre = best[0] if best else max(8, len(ids) // 2)
    for delta in range(0, 48):
        for n in (centre + delta, centre - delta):
            if 8 <= n <= len(ids):
                total, wrapped = total_for(n)
                if total == total_tokens:
                    return wrapped, n, total

    total, wrapped = total_for(centre)
    return wrapped, centre, total


def format_chat(model_key, body):
    """The chat framing the engine adds for this tokenizer.

    Both templates are applied by the script instead of letting the engine do
    it, because the engine's ``buildInferencePrompt`` only templates a prompt
    that does not already look chat formatted, and a pre-formatted prompt is
    passed through verbatim. That makes the python token count and the engine
    token count identical, which the exact prompt length depends on.
    """
    if model_key == "qwen3-8b":
        return ("<|im_start|>user\n" + body + "<|im_end|>\n"
                "<|im_start|>assistant\n")
    return ("<|start_header_id|>user<|end_header_id|>\n\n" + body +
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


def load_tokenizer(model_key):
    """The engine's own tokenizer file, read by the faithful re-implementation."""
    from ev_tok import Tokenizer  # shipped alongside this script
    return Tokenizer(C.MODELS[model_key]["tokenizer"])


# ---------------------------------------------------------------------------
# Offline metrics on the exported FP32 logits
# ---------------------------------------------------------------------------

def read_logits(path, vocab, rows):
    """The FP32 [rows, vocab] matrix the engine appended, newest rows last.

    The engine opens the file in append mode, so a re-used path would silently
    concatenate two runs. Every caller deletes it first; this reader keeps only
    the last `rows` blocks so a stray earlier block cannot shift the alignment.
    """
    np = _numpy()
    size = os.path.getsize(path)
    want = rows * vocab * 4
    if size < want:
        raise RuntimeError("logits file %s has %d bytes, need %d" % (path, size, want))
    with open(path, "rb") as fh:
        fh.seek(size - want)
        raw = fh.read(want)
    return np.frombuffer(raw, dtype=np.float32).reshape(rows, vocab).astype(np.float64)


_NP = None


def _numpy():
    """numpy is used for the vocab-wide reductions only; it is present here."""
    global _NP
    if _NP is None:
        import numpy
        _NP = numpy
    return _NP


def _log_softmax(m):
    np = _numpy()
    mx = m.max(axis=1, keepdims=True)
    shifted = m - mx
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def compare_rows(ref, alt, vocab, rows):
    """Reference-relative logits metrics over every scored position.

    All six numbers are computed from the same two [rows, vocab] FP32 matrices:
      MSE / MAE / MaxAbs   elementwise distance on raw logits
      cosine               per-matrix flattened cosine (scale sensitive)
      KL(G0||Gx)           mean over positions of KL between the two softmaxes
      top1 match           how often the argmax token is identical

    KL is the honest directional one (reference || candidate), because the
    question is what the compressed arm lost, not what it added.
    """
    np = _numpy()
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
    return {
        "logits_mse": mse,
        "logits_mae": mae,
        "logits_max_abs": max_abs,
        "logits_cosine": cos,
        "kl_div_vs_g0": kl,
        "top1_match": top1,
    }


def text_prefix_agreement(ref_text, alt_text):
    """How many leading characters two generations share, and where they split."""
    n = min(len(ref_text), len(alt_text))
    i = 0
    while i < n and ref_text[i] == alt_text[i]:
        i += 1
    return i, ref_text == alt_text


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def extract_text(res, prompt_text):
    """The generated continuation, with the prompt echo and bookkeeping removed.

    The transcript layout on the non-timing path is:

        ... [ppl-eval] tokens=N mean_nll=... ppl=...
        <decoded prompt echo><generated text>[e1-end] pos=<steps> ...

    so the boundary before is the last ``[ppl-eval] tokens=`` line and the
    boundary after is the ``[e1-end]`` marker. When per-token timing is on the
    same line carries a ``[token-e2e] ...`` prefix per token, which is stripped
    line by line; that keeps the text identical between the two print modes.
    """
    lines = res.lines
    start = 0
    for i, line in enumerate(lines):
        if "[ppl-eval] tokens=" in line:
            start = i + 1
    out = []
    for line in lines[start:]:
        if "[e1-end]" in line:
            line = line.split("[e1-end]")[0]
            out.append(line)
            break
        if "tokens/s:" in line or "Stage/Node Profile Summary" in line:
            break
        if line.startswith("[token-prof]") or line.startswith("[token-e2e]"):
            continue
        if "[token-e2e]" in line:
            line = line.split("[token-e2e]")[0]
        out.append(line)
    text = "".join(out)
    # The engine echoes the prompt in front of the first generated token. Cut
    # the echo at the tail of the prompt so the string is only what it wrote.
    tail = prompt_text.strip()[-80:]
    idx = text.find(tail)
    if idx >= 0:
        text = text[idx + len(tail):]
    return text


def run_cell(model_key, group, seq, prompt, target_tokens, ports, sampler):
    """One (model, group, seq) measurement, with its logits and text."""
    tag = "C1_{0}_{1}_s{2}".format(model_key, group, seq)
    os.makedirs(QUALITY_DIR, exist_ok=True)
    os.makedirs(BIN_DIR, exist_ok=True)
    ppl_path = os.path.join(QUALITY_DIR, tag + ".ppl.jsonl")
    bin_path = os.path.join(BIN_DIR, tag + ".logits.bin")
    for p in (ppl_path, bin_path):
        if os.path.exists(p):
            os.remove(p)

    steps = seq
    env = C.base_env(kv=C.GROUPS[group], depth=2, token_timing=False)
    env["EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS"] = "2,2;2,2;2,2"
    env["EDGEVISOR_TEACHER_FORCE_EVAL_LAST"] = str(EVAL_LAST)
    env["EDGEVISOR_EVAL_PPL_FILE"] = ppl_path
    env["EDGEVISOR_EVAL_LOGITS_BIN"] = bin_path

    three = ports.take(3)
    cmd = [
        C.BIN, "inference",
        "--model", C.MODELS[model_key]["path"],
        "--tokenizer", C.MODELS[model_key]["tokenizer"],
        "--prompt", prompt,
        "--steps", str(steps),
        "--ratios", C.MODELS[model_key]["ratios"],
        "--workers", *["127.0.0.1:{0}".format(p) for p in three],
        "--gpu-index", "0", "--backend", "cuda", "--nthreads", "1",
        "--max-seq-len", str(seq),
        "--buffer-float-type", "q80",
        "--temperature", "0", "--seed", "42",
        "--enable-stage-full-weights", "--enable-pp-migration",
        "--last-stage-sampling", "0",
        "--benchmark",
    ]
    log_path = os.path.join(QUALITY_DIR, tag + ".root.log")
    sampler.start()
    try:
        with C.WorkerSet(env, three, QUALITY_DIR, tag) as ws:
            res = C.run_root(cmd, env, log_path, tag, timeout=5400)
            worker_logs = ws.logs()
    finally:
        sampler.stop()

    mean_nll = None
    tokens_eval = 0
    for line in res.lines:
        if "mean_nll=" in line and "ppl=" in line:
            parts = line.split()
            for p in parts:
                if p.startswith("tokens="):
                    tokens_eval = int(p.split("=")[1])
                elif p.startswith("mean_nll="):
                    mean_nll = float(p.split("=")[1])
    text = extract_text(res, prompt)
    kv_perf = C.parse_kv_perf({"root": res.text, "w": "\n".join(worker_logs)})
    return {
        "tag": tag,
        "rc": res.rc,
        "wall_s": res.wall_s,
        "mean_nll": mean_nll,
        "tokens_eval": tokens_eval,
        "text": text,
        "bin_path": bin_path,
        "ppl_path": ppl_path,
        "log_path": log_path,
        "kv_perf": kv_perf,
        "peak_mib": sampler.peak_all(),
        "errors": "; ".join(C.error_lines(res.text)[:2]),
        "prompt_tokens": measured_prompt_tokens(res),
    }


def measured_prompt_tokens(res):
    for line in res.lines:
        if "prompt_tokens=" in line:
            for p in line.split():
                if p.startswith("prompt_tokens="):
                    return int(p.split("=")[1])
    return None


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------

RUN_FIELDS = [
    "run_id", "model", "group", "primary_kv_type", "shadow_kv_type", "seq_len",
    "prompt_tokens_requested", "prompt_tokens", "tokens_eval", "mean_nll",
    "ppl", "rc", "wall_s", "char_len", "text_md5", "gen_text",
    "peak_vram_mib", "errors",
]

QUALITY_FIELDS = [
    "model", "group", "primary_kv_type", "shadow_kv_type", "seq_len",
    "tokens_eval", "prompt_tokens",
    "mean_nll", "ppl", "ppl_delta_vs_g0", "ppl_rel_pct",
    "logits_mse", "logits_mae", "logits_max_abs", "logits_cosine",
    "kl_div_vs_g0", "top1_match_rate", "top1_matches",
    "text_exact_match", "text_prefix_agree_chars", "text_len_chars",
    "gen_text", "ref_text_g0",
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


def import_md5(text):
    import hashlib
    return hashlib.md5(text.encode("utf-8", "replace")).hexdigest()


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def phase_matrix(args):
    C.ensure_dirs()
    from ev_tok import Tokenizer
    ports = C.PortAllocator(base=32601)
    os.makedirs(QUALITY_DIR, exist_ok=True)
    os.makedirs(BIN_DIR, exist_ok=True)

    run_key = ("model", "group", "seq_len")
    done = done_keys(RUNS_CSV, run_key)
    done_q = done_keys(QUALITY_CSV, run_key)
    models = args.models
    groups = args.groups
    seqs = args.seqs

    prompts = {}
    for model_key in models:
        tok = Tokenizer(C.MODELS[model_key]["tokenizer"])
        with open(args.corpus) as fh:
            body = fh.read()
        for seq in seqs:
            target = prompt_tokens_for(seq)
            prompt, body_tokens, actual = build_prompt_for_tokens(tok, body, target, model_key)
            # The total token count is not continuous in the body cut: a cut
            # that lands mid-word can add two prompt tokens at once, so the
            # exact target is sometimes unreachable. Anything within two tokens
            # is accepted and the real count is recorded in the CSV rather than
            # silently rounded.
            if abs(actual - target) > 2:
                raise RuntimeError(
                    "prompt for {0} seq={1} is {2} tokens, wanted {3} +-2; the corpus "
                    "is too short for this window".format(model_key, seq, actual, target))
            prompts[(model_key, seq)] = prompt
            print("[quality] {0} seq={1} target={2} actual={3} chars={4}".format(
                model_key, seq, target, actual, len(prompt)), flush=True)

    # G0 first inside every (model, seq): it is the reference every other group
    # is scored against, and its logits have to still be on disk while they are.
    ordered = [g for g in ("G0",) if g in groups] + [g for g in groups if g != "G0"]
    total = len(models) * len(seqs) * len(ordered)
    idx = 0
    for model_key in models:
        vocab = VOCAB[model_key]
        for seq in seqs:
            prompt = prompts[(model_key, seq)]
            target = prompt_tokens_for(seq)
            ref_bin = os.path.join(BIN_DIR, "C1_{0}_G0_s{1}.logits.bin".format(model_key, seq))
            ref_text = None
            ref_ppl = None
            ref_tokens = 0
            for group in ordered:
                idx += 1
                key = (model_key, group, str(seq))
                if key in done_q and not args.force:
                    print("[quality] {0}/{1} skip {2}".format(idx, total, key), flush=True)
                    # a skipped G0 still has to supply the reference for its
                    # siblings, so rebuild it from the runs table + bin
                    if group == "G0":
                        ref_text, ref_ppl, ref_tokens = _ref_from_runs(model_key, seq)
                    continue
                print("[quality] {0}/{1} {2} {3} seq={4}".format(
                    idx, total, model_key, group, seq), flush=True)
                sampler = C.GpuSampler(0.1)
                cell = run_cell(model_key, group, seq, prompt, target, ports, sampler)
                ppl = math.exp(cell["mean_nll"]) if cell["mean_nll"] is not None else None
                append_row(RUNS_CSV, {
                    "run_id": cell["tag"],
                    "model": model_key,
                    "group": group,
                    "primary_kv_type": C.GROUPS[group][0],
                    "shadow_kv_type": C.GROUPS[group][1],
                    "seq_len": seq,
                    "prompt_tokens_requested": target,
                    "prompt_tokens": cell["prompt_tokens"],
                    "tokens_eval": cell["tokens_eval"],
                    "mean_nll": "" if cell["mean_nll"] is None else "%.6f" % cell["mean_nll"],
                    "ppl": "" if ppl is None else "%.6f" % ppl,
                    "rc": cell["rc"],
                    "wall_s": "%.1f" % cell["wall_s"],
                    "char_len": len(cell["text"]),
                    "text_md5": import_md5(cell["text"]),
                    "gen_text": cell["text"],
                    "peak_vram_mib": "|".join(str(v) for v in cell["peak_mib"]),
                    "errors": cell["errors"],
                }, RUN_FIELDS)
                print("    rc={0} tokens={1} mean_nll={2} ppl={3} chars={4}".format(
                    cell["rc"], cell["tokens_eval"],
                    "NA" if cell["mean_nll"] is None else "%.5f" % cell["mean_nll"],
                    "NA" if ppl is None else "%.4f" % ppl,
                    len(cell["text"])), flush=True)

                if group == "G0":
                    ref_text = cell["text"]
                    ref_ppl = ppl
                    ref_tokens = cell["tokens_eval"]
                    row = score_cell(model_key, group, seq, cell, None, None, vocab,
                                     ppl, ref_text, ref_ppl)
                else:
                    if not os.path.exists(ref_bin):
                        print("    !! reference G0 logits missing, metrics skipped",
                              flush=True)
                        row = score_cell(model_key, group, seq, cell, None, None, vocab,
                                         ppl, ref_text, ref_ppl)
                    else:
                        row = score_cell(model_key, group, seq, cell, ref_bin,
                                         cell["bin_path"], vocab, ppl, ref_text, ref_ppl)
                    # the candidate bin has served its purpose
                    if not args.keep_bins:
                        try:
                            os.remove(cell["bin_path"])
                        except OSError:
                            pass
                append_row(QUALITY_CSV, row, QUALITY_FIELDS)
            if not args.keep_bins and os.path.exists(ref_bin):
                try:
                    os.remove(ref_bin)
                except OSError:
                    pass

    print("[quality] matrix done")


def _ref_from_runs(model_key, seq):
    """Pull a finished G0 cell's text/PPL/token count back out of the runs CSV."""
    for r in read_csv(RUNS_CSV):
        if (r.get("model") == model_key and r.get("group") == "G0"
                and r.get("seq_len") == str(seq)):
            ppl = float(r["ppl"]) if r.get("ppl") else None
            return r.get("gen_text", ""), ppl, int(r["tokens_eval"] or 0)
    return None, None, 0


def score_cell(model_key, group, seq, cell, ref_bin, alt_bin, vocab,
               ppl, ref_text, ref_ppl):
    """Build one row of the quality CSV for a finished cell.

    The logits metrics need both FP32 matrices on disk; when the reference bin
    is gone (or the cell failed) the row still carries PPL and the text
    comparison, with the logits columns left empty rather than guessed.
    """
    rec = {
        "model": model_key,
        "group": group,
        "primary_kv_type": C.GROUPS[group][0],
        "shadow_kv_type": C.GROUPS[group][1],
        "seq_len": seq,
        "tokens_eval": cell["tokens_eval"],
        "prompt_tokens": cell["prompt_tokens"],
        "mean_nll": "" if cell["mean_nll"] is None else "%.6f" % cell["mean_nll"],
        "ppl": "" if ppl is None else "%.6f" % ppl,
    }
    if ppl is not None and ref_ppl:
        rec["ppl_delta_vs_g0"] = "%.6f" % (ppl - ref_ppl)
        rec["ppl_rel_pct"] = "%.4f" % (100.0 * (ppl - ref_ppl) / ref_ppl)
    if ref_text is not None:
        share, exact = text_prefix_agreement(ref_text, cell["text"])
        rec["text_prefix_agree_chars"] = share
        rec["text_exact_match"] = 1 if exact else 0
        rec["gen_text"] = cell["text"]
        rec["ref_text_g0"] = ref_text
    rec["text_len_chars"] = len(cell["text"])
    if ref_bin and alt_bin and cell["tokens_eval"] > 0:
        a = read_logits(ref_bin, vocab, cell["tokens_eval"])
        b = read_logits(alt_bin, vocab, cell["tokens_eval"])
        m = compare_rows(a, b, vocab, cell["tokens_eval"])
        rec["logits_mse"] = "%.6e" % m["logits_mse"]
        rec["logits_mae"] = "%.6e" % m["logits_mae"]
        rec["logits_max_abs"] = "%.6f" % m["logits_max_abs"]
        rec["logits_cosine"] = "%.8f" % m["logits_cosine"]
        rec["kl_div_vs_g0"] = "%.6e" % m["kl_div_vs_g0"]
        rec["top1_matches"] = m["top1_match"]
        rec["top1_match_rate"] = "%.4f" % (m["top1_match"] / float(cell["tokens_eval"]))
    print("    ppl={0} kl={1} top1={2} prefix={3}/{4}".format(
        rec.get("ppl", ""), rec.get("kl_div_vs_g0", "-"),
        rec.get("top1_match_rate", "-"), rec.get("text_prefix_agree_chars", "-"),
        len(cell["text"])), flush=True)
    return rec


def phase_report(args):
    """Rebuild the summary table from the runs table + the logits bins.

    A row that already carries logits metrics is kept as-is: the bins they came
    from are deleted right after scoring (they are 33-39 MB each), so a later
    report run cannot recompute them and must not blank them out. Only rows
    missing a metric, with both bins still on disk, get (re)scored.
    """
    runs = read_csv(RUNS_CSV)
    if not runs:
        print("[quality] no runs recorded")
        return
    prev = {}
    for row in read_csv(QUALITY_CSV):
        prev[(row.get("model"), row.get("group"), row.get("seq_len"))] = row
    group_order = {g: i for i, g in enumerate(C.GROUP_ORDER)}
    rows = []
    by_cell = {}
    for r in runs:
        by_cell[(r["model"], r["group"], int(r["seq_len"]))] = r

    for (model_key, group, seq), r in sorted(
            by_cell.items(), key=lambda kv: (kv[0][0], kv[0][2], group_order.get(kv[0][1], 9))):
        ref = by_cell.get((model_key, "G0", seq))
        vocab = VOCAB[model_key]
        tokens_eval = int(r["tokens_eval"]) if r["tokens_eval"] else 0
        old = prev.get((model_key, group, str(seq)), {})
        rec = {
            "model": model_key, "group": group,
            "primary_kv_type": r["primary_kv_type"],
            "shadow_kv_type": r["shadow_kv_type"],
            "seq_len": seq,
            "tokens_eval": tokens_eval,
            "prompt_tokens": r["prompt_tokens"],
            "mean_nll": r["mean_nll"],
            "ppl": r["ppl"],
            "text_len_chars": r["char_len"],
        }
        if ref is not None and r["ppl"] and ref["ppl"]:
            ppl = float(r["ppl"])
            ppl0 = float(ref["ppl"])
            rec["ppl_delta_vs_g0"] = "%.6f" % (ppl - ppl0)
            rec["ppl_rel_pct"] = "%.4f" % (100.0 * (ppl - ppl0) / ppl0)
        if ref is not None:
            ref_txt = ref.get("gen_text", "")
            alt_txt = r.get("gen_text", "")
            share, exact = text_prefix_agreement(ref_txt, alt_txt)
            rec["text_prefix_agree_chars"] = share
            rec["text_exact_match"] = 1 if exact else 0
            rec["gen_text"] = alt_txt
            rec["ref_text_g0"] = ref_txt
        if old.get("logits_mse"):
            for k in ("logits_mse", "logits_mae", "logits_max_abs", "logits_cosine",
                      "kl_div_vs_g0", "top1_match_rate", "top1_matches"):
                rec[k] = old[k]
        else:
            ref_bin = os.path.join(BIN_DIR, "C1_{0}_G0_s{1}.logits.bin".format(model_key, seq))
            alt_bin = os.path.join(BIN_DIR, "C1_{0}_{1}_s{2}.logits.bin".format(model_key, group, seq))
            if tokens_eval > 0 and os.path.exists(ref_bin) and os.path.exists(alt_bin):
                a = read_logits(ref_bin, vocab, tokens_eval)
                b = read_logits(alt_bin, vocab, tokens_eval)
                m = compare_rows(a, b, vocab, tokens_eval)
                rec["logits_mse"] = "%.6e" % m["logits_mse"]
                rec["logits_mae"] = "%.6e" % m["logits_mae"]
                rec["logits_max_abs"] = "%.6f" % m["logits_max_abs"]
                rec["logits_cosine"] = "%.8f" % m["logits_cosine"]
                rec["kl_div_vs_g0"] = "%.6e" % m["kl_div_vs_g0"]
                rec["top1_matches"] = m["top1_match"]
                rec["top1_match_rate"] = "%.4f" % (m["top1_match"] / float(tokens_eval))
        rows.append(rec)
        print("[report] {0} {1} seq={2} ppl={3} kl={4} top1={5}".format(
            model_key, group, seq, rec.get("ppl"), rec.get("kl_div_vs_g0"),
            rec.get("top1_match_rate")), flush=True)

    tmp = QUALITY_CSV + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=QUALITY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for rec in rows:
            w.writerow(rec)
    os.replace(tmp, QUALITY_CSV)
    print("[report] wrote {0} rows -> {1}".format(len(rows), QUALITY_CSV))

    # The raw FP32 logits are ~33 MB (Llama) / ~39 MB (Qwen) per cell and are
    # only needed to derive the metrics above. Once the CSV holds them the bins
    # can go, which keeps /tmp from filling up during the 8B half of the matrix.
    freed = 0
    if not args.keep_bins:
        for name in sorted(os.listdir(BIN_DIR)) if os.path.isdir(BIN_DIR) else []:
            if not name.endswith(".logits.bin"):
                continue
            path = os.path.join(BIN_DIR, name)
            try:
                freed += os.path.getsize(path)
                os.remove(path)
            except OSError:
                pass
        print("[report] removed raw logits bins ({0:.1f} MiB)".format(freed / 1048576.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["llama3.2-3b", "qwen3-8b"],
                    choices=list(C.MODELS.keys()))
    ap.add_argument("--groups", nargs="+", default=list(C.GROUP_ORDER),
                    choices=list(C.GROUP_ORDER))
    ap.add_argument("--seqs", nargs="+", type=int, default=list(SEQ_CONFIGS))
    ap.add_argument("--corpus", default=os.path.join(C.DATA_DIR, "quality_corpus.txt"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep-bins", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        phase_report(args)
    else:
        phase_matrix(args)


VOCAB = {"llama3.2-3b": 128256, "qwen3-8b": 151669}

if __name__ == "__main__":
    main()
