#!/usr/bin/env python3
"""Calibrate the 2B budget ladder and prove the takeover path, per model.

Two things only, no tables:

1. ``shadow-cap`` / ``redundancy`` / ``shadow-coverage`` at a ladder of
   EDGEVISOR_FREE_BYTES_OVERRIDE values, so the real sweep can pick budgets that
   span 0 -> partial -> complete cover on each model instead of quoting a fixed
   ladder that is below the primary residency of the bigger models.
2. One SIGKILL takeover with q2 shadow, to confirm the kill point, the
   ``[failover] takeover`` line and the post-takeover logits side channel all
   behave the way the final 2C table needs.
"""

import os
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_dyn_common as C

LOG = os.path.join(C.LOG_DIR, "calib")
SEQ = 1024
BUDGETS_MIB = (64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144)
MODELS = sys.argv[1:] or ["llama3.2-3b", "qwen3-8b", "qwen3-14b"]

PPL_HEADER_RE = re.compile(
    r"\[ppl-eval\] teacher_forced_last=(\d+) split_pos=(\d+) prompt_tokens=(\d+)")
MB_RE = re.compile(r"\[mb-trace\].*token_start=(\d+)")


def scan(ports, model_key, prompt_small):
    print("=== {0} budget scan (seq={1}) ===".format(model_key, SEQ), flush=True)
    for shadow in ("f32", "q4", "q2"):
        for mib in BUDGETS_MIB:
            tag = "CAL_{0}_{1}_{2}".format(model_key, shadow, mib)
            env = C.base_env(token_timing=False, kv="f32", shadow=shadow,
                             budget_bytes=mib * 1024 * 1024)
            env["EDGEVISOR_BUBBLE_SHADOW_KV"] = "1"
            env["EDGEVISOR_COVERAGE_POLICY"] = "edgevisor"
            try:
                with C.WorkerSet(env, ports.take(3), LOG, tag) as ws:
                    cmd = C.inference_cmd(model_key, SEQ, 12, ws.ports, prompt_small,
                                          pp_type="f32", last_stage_sampling=False)
                    res = C.run_root(cmd, env, os.path.join(LOG, tag + ".root.log"),
                                     tag, timeout=1800)
                    wlogs = ws.logs()
            finally:
                C.wait_gpus_idle(240)
            cap = C.parse_shadow_cap(res.text)
            mix = cap["mixed"]
            caps = ",".join(str(s["shadow_mem_cap"]) for s in mix["stages"]) if mix else "-"
            fcaps = ",".join(str(s["fp32_cap"]) for s in mix["stages"]) if mix else "-"
            cover = [c for c in C.parse_stage_coverage(res.text) if not c["edge"]]
            pcts = ",".join(C.fmt(c["coverage_pct"], 0) for c in cover) or "-"
            print("  {0:3s} {1:5d}M rc={2} caps(shadow)={3} caps(f32)={4} red={5} "
                  "cov%={6} mat={7}".format(
                      shadow, mib, res.rc, caps, fcaps, C.parse_redundancy(res.text),
                      pcts, C.parse_materialization(res.text)), flush=True)
            if C.error_lines(res.text):
                print("      ERR {0}".format(C.error_lines(res.text)[:1]), flush=True)


def takeover_trial(ports, model_key, kill_pos, eval_last, shadow="q2"):
    """One full SIGKILL takeover with post-takeover teacher-forced scoring."""
    seq = 1024 if model_key != "qwen3-14b" else 512
    ratios = C.MODELS[model_key]["takeover_ratios"]
    prompt_tokens = SEQ - eval_last if model_key != "qwen3-14b" else 448
    prompt, ptok = C.sized_prompt(model_key, prompt_tokens)
    tag = "CAL_TO_{0}_{1}".format(model_key, shadow)
    ppl_path = os.path.join(LOG, tag + ".ppl.jsonl")
    bin_path = os.path.join(LOG, tag + ".logits.bin")
    for p in (ppl_path, bin_path):
        if os.path.exists(p):
            os.remove(p)
    env = C.base_env(token_timing=False, mb_trace=True, kv="f32", shadow=shadow,
                     depth=2)
    env["EDGEVISOR_BUBBLE_SHADOW_KV"] = "1"
    env["EDGEVISOR_TEACHER_FORCE_EVAL_LAST"] = str(eval_last)
    env["EDGEVISOR_EVAL_PPL_FILE"] = ppl_path
    env["EDGEVISOR_EVAL_LOGITS_BIN"] = bin_path
    env["EDGEVISOR_MICROBATCH_RUN_ID"] = "calto"
    env["EDGEVISOR_TCP_KEEPIDLE_S"] = "2"
    env["EDGEVISOR_TCP_KEEPINTVL_S"] = "1"
    env["EDGEVISOR_TCP_KEEPCNT"] = "3"
    env["EDGEVISOR_TCP_USER_TIMEOUT_MS"] = "4000"
    env["EDGEVISOR_SYNC_ENV_VARS"] = "EDGEVISOR_TCP_USER_TIMEOUT_MS"

    ws = C.WorkerSet(env, ports.take(3), LOG, tag).start()
    log_path = os.path.join(LOG, tag + ".root.log")
    cmd = C.inference_cmd(model_key, seq, seq, ws.ports, prompt, ratios=ratios,
                          pp_type="f32", last_stage_sampling=False)
    root = subprocess.Popen(cmd, env=env, stdout=open(log_path, "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    kill_at = kill_pos
    killed = False
    saw = False
    split_pos = None
    summary = None
    offset = 0
    deadline = time.time() + 2400
    try:
        while time.time() < deadline and root.poll() is None:
            try:
                with open(log_path, errors="ignore") as fh:
                    fh.seek(offset)
                    chunk = fh.read()
                    offset = fh.tell()
            except OSError:
                chunk = ""
            for line in chunk.splitlines():
                h = PPL_HEADER_RE.search(line)
                if h:
                    split_pos = int(h.group(2))
                    kill_at = split_pos + 8
                    print("  split_pos={0} kill_at={1} prompt={2}".format(
                        split_pos, kill_at, h.group(3)), flush=True)
                if not killed and kill_at is not None:
                    mb = MB_RE.search(line)
                    if mb and int(mb.group(1)) >= kill_at:
                        print("  SIGKILL worker1 at token_start={0}".format(mb.group(1)), flush=True)
                        ws.kill_worker(0, signal.SIGKILL)
                        killed = True
                if "[failover] takeover" in line:
                    saw = True
                    print("  TAKEOVER: {0}".format(line.strip()[:180]), flush=True)
                if "[failover] stop" in line:
                    print("  STOP: {0}".format(line.strip()[:180]), flush=True)
                if "[ppl-eval] tokens=" in line:
                    summary = line.strip()
            if summary:
                break
            time.sleep(0.05)
        if summary:
            C.stop_proc(root, grace=10)
        else:
            try:
                root.wait(timeout=40)
            except subprocess.TimeoutExpired:
                C.stop_proc(root, grace=10)
    finally:
        ws.close()
        if root.poll() is None:
            C.stop_proc(root, grace=10)
        C.wait_gpus_idle(240)
    text = ""
    try:
        with open(log_path, errors="ignore") as fh:
            text = fh.read()
    except OSError:
        pass
    nrows = 0
    if os.path.exists(ppl_path):
        with open(ppl_path) as fh:
            nrows = sum(1 for l in fh if l.strip())
    bin_mb = os.path.getsize(bin_path) / 1048576.0 if os.path.exists(bin_path) else 0
    convs = len(re.findall(r"\[kv-takeover-convert\]", text))
    print("  TO result: rc={0} killed={1} takeover={2} converts={3} ppl_rows={4} "
          "logits_mib={5:.1f} summary={6}".format(
              root.returncode, killed, saw, convs, nrows, bin_mb, summary), flush=True)


def main():
    C.ensure_dirs()
    os.makedirs(LOG, exist_ok=True)
    if not C.wait_gpus_idle(180):
        raise SystemExit("GPUs not idle")
    ports = C.PortAllocator(base=31701)
    for model_key in MODELS:
        scan(ports, model_key, "Hi")
    # takeover mechanics on the cheapest model
    takeover_trial(ports, "llama3.2-3b", kill_pos=384, eval_last=64, shadow="q2")


if __name__ == "__main__":
    main()
