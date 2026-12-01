#!/usr/bin/env python3
"""Probe: 8B/14B takeover geometry + timing, and 14B perf shape.

Confirms for the two larger models that
  * the chosen ratios leave a 4-layer middle stage a depth-2 shadow can cover,
  * a SIGKILL at split_pos+8 really produces [failover] takeover,
  * the teacher-forced logits side channel has enough post-takeover positions,
and measures how long a 14B cell takes so the full matrix can be scheduled.
"""

import os
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_dyn_common as C

LOG = os.path.join(C.LOG_DIR, "probe")
PPL_HEADER_RE = re.compile(
    r"\[ppl-eval\] teacher_forced_last=(\d+) split_pos=(\d+) prompt_tokens=(\d+)")
MB_RE = re.compile(r"\[mb-trace\].*token_start=(\d+)")


def takeover(ports, model_key, seq, prompt_tokens, eval_last, shadow="q2"):
    ratios = C.MODELS[model_key]["takeover_ratios"]
    prompt, ptok = C.sized_prompt(model_key, prompt_tokens)
    tag = "PROBE_TO_{0}".format(model_key)
    ppl_path = os.path.join(LOG, tag + ".ppl.jsonl")
    bin_path = os.path.join(LOG, tag + ".logits.bin")
    for p in (ppl_path, bin_path):
        if os.path.exists(p):
            os.remove(p)
    env = C.base_env(token_timing=False, mb_trace=True, kv="f32", shadow=shadow, depth=2)
    env["EDGEVISOR_BUBBLE_SHADOW_KV"] = "1"
    env["EDGEVISOR_TEACHER_FORCE_EVAL_LAST"] = str(eval_last)
    env["EDGEVISOR_EVAL_PPL_FILE"] = ppl_path
    env["EDGEVISOR_EVAL_LOGITS_BIN"] = bin_path
    env["EDGEVISOR_MICROBATCH_RUN_ID"] = "probe"
    env["EDGEVISOR_TCP_KEEPIDLE_S"] = "2"
    env["EDGEVISOR_TCP_KEEPINTVL_S"] = "1"
    env["EDGEVISOR_TCP_KEEPCNT"] = "3"
    env["EDGEVISOR_TCP_USER_TIMEOUT_MS"] = "4000"
    env["EDGEVISOR_SYNC_ENV_VARS"] = "EDGEVISOR_TCP_USER_TIMEOUT_MS"

    t0 = time.time()
    ws = C.WorkerSet(env, ports.take(3), LOG, tag).start()
    t_ready = time.time() - t0
    log_path = os.path.join(LOG, tag + ".root.log")
    cmd = C.inference_cmd(model_key, seq, seq, ws.ports, prompt, ratios=ratios,
                          pp_type="f32", last_stage_sampling=False)
    root = subprocess.Popen(cmd, env=env, stdout=open(log_path, "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    kill_at, killed, saw, stopped = None, False, False, False
    split_pos, summary, first_token_t = None, None, None
    offset, deadline = 0, time.time() + 3000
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
                if first_token_t is None and "[token-e2e]" in line:
                    first_token_t = time.time() - t0
                if not killed and kill_at is not None:
                    mb = MB_RE.search(line)
                    if mb and int(mb.group(1)) >= kill_at:
                        ws.kill_worker(0, signal.SIGKILL)
                        killed = True
                if "[failover] takeover" in line:
                    saw = True
                if "[failover] stop" in line:
                    stopped = True
                    print("   STOP {0}".format(line.strip()[:200]), flush=True)
                if "[ppl-eval] tokens=" in line:
                    summary = line.strip()
            if summary:
                break
            time.sleep(0.05)
        if summary:
            C.stop_proc(root, grace=10)
        else:
            try:
                root.wait(timeout=45)
            except subprocess.TimeoutExpired:
                C.stop_proc(root, grace=10)
    finally:
        ws.close()
        if root.poll() is None:
            C.stop_proc(root, grace=10)
        C.wait_gpus_idle(300)
    text = open(log_path, errors="ignore").read() if os.path.exists(log_path) else ""
    nrows = 0
    if os.path.exists(ppl_path):
        with open(ppl_path) as fh:
            nrows = sum(1 for l in fh if l.strip())
    convs = len(re.findall(r"\[kv-takeover-convert\]", text))
    after = (ptok - 1 - kill_at) if killed and kill_at else 0
    print("[probe] {0} ready={1:.0f}s split={2} kill={3} takeover={4} stop={5} "
          "converts={6} ppl_rows={7} post_scored={8} total={9:.0f}s".format(
              model_key, t_ready, split_pos, kill_at, saw, stopped, convs, nrows, after,
              time.time() - t0), flush=True)
    print("   summary={0}".format(summary), flush=True)
    if C.error_lines(text):
        print("   ERR {0}".format(C.error_lines(text)[:2]), flush=True)


def perf(ports, model_key, arm, seq, prefill, decode):
    prompt, ptok = C.sized_prompt(model_key, prefill)
    tag = "PROBE_P_{0}_{1}".format(model_key, arm)
    env = C.base_env(token_timing=True, mb_trace=True)
    t0 = time.time()
    with C.WorkerSet(env, ports.take(3), LOG, tag) as ws:
        cmd = C.inference_cmd(model_key, seq, prefill + 1 + decode, ws.ports, prompt,
                              pp_type=arm)
        res = C.run_root(cmd, env, os.path.join(LOG, tag + ".root.log"), tag, timeout=3000)
        wlogs = ws.logs()
    C.wait_gpus_idle(300)
    texts = {"root": res.text}
    for i, txt in enumerate(wlogs):
        texts["w{0}".format(i + 1)] = txt
    toks = C.parse_tokens(res.text)
    comm = C.parse_pp_comm(texts)
    wt = next((r["wire_bytes_per_tok"] for r in comm if r["role"] == "worker"), None)
    print("[probe] perf {0} {1} rc={2} wall={3:.0f}s tokens={4} wire/tok={5} "
          "med={6:.2f}ms first={7}ms".format(
              model_key, arm, res.rc, time.time() - t0, len(toks), wt,
              C.median([t["wall_ms"] for t in toks[1:]]) or -1,
              toks[0]["wall_ms"] if toks else -1), flush=True)
    if C.error_lines(res.text):
        print("   ERR {0}".format(C.error_lines(res.text)[:2]), flush=True)


def main():
    C.ensure_dirs()
    os.makedirs(LOG, exist_ok=True)
    if not C.wait_gpus_idle(180):
        raise SystemExit("GPUs not idle")
    ports = C.PortAllocator(base=31701)
    takeover(ports, "qwen3-8b", seq=1024, prompt_tokens=480, eval_last=96)
    takeover(ports, "qwen3-14b", seq=512, prompt_tokens=256, eval_last=64)
    perf(ports, "qwen3-14b", "f32", seq=1024, prefill=256, decode=24)
    perf(ports, "qwen3-14b", "dynamic", seq=1024, prefill=256, decode=24)


if __name__ == "__main__":
    main()
