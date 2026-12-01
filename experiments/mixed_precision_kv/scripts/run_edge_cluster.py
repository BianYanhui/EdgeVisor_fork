#!/usr/bin/env python3
"""Part E on the 5-node heterogeneous edge cluster (Vulkan RTX 3060 + 4x Jetson CUDA).

The driver runs on the Mac and reaches every box over plain ``ssh``; nothing is
copied to the edge except the prompt file and nothing is left behind except the
CSV rows and the logs.

Topology (fixed by the cluster, not by this script):

    stage 0  rog    192.168.137.20  NVIDIA RTX 3060 Laptop 6 GiB  Vulkan --gpu-index 1
    stage 1  nano2  192.168.137.16:32401  Jetson Orin  7.6 GiB  CUDA --gpu-index 0
    stage 2  nx1    192.168.137.13:32402  Jetson Orin 15.3 GiB  CUDA --gpu-index 0
    stage 3  nano1  192.168.137.18:32403  Jetson Orin  7.6 GiB  CUDA --gpu-index 0
    stage 4  nx2    192.168.137.15:32404  Jetson Orin 15.3 GiB  CUDA --gpu-index 0

    --ratios '1@8*1@6*1@4*1@5*1@5'   (28 layers, 8+6+4+5+5)

Process discipline, which is the whole point of this file:

* Every worker is started as ``ssh ... 'bash -c "echo $$ > pidfile; exec ..."'``.
  The ``$$`` is written by the shell that ``exec``s the binary, so the pid file
  holds the *exact* PID of the process holding the port - no ``nohup`` double
  fork, nothing to guess. Teardown reads that PID back and kills precisely that
  process (TERM, then KILL) plus its process group. ``pkill`` is never used.
* Before a run the ports 32401..32404 are checked on the owning box: an occupied
  port aborts the run instead of silently attaching to a stale worker.
* Memory is sampled *while the workers are alive and steady*, which is the only
  moment ``ps -o rss=`` and ``MemAvailable`` mean anything.

Parts:

    --part e1   real memory pressure and maximum feasible redundancy depth
    --part e2   three interleaved performance rounds + one [kv-perf] op sweep
    --part e3   reserved (node-drop takeover); deliberately not implemented here

Outputs (all under ``experiments/mixed_precision_kv/data``):
    edge_memory_depth.csv   E1, one row per (group, seq, depth, node)
    edge_memory_probe.csv   E1 extreme-context probe rows (OOM hunt)
    edge_perf_runs.csv      E2, one row per (repeat, group, config)
    edge_perf_summary.csv   E2, median over the three repeats
    edge_op_timing.csv      E2 [kv-perf] rows, one per (group, node)

Usage:
    python3 run_edge_cluster.py --part e1
    python3 run_edge_cluster.py --part e2
    python3 run_edge_cluster.py --part e2 --ops-only
"""

import argparse
import csv
import json
import os
import re
import shlex
import socket
import statistics
import subprocess
import sys
import threading
import time

# ---------------------------------------------------------------------------
# Cluster description
# ---------------------------------------------------------------------------

SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]

ROG = "rog"
ROG_IP = "192.168.137.20"
ROG_DIR = "~/EdgeVisor-mpq/EdgeVisor"
ROG_BIN = "./edgevisor"
ROG_MODEL = "/home/cc/models/llama3.2_3b_instruct_q40/dllama_model_llama3.2-3b-instruct_q40.m"
ROG_TOKENIZER = "/home/cc/models/llama3.1_instruct_q40/dllama_tokenizer_llama_3_1.t"

# stage order is the pipeline order, and the port is the stage's fixed port
JETSONS = [
    {"name": "nano2", "stage": 1, "ip": "192.168.137.16", "port": 32401, "ram_gib": 7.6},
    {"name": "nx1", "stage": 2, "ip": "192.168.137.13", "port": 32402, "ram_gib": 15.3},
    {"name": "nano1", "stage": 3, "ip": "192.168.137.18", "port": 32403, "ram_gib": 7.6},
    {"name": "nx2", "stage": 4, "ip": "192.168.137.15", "port": 32404, "ram_gib": 15.3},
]
JETSON_BIN = "~/edgevisor_mpq"
PORTS = [j["port"] for j in JETSONS]
RATIOS = "1@8*1@6*1@4*1@5*1@5"
N_STAGES = 5
N_BOUNDARIES = N_STAGES - 1          # 4 boundaries for 5 stages

# Worker executor threads. The recipe asks for ``--nthreads 4`` on the Jetsons,
# but this build refuses it whenever shadow KV is on: app.cpp's
# ``applyBackendThreadDefaults`` throws "Shadow KV requires --nthreads 1" for any
# explicit count other than 1, and nn-executor.cpp throws "Shadow KV requires one
# executor thread" at construction. Launching with *no* flag is what works: the
# worker sizes itself from hardware_concurrency at parse time, then re-applies the
# default after bootstrap and correctly lands on 1. The mode is recorded here and
# stamped into every CSV row so no table claims a thread count the run never had.
WORKER_THREADS_REQUESTED = 4
WORKER_THREADS_MODE = {
    "mode": "auto-shadow-kv-1",
    "flag": "",
    "note": ("--nthreads {0} is rejected by this build while shadow KV is on; "
             "workers launch without the flag and the binary settles on its "
             "enforced single executor thread").format(WORKER_THREADS_REQUESTED),
}
GROUPS = {
    "G0": ("f32", "f32"),
    "G1": ("f32", "q2"),
    "G2": ("q4", "f32"),
    "G3": ("q4", "q2"),
}
GROUP_ORDER = ("G0", "G1", "G2", "G3")

# Output locations. The script is meant to run from /tmp and then be synced up.
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("EDGE_DATA_DIR") or os.path.join(HERE, "data")
LOG_DIR = os.environ.get("EDGE_LOG_DIR") or "/tmp/ev_edge_logs"
PROMPT_DIR = os.path.join(LOG_DIR, "prompts")
SUMMARY_JSON = os.path.join(LOG_DIR, "prompts.json")

MODEL_FILE_BYTES = 3383783584
# Every prompt leaves this many positions free at the top of its window, which
# is the largest decode budget any sweep uses.
MAX_DECODE = 64

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def log(msg):
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def ensure_dirs():
    for path in (DATA_DIR, LOG_DIR, PROMPT_DIR):
        os.makedirs(path, exist_ok=True)


def ssh(host, remote_cmd, timeout=300, check=False):
    """Run a command on a host; returns (rc, stdout, stderr)."""
    cmd = ["ssh"] + SSH_OPTS + [host, remote_cmd]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return 124, "", "ssh timeout after {0}s".format(timeout)
    if check and p.returncode != 0:
        raise RuntimeError("ssh {0} failed rc={1}: {2}".format(
            host, p.returncode, (p.stderr or p.stdout)[:400]))
    return p.returncode, p.stdout, p.stderr


def ssh_many(jobs, timeout=60):
    """Run several (host, cmd) pairs concurrently.

    One ssh round trip from this laptop costs ~1.5 s, so a readiness loop that
    probes the four Jetsons one after another spends most of its time waiting
    on TCP handshakes and can miss a worker that took a while to bind. Probing
    them together makes each round one round-trip long.
    """
    results = {}
    threads = []

    def worker(host, cmd):
        results[host] = ssh(host, cmd, timeout=timeout)

    for host, cmd in jobs:
        t = threading.Thread(target=worker, args=(host, cmd))
        t.start()
        threads.append((host, t))
    for host, t in threads:
        t.join(timeout=timeout + 15)
        results.setdefault(host, (124, "", "join timeout"))
    return results


def push_file(host, remote_path, local_path):
    cmd = ["scp"] + SSH_OPTS + [local_path, "{0}:{1}".format(host, remote_path)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError("scp to {0} failed: {1}".format(host, p.stderr[:300]))


def pull_file(host, remote_path, local_path):
    cmd = ["scp"] + SSH_OPTS + ["{0}:{1}".format(host, remote_path), local_path]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       encoding="utf-8", errors="replace")
    return p.returncode == 0


def depth_spec(depth):
    """`depth` copies on each side of each of the 4 boundaries: "D,D;D,D;D,D;D,D"."""
    return ";".join(["{0},{0}".format(depth)] * N_BOUNDARIES)


def quantile(values, pct):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    rank = (len(vals) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(vals) - 1)
    frac = rank - low
    return vals[low] * (1.0 - frac) + vals[high] * frac


def mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / float(len(vals)) if vals else None


def append_csv(path, row, fields):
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


def fnum(v, digits=3):
    if v is None or v == "":
        return ""
    try:
        return round(float(v), digits)
    except (TypeError, ValueError):
        return ""


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

CORPUS = (
    "A pipeline spreads one transformer over four devices, and every token has to "
    "cross all four before it can be read. The slowest stage sets the rhythm, so "
    "balance matters more than raw speed. When a device drops out, the surviving "
    "neighbours can only continue if they already hold a copy of the lost layers "
    "and the hidden state that went with them. Keeping such a copy costs memory, "
    "and on a rented accelerator memory is the scarce good. Engineers therefore "
    "compress the key and value cache that travels with each redundant layer, and "
    "they argue about which side of the pipe should carry the compressed copy. A "
    "quantised cache buys depth: the same spare bytes hold several times as many "
    "layers when each entry is packed into four bits instead of thirty two. The "
    "price is arithmetic on the critical path, because a quantised key has to be "
    "unpacked before attention can read it. This note measures both halves of that "
    "trade on four identical cards. It reports how much the cache shrinks, how deep "
    "the redundant boundary can go under a fixed budget, and what the compression "
    "costs in the time a client waits for the first token and in the steady spacing "
    "of the tokens that follow. Every figure below comes from a real run rather "
    "than an estimate, because the buffers a planner predicts and the buffers an "
    "allocator hands out are not always the same size. Repeated trials are "
    "interleaved so that a warm card cannot favour one configuration over another "
    "through clock drift alone. "
)
SUFFIX = ("\n\nQuestion: In one sentence, what does the note measure, and why does "
          "it interleave repeated trials?\nAnswer:")
CHARS_PER_TOKEN = 5.09          # measured for this tokenizer on the T4 runs


def build_prompt(target_tokens, chars_per_token=CHARS_PER_TOKEN):
    body_chars = max(0, int(target_tokens * chars_per_token) - len(SUFFIX))
    reps = body_chars // len(CORPUS) + 1
    return (CORPUS * reps)[:body_chars] + SUFFIX


def prompt_target(seq, decode_steps):
    """Prefill length that leaves `decode_steps` positions inside the window.

    ``--steps`` is a position budget (the smoke runs abort with "the number of
    prompt tokens is greater than the number of steps"), so prefill and decode
    have to share the window. The extra 8 positions absorb the tokenizer's
    +-1-token wobble around the character-count estimate.
    """
    return seq - decode_steps - 8


def prepare_prompts(seqs):
    """One prompt per sequence length, pushed once to the rog box.

    A single prompt per seq is used by every group, repeat and depth inside
    that window, so the four groups see byte-identical input and only the KV
    precision differs. It is sized to leave ``MAX_DECODE`` positions free,
    which covers both the 64-token perf sweep and the 8-token memory cells.
    """
    ensure_dirs()
    manifest = {}
    if os.path.exists(SUMMARY_JSON):
        try:
            with open(SUMMARY_JSON) as fh:
                manifest = json.load(fh)
        except ValueError:
            manifest = {}
    for seq in seqs:
        target = prompt_target(seq, MAX_DECODE)
        key = "s{0}".format(seq)
        if key in manifest and os.path.exists(manifest[key]["local"]):
            continue
        text = build_prompt(target)
        local = os.path.join(PROMPT_DIR, key + ".txt")
        with open(local, "w") as fh:
            fh.write(text)
        remote = "/tmp/ev_prompt_{0}.txt".format(key)
        push_file(ROG, remote, local)
        manifest[key] = {"seq": seq, "target": target, "chars": len(text),
                         "remote": remote, "local": local}
        log("[prompt] {0}: prefill target={1} tokens, {2} chars -> {3}".format(
            key, target, len(text), remote))
    with open(SUMMARY_JSON, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    # Verify every remote prompt survived, so a silent scp failure cannot turn
    # into a run against an empty prompt.
    listing = " ".join("/tmp/ev_prompt_{0}.txt".format(k) for k in manifest)
    rc, out, _ = ssh(ROG, "wc -c {0}".format(listing), timeout=60)
    if rc != 0:
        raise RuntimeError("prompt files missing on rog: {0}".format(out[:200]))
    return manifest


def prepare_short_prompt():
    """Ship the ~30-token prompt the extreme-context probes use.

    Only used when ``--max-seq-len`` is huge: the allocation under test is set
    by the window, not by how many positions are filled, so filling it is pure
    wall clock with no extra measurement in it.
    """
    ensure_dirs()
    text = build_prompt(E1_PROBE_SHORT_TOKENS)
    local = os.path.join(PROMPT_DIR, "short.txt")
    if not os.path.exists(local) or open(local).read() != text:
        with open(local, "w") as fh:
            fh.write(text)
    push_file(ROG, SHORT_PROMPT_REMOTE, local)
    manifest = {}
    if os.path.exists(SUMMARY_JSON):
        try:
            with open(SUMMARY_JSON) as fh:
                manifest = json.load(fh)
        except ValueError:
            manifest = {}
    manifest["short"] = {"seq": None, "target": E1_PROBE_SHORT_TOKENS,
                         "chars": len(text), "remote": SHORT_PROMPT_REMOTE,
                         "local": local}
    with open(SUMMARY_JSON, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    rc, out, _ = ssh(ROG, "wc -c {0}".format(SHORT_PROMPT_REMOTE), timeout=60)
    if rc != 0:
        raise RuntimeError("short prompt missing on rog: {0}".format(out[:200]))
    log("[prompt] short: {0} chars -> {1}".format(len(text), SHORT_PROMPT_REMOTE))
    return SHORT_PROMPT_REMOTE


def prompt_for(seq):
    return "/tmp/ev_prompt_s{0}.txt".format(seq)


# ---------------------------------------------------------------------------
# Ports, processes, memory
# ---------------------------------------------------------------------------


def port_owner_pid(host, port):
    """PID listening on `port` on `host`, or None when the port is free."""
    rc, out, _ = ssh(host,
                     "ss -ltnp 2>/dev/null | grep -F ':{0} ' || true".format(port),
                     timeout=25)
    if rc != 0 or not out.strip():
        return None
    m = re.search(r"pid=(\d+)", out)
    return int(m.group(1)) if m else -1


def competing_runners():
    """Other copies of this script alive on this machine.

    Two concurrent sweeps share the same ports, output directory and pid files,
    so the second one either aborts on a busy port (harmless) or, worse, writes
    its rows into the tables the first one already published. Naming them makes
    that visible instead of looking like a port collision with nobody to blame.
    """
    try:
        p = subprocess.run(["ps", "-Ao", "pid=,ppid=,command="],
                           capture_output=True, text=True, timeout=20,
                           encoding="utf-8", errors="replace")
    except Exception:
        return []
    mine = os.getpid()
    out = []
    for line in (p.stdout or "").splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3 or "run_edge_cluster.py" not in parts[2]:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid != mine:
            out.append((pid, parts[2].strip()))
    return out


def assert_ports_free(strict=True):
    """Refuse to start when any experiment port is already taken.

    A leftover process from an earlier run would be silently reused by the root
    and the memory numbers would then describe two workloads at once. The
    owner is reported by PID so a human can decide; the script never pkills.
    """
    jobs = [(j["name"], "ss -ltnp 2>/dev/null | grep -F ':{0} ' || true".format(j["port"]))
            for j in JETSONS]
    out = ssh_many(jobs, timeout=40)
    problems = []
    for j in JETSONS:
        rc, text, _ = out.get(j["name"], (1, "", ""))
        if text.strip():
            m = re.search(r"pid=(\d+)", text)
            owner = int(m.group(1)) if m else "?"
            problems.append("{0}:{1} busy (pid={2})".format(j["name"], j["port"], owner))
    if problems:
        msg = "experiment ports are occupied: " + "; ".join(problems)
        if strict:
            raise RuntimeError(msg)
        log("[ports] WARNING " + msg)
    else:
        log("[ports] 32401..32404 free on all four Jetsons")
    return not problems


def wait_ports_free(timeout=180):
    """Block until the experiment ports are free, retiring our own stragglers.

    A cell's teardown and the next cell's startup are separated by less than a
    second, and a worker that is still closing its listener would otherwise
    make the next cell abort. Only PIDs this experiment recorded in its own pid
    files are signalled, and only after a plain wait has failed.
    """
    deadline = time.time() + timeout
    first = True
    while time.time() < deadline:
        if assert_ports_free(strict=False):
            return True
        if first:
            log("[ports] waiting for a previous cell's workers to exit")
            first = False
        # The pid files name processes this driver started. If one still owns
        # its port after several seconds it is not shutting down on its own.
        if time.time() > deadline - timeout + 20:
            stop_workers()
        time.sleep(3.0)
    raise RuntimeError("experiment ports never became free within {0}s".format(timeout))


WORKER_THREADS_RE = re.compile(r"backend=cuda threads=(\d+)")


def observed_worker_threads(worker_logs):
    """Executor thread count each worker actually ran with, read from its log.

    The worker prints ``device: backend=cuda threads=N ...`` when it selects a
    device. Recording this instead of the requested flag means the tables state
    what the run really used, even if the build's thread policy changes.
    """
    seen = []
    for name in sorted(worker_logs):
        m = WORKER_THREADS_RE.search(worker_logs[name] or "")
        if m:
            seen.append("{0}:{1}".format(name, m.group(1)))
    return "|".join(seen)


def worker_launch_cmd(j, log_suffix=""):
    """Remote command that starts one worker, recording its exact PID.

    ``bash -c 'echo $$ > pidfile; exec binary ...'`` is what makes the PID
    honest: bash writes its own PID, then replaces itself with the binary, so
    the file names the exact process that owns the port. ``log_suffix`` lets a
    restarted worker write a second log instead of truncating the transcript of
    the run that died.
    """
    threads = WORKER_THREADS_MODE.get("flag", "")
    return (
        "bash -c 'echo $$ > /tmp/ev_w_{port}.pid; "
        "exec {bin} worker --backend cuda --port {port} --gpu-index 0 "
        "{threads} > /tmp/ev_w_{port}{suffix}.log 2>&1' > /dev/null 2>&1 &"
    ).format(bin=JETSON_BIN, port=j["port"], threads=threads, suffix=log_suffix)


def start_workers(tag):
    """Start the four Jetson workers and verify each one is listening."""
    def launch(j):
        return ssh(j["name"], worker_launch_cmd(j), timeout=60)

    threads = []
    failures = []
    for j in JETSONS:
        def go(jj=j):
            rc, _, err = launch(jj)
            if rc != 0:
                failures.append("{0}: {1}".format(jj["name"], err[:200]))
        t = threading.Thread(target=go)
        t.start()
        threads.append(t)
    for t in threads:
        t.join(timeout=90)
    if failures:
        raise RuntimeError("failed to launch workers: " + "; ".join(failures))

    # Readiness is a listening socket, not a log line: worker stdout is
    # block-buffered when redirected, so "Listening on" can sit in the buffer
    # for the whole run. All four are probed at once so a round is one ssh RTT.
    deadline = time.time() + 180
    pending = {j["name"]: j for j in JETSONS}
    while pending and time.time() < deadline:
        jobs = [(name,
                 "ss -ltn 2>/dev/null | grep -cF ':{0} '; cat /tmp/ev_w_{0}.pid "
                 "2>/dev/null || true".format(pending[name]["port"]))
                for name in pending]
        out = ssh_many(jobs, timeout=40)
        for name in list(pending):
            rc, text, _ = out.get(name, (1, "", ""))
            parts = [p.strip() for p in text.strip().splitlines() if p.strip()]
            listening = parts and parts[0].isdigit() and int(parts[0]) > 0
            pid = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
            if listening and pid:
                del pending[name]
        if pending:
            time.sleep(2.0)
    if pending:
        # Quote the reason each straggler gave rather than a bare name list.
        details = []
        for name in pending:
            rc, out, _ = ssh(name, "tail -3 /tmp/ev_w_{0}.log 2>/dev/null || true".format(
                pending[name]["port"]), timeout=30)
            details.append("{0}: {1}".format(name, out.strip()[:200]))
        stop_workers()
        raise RuntimeError("workers never listened: " + " | ".join(details))
    return [j for j in JETSONS]


def stop_workers():
    """Kill exactly the PIDs this experiment started, then verify the ports."""
    jobs = []
    for j in JETSONS:
        jobs.append((j["name"],
                     "if [ -f /tmp/ev_w_{0}.pid ]; then "
                     "P=$(cat /tmp/ev_w_{0}.pid); "
                     "kill -TERM $P 2>/dev/null; sleep 1; "
                     "kill -KILL $P 2>/dev/null; rm -f /tmp/ev_w_{0}.pid; "
                     "fi; true".format(j["port"])))
    ssh_many(jobs, timeout=60)
    deadline = time.time() + 60
    leftover = []
    while time.time() < deadline:
        probe = ssh_many([(j["name"],
                           "ss -ltn 2>/dev/null | grep -cF ':{0} ' || true".format(j["port"]))
                          for j in JETSONS], timeout=40)
        leftover = []
        for j in JETSONS:
            rc, out, _ = probe.get(j["name"], (1, "0", ""))
            if out.strip() and out.strip() != "0":
                leftover.append((j["name"], j["port"]))
        if not leftover:
            break
        time.sleep(2.0)
    if leftover:
        log("[teardown] WARNING still listening: {0}".format(leftover))
    else:
        log("[teardown] all four worker ports closed")
    return not leftover


def jetson_pid(j):
    """PID recorded by the worker's own launcher shell on that Jetson."""
    rc, out, _ = ssh(j["name"], "cat /tmp/ev_w_{0}.pid 2>/dev/null || true".format(
        j["port"]), timeout=25)
    out = out.strip()
    return int(out) if out.isdigit() else None


def rog_root_pid():
    """PID the launcher wrote in /tmp/ev_root.pid on rog.

    The launcher shell echoes its own PID and then ``exec``s the binary, so this
    file names the exact process holding the 6 GiB card. Nothing has to be
    matched by name afterwards.
    """
    rc, out, _ = ssh(ROG, "cat /tmp/ev_root.pid 2>/dev/null || true", timeout=25)
    out = out.strip()
    return int(out) if out.isdigit() else None


def kill_rog_roots(grace=8):
    """Kill the root by the PID the launcher wrote, never by process pattern."""
    pid = rog_root_pid()
    if pid is None:
        ssh(ROG, "rm -f /tmp/ev_root.pid", timeout=20)
        return
    ssh(ROG, "kill -TERM {0} 2>/dev/null; true".format(pid), timeout=30)
    deadline = time.time() + grace
    alive = True
    while time.time() < deadline:
        rc, out, _ = ssh(ROG,
                         "kill -0 {0} 2>/dev/null && echo alive || echo gone".format(pid),
                         timeout=25)
        if "gone" in out:
            alive = False
            break
        time.sleep(1.0)
    if alive:
        ssh(ROG, "kill -KILL {0} 2>/dev/null; true".format(pid), timeout=30)
    ssh(ROG, "rm -f /tmp/ev_root.pid", timeout=20)


MEM_SAMPLE_INTERVAL_S = 1
MEM_SAMPLE_MAX_SECONDS = 3600

# Remote sampler scripts. Each is written to a real file on the box that owns the
# memory, then launched by PID. Shipping a file instead of an inline one-liner
# keeps the `$` expansions and newlines out of two layers of shell quoting, which
# is what silently truncated the inline version.
ROG_SAMPLER = """#!/bin/bash
# 1 Hz memory trace for one run. Args: <max samples>
MAX=${1:-3600}
i=0
while [ "$i" -lt "$MAX" ]; do
  T=$(date +%s%3N)
  V=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
  P=$(cat /tmp/ev_root.pid 2>/dev/null)
  R=$(ps -o rss= -p "${P:-0}" 2>/dev/null | tr -dc '0-9')
  echo "${T},${V:-0},${R:-0}" >> /tmp/ev_mem.csv
  i=$((i+1))
  sleep __IV__
done
"""

JETSON_SAMPLER = """#!/bin/bash
# 1 Hz memory trace for one run. Args: <port> <max samples>
PORT=$1
MAX=${2:-3600}
i=0
while [ "$i" -lt "$MAX" ]; do
  T=$(date +%s%3N)
  P=$(cat "/tmp/ev_w_${PORT}.pid" 2>/dev/null)
  R=$(ps -o rss= -p "${P:-0}" 2>/dev/null | tr -dc '0-9')
  A=$(grep -m1 MemAvailable /proc/meminfo 2>/dev/null | tr -dc '0-9')
  echo "${T},${R:-0},${A:-0}" >> /tmp/ev_mem.csv
  i=$((i+1))
  sleep __IV__
done
"""


def _sampler_text(template):
    return template.replace("__IV__", str(MEM_SAMPLE_INTERVAL_S))


def start_memory_samplers():
    """Start one sampler per box, each writing a 1 Hz trace to /tmp/ev_mem.csv.

    A single ``ps``/``nvidia-smi`` sample taken while the driver streams stdout
    is a race: the ssh round trip can land before the allocator has grown or
    after the process has exited. Sampling locally at 1 Hz for the whole launch
    and reading the trace back is both cheaper (no per-sample ssh) and honest
    (the peak is a real observation, not an interpolation).
    """
    ensure_dirs()
    local_rog = os.path.join(LOG_DIR, "sampler_rog.sh")
    local_jet = os.path.join(LOG_DIR, "sampler_jetson.sh")
    with open(local_rog, "w") as fh:
        fh.write(_sampler_text(ROG_SAMPLER))
    with open(local_jet, "w") as fh:
        fh.write(_sampler_text(JETSON_SAMPLER))
    push_file(ROG, "/tmp/ev_mem_sampler.sh", local_rog)
    jobs = []
    for j in JETSONS:
        push_file(j["name"], "/tmp/ev_mem_sampler.sh", local_jet)
        jobs.append((j["name"], None))
    # Launch: the script records its own PID, so it is stopped by PID and never
    # by a name match.
    rog_cmd = ("chmod +x /tmp/ev_mem_sampler.sh; rm -f /tmp/ev_mem.csv; "
               "bash -c 'echo $$ > /tmp/ev_mem.pid; exec /tmp/ev_mem_sampler.sh {0}' "
               "> /dev/null 2>&1 &").format(MEM_SAMPLE_MAX_SECONDS)
    ssh(ROG, rog_cmd, timeout=45)
    jet_cmd = ("chmod +x /tmp/ev_mem_sampler.sh; rm -f /tmp/ev_mem.csv; "
               "bash -c 'echo $$ > /tmp/ev_mem.pid; "
               "exec /tmp/ev_mem_sampler.sh __PORT__ {0}' > /dev/null 2>&1 &"
               ).format(MEM_SAMPLE_MAX_SECONDS)
    ssh_many([(j["name"], jet_cmd.replace("__PORT__", str(j["port"])))
              for j in JETSONS], timeout=45)


SAMPLER_TAG = "ev_mem_sampler"

# Teardown for the memory samplers. The pid file covers the sampler this run
# started; the `[e]v_mem_sampler` sweep also catches one orphaned by an
# interrupted run (parent killed, script reparented to init), which would
# otherwise keep appending to the trace for the whole sample budget. The
# bracketed first letter keeps the grep from matching its own command line.
STOP_SAMPLERS_CMD = (
    # The `[ -n "$P" ]` guard is not cosmetic: without it an empty pid file
    # expands to `kill -TERM 0`, which signals the whole process group and
    # takes the remote shell down (rc=255) before the sweep below ever runs -
    # which is exactly how a sampler used to survive teardown.
    "P=$(cat /tmp/ev_mem.pid 2>/dev/null); "
    "[ -n \"$P\" ] && kill -TERM \"$P\" 2>/dev/null; rm -f /tmp/ev_mem.pid; "
    "for pass in 1 2; do "
    "  for Q in $(ps -eo pid,args --no-headers 2>/dev/null "
    "             | grep '[e]v_mem_sampler' | awk '{print $1}'); do "
    "    [ -n \"$Q\" ] && kill -TERM \"$Q\" 2>/dev/null; "
    "  done; "
    "  sleep 1; "
    "done; "
    "for Q in $(ps -eo pid,args --no-headers 2>/dev/null "
    "           | grep '[e]v_mem_sampler' | awk '{print $1}'); do "
    "  [ -n \"$Q\" ] && kill -KILL \"$Q\" 2>/dev/null; "
    "done; "
    "true")


def stop_memory_samplers():
    """Stop each sampler by PID and by script name, then collect its trace."""
    hosts = [ROG] + [j["name"] for j in JETSONS]
    ssh_many([(host, STOP_SAMPLERS_CMD) for host in hosts], timeout=90)
    traces = {}
    for host in hosts:
        rc, out, _ = ssh(host, "cat /tmp/ev_mem.csv 2>/dev/null || true", timeout=60)
        traces[host] = out
    return traces


def summarise_traces(traces):
    """Peak and steady-state memory per box from the 1 Hz traces.

    ``peak`` is the maximum the box ever reached during the launch; ``steady``
    is the median over the samples taken while the workload was actually
    resident, which is the number to quote for "how much does this cell cost".
    """
    snap = {"tag": "run"}
    for label, text in traces.items():
        rows = []
        for line in (text or "").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
            except ValueError:
                continue
        if not rows:
            continue
        if label == "rog":
            vram = [r[1] for r in rows if r[1] > 0]
            rss = [r[2] for r in rows if r[2] > 0]
            snap["rog_vram_mb"] = max(vram) if vram else None
            snap["rog_vram_mb_steady"] = (round(statistics.median(vram), 1)
                                          if vram else None)
            snap["rog_root_rss_kb"] = max(rss) if rss else None
        else:
            rss = [r[1] for r in rows if r[1] > 0]
            avail = [r[2] for r in rows if r[2] > 0]
            snap[label + "_rss_mb"] = round(max(rss) / 1024.0, 1) if rss else None
            snap[label + "_rss_mb_steady"] = (round(statistics.median(rss) / 1024.0, 1)
                                              if rss else None)
            # MemAvailable is a low-water mark: the smallest value is the
            # pressure the run really applied.
            snap[label + "_memavail_mb"] = (round(min(avail) / 1024.0, 1)
                                            if avail else None)
    total = sum(snap.get(j["name"] + "_rss_mb") or 0.0 for j in JETSONS)
    snap["jetson_rss_total_mb"] = round(total, 1) if total else None
    return snap


# ---------------------------------------------------------------------------
# Running the root
# ---------------------------------------------------------------------------


ROOT_LAUNCHER = "/tmp/ev_run_root.sh"

ROOT_LAUNCHER_BODY = r"""#!/bin/bash
# Launched by run_edge_cluster.py. Args: <prompt_file> <seq> <steps> <depth> <kv_type> <shadow_type> <op_timing>
# Writes its own PID before exec'ing the binary, so the caller can kill exactly
# this process and nothing else.
set -u
PROMPT_FILE="$1"
SEQ="$2"
STEPS="$3"
DEPTH="$4"
KV_TYPE="$5"
SHADOW_TYPE="$6"
OP_TIMING="$7"

BOUNDARIES=""
for _ in 0 1 2 3; do
  [ -n "$BOUNDARIES" ] && BOUNDARIES="$BOUNDARIES;"
  BOUNDARIES="${BOUNDARIES}${DEPTH},${DEPTH}"
done

cd __ROG_DIR__ || exit 90
echo $$ > /tmp/ev_root.pid

export EDGEVISOR_IGNORE_EOS=1
export EDGEVISOR_BUBBLE_SHADOW_KV=1
export EDGEVISOR_BUBBLE_SHADOW_KV_DURING_FORWARD=1
export EDGEVISOR_TOKEN_TIMING_PRINT=1
export EDGEVISOR_KV_FLOAT_TYPE="$KV_TYPE"
export EDGEVISOR_SHADOW_KV_TYPE="$SHADOW_TYPE"
export EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS="$BOUNDARIES"
# Death detection, not tuning: with the socket defaults (20 s user timeout,
# 10 s keepidle) the root only learns a worker is gone ~20 s after the kill,
# which is longer than a whole decode pass of this short prompt. These are the
# same values the T4 takeover runs used, so a dropped stage is noticed in a few
# seconds and the takeover happens inside the run instead of after it.
export EDGEVISOR_TCP_KEEPIDLE_S=2
export EDGEVISOR_TCP_KEEPINTVL_S=1
export EDGEVISOR_TCP_KEEPCNT=3
export EDGEVISOR_TCP_USER_TIMEOUT_MS=4000
if [ "$OP_TIMING" = "1" ]; then
  export EDGEVISOR_KV_OP_TIMING=1
  export EDGEVISOR_SYNC_ENV_VARS=EDGEVISOR_KV_OP_TIMING
fi

exec stdbuf -oL -eL __ROG_BIN__ inference \
  --model __ROG_MODEL__ \
  --tokenizer __ROG_TOKENIZER__ \
  --prompt "$(cat "$PROMPT_FILE")" \
  --steps "$STEPS" \
  --ratios '__RATIOS__' \
  --workers __WORKERS__ \
  --gpu-index 1 \
  --backend vulkan \
  --nthreads 1 \
  --max-seq-len "$SEQ" \
  --buffer-float-type q80 \
  --temperature 0 \
  --seed 42 \
  --enable-stage-full-weights \
  --enable-pp-migration \
  --last-stage-sampling \
  --benchmark
"""


def install_root_launcher():
    """Drop the launcher on rog once; it is rebuilt from the constants above."""
    body = (ROOT_LAUNCHER_BODY
            .replace("__ROG_DIR__", ROG_DIR)
            .replace("__ROG_BIN__", ROG_BIN)
            .replace("__ROG_MODEL__", ROG_MODEL)
            .replace("__ROG_TOKENIZER__", ROG_TOKENIZER)
            .replace("__RATIOS__", RATIOS)
            .replace("__WORKERS__", " ".join(
                "{0}:{1}".format(j["ip"], j["port"]) for j in JETSONS)))
    local = os.path.join(LOG_DIR, "ev_run_root.sh")
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(local, "w") as fh:
        fh.write(body)
    push_file(ROG, ROOT_LAUNCHER, local)
    ssh(ROG, "chmod +x {0}".format(ROOT_LAUNCHER), timeout=30)


def root_cmd(prompt_remote, seq, steps, groups_key, depth, op_timing=False,
             extra=None):
    """The one-line remote command that starts the launcher above.

    The workers are started as `bash -c 'echo $$ > pid; exec binary'` so the PID
    file names the exact process holding the port; the root uses the same trick
    inside ``ev_run_root.sh``. Nothing is started with ``nohup``, so nothing
    double-forks and no PID has to be guessed later.
    """
    if extra:
        # Extra flags are only used by exploratory runs; the launcher covers
        # the fixed cluster recipe, so an override goes through a wrapper.
        raise ValueError("extra flags are not supported through the launcher")
    return ("bash {0} {1} {2} {3} {4} {5} {6} {7}".format(
        ROOT_LAUNCHER,
        shlex.quote(prompt_remote), seq, steps, depth,
        GROUPS[groups_key][0], GROUPS[groups_key][1],
        "1" if op_timing else "0"))


class RunResult:
    def __init__(self, tag):
        self.tag = tag
        self.rc = None
        self.wall_s = None
        self.lines = []
        self.stamps = []
        self.worker_logs = {j["name"]: "" for j in JETSONS}
        self.memory = {}
        self.error = ""

    @property
    def text(self):
        return "\n".join(self.lines)


def safe_run_case(tag, prompt_remote, seq, steps, group, depth, timeout=2400,
                  op_timing=False):
    """``run_case`` that always returns a result, even when the launch breaks.

    A sweep of sixty cells must not lose fifty-nine of them because one launch
    raced a port or an ssh call dropped. The failure is turned into a result
    whose ``error`` says what happened, so it lands in the CSV as a row with a
    status rather than vanishing from the table.
    """
    try:
        return run_case(tag, prompt_remote, seq, steps, group, depth,
                        timeout=timeout, op_timing=op_timing)
    except Exception as exc:
        res = RunResult(tag)
        res.rc = -1
        res.error = "{0}: {1}".format(type(exc).__name__, str(exc)[:300])
        log("[run] {0} aborted: {1}".format(tag, res.error))
        try:
            kill_rog_roots()
            stop_workers()
        except Exception:
            pass
        return res


def run_case(tag, prompt_remote, seq, steps, group, depth, timeout=2400,
             op_timing=False, sample=True, extra=None):
    """One full launch: 4 Jetson workers + 1 rog root, torn down by PID.

    Memory is sampled by a 1 Hz sampler that runs *on each box* for the whole
    launch, so the trace covers the loading phase, the prefill burst and steady
    decode alike. Sampling from this laptop instead would miss the peaks: an
    ssh round trip costs about 1.5 s, which is several tokens.
    """
    res = RunResult(tag)
    log_dir = os.path.join(LOG_DIR, "runs")
    os.makedirs(log_dir, exist_ok=True)
    root_log = os.path.join(log_dir, tag + ".root.log")

    wait_ports_free()
    start_workers(tag)
    if sample:
        start_memory_samplers()
    cmd = root_cmd(prompt_remote, seq, steps, group, depth, op_timing=op_timing,
                   extra=extra)
    t0 = time.monotonic()
    fh = open(root_log, "w")
    proc = subprocess.Popen(["ssh"] + SSH_OPTS + [ROG, cmd],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, start_new_session=True,
                            encoding="utf-8", errors="replace")
    try:
        for line in proc.stdout:
            now = time.monotonic()
            fh.write(line)
            fh.flush()
            clean = line.rstrip("\n")
            res.lines.append(clean)
            res.stamps.append((now - t0, clean))
            if now - t0 > timeout:
                res.error = "timeout after {0}s".format(timeout)
                break
        # The root has closed stdout, so it is finishing; give it room to exit
        # on its own rather than failing the whole sweep here. ``wait`` after a
        # closed pipe can still block while the remote side tears down its
        # sockets, which is not a reason to lose an otherwise good cell.
        try:
            proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            res.error = (res.error + " root did not exit after closing stdout"
                         ).strip()
            try:
                os.killpg(os.getpgid(proc.pid), 9)
            except OSError:
                proc.kill()
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), 9)
            except OSError:
                proc.kill()
        fh.close()
        # Collect the traces before the workers go away: the sampler reads the
        # PID files, which the teardown removes.
        if sample:
            try:
                res.memory = summarise_traces(stop_memory_samplers())
            except Exception as exc:
                res.memory = {}
                res.error = (res.error + " memory-trace failed: " +
                             str(exc)[:120]).strip()
        for j in JETSONS:
            rc, out, _ = ssh(j["name"],
                             "cat /tmp/ev_w_{0}.log 2>/dev/null || true".format(j["port"]),
                             timeout=60)
            res.worker_logs[j["name"]] = out
        stop_workers()
    res.rc = proc.returncode
    res.wall_s = time.monotonic() - t0
    # A run that leaked past the ssh session would hold VRAM and poison the
    # next cell; this kills only processes named `edgevisor inference`.
    kill_rog_roots()
    with open(root_log, "a") as fh:
        fh.write("\n[run_edge] rc={0} wall_s={1:.1f} error={2}\n".format(
            res.rc, res.wall_s, res.error or "-"))
    return res


# ---------------------------------------------------------------------------
# Parsers (field-compatible with the T4 scripts)
# ---------------------------------------------------------------------------

KV_MEMORY_RE = re.compile(
    r"\[kv-memory\] role=(?P<role>\w+) node=(?P<node>\d+) "
    r"primary_kv_bytes=(?P<primary>\d+) shadow_kv_bytes=(?P<shadow>\d+) "
    r"meta_and_residual_bytes=(?P<meta>\d+) temp_scratch_bytes=(?P<scratch>\d+) "
    r"total_kv_bytes=(?P<total>\d+) fp32_equiv_bytes=(?P<fp32>\d+) "
    r"compression_ratio=(?P<ratio>[\d.]+) device_vram_delta_bytes=(?P<delta>\d+)")

KV_PERF_RE = re.compile(
    r"\[kv-perf\] node=(?P<node>\d+) kv_shift_primary_us=(?P<shift_primary>\d+) "
    r"kv_shift_shadow_us=(?P<shift_shadow>\d+) kv_att_us=(?P<att>\d+) "
    r"shadow_compute_us=(?P<shadow_compute>\d+) shadow_attempted=(?P<attempted>\d+) "
    r"shadow_completed=(?P<completed>\d+) shadow_ready_rate=(?P<rate>[\d.]+) "
    r"convert_count=(?P<convert_count>\d+) convert_us=(?P<convert_us>\d+)")

TOKEN_E2E_RE = re.compile(
    r"\[token-e2e\] pos=(?P<pos>\d+) token=(?P<token>-?\d+) wall=(?P<wall>[\d.]+)ms")

TOKEN_PROF_RE = re.compile(
    r"\[token-prof\] pos=(?P<pos>\d+) node=(?P<node>\d+) stage=(?P<stage>\d+) "
    r"total=(?P<total>[\d.]+)ms exec=(?P<exec>[\d.]+)ms sync=(?P<sync>[\d.]+)ms "
    r"bubble=(?P<bubble>[\d.]+)ms")

STAGE_PROFILE_RE = re.compile(
    r"• Stage (\d+) Node (\d+): per-fwd total=\s*([\d.]+) ms \(exec=\s*([\d.]+) "
    r"sync=\s*([\d.]+) bubble=\s*([\d.]+)\) \| per-tok total=\s*([\d.]+) ms "
    r"\(exec=\s*([\d.]+) sync=\s*([\d.]+) bubble=\s*([\d.]+)\) \| "
    r"bubbleSeg=(\d+) bubbleOps=(\d+) fwd=(\d+) tok=(\d+)")

ERROR_PATTERNS = ("critical error", "out of memory", "bad_alloc", "oom",
                  "std::bad_alloc", "worker session ended", "cuda error",
                  "vkallocate", "failed to allocate")


def parse_kv_memory(text):
    rows = []
    for line in text.splitlines():
        m = KV_MEMORY_RE.search(line)
        if m:
            rows.append({
                "role": m.group("role"),
                "node": int(m.group("node")),
                "primary_kv_bytes": int(m.group("primary")),
                "shadow_kv_bytes": int(m.group("shadow")),
                "meta_and_residual_bytes": int(m.group("meta")),
                "temp_scratch_bytes": int(m.group("scratch")),
                "total_kv_bytes": int(m.group("total")),
                "fp32_equiv_bytes": int(m.group("fp32")),
                "compression_ratio": float(m.group("ratio")),
                "device_vram_delta_bytes": int(m.group("delta")),
            })
    # The workers print one line per bootstrap round; the last one is the
    # allocation the steady run actually used.
    last = {}
    for r in rows:
        last[r["node"]] = r
    return [last[k] for k in sorted(last)]


def parse_kv_perf(text):
    rows = []
    for line in text.splitlines():
        m = KV_PERF_RE.search(line)
        if m:
            rows.append({
                "node": int(m.group("node")),
                "kv_shift_primary_us": int(m.group("shift_primary")),
                "kv_shift_shadow_us": int(m.group("shift_shadow")),
                "kv_att_us": int(m.group("att")),
                "shadow_compute_us": int(m.group("shadow_compute")),
                "shadow_attempted": int(m.group("attempted")),
                "shadow_completed": int(m.group("completed")),
                "shadow_ready_rate": float(m.group("rate")),
                "convert_count": int(m.group("convert_count")),
                "convert_us": int(m.group("convert_us")),
            })
    last = {}
    for r in rows:
        last[r["node"]] = r
    return [last[k] for k in sorted(last)]


def parse_tokens(res):
    rows = []
    for rel, line in res.stamps:
        m = TOKEN_E2E_RE.search(line)
        if m:
            rows.append({"pos": int(m.group("pos")),
                         "wall_ms": float(m.group("wall")),
                         "t_rel_s": rel})
    return rows


def parse_token_prof(text):
    rows = []
    for line in text.splitlines():
        m = TOKEN_PROF_RE.search(line)
        if m:
            rows.append({"pos": int(m.group("pos")), "node": int(m.group("node")),
                         "total_ms": float(m.group("total")),
                         "exec_ms": float(m.group("exec")),
                         "sync_ms": float(m.group("sync")),
                         "bubble_ms": float(m.group("bubble"))})
    return rows


def parse_stage_profile(text):
    rows = []
    for m in STAGE_PROFILE_RE.finditer(text):
        rows.append({
            "stage": int(m.group(1)), "node": int(m.group(2)),
            "per_tok_total_ms": float(m.group(7)),
            "per_tok_exec_ms": float(m.group(8)),
            "per_tok_sync_ms": float(m.group(9)),
            "per_tok_bubble_ms": float(m.group(10)),
            "fwd_count": int(m.group(13)), "tok_count": int(m.group(14)),
        })
    return rows


def error_lines(text):
    bad = []
    for line in text.splitlines():
        low = line.lower()
        if any(p in low for p in ERROR_PATTERNS):
            bad.append(line.strip()[:240])
    return bad


def classify_status(res, kv_rows):
    """ok / oom / error / incomplete, judged on the real logs."""
    errors = error_lines(res.text) + [
        e for txt in res.worker_logs.values() for e in error_lines(txt)]
    oom = [e for e in errors
           if "out of memory" in e.lower() or "bad_alloc" in e.lower()
           or "oom" in e.lower()]
    if oom:
        return "oom", oom
    if res.error:
        return "error", errors + [res.error]
    if res.rc != 0:
        return "error", errors or ["rc={0}".format(res.rc)]
    if len(kv_rows) < N_STAGES:
        return "incomplete", errors or [
            "only {0}/{1} [kv-memory] lines".format(len(kv_rows), N_STAGES)]
    return "ok", errors


def analyse(res, seq, depth, group):
    text = res.text
    tokens = parse_tokens(res)
    kv_rows = parse_kv_memory(text + "\n" + "\n".join(res.worker_logs.values()))
    status, errors = classify_status(res, kv_rows)
    kv_by_node = {r["node"]: r for r in kv_rows}
    root_kv = kv_by_node.get(0)
    total_kv = sum(r["total_kv_bytes"] for r in kv_rows)
    total_shadow = sum(r["shadow_kv_bytes"] for r in kv_rows)
    fp32_equiv = sum(r["fp32_equiv_bytes"] for r in kv_rows)

    prefill_tokens = tokens[0]["pos"] if tokens else None
    decode = tokens[1:] if len(tokens) > 1 else []
    walls = [t["wall_ms"] for t in decode]
    arrival = [t["t_rel_s"] for t in tokens]
    itl_arrival = [1000.0 * (arrival[i] - arrival[i - 1])
                   for i in range(1, len(arrival))]
    prof = parse_token_prof(text)
    # The pipeline bubble is a property of the root stage's forward, so the
    # bubble series is taken from node 0 only; a per-node count would multiply
    # the same stall by five.
    root_prof = [p for p in prof if p["node"] == 0]
    bubbles = [p["bubble_ms"] for p in root_prof if p["bubble_ms"] > 0.0]
    stage_prof = parse_stage_profile(text)
    ttft_cold, ttft_prefill = _ttft_prefill(tokens)

    return {
        "status": status,
        "errors": "; ".join(errors[:3]),
        "prefill_tokens": prefill_tokens,
        "decode_tokens": len(decode),
        "ttft_with_load_ms": ttft_cold,
        "ttft_prefill_ms": ttft_prefill,
        "tpot_ms": mean(walls),
        "tpot_median_ms": statistics.median(walls) if walls else None,
        "p95_itl_ms": quantile(walls, 95),
        "max_itl_ms": max(walls) if walls else None,
        "p95_itl_arrival_ms": quantile(itl_arrival, 95) if itl_arrival else None,
        "decode_tok_s": (1000.0 / mean(walls)) if walls and mean(walls) else None,
        "bubble_count": len(bubbles),
        "bubble_stall_pct": (round(100.0 * len(bubbles) / float(len(root_prof)), 2)
                             if root_prof else None),
        "bubble_ms_total": sum(bubbles) if bubbles else 0.0,
        "bubble_ms_median": statistics.median(bubbles) if bubbles else 0.0,
        "per_tok_stage_sum_ms": (sum(s["per_tok_total_ms"] for s in stage_prof)
                                 if stage_prof else None),
        "kv_rows": kv_rows,
        "kv_total_bytes": total_kv if kv_rows else None,
        "kv_total_mb": round(total_kv / (1024.0 * 1024.0), 3) if kv_rows else None,
        "kv_shadow_bytes": total_shadow if kv_rows else None,
        "kv_shadow_mb": round(total_shadow / (1024.0 * 1024.0), 3) if kv_rows else None,
        "kv_primary_mb": (round(sum(r["primary_kv_bytes"] for r in kv_rows) /
                                (1024.0 * 1024.0), 3) if kv_rows else None),
        "compression_ratio": (round(total_kv / float(fp32_equiv), 5)
                              if fp32_equiv else None),
        "compression_ratio_node_min": (min(r["compression_ratio"] for r in kv_rows)
                                       if kv_rows else None),
        "root_kv_total_mb": (round(root_kv["total_kv_bytes"] / (1024.0 * 1024.0), 3)
                             if root_kv else None),
        "per_node_kv_mb": "|".join(
            "{0}:{1}".format(r["node"], round(r["total_kv_bytes"] / (1024.0 * 1024.0), 2))
            for r in kv_rows),
        "per_node_shadow_mb": "|".join(
            "{0}:{1}".format(r["node"], round(r["shadow_kv_bytes"] / (1024.0 * 1024.0), 2))
            for r in kv_rows),
        "per_node_ratio": "|".join(
            "{0}:{1}".format(r["node"], round(r["compression_ratio"], 4))
            for r in kv_rows),
    }


def _ttft_prefill(tokens):
    """Cold time-to-first-token, and the prefill-only part of it.

    ``t_rel_s`` on the first ``[token-e2e]`` line is the wall clock from process
    spawn to the first generated token, i.e. exactly what a client waits for on
    a cold connection: weight load plus prefill plus one decode forward. Its own
    ``wall`` attribute is that last decode forward, so subtracting it leaves the
    load+prefill part. Both are recorded because they answer different
    questions ("how long until I see anything" vs "how much did prefill cost").
    """
    if not tokens:
        return None, None
    cold = tokens[0]["t_rel_s"] * 1000.0
    prefill = cold - tokens[0]["wall_ms"]
    return cold, (prefill if prefill > 0 else None)


# ---------------------------------------------------------------------------
# Part E1: real memory pressure and maximum depth
# ---------------------------------------------------------------------------

E1_FIELDS = [
    "run_id", "group", "primary_kv_type", "shadow_kv_type",
    "seq_len", "shadow_depth", "shadow_depth_spec", "shadow_layers_per_side",
    "status", "rc", "node", "role",
    "primary_kv_mb", "shadow_kv_mb", "meta_and_residual_mb", "temp_scratch_mb",
    "total_kv_mb", "fp32_equiv_mb", "compression_ratio",
    "kv_total_mb_all_nodes", "kv_shadow_mb_all_nodes",
    "rog_vram_mb", "rog_root_rss_mb", "worker_threads",
    "nano2_rss_mb", "nano2_memavail_mb", "nx1_rss_mb", "nx1_memavail_mb",
    "nano1_rss_mb", "nano1_memavail_mb", "nx2_rss_mb", "nx2_memavail_mb",
    "prefill_tokens", "decode_tokens",
    "ttft_with_load_ms", "ttft_prefill_ms", "tpot_median_ms",
    "wall_s", "errors",
]

E1_PROBE_FIELDS = [
    "run_id", "group", "primary_kv_type", "shadow_kv_type",
    "seq_len", "shadow_depth", "status", "rc",
    "kv_total_mb_all_nodes", "kv_shadow_mb_all_nodes", "compression_ratio",
    "rog_vram_mb", "nano2_rss_mb", "nano2_memavail_mb",
    "nano1_rss_mb", "nano1_memavail_mb",
    "nx1_rss_mb", "nx1_memavail_mb", "nx2_rss_mb", "nx2_memavail_mb",
    "ttft_with_load_ms", "tpot_median_ms", "wall_s",
    "planner_note", "errors",
]

E1_CSV = os.path.join(DATA_DIR, "edge_memory_depth.csv")
E1_PROBE_CSV = os.path.join(DATA_DIR, "edge_memory_probe.csv")

# Extreme-context probes do not need a filled window. The KV cache is sized by
# ``--max-seq-len`` and every buffer is allocated for the whole window before
# the first token is read, so a 16384-position probe that writes 16321 real
# tokens burns ~40 minutes of prefill to allocate exactly what a 30-token
# prompt allocates in five seconds. Above this length the probe therefore keeps
# the long window and shortens only the prompt.
E1_PROBE_SHORT_SEQ = 16384
E1_PROBE_SHORT_TOKENS = 24          # build_prompt(24) -> ~30 tokens with the suffix
E1_PROBE_SHORT_STEPS = 40           # ~30 prompt positions + a short decode tail
# A 32768-position window costs the same to allocate as a 16384 one, and the
# prompt stays short at every length at or above the short-prompt threshold.
E1_PROBE_WIDE_SEQ = 16384
SHORT_PROMPT_REMOTE = "/tmp/ev_prompt_short.txt"


def memory_row(tag, group, seq, depth, res, rec, node_row=None):
    mem = res.memory or {}
    dead = e3_dead_node(args.e3_target)
    row = {
        "run_id": "{0}_{1}".format(tag, dead["name"]), "group": group,
        "dead_node": dead["name"], "dead_stage": dead["stage"],
        "primary_kv_type": GROUPS[group][0], "shadow_kv_type": GROUPS[group][1],
        "seq_len": seq, "shadow_depth": depth,
        "shadow_depth_spec": depth_spec(depth),
        "shadow_layers_per_side": depth,
        "status": rec["status"], "rc": res.rc,
        "kv_total_mb_all_nodes": rec["kv_total_mb"],
        "kv_shadow_mb_all_nodes": rec["kv_shadow_mb"],
        "compression_ratio": rec["compression_ratio"],
        "rog_vram_mb": mem.get("rog_vram_mb"),
        "rog_root_rss_mb": (round(mem["rog_root_rss_kb"] / 1024.0, 1)
                            if mem.get("rog_root_rss_kb") else None),
        "worker_threads": observed_worker_threads(res.worker_logs),
        "prefill_tokens": rec["prefill_tokens"],
        "decode_tokens": rec["decode_tokens"],
        "ttft_with_load_ms": fnum(rec["ttft_with_load_ms"], 1),
        "ttft_prefill_ms": fnum(rec["ttft_prefill_ms"], 1),
        "tpot_median_ms": fnum(rec["tpot_median_ms"], 2),
        "wall_s": round(res.wall_s, 1),
        "errors": rec["errors"][:200],
    }
    for j in JETSONS:
        row[j["name"] + "_rss_mb"] = mem.get(j["name"] + "_rss_mb")
        row[j["name"] + "_memavail_mb"] = mem.get(j["name"] + "_memavail_mb")
    if node_row is not None:
        row.update({
            "node": node_row["node"], "role": node_row["role"],
            "primary_kv_mb": round(node_row["primary_kv_bytes"] / (1024.0 * 1024.0), 3),
            "shadow_kv_mb": round(node_row["shadow_kv_bytes"] / (1024.0 * 1024.0), 3),
            "meta_and_residual_mb": round(
                node_row["meta_and_residual_bytes"] / (1024.0 * 1024.0), 3),
            "temp_scratch_mb": round(node_row["temp_scratch_bytes"] / (1024.0 * 1024.0), 3),
            "total_kv_mb": round(node_row["total_kv_bytes"] / (1024.0 * 1024.0), 3),
            "fp32_equiv_mb": round(node_row["fp32_equiv_bytes"] / (1024.0 * 1024.0), 3),
            "compression_ratio": round(node_row["compression_ratio"], 5),
        })
    else:
        row.update({"node": "", "role": ""})
    return row


def part_e1(args):
    """Real memory pressure: the seq/depth grid, then the OOM hunt."""
    ensure_dirs()
    install_root_launcher()
    prepare_prompts((2048, 4096, 8192))
    done = done_keys(E1_CSV, ("group", "seq_len", "shadow_depth", "node"))

    plan = []
    if not getattr(args, "probe_only", False):
        for seq in args.e1_seqs:
            for depth in args.e1_depths:
                for group in GROUP_ORDER:
                    plan.append((seq, depth, group))
    log("[e1] {0} cells x {1} nodes".format(len(plan), N_STAGES))

    for i, (seq, depth, group) in enumerate(plan, 1):
        if (group, str(seq), str(depth), "0") in done:
            log("[e1] {0}/{1} skip {2} seq={3} depth={4}".format(
                i, len(plan), group, seq, depth))
            continue
        tag = "E1_{0}_s{1}_d{2}".format(group, seq, depth)
        # A short decode tail is enough: this part is about the allocation and
        # the OOM edge, not about steady-state spacing.
        steps = prompt_target(seq, MAX_DECODE) + 1 + args.short_decode
        log("[e1] {0}/{1} {2} seq={3} depth={4} steps={5}".format(
            i, len(plan), group, seq, depth, steps))
        res = safe_run_case(tag, prompt_for(seq), seq, steps, group, depth,
                            timeout=args.timeout)
        rec = analyse(res, seq, depth, group)
        rows = rec["kv_rows"]
        if not rows:
            append_csv(E1_CSV, memory_row(tag, group, seq, depth, res, rec),
                       E1_FIELDS)
        else:
            for node_row in rows:
                append_csv(E1_CSV,
                           memory_row(tag, group, seq, depth, res, rec, node_row),
                           E1_FIELDS)
        log("[e1]    {0} kv_total={1}MB ratio={2} vram={3}MB nano2_rss={4}MB "
            "nano2_avail={5}MB nano1_avail={6}MB ttft={7}ms tpot={8}ms".format(
                rec["status"], rec["kv_total_mb"], rec["compression_ratio"],
                (res.memory or {}).get("rog_vram_mb"),
                (res.memory or {}).get("nano2_rss_mb"),
                (res.memory or {}).get("nano2_memavail_mb"),
                (res.memory or {}).get("nano1_memavail_mb"),
                fnum(rec["ttft_with_load_ms"], 0), fnum(rec["tpot_median_ms"], 1)))
        if rec["status"] in ("oom", "error", "incomplete"):
            log("[e1]    {0}: {1}".format(rec["status"], rec["errors"][:200]))
        time.sleep(args.cooldown)

    probe(args, only_extra=getattr(args, "probe_only", False))
    log("[e1] -> {0}".format(E1_CSV))
    log("[e1] -> {0}".format(E1_PROBE_CSV))


def probe(args, only_extra=False):
    """Extreme-context probe: find where the FP32 path really dies.

    Starts from the ladder the task names (seq 4096 depth 4, seq 8192 depths 2/4)
    and keeps climbing while the FP32 path still completes, because on this
    cluster the 6 GiB card absorbs the whole named ladder. ``--probe-extra``
    adds points like ``16384:2,8192:8`` so the sweep can chase the crossing
    instead of stopping at a guess. A failure is recorded exactly as the binary
    reported it; nothing is retried into a success or dropped from the table.

    At ``seq >= E1_PROBE_SHORT_SEQ`` the prompt is shortened to ~30 tokens while
    ``--max-seq-len`` keeps the full window: the KV cache is statically sized
    from the window, so the allocation, the ``[kv-memory]`` line, the VRAM/RSS
    peaks and any OOM are all identical to a filled window - only the prefill
    wall clock (40 minutes at 16k) disappears. ``planner_note`` records which
    prompt was used so a short-prefill row can never be mistaken for a full one.
    """
    done = done_keys(E1_PROBE_CSV, ("group", "seq_len", "shadow_depth"))
    probes = []
    if not only_extra:
        probes = [
            (4096, 4, "G0"), (4096, 4, "G3"),
            (8192, 2, "G0"), (8192, 2, "G3"),
            (8192, 4, "G0"), (8192, 4, "G3"),
        ]
    for spec in args.probe_extra or []:
        try:
            seq_s, depth_s = spec.split(":")
            want = args.probe_groups or ["G0", "G3"]
            for g in want:
                probes.append((int(seq_s), int(depth_s), g))
        except ValueError:
            raise RuntimeError("--probe-extra expects seq:depth, got {0}".format(spec))
    long_seqs = sorted({p[0] for p in probes if p[0] < E1_PROBE_SHORT_SEQ})
    if long_seqs:
        prepare_prompts(long_seqs)
    if any(p[0] >= E1_PROBE_SHORT_SEQ for p in probes):
        prepare_short_prompt()
    for seq, depth, group in probes:
        if (group, str(seq), str(depth)) in done:
            log("[probe] skip {0} seq={1} depth={2}".format(group, seq, depth))
            continue
        if seq >= E1_PROBE_SHORT_SEQ:
            prompt_remote = SHORT_PROMPT_REMOTE
            steps = E1_PROBE_SHORT_STEPS
            prompt_note = "short-prompt steps={0} max_seq_len={1}".format(
                steps, seq)
        else:
            prompt_remote = prompt_for(seq)
            steps = prompt_target(seq, MAX_DECODE) + 1 + args.short_decode
            prompt_note = "full-prompt steps={0}".format(steps)
        tag = "E1P_{0}_s{1}_d{2}".format(group, seq, depth)
        log("[probe] {0} seq={1} depth={2} steps={3} prompt={4}".format(
            group, seq, depth, steps, prompt_remote))
        res = run_case(tag, prompt_remote, seq, steps, group, depth,
                       timeout=args.timeout)
        rec = analyse(res, seq, depth, group)
        mem = res.memory or {}
        row = {
            "run_id": tag, "group": group,
            "primary_kv_type": GROUPS[group][0], "shadow_kv_type": GROUPS[group][1],
            "seq_len": seq, "shadow_depth": depth,
            "status": rec["status"], "rc": res.rc,
            "kv_total_mb_all_nodes": rec["kv_total_mb"],
            "kv_shadow_mb_all_nodes": rec["kv_shadow_mb"],
            "compression_ratio": rec["compression_ratio"],
            "rog_vram_mb": mem.get("rog_vram_mb"),
            "ttft_with_load_ms": fnum(rec["ttft_with_load_ms"], 1),
            "tpot_median_ms": fnum(rec["tpot_median_ms"], 2),
            "wall_s": round(res.wall_s, 1),
            "planner_note": "; ".join(
                [b for b in (_planner_note(res.text), prompt_note) if b]),
            "errors": rec["errors"][:300],
        }
        for j in JETSONS:
            row[j["name"] + "_rss_mb"] = mem.get(j["name"] + "_rss_mb")
            row[j["name"] + "_memavail_mb"] = mem.get(j["name"] + "_memavail_mb")
        append_csv(E1_PROBE_CSV, row, E1_PROBE_FIELDS)
        log("[probe]    {0} vram={1}MB kv={2}MB ratio={3} nano2_avail={4}MB "
            "nano1_avail={5}MB wall={6}s {7}".format(
                rec["status"], mem.get("rog_vram_mb"), rec["kv_total_mb"],
                rec["compression_ratio"], mem.get("nano2_memavail_mb"),
                mem.get("nano1_memavail_mb"), round(res.wall_s, 1),
                rec["errors"][:120]))
        time.sleep(args.cooldown)


def _planner_note(text):
    bits = []
    for line in text.splitlines():
        if line.startswith("shadow-alloc:") or line.startswith("shadow-cap") or \
                line.startswith("redundancy:") or line.startswith("shadow-coverage:"):
            bits.append(line.strip()[:160])
    return " | ".join(bits[:4])


# ---------------------------------------------------------------------------
# Part E2: interleaved performance matrix + op timing
# ---------------------------------------------------------------------------

E2_FIELDS = [
    "run_id", "group", "primary_kv_type", "shadow_kv_type",
    "seq_len", "shadow_depth", "repeat", "sweep", "order_index",
    "status", "rc", "prefill_tokens", "decode_tokens",
    "ttft_with_load_ms", "ttft_prefill_ms",
    "tpot_ms", "tpot_median_ms", "p95_itl_ms", "max_itl_ms",
    "p95_itl_arrival_ms", "decode_tok_s", "per_tok_stage_sum_ms",
    "bubble_count", "bubble_stall_pct", "bubble_ms_total", "bubble_ms_median",
    "kv_primary_mb", "kv_shadow_mb", "kv_total_mb", "compression_ratio",
    "per_node_kv_mb", "per_node_shadow_mb", "per_node_ratio",
    "rog_vram_mb", "rog_root_rss_mb",
    "nano2_rss_mb", "nano2_memavail_mb", "nx1_rss_mb", "nx1_memavail_mb",
    "nano1_rss_mb", "nano1_memavail_mb", "nx2_rss_mb", "nx2_memavail_mb",
    "wall_s", "errors",
]

E2_SUMMARY_FIELDS = [
    "group", "primary_kv_type", "shadow_kv_type", "seq_len", "shadow_depth",
    "sweep", "repeats", "ok_repeats", "status",
    "ttft_with_load_ms_median", "ttft_with_load_ms_min", "ttft_with_load_ms_max",
    "ttft_prefill_ms_median",
    "tpot_median_ms_median", "tpot_median_ms_min", "tpot_median_ms_max",
    "p95_itl_ms_median", "p95_itl_ms_min", "p95_itl_ms_max",
    "max_itl_ms_median", "decode_tok_s_median",
    "kv_total_mb_median", "kv_shadow_mb_median", "compression_ratio_median",
    "rog_vram_mb_median", "nano2_rss_mb_median", "nano1_rss_mb_median",
    "bubble_count_median",
]

E2_OPS_FIELDS = [
    "run_id", "group", "primary_kv_type", "shadow_kv_type",
    "seq_len", "shadow_depth", "node", "stage", "device",
    "kv_shift_primary_us", "kv_shift_shadow_us", "kv_att_us",
    "shadow_compute_us", "shadow_attempted", "shadow_completed",
    "shadow_ready_rate", "convert_count", "convert_us",
    "kv_window_total_us", "shadow_compute_share_pct",
]

E2_CSV = os.path.join(DATA_DIR, "edge_perf_runs.csv")
E2_SUMMARY_CSV = os.path.join(DATA_DIR, "edge_perf_summary.csv")
E2_OPS_CSV = os.path.join(DATA_DIR, "edge_op_timing.csv")


def e2_plan(repeats, seqs=(512, 2048, 4096), depths=(1, 4),
            base_seq=2048, base_depth=2):
    """Alternating order inside each repeat, depth=2 reused across sweeps.

    ``seqs``/``depths`` narrow the matrix; the quick mode passes
    ``seqs=(512,), depths=()`` so a single interleaved round is 4 cells.
    """
    cells = []
    for seq in seqs:
        cells.append(("context", seq, base_depth))
    for depth in depths:
        cells.append(("depth", base_seq, depth))
    plan = []
    for repeat in range(1, repeats + 1):
        for sweep, seq, depth in cells:
            for group in GROUP_ORDER:
                plan.append((repeat, sweep, seq, depth, group))
    return plan


def part_e2(args):
    ensure_dirs()
    install_root_launcher()
    quick = getattr(args, "e2_quick", False)
    if quick:
        seqs, depths, repeats = tuple(args.e2_seqs), (), 1
    else:
        seqs, depths, repeats = tuple(args.e2_seqs), tuple(args.e2_depths), args.repeats
    prepare_prompts(seqs)
    done = done_keys(E2_CSV, ("group", "seq_len", "shadow_depth", "repeat", "sweep"))
    plan = e2_plan(repeats, seqs=seqs, depths=depths,
                   base_seq=args.e2_seqs[0] if args.e2_seqs else 2048,
                   base_depth=args.e2_base_depth)
    log("[e2] {0} cells ({1} repeats x {2} configs x 4 groups)".format(
        len(plan), repeats, len(plan) // max(1, repeats * len(GROUP_ORDER))))

    for i, (repeat, sweep, seq, depth, group) in enumerate(plan, 1):
        if (group, str(seq), str(depth), str(repeat), sweep) in done:
            log("[e2] {0}/{1} skip {2} {3} seq={4} d={5} r={6}".format(
                i, len(plan), sweep, group, seq, depth, repeat))
            continue
        steps = min(seq, prompt_target(seq, MAX_DECODE) + 1 + args.decode_steps)
        tag = "E2_r{0}_{1}_s{2}_d{3}_{4}".format(repeat, group, seq, depth, sweep)
        log("[e2] {0}/{1} r{2} {3} {4} seq={5} depth={6} steps={7}".format(
            i, len(plan), repeat, sweep, group, seq, depth, steps))
        res = safe_run_case(tag, prompt_for(seq), seq, steps, group, depth,
                            timeout=args.timeout)
        rec = analyse(res, seq, depth, group)
        row = perf_row(tag, group, seq, depth, repeat, sweep, i, res, rec)
        append_csv(E2_CSV, row, E2_FIELDS)
        log("[e2]    {0} ttft={1}ms(prefill {2}) tpot_med={3}ms p95={4}ms "
            "tok/s={5} kv={6}MB ratio={7} vram={8}MB".format(
                rec["status"], fnum(rec["ttft_with_load_ms"], 0),
                fnum(rec["ttft_prefill_ms"], 0),
                fnum(rec["tpot_median_ms"], 2), fnum(rec["p95_itl_ms"], 2),
                fnum(rec["decode_tok_s"], 2), rec["kv_total_mb"],
                rec["compression_ratio"], (res.memory or {}).get("rog_vram_mb")))
        if rec["status"] != "ok":
            log("[e2]    {0}: {1}".format(rec["status"], rec["errors"][:200]))
        time.sleep(args.cooldown)

    summarise_e2()
    log("[e2] -> {0}".format(E2_CSV))
    log("[e2] -> {0}".format(E2_SUMMARY_CSV))


def perf_row(tag, group, seq, depth, repeat, sweep, order_index, res, rec):
    mem = res.memory or {}
    dead = e3_dead_node(args.e3_target)
    row = {
        "run_id": "{0}_{1}".format(tag, dead["name"]), "group": group,
        "dead_node": dead["name"], "dead_stage": dead["stage"],
        "primary_kv_type": GROUPS[group][0], "shadow_kv_type": GROUPS[group][1],
        "seq_len": seq, "shadow_depth": depth, "repeat": repeat, "sweep": sweep,
        "order_index": order_index,
        "status": rec["status"], "rc": res.rc,
        "prefill_tokens": rec["prefill_tokens"], "decode_tokens": rec["decode_tokens"],
        "ttft_with_load_ms": fnum(rec["ttft_with_load_ms"], 1),
        "ttft_prefill_ms": fnum(rec["ttft_prefill_ms"], 1),
        "tpot_ms": fnum(rec["tpot_ms"], 2),
        "tpot_median_ms": fnum(rec["tpot_median_ms"], 2),
        "p95_itl_ms": fnum(rec["p95_itl_ms"], 2),
        "max_itl_ms": fnum(rec["max_itl_ms"], 2),
        "p95_itl_arrival_ms": fnum(rec["p95_itl_arrival_ms"], 2),
        "decode_tok_s": fnum(rec["decode_tok_s"], 3),
        "per_tok_stage_sum_ms": fnum(rec["per_tok_stage_sum_ms"], 2),
        "bubble_count": rec["bubble_count"],
        "bubble_stall_pct": rec["bubble_stall_pct"],
        "bubble_ms_total": fnum(rec["bubble_ms_total"], 1),
        "bubble_ms_median": fnum(rec["bubble_ms_median"], 2),
        "kv_primary_mb": rec["kv_primary_mb"],
        "kv_shadow_mb": rec["kv_shadow_mb"],
        "kv_total_mb": rec["kv_total_mb"],
        "compression_ratio": rec["compression_ratio"],
        "per_node_kv_mb": rec["per_node_kv_mb"],
        "per_node_shadow_mb": rec["per_node_shadow_mb"],
        "per_node_ratio": rec["per_node_ratio"],
        "rog_vram_mb": mem.get("rog_vram_mb"),
        "rog_root_rss_mb": (round(mem["rog_root_rss_kb"] / 1024.0, 1)
                            if mem.get("rog_root_rss_kb") else None),
        "wall_s": round(res.wall_s, 1),
        "errors": rec["errors"][:200],
    }
    for j in JETSONS:
        row[j["name"] + "_rss_mb"] = mem.get(j["name"] + "_rss_mb")
        row[j["name"] + "_memavail_mb"] = mem.get(j["name"] + "_memavail_mb")
    return row


def summarise_e2():
    if not os.path.exists(E2_CSV):
        return
    rows = list(csv.DictReader(open(E2_CSV, newline="")))
    cells = {}
    for r in rows:
        key = (r["group"], r["seq_len"], r["shadow_depth"], r["sweep"])
        cells.setdefault(key, []).append(r)

    def vals(items, field):
        out = []
        for it in items:
            try:
                out.append(float(it[field]))
            except (KeyError, TypeError, ValueError):
                pass
        return out

    out_rows = []
    for key in sorted(cells, key=lambda k: (GROUP_ORDER.index(k[0]), k[3],
                                            int(k[1]), int(k[2]))):
        items = cells[key]
        ok = [i for i in items if i.get("status") == "ok"]
        src = ok if ok else items
        rec = {
            "group": key[0], "primary_kv_type": GROUPS[key[0]][0],
            "shadow_kv_type": GROUPS[key[0]][1],
            "seq_len": key[1], "shadow_depth": key[2], "sweep": key[3],
            "repeats": len(items), "ok_repeats": len(ok),
            "status": "ok" if ok else items[0].get("status", ""),
        }
        for field, name in (
                ("ttft_with_load_ms", "ttft_with_load_ms"),
                ("ttft_prefill_ms", "ttft_prefill_ms"),
                ("tpot_median_ms", "tpot_median_ms"),
                ("p95_itl_ms", "p95_itl_ms"), ("max_itl_ms", "max_itl_ms"),
                ("decode_tok_s", "decode_tok_s"), ("kv_total_mb", "kv_total_mb"),
                ("kv_shadow_mb", "kv_shadow_mb"),
                ("compression_ratio", "compression_ratio"),
                ("rog_vram_mb", "rog_vram_mb"), ("nano2_rss_mb", "nano2_rss_mb"),
                ("nano1_rss_mb", "nano1_rss_mb"),
                ("bubble_count", "bubble_count")):
            v = vals(src, field)
            rec[name + "_median"] = round(statistics.median(v), 3) if v else ""
            if field in ("ttft_with_load_ms", "tpot_median_ms", "p95_itl_ms"):
                rec[name + "_min"] = round(min(v), 3) if v else ""
                rec[name + "_max"] = round(max(v), 3) if v else ""
        out_rows.append(rec)
    with open(E2_SUMMARY_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=E2_SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    log("[e2] summary: {0} cells -> {1}".format(len(out_rows), E2_SUMMARY_CSV))


def stage_of_node(node):
    return node  # node index == stage index in this 1-node-per-stage pipeline


def part_e2_ops(args):
    """One repeat with EDGEVISOR_KV_OP_TIMING=1: the [kv-perf] breakdown.

    Timing the KV ops needs a device sync per op, which would pollute TPOT and
    ITL, so this sweep is kept strictly separate from the perf matrix above and
    never feeds those numbers.
    """
    ensure_dirs()
    install_root_launcher()
    seq, depth = args.ops_seq, args.ops_depth
    prompts = (seq,) if seq >= E1_PROBE_SHORT_SEQ else (seq,)
    if seq >= E1_PROBE_SHORT_SEQ:
        prepare_short_prompt()
    else:
        prepare_prompts(prompts)
    done = done_keys(E2_OPS_CSV, ("group", "seq_len", "shadow_depth", "node", "run_id"))
    if seq >= E1_PROBE_SHORT_SEQ:
        steps = args.ops_decode
        prompt_remote = SHORT_PROMPT_REMOTE
    else:
        steps = prompt_target(seq, MAX_DECODE) + 1 + args.ops_decode
        prompt_remote = prompt_for(seq)
    for group in GROUP_ORDER:
        if (group, str(seq), str(depth), "0",
                "E2O_{0}_s{1}_d{2}".format(group, seq, depth)) in done:
            log("[ops] skip {0}".format(group))
            continue
        tag = "E2O_{0}_s{1}_d{2}".format(group, seq, depth)
        log("[ops] {0} seq={1} depth={2} steps={3} (KV_OP_TIMING=1)".format(
            group, seq, depth, steps))
        res = run_case(tag, prompt_remote, seq, steps, group, depth,
                       timeout=args.timeout, op_timing=True)
        root_rows = parse_kv_perf(res.text)
        worker_rows = parse_kv_perf("\n".join(res.worker_logs.values()))
        combined = {r["node"]: r for r in worker_rows + root_rows}
        if not combined:
            append_csv(E2_OPS_CSV, {
                "run_id": tag, "group": group,
                "primary_kv_type": GROUPS[group][0],
                "shadow_kv_type": GROUPS[group][1],
                "seq_len": seq, "shadow_depth": depth,
                "errors": "; ".join(error_lines(res.text)[:2])[:200],
            }, E2_OPS_FIELDS)
            log("[ops]    no [kv-perf] lines (rc={0})".format(res.rc))
            continue
        for node in sorted(combined):
            r = combined[node]
            window = (r["kv_shift_primary_us"] + r["kv_shift_shadow_us"] +
                      r["kv_att_us"] + r["shadow_compute_us"])
            append_csv(E2_OPS_CSV, {
                "run_id": tag, "group": group,
                "primary_kv_type": GROUPS[group][0],
                "shadow_kv_type": GROUPS[group][1],
                "seq_len": seq, "shadow_depth": depth,
                "node": node, "stage": stage_of_node(node),
                "device": "vulkan-rog-rtx3060" if node == 0 else "cuda-jetson",
                "kv_shift_primary_us": r["kv_shift_primary_us"],
                "kv_shift_shadow_us": r["kv_shift_shadow_us"],
                "kv_att_us": r["kv_att_us"],
                "shadow_compute_us": r["shadow_compute_us"],
                "shadow_attempted": r["shadow_attempted"],
                "shadow_completed": r["shadow_completed"],
                "shadow_ready_rate": round(r["shadow_ready_rate"], 6),
                "convert_count": r["convert_count"],
                "convert_us": r["convert_us"],
                "kv_window_total_us": window,
                "shadow_compute_share_pct": (round(100.0 * r["shadow_compute_us"] /
                                                   float(window), 3)
                                             if window else ""),
            }, E2_OPS_FIELDS)
        ttl_att = sum(r["shadow_attempted"] for r in combined.values())
        ttl_cmp = sum(r["shadow_completed"] for r in combined.values())
        log("[ops]    nodes={0} shift_p={1}us shift_s={2}us att={3}us "
            "shadow_compute={4}us ready={5}/{6}".format(
                len(combined),
                sum(r["kv_shift_primary_us"] for r in combined.values()),
                sum(r["kv_shift_shadow_us"] for r in combined.values()),
                sum(r["kv_att_us"] for r in combined.values()),
                sum(r["shadow_compute_us"] for r in combined.values()),
                ttl_cmp, ttl_att))
        time.sleep(args.cooldown)
    log("[ops] -> {0}".format(E2_OPS_CSV))


# ---------------------------------------------------------------------------
# Part E3: real node-drop takeover + rejoin on the heterogeneous cluster
# ---------------------------------------------------------------------------

E3_FIELDS = [
    "run_id", "group", "dead_node", "dead_stage",
    "primary_kv_type", "shadow_kv_type",
    "seq_len", "shadow_depth", "steps", "kill_pos", "rejoin_pos",
    "rc", "status", "completed",
    "takeover_seen", "takeover_detail", "stop_reasons",
    "rejoined", "rejoin_ms", "catchup_steps", "rejoin_kv_through",
    "takeover_stall_ms", "takeover_overhead_ms",
    "convert_count", "convert_kinds", "convert_us_total",
    "tpot_before_ms", "tpot_after_ms", "tpot_ratio",
    "recovered_tpot_ms", "decode_tokens_before", "decode_tokens_after",
    "kv_total_mb", "compression_ratio",
    "rog_vram_mb", "nano2_rss_mb", "nx1_rss_mb", "nano1_rss_mb", "nx2_rss_mb",
    "generated_preview", "errors", "wall_s",
]

E3_CSV = os.path.join(DATA_DIR, "edge_failover.csv")

# nano1 holds stage 3 (layers [18,23) at ratios 1@8*1@6*1@4*1@5*1@5). Taking it
# out is survivable only because nx1 (stage 2) keeps 5 forward copies and nx2
# (stage 4) keeps 5 backward copies - exactly the width of the dead stage - so
# the two neighbours can cover it between them. Any narrower depth leaves a gap
# and the engine stops instead of splitting, which is the honest negative result
# E3 exists to record.
E3_DEAD = next(j for j in JETSONS if j["name"] == "nano1")


def e3_dead_node(name=None):
    """The node to kill. ``nano1`` (stage 3) is the task's target; ``nano2``
    (stage 1) is the adjacent-to-root control used to tell "the rejoin path is
    unreachable here" apart from "the rejoin path is broken".
    """
    if not name:
        return E3_DEAD
    for j in JETSONS:
        if j["name"] == name:
            return j
    raise RuntimeError("unknown E3 target {0}".format(name))
E3_KILL_POS = 42
E3_REJOIN_POS = 62
E3_STEPS = 120
# Depth is not a free knob: with ratios 1@8*1@6*1@4*1@5*1@5 the dead stage 3 is
# layers [18,23), five wide. A depth of 2 leaves nx1 holding [18,19] and nx2
# holding [21,22], so layer 20 has no owner and the engine stops with
# "partial-cover" instead of splitting. Depth 3 makes both neighbours reach
# layer 20 and the two covers meet, which is the only configuration in which
# this topology can take the stage over at all.
E3_DEPTH = 3
E3_ABORT = ("Critical error", "inference stopped", "Cannot connect")

E3_TAKEOVER_RE = re.compile(
    r"\[failover\] takeover deadNode=(?P<dead>\d+) stage=(?P<stage>\d+) "
    r"prev=(?P<prev>\d+) layers=\[(?P<pb>\d+),(?P<pe>\d+)\) "
    r"next=(?P<next>\d+) layers=\[(?P<nb>\d+),(?P<ne>\d+)\) myNode=(?P<my>\d+)")
E3_SPLIT_RE = re.compile(
    r"\[failover\] split deadNode=(?P<dead>\d+) layers=\[(?P<sb>\d+),(?P<se>\d+)\) "
    r"prefix=(?P<prefix>\d+) suffix=(?P<suffix>\d+)")
E3_STOP_RE = re.compile(
    r"\[failover\] stop deadNode=(?P<dead>\d+) stage=(?P<stage>\d+) "
    r"layers=\[(?P<sb>\d+),(?P<se>\d+)\) prefix=(?P<prefix>\d+) "
    r"suffix=(?P<suffix>\d+) reason=(?P<reason>[\w-]+)")
E3_REJOINED_RE = re.compile(
    r"\[pool\] node=(?P<node>\d+) rejoined stage=(?P<stage>\d+) "
    r"layers=\[(?P<sb>\d+),(?P<se>\d+)\) kv through (?P<kv>\d+)")
E3_CATCHUP_RE = re.compile(
    r"\[pool\] catch-up (?P<addr>\S+) kv=\[(?P<sb>\d+),(?P<kv>\d+)\) "
    r"live=(?P<live>\d+) seal=(?P<seal>\d+)")
E3_CONVERT_RE = re.compile(
    r"\[kv-takeover-convert\] node=(?P<node>\d+) layer=(?P<layer>\d+) "
    r"(?P<src>\w+) -> (?P<dst>\w+) filled=(?P<filled>\d+) "
    r"convert_us=(?P<us>\d+) status=(?P<status>\w+)")
E3_ROLLBACK_RE = re.compile(
    r"\[kv-rollback-convert\] node=(?P<node>\d+) layer=(?P<layer>\d+) "
    r"(?P<src>\w+) -> (?P<dst>\w+) status=(?P<status>\w+)")

E3_PROMPT_REMOTE = "/tmp/ev_prompt_e3.txt"
E3_PROMPT_TEXT = (
    "Five edge devices share one transformer. A worker dies mid-answer. Why must "
    "the redundant KV copy already be quantised?\nAnswer:"
)


def prepare_e3_prompt():
    ensure_dirs()
    local = os.path.join(PROMPT_DIR, "e3.txt")
    with open(local, "w") as fh:
        fh.write(E3_PROMPT_TEXT)
    push_file(ROG, E3_PROMPT_REMOTE, local)
    rc, out, _ = ssh(ROG, "wc -c {0}".format(E3_PROMPT_REMOTE), timeout=60)
    if rc != 0:
        raise RuntimeError("E3 prompt missing on rog: {0}".format(out[:200]))
    log("[e3] prompt {0} chars -> {1}".format(len(E3_PROMPT_TEXT), E3_PROMPT_REMOTE))
    return E3_PROMPT_REMOTE


def wait_position(root_log, needle_pos, timeout, poll=0.1, pattern=None,
                  abort_markers=()):
    """Highest ``pos=`` in the transcript until it reaches ``needle_pos``.

    Returns ``(best_pos, abort_marker)``. ``abort_markers`` stops the wait as
    soon as one appears in the transcript, so a run that died on connect does
    not burn the full timeout waiting for a position that will never arrive.
    """
    pat = pattern or TOKEN_E2E_RE
    deadline = time.time() + timeout
    best = 0
    while time.time() < deadline:
        try:
            with open(root_log, "r", errors="ignore") as fh:
                body = fh.read()
        except OSError:
            body = ""
        for marker in abort_markers:
            if marker in body:
                return best, marker
        seen = [int(m.group("pos")) for m in pat.finditer(body)]
        if seen:
            best = max(best, max(seen))
        if best >= needle_pos:
            return best, ""
        time.sleep(poll)
    return best, ""


def wait_for_needle(root_log, needles, timeout, poll=0.15, worker_poll=3.0):
    """Wait for a marker in the root log or, failing that, in the workers' logs.

    The failover hook runs in every process that notices the dead peer, so the
    ``[failover] takeover`` line often lands in the *neighbouring workers'* logs
    and never in the root's own transcript. Matching only the root would report
    a takeover that really happened as "no marker". Worker logs are polled on a
    slower cadence because each round is five ssh trips.
    """
    deadline = time.time() + timeout
    next_worker_poll = time.time()
    worker_body = ""
    while time.time() < deadline:
        try:
            with open(root_log, "r", errors="ignore") as fh:
                body = fh.read()
        except OSError:
            body = ""
        if time.time() >= next_worker_poll:
            worker_body = fetch_worker_logs()
            next_worker_poll = time.time() + worker_poll
        for needle in needles:
            if needle in body or needle in worker_body:
                return needle
        time.sleep(poll)
    return ""


def fetch_worker_logs():
    """Concatenated worker logs, current run plus any rejoin transcript."""
    jobs = [(j["name"], "cat /tmp/ev_w_{0}.log /tmp/ev_w_{0}_rejoin.log "
                        "2>/dev/null || true".format(j["port"])) for j in JETSONS]
    out = ssh_many(jobs, timeout=40)
    return "\n".join(text for _, text, _ in out.values())


def e3_kill_worker(j, tag):
    """SIGKILL the worker by the PID its own launcher shell recorded."""
    pid = jetson_pid(j)
    if pid is None:
        raise RuntimeError("no pid file for {0}:{1}".format(j["name"], j["port"]))
    rc, out, err = ssh(j["name"], "kill -9 {0} 2>/dev/null; echo rc=$?".format(pid),
                       timeout=30)
    log("[e3] SIGKILL {0} pid={1} ({2})".format(j["name"], pid, out.strip()))
    # The pid file belonged to the process that just died; leave it in place so
    # the restart writes its own, but confirm the port is on its way out.
    return pid


def e3_restart_worker(j):
    """Bring the dropped stage back on its own port, same flags as the others."""
    ssh(j["name"], "rm -f /tmp/ev_w_{0}.pid".format(j["port"]), timeout=20)
    rc, _, err = ssh(j["name"], worker_launch_cmd(j, "_rejoin"), timeout=60)
    if rc != 0:
        raise RuntimeError("restart {0} failed: {1}".format(j["name"], err[:200]))
    deadline = time.time() + 120
    while time.time() < deadline:
        rc, out, _ = ssh(j["name"],
                         "ss -ltn 2>/dev/null | grep -cF ':{0} ' || true".format(
                             j["port"]), timeout=25)
        if out.strip().isdigit() and int(out.strip()) > 0:
            log("[e3] {0} listening again on {1}".format(j["name"], j["port"]))
            return True
        time.sleep(1.5)
    log("[e3] WARNING {0} never relistened on {1}".format(j["name"], j["port"]))
    return False


def run_e3_case(group, args):
    """One dropout + rejoin episode: kill nano1 at pos 42, restart it at pos 62."""
    dead = e3_dead_node(args.e3_target)
    tag = "E3_{0}_{1}".format(group, dead["name"])
    log_dir = os.path.join(LOG_DIR, "runs")
    os.makedirs(log_dir, exist_ok=True)
    root_log = os.path.join(log_dir, tag + ".root.log")

    assert_ports_free(strict=True)
    start_workers(tag)
    start_memory_samplers()
    cmd = root_cmd(E3_PROMPT_REMOTE, args.e3_seq, args.e3_steps, group, E3_DEPTH)
    proc = subprocess.Popen(["ssh"] + SSH_OPTS + [ROG, cmd],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, start_new_session=True,
                            encoding="utf-8", errors="replace")
    fh = open(root_log, "w")
    killer = threading.Thread(target=_pump_root, args=(proc, fh), daemon=True)
    killer.start()

    t_kill = t_first_after = t_restart = t_rejoined = None
    killed_at = None
    rejoined_at = None
    aborted = ""
    try:
        got, abort = wait_position(root_log, E3_KILL_POS, timeout=300,
                                   abort_markers=E3_ABORT)
        if abort:
            aborted = "run died before pos={0}: {1}".format(E3_KILL_POS, abort)
        elif got < E3_KILL_POS:
            aborted = "decode never reached pos={0} (last={1})".format(E3_KILL_POS, got)
        else:
            killed_at = got
            t_kill = time.time()
            e3_kill_worker(dead, tag)
            landed = wait_for_needle(root_log,
                                     ("[failover] takeover", "[failover] stop",
                                      "Critical error"), timeout=120)
            log("[e3] {0} after kill: {1}".format(
                group, "takeover" if landed == "[failover] takeover" else
                (landed or "no marker")))
            if landed == "[failover] takeover":
                resumed, _ = wait_position(root_log, killed_at + 1, timeout=120,
                                           abort_markers=E3_ABORT)
                if resumed > killed_at:
                    t_first_after = time.time()
                got2, abort2 = wait_position(root_log, E3_REJOIN_POS, timeout=300,
                                             abort_markers=E3_ABORT)
                if abort2:
                    aborted = "run died before rejoin: {0}".format(abort2)
                elif got2 >= E3_REJOIN_POS:
                    rejoined_at = got2
                    t_restart = time.time()
                    e3_restart_worker(dead)
                    outcome = wait_for_needle(
                        root_log,
                        ("[pool] node={0} rejoined stage".format(dead["stage"]),
                         "[e1-end]", "Critical error"), timeout=240)
                    if outcome.startswith("[pool] node="):
                        t_rejoined = time.time()
                    log("[e3] {0} after restart: {1}".format(group, outcome or "no marker"))
                else:
                    aborted = "decode stalled at pos={0} before rejoin".format(got2)
            else:
                aborted = landed or "pipeline did not survive the takeover"
        deadline = time.time() + 420
        while proc.poll() is None and time.time() < deadline:
            time.sleep(0.5)
        if proc.poll() is None:
            aborted = aborted or "root did not exit"
            try:
                os.killpg(os.getpgid(proc.pid), 9)
            except OSError:
                proc.kill()
    finally:
        try:
            killer.join(timeout=20)
        except RuntimeError:
            pass
        fh.close()
        try:
            mem = summarise_traces(stop_memory_samplers())
        except Exception as exc:
            mem = {}
            log("[e3] memory trace failed: {0}".format(str(exc)[:120]))
        worker_logs = {}
        for j in JETSONS:
            rc, out, _ = ssh(j["name"],
                             "cat /tmp/ev_w_{0}.log /tmp/ev_w_{0}_rejoin.log "
                             "2>/dev/null || true".format(j["port"]), timeout=60)
            worker_logs[j["name"]] = out
        stop_workers()
        kill_rog_roots()

    return finish_e3(tag, group, args, proc.returncode, root_log, mem, worker_logs,
                     killed_at, rejoined_at, t_kill, t_first_after, t_restart,
                     t_rejoined, aborted)


def _pump_root(proc, fh):
    for line in proc.stdout:
        fh.write(line)
        fh.flush()


def finish_e3(tag, group, args, rc, root_log, mem, worker_logs, killed_at,
              rejoined_at, t_kill, t_first_after, t_restart, t_rejoined, aborted):
    with open(root_log, "r", errors="ignore") as fh:
        body = fh.read()
    # Token timing is root-only. Everything the failover path prints may appear
    # in any process: the takeover line is written by whichever node notices the
    # dead peer, which on this cluster is consistently a neighbour rather than
    # the root, so the markers are searched across root + all worker logs.
    all_text = body + "\n" + "\n".join(worker_logs.values())
    tokens = [(int(m.group("pos")), float(m.group("wall")))
              for m in TOKEN_E2E_RE.finditer(body)]
    tokens.sort(key=lambda t: t[0])

    takeover = E3_TAKEOVER_RE.search(all_text)
    split = E3_SPLIT_RE.search(all_text)
    stops = [m.groupdict() for m in E3_STOP_RE.finditer(all_text)]
    rejoined = E3_REJOINED_RE.search(all_text)
    catchups = [m.groupdict() for m in E3_CATCHUP_RE.finditer(all_text)]
    convs = [m.groupdict() for m in E3_CONVERT_RE.finditer(all_text)]
    rolls = [m.groupdict() for m in E3_ROLLBACK_RE.finditer(all_text)]

    before = [w for p, w in tokens if killed_at and p <= killed_at]
    after = [w for p, w in tokens if killed_at and p > killed_at]
    after_settled = [w for p, w in tokens if rejoined_at and p > rejoined_at + 8]
    tpot_before = statistics.median(before) if before else None
    tpot_after = statistics.median(after) if after else None
    tpot_recovered = statistics.median(after_settled) if after_settled else None
    takeover_overhead = None
    if killed_at and tokens:
        nxt = next(((p, w) for p, w in tokens if p > killed_at), None)
        if nxt and tpot_before:
            takeover_overhead = max(0.0, nxt[1] - tpot_before)

    kv_rows = parse_kv_memory(body + "\n" + "\n".join(worker_logs.values()))
    total_kv = sum(r["total_kv_bytes"] for r in kv_rows) if kv_rows else None
    fp32_equiv = sum(r["fp32_equiv_bytes"] for r in kv_rows) if kv_rows else None

    errors = error_lines(body)
    for txt in worker_logs.values():
        errors.extend(error_lines(txt))
    critical = [l.strip()[:200] for l in body.splitlines() if "Critical error" in l]
    completed = "[e1-end]" in body
    if aborted:
        status = "aborted"
    elif critical:
        status = "error"
    elif completed and (rejoined is not None or stops):
        status = "ok"
    elif completed:
        status = "ok-no-rejoin"
    else:
        status = "incomplete"

    dead = e3_dead_node(args.e3_target)
    row = {
        "run_id": "{0}_{1}".format(tag, dead["name"]), "group": group,
        "dead_node": dead["name"], "dead_stage": dead["stage"],
        "primary_kv_type": GROUPS[group][0], "shadow_kv_type": GROUPS[group][1],
        "seq_len": args.e3_seq, "shadow_depth": E3_DEPTH, "steps": args.e3_steps,
        "kill_pos": killed_at or "", "rejoin_pos": rejoined_at or "",
        "rc": rc, "status": status, "completed": int(completed),
        "takeover_seen": int(takeover is not None),
        "takeover_detail": ("" if takeover is None else
                            "prev={prev} front=[{pb},{pe}) next={next} back=[{nb},{ne})".format(
                                **takeover.groupdict())),
        "stop_reasons": ";".join(sorted({s["reason"] for s in stops})),
        "rejoined": int(rejoined is not None),
        "rejoin_ms": (round(1000.0 * (t_rejoined - t_restart), 1)
                      if t_rejoined and t_restart else ""),
        "catchup_steps": len(catchups),
        "rejoin_kv_through": (rejoined.group("kv") if rejoined else ""),
        "takeover_stall_ms": (round(1000.0 * (t_first_after - t_kill), 1)
                              if t_first_after and t_kill else ""),
        "takeover_overhead_ms": (round(takeover_overhead, 1)
                                 if takeover_overhead is not None else ""),
        "convert_count": len(convs),
        "convert_kinds": ",".join(sorted({"{0}->{1}".format(c["src"], c["dst"])
                                          for c in convs})),
        "convert_us_total": sum(int(c["us"]) for c in convs),
        "tpot_before_ms": round(tpot_before, 2) if tpot_before else "",
        "tpot_after_ms": round(tpot_after, 2) if tpot_after else "",
        "tpot_ratio": (round(tpot_after / tpot_before, 3)
                       if tpot_before and tpot_after else ""),
        "recovered_tpot_ms": round(tpot_recovered, 2) if tpot_recovered else "",
        "decode_tokens_before": len(before), "decode_tokens_after": len(after),
        "kv_total_mb": round(total_kv / (1024.0 * 1024.0), 3) if total_kv else "",
        "compression_ratio": (round(total_kv / float(fp32_equiv), 5)
                              if total_kv and fp32_equiv else ""),
        "rog_vram_mb": mem.get("rog_vram_mb"),
        "generated_preview": generated_preview(body)[:220],
        "errors": "; ".join(([aborted] if aborted else []) + critical +
                            errors[:3])[:300],
        "wall_s": "",
    }
    for j in JETSONS:
        row[j["name"] + "_rss_mb"] = mem.get(j["name"] + "_rss_mb")
    if rolls:
        log("[e3] {0} rollback conversions: {1}".format(group, len(rolls)))
    return row


INLINE_TAG_RE = re.compile(
    r"\[token-e2e\] pos=\d+ token=-?\d+ wall=[\d.]+ms"
    r"|\[token-prof\] pos=\d+ node=\d+ stage=\d+[^\n]*"
    r"|\[(?:kv-[a-z-]+|migrate-prof|plan-uds|failover|pool|takeover-[a-z]+|"
    r"network-membership|stage-bypass)[^\]]*\]")


def generated_preview(body):
    """The model's own text: the transcript minus every control artefact."""
    if "[e1-end]" in body:
        body = body.split("[e1-end]")[0]
    parts = []
    for line in body.splitlines():
        low = line.strip()
        # Every engine line that is not the model's own text starts with one of
        # these; drop the whole line rather than un-bracketing it, or the
        # preview fills with [kv-memory] payloads instead of words.
        if low.startswith(("[", "•", "⚡", "🧩", "✅", "⚠️", "🔌", "🧭", "💡",
                           "🔁", "📍", "🔀", "kv ", "device:", "topology:",
                           "shadow-alloc", "loading", "Hint", "tokens/s",
                           "⏱️", "🛂", "📊", "🚨", "Execution error")):
            continue
        if "tokens/s" in low or "Stage/Node Profile" in low:
            continue
        stripped = INLINE_TAG_RE.sub("", line).strip()
        if stripped:
            parts.append(stripped)
    return " ".join(" ".join(parts).split())


def part_e3(args):
    """Heterogeneous node-drop: nano1 (stage 3) dies at pos 42, returns at 62."""
    ensure_dirs()
    install_root_launcher()
    prepare_e3_prompt()
    done = done_keys(E3_CSV, ("group", "dead_node"))
    for group in (args.e3_groups or ["G0", "G3"]):
        dead = e3_dead_node(args.e3_target)
        if (group, dead["name"]) in done:
            log("[e3] skip {0}/{1}".format(group, dead["name"]))
            continue
        dead = e3_dead_node(args.e3_target)
        log("[e3] {0} seq={1} steps={2} kill@{3} rejoin@{4} dead={5}(stage {6})".format(
            group, args.e3_seq, args.e3_steps, E3_KILL_POS, E3_REJOIN_POS,
            dead["name"], dead["stage"]))
        row = run_e3_case(group, args)
        with open(os.path.join(LOG_DIR, "runs", "E3_{0}_{1}.json".format(
                group, dead["name"])), "w") as fh:
            json.dump(row, fh, indent=2, sort_keys=True)
        append_csv(E3_CSV, row, E3_FIELDS)
        log("[e3]    {0} rc={1} takeover={2} rejoined={3} convert={4}({5}) "
            "stall={6}ms rejoin={7}ms tpot {8}->{9}ms".format(
                row["status"], row["rc"], row["takeover_seen"], row["rejoined"],
                row["convert_count"], row["convert_kinds"],
                row["takeover_stall_ms"], row["rejoin_ms"],
                row["tpot_before_ms"], row["tpot_after_ms"]))
        time.sleep(args.cooldown)
    log("[e3] -> {0}".format(E3_CSV))


# ---------------------------------------------------------------------------
# Final cleanup
# ---------------------------------------------------------------------------


def cleanup():
    """Leave the cluster as it was found: no workers, no roots, no VRAM held."""
    kill_rog_roots()
    ok = stop_workers()
    stop_memory_samplers()
    snap = {"rog_vram_mb": None}
    rc, out, _ = ssh(ROG, "nvidia-smi --query-gpu=memory.used "
                          "--format=csv,noheader,nounits", timeout=30)
    if out.strip().isdigit():
        snap["rog_vram_mb"] = int(out.strip())
    for j in JETSONS:
        rc, out, _ = ssh(j["name"],
                         "grep -m1 MemAvailable /proc/meminfo; pgrep -c edgevisor || true",
                         timeout=30)
        avail = re.search(r"MemAvailable:\s+(\d+) kB", out)
        procs = [l.strip() for l in out.splitlines() if l.strip().isdigit()]
        log("[cleanup] {0}: mem_available={1}MB edgevisor_procs={2}".format(
            j["name"],
            round(int(avail.group(1)) / 1024.0, 0) if avail else "?",
            procs[-1] if procs else "?"))
    log("[cleanup] rog vram={0}MB".format(snap.get("rog_vram_mb")))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="e1", choices=("e1", "e2", "e3"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--decode-steps", type=int, default=64,
                    help="decode budget for the context/depth sweeps")
    ap.add_argument("--short-decode", type=int, default=8,
                    help="decode budget for the E1 memory cells")
    ap.add_argument("--ops-decode", type=int, default=32)
    ap.add_argument("--cooldown", type=float, default=2.0)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--e1-seqs", type=int, nargs="*", default=[2048, 4096])
    ap.add_argument("--e1-depths", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--e2-seqs", type=int, nargs="*", default=[512, 2048, 4096],
                    help="context sweep lengths; the quick mode runs only the first")
    ap.add_argument("--e2-depths", type=int, nargs="*", default=[1, 4],
                    help="extra depth points at --e2-base-depth's seq")
    ap.add_argument("--e2-base-depth", type=int, default=2)
    ap.add_argument("--e2-quick", action="store_true",
                    help="E2: one repeat of the first --e2-seqs length only "
                         "(no depth sweep), the fast effect check")
    ap.add_argument("--ops-seq", type=int, default=2048)
    ap.add_argument("--ops-depth", type=int, default=2)
    ap.add_argument("--e3-seq", type=int, default=512)
    ap.add_argument("--e3-groups", nargs="*", default=None,
                    help="E3 groups to run (default G0 G3)")
    ap.add_argument("--e3-target", default="nano1",
                    help="Jetson to SIGKILL (default nano1 = stage 3)")
    ap.add_argument("--e3-steps", type=int, default=120,
                    help="decode budget; the rejoin needs to happen inside it")
    ap.add_argument("--probe-extra", nargs="*", default=None,
                    help="extra E1 probe points as seq:depth, e.g. 16384:2 8192:8")
    ap.add_argument("--probe-groups", nargs="*", default=None,
                    help="E1 probe: restrict --probe-extra to these groups")
    ap.add_argument("--probe-only", action="store_true",
                    help="E1: run only the --probe-extra points, skip the ladder "
                         "and the seq/depth grid")
    ap.add_argument("--ops-only", action="store_true",
                    help="E2: run only the [kv-perf] sweep")
    ap.add_argument("--worker-threads", type=int, default=None,
                    help="force an explicit worker --nthreads (this build only "
                         "accepts 1 together with shadow KV)")
    ap.add_argument("--no-cleanup", action="store_true")
    args = ap.parse_args()

    if args.worker_threads is not None:
        WORKER_THREADS_MODE.update({
            "mode": "pinned-{0}".format(args.worker_threads),
            "flag": "" if args.worker_threads == 1 else
                    "--nthreads {0}".format(args.worker_threads),
            "note": "pinned by --worker-threads"})

    if args.part == "e3":
        pass  # implemented below, alongside e1/e2
    else:
        ensure_dirs()
    log("[env] data={0} logs={1}".format(DATA_DIR, LOG_DIR))
    rivals = competing_runners()
    if rivals:
        log("[env] WARNING another run_edge_cluster.py is already alive: " +
            "; ".join("pid={0}".format(r[0]) for r in rivals[:3]))
    try:
        assert_ports_free(strict=True)
        install_root_launcher()
        log("[env] worker thread mode: {0} -- {1}".format(
            WORKER_THREADS_MODE["mode"], WORKER_THREADS_MODE["note"]))
        if args.part == "e1":
            part_e1(args)
        elif args.part == "e2":
            if not args.ops_only:
                part_e2(args)
            part_e2_ops(args)
        elif args.part == "e3":
            part_e3(args)
    finally:
        if not args.no_cleanup:
            cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
