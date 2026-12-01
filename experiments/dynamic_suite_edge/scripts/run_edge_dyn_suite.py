#!/usr/bin/env python3
"""Dynamic-PP activation and low-precision shadow-KV suite on the 5-node edge cluster.

Two studies share one driver because they share one cluster and one launch /
teardown discipline:

  Part 1  Bandwidth-adaptive dynamic PP activation (f32 <-> q80 per token)
    1A  real all-wired vs hybrid Wi-Fi, arms f32 / q80 / dynamic, 2 repeats
    1B  bandwidth-drop adaptation on the wired edge under
        EDGEVISOR_PP_SIM_LINK_SCHEDULE, per-token trace + Phase A/B/C TPOT

  Part 2  Low-precision shadow KV (primary f32, shadow f32 / q4 / q2)
    2A  KV bytes per node and summed, at several (seq, depth)
    2B  spare-budget sweep: how many redundant layers the planner covers
    2C  real stage-1 SIGKILL mid-sequence: takeover latency, convert cost,
        TPOT before/after, and post-takeover teacher-forced quality

Cluster geometry (fixed by the hardware, not by this file):

  rog   RTX 3060 6 GiB, Vulkan --gpu-index 1, CWD must be the repo so that
        ./src/nn/vulkan/*.spv resolves.
  nano2/nx1/nano1/nx2  Jetson Orin CUDA --gpu-index 0, /home/jetson/edgevisor_mpq

Process discipline
------------------
* Workers are started as::

      setsid sh -c 'echo $$ > /tmp/evd_w_<port>.pid; exec <bin> worker ...' \
          </dev/null >/tmp/evd_w_<port>.log 2>&1 &

  ``sh`` writes its own PID and then *replaces itself*, so the pid file names
  the exact process that owns the port. Teardown reads that PID, verifies the
  process is an edgevisor binary, and signals only that PID. ``pkill -x
  edgevisor`` is never used and never needed.
* Ports 32501..32504 are checked on the owning box before every cell, and rog's
  VRAM is checked between cells.
* Every CSV is keyed so a re-run skips finished rows instead of duplicating
  them; a sweep that dies halfway can be restarted.

Usage
-----
    python3 run_edge_dyn_suite.py --phase smoke
    python3 run_edge_dyn_suite.py --phase p1a
    python3 run_edge_dyn_suite.py --phase p1b
    python3 run_edge_dyn_suite.py --phase p2a
    python3 run_edge_dyn_suite.py --phase p2b
    python3 run_edge_dyn_suite.py --phase p2c
    python3 run_edge_dyn_suite.py --phase verify
    python3 run_edge_dyn_suite.py --phase cleanup
"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time

# ---------------------------------------------------------------------------
# SSH plumbing
# ---------------------------------------------------------------------------

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=4",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=/tmp/evd_ssh_%r@%h:%p",
    "-o", "ControlPersist=300",
]

PP_PORTS = [32501, 32502, 32503, 32504]
ROOT_PID_FILE = "/tmp/evd_root.pid"
SPARSE_TOOL = "/tmp/evd_make_sparse_model.py"
Q8_STAGE2_SPARSE = "/tmp/evd_qwen3_8b_stage2.m"

ALL_HOSTS = ["rog", "nano2", "nx1", "nano1", "nx2"]
JETSONS = ["nano2", "nx1", "nano1", "nx2"]

HERE = os.path.dirname(os.path.abspath(__file__))
SPARSE_TOOL_LOCAL = os.path.join(HERE, "make_sparse_model.py")
DATA_DIR = os.environ.get("EVD_DATA_DIR") or os.path.join(os.path.dirname(HERE), "data")
LOG_DIR = os.environ.get("EVD_LOG_DIR") or "/tmp/evd_edge_logs"
PROMPT_DIR = os.path.join(LOG_DIR, "prompts")

ROG_ROOT = {
    "host": "rog",
    "cwd": "/home/cc/EdgeVisor-mpq/EdgeVisor",
    "bin": "./edgevisor",
    "backend": "vulkan",
    "gpu": 1,
    "threads": "--nthreads 1",
}

# ---------------------------------------------------------------------------
# Cluster / model description
# ---------------------------------------------------------------------------

MODELS = {
    # rog root (Vulkan) -> nano2 -> nx1 -> nano1 -> nx2
    "llama3.2-3b": {
        "dim": 3072,
        "n_layers": 28,
        "ratios": "1@8*1@6*1@4*1@5*1@5",
        "stage_widths": [8, 6, 4, 5, 5],
        # Stage 1 is [8,14): six layers. 3 from stage 0 (the previous stage's
        # right boundary) + 3 from stage 2 (the next stage's left boundary)
        # covers it exactly, which is what a takeover needs.
        "cover_spec": "3,0;0,3;0,0;0,0",
        "model": ("/home/cc/models/llama3.2_3b_instruct_q40/"
                  "dllama_model_llama3.2-3b-instruct_q40.m"),
        "tokenizer": "/home/cc/models/llama3.1_instruct_q40/"
                     "dllama_tokenizer_llama_3_1.t",
        "tok_local": "tok_llama3.t",
        "root": dict(ROG_ROOT),
        "workers": [
            {"host": "nano2", "stage": 1, "port": 32501, "backend": "cuda", "gpu": 0},
            {"host": "nx1", "stage": 2, "port": 32502, "backend": "cuda", "gpu": 0},
            {"host": "nano1", "stage": 3, "port": 32503, "backend": "cuda", "gpu": 0},
            {"host": "nx2", "stage": 4, "port": 32504, "backend": "cuda", "gpu": 0},
        ],
        "nets": {
            # stage0<->1 stays on the 192.168.137.x wire; the other three hops
            # ride the 192.168.8.x Wi-Fi segment.
            "wired": ["192.168.137.16:32501", "192.168.137.13:32502",
                      "192.168.137.18:32503", "192.168.137.15:32504"],
            "hybrid_wifi": ["192.168.137.16:32501", "192.168.8.46:32502",
                            "192.168.8.53:32503", "192.168.8.23:32504"],
        },
        "perf": {"seq": 1024, "prefill": 256, "decode": 48},
        "adapt": {"seq": 1024, "prefill": 128, "decode": 48},
        "kv_mem": [(512, 1), (512, 2), (1024, 1), (1024, 2)],
        "kv_budgets": (1024, [512, 768, 1024, 1536, 2048]),
    },
    # nx1 root (CUDA) -> nx2 -> rog (Vulkan worker) -> nano1 -> nano2
    "qwen3-8b": {
        "dim": 4096,
        "n_layers": 36,
        "ratios": "1@10*1@10*1@8*1@4*1@4",
        "stage_widths": [10, 10, 8, 4, 4],
        # Stage 1 is [10,20): ten layers. rog (stage 2) has ~1.6 GiB of disk, so
        # it cannot hold the five layers a symmetric 5+5 cover needs. The cover
        # is therefore one-sided: stage 0 (the nx1 root, which holds the whole
        # model) keeps ten forward copies, exactly the width of the dead stage.
        "cover_spec": "10,0;0,0;0,0;0,0",
        "model": "/home/cc/models/qwen3_8b_q40/dllama_model_qwen3_8b_q40.m",
        "tokenizer": "/home/cc/models/qwen3_8b_q40/dllama_tokenizer_qwen3_8b_q40.t",
        "tok_local": "tok_qwen3_8b.t",
        "root": {
            "host": "nx1",
            "cwd": "/home/jetson",
            "bin": "/home/jetson/edgevisor_mpq",
            "backend": "cuda",
            "gpu": 0,
            "threads": "",
        },
        "workers": [
            {"host": "nx2", "stage": 1, "port": 32501, "backend": "cuda", "gpu": 0},
            {"host": "rog", "stage": 2, "port": 32502, "backend": "vulkan", "gpu": 1,
             "cwd": "/home/cc/EdgeVisor-mpq/EdgeVisor", "bin": "./edgevisor",
             "threads": "--nthreads 1",
             # rog keeps 2.7 GiB of disk against a 6.7 GB model, so it gets a
             # sparse, offset-exact replica of stage 2's layers built from nx1
             # over a read-only SFTP mount.
             "model_mount": {"source": "jetson@192.168.137.13",
                             "remote_dir": "/home/jetson/cc/models/qwen3_8b_q40",
                             "model_file": "dllama_model_qwen3_8b_q40.m"},
             # The redundant window is materialised too: a pinned depth or an
             # auto-placed copy puts stage-2's neighbours' layers on rog, and
             # those bytes have to exist at their real offsets or the loader
             # maps a hole. Stage 2 is [20,28); 3 layers per side covers the
             # 3-per-stage budget cap plus the 5+5 takeover cover.
             "sparse_model": {"path": Q8_STAGE2_SPARSE, "stage": 2,
                              "redundant": "17,18,19"}},
            {"host": "nano1", "stage": 3, "port": 32503, "backend": "cuda", "gpu": 0},
            {"host": "nano2", "stage": 4, "port": 32504, "backend": "cuda", "gpu": 0},
        ],
        "nets": {
            "wired": ["192.168.137.15:32501", "192.168.137.20:32502",
                      "192.168.137.18:32503", "192.168.137.16:32504"],
            "hybrid_wifi": ["192.168.8.23:32501", "192.168.8.49:32502",
                            "192.168.8.53:32503", "192.168.8.45:32504"],
        },
        "perf": {"seq": 1024, "prefill": 256, "decode": 48},
        "adapt": {"seq": 1024, "prefill": 128, "decode": 48},
        "kv_mem": [(512, 1), (512, 2), (1024, 1), (1024, 2)],
        "kv_budgets": (1024, [1024, 1536, 2048, 2560, 3072]),
    },
    # Same chain as qwen3-8b; the 11 GB model is already on all five nodes.
    "qwen3-14b": {
        "dim": 5120,
        "n_layers": 40,
        "ratios": "1@10*1@10*1@8*1@6*1@6",
        "stage_widths": [10, 10, 8, 6, 6],
        # Same one-sided cover as qwen3-8b, and for the same reason: 40 layers at
        # 190 MiB each do not fit rog's disk, while nx1 holds the whole model.
        "cover_spec": "10,0;0,0;0,0;0,0",
        "model": "/home/cc/models/qwen3_14b_q40/dllama_model_qwen3_14b_q40.m",
        "tokenizer": "/home/cc/models/qwen3_14b_q40/dllama_tokenizer_qwen3_14b_q40.t",
        "tok_local": "tok_qwen3_14b.t",
        "root": {
            "host": "nx1",
            "cwd": "/home/jetson",
            "bin": "/home/jetson/edgevisor_mpq",
            "backend": "cuda",
            "gpu": 0,
            "threads": "",
        },
        "workers": [
            {"host": "nx2", "stage": 1, "port": 32501, "backend": "cuda", "gpu": 0},
            {"host": "rog", "stage": 2, "port": 32502, "backend": "vulkan", "gpu": 1,
             "cwd": "/home/cc/EdgeVisor-mpq/EdgeVisor", "bin": "./edgevisor",
             "threads": "--nthreads 1"},
            {"host": "nano1", "stage": 3, "port": 32503, "backend": "cuda", "gpu": 0},
            {"host": "nano2", "stage": 4, "port": 32504, "backend": "cuda", "gpu": 0},
        ],
        "nets": {
            "wired": ["192.168.137.15:32501", "192.168.137.20:32502",
                      "192.168.137.18:32503", "192.168.137.16:32504"],
            "hybrid_wifi": ["192.168.8.23:32501", "192.168.8.49:32502",
                            "192.168.8.53:32503", "192.168.8.45:32504"],
        },
        "perf": {"seq": 512, "prefill": 128, "decode": 24},
        "adapt": {"seq": 1024, "prefill": 128, "decode": 48},
        "kv_mem": [(512, 1)],
        "kv_budgets": (512, [2048, 2560, 3072, 3584]),
        # Depth 1 is per-stage, not per-boundary: see depth_spec_for().
        "depth_specs": {1: "1,1;1,1;1,0;1,0"},
    },
}

ARMS = ("f32", "q80", "dynamic")
NETS = ("wired", "hybrid_wifi")
SHADOWS = ("f32", "q4", "q2")

# Kill position for the shadow-KV takeover, as a *sequence* position.
#   latency kind: 32 decode tokens past a 160-token prompt
#   quality kind: 8 tokens into the 64-token teacher-forced tail of a 257-token
#                 prompt, so every scored position after it was produced by the
#                 promoted shadow copy
TAKEOVER = {
    "llama3.2-3b": {"kill_pos": 192, "prompt_lat": 160, "decode": 72},
    "qwen3-8b": {"kill_pos": 192, "prompt_lat": 160, "decode": 72},
    "qwen3-14b": {"kill_pos": 128, "prompt_lat": 96, "decode": 64},
}
EVAL_LAST = 64
EVAL_WARM = 8

PERF_CSV = "edge_dyn_pp_perf.csv"
PERF_NODES_CSV = "edge_dyn_pp_perf_nodes.csv"
ADAPT_CSV = "edge_dyn_pp_adapt.csv"
TRACE_CSV = "edge_dyn_pp_trace.csv"
KV_MEM_CSV = "edge_shadow_kv_memory.csv"
KV_COV_CSV = "edge_shadow_kv_coverage.csv"
TAKEOVER_CSV = "edge_shadow_kv_takeover.csv"
CALIB_JSON = os.path.join(LOG_DIR, "prompt_calibration.json")

DEFAULT_REPEATS = 2

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def log(msg):
    sys.stdout.write("{0} {1}\n".format(time.strftime("%H:%M:%S"), msg))
    sys.stdout.flush()


def ensure_dirs():
    for path in (DATA_DIR, LOG_DIR, PROMPT_DIR):
        os.makedirs(path, exist_ok=True)


def ssh(host, remote_cmd, timeout=300):
    try:
        p = subprocess.run(["ssh"] + SSH_OPTS + [host, remote_cmd],
                           capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return 124, "", "ssh timeout after {0}s".format(timeout)
    return p.returncode, p.stdout, p.stderr


def ssh_many(jobs, timeout=90):
    """Run (host, cmd) pairs concurrently so a probe round is one RTT."""
    results = {}
    threads = []

    def go(host, cmd):
        results[host] = ssh(host, cmd, timeout=timeout)

    for host, cmd in jobs:
        t = threading.Thread(target=go, args=(host, cmd))
        t.start()
        threads.append((host, t))
    for host, t in threads:
        t.join(timeout=timeout + 20)
        results.setdefault(host, (124, "", "join timeout"))
    return results


def push_text(host, remote_path, text):
    local = os.path.join(LOG_DIR, "push_{0}".format(os.path.basename(remote_path)))
    with open(local, "w") as fh:
        fh.write(text)
    push_file(host, remote_path, local)


def push_file(host, remote_path, local_path):
    p = subprocess.run(["scp"] + SSH_OPTS + [local_path,
                                             "{0}:{1}".format(host, remote_path)],
                       capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError("scp to {0} failed: {1}".format(host, p.stderr[:300]))


def fnum(v, digits=3):
    if v is None or v == "":
        return ""
    try:
        return round(float(v), digits)
    except (TypeError, ValueError):
        return ""


def mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / float(len(vals)) if vals else None


def median(values):
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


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


def append_csv(path, row, fields):
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def read_csv(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def done_keys(path, fields, valid_key="n_tokens_total"):
    """Keys of rows that finished.

    A row whose run died (non-zero rc, or no decoded token) is deliberately not
    "done": the sweep has to retry it, and it has to be skippable by the same
    key once it succeeds.
    """
    out = set()
    for row in read_csv(path):
        if valid_key and row.get(valid_key) in ("", "0", None):
            continue
        if row.get("rc") not in (None, "", "0"):
            continue
        out.add(tuple(row.get(k, "") for k in fields))
    return out


def prune_invalid_rows(path, fields, valid_key="n_tokens_total"):
    """Drop failed rows so a re-run can fill them under the same key."""
    rows = read_csv(path)
    if not rows:
        return 0
    keep = [r for r in rows
            if (r.get(valid_key) not in ("", "0", None)
                and r.get("rc") in (None, "", "0"))]
    dropped = len(rows) - len(keep)
    if dropped:
        write_csv(path, keep, fields)
        log("[csv] pruned {0} failed rows from {1}".format(
            dropped, os.path.basename(path)))
    return dropped


def sha1(text):
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:16]


def text_prefix_agreement(a, b):
    n = min(len(a or ""), len(b or ""))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# ---------------------------------------------------------------------------
# Prompts: exact token counts from the engine's own tokenizer
# ---------------------------------------------------------------------------

sys.path.insert(0, HERE)
try:
    from ev_tok import Tokenizer as _EngineTokenizer
except ImportError:                                    # pragma: no cover
    _EngineTokenizer = None

CORPUS = (
    "A pipeline spreads one transformer over five devices, and every token has to "
    "cross all five before it can be read. The slowest stage sets the rhythm, so "
    "balance matters more than raw speed. When a device drops out, the surviving "
    "neighbours can only continue if they already hold a copy of the lost layers "
    "and the hidden state that went with them. Keeping such a copy costs memory, "
    "and on a rented accelerator memory is the scarce good. Engineers therefore "
    "compress the key and value cache that travels with each redundant layer, and "
    "they argue about which side of the pipe should carry the compressed copy. A "
    "quantised activation buys bandwidth: the same spare microseconds carry several "
    "times as much pipeline traffic when each element is packed into eight bits "
    "instead of thirty two. The price is arithmetic on the critical path, because "
    "a compressed activation has to be unpacked before the next stage can read it. "
    "This note measures both halves of that trade on a real heterogeneous cluster. "
    "It reports how much the wire shrinks, what the packing costs on each device, "
    "and what the compression buys in the time a client waits for the first token "
    "and in the steady spacing of the tokens that follow. Every figure below comes "
    "from a real run rather than an estimate, because the buffers a planner "
    "predicts and the buffers an allocator hands out are not always the same size. "
    "Repeated trials are interleaved so that a warm card cannot favour one "
    "configuration over another through clock drift alone. "
)


def format_chat(model_key, body):
    """The chat framing the engine adds; pre-formatting makes the python token
    count and the engine token count identical."""
    if model_key.startswith("qwen3"):
        return ("<|im_start|>user\n" + body + "<|im_end|>\n"
                "<|im_start|>assistant\n")
    return ("<|start_header_id|>user<|end_header_id|>\n\n" + body +
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


_TOKENIZERS = {}


def local_tokenizer(model_key):
    if _EngineTokenizer is None:
        raise RuntimeError("ev_tok.py is missing next to this script")
    path = os.path.join(HERE, MODELS[model_key]["tok_local"])
    if model_key not in _TOKENIZERS:
        _TOKENIZERS[model_key] = _EngineTokenizer(path)
    return _TOKENIZERS[model_key]


def prompt_for_tokens(model_key, total_tokens):
    """A prompt the engine tokenizes to exactly `total_tokens` tokens.

    The corpus is cut on token boundaries rather than by a chars/token estimate,
    so no calibration run is spent and every arm of a cell sees byte-identical
    input. Total tokens are monotone in the body length but not strictly
    step-by-step, so a bisect localises the answer and a short local scan finds
    the exact cut.
    """
    tok = local_tokenizer(model_key)
    ids = tok.encode(CORPUS)
    cache = {}

    def total_for(n):
        if n not in cache:
            text = tok.decode_tokens(ids[:n]).strip()
            wrapped = format_chat(model_key, text)
            cache[n] = (len(tok.encode(wrapped)), wrapped)
        return cache[n]

    lo, hi = 4, len(ids)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        total, wrapped = total_for(mid)
        if total == total_tokens:
            return wrapped
        if total < total_tokens:
            if best is None or total > best[0]:
                best = (total, wrapped)
            lo = mid + 1
        else:
            hi = mid - 1
    start = max(4, hi - 16)
    for n in range(start, min(len(ids), hi + 48) + 1):
        total, wrapped = total_for(n)
        if total == total_tokens:
            return wrapped
    raise RuntimeError("no cut yields exactly {0} tokens for {1} (best {2})".format(
        total_tokens, model_key, best[0] if best else "?"))


def prompt_remote_path(tag):
    return "/tmp/evd_prompt_{0}.txt".format(tag)


def prepare_prompt(model, model_key, name, total_tokens):
    text = prompt_for_tokens(model_key, total_tokens)
    remote = prompt_remote_path(name)
    push_text(model["root"]["host"], remote, text)
    return remote, text


# ---------------------------------------------------------------------------
# Ports, PIDs, VRAM
# ---------------------------------------------------------------------------


def assert_ports_free(model):
    jobs = [(w["host"], "ss -ltn 2>/dev/null | grep -F ':{0} ' || true".format(w["port"]))
            for w in model["workers"]]
    out = ssh_many(jobs, timeout=40)
    problems = []
    for w in model["workers"]:
        rc, text, _ = out.get(w["host"], (1, "", ""))
        if (text or "").strip():
            m = re.search(r"pid=(\d+)", text)
            problems.append("{0}:{1} busy (pid={2})".format(
                w["host"], w["port"], m.group(1) if m else "?"))
    if problems:
        raise RuntimeError("experiment ports occupied: " + "; ".join(problems))


def port_listening(host, port):
    rc, out, _ = ssh(host, "ss -ltn 2>/dev/null | grep -cF ':{0} ' || true".format(port),
                     timeout=25)
    txt = (out or "").strip()
    return bool(txt) and txt.isdigit() and int(txt) > 0


# The pid file is read, its emptiness is checked, and the target is verified to
# be an edgevisor process before it is signalled. That is what keeps an empty
# file from expanding to `kill -TERM 0`.
KILL_TPL = (
    "P=$(cat {pid} 2>/dev/null); "
    "if [ -n \"$P\" ] && ps -p \"$P\" -o args= 2>/dev/null | grep -q edgevisor; then "
    "kill -{sig} \"$P\" 2>/dev/null; echo killed=$P; "
    "elif [ -n \"$P\" ]; then echo stale=$P; else echo empty; fi; true"
)


def kill_by_pidfile(host, pid_file, sig="TERM"):
    return ssh(host, KILL_TPL.format(pid=pid_file, sig=sig), timeout=40)


def pid_of(host, pid_file):
    rc, out, _ = ssh(host, "cat {0} 2>/dev/null || true".format(pid_file), timeout=25)
    out = (out or "").strip()
    return int(out) if out.isdigit() else None


def alive(host, pid):
    rc, out, _ = ssh(host, "kill -0 {0} 2>/dev/null && echo alive || echo gone".format(pid),
                     timeout=25)
    return "alive" in (out or "")


def vram_used_mib(host="rog"):
    rc, out, _ = ssh(host, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits "
                           "2>/dev/null | head -1", timeout=30)
    txt = (out or "").strip()
    return int(txt) if txt.isdigit() else None


def worker_pid_file(port):
    return "/tmp/evd_w_{0}.pid".format(port)


def worker_log_file(port):
    return "/tmp/evd_w_{0}.log".format(port)


# ---------------------------------------------------------------------------
# Sparse replica for a disk-tight worker (rog, Qwen3 8B stage 2)
# ---------------------------------------------------------------------------

GVFS_RUN_DIR = "/run/user/1000/gvfs"


def gvfs_mount_path(source, remote_dir):
    local, _, host = source.rpartition("@")
    return "{0}/sftp:host={1},user={2}{3}".format(GVFS_RUN_DIR, host, local, remote_dir)


def ensure_model_mount(w):
    mm = w.get("model_mount")
    if not mm:
        return None
    mount = gvfs_mount_path(mm["source"], mm["remote_dir"])
    model = "{0}/{1}".format(mount, mm["model_file"])
    probe = ("export XDG_RUNTIME_DIR=/run/user/1000; "
             "if [ -r {model} ]; then echo MOUNTED; else "
             "gio mount 'sftp://{src}/' >/dev/null 2>&1; sleep 1; "
             "[ -r {model} ] && echo MOUNTED || echo FAILED; fi").format(
                 model=shlex.quote(model), src=mm["source"])
    rc, out, err = ssh(w["host"], probe, timeout=120)
    if "MOUNTED" not in (out or ""):
        raise RuntimeError("cannot mount {0}:{1} on {2} (rc={3}): {4}".format(
            mm["source"], mm["remote_dir"], w["host"], rc,
            ((out or "") + (err or ""))[:300]))
    return {"model": model, "mount": mount}


def ensure_sparse_model(w, model):
    """Give a disk-tight worker a local, offset-exact subset of the weights."""
    spec = w.get("sparse_model")
    if not spec:
        return None
    mount = ensure_model_mount(w)
    if mount is None:
        raise RuntimeError("sparse model needs a source mount")
    dst = spec["path"]
    stamp = dst + ".done"
    rc, out, _ = ssh(w["host"], "if [ -f {0} ] && [ -f {1} ]; then echo READY; "
                                "else echo MISSING; fi".format(
                                    shlex.quote(stamp), shlex.quote(dst)), timeout=60)
    if "READY" in (out or ""):
        log("[sparse] {0}: {1} already built".format(w["host"], dst))
        return dst
    if not os.path.exists(SPARSE_TOOL_LOCAL):
        raise RuntimeError("missing sparse tool {0}".format(SPARSE_TOOL_LOCAL))
    push_file(w["host"], SPARSE_TOOL, SPARSE_TOOL_LOCAL)
    cmd = ("cd /tmp && python3 {tool} --src {src} --dst {dst} --stage {stage} "
           "--ratios {ratios}{extra} && touch {stamp}").format(
               tool=SPARSE_TOOL, src=shlex.quote(mount["model"]),
               dst=shlex.quote(dst), stage=spec["stage"],
               ratios=shlex.quote(model["ratios"]),
               extra=(" --redundant " + shlex.quote(spec["redundant"]))
               if spec.get("redundant") else "",
               stamp=shlex.quote(stamp))
    log("[sparse] {0}: building {1} (stage {2} layers only)".format(
        w["host"], dst, spec["stage"]))
    rc, out, err = ssh(w["host"], cmd, timeout=3600)
    if rc != 0:
        raise RuntimeError("sparse build failed on {0}: {1}".format(
            w["host"], ((out or "") + (err or ""))[-400:]))
    for line in (out or "").splitlines()[:2]:
        log("[sparse]   " + line.strip())
    return dst


def unmount_model_mount(w):
    mm = w.get("model_mount")
    if not mm:
        return
    mount = gvfs_mount_path(mm["source"], mm["remote_dir"])
    ssh(w["host"], "export XDG_RUNTIME_DIR=/run/user/1000; "
                   "gio mount -u {0} >/dev/null 2>&1; true".format(shlex.quote(mount)),
        timeout=60)


# ---------------------------------------------------------------------------
# Worker launch / teardown
# ---------------------------------------------------------------------------


def sh_quote_inner(text):
    """Quote for the single-quoted sh -c body (no bare single quotes survive)."""
    return text.replace("'", "'\\''")


def worker_launch_cmd(w, extra_env=None, model_path=None):
    """Start one worker, recording the exact PID of the process that listens.

    ``setsid sh -c 'echo $$ > pid; exec <bin> worker ...'`` is what makes the
    PID honest: sh writes its own PID and then *replaces itself* with the
    binary, so the file names the process that owns the port. setsid keeps the
    worker in its own session, so no later signal can reach the caller's group.
    """
    port = w["port"]
    parts = ["echo $$ > {0}".format(worker_pid_file(port))]
    for k, v in (extra_env or {}).items():
        parts.append("export {0}={1}".format(k, shlex.quote(str(v))))
    if w.get("cwd"):
        parts.append("cd {0}".format(w["cwd"]))
    parts.append("exec {bin} worker --backend {backend} --gpu-index {gpu} "
                 "--port {port}{threads}{model}".format(
                     bin=w.get("bin", "/home/jetson/edgevisor_mpq"),
                     backend=w.get("backend", "cuda"),
                     gpu=w.get("gpu", 0),
                     port=port,
                     threads=(" " + w["threads"]) if w.get("threads") else "",
                     model=(" --model " + shlex.quote(model_path)) if model_path else ""))
    inner = sh_quote_inner("; ".join(parts))
    return ("setsid sh -c '{0}' </dev/null >{1} 2>&1 &".format(
        inner, worker_log_file(port)))


def port_owner_pid(host, port):
    """The PID listening on `port`, or None.

    ``ss -ltnp`` names the owner as ``users:(("edgevisor_mpq",pid=123,fd=7))``.
    Reading the PID from the socket rather than from a pid file is what makes a
    stale listener impossible to confuse with the worker this cell just started.
    """
    rc, out, _ = ssh(host, "ss -ltnp 2>/dev/null | grep -F ':{0} ' || true".format(port),
                     timeout=25)
    m = re.search(r"pid=(\d+)", out or "")
    return int(m.group(1)) if m else None


def reap_stale_worker(w):
    """Kill a leftover edgevisor that still owns this cell's port.

    Only a PID that (a) holds the socket and (b) is an edgevisor process whose
    own arguments name this exact port is signalled, so a recycled or unrelated
    pid can never be hit. `pkill` is never used.
    """
    pid = port_owner_pid(w["host"], w["port"])
    if pid is None:
        return None
    rc, out, _ = ssh(
        w["host"],
        "if ps -p {pid} -o args= 2>/dev/null | grep -q 'edgevisor.*--port {port}'; "
        "then kill -9 {pid} 2>/dev/null; echo killed={pid}; "
        "else echo not-ours; fi".format(pid=pid, port=w["port"]), timeout=40)
    log("[reap] {0}:{1} pid={2} -> {3}".format(
        w["host"], w["port"], pid, (out or "").strip()))
    return pid if "killed" in (out or "") else None


def start_workers(model, extra_env=None):
    """Start four workers on ports that are proven free first.

    A leftover listener from an earlier cell would silently accept the root's
    connection with the previous cell's flags, so every port is checked free and
    any verified leftover is reaped before a single worker is launched. Without
    this, "listening + a pid file" is not evidence that the process answering is
    the one this cell started.
    """
    jobs = [(w["host"], "ss -ltn 2>/dev/null | grep -cF ':{0} ' || true".format(w["port"]))
            for w in model["workers"]]
    out = ssh_many(jobs, timeout=40)
    stale = [w for w in model["workers"]
             if (out.get(w["host"], (1, "0"))[1] or "").strip() not in ("", "0")]
    if stale:
        log("[workers] reaping leftover listeners on " + ", ".join(
            "{0}:{1}".format(w["host"], w["port"]) for w in stale))
        threads = []
        for w in stale:
            t = threading.Thread(target=reap_stale_worker, args=(w,))
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=60)
        deadline = time.time() + 60
        while time.time() < deadline:
            out = ssh_many([(w["host"],
                             "ss -ltn 2>/dev/null | grep -cF ':{0} ' || true".format(w["port"]))
                            for w in stale], timeout=40)
            if all((out.get(w["host"], (1, "0"))[1] or "").strip() in ("", "0")
                   for w in stale):
                break
            time.sleep(1.5)
    failures = []
    threads = []

    def go(w):
        local = ensure_sparse_model(w, model)
        mount = ensure_model_mount(w) if not local else None
        model_path = local or (mount["model"] if mount else None)
        rc, _, err = ssh(w["host"], worker_launch_cmd(w, extra_env, model_path),
                         timeout=60)
        if rc != 0:
            failures.append("{0}: {1}".format(w["host"], err[:200]))

    for w in model["workers"]:
        t = threading.Thread(target=go, args=(w,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join(timeout=180)
    if failures:
        raise RuntimeError("worker launch failed: " + "; ".join(failures))

    deadline = time.time() + 300
    pending = {w["host"]: w for w in model["workers"]}
    while pending and time.time() < deadline:
        jobs = [(host, "ss -ltnp 2>/dev/null | grep -F ':{0} '; cat {1} 2>/dev/null || true"
                 .format(pending[host]["port"], worker_pid_file(pending[host]["port"])))
                for host in pending]
        out = ssh_many(jobs, timeout=40)
        for host in list(pending):
            rc, text, _ = out.get(host, (1, "", ""))
            lines = [p.strip() for p in (text or "").strip().splitlines() if p.strip()]
            m = re.search(r"pid=(\d+)", text or "")
            owner = int(m.group(1)) if m else None
            recorded = next((int(x) for x in lines if x.isdigit()), None)
            if owner is not None and recorded is not None and owner == recorded:
                del pending[host]
        if pending:
            time.sleep(1.5)
    if pending:
        details = []
        for host in pending:
            w = pending[host]
            rc, tail, _ = ssh(host, "tail -4 {0} 2>/dev/null || true".format(
                worker_log_file(w["port"])), timeout=30)
            details.append("{0}: {1}".format(host, (tail or "").strip()[:220]))
        stop_workers(model)
        raise RuntimeError("workers never listened: " + " | ".join(details))
    log("[workers] listening: " + ", ".join(
        "{0}:{1}".format(w["host"], w["port"]) for w in model["workers"]))


def stop_workers(model, verify=True):
    """Kill exactly the PIDs this driver started, then verify the ports.

    A pid file is deleted only once its process is confirmed gone. Deleting it
    while a listener survives would orphan that listener with no record of its
    PID, and the next cell's root would then talk to a worker carrying the
    previous cell's bootstrap -- which shows up as an unexplained "Socket
    offline" at startup. Should a worker outlive its own pid file anyway, the
    socket owner is reaped by verified PID rather than by name.
    """
    for w in model["workers"]:
        kill_by_pidfile(w["host"], worker_pid_file(w["port"]), "TERM")
    time.sleep(1.5)
    for w in model["workers"]:
        kill_by_pidfile(w["host"], worker_pid_file(w["port"]), "KILL")
    if not verify:
        return True
    deadline = time.time() + 60
    leftover = []
    while time.time() < deadline:
        jobs = [(w["host"], "ss -ltn 2>/dev/null | grep -cF ':{0} ' || true".format(w["port"]))
                for w in model["workers"]]
        out = ssh_many(jobs, timeout=40)
        leftover = []
        for w in model["workers"]:
            rc, text, _ = out.get(w["host"], (1, "0", ""))
            if (text or "").strip() not in ("", "0"):
                leftover.append(w)
        if not leftover:
            break
        time.sleep(1.5)
    if leftover:
        log("[teardown] WARNING still listening: {0}; reaping by socket owner".format(
            [(w["host"], w["port"]) for w in leftover]))
        threads = []
        for w in leftover:
            t = threading.Thread(target=reap_stale_worker, args=(w,))
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=60)
        time.sleep(1.0)
        left = [w for w in leftover
                if (ssh(w["host"],
                        "ss -ltn 2>/dev/null | grep -cF ':{0} ' || true".format(
                            w["port"]), timeout=25)[1] or "").strip() not in ("", "0")]
        for w in leftover:
            if w not in left:
                ssh(w["host"], "rm -f {0}".format(worker_pid_file(w["port"])), timeout=25)
        if left:
            log("[teardown] WARNING unreaped: {0}".format(
                [(w["host"], w["port"]) for w in left]))
            return False
    for w in model["workers"]:
        ssh(w["host"], "rm -f {0}".format(worker_pid_file(w["port"])), timeout=25)
    return True


def kill_root(model):
    host = model["root"]["host"]
    kill_by_pidfile(host, ROOT_PID_FILE, "TERM")
    pid = pid_of(host, ROOT_PID_FILE)
    if pid:
        deadline = time.time() + 20
        while time.time() < deadline and alive(host, pid):
            time.sleep(0.5)
        if alive(host, pid):
            kill_by_pidfile(host, ROOT_PID_FILE, "KILL")
    ssh(host, "rm -f {0}".format(ROOT_PID_FILE), timeout=25)


# ---------------------------------------------------------------------------
# Root launch: one streaming `edgevisor inference` per cell
# ---------------------------------------------------------------------------


class RootRun:
    def __init__(self, tag, host=""):
        self.tag = tag
        self.host = host
        self.rc = None
        self.wall_s = None
        self.log_path = None
        self.lines = []
        self.t_first_token = None
        self.error = ""
        self.killed_at = None
        self.t_kill = None
        self.t_resume = None
        self._lock = threading.Lock()
        self._proc = None
        self._done = threading.Event()

    @property
    def text(self):
        with self._lock:
            return "\n".join(self.lines)

    def positions(self):
        return [(int(m.group("pos")), float(m.group("wall")))
                for m in TOKEN_E2E_RE.finditer(self.text)]

    def max_pos(self):
        pos = self.positions()
        return max(p for p, _ in pos) if pos else -1

    def wait_position(self, target, timeout=900.0, poll=0.15):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.max_pos() >= target:
                return self.max_pos()
            if self._done.is_set():
                return self.max_pos()
            time.sleep(poll)
        return self.max_pos()

    def wait_any(self, needles, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            body = self.text
            for needle in needles:
                if needle in body:
                    return needle
            if self._done.is_set():
                break
            time.sleep(0.2)
        return ""


def launch_root(model, remote_cmd, tag):
    res = RootRun(tag, model["root"]["host"])
    res.log_path = os.path.join(LOG_DIR, tag + ".root.log")
    log("[run] {0} -> {1}".format(tag, res.host))
    t0 = time.monotonic()
    fh = open(res.log_path, "w")
    proc = subprocess.Popen(["ssh"] + SSH_OPTS + [res.host, remote_cmd],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, start_new_session=True,
                            encoding="utf-8", errors="replace")
    res._proc = proc

    def pump():
        try:
            for line in proc.stdout:
                now = time.monotonic()
                fh.write(line)
                fh.flush()
                clean = line.rstrip("\n")
                with res._lock:
                    res.lines.append(clean)
                    if res.t_first_token is None and "[token-e2e]" in clean:
                        res.t_first_token = now - t0
        finally:
            fh.close()
            res._done.set()

    th = threading.Thread(target=pump)
    th.start()
    res._thread = th
    res._t0 = t0
    return res


def finish_root(res, timeout=5400):
    try:
        res._proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        res.error = (res.error + " root did not exit within {0}s".format(timeout)).strip()
        try:
            os.killpg(os.getpgid(res._proc.pid), 9)
        except OSError:
            res._proc.kill()
        try:
            res._proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
    res._thread.join(timeout=120)
    res.rc = res._proc.returncode
    res.wall_s = time.monotonic() - res._t0
    with open(res.log_path, "a") as fh:
        fh.write("\n[driver] rc={0} wall_s={1:.1f} error={2}\n".format(
            res.rc, res.wall_s, res.error or "-"))
    return res


def run_root(model, remote_cmd, tag, timeout=5400):
    return finish_root(launch_root(model, remote_cmd, tag), timeout=timeout)


def fetch_worker_logs(model):
    out = {}
    for w in model["workers"]:
        rc, text, _ = ssh(w["host"], "cat {0} 2>/dev/null || true".format(
            worker_log_file(w["port"])), timeout=60)
        out[w["host"]] = text or ""
    return out


def root_remote_cmd(model, prompt_remote, seq, steps, arm, net, extra_flags="",
                    envs=None, ratios=None, sampling="1"):
    """The one-line remote command for a root cell.

    The remote shell writes its own PID and then ``exec``s the binary, so the
    pid file names the exact process even though the output is streamed back
    through ssh.
    """
    root = model["root"]
    env_pairs = dict(envs or {})
    env_pairs.setdefault("EDGEVISOR_IGNORE_EOS", "1")
    env_pairs.setdefault("EDGEVISOR_TOKEN_TIMING_PRINT", "1")
    env_pairs.setdefault("EDGEVISOR_MICROBATCH_TRACE", "1")
    env_pairs.setdefault("EDGEVISOR_MICROBATCH_RUN_ID", "evd")
    env_prefix = " ".join("{0}={1}".format(k, shlex.quote(str(v)))
                          for k, v in sorted(env_pairs.items()))
    workers = " ".join(model["nets"][net])
    parts = [
        "cd {0} &&".format(shlex.quote(root["cwd"])),
        "echo $$ > {0} &&".format(ROOT_PID_FILE),
        "exec env {0} stdbuf -oL -eL {1} inference".format(env_prefix, root["bin"]),
        "--model {0}".format(shlex.quote(model["model"])),
        "--tokenizer {0}".format(shlex.quote(model["tokenizer"])),
        "--prompt \"$(cat {0})\"".format(prompt_remote),
        "--steps {0}".format(steps),
        "--ratios {0}".format(shlex.quote(ratios or model["ratios"])),
        "--workers {0}".format(workers),
        "--gpu-index {0}".format(root["gpu"]),
        "--backend {0}".format(root["backend"]),
        root.get("threads", ""),
        "--max-seq-len {0}".format(seq),
        "--buffer-float-type q80",
        "--pp-float-type {0}".format(arm),
        "--temperature 0",
        "--seed 42",
        "--last-stage-sampling {0}".format(sampling),
        "--benchmark",
        extra_flags or "",
    ]
    return " ".join(p for p in parts if p.strip())


def preflight_net(model, net):
    """Check that every Wi-Fi hop the chain will dial is reachable."""
    if net == "wired":
        return True
    addrs = model["nets"][net]
    chain = [model["root"]["host"]] + [w["host"] for w in model["workers"]]
    problems = []
    for i, addr in enumerate(addrs):
        ip = addr.split(":")[0]
        src = chain[i]
        if ip.startswith("192.168.137."):
            continue
        rc, out, _ = ssh(src, "ping -c 2 -W 2 {0} 2>&1 | tail -2".format(ip), timeout=40)
        ok = " 0% packet loss" in (out or "")
        log("[preflight] {0} -> {1} ({2}) {3}".format(
            src, ip, net, "ok" if ok else "FAIL"))
        if not ok:
            problems.append("{0}->{1}".format(src, ip))
    if problems:
        raise RuntimeError("hybrid Wi-Fi hops unreachable: " + ", ".join(problems))
    return True


def run_cell(model, net, arm, seq, steps, prompt_remote, tag, extra_flags="",
             worker_env=None, root_env=None, timeout=5400, ratios=None,
             sampling="1"):
    """One measurement cell: clean cluster, four workers, one root, teardown.

    A leftover worker from an interrupted cell is reaped rather than treated as
    a fatal error: the whole point of the reaping is that only verified PIDs are
    signalled, so a sweep can recover from a stray listener without a human.
    """
    kill_root(model)
    stop_workers(model, verify=False)
    preflight_net(model, net)
    start_workers(model, worker_env)
    try:
        cmd = root_remote_cmd(model, prompt_remote, seq, steps, arm, net,
                              extra_flags=extra_flags, envs=root_env,
                              ratios=ratios, sampling=sampling)
        res = run_root(model, cmd, tag, timeout=timeout)
    finally:
        wlogs = fetch_worker_logs(model)
        kill_root(model)
        stop_workers(model)
    return res, wlogs


# ---------------------------------------------------------------------------
# Parsers (field-compatible with the Q80 PP suite)
# ---------------------------------------------------------------------------

TOKEN_E2E_RE = re.compile(
    r"\[token-e2e\] pos=(?P<pos>\d+) token=(?P<token>-?\d+) wall=(?P<wall>[\d.]+)ms")

PP_COMM_RE = re.compile(
    r"\[pp-comm\] role=(?P<role>\w+) node=(?P<node>\d+) pp_float_type=(?P<type>\S+) "
    r"wire_bytes_per_tok=(?P<wire>\d+) fp32_bytes_per_tok=(?P<fp32>\d+) "
    r"send_calls=(?P<send_calls>\d+) send_wire_bytes=(?P<send_bytes>\d+) "
    r"recv_calls=(?P<recv_calls>\d+) recv_wire_bytes=(?P<recv_bytes>\d+)")

PP_DYN_RE = re.compile(
    r"\[pp-dynamic-summary\] role=(?P<role>\w+) node=(?P<node>\d+) "
    r"bw_low_mbps=(?P<low>[\d.]+) bw_high_mbps=(?P<high>[\d.]+) "
    r"ewma_mbps=(?P<ewma>[\d.]+) last_sample_mbps=(?P<last>[\d.]+) "
    r"rtt_us=(?P<rtt>[\d.]+) samples=(?P<samples>\d+) "
    r"f32_sends=(?P<f32s>\d+) q80_sends=(?P<q80s>\d+) "
    r"f32_recvs=(?P<f32r>\d+) q80_recvs=(?P<q80r>\d+) "
    r"down_switches=(?P<down>\d+) up_switches=(?P<up>\d+) "
    r"f32_wire_bytes=(?P<f32b>\d+) q80_wire_bytes=(?P<q80b>\d+) "
    r"wire_mode=(?P<mode>\w+) send_calls=(?P<sc>\d+) recv_calls=(?P<rc>\d+)")

PP_DYN_SAMPLE_RE = re.compile(
    r"\[pp-dynamic-sample\] pos=(?P<pos>\d+) wire=(?P<wire>\w+) "
    r"wall_mbps=(?P<wall>[\d.]+) tcp_mbps=(?P<tcp>[\d.]+) sim_mbps=(?P<sim>[\d.]+) "
    r"sample_mbps=(?P<sample>[\d.]+) bytes=(?P<bytes>\d+) "
    r"elapsed_us=(?P<elapsed>[\d.]+) rtt_us=(?P<rtt>[\d.]+)")

PP_DYN_SWITCH_RE = re.compile(
    r"\[pp-dynamic\] pos=(?P<pos>\d+) switch=(?P<frm>\w+)->(?P<to>\w+) "
    r"bw_mbps=(?P<bw>[\d.]+) ewma_mbps=(?P<ewma>[\d.]+) rtt_us=(?P<rtt>[\d.]+)")

KV_MEM_RE = re.compile(
    r"\[kv-memory\] role=(?P<role>\w+) node=(?P<node>\d+) "
    r"primary_kv_bytes=(?P<primary>\d+) shadow_kv_bytes=(?P<shadow>\d+) "
    r"meta_and_residual_bytes=(?P<meta>\d+) temp_scratch_bytes=(?P<scratch>\d+) "
    r"total_kv_bytes=(?P<total>\d+) fp32_equiv_bytes=(?P<fp32>\d+) "
    r"compression_ratio=(?P<ratio>[\d.]+) device_vram_delta_bytes=(?P<delta>\d+)")

MB_TRACE_RE = re.compile(
    r"\[mb-trace\] run_id=\S+ phase=prefill microbatch_id=(?P<mb>\d+) "
    r"token_start=(?P<ts>\d+) token_end=(?P<te>\d+) logical_position=(?P<pos>\d+) "
    r"batch_size=(?P<bs>\d+) stage_id=(?P<stage>\d+) node_id=(?P<node>\d+) "
    r"forward_wall_us=(?P<fwd>\d+) exec_us=(?P<exec>\d+) sync_us=(?P<sync>\d+)")

STAGE_PROFILE_RE = re.compile(
    r"Stage (\d+) Node (\d+): per-fwd total=\s*([\d.]+) ms \(exec=\s*([\d.]+) "
    r"sync=\s*([\d.]+) bubble=\s*([\d.]+)\) \| per-tok total=\s*([\d.]+) ms "
    r"\(exec=\s*([\d.]+) sync=\s*([\d.]+) bubble=\s*([\d.]+)\) \| "
    r"bubbleSeg=(\d+) bubbleOps=(\d+) fwd=(\d+) tok=(\d+)")

SYNC_FWD_RE = re.compile(
    r"sync/fwd: ppSend=\s*([\d.]+) ppRecv=\s*([\d.]+) rootWait=\s*([\d.]+) "
    r"logits=\s*([\d.]+) other=\s*([\d.]+) ms.*bubbleDrain/fwd=\s*([\d.]+) ms "
    r"complete=(\d+)/(\d+) skippedSyncs=(\d+)")

PPL_HEADER_RE = re.compile(
    r"\[ppl-eval\] teacher_forced_last=(\d+) split_pos=(\d+) prompt_tokens=(\d+)")
PPL_SUMMARY_RE = re.compile(
    r"\[ppl-eval\] tokens=(\d+) mean_nll=([\d.]+) ppl=([\d.]+)")

TAKEOVER_RE = re.compile(
    r"\[failover\] takeover deadNode=(?P<dead>\d+) stage=(?P<stage>\d+) "
    r"prev=(?P<prev>\d+) layers=\[(?P<pb>\d+),(?P<pe>\d+)\) "
    r"next=(?P<next>\d+) layers=\[(?P<nb>\d+),(?P<ne>\d+)\) myNode=(?P<my>\d+)")
FAILOVER_STOP_RE = re.compile(
    r"\[failover\] stop deadNode=(?P<dead>\d+) stage=(?P<stage>\d+) "
    r"layers=\[(?P<sb>\d+),(?P<se>\d+)\) prefix=(?P<prefix>\d+) "
    r"suffix=(?P<suffix>\d+) reason=(?P<reason>[\w-]+)")
KV_TAKEOVER_CONVERT_RE = re.compile(
    r"\[kv-takeover-convert\] node=(?P<node>\d+) layer=(?P<layer>\d+) "
    r"(?P<src>\w+) -> (?P<dst>\w+) filled=(?P<filled>\d+) "
    r"convert_us=(?P<us>\d+) status=(?P<status>\w+)")
KV_CONVERT_RE = re.compile(
    r"\[kv-convert\] node=(?P<node>\d+) seg=(?P<seg>\d+) layer=(?P<layer>\d+) "
    r"(?P<src>\w+) -> (?P<dst>\w+)[^\n]*?us=(?P<us>\d+)")
REDUNDANCY_RE = re.compile(r"^redundancy:\s*(\S+)\s*$", re.M)
SHADOW_EQUAL_RE = re.compile(r"^shadow-equal:\s*(\S+)\s*$", re.M)
SHADOW_CAP_RE = re.compile(r"^shadow-cap:(.*)$", re.M)
SHADOW_CAP_MIXED_RE = re.compile(r"^shadow-cap-mixed:(.*)$", re.M)
MATERIALIZATION_RE = re.compile(r"\[Materialization\] total_redundant_layers=(\d+)")

BAD_PATTERNS = ("critical error", "out of memory", "bad_alloc", "std::bad_alloc",
                "worker session ended", "cuda error", "vkallocate",
                "failed to allocate", "segmentation fault", "terminate called",
                "cannot connect")


def error_lines(text):
    bad = []
    for line in (text or "").splitlines():
        low = line.lower()
        if any(p in low for p in BAD_PATTERNS):
            bad.append(line.strip()[:240])
    return bad


def parse_pp_comm(texts):
    rows = []
    for source, txt in texts.items():
        for line in (txt or "").splitlines():
            m = PP_COMM_RE.search(line)
            if not m:
                continue
            rows.append({
                "source": source, "role": m.group("role"), "node": int(m.group("node")),
                "pp_float_type": m.group("type"),
                "wire_bytes_per_tok": int(m.group("wire")),
                "fp32_bytes_per_tok": int(m.group("fp32")),
                "send_calls": int(m.group("send_calls")),
                "send_wire_bytes": int(m.group("send_bytes")),
                "recv_calls": int(m.group("recv_calls")),
                "recv_wire_bytes": int(m.group("recv_bytes")),
            })
    return rows


def parse_pp_dynamic(texts):
    """[pp-dynamic-summary] per node: how the link behaved and what Q80 bought."""
    rows = []
    for source, txt in texts.items():
        for line in (txt or "").splitlines():
            m = PP_DYN_RE.search(line)
            if not m:
                continue
            rows.append({
                "source": source, "role": m.group("role"),
                "node": int(m.group("node")),
                "bw_low_mbps": float(m.group("low")),
                "bw_high_mbps": float(m.group("high")),
                "ewma_mbps": float(m.group("ewma")),
                "last_sample_mbps": float(m.group("last")),
                "rtt_us": float(m.group("rtt")),
                "samples": int(m.group("samples")),
                "f32_sends": int(m.group("f32s")), "q80_sends": int(m.group("q80s")),
                "f32_recvs": int(m.group("f32r")), "q80_recvs": int(m.group("q80r")),
                "down_switches": int(m.group("down")), "up_switches": int(m.group("up")),
                "f32_wire_bytes": int(m.group("f32b")),
                "q80_wire_bytes": int(m.group("q80b")),
                "wire_mode": m.group("mode"),
                "send_calls": int(m.group("sc")), "recv_calls": int(m.group("rc")),
            })
    return rows


def parse_kv_memory(texts):
    rows = []
    for source, txt in texts.items():
        for line in (txt or "").splitlines():
            m = KV_MEM_RE.search(line)
            if not m:
                continue
            rows.append({
                "source": source, "role": m.group("role"),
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
    return rows


def parse_benchmark(text):
    out = {}
    m = re.search(r"Prediction\s*\n\s*nTokens: (\d+)\s*\n\s*tokens/s: ([\d.]+) "
                  r"\(([\d.]+) ms/tok\)", text or "")
    if m:
        out["tokens_per_s_exec"] = float(m.group(2))
        out["ms_per_tok_exec"] = float(m.group(3))
    return out


def parse_stage_sync(text):
    """node -> (ppSend ms/fwd, ppRecv ms/fwd) from the stage profile block."""
    out = {}
    lines = (text or "").splitlines()
    for i, line in enumerate(lines):
        m = STAGE_PROFILE_RE.search(line)
        if not m or i + 1 >= len(lines):
            continue
        s = SYNC_FWD_RE.search(lines[i + 1])
        if s:
            out[int(m.group(2))] = (float(s.group(1)), float(s.group(2)))
    return out


def token_pieces(root_text):
    pieces = []
    for line in (root_text or "").splitlines():
        j = line.find("[token-e2e]")
        if j >= 0:
            pieces.append(line[:j])
    return "".join(pieces)


def generated_text(root_text, prompt_text):
    text = token_pieces(root_text)
    prompt = (prompt_text or "").strip()
    if prompt:
        idx = text.rfind(prompt)
        if idx >= 0:
            text = text[idx + len(prompt):]
    return text.strip()


def analyse_run(res, texts):
    text = res.text
    tokens = [(int(m.group("pos")), float(m.group("wall")))
              for m in TOKEN_E2E_RE.finditer(text)]
    mb = [m for m in MB_TRACE_RE.finditer(text) if int(m.group("node")) == 0]
    bench = parse_benchmark(text)
    comm = parse_pp_comm(texts)
    dyn = parse_pp_dynamic(texts)
    kv = parse_kv_memory(texts)
    stages = parse_stage_sync(text)

    prefill_tokens = (tokens[0][0] + 1) if tokens else None
    walls = [w for _, w in tokens[1:]]
    ttft_prefill = (sum(int(m.group("fwd")) for m in mb) / 1000.0) if mb else None
    steady = [m for m in mb if int(m.group("mb")) > 0]
    ttft_steady = (sum(int(m.group("fwd")) for m in steady) / 1000.0) if steady else None

    worker_sends = [r for r in comm if r["role"] == "worker"]
    wire = comm[0]["wire_bytes_per_tok"] if comm else None
    fp32 = comm[0]["fp32_bytes_per_tok"] if comm else None
    send_ms = [v[0] for v in stages.values()]
    recv_ms = [v[1] for v in stages.values()]
    tpot = mean(walls)
    return {
        "prefill_tokens": prefill_tokens,
        "decode_tokens": len(walls),
        "n_tokens_total": len(tokens),
        "ttft_with_load_ms": (res.t_first_token * 1000.0) if res.t_first_token else None,
        "ttft_prefill_ms": ttft_prefill,
        "ttft_prefill_steady_ms": ttft_steady,
        "first_token_wall_ms": tokens[0][1] if tokens else None,
        "tpot_ms": tpot,
        "tpot_median_ms": median(walls),
        "p95_itl_ms": quantile(walls, 95),
        "max_itl_ms": max(walls) if walls else None,
        "tokens_per_s": (1000.0 / tpot) if tpot else None,
        "tokens_per_s_exec": bench.get("tokens_per_s_exec"),
        "ms_per_tok_exec": bench.get("ms_per_tok_exec"),
        "wire_bytes_per_tok": wire,
        "fp32_bytes_per_tok": fp32,
        "compression_ratio": (float(wire) / float(fp32) if (wire and fp32) else None),
        "pp_send_ms_per_fwd": mean(send_ms),
        "pp_recv_ms_per_fwd": mean(recv_ms),
        "send_wire_bytes_total": sum(r["send_wire_bytes"] for r in worker_sends),
        "recv_wire_bytes_total": sum(r["recv_wire_bytes"] for r in comm),
        "pp_send_calls": sum(r["send_calls"] for r in worker_sends),
        "f32_sends_total": sum(r["f32_sends"] for r in dyn),
        "q80_sends_total": sum(r["q80_sends"] for r in dyn),
        "down_switches_total": sum(r["down_switches"] for r in dyn),
        "up_switches_total": sum(r["up_switches"] for r in dyn),
        "ewma_mbps_last": (dyn[0]["ewma_mbps"] if dyn else None),
        "rtt_us_mean": mean([r["rtt_us"] for r in dyn]),
        "samples_total": sum(r["samples"] for r in dyn),
        "wire_mode_final": (dyn[0]["wire_mode"] if dyn else ""),
        "kv_total_bytes_sum": sum(r["total_kv_bytes"] for r in kv) if kv else None,
        "errors": "; ".join(error_lines(text)[:2]),
    }


# ---------------------------------------------------------------------------
# Phase 1A: real wired vs hybrid Wi-Fi, arms f32 / q80 / dynamic
# ---------------------------------------------------------------------------

PERF_FIELDS = [
    "run_id", "ts", "model", "net", "arm", "repeat", "ratios", "seq_len",
    "prefill_req", "decode_req", "steps", "root_host", "worker_hosts",
    "prefill_tokens", "decode_tokens", "n_tokens_total",
    "ttft_with_load_ms", "ttft_prefill_ms", "ttft_prefill_steady_ms",
    "first_token_wall_ms", "tpot_ms", "tpot_median_ms", "p95_itl_ms", "max_itl_ms",
    "tokens_per_s", "tokens_per_s_exec", "ms_per_tok_exec",
    "wire_bytes_per_tok", "fp32_bytes_per_tok", "compression_ratio",
    "pp_send_ms_per_fwd", "pp_recv_ms_per_fwd",
    "send_wire_bytes_total", "recv_wire_bytes_total", "pp_send_calls",
    "f32_sends_total", "q80_sends_total", "down_switches_total",
    "up_switches_total", "ewma_mbps_last", "rtt_us_mean", "samples_total",
    "wire_mode_final", "kv_total_bytes_sum",
    "text_sha1", "text_len", "greedy_text_match", "greedy_text_ref",
    "greedy_prefix_agree_chars", "wall_s", "rc", "errors",
]

PERF_NODE_FIELDS = [
    "run_id", "model", "net", "arm", "repeat", "node", "role", "host", "backend",
    "pp_float_type", "wire_bytes_per_tok", "fp32_bytes_per_tok",
    "send_calls", "send_wire_bytes", "recv_calls", "recv_wire_bytes",
    "bytes_per_send", "f32_sends", "q80_sends", "f32_recvs", "q80_recvs",
    "down_switches", "up_switches", "ewma_mbps", "last_sample_mbps", "rtt_us",
    "samples", "wire_mode", "pp_send_ms_per_fwd", "pp_recv_ms_per_fwd",
    "kv_primary_bytes", "kv_shadow_bytes", "kv_total_bytes",
]


def node_map(model):
    out = {0: (model["root"]["host"], model["root"]["backend"])}
    for w in model["workers"]:
        out[w["stage"]] = (w["host"], w.get("backend", "cuda"))
    return out


def phase_p1a(args):
    ensure_dirs()
    path = os.path.join(DATA_DIR, PERF_CSV)
    nodes_path = os.path.join(DATA_DIR, PERF_NODES_CSV)
    prune_invalid_rows(path, PERF_FIELDS, valid_key="n_tokens_total")
    done = done_keys(path, ("model", "net", "arm", "repeat"))
    for model_key in args.models:
        model = MODELS[model_key]
        cfg = model["perf"]
        seq, prefill, decode = cfg["seq"], cfg["prefill"], cfg["decode"]
        steps = min(seq - 1, prefill + 1 + decode)
        prompt_remote, prompt_text = prepare_prompt(
            model, model_key, "p1a_{0}".format(model_key.replace(".", "_")), prefill)
        nmap = node_map(model)
        log("[p1a] {0}: seq={1} prefill={2} decode={3} steps={4}".format(
            model_key, seq, prefill, decode, steps))
        for net in NETS:
            for repeat in range(1, args.repeats + 1):
                for arm in ARMS:
                    key = (model_key, net, arm, str(repeat))
                    if key in done:
                        log("[p1a] skip {0}".format(key))
                        continue
                    tag = "P1A_{0}_{1}_{2}_r{3}".format(
                        model_key.replace(".", "_"), net, arm, repeat)
                    res, wlogs = run_cell(model, net, arm, seq, steps, prompt_remote,
                                          tag)
                    texts = {"root": res.text}
                    for w in model["workers"]:
                        texts["w_" + w["host"]] = wlogs.get(w["host"], "")
                    rec = analyse_run(res, texts)
                    body = generated_text(res.text, prompt_text)
                    rec.update({
                        "run_id": tag, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "model": model_key, "net": net, "arm": arm,
                        "repeat": repeat, "ratios": model["ratios"], "seq_len": seq,
                        "prefill_req": prefill, "decode_req": decode, "steps": steps,
                        "root_host": model["root"]["host"],
                        "worker_hosts": "|".join(w["host"] for w in model["workers"]),
                        "text_sha1": sha1(body), "text_len": len(body),
                        "greedy_text_match": "", "greedy_text_ref": "",
                        "greedy_prefix_agree_chars": "",
                        "wall_s": fnum(res.wall_s, 1), "rc": res.rc,
                    })
                    append_csv(path, rec, PERF_FIELDS)
                    comm = {r["node"]: r for r in parse_pp_comm(texts)}
                    dyn = {r["node"]: r for r in parse_pp_dynamic(texts)}
                    kv = {r["node"]: r for r in parse_kv_memory(texts)}
                    stages = parse_stage_sync(res.text)
                    for node in sorted(set(list(comm) + list(dyn) + list(kv))):
                        c, d, k = comm.get(node, {}), dyn.get(node, {}), kv.get(node, {})
                        host, backend = nmap.get(node, ("?", "?"))
                        send_ms, recv_ms = stages.get(node, (None, None))
                        sc, sb = c.get("send_calls"), c.get("send_wire_bytes")
                        append_csv(nodes_path, {
                            "run_id": tag, "model": model_key, "net": net, "arm": arm,
                            "repeat": repeat, "node": node,
                            "role": c.get("role") or d.get("role") or k.get("role", ""),
                            "host": host, "backend": backend,
                            "pp_float_type": c.get("pp_float_type", ""),
                            "wire_bytes_per_tok": c.get("wire_bytes_per_tok", ""),
                            "fp32_bytes_per_tok": c.get("fp32_bytes_per_tok", ""),
                            "send_calls": sc if sc is not None else "",
                            "send_wire_bytes": sb if sb is not None else "",
                            "recv_calls": c.get("recv_calls", ""),
                            "recv_wire_bytes": c.get("recv_wire_bytes", ""),
                            "bytes_per_send": (round(float(sb) / sc, 1) if sc else ""),
                            "f32_sends": d.get("f32_sends", ""),
                            "q80_sends": d.get("q80_sends", ""),
                            "f32_recvs": d.get("f32_recvs", ""),
                            "q80_recvs": d.get("q80_recvs", ""),
                            "down_switches": d.get("down_switches", ""),
                            "up_switches": d.get("up_switches", ""),
                            "ewma_mbps": fnum(d.get("ewma_mbps"), 1),
                            "last_sample_mbps": fnum(d.get("last_sample_mbps"), 1),
                            "rtt_us": fnum(d.get("rtt_us"), 0),
                            "samples": d.get("samples", ""),
                            "wire_mode": d.get("wire_mode", ""),
                            "pp_send_ms_per_fwd": fnum(send_ms),
                            "pp_recv_ms_per_fwd": fnum(recv_ms),
                            "kv_primary_bytes": k.get("primary_kv_bytes", ""),
                            "kv_shadow_bytes": k.get("shadow_kv_bytes", ""),
                            "kv_total_bytes": k.get("total_kv_bytes", ""),
                        }, PERF_NODE_FIELDS)
                    done.add(key)
                    log("[p1a] {0} tok={1} prefill={2} ttft={3}/{4} tpot_med={5} "
                        "p95={6} W/tok={7} f32s={8} q80s={9} down={10} ewma={11} rc={12}".format(
                            tag, rec["n_tokens_total"], rec["prefill_tokens"],
                            fnum(rec["ttft_with_load_ms"], 0),
                            fnum(rec["ttft_prefill_ms"], 0),
                            fnum(rec["tpot_median_ms"]), fnum(rec["p95_itl_ms"]),
                            rec["wire_bytes_per_tok"], rec["f32_sends_total"],
                            rec["q80_sends_total"], rec["down_switches_total"],
                            fnum(rec["ewma_mbps_last"], 0), res.rc))
                    if res.rc != 0 or rec["n_tokens_total"] == 0:
                        log("[p1a] WARNING cell failed: {0} {1}".format(
                            tag, rec["errors"] or res.error))
    finalize_perf_text_match()


def run_text(tag):
    path = os.path.join(LOG_DIR, tag + ".root.log")
    if not os.path.exists(path):
        return ""
    with open(path, errors="replace") as fh:
        return fh.read()


def finalize_perf_text_match():
    """greedy_text_match: every row against its f32 reference of that (model, net)."""
    path = os.path.join(DATA_DIR, PERF_CSV)
    rows = read_csv(path)
    if not rows:
        return
    refs = {}
    for row in rows:
        if row.get("arm") == "f32" and row.get("repeat") == "1" and row.get("text_sha1"):
            refs[(row["model"], row["net"])] = row
    for row in rows:
        ref = refs.get((row.get("model"), row.get("net")))
        if ref is None or not row.get("text_sha1"):
            continue
        same = row["text_sha1"] == ref["text_sha1"]
        row["greedy_text_match"] = "1" if same else "0"
        row["greedy_text_ref"] = ref["run_id"]
        row["greedy_prefix_agree_chars"] = (
            row.get("text_len", "") if same else
            text_prefix_agreement(token_pieces(run_text(row.get("run_id"))),
                                  token_pieces(run_text(ref.get("run_id")))))
    write_csv(path, rows, PERF_FIELDS)


# ---------------------------------------------------------------------------
# Phase 1B: bandwidth-drop adaptation under a simulated link schedule
# ---------------------------------------------------------------------------

ADAPT_FIELDS = [
    "run_id", "ts", "model", "arm", "repeat", "net", "ratios", "seq_len",
    "prefill_req", "decode_req", "steps", "schedule", "phase_a", "phase_b", "phase_c",
    "tpot_a_ms", "tpot_b_ms", "tpot_c_ms", "tpot_ratio_b_over_a",
    "tpot_recovery_c_over_a", "itl_max_ms", "ttft_prefill_ms",
    "first_down_pos", "first_down_to", "down_switches", "up_switches",
    "q80_sends", "f32_sends", "f32_wire_bytes", "q80_wire_bytes",
    "ewma_end_mbps", "last_sample_mbps", "rtt_us_mean",
    "text_sha1", "text_len", "greedy_text_match", "greedy_text_ref",
    "greedy_prefix_agree_chars", "rc", "errors", "wall_s",
]

TRACE_FIELDS = [
    "run_id", "model", "arm", "repeat", "pos", "phase", "wall_ms",
    "cumulative_ms", "wire_mode", "sample_mbps", "rtt_us", "bytes",
]


def adapt_schedule(prefill):
    """Phase A fast, Phase B at 15 Mbps for 16 tokens, Phase C fast again."""
    b = prefill + 16
    c = prefill + 32
    return "0:1000,{0}:15,{1}:1000".format(b, c), b, c


def phase_p1b(args):
    ensure_dirs()
    path = os.path.join(DATA_DIR, ADAPT_CSV)
    trace_path = os.path.join(DATA_DIR, TRACE_CSV)
    prune_invalid_rows(path, ADAPT_FIELDS, valid_key="text_len")
    done = done_keys(path, ("model", "arm", "repeat"), valid_key="text_len")
    models = [m for m in args.models if m in ("llama3.2-3b", "qwen3-8b")]
    for model_key in models:
        model = MODELS[model_key]
        cfg = model["adapt"]
        seq, prefill, decode = cfg["seq"], cfg["prefill"], cfg["decode"]
        steps = min(seq - 1, prefill + 1 + decode)
        prompt_remote, prompt_text = prepare_prompt(
            model, model_key, "p1b_{0}".format(model_key.replace(".", "_")), prefill)
        sched, b_pos, c_pos = adapt_schedule(prefill)
        log("[p1b] {0}: schedule={1} steps={2}".format(model_key, sched, steps))
        # The schedule is a property of the wire, so every node needs it; the
        # root pushes it to the workers through the sync-env channel.
        base_env = {
            "EDGEVISOR_PP_SIM_LINK_SCHEDULE": sched,
            "EDGEVISOR_TOKEN_TIMING_PRINT": "1",
            "EDGEVISOR_SYNC_ENV_VARS": ("EDGEVISOR_PP_SIM_LINK_SCHEDULE,"
                                        "EDGEVISOR_TOKEN_TIMING_PRINT"),
        }
        for repeat in range(1, args.repeats + 1):
            for arm in ARMS:
                key = (model_key, arm, str(repeat))
                if key in done:
                    log("[p1b] skip {0}".format(key))
                    continue
                tag = "P1B_{0}_{1}_r{2}".format(
                    model_key.replace(".", "_"), arm, repeat)
                env = dict(base_env)
                if arm == "dynamic":
                    # Per-sample trace only for the adaptive arm: it is the one
                    # whose per-token wire decision has to be recorded.
                    env["EDGEVISOR_PP_DYNAMIC_TRACE"] = "1"
                res, wlogs = run_cell(model, "wired", arm, seq, steps, prompt_remote,
                                      tag, worker_env=dict(base_env), root_env=env)
                texts = {"root": res.text}
                for w in model["workers"]:
                    texts["w_" + w["host"]] = wlogs.get(w["host"], "")
                body = generated_text(res.text, prompt_text)
                tokens = res.positions()
                sends = {}
                for line in res.text.splitlines():
                    m = PP_DYN_SAMPLE_RE.search(line)
                    if m:
                        sends[int(m.group("pos"))] = m.groupdict()
                switches = [m.groupdict() for m in PP_DYN_SWITCH_RE.finditer(res.text)]
                dyn = parse_pp_dynamic(texts)
                by_phase = {"A": [], "B": [], "C": []}
                for pos, wall in tokens:
                    if pos < b_pos:
                        by_phase["A"].append(wall)
                    elif pos < c_pos:
                        by_phase["B"].append(wall)
                    else:
                        by_phase["C"].append(wall)
                tpot_a = median(by_phase["A"])
                tpot_b = median(by_phase["B"])
                tpot_c = median(by_phase["C"])
                mb = [m for m in MB_TRACE_RE.finditer(res.text) if int(m.group("node")) == 0]
                rec = {
                    "run_id": tag, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "model": model_key, "arm": arm, "repeat": repeat, "net": "wired",
                    "ratios": model["ratios"], "seq_len": seq, "prefill_req": prefill,
                    "decode_req": decode, "steps": steps, "schedule": sched,
                    "phase_a": "0..{0}".format(b_pos - 1),
                    "phase_b": "{0}..{1}".format(b_pos, c_pos - 1),
                    "phase_c": "{0}..{1}".format(c_pos, tokens[-1][0] if tokens else ""),
                    "tpot_a_ms": fnum(tpot_a, 3), "tpot_b_ms": fnum(tpot_b, 3),
                    "tpot_c_ms": fnum(tpot_c, 3),
                    "tpot_ratio_b_over_a": (fnum(tpot_b / tpot_a, 3)
                                            if tpot_a and tpot_b else ""),
                    "tpot_recovery_c_over_a": (fnum(tpot_c / tpot_a, 3)
                                               if tpot_a and tpot_c else ""),
                    "itl_max_ms": fnum(max((w for _, w in tokens), default=None), 3),
                    "ttft_prefill_ms": fnum(
                        sum(int(m.group("fwd")) for m in mb) / 1000.0, 3),
                    "first_down_pos": switches[0]["pos"] if switches else "",
                    "first_down_to": switches[0]["to"] if switches else "",
                    "down_switches": sum(r["down_switches"] for r in dyn),
                    "up_switches": sum(r["up_switches"] for r in dyn),
                    "q80_sends": sum(r["q80_sends"] for r in dyn),
                    "f32_sends": sum(r["f32_sends"] for r in dyn),
                    "f32_wire_bytes": sum(r["f32_wire_bytes"] for r in dyn),
                    "q80_wire_bytes": sum(r["q80_wire_bytes"] for r in dyn),
                    "ewma_end_mbps": fnum(dyn[0]["ewma_mbps"], 1) if dyn else "",
                    "last_sample_mbps": fnum(dyn[0]["last_sample_mbps"], 1) if dyn else "",
                    "rtt_us_mean": fnum(mean([r["rtt_us"] for r in dyn]), 0),
                    "text_sha1": sha1(body), "text_len": len(body),
                    "greedy_text_match": "", "greedy_text_ref": "",
                    "greedy_prefix_agree_chars": "",
                    "rc": res.rc, "errors": "; ".join(error_lines(res.text)[:2]),
                    "wall_s": fnum(res.wall_s, 1),
                }
                append_csv(path, rec, ADAPT_FIELDS)
                cum = 0.0
                for pos, wall in tokens:
                    sample = sends.get(pos, {})
                    phase = "A" if pos < b_pos else ("B" if pos < c_pos else "C")
                    cum += wall
                    append_csv(trace_path, {
                        "run_id": tag, "model": model_key, "arm": arm, "repeat": repeat,
                        "pos": pos, "phase": phase, "wall_ms": fnum(wall, 3),
                        "cumulative_ms": fnum(cum, 3),
                        "wire_mode": sample.get("wire") or ("Q80" if arm == "q80" else "F32"),
                        "sample_mbps": fnum(sample.get("sample"), 2),
                        "rtt_us": fnum(sample.get("rtt"), 0),
                        "bytes": sample.get("bytes", ""),
                    }, TRACE_FIELDS)
                done.add(key)
                log("[p1b] {0} A={1} B={2} C={3} ms ratioB={4} down={5} q80s={6} "
                    "f32s={7} first_drop={8}->{9} rc={10}".format(
                        tag, rec["tpot_a_ms"], rec["tpot_b_ms"], rec["tpot_c_ms"],
                        rec["tpot_ratio_b_over_a"], rec["down_switches"],
                        rec["q80_sends"], rec["f32_sends"], rec["first_down_pos"],
                        rec["first_down_to"], res.rc))
    finalize_adapt_text_match()


def finalize_adapt_text_match():
    path = os.path.join(DATA_DIR, ADAPT_CSV)
    rows = read_csv(path)
    if not rows:
        return
    refs = {}
    for row in rows:
        if row.get("arm") == "f32" and row.get("repeat") == "1" and row.get("text_sha1"):
            refs[row["model"]] = row
    for row in rows:
        ref = refs.get(row.get("model"))
        if ref is None or not row.get("text_sha1"):
            continue
        same = row["text_sha1"] == ref["text_sha1"]
        row["greedy_text_match"] = "1" if same else "0"
        row["greedy_text_ref"] = ref["run_id"]
        row["greedy_prefix_agree_chars"] = (
            row.get("text_len", "") if same else
            text_prefix_agreement(token_pieces(run_text(row.get("run_id"))),
                                  token_pieces(run_text(ref.get("run_id")))))
    write_csv(path, rows, ADAPT_FIELDS)


# ---------------------------------------------------------------------------
# Phase 2A: KV memory per node, primary f32 x shadow {f32,q4,q2}
# ---------------------------------------------------------------------------

KV_MEM_FIELDS = [
    "run_id", "ts", "model", "scope", "node", "role", "host", "backend",
    "primary_kv_type", "shadow_kv_type", "seq_len", "depth", "depth_spec",
    "ratios", "primary_kv_bytes", "shadow_kv_bytes", "meta_and_residual_bytes",
    "temp_scratch_bytes", "total_kv_bytes", "fp32_equiv_bytes",
    "compression_ratio", "savings_pct", "device_vram_delta_bytes",
    "shadow_bytes_per_layer", "n_nodes_reported", "rc", "errors", "wall_s",
]

# Startup-only cells: --enable-pp-migration is what turns on stage-full
# residency and the kv aggregate pipe, which is the configuration the shadow
# KV allocates in. It is the same recipe the T4 memory matrix used.
SHADOW_FLAGS = "--enable-stage-full-weights --enable-pp-migration"


def depth_spec_five(depth, model=None):
    """The redundant-copy spec for a 5-stage pipeline.

    Symmetric ``D,D`` on every boundary is the default. A model whose smallest
    node cannot hold two copies per boundary overrides it, because the
    allocator's own ceiling is what decides whether a cell can run at all: the
    spec in force is what the CSV records, so the table never claims a placement
    the hardware refused.
    """
    override = (model or {}).get("depth_specs", {}).get(depth)
    if override:
        return override
    return ";".join(["{0},{0}".format(depth)] * 4)


def shadow_env(shadow, depth_spec=None, budget_bytes=None, kv_type="f32"):
    env = {
        "EDGEVISOR_BUBBLE_SHADOW_KV": "1",
        "EDGEVISOR_KV_FLOAT_TYPE": kv_type,
        "EDGEVISOR_SHADOW_KV_TYPE": shadow,
    }
    if depth_spec:
        env["EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS"] = depth_spec
    if budget_bytes:
        env["EDGEVISOR_FREE_BYTES_OVERRIDE"] = str(budget_bytes)
    return env


def phase_p2a(args):
    ensure_dirs()
    path = os.path.join(DATA_DIR, KV_MEM_CSV)
    done = done_keys(path, ("model", "seq_len", "depth", "shadow_kv_type", "scope"),
                     valid_key="total_kv_bytes")
    for model_key in args.models:
        model = MODELS[model_key]
        nmap = node_map(model)
        # A memory cell is a startup cell: --max-seq-len sizes the cache, and a
        # 24-token prefill is enough to make the allocation real.
        prompt_remote, _ = prepare_prompt(
            model, model_key, "p2a_{0}".format(model_key.replace(".", "_")), 24)
        seqs = [int(x) for x in args.seqs.split(",") if x.strip()] or None
        for seq, depth in model["kv_mem"]:
            if seqs and seq not in seqs:
                continue
            spec = depth_spec_five(depth, model)
            for shadow in SHADOWS:
                nkey = (model_key, str(seq), str(depth), shadow, "node")
                if nkey in done:
                    log("[p2a] skip {0} {1}".format(nkey[:4], "node"))
                    continue
                tag = "P2A_{0}_s{1}_d{2}_{3}".format(
                    model_key.replace(".", "_"), seq, depth, shadow)
                env = shadow_env(shadow, spec)
                res, wlogs = run_cell(
                    model, "wired", "f32", seq, 25, prompt_remote, tag,
                    extra_flags=SHADOW_FLAGS, worker_env=dict(env),
                    root_env=dict(env), timeout=3600)
                texts = {"root": res.text}
                for w in model["workers"]:
                    texts["w_" + w["host"]] = wlogs.get(w["host"], "")
                kv = sorted(parse_kv_memory(texts), key=lambda x: x["node"])
                if not kv:
                    log("[p2a] WARNING no [kv-memory] lines for {0}: {1}".format(
                        tag, "; ".join(error_lines(res.text)[:2]) or res.error))
                for r in kv:
                    host, backend = nmap.get(r["node"], ("?", "?"))
                    ratio = r["compression_ratio"]
                    append_csv(path, {
                        "run_id": tag, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "model": model_key, "scope": "node", "node": r["node"],
                        "role": r["role"], "host": host, "backend": backend,
                        "primary_kv_type": "f32", "shadow_kv_type": shadow,
                        "seq_len": seq, "depth": depth, "depth_spec": spec,
                        "ratios": model["ratios"],
                        "primary_kv_bytes": r["primary_kv_bytes"],
                        "shadow_kv_bytes": r["shadow_kv_bytes"],
                        "meta_and_residual_bytes": r["meta_and_residual_bytes"],
                        "temp_scratch_bytes": r["temp_scratch_bytes"],
                        "total_kv_bytes": r["total_kv_bytes"],
                        "fp32_equiv_bytes": r["fp32_equiv_bytes"],
                        "compression_ratio": ratio,
                        "savings_pct": round(100.0 * (1.0 - ratio), 2),
                        "device_vram_delta_bytes": r["device_vram_delta_bytes"],
                        "shadow_bytes_per_layer": (
                            round(float(r["shadow_kv_bytes"]) / depth, 0)
                            if depth else ""),
                        "n_nodes_reported": len(kv),
                        "rc": res.rc,
                        "errors": "; ".join(error_lines(res.text)[:2]),
                        "wall_s": fnum(res.wall_s, 1),
                    }, KV_MEM_FIELDS)
                    done.add((model_key, str(seq), str(depth), shadow, "node"))
                if kv:
                    tot = {k: sum(r[k] for r in kv) for k in (
                        "primary_kv_bytes", "shadow_kv_bytes", "total_kv_bytes",
                        "fp32_equiv_bytes", "meta_and_residual_bytes",
                        "temp_scratch_bytes", "device_vram_delta_bytes")}
                    ratio = (float(tot["total_kv_bytes"]) /
                             float(tot["fp32_equiv_bytes"])
                             if tot["fp32_equiv_bytes"] else 0.0)
                    append_csv(path, {
                        "run_id": tag, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "model": model_key, "scope": "sum", "node": -1, "role": "all",
                        "host": "|".join(nmap.get(r["node"], ("?", "?"))[0] for r in kv),
                        "backend": "", "primary_kv_type": "f32",
                        "shadow_kv_type": shadow, "seq_len": seq, "depth": depth,
                        "depth_spec": spec, "ratios": model["ratios"],
                        "primary_kv_bytes": tot["primary_kv_bytes"],
                        "shadow_kv_bytes": tot["shadow_kv_bytes"],
                        "meta_and_residual_bytes": tot["meta_and_residual_bytes"],
                        "temp_scratch_bytes": tot["temp_scratch_bytes"],
                        "total_kv_bytes": tot["total_kv_bytes"],
                        "fp32_equiv_bytes": tot["fp32_equiv_bytes"],
                        "compression_ratio": round(ratio, 4),
                        "savings_pct": round(100.0 * (1.0 - ratio), 2),
                        "device_vram_delta_bytes": tot["device_vram_delta_bytes"],
                        "shadow_bytes_per_layer": (
                            round(float(tot["shadow_kv_bytes"]) / depth, 0)
                            if depth else ""),
                        "n_nodes_reported": len(kv), "rc": res.rc,
                        "errors": "; ".join(error_lines(res.text)[:2]),
                        "wall_s": fnum(res.wall_s, 1),
                    }, KV_MEM_FIELDS)
                    done.add((model_key, str(seq), str(depth), shadow, "sum"))
                    log("[p2a] {0} nodes={1} primary={2:.1f}MiB shadow={3:.1f}MiB "
                        "total={4:.1f}MiB ratio={5:.3f} rc={6}".format(
                            tag, len(kv), tot["primary_kv_bytes"] / 1048576.0,
                            tot["shadow_kv_bytes"] / 1048576.0,
                            tot["total_kv_bytes"] / 1048576.0, ratio, res.rc))


# ---------------------------------------------------------------------------
# Phase 2B: spare-budget sweep, planner-placed redundant layers
# ---------------------------------------------------------------------------

KV_COV_FIELDS = [
    "run_id", "ts", "model", "primary_kv_type", "shadow_kv_type", "seq_len",
    "budget_mib", "budget_bytes", "budget_fraction", "budget_cap",
    "redundancy_spec", "redundancy_equal_spec", "total_redundant_layers",
    "stage_widths", "per_stage_cover", "max_covered_layers", "max_cover_stage",
    "max_stage_width", "coverage_pct", "boundary_cover_full",
    "shadow_cap", "shadow_cap_mixed", "shadow_cap_mixed_printed",
    "materialization_total_redundant", "kv_shadow_bytes_sum", "kv_total_bytes_sum",
    "kv_nodes_reported", "rc", "errors", "wall_s",
]

# The auto-planner may place a copy on any layer a neighbouring stage owns, and
# rog only has a 2.7 GiB disk for its sparse replica of Qwen3 8B. The cap keeps
# the placement inside the window that replica materialises (3 layers per side
# at stage 2's 117 MiB each); it is recorded in every row, so no table claims a
# placement the run could not have loaded.
SHADOW_BUDGET_CAP = 3


def parse_pairs(spec):
    """'a,b;c,d' -> [(a,b),(c,d)]."""
    out = []
    for chunk in (spec or "").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(",")
        if len(parts) != 2:
            return []
        try:
            out.append((int(parts[0]), int(parts[1])))
        except ValueError:
            return []
    return out


def coverage_from_pairs(pairs, widths):
    """Cover per middle stage and the best (max) one.

    A dead middle stage t is covered from the front by the previous stage's
    ``leftHolds`` at boundary t-1 and from the back by the next stage's
    ``rightHolds`` at boundary t, which is exactly how the depth spec is
    admitted in llm.cpp.
    """
    cover = {}
    for t in range(1, len(widths) - 1):
        if t - 1 >= len(pairs) or t >= len(pairs):
            continue
        cover[t] = min(widths[t], pairs[t - 1][0] + pairs[t][1])
    best_stage, best = None, 0
    for stage, value in sorted(cover.items()):
        if value > best:
            best_stage, best = stage, value
    pct = 0.0
    if best_stage is not None and widths[best_stage]:
        pct = 100.0 * best / float(widths[best_stage])
    return cover, best_stage, best, pct


def phase_p2b(args):
    ensure_dirs()
    path = os.path.join(DATA_DIR, KV_COV_CSV)
    done = done_keys(path, ("model", "seq_len", "budget_mib", "shadow_kv_type"),
                     valid_key="redundancy_spec")
    done |= set((r["model"], r["seq_len"], r["budget_mib"], r["shadow_kv_type"])
                for r in read_csv(path)
                if r.get("errors", "").startswith("alloc-failed-on-node"))
    for model_key in args.models:
        model = MODELS[model_key]
        seq, budgets = model["kv_budgets"]
        prompt_remote, _ = prepare_prompt(
            model, model_key, "p2b_{0}".format(model_key.replace(".", "_")), 24)
        widths = model["stage_widths"]
        wanted = [int(x) for x in args.budgets.split(",") if x.strip()] or None
        for budget_mib in budgets:
            if wanted and budget_mib not in wanted:
                continue
            budget_bytes = int(budget_mib) * 1024 * 1024
            for shadow in SHADOWS:
                key = (model_key, str(seq), str(budget_mib), shadow)
                if key in done:
                    log("[p2b] skip {0}".format(key))
                    continue
                tag = "P2B_{0}_s{1}_b{2}_{3}".format(
                    model_key.replace(".", "_"), seq, budget_mib, shadow)
                # The budget goes to every node: a worker whose probe did not
                # carry free bytes would otherwise price its stage from the host
                # figure and the sweep would describe two budgets at once.
                env = shadow_env(shadow, budget_bytes=budget_bytes)
                env["EDGEVISOR_SHADOW_BUDGET_CAP"] = str(SHADOW_BUDGET_CAP)
                root_env = dict(env)
                root_env["EDGEVISOR_SYNC_ENV_VARS"] = "EDGEVISOR_FREE_BYTES_OVERRIDE"
                res, wlogs = run_cell(
                    model, "wired", "f32", seq, 25, prompt_remote, tag,
                    extra_flags=SHADOW_FLAGS, worker_env=dict(env),
                    root_env=root_env, timeout=3600)
                texts = {"root": res.text}
                for w in model["workers"]:
                    texts["w_" + w["host"]] = wlogs.get(w["host"], "")
                kv = parse_kv_memory(texts)
                m = REDUNDANCY_RE.search(res.text)
                spec = m.group(1) if m else ""
                pairs = parse_pairs(spec)
                cover, best_stage, best, pct = coverage_from_pairs(pairs, widths)
                equal = SHADOW_EQUAL_RE.search(res.text)
                cap = SHADOW_CAP_RE.search(res.text)
                cap_mixed = SHADOW_CAP_MIXED_RE.search(res.text)
                mat = MATERIALIZATION_RE.search(res.text)
                append_csv(path, {
                    "run_id": tag, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "model": model_key, "primary_kv_type": "f32",
                    "shadow_kv_type": shadow, "seq_len": seq,
                    "budget_mib": budget_mib, "budget_bytes": budget_bytes,
                    "budget_fraction": 0.70, "budget_cap": SHADOW_BUDGET_CAP,
                    "redundancy_spec": spec,
                    "redundancy_equal_spec": (equal.group(1) if equal else ""),
                    "total_redundant_layers": (sum(a + b for a, b in pairs)
                                               if pairs else ""),
                    "stage_widths": ",".join(str(w) for w in widths),
                    "per_stage_cover": ";".join(
                        "{0}:{1}/{2}".format(k, v, widths[k])
                        for k, v in sorted(cover.items())),
                    "max_covered_layers": best, "max_cover_stage": best_stage or "",
                    "max_stage_width": (widths[best_stage] if best_stage else ""),
                    "coverage_pct": round(pct, 2),
                    "boundary_cover_full": (
                        "1" if (best_stage is not None and
                                best >= widths[best_stage]) else "0"),
                    "shadow_cap": (cap.group(1).strip() if cap else ""),
                    "shadow_cap_mixed": (cap_mixed.group(1).strip() if cap_mixed else ""),
                    "shadow_cap_mixed_printed": "1" if cap_mixed else "0",
                    "materialization_total_redundant": (mat.group(1) if mat else ""),
                    "kv_shadow_bytes_sum": (sum(r["shadow_kv_bytes"] for r in kv)
                                            if kv else ""),
                    "kv_total_bytes_sum": (sum(r["total_kv_bytes"] for r in kv)
                                           if kv else ""),
                    "kv_nodes_reported": len(kv), "rc": res.rc,
                    "errors": ("alloc-failed-on-node: " +
                               ",".join(sorted(set(
                                   h.replace("w_", "") for h, body in wlogs.items()
                                   if "out of memory" in body))) +
                               "; " + "; ".join(error_lines(res.text)[:2])).strip("; ")
                    if any("out of memory" in body for body in wlogs.values())
                    else "; ".join(error_lines(res.text)[:2]),
                    "wall_s": fnum(res.wall_s, 1),
                }, KV_COV_FIELDS)
                done.add(key)
                log("[p2b] {0} redundancy={1} total={2} cover={3} best={4}/{5} "
                    "pct={6:.1f} mixed={7} rc={8}".format(
                        tag, spec or "-",
                        sum(a + b for a, b in pairs) if pairs else "?",
                        ";".join("{0}:{1}".format(k, v) for k, v in sorted(cover.items())),
                        best, widths[best_stage] if best_stage else "?", pct,
                        "1" if cap_mixed else "0", res.rc))


# ---------------------------------------------------------------------------
# Phase 2C: real stage-1 SIGKILL, takeover latency + post-takeover quality
# ---------------------------------------------------------------------------

TAKEOVER_FIELDS = [
    "run_id", "ts", "model", "kind", "repeat", "primary_kv_type", "shadow_kv_type",
    "seq_len", "depth_spec", "kill_stage", "kill_node", "kill_pos", "prompt_tokens",
    "killed_at_pos", "kill_to_first_token_ms", "rc", "status",
    "takeover_seen", "takeover_detail", "stop_reasons", "convert_count",
    "convert_us_total", "convert_kinds", "tokens_before", "tokens_after",
    "tpot_before_ms", "tpot_after_ms", "tpot_ratio", "ttft_prefill_ms",
    "eval_last", "split_pos", "pre_n", "pre_mean_nll", "pre_ppl", "post_n",
    "post_mean_nll", "post_ppl", "post48_n", "post48_mean_nll", "post48_ppl",
    "pre_top1_rate", "post_top1_rate", "ref_shadow",
    "post_ppl_rel_pct_vs_f32", "post48_ppl_rel_pct_vs_f32",
    "kv_shadow_bytes_sum", "kv_total_bytes_sum", "errors", "wall_s",
]

# Death detection, not tuning: with the socket defaults the root only learns a
# worker is gone ~20 s late, which is longer than a whole decode tail. These are
# the values the T4 takeover runs used.
KEEPALIVE_ENV = {
    "EDGEVISOR_TCP_KEEPIDLE_S": "2",
    "EDGEVISOR_TCP_KEEPINTVL_S": "1",
    "EDGEVISOR_TCP_KEEPCNT": "3",
    "EDGEVISOR_TCP_USER_TIMEOUT_MS": "4000",
}


def kill_worker(model, stage):
    """SIGKILL the worker that owns `stage`, by the PID its launcher recorded."""
    w = next((x for x in model["workers"] if x["stage"] == stage), None)
    if w is None:
        raise RuntimeError("no worker for stage {0}".format(stage))
    pid = pid_of(w["host"], worker_pid_file(w["port"]))
    if pid is None:
        raise RuntimeError("no pid file for {0}:{1}".format(w["host"], w["port"]))
    # The PID is verified to be an edgevisor process before it is signalled, so
    # a recycled pid can never take the kill.
    rc, out, err = ssh(
        w["host"],
        "if ps -p {0} -o args= 2>/dev/null | grep -q edgevisor; then "
        "kill -9 {0} && echo killed={0}; else echo not-edgevisor; fi".format(pid),
        timeout=40)
    ok = "killed" in (out or "")
    log("[2c] SIGKILL {0}:{1} pid={2} -> {3}".format(
        w["host"], w["port"], pid, (out or "").strip() or err[:80]))
    return w, pid, ok


def read_ppl_jsonl(path):
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path, errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def run_takeover_cell(model, model_key, shadow, repeat, kind, args):
    """One dropout episode: 'latency' (mid-decode) or 'quality' (eval tail)."""
    conf = TAKEOVER[model_key]
    kill_pos = conf["kill_pos"]
    if kind == "latency":
        prompt_tokens = conf["prompt_lat"]
        steps = prompt_tokens + 1 + conf["decode"]
        eval_last = 0
    else:
        eval_last = EVAL_LAST
        # The kill lands EVAL_WARM tokens into the teacher-forced tail, so the
        # scored positions after it are the promoted shadow copy's own work.
        prompt_tokens = kill_pos + 1 + eval_last
        steps = prompt_tokens
    seq = 512
    tag = "P2C_{0}_{1}_{2}_r{3}".format(
        model_key.replace(".", "_"), kind, shadow, repeat)
    prompt_remote, prompt_text = prepare_prompt(model, model_key, tag, prompt_tokens)

    env = shadow_env(shadow, model["cover_spec"])
    env.update(KEEPALIVE_ENV)
    env["EDGEVISOR_SYNC_ENV_VARS"] = "EDGEVISOR_TCP_USER_TIMEOUT_MS"
    root_env = dict(env)
    extra = "--enable-stage-full-weights --enable-pp-migration"
    ppl_path = None
    sampling = "1"
    if kind == "quality":
        # The eval side channels are written by the *root process*, which lives on
        # the root host, so these are remote paths; they are copied back after
        # the cell closes.
        ppl_path = "/tmp/evd_{0}.ppl.jsonl".format(tag)
        ssh(model["root"]["host"], "rm -f {0}".format(ppl_path), timeout=30)
        root_env["EDGEVISOR_TEACHER_FORCE_EVAL_LAST"] = str(eval_last)
        root_env["EDGEVISOR_EVAL_PPL_FILE"] = ppl_path
        # Teacher-forced scoring needs the root's own logits on every step.
        sampling = "0"

    assert_ports_free(model)
    kill_root(model)
    start_workers(model, dict(env))
    cmd = root_remote_cmd(model, prompt_remote, seq, steps, "f32", "wired",
                          extra_flags=extra, envs=root_env, sampling=sampling)
    res = launch_root(model, cmd, tag)
    stop_marker = ""
    killed_ok = None
    try:
        if kind == "latency":
            got = res.wait_position(kill_pos, timeout=1800)
            if got < kill_pos:
                res.error = (res.error + " never reached pos={0} (last={1})".format(
                    kill_pos, got)).strip()
            else:
                _, _, killed_ok = kill_worker(model, 1)
                res.killed_at = got
                res.t_kill = time.time()
                stop_marker = res.wait_any(
                    ("[failover] takeover", "[failover] stop", "Critical error",
                     "inference stopped"), timeout=180)
                after = res.wait_position(kill_pos + 1, timeout=240)
                if after > got:
                    res.t_resume = time.time()
        else:
            target = kill_pos + EVAL_WARM
            deadline = time.time() + 2400
            while time.time() < deadline:
                body = res.text
                if PPL_HEADER_RE.search(body):
                    starts = [int(x.group("ts")) for x in MB_TRACE_RE.finditer(body)]
                    if starts and max(starts) >= target:
                        _, _, killed_ok = kill_worker(model, 1)
                        res.killed_at = max(starts)
                        res.t_kill = time.time()
                        break
                if res._done.is_set():
                    break
                time.sleep(0.1)
            stop_marker = res.wait_any(
                ("[failover] takeover", "[failover] stop", "Critical error",
                 "inference stopped", "[ppl-eval] tokens="), timeout=900)
        finish_root(res, timeout=2400)
    finally:
        wlogs = fetch_worker_logs(model)
        local_ppl = ""
        if ppl_path:
            local_ppl = os.path.join(LOG_DIR, os.path.basename(ppl_path))
            subprocess.run(["scp"] + SSH_OPTS +
                           ["{0}:{1}".format(model["root"]["host"], ppl_path),
                            local_ppl],
                           capture_output=True, text=True, timeout=180)
        kill_root(model)
        stop_workers(model)
        if ppl_path:
            ssh(model["root"]["host"], "rm -f {0}".format(ppl_path), timeout=30)

    texts = {"root": res.text}
    for w in model["workers"]:
        texts["w_" + w["host"]] = wlogs.get(w["host"], "")
    all_text = "\n".join(texts.values())
    take = TAKEOVER_RE.search(all_text)
    stops = [m.groupdict() for m in FAILOVER_STOP_RE.finditer(all_text)]
    converts = [m.groupdict() for m in KV_TAKEOVER_CONVERT_RE.finditer(all_text)]
    if not converts:
        converts = [m.groupdict() for m in KV_CONVERT_RE.finditer(all_text)]
    kv = parse_kv_memory(texts)
    tokens = res.positions()
    killed_at = res.killed_at
    before = [w for p, w in tokens if killed_at is not None and p <= killed_at]
    after = [w for p, w in tokens if killed_at is not None and p > killed_at]
    tpot_before, tpot_after = median(before), median(after)
    mb = [m for m in MB_TRACE_RE.finditer(res.text) if int(m.group("node")) == 0]

    rec = {
        "run_id": tag, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": model_key, "kind": kind, "repeat": repeat,
        "primary_kv_type": "f32", "shadow_kv_type": shadow, "seq_len": seq,
        "depth_spec": model["cover_spec"], "kill_stage": 1,
        "kill_node": model["workers"][0]["host"], "kill_pos": kill_pos,
        "prompt_tokens": prompt_tokens,
        "killed_at_pos": killed_at if killed_at is not None else "",
        "kill_to_first_token_ms": (
            round(1000.0 * (res.t_resume - res.t_kill), 1)
            if res.t_resume and res.t_kill else ""),
        "rc": res.rc, "status": "",
        "takeover_seen": 1 if take else 0,
        "takeover_detail": ("" if take is None else
                            "prev={prev} front=[{pb},{pe}) next={next} "
                            "back=[{nb},{ne})".format(**take.groupdict())),
        "stop_reasons": ";".join(sorted({s["reason"] for s in stops})),
        "convert_count": len(converts),
        "convert_us_total": sum(int(c["us"]) for c in converts),
        "convert_kinds": ",".join(sorted({"{0}->{1}".format(c["src"], c["dst"])
                                          for c in converts})),
        "tokens_before": len(before), "tokens_after": len(after),
        "tpot_before_ms": fnum(tpot_before, 3), "tpot_after_ms": fnum(tpot_after, 3),
        "tpot_ratio": (fnum(tpot_after / tpot_before, 3)
                       if tpot_before and tpot_after else ""),
        "ttft_prefill_ms": fnum(sum(int(m.group("fwd")) for m in mb) / 1000.0, 3),
        "eval_last": eval_last, "split_pos": "",
        "pre_n": "", "pre_mean_nll": "", "pre_ppl": "", "post_n": "",
        "post_mean_nll": "", "post_ppl": "", "post48_n": "", "post48_mean_nll": "",
        "post48_ppl": "", "pre_top1_rate": "", "post_top1_rate": "",
        "ref_shadow": "f32",
        "post_ppl_rel_pct_vs_f32": "", "post48_ppl_rel_pct_vs_f32": "",
        "kv_shadow_bytes_sum": (sum(r["shadow_kv_bytes"] for r in kv) if kv else ""),
        "kv_total_bytes_sum": (sum(r["total_kv_bytes"] for r in kv) if kv else ""),
        "errors": "; ".join(
            ([stop_marker] if stop_marker in ("Critical error", "inference stopped")
             else []) + error_lines(res.text)[:2]),
        "wall_s": fnum(res.wall_s, 1),
    }
    if killed_ok is False:
        rec["errors"] = (rec["errors"] + "; kill did not land on an edgevisor pid"
                         ).strip("; ")
    if kind == "quality":
        hdr = PPL_HEADER_RE.search(res.text)
        if hdr:
            rec["split_pos"] = int(hdr.group(2))
        rows = read_ppl_jsonl(local_ppl)
        split_at = killed_at if killed_at is not None else kill_pos
        pre = [r for r in rows if int(r["pos"]) <= split_at]
        post = [r for r in rows if int(r["pos"]) > split_at]
        post48 = post[:48]
        rec["pre_n"], rec["post_n"], rec["post48_n"] = len(pre), len(post), len(post48)
        for label, subset in (("pre", pre), ("post", post), ("post48", post48)):
            if not subset:
                continue
            nll = sum(float(r["nll"]) for r in subset) / len(subset)
            rec[label + "_mean_nll"] = round(nll, 6)
            rec[label + "_ppl"] = round(math.exp(nll), 4)
            top1 = sum(1 for r in subset if int(r["argmax"]) == int(r["target"]))
            rec[label.replace("48", "") + "_top1_rate"] = round(
                top1 / float(len(subset)), 4)
        if not post:
            rec["errors"] = (rec["errors"] + "; no post-takeover eval rows"
                             ).strip("; ")
    if take:
        rec["status"] = "takeover"
    elif stops:
        rec["status"] = "stopped:" + ",".join(sorted({s["reason"] for s in stops}))
    elif rec["errors"]:
        rec["status"] = "error"
    else:
        rec["status"] = "no-marker"
    log("[2c] {0} status={1} killed_at={2} lat={3}ms conv={4}/{5}us tpot {6}->{7} "
        "pre_n={8} post_n={9} post_ppl={10} rc={11}".format(
            tag, rec["status"], rec["killed_at_pos"], rec["kill_to_first_token_ms"],
            rec["convert_count"], rec["convert_us_total"], rec["tpot_before_ms"],
            rec["tpot_after_ms"], rec["pre_n"], rec["post_n"], rec["post_ppl"],
            res.rc))
    return rec


def phase_p2c(args):
    ensure_dirs()
    path = os.path.join(DATA_DIR, TAKEOVER_CSV)
    done = done_keys(path, ("model", "kind", "shadow_kv_type", "repeat"),
                     valid_key="status")
    for model_key in args.models:
        model = MODELS[model_key]
        for kind in ("latency", "quality"):
            for repeat in range(1, args.repeats + 1):
                for shadow in SHADOWS:
                    key = (model_key, kind, shadow, str(repeat))
                    if key in done:
                        log("[2c] skip {0}".format(key))
                        continue
                    try:
                        rec = run_takeover_cell(model, model_key, shadow, repeat,
                                                kind, args)
                    except Exception as exc:
                        rec = {k: "" for k in TAKEOVER_FIELDS}
                        rec.update({
                            "run_id": "P2C_{0}_{1}_{2}_r{3}".format(
                                model_key.replace(".", "_"), kind, shadow, repeat),
                            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "model": model_key, "kind": kind, "repeat": repeat,
                            "shadow_kv_type": shadow, "status": "aborted",
                            "errors": "{0}: {1}".format(type(exc).__name__,
                                                        str(exc)[:250])})
                        log("[2c] WARNING cell aborted: {0}".format(rec["errors"]))
                        for fn in (lambda: kill_root(model),
                                   lambda: stop_workers(model)):
                            try:
                                fn()
                            except Exception:
                                pass
                    append_csv(path, rec, TAKEOVER_FIELDS)
                    done.add(key)
    finalize_takeover_quality()


def finalize_takeover_quality():
    """Fill the q4/q2 quality columns against the f32-shadow takeover."""
    path = os.path.join(DATA_DIR, TAKEOVER_CSV)
    rows = read_csv(path)
    if not rows:
        return
    refs = {}
    for row in rows:
        if row.get("shadow_kv_type") == "f32" and row.get("post_ppl"):
            refs[(row.get("model"), row.get("kind"))] = row
    for row in rows:
        ref = refs.get((row.get("model"), row.get("kind")))
        if ref is None:
            continue
        for col in ("post_ppl", "post48_ppl"):
            ref_v, cur_v = ref.get(col), row.get(col)
            if not ref_v or not cur_v:
                continue
            try:
                rel = 100.0 * (float(cur_v) - float(ref_v)) / float(ref_v)
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            row[col.replace("_ppl", "_ppl_rel_pct_vs_f32")] = round(rel, 4)
        row["ref_shadow"] = "f32"
    write_csv(path, rows, TAKEOVER_FIELDS)


# ---------------------------------------------------------------------------
# Cluster state / cleanup / smoke
# ---------------------------------------------------------------------------

STATE_CMD = (
    "echo -n 'edgevisor: '; ps -eo comm= 2>/dev/null | grep -cx 'edgevisor'; "
    "echo -n 'ports: '; ss -ltn 2>/dev/null | grep -cE ':(3250[1-4]) ' || true; "
    "echo -n 'pidfiles: '; ls /tmp/evd_w_3250*.pid 2>/dev/null | wc -l"
)


def cluster_state(verbose=True):
    out = ssh_many([(h, STATE_CMD) for h in ALL_HOSTS], timeout=60)
    state = {}
    for h in ALL_HOSTS:
        rc, text, _ = out.get(h, (1, "", ""))
        nums = re.findall(r":\s*(\d+)", (text or "").strip())
        state[h] = {
            "procs": int(nums[0]) if len(nums) > 0 else -1,
            "ports": int(nums[1]) if len(nums) > 1 else -1,
            "pidfiles": int(nums[2]) if len(nums) > 2 else -1,
        }
    state["rog"]["vram_mib"] = vram_used_mib("rog")
    if verbose:
        for h in ALL_HOSTS:
            log("[state] {0}: edgevisor_procs={1} busy_pp_ports={2} "
                "stale_pidfiles={3}".format(h, state[h]["procs"], state[h]["ports"],
                                            state[h]["pidfiles"]))
        log("[state] rog: vram_used={0} MiB".format(state["rog"]["vram_mib"]))
    return state


CLEAN_PATTERNS = ("/tmp/evd_w_3250*.pid", "/tmp/evd_w_3250*.log",
                  "/tmp/evd_root.pid", "/tmp/evd_prompt_*.txt",
                  "/tmp/evd_make_sparse_model.py", "/tmp/evd_qwen3_8b_stage2.m*",
                  "/tmp/evq_prompt_*", "/tmp/evq_w_3250*.pid")
# A root-owned artefact cannot be unlinked by the unprivileged account the suite
# runs under, but its content is still removable: emptying it is what matters.
TRUNCATE_PATTERNS = ("/tmp/evd_P2C_*.ppl.jsonl",)


def cleanup_all():
    """Teardown by recorded PID only, then remove every /tmp/evd_* artefact."""
    for model_key in MODELS:
        model = MODELS[model_key]
        kill_root(model)
        for w in model["workers"]:
            kill_by_pidfile(w["host"], worker_pid_file(w["port"]), "TERM")
    time.sleep(2.0)
    for model_key in MODELS:
        model = MODELS[model_key]
        for w in model["workers"]:
            kill_by_pidfile(w["host"], worker_pid_file(w["port"]), "KILL")
            ssh(w["host"], "rm -f {0}".format(worker_pid_file(w["port"])), timeout=25)
        for w in model["workers"]:
            if w.get("model_mount"):
                unmount_model_mount(w)
    # Anything still holding one of the four PP ports is a worker this driver
    # started earlier and lost the pid file of. Reap it by socket owner so the
    # cluster is genuinely idle, not just free of pid files.
    seen = set()
    stray = []
    for model_key in MODELS:
        for w in MODELS[model_key]["workers"]:
            if (w["host"], w["port"]) in seen:
                continue
            seen.add((w["host"], w["port"]))
            stray.append(w)
    threads = []
    for w in stray:
        t = threading.Thread(target=reap_stale_worker, args=(w,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join(timeout=60)
    time.sleep(1.0)
    for host in ALL_HOSTS:
        ssh(host, "rm -f " + " ".join(CLEAN_PATTERNS), timeout=60)
        ssh(host, "for f in " + " ".join(TRUNCATE_PATTERNS) +
                 '; do [ -e "$f" ] && : > "$f"; done; true', timeout=60)
    return cluster_state()


def phase_verify(args):
    ensure_dirs()
    return cluster_state()


def phase_smoke(args):
    """Prove the two new mechanisms before spending a sweep on them."""
    ensure_dirs()
    model_key = args.models[0]
    model = MODELS[model_key]
    if model_key == "llama3.2-3b":
        seq, prefill, decode = 1024, 64, 24
    else:
        seq, prefill, decode = 512, 64, 16
    prompt_remote, _ = prepare_prompt(model, model_key, "smoke", prefill)
    for arm in ("dynamic", "f32"):
        tag = "SMK_{0}_{1}".format(model_key.replace(".", "_"), arm)
        res, wlogs = run_cell(model, "wired", arm, seq, prefill + 1 + decode,
                              prompt_remote, tag,
                              root_env={"EDGEVISOR_PP_DYNAMIC_TRACE": "1"},
                              timeout=3600)
        texts = {"root": res.text}
        for w in model["workers"]:
            texts["w_" + w["host"]] = wlogs.get(w["host"], "")
        dyn = parse_pp_dynamic(texts)
        log("[smoke] {0} rc={1} tokens={2} dyn_nodes={3}".format(
            tag, res.rc, len(res.positions()), len(dyn)))
        for r in sorted(dyn, key=lambda x: x["node"]):
            log("[smoke]   node={0} {1} f32s={2} q80s={3} down={4} ewma={5:.1f} "
                "rtt={6:.0f} last={7:.1f}".format(
                    r["node"], r["wire_mode"], r["f32_sends"], r["q80_sends"],
                    r["down_switches"], r["ewma_mbps"], r["rtt_us"],
                    r["last_sample_mbps"]))
        if not dyn:
            log("[smoke]   no [pp-dynamic-summary] lines")
        errs = error_lines(res.text)
        if errs:
            log("[smoke]   errors: " + "; ".join(errs[:3]))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

PHASES = ("smoke", "p1a", "p1b", "p2a", "p2b", "p2c", "all", "verify",
          "cleanup", "state")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="state", choices=PHASES)
    ap.add_argument("--models", default="llama3.2-3b,qwen3-8b,qwen3-14b")
    ap.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--seqs", default="",
                    help="restrict 2A to these seq lengths (comma separated)")
    ap.add_argument("--budgets", default="",
                    help="restrict 2B to these budgets in MiB (comma separated)")
    args = ap.parse_args()
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in args.models:
        if m not in MODELS:
            raise SystemExit("unknown model {0}".format(m))
    globals()["DATA_DIR"] = args.data_dir
    ensure_dirs()
    log("[env] data={0} logs={1}".format(DATA_DIR, LOG_DIR))
    if args.phase == "state":
        cluster_state()
    elif args.phase == "verify":
        phase_verify(args)
    elif args.phase == "cleanup":
        cluster_state()
        cleanup_all()
    elif args.phase == "smoke":
        phase_smoke(args)
    elif args.phase == "p1a":
        phase_p1a(args)
    elif args.phase == "p1b":
        phase_p1b(args)
    elif args.phase == "p2a":
        phase_p2a(args)
    elif args.phase == "p2b":
        phase_p2b(args)
    elif args.phase == "p2c":
        phase_p2c(args)
    elif args.phase == "all":
        phase_p1a(args)
        phase_p1b(args)
        phase_p2a(args)
        phase_p2b(args)
        phase_p2c(args)


if __name__ == "__main__":
    main()
