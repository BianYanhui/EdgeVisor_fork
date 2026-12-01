#!/usr/bin/env python3
"""Q80 PP activation suite on the 5-node heterogeneous edge cluster.

Topology (fixed by the hardware):

  llama3.2-3b   root = rog (Vulkan, --gpu-index 1, CWD must be the repo so the
                ./src/nn/vulkan/*.spv shaders resolve), then four Jetson CUDA
                workers nano2 -> nx1 -> nano1 -> nx2 with '1@8*1@6*1@4*1@5*1@5'.

  qwen3-8b      root = nx1 (CUDA, the only box that stores the model), then
                nx2 (CUDA) -> rog (Vulkan worker, --gpu-index 1) -> nano1 ->
                nano2 with '1@10*1@10*1@8*1@4*1@4' (10+10+8+4+4 of 36 layers).

The single independent variable is the PP *activation* wire precision:

    arm f32   --pp-float-type f32   (dim*4 B/token: 12288 llama, 16384 qwen)
    arm q80   --pp-float-type q80   (dim*1.0625 B/token: 3264 llama, 4352 qwen)

Everything else inside a cell is pinned: model, PP ratios, prompt bytes, window,
prefill, decode budget, --buffer-float-type q80, sampling (temperature 0, seed
42), --last-stage-sampling, --benchmark.  The two networks (wired / hybrid
Wi-Fi) change only the addresses the root dials, never the recipe, so a delta
between arms is attributable to the activation pipe and a delta between nets
is attributable to the link.

Process discipline
------------------
* Every worker/root writes its *own* PID before ``exec``::

      bash -c 'echo $$ > /tmp/evq_w_<port>.pid; exec <bin> worker ...'

  so the pid file names the exact process that owns the port.  Teardown reads
  that PID, verifies the process really is an edgevisor binary, and signals
  only that PID.  ``pkill`` is never used, and the kill is guarded by
  ``[ -n "$P" ]`` so an empty pid file can never become ``kill -TERM 0``
  (which would signal the whole remote process group).
* Ports 32501..32504 are checked on the owning box before every cell.
* Hybrid runs ping every Wi-Fi hop from the node that will actually dial it.

Outputs (default under /tmp/evq_edge_data):
    edge_pp_perf.csv        one row per (model, net, arm, repeat)
    edge_pp_op_timing.csv   one row per (model, arm, node)
    edge_pp_migration.csv   one row per (model, arm)

Usage
-----
    python3 run_edge_q80_pp.py --phase smoke
    python3 run_edge_q80_pp.py --phase perf
    python3 run_edge_q80_pp.py --phase ops
    python3 run_edge_q80_pp.py --phase migration
    python3 run_edge_q80_pp.py --phase all
    python3 run_edge_q80_pp.py --phase verify
    python3 run_edge_q80_pp.py --phase cleanup
"""

import argparse
import csv
import hashlib
import json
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
    "-o", "ControlPath=/tmp/evq_ssh_%r@%h:%p",
    "-o", "ControlPersist=300",
]

PP_PORTS = [32501, 32502, 32503, 32504]
ROOT_PID_FILE = "/tmp/evq_root.pid"
ROOT_LAUNCHER = "/tmp/evq_root.sh"
PLAN_HELPER = "/tmp/evq_plan_send.py"
DEPTH_2 = "2,2;2,2;2,2;2,2"        # 5 stages -> 4 boundaries, 2 copies per side

# ---------------------------------------------------------------------------
# Cluster / model description
# ---------------------------------------------------------------------------

MODELS = {
    "llama3.2-3b": {
        "dim": 3072,
        "n_layers": 28,
        "ratios": "1@8*1@6*1@4*1@5*1@5",
        "root": {
            "host": "rog",
            "cwd": "/home/cc/EdgeVisor-mpq/EdgeVisor",
            "bin": "./edgevisor",
            "backend": "vulkan",
            "gpu": 1,
            "threads": "--nthreads 1",
            "model": "/home/cc/models/llama3.2_3b_instruct_q40/"
                     "dllama_model_llama3.2-3b-instruct_q40.m",
            "tokenizer": "/home/cc/models/llama3.1_instruct_q40/"
                         "dllama_tokenizer_llama_3_1.t",
        },
        "workers": [
            {"host": "nano2", "stage": 1, "port": 32501, "backend": "cuda", "gpu": 0},
            {"host": "nx1", "stage": 2, "port": 32502, "backend": "cuda", "gpu": 0},
            {"host": "nano1", "stage": 3, "port": 32503, "backend": "cuda", "gpu": 0},
            {"host": "nx2", "stage": 4, "port": 32504, "backend": "cuda", "gpu": 0},
        ],
        "nets": {
            # stage0 <-> stage1 stays on the 192.168.137.x wired segment
            "wired": ["192.168.137.16:32501", "192.168.137.13:32502",
                      "192.168.137.18:32503", "192.168.137.15:32504"],
            # the last three hops ride 192.168.8.x Wi-Fi
            "hybrid_wifi": ["192.168.137.16:32501", "192.168.8.46:32502",
                            "192.168.8.53:32503", "192.168.8.23:32504"],
        },
        "decode_perf": 48,
        "decode_ops": 24,
    },
    "qwen3-8b": {
        "dim": 4096,
        "n_layers": 36,
        "ratios": "1@10*1@10*1@8*1@4*1@4",
        "root": {
            "host": "nx1",
            "cwd": "/home/jetson",
            "bin": "/home/jetson/edgevisor_mpq",
            "backend": "cuda",
            "gpu": 0,
            "threads": "",
            "model": "/home/jetson/cc/models/qwen3_8b_q40/dllama_model_qwen3_8b_q40.m",
            "tokenizer": "/home/jetson/cc/models/qwen3_8b_q40/"
                         "dllama_tokenizer_qwen3_8b_q40.t",
        },
        "workers": [
            {"host": "nx2", "stage": 1, "port": 32501, "backend": "cuda", "gpu": 0},
            {"host": "rog", "stage": 2, "port": 32502, "backend": "vulkan", "gpu": 1,
             "cwd": "/home/cc/EdgeVisor-mpq/EdgeVisor", "bin": "./edgevisor",
             "threads": "--nthreads 1",
             # rog has ~2 GiB free and the model is 6.7 GB, so the weights are
             # not copied there. The worker gets a sparse, offset-exact replica
             # holding only the layers stage 2 owns, built from nx1 over a
             # read-only SFTP mount.
             "model_mount": {"source": "jetson@192.168.137.13",
                             "remote_dir": "/home/jetson/cc/models/qwen3_8b_q40",
                             "model_file": "dllama_model_qwen3_8b_q40.m"},
             "sparse_model": {"path": "/tmp/evq_qwen3_8b_stage2.m", "stage": 2}},
            {"host": "nano1", "stage": 3, "port": 32503, "backend": "cuda", "gpu": 0},
            {"host": "nano2", "stage": 4, "port": 32504, "backend": "cuda", "gpu": 0},
        ],
        "nets": {
            "wired": ["192.168.137.15:32501", "192.168.137.20:32502",
                      "192.168.137.18:32503", "192.168.137.16:32504"],
            "hybrid_wifi": ["192.168.137.15:32501", "192.168.8.49:32502",
                            "192.168.8.53:32503", "192.168.8.45:32504"],
        },
        "decode_perf": 32,
        "decode_ops": 16,
    },
}

ARMS = ("f32", "q80")
NETS = ("wired", "hybrid_wifi")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
LOG_DIR = "/tmp/evq_edge_logs"
PROMPT_DIR = os.path.join(LOG_DIR, "prompts")
CALIB_JSON = os.path.join(LOG_DIR, "prompt_calibration.json")

PERF_CSV = "edge_pp_perf.csv"
OPS_CSV = "edge_pp_op_timing.csv"
MIG_CSV = "edge_pp_migration.csv"

DEFAULT_PREFILL = 512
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
    """Run a command on a host; returns (rc, stdout, stderr)."""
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


def push_file(host, remote_path, local_path):
    p = subprocess.run(["scp"] + SSH_OPTS + [local_path,
                                             "{0}:{1}".format(host, remote_path)],
                       capture_output=True, text=True, timeout=300,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError("scp to {0} failed: {1}".format(host, p.stderr[:300]))


def push_text(host, remote_path, text):
    local = os.path.join(LOG_DIR, "push_{0}".format(os.path.basename(remote_path)))
    with open(local, "w") as fh:
        fh.write(text)
    push_file(host, remote_path, local)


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


def done_keys(path, fields):
    return set(tuple(row.get(k, "") for k in fields) for row in read_csv(path))


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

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
SUFFIX = ("\n\nQuestion: In one sentence, what does the note measure, and why does "
          "it interleave repeated trials?\nAnswer:")
MIG_PROMPT = (
    "<|start_header_id|>user<|end_header_id|>\n\n"
    "Describe how a pipeline parallel inference engine keeps serving tokens after "
    "one of its devices disappears, and what the surviving devices must already "
    "hold for that to work.<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n")


def build_prompt(target_tokens, chars_per_token):
    target_chars = int(target_tokens * chars_per_token)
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


def prompt_remote_path(model_key, seq):
    return "/tmp/evq_prompt_{0}_s{1}.txt".format(model_key.replace(".", "_"), seq)


# ---------------------------------------------------------------------------
# Ports and PIDs
# ---------------------------------------------------------------------------


def port_listening(host, port):
    rc, out, _ = ssh(host, "ss -ltn 2>/dev/null | grep -cF ':{0} ' || true".format(port),
                     timeout=25)
    txt = (out or "").strip()
    return bool(txt) and txt.isdigit() and int(txt) > 0


def assert_ports_free(model):
    jobs = [(w["host"], "ss -ltn 2>/dev/null | grep -F ':{0} ' || true".format(w["port"]))
            for w in model["workers"]]
    out = ssh_many(jobs, timeout=40)
    problems = []
    for w in model["workers"]:
        rc, text, _ = out.get(w["host"], (1, "", ""))
        if (text or "").strip():
            m = re.search(r"pid=(\d+)", text)
            owner = m.group(1) if m else "?"
            problems.append("{0}:{1} busy (pid={2})".format(w["host"], w["port"], owner))
    if problems:
        raise RuntimeError("experiment ports occupied: " + "; ".join(problems))
    log("[ports] 32501..32504 free on " + ", ".join(w["host"] for w in model["workers"]))


def pid_of(host, pid_file):
    rc, out, _ = ssh(host, "cat {0} 2>/dev/null || true".format(pid_file), timeout=25)
    out = (out or "").strip()
    return int(out) if out.isdigit() else None


def alive(host, pid):
    rc, out, _ = ssh(host, "kill -0 {0} 2>/dev/null && echo alive || echo gone".format(pid),
                     timeout=25)
    return "alive" in (out or "")


# Guarded teardown. The pid file is read, its emptiness is checked, and the
# target is verified to be an edgevisor process before it is signalled. This is
# what keeps an empty file from expanding to `kill -TERM 0`.
KILL_TPL = (
    "P=$(cat {pid} 2>/dev/null); "
    "if [ -n \"$P\" ] && ps -p \"$P\" -o args= 2>/dev/null | grep -q edgevisor; then "
    "kill -{sig} \"$P\" 2>/dev/null; fi; true"
)


def kill_by_pidfile(host, pid_file, sig="TERM"):
    return ssh(host, KILL_TPL.format(pid=pid_file, sig=sig), timeout=40)


def worker_pid_file(port):
    return "/tmp/evq_w_{0}.pid".format(port)


def worker_log_file(port):
    return "/tmp/evq_w_{0}.log".format(port)


GVFS_RUN_DIR = "/run/user/1000/gvfs"
SPARSE_TOOL = "/tmp/evq_make_sparse_model.py"


def gvfs_mount_path(source, remote_dir):
    """Path the GVFS SFTP backend exposes for a remote directory.

    GVFS names the mount ``sftp:host=<host>,user=<user>``; omitting the user
    component yields a path that exists but never resolves, so it is built from
    the same ``user@host`` string that was mounted.
    """
    local, _, host = source.rpartition("@")
    return "{0}/sftp:host={1},user={2}{3}".format(GVFS_RUN_DIR, host, local, remote_dir)


def ensure_model_mount(w):
    """Expose a remote model directory to a worker that cannot store it.

    A read-only GVFS SFTP mount gives the loader ordinary file semantics
    (``open`` + aligned ``mmap``) without moving a byte onto the worker's disk.
    It is idempotent: an existing mount is reused, and only teardown removes it.
    """
    mm = w.get("model_mount")
    if not mm:
        return None
    host = w["host"]
    source = mm["source"]
    remote_dir = mm["remote_dir"]
    mount = gvfs_mount_path(source, remote_dir)
    model = "{0}/{1}".format(mount, mm["model_file"])
    probe = ("export XDG_RUNTIME_DIR=/run/user/1000; "
             "if [ -r {model} ]; then echo MOUNTED; else "
             "gio mount 'sftp://{src}/' >/dev/null 2>&1; sleep 1; "
             "[ -r {model} ] && echo MOUNTED || echo FAILED; fi").format(
                 model=shlex.quote(model), src=source)
    rc, out, err = ssh(host, probe, timeout=120)
    if "MOUNTED" not in (out or ""):
        raise RuntimeError(
            "cannot mount {0}:{1} on {2} (rc={3}): {4}".format(
                source, remote_dir, host, rc, ((out or "") + (err or ""))[:300]))
    return {"model": model, "mount": mount}


def ensure_sparse_model(w, model):
    """Give a disk-tight worker a local, offset-exact subset of the weights.

    ``rog`` has ~2 GiB free against a 6.7 GB model, and the loader mmaps only the
    layer ranges the stage owns. A sparse file carrying real bytes at exactly
    those offsets therefore loads at local-disk speed while costing a fraction of
    the model (stage 2 of Qwen3 8B needs 829 MB instead of 6.3 GB), and because
    every offset is preserved the loader's own mmap arithmetic still holds.
    """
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
    if not os.path.exists(SPARSE_TOOL):
        raise RuntimeError("missing sparse tool {0}".format(SPARSE_TOOL))
    p = subprocess.run(["scp"] + SSH_OPTS + [SPARSE_TOOL,
                                             "{0}:{1}".format(w["host"], SPARSE_TOOL)],
                       capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        raise RuntimeError("cannot push sparse tool to {0}: {1}".format(
            w["host"], p.stderr[:200]))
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


def worker_launch_cmd(w, extra_env=None, model_path=None):
    """Start one worker, recording the exact PID of the process that listens.

    ``bash -c 'echo $$ > pid; exec <bin> worker ... > log 2>&1'`` is what makes
    the PID honest: bash writes its own PID and then *replaces itself* with the
    binary, so the file names the process that owns the port.  No subshell, no
    ``nohup`` double fork, nothing to guess later.
    """
    port = w["port"]
    parts = ["echo $$ > {0}".format(worker_pid_file(port))]
    for k, v in (extra_env or {}).items():
        parts.append("export {0}={1}".format(k, shlex.quote(str(v))))
    if w.get("cwd"):
        # rog resolves ./src/nn/vulkan/*.spv relative to the working directory.
        parts.append("cd {0}".format(w["cwd"]))
    parts.append("exec {bin} worker --backend {backend} --gpu-index {gpu} "
                 "--port {port}{threads}{model} > {log} 2>&1".format(
                     bin=w.get("bin", "/home/jetson/edgevisor_mpq"),
                     backend=w.get("backend", "cuda"),
                     gpu=w.get("gpu", 0),
                     port=port,
                     threads=(" " + w["threads"]) if w.get("threads") else "",
                     model=(" --model " + shlex.quote(model_path)) if model_path else "",
                     log=worker_log_file(port)))
    inner = "; ".join(parts)
    return "bash -c {0} > /dev/null 2>&1 &".format(shlex.quote(inner))


def start_workers(model, extra_env=None):
    """Start the four workers and wait until each has a listener and a PID."""
    failures = []
    threads = []

    def go(w):
        local = ensure_sparse_model(w, model)
        mount = ensure_model_mount(w) if not local else None
        model_path = local or (mount["model"] if mount else w.get("local_model"))
        rc, _, err = ssh(w["host"], worker_launch_cmd(w, extra_env, model_path),
                         timeout=60)
        if rc != 0:
            failures.append("{0}: {1}".format(w["host"], err[:200]))

    for w in model["workers"]:
        t = threading.Thread(target=go, args=(w,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join(timeout=120)
    if failures:
        raise RuntimeError("worker launch failed: " + "; ".join(failures))

    deadline = time.time() + 240
    pending = {w["host"]: w for w in model["workers"]}
    while pending and time.time() < deadline:
        jobs = [(host, "ss -ltn 2>/dev/null | grep -cF ':{0} '; cat {1} 2>/dev/null || true"
                 .format(pending[host]["port"], worker_pid_file(pending[host]["port"])))
                for host in pending]
        out = ssh_many(jobs, timeout=40)
        for host in list(pending):
            rc, text, _ = out.get(host, (1, "", ""))
            lines = [p.strip() for p in (text or "").strip().splitlines() if p.strip()]
            listening = bool(lines) and lines[0].isdigit() and int(lines[0]) > 0
            pid_ok = len(lines) > 1 and lines[1].isdigit()
            if listening and pid_ok:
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
    """Kill exactly the PIDs this driver started, then verify the ports."""
    for w in model["workers"]:
        kill_by_pidfile(w["host"], worker_pid_file(w["port"]), "TERM")
    time.sleep(1.5)
    for w in model["workers"]:
        kill_by_pidfile(w["host"], worker_pid_file(w["port"]), "KILL")
        ssh(w["host"], "rm -f {0}".format(worker_pid_file(w["port"])), timeout=25)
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
                leftover.append((w["host"], w["port"]))
        if not leftover:
            break
        time.sleep(1.5)
    if leftover:
        log("[teardown] WARNING still listening: {0}".format(leftover))
    else:
        log("[teardown] all four worker ports closed")
    return not leftover


def kill_root(model):
    host = model["root"]["host"]
    kill_by_pidfile(host, ROOT_PID_FILE, "TERM")
    pid = pid_of(host, ROOT_PID_FILE)
    if pid:
        deadline = time.time() + 10
        while time.time() < deadline and alive(host, pid):
            time.sleep(0.5)
        if alive(host, pid):
            kill_by_pidfile(host, ROOT_PID_FILE, "KILL")
    ssh(host, "rm -f {0}".format(ROOT_PID_FILE), timeout=25)


def vram_used_mib(host="rog"):
    rc, out, _ = ssh(host, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits "
                           "2>/dev/null | head -1", timeout=30)
    txt = (out or "").strip()
    return int(txt) if txt.isdigit() else None


# ---------------------------------------------------------------------------
# Reachability preflight (hybrid Wi-Fi hops)
# ---------------------------------------------------------------------------


def ping_from(src_host, dst_ip, count=2):
    rc, out, _ = ssh(src_host, "ping -c {0} -W 2 {1} 2>&1 | tail -2".format(count, dst_ip),
                     timeout=40)
    ok = " 0% packet loss" in (out or "")
    return ok, (out or "").strip().replace("\n", " ")[:160]


def preflight_net(model, net):
    """Check that every Wi-Fi hop the chain will dial is reachable.

    The root dials worker 1; each worker dials the next one.  A hybrid run is
    only meaningful if nano2 can reach nx1 at its Wi-Fi address and so on down
    the chain, which is what this checks before any root starts.
    """
    if net == "wired":
        return True
    addrs = model["nets"][net]
    chain = [model["root"]["host"]] + [w["host"] for w in model["workers"]]
    problems = []
    for i, addr in enumerate(addrs):
        ip = addr.split(":")[0]
        src = chain[i]
        if ip.startswith("192.168.137."):
            continue  # wired hop, covered by the port check
        ok, detail = ping_from(src, ip)
        log("[preflight] {0} -> {1} ({2}) {3}".format(
            src, ip, net, "ok" if ok else "FAIL " + detail))
        if not ok:
            problems.append("{0}->{1}".format(src, ip))
    if problems:
        raise RuntimeError("hybrid Wi-Fi hops unreachable: " + ", ".join(problems))
    return True


# ---------------------------------------------------------------------------
# Root launcher
# ---------------------------------------------------------------------------

ROOT_LAUNCHER_BODY = r"""#!/bin/bash
# Installed by run_edge_q80_pp.py.  Args:
#   <prompt_file> <seq> <steps> <arm> <ratios> <workers> <extra> <tag> <envs>
# Writes its own PID before exec'ing, so teardown can name the exact process.
set -u
PROMPT_FILE="$1"; SEQ="$2"; STEPS="$3"; ARM="$4"; RATIOS="$5"; WORKERS="$6"; EXTRA="$7"; TAG="$8"; ENVS="${9:-}"
CWD="__CWD__"; BIN="__BIN__"; MODEL="__MODEL__"; TOKENIZER="__TOKENIZER__"
BACKEND="__BACKEND__"; GPU="__GPU__"; THREADS="__THREADS__"

cd "$CWD" || { echo "cannot cd to $CWD"; exit 90; }
echo $$ > /tmp/evq_root.pid

export EDGEVISOR_IGNORE_EOS=1
export EDGEVISOR_TOKEN_TIMING_PRINT=1
export EDGEVISOR_MICROBATCH_TRACE=1
export EDGEVISOR_MICROBATCH_RUN_ID="$TAG"
# Anything that could change the graph or the wire format must come from this
# run's command line, never from an inherited shell.
unset EDGEVISOR_PP_OP_TIMING EDGEVISOR_SYNC_ENV_VARS EDGEVISOR_KV_OP_TIMING
unset EDGEVISOR_PP_FLOAT_TYPE EDGEVISOR_KV_FLOAT_TYPE EDGEVISOR_SHADOW_KV_TYPE
unset EDGEVISOR_BUBBLE_SHADOW_KV EDGEVISOR_BUBBLE_SHADOW_KV_DURING_FORWARD
unset EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS EDGEVISOR_LAST_STAGE_SAMPLING
unset EDGEVISOR_TCP_USER_TIMEOUT_MS

if [ "${EVQ_OP_TIMING:-0}" = "1" ]; then
  export EDGEVISOR_PP_OP_TIMING=1
  export EDGEVISOR_SYNC_ENV_VARS=EDGEVISOR_PP_OP_TIMING
fi
if [ "${EVQ_DEPTH:-}" != "" ]; then
  export EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS="$EVQ_DEPTH"
fi
for kv in $ENVS; do export "$kv"; done

STDBUF=""
command -v stdbuf >/dev/null 2>&1 && STDBUF="stdbuf -oL -eL"

exec $STDBUF $BIN inference \
  --model "$MODEL" \
  --tokenizer "$TOKENIZER" \
  --prompt "$(cat "$PROMPT_FILE")" \
  --steps "$STEPS" \
  --ratios "$RATIOS" \
  --workers $WORKERS \
  --gpu-index "$GPU" \
  --backend "$BACKEND" \
  $THREADS \
  --max-seq-len "$SEQ" \
  --buffer-float-type q80 \
  --pp-float-type "$ARM" \
  --temperature 0 \
  --seed 42 \
  --last-stage-sampling \
  --benchmark \
  $EXTRA
"""

PLAN_HELPER_BODY = r'''#!/usr/bin/env python3
"""Send one JSON request to the edgevisor plan-control UDS and print the reply."""
import json
import socket
import sys
import time

sock_path = sys.argv[1]
req = json.loads(sys.argv[2])
deadline = time.time() + 20.0
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(30.0)
while True:
    try:
        s.connect(sock_path)
        break
    except (FileNotFoundError, ConnectionRefusedError) as exc:
        if time.time() > deadline:
            print(json.dumps({"ok": False, "reason": "socket not ready: %s" % exc}))
            sys.exit(3)
        time.sleep(0.2)
s.sendall((json.dumps(req) + "\n").encode())
buf = b""
while b"\n" not in buf:
    chunk = s.recv(65536)
    if not chunk:
        break
    buf += chunk
print(buf.decode("utf-8", "replace").strip())
'''


def install_root_launcher(model):
    root = model["root"]
    body = (ROOT_LAUNCHER_BODY
            .replace("__CWD__", root["cwd"])
            .replace("__BIN__", root["bin"])
            .replace("__MODEL__", root["model"])
            .replace("__TOKENIZER__", root["tokenizer"])
            .replace("__BACKEND__", root["backend"])
            .replace("__GPU__", str(root["gpu"]))
            .replace("__THREADS__", root.get("threads", "")))
    push_text(root["host"], ROOT_LAUNCHER, body)
    push_text(root["host"], PLAN_HELPER, PLAN_HELPER_BODY)
    ssh(root["host"], "chmod +x {0} {1}".format(ROOT_LAUNCHER, PLAN_HELPER), timeout=30)


def root_remote_cmd(model, prompt_remote, seq, steps, arm, workers, extra, tag,
                    op_timing=False, depth=None, envs=None, ratios=None):
    env = []
    if op_timing:
        env.append("EVQ_OP_TIMING=1")
    if depth:
        env.append("EVQ_DEPTH={0}".format(shlex.quote(depth)))
    return "{0}bash {1} {2} {3} {4} {5} {6} {7} {8} {9} {10}".format(
        (" ".join(env) + " ") if env else "",
        ROOT_LAUNCHER,
        shlex.quote(prompt_remote), seq, steps, arm,
        shlex.quote(ratios or model["ratios"]), shlex.quote(workers),
        shlex.quote(extra or ""), shlex.quote(tag),
        shlex.quote(" ".join("{0}={1}".format(k, v) for k, v in (envs or {}).items())))


# ---------------------------------------------------------------------------
# One root launch with timestamped streaming
# ---------------------------------------------------------------------------


TOKEN_E2E_RE = re.compile(
    r"\[token-e2e\] pos=(?P<pos>\d+) token=(?P<token>-?\d+) wall=(?P<wall>[\d.]+)ms")


class RootRun:
    """One `edgevisor inference` invocation, streamed line by line."""

    def __init__(self, tag, host=""):
        self.tag = tag
        self.host = host
        self.rc = None
        self.wall_s = None
        self.log_path = None
        self.lines = []
        self.t_first_token = None
        self.error = ""
        self._lock = threading.Lock()
        self._proc = None
        self._done = threading.Event()

    @property
    def text(self):
        with self._lock:
            return "\n".join(self.lines)

    def max_pos(self):
        last = -1
        for line in self.text.splitlines():
            m = TOKEN_E2E_RE.search(line)
            if m:
                last = max(last, int(m.group("pos")))
        return last

    def positions(self):
        out = []
        for line in self.text.splitlines():
            m = TOKEN_E2E_RE.search(line)
            if m:
                out.append((int(m.group("pos")), float(m.group("wall"))))
        return out

    def wait_position(self, target, timeout=300.0, poll=0.15):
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
    """Start the root and stream its output; returns the live RootRun."""
    res = RootRun(tag, model["root"]["host"])
    res.log_path = os.path.join(LOG_DIR, tag + ".root.log")
    log("[run] {0} -> {1}".format(tag, model["root"]["host"]))
    t0 = time.monotonic()
    fh = open(res.log_path, "w")
    proc = subprocess.Popen(["ssh"] + SSH_OPTS + [model["root"]["host"], remote_cmd],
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
    """Wait for the root to exit, then stamp the transcript with rc and wall."""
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


# ---------------------------------------------------------------------------
# Parsers (field-compatible with the T4 suite)
# ---------------------------------------------------------------------------

PP_COMM_RE = re.compile(
    r"\[pp-comm\] role=(?P<role>\w+) node=(?P<node>\d+) pp_float_type=(?P<type>\S+) "
    r"wire_bytes_per_tok=(?P<wire>\d+) fp32_bytes_per_tok=(?P<fp32>\d+) "
    r"send_calls=(?P<send_calls>\d+) send_wire_bytes=(?P<send_bytes>\d+) "
    r"recv_calls=(?P<recv_calls>\d+) recv_wire_bytes=(?P<recv_bytes>\d+)")

PP_PRECISION_RE = re.compile(
    r"\[pp-precision\] activation=(?P<type>\S+) wire_bytes_per_tok=(?P<wire>\d+) "
    r"fp32_bytes_per_tok=(?P<fp32>\d+) ratio=(?P<ratio>[\d.]+)")

PP_PERF_RE = re.compile(
    r"\[pp-perf\] node=(?P<node>\d+) quant_count=(?P<qc>\d+) quant_us=(?P<qu>\d+) "
    r"dequant_count=(?P<dc>\d+) dequant_us=(?P<du>\d+)")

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

MIG_APPLY_RE = re.compile(
    r"\[kv-migrate\] apply pp command cacheSeq=(?P<seq>\d+) layerCount=(?P<count>\d+) "
    r"route=(?P<route>\S+) layers=\[(?P<layers>[^\]]*)\]")
MIG_REJECT_RE = re.compile(r"\[kv-migrate\] reject pp command route=(?P<route>\S+) "
                           r"reason=(?P<reason>[^\n]*)")
RECOVER_RE = re.compile(
    r"\[kv-migrate\] recover mode=\S+ status=(?P<status>\w+) stallMs=(?P<stall>[\d.]+) "
    r"stateBytes=(?P<state>\d+) recomputeUnits=(?P<units>\d+) layers=(?P<layers>\d+)")
ARMED_RE = re.compile(r"auto collect armed layer=(?P<layer>-?\d+) pos=(?P<pos>\d+)")

ERROR_PATTERNS = ("critical error", "out of memory", "bad_alloc", "std::bad_alloc",
                  "worker session ended", "cuda error", "vkallocate",
                  "failed to allocate", "segmentation fault", "terminate called")


def error_lines(text):
    bad = []
    for line in (text or "").splitlines():
        low = line.lower()
        if any(p in low for p in ERROR_PATTERNS):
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
                "source": source,
                "role": m.group("role"),
                "node": int(m.group("node")),
                "pp_float_type": m.group("type"),
                "wire_bytes_per_tok": int(m.group("wire")),
                "fp32_bytes_per_tok": int(m.group("fp32")),
                "send_calls": int(m.group("send_calls")),
                "send_wire_bytes": int(m.group("send_bytes")),
                "recv_calls": int(m.group("recv_calls")),
                "recv_wire_bytes": int(m.group("recv_bytes")),
            })
    return rows


def parse_pp_precision(text):
    m = PP_PRECISION_RE.search(text or "")
    if not m:
        return None
    return {"pp_float_type": m.group("type"),
            "wire_bytes_per_tok": int(m.group("wire")),
            "fp32_bytes_per_tok": int(m.group("fp32")),
            "compression_ratio": float(m.group("ratio"))}


def parse_pp_perf(texts):
    rows = []
    for source, txt in texts.items():
        for line in (txt or "").splitlines():
            m = PP_PERF_RE.search(line)
            if not m:
                continue
            rows.append({"source": source, "node": int(m.group("node")),
                         "quant_count": int(m.group("qc")),
                         "quant_us": int(m.group("qu")),
                         "dequant_count": int(m.group("dc")),
                         "dequant_us": int(m.group("du"))})
    return rows


def parse_mb_trace(text):
    rows = []
    for line in (text or "").splitlines():
        m = MB_TRACE_RE.search(line)
        if m:
            rows.append({"microbatch": int(m.group("mb")), "stage": int(m.group("stage")),
                         "node": int(m.group("node")),
                         "forward_wall_us": int(m.group("fwd")),
                         "exec_us": int(m.group("exec")),
                         "sync_us": int(m.group("sync"))})
    return rows


def parse_stage_profile(text):
    """Per-node [Stage/Node Profile] rows plus the ppSend/ppRecv sync split."""
    rows = []
    lines = (text or "").splitlines()
    for i, line in enumerate(lines):
        m = STAGE_PROFILE_RE.search(line)
        if not m:
            continue
        rec = {"stage": int(m.group(1)), "node": int(m.group(2)),
               "per_fwd_total_ms": float(m.group(3)),
               "per_fwd_exec_ms": float(m.group(4)),
               "per_fwd_sync_ms": float(m.group(5)),
               "per_tok_total_ms": float(m.group(7)),
               "per_tok_exec_ms": float(m.group(8)),
               "fwd_count": int(m.group(13)), "tok_count": int(m.group(14)),
               "pp_send_ms_per_fwd": None, "pp_recv_ms_per_fwd": None}
        if i + 1 < len(lines):
            s = SYNC_FWD_RE.search(lines[i + 1])
            if s:
                rec["pp_send_ms_per_fwd"] = float(s.group(1))
                rec["pp_recv_ms_per_fwd"] = float(s.group(2))
        rows.append(rec)
    return rows


def parse_benchmark(text):
    out = {}
    m = re.search(r"Prediction\s*\n\s*nTokens: (\d+)\s*\n\s*tokens/s: ([\d.]+) "
                  r"\(([\d.]+) ms/tok\)", text or "")
    if m:
        out["tokens_per_s_exec"] = float(m.group(2))
        out["ms_per_tok_exec"] = float(m.group(3))
    m = re.search(r"Prediction \(root wall-clock\)\s*\n\s*nTokens: (\d+)\s*\n\s*"
                  r"tokens/s: ([\d.]+) \(([\d.]+) ms/tok\)", text or "")
    if m:
        out["tokens_per_s_wall"] = float(m.group(2))
    tails = re.findall(r"tokens/s: ([\d.]+) \(([\d.]+) ms/tok\)", text or "")
    if tails:
        out.setdefault("tokens_per_s_exec", float(tails[-1][0]))
        out.setdefault("ms_per_tok_exec", float(tails[-1][1]))
    return out


def token_pieces(root_text):
    """The decoded pieces, in order, from the per-token line prefixes."""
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


def text_prefix_agreement(a, b):
    n = min(len(a or ""), len(b or ""))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def sha1(text):
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:16]


def analyse_run(res, texts, seq):
    """Every metric a perf row needs, taken from the real logs."""
    text = res.text
    tokens = [(int(m.group("pos")), int(m.group("token")), float(m.group("wall")))
              for m in TOKEN_E2E_RE.finditer(text)]
    mb = parse_mb_trace(text)
    stages = parse_stage_profile(text)
    ppcomm = parse_pp_comm(texts)
    precision = parse_pp_precision(text)
    bench = parse_benchmark(text)

    prefill_tokens = tokens[0][0] if tokens else None
    first_token_wall = tokens[0][2] if tokens else None
    decode = tokens[1:] if len(tokens) > 1 else []
    walls = [t[2] for t in decode]

    root_mb = [m for m in mb if m["node"] == 0]
    ttft_prefill_ms = (sum(m["forward_wall_us"] for m in root_mb) / 1000.0
                       if root_mb else None)
    steady_mb = [m for m in root_mb if m["microbatch"] > 0]
    ttft_prefill_steady_ms = (sum(m["forward_wall_us"] for m in steady_mb) / 1000.0
                              if steady_mb else None)
    ttft_with_load_ms = res.t_first_token * 1000.0 if res.t_first_token else None

    worker_sends = [r for r in ppcomm if r["role"] == "worker"]
    send_bytes_total = sum(r["send_wire_bytes"] for r in worker_sends)
    send_calls_total = sum(r["send_calls"] for r in worker_sends)
    wire_per_tok = (precision["wire_bytes_per_tok"] if precision
                    else (ppcomm[0]["wire_bytes_per_tok"] if ppcomm else None))
    fp32_per_tok = (precision["fp32_bytes_per_tok"] if precision
                    else (ppcomm[0]["fp32_bytes_per_tok"] if ppcomm else None))
    ratio = (float(wire_per_tok) / float(fp32_per_tok)
             if (wire_per_tok and fp32_per_tok) else None)
    bytes_per_hop = (float(send_bytes_total) / float(send_calls_total)
                     if send_calls_total else None)

    send_ms = [s["pp_send_ms_per_fwd"] for s in stages if s["pp_send_ms_per_fwd"] is not None]
    recv_ms = [s["pp_recv_ms_per_fwd"] for s in stages if s["pp_recv_ms_per_fwd"] is not None]
    tpot_ms = mean(walls)

    return {
        "prefill_tokens": prefill_tokens,
        "decode_tokens": len(decode),
        "n_tokens_total": len(tokens),
        "ttft_with_load_ms": ttft_with_load_ms,
        "ttft_prefill_ms": ttft_prefill_ms,
        "ttft_prefill_steady_ms": ttft_prefill_steady_ms,
        "first_token_wall_ms": first_token_wall,
        "tpot_ms": tpot_ms,
        "tpot_median_ms": median(walls),
        "p95_itl_ms": quantile(walls, 95),
        "max_itl_ms": max(walls) if walls else None,
        "tokens_per_s": (1000.0 / tpot_ms) if tpot_ms else None,
        "tokens_per_s_exec": bench.get("tokens_per_s_exec"),
        "ms_per_tok_exec": bench.get("ms_per_tok_exec"),
        "wire_bytes_per_tok": wire_per_tok,
        "fp32_bytes_per_tok": fp32_per_tok,
        "compression_ratio": ratio,
        "bytes_per_hop_observed": bytes_per_hop,
        "send_wire_bytes_total": send_bytes_total,
        "pp_send_calls": send_calls_total,
        "pp_send_ms_per_fwd": mean(send_ms),
        "pp_recv_ms_per_fwd": mean(recv_ms),
        "pp_send_ms_per_fwd_max": max(send_ms) if send_ms else None,
        "pp_recv_ms_per_fwd_max": max(recv_ms) if recv_ms else None,
        "forwards_prefill": (max(m["microbatch"] for m in root_mb) + 1
                             if root_mb else None),
        "errors": "; ".join(error_lines(text)[:2]),
    }


def run_tag(model_key, kind, net, arm, extra=""):
    base = "{0}_{1}_{2}_{3}".format(kind, model_key.replace(".", "_"), net, arm)
    return base + ("_" + extra if extra else "")


# ---------------------------------------------------------------------------
# Cell runner: one worker set + one root, torn down by PID
# ---------------------------------------------------------------------------


def prepare_prompt_file(model, model_key, seq, text):
    remote = prompt_remote_path(model_key, seq)
    push_text(model["root"]["host"], remote, text)
    rc, out, _ = ssh(model["root"]["host"], "wc -c {0}".format(remote), timeout=30)
    if rc != 0:
        raise RuntimeError("prompt push failed on {0}: {1}".format(
            model["root"]["host"], (out or "")[:200]))
    return remote


def run_cell(model, model_key, net, arm, seq, steps, prompt_remote, tag,
             op_timing=False, depth=None, extra_flags="", timeout=5400,
             worker_env=None, root_env=None):
    """One measurement cell. Returns (RootRun, worker_logs)."""
    install_root_launcher(model)
    assert_ports_free(model)
    preflight_net(model, net)
    kill_root(model)          # a leftover root would hold VRAM and the socket
    start_workers(model, worker_env)
    try:
        cmd = root_remote_cmd(model, prompt_remote, seq, steps, arm,
                              " ".join(model["nets"][net]), extra_flags, tag,
                              op_timing=op_timing, depth=depth, envs=root_env)
        res = run_root(model, cmd, tag, timeout=timeout)
    finally:
        wlogs = fetch_worker_logs(model)
        kill_root(model)
        stop_workers(model)
    return res, wlogs


# ---------------------------------------------------------------------------
# Phase: prompt sizing
# ---------------------------------------------------------------------------


def sized_prompt(model, model_key, seq, target_prefill):
    """A prompt that really prefills `target_prefill` tokens on this model.

    The character slice is corrected once by measuring the real token count,
    then cached and reused by every arm, net and repeat, so both arms of every
    cell see byte-identical input.
    """
    calib = load_calibration()
    sizes = calib.get("prefill_sizes") or {}
    key = "{0}@prefill{1}".format(model_key, target_prefill)
    if key in sizes:
        log("[prompt] {0}: cached chars/token={1:.3f}".format(key, sizes[key]))
        return build_prompt(target_prefill, sizes[key]), sizes[key]

    cpt = 5.09 if model_key.startswith("llama") else 3.55
    want = target_prefill + 1
    got = None
    for attempt in range(1, 4):
        text = build_prompt(target_prefill, cpt)
        remote = prepare_prompt_file(model, model_key, seq, text)
        tag = "S0_size_{0}_p{1}_a{2}".format(model_key.replace(".", "_"),
                                             target_prefill, attempt)
        res, _ = run_cell(model, model_key, "wired", "f32", seq,
                          min(seq, want + 8), remote, tag, timeout=3600)
        first = TOKEN_E2E_RE.search(res.text)
        got = (int(first.group("pos")) + 1) if first else None
        log("[prompt] {0}: {1} chars -> {2} tokens (want {3}) rc={4}".format(
            key, len(text), got, want, res.rc))
        if not got:
            raise RuntimeError("prompt sizing run failed: {0}".format(
                "; ".join(error_lines(res.text)[:2]) or res.error or "no tokens"))
        if abs(got - want) <= 4:
            break
        cpt = cpt * (want / float(got))
    sizes[key] = cpt
    calib["prefill_sizes"] = sizes
    save_calibration(calib)
    return build_prompt(target_prefill, cpt), cpt


# ---------------------------------------------------------------------------
# Phase: performance matrix
# ---------------------------------------------------------------------------

PERF_FIELDS = [
    "run_id", "ts", "model", "net", "arm", "repeat", "ratios", "seq_len",
    "prefill_req", "decode_req", "steps", "root_host", "worker_hosts",
    "prefill_tokens", "decode_tokens", "n_tokens_total",
    "ttft_with_load_ms", "ttft_prefill_ms", "ttft_prefill_steady_ms",
    "first_token_wall_ms",
    "tpot_ms", "tpot_median_ms", "p95_itl_ms", "max_itl_ms",
    "tokens_per_s", "tokens_per_s_exec", "ms_per_tok_exec",
    "wire_bytes_per_tok", "fp32_bytes_per_tok", "compression_ratio",
    "bytes_per_hop_observed", "send_wire_bytes_total", "pp_send_calls",
    "pp_send_ms_per_fwd", "pp_recv_ms_per_fwd",
    "pp_send_ms_per_fwd_max", "pp_recv_ms_per_fwd_max",
    "text_sha1", "text_len",
    "greedy_text_match", "greedy_text_ref", "greedy_prefix_agree_chars",
    "wall_s", "rc", "errors",
]


def phase_perf(args):
    ensure_dirs()
    path = os.path.join(DATA_DIR, PERF_CSV)
    key_fields = ("model", "net", "arm", "repeat")
    done = done_keys(path, key_fields)
    for model_key in args.models:
        model = MODELS[model_key]
        seq = args.seq
        decode = args.decode or model["decode_perf"]
        steps = min(seq, args.prefill + 1 + decode)
        prompt, cpt = sized_prompt(model, model_key, seq, args.prefill)
        prompt_remote = prepare_prompt_file(model, model_key, seq, prompt)
        log("[perf] {0}: prompt {1} chars (cpt={2:.3f}) prefill~{3} decode={4} "
            "steps={5}".format(model_key, len(prompt), cpt, args.prefill, decode,
                               steps))
        for net in NETS:
            for repeat in range(1, args.repeats + 1):
                for arm in ARMS:
                    # f32 -> q80 inside every round, so neither arm gets a
                    # systematically colder or hotter cluster.
                    key = (model_key, net, arm, str(repeat))
                    if key in done:
                        log("[perf] skip {0}".format(key))
                        continue
                    tag = "{0}_r{1}".format(run_tag(model_key, "P1", net, arm), repeat)
                    res, wlogs = run_cell(model, model_key, net, arm, seq, steps,
                                          prompt_remote, tag)
                    texts = {"root": res.text}
                    for w in model["workers"]:
                        texts["w_" + w["host"]] = wlogs.get(w["host"], "")
                    rec = analyse_run(res, texts, seq)
                    body = generated_text(res.text, prompt)
                    rec.update({
                        "run_id": tag, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "model": model_key, "net": net, "arm": arm,
                        "repeat": repeat, "ratios": model["ratios"], "seq_len": seq,
                        "prefill_req": args.prefill, "decode_req": decode,
                        "steps": steps,
                        "root_host": model["root"]["host"],
                        "worker_hosts": "|".join(w["host"] for w in model["workers"]),
                        "text_sha1": sha1(body), "text_len": len(body),
                        "greedy_text_match": "",
                        "greedy_text_ref": "",
                        "greedy_prefix_agree_chars": "",
                        "wall_s": fnum(res.wall_s, 1),
                        "rc": res.rc,
                    })
                    append_csv(path, rec, PERF_FIELDS)
                    done.add(key)
                    log("[perf] {0} prefill={1} ttft={2} ttft_prefill={3} "
                        "tpot_med={4} p95={5} send={6} recv={7} B/tok={8} rc={9}".format(
                            tag, rec["prefill_tokens"],
                            fnum(rec["ttft_with_load_ms"], 0),
                            fnum(rec["ttft_prefill_ms"], 0),
                            fnum(rec["tpot_median_ms"]), fnum(rec["p95_itl_ms"]),
                            fnum(rec["pp_send_ms_per_fwd"]),
                            fnum(rec["pp_recv_ms_per_fwd"]),
                            rec["wire_bytes_per_tok"], res.rc))
                    if res.rc != 0 or rec["prefill_tokens"] is None:
                        log("[perf] WARNING cell failed: {0} {1}".format(
                            tag, rec["errors"] or res.error))
    finalize_perf_text_match()


def finalize_perf_text_match():
    """Fill greedy_text_match: every row against its f32 reference of that net."""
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
        if ref is None:
            continue
        if not row.get("text_sha1"):
            continue
        same = row["text_sha1"] == ref["text_sha1"]
        row["greedy_text_match"] = "1" if same else "0"
        row["greedy_text_ref"] = ref["run_id"]
        if same:
            row["greedy_prefix_agree_chars"] = row.get("text_len", "")
        else:
            row["greedy_prefix_agree_chars"] = common_prefix_len(
                run_text(row.get("run_id")), run_text(ref.get("run_id")))
    write_csv(path, rows, PERF_FIELDS)


def run_text(tag):
    """The streamed root transcript of a finished cell."""
    if not tag:
        return ""
    path = os.path.join(LOG_DIR, tag + ".root.log")
    if not os.path.exists(path):
        return ""
    with open(path, errors="replace") as fh:
        return fh.read()


def common_prefix_len(a_text, b_text):
    return text_prefix_agreement(token_pieces(a_text), token_pieces(b_text))


# ---------------------------------------------------------------------------
# Phase: PP op timing
# ---------------------------------------------------------------------------

OPS_FIELDS = [
    "run_id", "ts", "model", "arm", "net", "seq_len", "prefill_req", "decode_req",
    "node", "role", "device", "host", "backend",
    "quant_count", "quant_us", "dequant_count", "dequant_us",
    "quant_per_cast_us", "dequant_per_cast_us",
    "quant_us_per_fwd", "dequant_us_per_fwd", "forwards_prefill",
    "wire_bytes_per_tok", "fp32_bytes_per_tok", "compression_ratio",
    "send_calls", "send_wire_bytes", "recv_calls", "recv_wire_bytes",
    "tpot_median_ms", "rc", "notes",
]


def node_map(model):
    """node index -> (host, backend) for the pipeline this model builds."""
    out = {0: (model["root"]["host"], model["root"]["backend"])}
    for w in model["workers"]:
        out[w["stage"]] = (w["host"], w.get("backend", "cuda"))
    return out


def phase_ops(args):
    ensure_dirs()
    path = os.path.join(DATA_DIR, OPS_CSV)
    key_fields = ("model", "arm", "seq_len", "decode_req")
    done = done_keys(path, key_fields)
    for model_key in args.models:
        model = MODELS[model_key]
        seq = args.seq
        decode = args.decode or model["decode_ops"]
        steps = min(seq, args.prefill + 1 + decode)
        prompt, cpt = sized_prompt(model, model_key, seq, args.prefill)
        prompt_remote = prepare_prompt_file(model, model_key, seq, prompt)
        nmap = node_map(model)
        for arm in ARMS:
            key = (model_key, arm, str(seq), str(decode))
            if key in done:
                log("[ops] skip {0}".format(key))
                continue
            tag = run_tag(model_key, "P2", "wired", arm, "d{0}".format(decode))
            log("[ops] {0} arm={1} seq={2} decode={3} PP_OP_TIMING=1".format(
                model_key, arm, seq, decode))
            res, wlogs = run_cell(model, model_key, "wired", arm, seq, steps,
                                  prompt_remote, tag, op_timing=True)
            texts = {"root": res.text}
            for w in model["workers"]:
                texts["w_" + w["host"]] = wlogs.get(w["host"], "")
            perf_rows = parse_pp_perf(texts)
            comm_rows = parse_pp_comm(texts)
            precision = parse_pp_precision(res.text)
            mb = parse_mb_trace(res.text)
            root_mb = [m for m in mb if m["node"] == 0]
            forwards = (max(m["microbatch"] for m in root_mb) + 1) if root_mb else None
            tokens = [(int(m.group("pos")), float(m.group("wall")))
                      for m in TOKEN_E2E_RE.finditer(res.text)]
            tpot_med = median([t[1] for t in tokens[1:]])
            comm_by_node = {r["node"]: r for r in comm_rows}
            if not perf_rows:
                append_csv(path, {
                    "run_id": tag, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "model": model_key, "arm": arm, "net": "wired", "seq_len": seq,
                    "prefill_req": args.prefill, "decode_req": decode,
                    "rc": res.rc,
                    "notes": "; ".join(error_lines(res.text)[:2]) or res.error,
                }, OPS_FIELDS)
                log("[ops]    no [pp-perf] lines rc={0} {1}".format(
                    res.rc, "; ".join(error_lines(res.text)[:2])))
                continue
            for r in sorted(perf_rows, key=lambda x: x["node"]):
                comm = comm_by_node.get(r["node"], {})
                qc, qu = r["quant_count"], r["quant_us"]
                dc, du = r["dequant_count"], r["dequant_us"]
                host, backend = nmap.get(r["node"], ("?", "?"))
                append_csv(path, {
                    "run_id": tag, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "model": model_key, "arm": arm, "net": "wired", "seq_len": seq,
                    "prefill_req": args.prefill, "decode_req": decode,
                    "node": r["node"], "role": r["source"],
                    "device": "{0}:{1}".format(host, backend),
                    "host": host, "backend": backend,
                    "quant_count": qc, "quant_us": qu,
                    "dequant_count": dc, "dequant_us": du,
                    "quant_per_cast_us": round(float(qu) / qc, 3) if qc else "",
                    "dequant_per_cast_us": round(float(du) / dc, 3) if dc else "",
                    "quant_us_per_fwd": (round(float(qu) / forwards, 3)
                                         if forwards else ""),
                    "dequant_us_per_fwd": (round(float(du) / forwards, 3)
                                           if forwards else ""),
                    "forwards_prefill": forwards or "",
                    "wire_bytes_per_tok": (precision["wire_bytes_per_tok"]
                                           if precision else ""),
                    "fp32_bytes_per_tok": (precision["fp32_bytes_per_tok"]
                                           if precision else ""),
                    "compression_ratio": (precision["compression_ratio"]
                                          if precision else ""),
                    "send_calls": comm.get("send_calls", ""),
                    "send_wire_bytes": comm.get("send_wire_bytes", ""),
                    "recv_calls": comm.get("recv_calls", ""),
                    "recv_wire_bytes": comm.get("recv_wire_bytes", ""),
                    "tpot_median_ms": round(tpot_med, 3) if tpot_med else "",
                    "rc": res.rc,
                    "notes": "; ".join(error_lines(res.text)[:2]),
                }, OPS_FIELDS)
            done.add(key)
            log("[ops]    nodes={0} quant={1}us dequant={2}us fwd={3} rc={4}".format(
                ",".join(str(r["node"]) for r in sorted(perf_rows,
                                                        key=lambda x: x["node"])),
                sum(r["quant_us"] for r in perf_rows),
                sum(r["dequant_us"] for r in perf_rows), forwards, res.rc))


# ---------------------------------------------------------------------------
# Phase: online layer migration (Algo2) across the CUDA -> Vulkan boundary
# ---------------------------------------------------------------------------

MIG_FIELDS = [
    "experiment", "run", "model", "arm", "net", "ratios", "seq_len", "steps", "depth",
    "rc", "completed", "tokens",
    "migration_pos", "second_migration_pos", "migration_layers", "migration_count",
    "apply_detail", "reject_detail",
    "recover_status", "recover_stall_ms", "recover_state_bytes",
    "recover_recompute_units",
    "tpot_before_median_ms", "tpot_after_median_ms", "tpot_delta_ms",
    "tpot_second_before_ms", "tpot_second_after_ms",
    "wire_bytes_per_tok", "fp32_bytes_per_tok", "compression_ratio",
    "send_wire_bytes_total",
    "text_sha1", "text_len", "text_exact_vs_f32", "text_prefix_agree_chars_vs_f32",
    "baseline_sha1", "baseline_text_len", "text_exact_vs_baseline",
    "text_prefix_agree_chars_vs_baseline", "baseline_run",
    "issued_ok", "issued_reason", "aborted_reason", "gen_text",
]

# A control run with the same prompt, window, steps and provisioning but with no
# plan command sent. Comparing against it separates "the migration changed the
# continuation" from "the migration merely reproduced the normal split".
MIG_BASELINE_TAGS = {"f32": "CTRL_llama_mig_f32", "q80": "CTRL_llama_mig_q80"}

MIG_POS_1 = 35
MIG_POS_2 = 60

# Environment every node of a migration episode shares. Shadow KV is what makes a
# backward re-home legal: the receiving side must already hold the boundary
# layer's KV, otherwise the engine rejects the move before transferring state.
MIG_ENV = {
    "EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS": DEPTH_2,
    "EDGEVISOR_BUBBLE_SHADOW_KV": "1",
    "EDGEVISOR_BUBBLE_SHADOW_KV_DURING_FORWARD": "1",
}


def plan_send(model, sock_path, req):
    host = model["root"]["host"]
    rc, out, err = ssh(host, "python3 {0} {1} {2}".format(
        PLAN_HELPER, shlex.quote(sock_path), shlex.quote(json.dumps(req))), timeout=90)
    txt = (out or "").strip()
    try:
        reply = json.loads(txt.splitlines()[-1]) if txt else {"ok": False,
                                                              "reason": "no reply"}
    except ValueError:
        reply = {"ok": False, "reason": txt[:200] or (err or "")[:200]}
    log("[migrate] issue {0} -> {1}".format(
        json.dumps(req.get("cmd", {})), json.dumps(reply)[:240]))
    return reply


def run_migration_arm(model, model_key, arm, seq, steps, prompt_remote, prompt_text):
    """One migration episode: layer 8 stage1 -> stage0 at pos 35, back at pos 60.

    Stage 1 is the first CUDA hop and stage 0 is the rog Vulkan root, so both
    moves cross the CUDA <-> Vulkan boundary.

    Shadow KV has to be on: a backward route only re-homes a boundary layer if
    the receiving side already holds a shadow copy of that layer's KV, and
    without it the engine refuses the move ("root_shadow_not_covered") before
    any state is transferred. With depth 2 on every boundary each side keeps two
    redundant layers, which covers the one layer that moves here.
    """
    tag = run_tag(model_key, "M1", "wired", arm)
    sock = "/tmp/evq_plan_{0}.sock".format(tag)
    ssh(model["root"]["host"], "rm -f {0}".format(sock), timeout=25)
    extra = ("--enable-stage-full-weights --enable-pp-migration "
             "--jit-mode greedy --plan-ctrl-socket {0}".format(sock))
    install_root_launcher(model)
    assert_ports_free(model)
    preflight_net(model, "wired")
    kill_root(model)
    # Every node builds its own runtime stage-layer plan from these variables, so
    # the redundant provisioning and the shadow KV switch have to reach the
    # workers as well as the root.
    start_workers(model, MIG_ENV)
    cmd = root_remote_cmd(model, prompt_remote, seq, steps, arm,
                          " ".join(model["nets"]["wired"]), extra, tag,
                          depth=DEPTH_2, envs=MIG_ENV)
    res = launch_root(model, cmd, tag)
    issued = []
    aborted = ""
    try:
        got = res.wait_position(MIG_POS_1, timeout=900.0)
        if got < MIG_POS_1:
            aborted = "decode never reached pos={0} (last={1})".format(MIG_POS_1, got)
        else:
            # Layer 8 is stage 1's first layer and is provisioned as a REDUNDANT
            # copy on stage 0 (the rog Vulkan root), so this is the direction the
            # engine's runtime plan actually supports: stage 0 takes ownership,
            # stage 0 becomes 0..8 and stage 1 becomes 9..13.
            issued.append(plan_send(model, sock, {
                "op": "set_pp_migration",
                "cmd": {"seq": 1, "mode": "next_barrier",
                        "fromNodeIndex": 1, "toNodeIndex": 0,
                        "layerCount": 1, "firstLayer": 8,
                        "predictedBenefitMs": 3.0, "predictedCostMs": 1.0,
                        "survivalProbability": 1.0, "safetyMarginMs": 0.0}}))
            got2 = res.wait_position(MIG_POS_2, timeout=900.0)
            if got2 < MIG_POS_2:
                aborted = (aborted or
                           "decode stalled at pos={0} before the return move".format(got2))
            else:
                # ... and this is the restore: layer 8 goes back to stage 1.
                issued.append(plan_send(model, sock, {
                    "op": "set_pp_migration",
                    "cmd": {"seq": 2, "mode": "next_barrier",
                            "fromNodeIndex": 0, "toNodeIndex": 1,
                            "layerCount": 1, "firstLayer": 8,
                            "predictedBenefitMs": 3.0, "predictedCostMs": 1.0,
                            "survivalProbability": 1.0, "safetyMarginMs": 0.0}}))
        finish_root(res, timeout=1800)
    finally:
        wlogs = fetch_worker_logs(model)
        kill_root(model)
        stop_workers(model)
    return finish_migration(model, model_key, arm, res, wlogs, issued, aborted,
                            prompt_text, seq, steps)


def finish_migration(model, model_key, arm, res, wlogs, issued, aborted,
                     prompt_text, seq, steps):
    body = res.text
    series = res.positions()
    texts = {"root": body}
    for w in model["workers"]:
        texts["w_" + w["host"]] = wlogs.get(w["host"], "")
    applies = [m.groupdict() for m in MIG_APPLY_RE.finditer(body)]
    rejects = [m.groupdict() for m in MIG_REJECT_RE.finditer(body)]
    recovers = [m.groupdict() for m in RECOVER_RE.finditer(body)]
    armed = [m.groupdict() for m in ARMED_RE.finditer(body)]
    precision = parse_pp_precision(body)
    ppcomm = parse_pp_comm(texts)
    send_bytes = sum(r["send_wire_bytes"] for r in ppcomm if r["role"] == "worker")
    text = generated_text(body, prompt_text)

    mig_pos = [int(a["pos"]) for a in armed]
    pos1 = mig_pos[0] if mig_pos else None
    pos2 = mig_pos[1] if len(mig_pos) > 1 else None

    def med_window(center, lo, hi):
        if center is None:
            return None
        return median([w for p, w in series if center + lo <= p <= center + hi])

    before1 = med_window(pos1, -12, -1)
    after1 = med_window(pos1, 1, 12)
    issued_list = [i for i in issued if isinstance(i, dict)]
    rec = {
        "experiment": "M1",
        "run": res.tag,
        "model": model_key, "arm": arm, "net": "wired",
        "ratios": model["ratios"], "seq_len": seq, "steps": steps,
        "depth": 2, "rc": res.rc,
        "completed": 1 if "[e1-end]" in body else 0,
        "tokens": len(series),
        "migration_pos": pos1 if pos1 is not None else "",
        "second_migration_pos": pos2 if pos2 is not None else "",
        "migration_layers": "|".join(a["layers"] for a in applies),
        "migration_count": sum(int(a["count"]) for a in applies),
        "apply_detail": "; ".join(
            "seq{0} {1} layers=[{2}]".format(a["seq"], a["route"], a["layers"])
            for a in applies),
        "reject_detail": "; ".join("{0} {1}".format(r["route"], r["reason"].strip())
                                   for r in rejects),
        "recover_status": "|".join(r["status"] for r in recovers),
        "recover_stall_ms": float(recovers[0]["stall"]) if recovers else "",
        "recover_state_bytes": int(recovers[0]["state"]) if recovers else "",
        "recover_recompute_units": int(recovers[0]["units"]) if recovers else "",
        "tpot_before_median_ms": fnum(before1, 3),
        "tpot_after_median_ms": fnum(after1, 3),
        "tpot_delta_ms": (fnum(after1 - before1, 3)
                          if (before1 is not None and after1 is not None) else ""),
        "tpot_second_before_ms": fnum(med_window(pos2, -6, -1), 3),
        "tpot_second_after_ms": fnum(med_window(pos2, 1, 6), 3),
        "wire_bytes_per_tok": precision["wire_bytes_per_tok"] if precision else "",
        "fp32_bytes_per_tok": precision["fp32_bytes_per_tok"] if precision else "",
        "compression_ratio": precision["compression_ratio"] if precision else "",
        "send_wire_bytes_total": send_bytes,
        "text_sha1": sha1(text), "text_len": len(text),
        "text_exact_vs_f32": "",
        "text_prefix_agree_chars_vs_f32": "",
        "issued_ok": (all(bool(i.get("ok")) for i in issued_list)
                      if issued_list else ""),
        "issued_reason": "|".join(str(i.get("reason", "")) for i in issued_list),
        "aborted_reason": aborted,
        "gen_text": text,
    }
    log("[migrate] {0}: applies={1} layers={2} recover={3} tpot {4}->{5} rc={6}".format(
        arm, len(applies), rec["migration_layers"], rec["recover_status"],
        rec["tpot_before_median_ms"], rec["tpot_after_median_ms"], res.rc))
    return rec


def run_migration_baseline(model, arm, seq, steps, prompt_remote, prompt_text):
    """The no-migration control: same provisioning, no plan command.

    It answers the question the migration table must answer honestly - did the
    moved layer change the continuation, or does the migrated run produce exactly
    what an unmigrated run of the same recipe produces? Without it, a difference
    between arms could be misread as a migration effect.
    """
    tag = "CTRL_{0}_mig_{1}".format(model["ratios"].replace("*", "_").replace("@", ""), arm)
    res, _ = run_cell(model, "baseline", "wired", arm, seq, steps, prompt_remote, tag,
                      extra_flags="--enable-stage-full-weights --enable-pp-migration",
                      timeout=1800, worker_env=MIG_ENV, root_env=MIG_ENV)
    text = generated_text(res.text, prompt_text)
    log("[migration] baseline {0}: rc={1} sha={2} len={3}".format(
        arm, res.rc, sha1(text), len(text)))
    return {"tag": tag, "sha1": sha1(text), "text": text, "rc": res.rc}


def phase_migration(args):
    ensure_dirs()
    model_key = args.migration_model
    model = MODELS[model_key]
    seq = args.migration_seq
    steps = args.migration_steps
    path = os.path.join(DATA_DIR, MIG_CSV)
    prompt_remote = prepare_prompt_file(model, model_key + "_mig", seq, MIG_PROMPT)
    baselines = read_migration_baselines(seq, steps)
    rows = []
    for arm in ARMS:
        log("[migration] {0} arm={1} seq={2} steps={3} depth=2".format(
            model_key, arm, seq, steps))
        rec = run_migration_arm(model, model_key, arm, seq, steps,
                                prompt_remote, MIG_PROMPT)
        base = baselines.get(arm)
        if base is None:
            base = run_migration_baseline(model, arm, seq, steps, prompt_remote,
                                          MIG_PROMPT)
            baselines[arm] = base
            save_migration_baselines(baselines, seq, steps)
        rec["baseline_run"] = base["tag"]
        rec["baseline_sha1"] = base["sha1"]
        rec["baseline_text_len"] = len(base["text"])
        same_base = rec["text_sha1"] == base["sha1"]
        rec["text_exact_vs_baseline"] = "1" if same_base else "0"
        rec["text_prefix_agree_chars_vs_baseline"] = (
            rec["text_len"] if same_base
            else text_prefix_agreement(rec["gen_text"], base["text"]))
        rows.append(rec)
    ref = next((r for r in rows if r["arm"] == "f32"), None)
    for r in rows:
        if ref is None:
            continue
        if r is ref:
            r["text_exact_vs_f32"] = "1"
            r["text_prefix_agree_chars_vs_f32"] = r["text_len"]
            continue
        same = r["text_sha1"] == ref["text_sha1"]
        r["text_exact_vs_f32"] = "1" if same else "0"
        r["text_prefix_agree_chars_vs_f32"] = (
            len(r["gen_text"]) if same
            else text_prefix_agreement(r["gen_text"], ref["gen_text"]))
    write_csv(path, rows, MIG_FIELDS)
    log("[migration] wrote {0} rows -> {1}".format(len(rows), path))


def baseline_store_path(seq, steps):
    return os.path.join(DATA_DIR, "edge_pp_migration_baseline.json")


def read_migration_baselines(seq, steps):
    path = baseline_store_path(seq, steps)
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as fh:
            data = json.load(fh)
    except ValueError:
        return {}
    if data.get("seq") != seq or data.get("steps") != steps:
        return {}
    return data.get("arms") or {}


def save_migration_baselines(arms, seq, steps):
    path = baseline_store_path(seq, steps)
    with open(path, "w") as fh:
        json.dump({"seq": seq, "steps": steps, "arms": arms}, fh, indent=2,
                  sort_keys=True)


# ---------------------------------------------------------------------------
# Smoke: prove both topologies (incl. the rog Vulkan worker) actually run
# ---------------------------------------------------------------------------


def phase_smoke(args):
    ensure_dirs()
    text = build_prompt(12, 4.6)
    for model_key in args.models:
        model = MODELS[model_key]
        remote = prepare_prompt_file(model, model_key + "_smoke", 256, text)
        tag = run_tag(model_key, "S1", "wired", "f32", "smoke")
        log("[smoke] {0}: {1}".format(model_key, " ".join(
            "{0}({1})".format(w["host"], w.get("backend")) for w in model["workers"])))
        res, wlogs = run_cell(model, model_key, "wired", "f32", 256, 32, remote,
                              tag, timeout=3600)
        ok = res.rc == 0 and "[token-e2e]" in res.text
        log("[smoke] {0}: rc={1} ok={2} tokens={3}".format(
            model_key, res.rc, ok, len(res.positions())))
        for line in res.text.splitlines():
            if any(k in line for k in ("[pp-comm]", "[pp-precision]", "runtime plan",
                                       "stage full weights", "topology:", "device:")):
                log("[smoke]   " + line.strip()[:200])
        for w in model["workers"]:
            body = wlogs.get(w["host"], "")
            m = re.search(r"device: backend=(\w+) threads=(\d+)", body)
            log("[smoke]   worker {0}: {1} {2}".format(
                w["host"], m.group(0) if m else "no device line",
                "ERRORS" if error_lines(body) else "clean"))
        if not ok:
            log("[smoke] FAILED {0}: {1}".format(
                model_key, "; ".join(error_lines(res.text)[:3]) or res.error or "?"))
            raise SystemExit(1)


# ---------------------------------------------------------------------------
# Cluster state / cleanup
# ---------------------------------------------------------------------------

ALL_HOSTS = ["rog", "nano2", "nx1", "nano1", "nx2"]

STATE_CMD = (
    "echo -n 'edgevisor: '; "
    "ps -eo pid,args --no-headers 2>/dev/null | grep '[e]dgevisor' | wc -l; "
    "echo -n 'ports: '; "
    "ss -ltn 2>/dev/null | grep -cE ':(3250[1-4]) ' || true; "
    "echo -n 'pidfiles: '; ls /tmp/evq_w_3250*.pid /tmp/evq_root.pid 2>/dev/null | wc -l"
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
        if verbose:
            log("[state] {0}: edgevisor_procs={1} busy_pp_ports={2} "
                "stale_pidfiles={3}".format(h, state[h]["procs"], state[h]["ports"],
                                            state[h]["pidfiles"]))
    state["rog"]["vram_mib"] = vram_used_mib("rog")
    if verbose:
        log("[state] rog: vram_used={0} MiB".format(state["rog"]["vram_mib"]))
    return state


def cleanup_all():
    """Teardown by recorded PID only, then report what is left."""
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
        ssh(model["root"]["host"],
            "rm -f {0} /tmp/evq_plan_*.sock".format(ROOT_PID_FILE), timeout=25)
    return cluster_state()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    global DATA_DIR
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="perf",
                    choices=("smoke", "perf", "ops", "migration", "all", "verify",
                             "cleanup"))
    ap.add_argument("--models", default="llama3.2-3b,qwen3-8b",
                    help="comma separated subset of " + ",".join(MODELS))
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--prefill", type=int, default=DEFAULT_PREFILL)
    ap.add_argument("--decode", type=int, default=None,
                    help="override the per-model decode budget")
    ap.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    ap.add_argument("--migration-model", default="llama3.2-3b")
    ap.add_argument("--migration-seq", type=int, default=512)
    ap.add_argument("--migration-steps", type=int, default=100)
    args = ap.parse_args()
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in args.models:
        if m not in MODELS:
            raise SystemExit("unknown model {0}".format(m))

    DATA_DIR = args.data_dir
    ensure_dirs()
    if args.phase == "verify":
        cluster_state()
    elif args.phase == "cleanup":
        cluster_state()
        cleanup_all()
    elif args.phase == "smoke":
        phase_smoke(args)
    elif args.phase == "perf":
        phase_perf(args)
    elif args.phase == "ops":
        phase_ops(args)
    elif args.phase == "migration":
        phase_migration(args)
    elif args.phase == "all":
        phase_perf(args)
        phase_ops(args)
        phase_migration(args)


if __name__ == "__main__":
    main()
