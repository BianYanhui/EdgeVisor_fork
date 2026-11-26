#!/usr/bin/env python3
"""Shared helpers for the 4x Tesla T4 Q80 PP-activation experiments.

Read-only with respect to the C++ tree: it only launches the already-built
``EdgeVisor/edgevisor`` and parses its stdout.

Hard safety rules (same as the mixed-precision-KV suite this borrows from):

* Workers are started on a unique port per run and are killed by PID (their own
  process group) only.  ``pkill`` is never used, and no process is ever matched
  by name.
* Workers take a *global* CUDA index (``--gpu-index 1..3``) with the root on 0;
  ``CUDA_VISIBLE_DEVICES`` is stripped so the ordinal stays honest.
* Every env var that could silently change the wire format or the graph is
  cleared out of the inherited environment first (see ``base_env``).

The only knob this suite varies is the PP *activation* wire precision
(``--pp-float-type f32|q80``).  The KV cache stays at the build default FP32 and
the TP/weight buffers stay at the Q40 default q80, so a difference between two
arms is attributable to the activation pipe alone.
"""

import os
import re
import signal
import socket
import subprocess
import threading
import time

REPO = "/home/byh/B01/EdgeVisor-wansongcc"
BIN = os.path.join(REPO, "EdgeVisor", "edgevisor")
EXP_DIR = os.path.join(REPO, "experiments", "q80_pp_activation")
DATA_DIR = os.path.join(EXP_DIR, "data")
PLOTS_DIR = os.path.join(EXP_DIR, "plots")
SCRIPT_DIR = os.path.join(EXP_DIR, "scripts")
LOG_DIR = "/tmp/ev_q80pp_t4_logs"

MODELS = {
    "llama3.2-3b": {
        "path": "/home/byh/B01/models/llama3.2_3b_instruct_q40/dllama_model_llama3.2-3b-instruct_q40.m",
        "tokenizer": "/home/byh/B01/models/llama3.1_instruct_q40/dllama_tokenizer_llama_3_1.t",
        "dim": 3072,
        "vocab": 128256,
        "n_layers": 28,
        "even_ratios": "1@7*1@7*1@7*1@7",
        "uneven_ratios": "1@10*1@6*1@6*1@6",
    },
    "qwen3-8b": {
        "path": "/home/byh/B01/models/qwen3_8b_q40/dllama_model_qwen3_8b_q40.m",
        "tokenizer": "/home/byh/B01/models/qwen3_8b_q40/dllama_tokenizer_qwen3_8b.t",
        "dim": 4096,
        "vocab": 151669,
        "n_layers": 36,
        "even_ratios": "1@9*1@9*1@9*1@9",
        "uneven_ratios": "1@12*1@8*1@8*1@8",
    },
}

# The two arms.  Everything else is identical between them.
ARMS = ("f32", "q80")
ARM_ORDER = ARMS


def depth_spec(depth):
    """'D,D;D,D;D,D' for a 4-stage pipeline (3 boundaries, both sides)."""
    return ";".join(["{0},{0}".format(depth)] * 3)


NVIDIA_SMI_QUERY = "index,memory.used,utilization.gpu,temperature.gpu,clocks.sm"


class GpuSampler:
    """Poll nvidia-smi in the background and keep the peak per device."""

    def __init__(self, interval=0.05):
        self.interval = interval
        self.peak_mib = {}
        self.peak_util = {}
        self.max_temp_c = {}
        self._stop = threading.Event()
        self._thread = None

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=" + NVIDIA_SMI_QUERY,
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=15).stdout
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 5:
                        continue
                    idx = int(parts[0])
                    mib = int(parts[1])
                    util = int(parts[2])
                    temp = int(parts[3])
                    self.peak_mib[idx] = max(self.peak_mib.get(idx, 0), mib)
                    self.peak_util[idx] = max(self.peak_util.get(idx, 0), util)
                    self.max_temp_c[idx] = max(self.max_temp_c.get(idx, 0), temp)
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def peak(self, gpu):
        return self.peak_mib.get(gpu, 0)

    def peak_all(self):
        return [self.peak_mib.get(i, 0) for i in range(4)]

    def temp_all(self):
        return [self.max_temp_c.get(i, 0) for i in range(4)]


def gpu_snapshot():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + NVIDIA_SMI_QUERY,
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                rows.append({
                    "index": int(parts[0]), "used_mib": int(parts[1]),
                    "util": int(parts[2]), "temp_c": int(parts[3]),
                    "clock_sm": int(parts[4]),
                })
        return rows
    except Exception:
        return []


def gpu_processes():
    """PIDs nvidia-smi attributes to a device (diagnostics only)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout
        return [l.strip() for l in out.strip().splitlines() if l.strip()]
    except Exception:
        return []


def gpus_idle():
    """True when all four T4s report 0 MiB used and no compute processes."""
    if gpu_processes():
        return False
    return all(row["used_mib"] == 0 for row in gpu_snapshot())


def wait_gpus_idle(timeout=120.0, poll=0.5):
    """Wait for every T4 to drop back to 0 MiB / no processes.

    The next run has to start from the same memory state as the last one or the
    TTFT comparison quietly picks up allocator/cache history.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if gpus_idle():
            return True
        time.sleep(poll)
    return gpus_idle()


def port_free(port, host="127.0.0.1"):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def port_open(port, host="127.0.0.1", timeout=0.25):
    """True when something is accepting connections on host:port."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


class PortAllocator:
    """Hand out a free 3-port block so two runs can never share a socket."""

    def __init__(self, base=31501, span=900):
        self.next = base
        self.base = base
        self.limit = base + span

    def take(self, count=3):
        for _ in range(2000):
            if self.next + count > self.limit:
                self.next = self.base
            block = list(range(self.next, self.next + count))
            if all(port_free(p) for p in block):
                self.next += count
                return block
            self.next += count
            time.sleep(0.2)
        raise RuntimeError("no free port block")


def base_env(arm, depth=None, token_timing=True, mb_trace=False,
             op_timing=False, extra=None):
    """The environment every run shares, plus the per-run knobs.

    `arm` is the PP activation wire precision ("f32" or "q80"), which is passed
    on the command line as --pp-float-type rather than through the environment
    so the root bootstrap packet is the only source of truth for the workers.
    """
    env = os.environ.copy()
    # Anything that could change the graph, the wire format or the KV type has
    # to come from this script alone.
    for name in ("CUDA_VISIBLE_DEVICES",
                 "EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS",
                 "EDGEVISOR_RUNTIME_REDUNDANT_BOUNDARY_LAYERS",
                 "EDGEVISOR_FREE_BYTES_OVERRIDE",
                 "EDGEVISOR_SHADOW_BUDGET_CAP",
                 "EDGEVISOR_KV_OP_TIMING",
                 "EDGEVISOR_PP_OP_TIMING",
                 "EDGEVISOR_SYNC_ENV_VARS",
                 "EDGEVISOR_KV_FLOAT_TYPE",
                 "EDGEVISOR_SHADOW_KV_TYPE",
                 "EDGEVISOR_PP_FLOAT_TYPE",
                 "EDGEVISOR_TEACHER_FORCE_EVAL_LAST",
                 "EDGEVISOR_EVAL_PPL_FILE",
                 "EDGEVISOR_EVAL_LOGITS_BIN",
                 "EDGEVISOR_TOKEN_TIMING_PRINT",
                 "EDGEVISOR_MICROBATCH_TRACE",
                 "EDGEVISOR_IGNORE_EOS",
                 "EDGEVISOR_BUBBLE_SHADOW_KV",
                 "EDGEVISOR_BUBBLE_SHADOW_KV_DURING_FORWARD",
                 "EDGEVISOR_LAST_STAGE_SAMPLING"):
        env.pop(name, None)
    env["EDGEVISOR_IGNORE_EOS"] = "1"
    if token_timing:
        env["EDGEVISOR_TOKEN_TIMING_PRINT"] = "1"
    if mb_trace:
        env["EDGEVISOR_MICROBATCH_TRACE"] = "1"
    if depth is not None:
        env["EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS"] = depth_spec(depth)
    if op_timing:
        # PP activation timing is its own switch; the root pushes it to the
        # workers through SYNC_ENV_VARS.  Never set on a perf run: the segment
        # timing brackets each cast with a device sync, which would pollute TPOT.
        env["EDGEVISOR_PP_OP_TIMING"] = "1"
        env["EDGEVISOR_SYNC_ENV_VARS"] = "EDGEVISOR_PP_OP_TIMING"
    if extra:
        env.update(extra)
    return env


class WorkerSet:
    """Three worker processes on fresh ports, killed by PID on close()."""

    def __init__(self, env, ports, log_dir, tag):
        self.env = env
        self.ports = ports
        self.log_dir = log_dir
        self.tag = tag
        self.procs = []
        self.log_paths = []

    def start(self, timeout=90.0):
        for i, port in enumerate(self.ports):
            path = os.path.join(self.log_dir, "{0}.w{1}.log".format(self.tag, i + 1))
            fh = open(path, "w")
            # Own session + process group per worker, so close() can signal the
            # whole group and a worker that forked its own children cannot
            # outlive the run as an orphan holding VRAM.
            proc = subprocess.Popen(
                [BIN, "worker", "--backend", "cuda", "--port", str(port),
                 "--nthreads", "1", "--gpu-index", str(i + 1)],
                env=self.env, stdout=fh, stderr=subprocess.STDOUT,
                start_new_session=True)
            self.procs.append(proc)
            self.log_paths.append(path)
        # Readiness is a listening socket, not a log line: worker stdout is
        # block-buffered when redirected, so "Listening on" can sit in the
        # buffer for the whole run.
        deadline = time.time() + timeout
        pending = list(self.ports)
        while pending and time.time() < deadline:
            for proc in self.procs:
                if proc.poll() is not None:
                    idx = self.procs.index(proc)
                    raise RuntimeError("worker pid={0} exited during start (rc={1}): {2}".format(
                        proc.pid, proc.returncode,
                        open(self.log_paths[idx]).read()[-500:]))
            pending = [p for p in pending if not port_open(p)]
            if pending:
                time.sleep(0.2)
        if pending:
            raise RuntimeError("workers never listened on {0} within {1:.0f}s".format(
                pending, timeout))
        time.sleep(0.2)
        return self

    def close(self):
        """Signal each worker's own process group, then wait for it to exit.

        Only PIDs this object started are ever signalled: no pkill, no pattern
        matching, so a run can never take out somebody else's process.
        """
        for proc in self.procs:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except OSError:
                    proc.terminate()
        deadline = time.time() + 25
        for proc in self.procs:
            while proc.poll() is None and time.time() < deadline:
                time.sleep(0.1)
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    pass
        self.procs = []

    def logs(self):
        out = []
        for path in self.log_paths:
            try:
                with open(path) as fh:
                    out.append(fh.read())
            except OSError:
                out.append("")
        return out

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
        return False


def inference_cmd(model_key, seq, steps, ports, prompt, arm,
                  ratios=None, extra=None, temperature="0",
                  last_stage_sampling=True, benchmark=True):
    m = MODELS[model_key]
    cmd = [
        BIN, "inference",
        "--model", m["path"], "--tokenizer", m["tokenizer"],
        "--prompt", prompt,
        "--steps", str(steps),
        "--ratios", ratios or m["even_ratios"],
        "--workers", *["127.0.0.1:{0}".format(p) for p in ports],
        "--gpu-index", "0", "--backend", "cuda", "--nthreads", "1",
        "--max-seq-len", str(seq),
        # Q40 weight/TP default, deliberately not varied by this suite.
        "--buffer-float-type", "q80",
        # The one knob under test.
        "--pp-float-type", arm,
        "--temperature", temperature, "--seed", "42",
        "--enable-stage-full-weights", "--enable-pp-migration",
    ]
    if last_stage_sampling:
        cmd.append("--last-stage-sampling")
    if benchmark:
        cmd.append("--benchmark")
    if extra:
        cmd.extend(extra)
    return cmd


class RootRun:
    """Result of one `edgevisor inference` invocation."""

    def __init__(self, tag):
        self.tag = tag
        self.rc = None
        self.log_path = None
        self.wall_s = None
        self.lines = []
        self.stamps = []       # (monotonic_s, line)
        self.t_spawn = None
        self.t_first_token = None

    @property
    def text(self):
        return "\n".join(self.lines)


def run_root(cmd, env, log_path, tag, timeout=7200):
    """Run the root process, timestamping every stdout line.

    The per-line arrival timestamps are what make a clean TTFT decomposition
    possible: t_spawn -> first [token-e2e] is the end-to-end load+prefill path,
    while the prefill-only figure comes from the microbatch trace.
    """
    res = RootRun(tag)
    res.log_path = log_path
    t0 = time.monotonic()
    res.t_spawn = t0
    fh = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1,
                            start_new_session=True)
    try:
        for line in proc.stdout:
            now = time.monotonic()
            fh.write(line)
            fh.flush()
            res.lines.append(line.rstrip("\n"))
            res.stamps.append((now - t0, line.rstrip("\n")))
            if res.t_first_token is None and "[token-e2e]" in line:
                res.t_first_token = now - t0
            if now - t0 > timeout:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    proc.kill()
                break
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                proc.kill()
        fh.close()
    res.rc = proc.returncode
    res.wall_s = time.monotonic() - t0
    return res


# ---------------------------------------------------------------------------
# Parsers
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

TOKEN_E2E_RE = re.compile(
    r"\[token-e2e\] pos=(?P<pos>\d+) token=(?P<token>-?\d+) wall=(?P<wall>[\d.]+)ms")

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

TAKEOVER_CONVERT_RE = re.compile(
    r"\[kv-takeover-convert\] node=(?P<node>\d+) layer=(?P<layer>\d+) "
    r"(?P<src>\S+) -> (?P<dst>\S+) filled=(?P<filled>\d+) "
    r"convert_us=(?P<us>\d+) status=(?P<status>\w+)")

ROLLBACK_CONVERT_RE = re.compile(
    r"\[kv-rollback-convert\] node=(?P<node>\d+) layer=(?P<layer>\d+) "
    r"(?P<src>\S+) -> (?P<dst>\S+) status=(?P<status>\w+)")

MIG_APPLY_RE = re.compile(
    r"\[kv-migrate\] apply pp command cacheSeq=(?P<seq>\d+) layerCount=(?P<count>\d+) "
    r"route=(?P<route>\S+) layers=\[(?P<layers>[^\]]*)\]")

RECOVER_RE = re.compile(
    r"\[kv-migrate\] recover mode=\S+ status=(?P<status>\w+) stallMs=(?P<stall>[\d.]+) "
    r"stateBytes=(?P<state>\d+) recomputeUnits=(?P<units>\d+) layers=(?P<layers>\d+)")

FAILOVER_SPLIT_RE = re.compile(
    r"\[failover\] split deadNode=(?P<dead>\d+) layers=\[(?P<start>\d+),(?P<end>\d+)\) "
    r"prefix=(?P<prefix>\d+) suffix=(?P<suffix>\d+)")

FAILOVER_TAKEOVER_RE = re.compile(
    r"\[failover\] takeover deadNode=(?P<dead>\d+) stage=(?P<stage>\d+)")

REJOIN_RE = re.compile(
    r"\[pool\] node=(?P<node>\d+) rejoined stage=(?P<stage>\d+) "
    r"layers=\[(?P<start>\d+),(?P<end>\d+)\) kv through (?P<kv>\d+)")

CATCHUP_RE = re.compile(
    r"\[pool\] catch-up (?P<addr>\S+) kv=\[(?P<start>\d+),(?P<end>\d+)\) "
    r"live=(?P<live>\d+) seal=(?P<seal>\d+)")

REJOINING_RE = re.compile(
    r"\[pool\] rejoining (?P<addr>\S+) at pos=(?P<pos>\d+) layers=\[(?P<start>\d+),(?P<end>\d+)\)")


def parse_pp_comm(texts):
    """Every [pp-comm] line from the root and the worker logs.

    The root is the pipeline head, so it never sends an activation upstream: its
    send_calls is 0 by construction.  The *boundary* traffic is the sum of the
    worker sends (each stage ships one tensor per forward to the next stage).
    """
    rows = []
    for source, txt in texts.items():
        for line in txt.splitlines():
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
    m = PP_PRECISION_RE.search(text)
    if not m:
        return None
    return {
        "pp_float_type": m.group("type"),
        "wire_bytes_per_tok": int(m.group("wire")),
        "fp32_bytes_per_tok": int(m.group("fp32")),
        "compression_ratio": float(m.group("ratio")),
    }


def parse_pp_perf(texts):
    """[pp-perf] per node: quant/dequant count and microseconds."""
    rows = []
    for source, txt in texts.items():
        for line in txt.splitlines():
            m = PP_PERF_RE.search(line)
            if not m:
                continue
            rows.append({
                "source": source,
                "node": int(m.group("node")),
                "quant_count": int(m.group("qc")),
                "quant_us": int(m.group("qu")),
                "dequant_count": int(m.group("dc")),
                "dequant_us": int(m.group("du")),
            })
    return rows


def parse_tokens(text):
    """Per-decode-token wall times."""
    tokens = []
    for line in text.splitlines():
        m = TOKEN_E2E_RE.search(line)
        if m:
            tokens.append({"pos": int(m.group("pos")),
                           "token": int(m.group("token")),
                           "wall_ms": float(m.group("wall"))})
    return tokens


def parse_line_stamps_for_tokens(res):
    rows = []
    for rel, line in res.stamps:
        m = TOKEN_E2E_RE.search(line)
        if m:
            rows.append({"pos": int(m.group("pos")),
                         "wall_ms": float(m.group("wall")),
                         "t_rel_s": rel})
    return rows


def parse_mb_trace(text):
    rows = []
    for line in text.splitlines():
        m = MB_TRACE_RE.search(line)
        if m:
            rows.append({
                "microbatch": int(m.group("mb")),
                "token_start": int(m.group("ts")),
                "token_end": int(m.group("te")),
                "batch_size": int(m.group("bs")),
                "stage": int(m.group("stage")),
                "node": int(m.group("node")),
                "forward_wall_us": int(m.group("fwd")),
                "exec_us": int(m.group("exec")),
                "sync_us": int(m.group("sync")),
            })
    return rows


def parse_benchmark_summary(text):
    out = {}
    m = re.search(r"Prediction\n\s*nTokens: (\d+)\n\s*tokens/s: ([\d.]+) \(([\d.]+) ms/tok\)", text)
    if m:
        out["pred_tokens"] = int(m.group(1))
        out["pred_tokens_per_s_exec"] = float(m.group(2))
        out["pred_ms_per_tok_exec"] = float(m.group(3))
    m = re.search(r"Prediction \(root wall-clock\)\s*\n\s*nTokens: (\d+)\n\s*"
                  r"tokens/s: ([\d.]+) \(([\d.]+) ms/tok\)", text)
    if m:
        out["pred_tokens_wall"] = int(m.group(1))
        out["pred_tokens_per_s_wall"] = float(m.group(2))
        out["pred_ms_per_tok_wall"] = float(m.group(3))
    m = re.search(r"\ntokens/s: ([\d.]+) \(([\d.]+) ms/tok\)", text)
    if m:
        out["tail_tokens_per_s"] = float(m.group(1))
        out["tail_ms_per_tok"] = float(m.group(2))
    return out


def parse_stage_profile(text):
    """[Stage/Node Profile Summary] rows, plus the ppSend/ppRecv sync split.

    The summary prints one line per node and immediately after it a
    'sync/fwd: ppSend=.. ppRecv=..' line for that same node, which is where the
    per-forward PP communication cost lives.  Both are collected together here
    so a caller never has to re-scan the transcript.
    """
    rows = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = STAGE_PROFILE_RE.search(line)
        if not m:
            continue
        rec = {
            "stage": int(m.group(1)), "node": int(m.group(2)),
            "per_fwd_total_ms": float(m.group(3)),
            "per_fwd_exec_ms": float(m.group(4)),
            "per_fwd_sync_ms": float(m.group(5)),
            "per_fwd_bubble_ms": float(m.group(6)),
            "per_tok_total_ms": float(m.group(7)),
            "per_tok_exec_ms": float(m.group(8)),
            "per_tok_sync_ms": float(m.group(9)),
            "per_tok_bubble_ms": float(m.group(10)),
            "fwd_count": int(m.group(13)),
            "tok_count": int(m.group(14)),
            "pp_send_ms_per_fwd": None,
            "pp_recv_ms_per_fwd": None,
        }
        # The sync split is printed on the following line for this node.
        if i + 1 < len(lines):
            s = SYNC_FWD_RE.search(lines[i + 1])
            if s:
                rec["pp_send_ms_per_fwd"] = float(s.group(1))
                rec["pp_recv_ms_per_fwd"] = float(s.group(2))
        rows.append(rec)
    return rows


def parse_kv_memory(texts):
    rows = []
    for role_hint, txt in texts.items():
        for line in txt.splitlines():
            m = KV_MEMORY_RE.search(line)
            if not m:
                continue
            rows.append({
                "source": role_hint,
                "role": m.group("role"),
                "node": int(m.group("node")),
                "primary_kv_bytes": int(m.group("primary")),
                "shadow_kv_bytes": int(m.group("shadow")),
                "total_kv_bytes": int(m.group("total")),
                "fp32_equiv_bytes": int(m.group("fp32")),
                "compression_ratio": float(m.group("ratio")),
                "device_vram_delta_bytes": int(m.group("delta")),
            })
    return rows


def parse_kv_perf(texts):
    rows = []
    for role_hint, txt in texts.items():
        for line in txt.splitlines():
            m = KV_PERF_RE.search(line)
            if not m:
                continue
            rows.append({
                "source": role_hint,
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
    return rows


def parse_conversions(texts):
    """Takeover promotions and rollback demotions from root + worker logs."""
    rows = []
    for name, txt in texts.items():
        for line in txt.splitlines():
            m = TAKEOVER_CONVERT_RE.search(line)
            if m:
                rows.append({
                    "phase": "takeover", "source_log": name,
                    "node": int(m.group("node")), "layer": int(m.group("layer")),
                    "src": m.group("src"), "dst": m.group("dst"),
                    "filled": int(m.group("filled")),
                    "convert_us": int(m.group("us")),
                    "status": m.group("status"),
                })
                continue
            m = ROLLBACK_CONVERT_RE.search(line)
            if m:
                rows.append({
                    "phase": "rollback", "source_log": name,
                    "node": int(m.group("node")), "layer": int(m.group("layer")),
                    "src": m.group("src"), "dst": m.group("dst"),
                    "filled": None, "convert_us": None,
                    "status": m.group("status"),
                })
    return rows


def error_lines(text):
    bad = []
    for line in text.splitlines():
        low = line.lower()
        if ("🚨 critical error" in line or "critical error" in low or
                "out of memory" in low or "bad_alloc" in low or
                "worker session ended" in low):
            bad.append(line.strip()[:240])
    return bad


def generated_text(root_text, prompt_text):
    """The decoded continuation, rebuilt from the per-token lines.

    Each generated token prints its sampled piece immediately before the
    ``[token-e2e]`` marker on the same line, so joining the prefixes of those
    lines reconstructs the text exactly and never picks up instrumentation.
    """
    pieces = []
    for line in root_text.splitlines():
        j = line.find("[token-e2e]")
        if j < 0:
            continue
        pieces.append(line[:j])
    text = "".join(pieces)
    prompt = prompt_text.strip()
    idx = text.rfind(prompt)
    if idx >= 0:
        text = text[idx + len(prompt):]
    return text.strip()


def text_prefix_agreement(ref_text, alt_text):
    n = min(len(ref_text), len(alt_text))
    i = 0
    while i < n and ref_text[i] == alt_text[i]:
        i += 1
    return i, ref_text == alt_text


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def mean(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return sum(values) / float(len(values))


def median(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    n = len(values)
    if n % 2 == 1:
        return values[n // 2]
    return 0.5 * (values[n // 2 - 1] + values[n // 2])


def stdev(values):
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return (sum((v - mu) ** 2 for v in values) / float(len(values) - 1)) ** 0.5


def percentile(values, pct):
    """Linear-interpolated percentile, pct in [0, 100]."""
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    frac = rank - low
    return values[low] * (1.0 - frac) + values[high] * frac


def ensure_dirs():
    for path in (DATA_DIR, PLOTS_DIR, SCRIPT_DIR, LOG_DIR):
        os.makedirs(path, exist_ok=True)


def append_row(path, row, fields):
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="") as fh:
        import csv
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def done_keys(path, fields):
    import csv
    if not os.path.exists(path):
        return set()
    keys = set()
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            keys.add(tuple(row.get(k, "") for k in fields))
    return keys


def read_csv(path):
    import csv
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
