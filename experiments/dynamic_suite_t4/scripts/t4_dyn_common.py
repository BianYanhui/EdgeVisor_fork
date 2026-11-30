#!/usr/bin/env python3
"""Shared helpers for the 4x Tesla T4 dynamic-PP / shadow-KV suite.

Read-only with respect to the C++ tree: this module only launches the
already-built ``EdgeVisor/edgevisor`` binary and parses its stdout.

Safety rules (inherited from experiments/q80_pp_activation + mixed_precision_kv):

* Workers are started on a unique port block per run and are killed by PID /
  process group only.  ``pkill`` is never used and no process is ever matched by
  name.
* Workers take a *global* CUDA index (``--gpu-index 1..3``) with the root on 0;
  ``CUDA_VISIBLE_DEVICES`` is stripped so the ordinal stays honest.
* Every env var that could silently change the wire format, the KV precision or
  the placement decision is cleared out of the inherited environment first and
  re-set explicitly per run (``base_env``).
* ``wait_gpus_idle`` is called after every launch pair so the next run starts
  from the same 0 MiB state.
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
EXP_DIR = os.path.join(REPO, "experiments", "dynamic_suite_t4")
DATA_DIR = os.path.join(EXP_DIR, "data")
SCRIPT_DIR = os.path.join(EXP_DIR, "scripts")
LOG_DIR = "/tmp/ev_dynsuite_t4_logs"

# The exact token counter the engine uses lives in the mixed-precision suite.
EV_TOK_DIR = os.path.join(REPO, "experiments", "mixed_precision_kv", "scripts")
CORPUS_PATH = os.path.join(REPO, "experiments", "mixed_precision_kv", "data",
                           "quality_corpus.txt")

MODELS = {
    "llama3.2-3b": {
        "path": ("/home/byh/B01/models/llama3.2_3b_instruct_q40/"
                 "dllama_model_llama3.2-3b-instruct_q40.m"),
        "tokenizer": ("/home/byh/B01/models/llama3.1_instruct_q40/"
                      "dllama_tokenizer_llama_3_1.t"),
        "dim": 3072,
        "vocab": 128256,
        "n_layers": 28,
        "template": "llama",
        "ratios": "1@7*1@7*1@7*1@7",
        # 4-layer middle stage so a depth-2 shadow covers it completely; this is
        # the split the existing post-takeover smoke proved out.
        "takeover_ratios": "1@8*1@4*1@8*1@8",
    },
    "qwen3-8b": {
        "path": "/home/byh/B01/models/qwen3_8b_q40/dllama_model_qwen3_8b_q40.m",
        "tokenizer": "/home/byh/B01/models/qwen3_8b_q40/dllama_tokenizer_qwen3_8b.t",
        "dim": 4096,
        "vocab": 151669,
        "n_layers": 36,
        "template": "qwen3",
        "ratios": "1@9*1@9*1@9*1@9",
        "takeover_ratios": "1@12*1@4*1@10*1@10",
    },
    "qwen3-14b": {
        "path": "/home/byh/B01/models/qwen3_14b_q40/dllama_model_qwen3_14b_q40.m",
        "tokenizer": "/home/byh/B01/models/qwen3_14b_q40/dllama_tokenizer_qwen3_14b.t",
        "dim": 5120,
        "vocab": 151936,
        "n_layers": 40,
        "template": "qwen3",
        "ratios": "1@10*1@10*1@10*1@10",
        "takeover_ratios": "1@12*1@4*1@12*1@12",
    },
}

# Shadow-KV arms: the primary cache stays f32 in every one of them, so the only
# difference is what the redundant copy is stored as.
SHADOW_ARMS = ("f32", "q4", "q2")
PP_ARMS = ("f32", "q80", "dynamic")


def depth_spec(depth):
    """'D,D;D,D;D,D' for a 4-stage pipeline (3 boundaries, both sides)."""
    return ";".join(["{0},{0}".format(depth)] * 3)


def depth_pairs(spec):
    total = 0
    for chunk in str(spec).split(";"):
        for part in chunk.split(","):
            part = part.strip()
            if part:
                total += int(part)
    return total


# ---------------------------------------------------------------------------
# GPU state
# ---------------------------------------------------------------------------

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
                    self.peak_mib[idx] = max(self.peak_mib.get(idx, 0), mib)
                    self.peak_util[idx] = max(self.peak_util.get(idx, 0), int(parts[2]))
                    self.max_temp_c[idx] = max(self.max_temp_c.get(idx, 0), int(parts[3]))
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
                rows.append({"index": int(parts[0]), "used_mib": int(parts[1]),
                             "util": int(parts[2]), "temp_c": int(parts[3]),
                             "clock_sm": int(parts[4])})
        return rows
    except Exception:
        return []


def gpu_processes():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout
        return [l.strip() for l in out.strip().splitlines() if l.strip()]
    except Exception:
        return []


def gpus_idle():
    if gpu_processes():
        return False
    rows = gpu_snapshot()
    return bool(rows) and all(row["used_mib"] == 0 for row in rows)


def wait_gpus_idle(timeout=180.0, poll=0.5):
    """Block until every T4 reports 0 MiB used and no compute process."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if gpus_idle():
            return True
        time.sleep(poll)
    return gpus_idle()


# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------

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
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


class PortAllocator:
    """Hand out a free 3-port block inside 31701..31799 (never a shared range)."""

    def __init__(self, base=31701, span=99):
        self.next = base
        self.base = base
        self.limit = base + span

    def take(self, count=3):
        for _ in range(4000):
            if self.next + count > self.limit:
                self.next = self.base
            block = list(range(self.next, self.next + count))
            if all(port_free(p) for p in block):
                self.next += count
                return block
            self.next += count
            time.sleep(0.15)
        raise RuntimeError("no free port block in 31701..31800")


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

# Every knob this suite owns. Anything that could change the graph, the wire
# format, the KV precision or the placement decision is cleared before a run
# sets the ones it means.
MANAGED_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS",
    "EDGEVISOR_RUNTIME_REDUNDANT_BOUNDARY_LAYERS",
    "EDGEVISOR_FREE_BYTES_OVERRIDE",
    "EDGEVISOR_SHADOW_BUDGET_CAP",
    "EDGEVISOR_MEMORY_BUDGET_FRACTION",
    "EDGEVISOR_SHADOW_ALLOCATION",
    "EDGEVISOR_KV_OP_TIMING",
    "EDGEVISOR_PP_OP_TIMING",
    "EDGEVISOR_SYNC_ENV_VARS",
    "EDGEVISOR_KV_FLOAT_TYPE",
    "EDGEVISOR_SHADOW_KV_TYPE",
    "EDGEVISOR_PP_FLOAT_TYPE",
    "EDGEVISOR_PP_SIM_LINK_SCHEDULE",
    "EDGEVISOR_PP_DYNAMIC_BW_LOW_MBPS",
    "EDGEVISOR_PP_DYNAMIC_BW_HIGH_MBPS",
    "EDGEVISOR_PP_DYNAMIC_INIT_MODE",
    "EDGEVISOR_PP_DYNAMIC_TRACE",
    "EDGEVISOR_TEACHER_FORCE_EVAL_LAST",
    "EDGEVISOR_EVAL_PPL_FILE",
    "EDGEVISOR_EVAL_LOGITS_BIN",
    "EDGEVISOR_TOKEN_TIMING_PRINT",
    "EDGEVISOR_MICROBATCH_TRACE",
    "EDGEVISOR_MICROBATCH_RUN_ID",
    "EDGEVISOR_IGNORE_EOS",
    "EDGEVISOR_BUBBLE_SHADOW_KV",
    "EDGEVISOR_BUBBLE_SHADOW_KV_DURING_FORWARD",
    "EDGEVISOR_LAST_STAGE_SAMPLING",
    "EDGEVISOR_TAKEOVER_PREV_WINS",
    "EDGEVISOR_COVERAGE_POLICY",
    "EDGEVISOR_TEST_COMPUTE_DELAY_US",
    "EDGEVISOR_TEST_COMPUTE_DELAY_NODE",
    "EDGEVISOR_TEST_COMPUTE_DELAY_DECODE_ONLY",
    "EDGEVISOR_TEST_COMPUTE_DELAY_AFTER_DECODE_TOKENS",
    "EDGEVISOR_TCP_KEEPIDLE_S",
    "EDGEVISOR_TCP_KEEPINTVL_S",
    "EDGEVISOR_TCP_KEEPCNT",
    "EDGEVISOR_TCP_USER_TIMEOUT_MS",
)


def base_env(token_timing=False, mb_trace=False, schedule=None, depth=None,
             kv=None, shadow=None, budget_bytes=None, extra=None):
    """The environment one launch pair shares.

    ``kv`` is the primary KV precision, ``shadow`` the redundant copy's.  The
    schedule is the only bandwidth source: without one the PP write is a plain
    unpaced socket write, which is the "unpaced" control in Part 1C.
    """
    env = os.environ.copy()
    for name in MANAGED_ENV:
        env.pop(name, None)
    env["EDGEVISOR_IGNORE_EOS"] = "1"
    if token_timing:
        env["EDGEVISOR_TOKEN_TIMING_PRINT"] = "1"
    if mb_trace:
        env["EDGEVISOR_MICROBATCH_TRACE"] = "1"
    if schedule:
        env["EDGEVISOR_PP_SIM_LINK_SCHEDULE"] = schedule
    if depth is not None:
        env["EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS"] = (
            depth if isinstance(depth, str) else depth_spec(depth))
    if kv is not None:
        env["EDGEVISOR_KV_FLOAT_TYPE"] = kv
    if shadow is not None:
        env["EDGEVISOR_SHADOW_KV_TYPE"] = shadow
    if budget_bytes is not None:
        # Bytes, as the C++ parses it with strtoull.
        env["EDGEVISOR_FREE_BYTES_OVERRIDE"] = str(int(budget_bytes))
    if extra:
        env.update(extra)
    return env


# ---------------------------------------------------------------------------
# Process management
# ---------------------------------------------------------------------------

class WorkerSet:
    """Three worker processes on fresh ports, killed by process group on close."""

    def __init__(self, env, ports, log_dir, tag):
        self.env = env
        self.ports = list(ports)
        self.log_dir = log_dir
        self.tag = tag
        self.procs = []
        self.log_paths = []

    def start(self, timeout=180.0):
        for i, port in enumerate(self.ports):
            path = os.path.join(self.log_dir, "{0}.w{1}.log".format(self.tag, i + 1))
            fh = open(path, "w")
            # Own session + process group per worker, so close() can signal the
            # whole group and a worker that forked cannot outlive the run.
            proc = subprocess.Popen(
                [BIN, "worker", "--backend", "cuda", "--port", str(port),
                 "--nthreads", "1", "--gpu-index", str(i + 1)],
                env=self.env, stdout=fh, stderr=subprocess.STDOUT,
                start_new_session=True)
            self.procs.append(proc)
            self.log_paths.append(path)
        # Readiness is a listening socket, not a log line: worker stdout is
        # block-buffered when redirected.
        deadline = time.time() + timeout
        pending = list(self.ports)
        while pending and time.time() < deadline:
            for idx, proc in enumerate(self.procs):
                if proc.poll() is not None:
                    raise RuntimeError(
                        "worker pid={0} exited during start (rc={1}): {2}".format(
                            proc.pid, proc.returncode,
                            open(self.log_paths[idx]).read()[-600:]))
            pending = [p for p in pending if not port_open(p)]
            if pending:
                time.sleep(0.2)
        if pending:
            raise RuntimeError("workers never listened on {0} within {1:.0f}s".format(
                pending, timeout))
        time.sleep(0.2)
        return self

    def kill_worker(self, index=0, sig=signal.SIGKILL):
        """SIGKILL one worker's whole process group (dropout injection)."""
        proc = self.procs[index]
        if proc.poll() is not None:
            return False
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except OSError:
            proc.kill()
        return True

    def close(self):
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
        for path in self.log_paths:
            try:
                with open(path, "a") as fh:
                    fh.flush()
            except OSError:
                pass

    def logs(self):
        out = []
        for path in self.log_paths:
            try:
                with open(path, errors="ignore") as fh:
                    out.append(fh.read())
            except OSError:
                out.append("")
        return out

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
        return False


class RootRun:
    """Result of one `edgevisor inference` invocation."""

    def __init__(self, tag):
        self.tag = tag
        self.rc = None
        self.log_path = None
        self.wall_s = None
        self.lines = []
        self.stamps = []       # (monotonic_s since spawn, line)
        self.t_spawn = None
        self.t_first_token = None

    @property
    def text(self):
        return "\n".join(self.lines)

    def stamp_of(self, predicate):
        for rel, line in self.stamps:
            if predicate(line):
                return rel
        return None


def stop_proc(proc, grace=20.0):
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except OSError:
        proc.terminate()
    deadline = time.time() + grace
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


def run_root(cmd, env, log_path, tag, timeout=7200):
    """Run the root process, timestamping every stdout line."""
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
                stop_proc(proc, grace=5.0)
                break
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            stop_proc(proc, grace=5.0)
        fh.close()
    res.rc = proc.returncode
    res.wall_s = time.monotonic() - t0
    return res


def inference_cmd(model_key, seq, steps, ports, prompt, ratios=None,
                  pp_type=None, extra=None, temperature="0",
                  last_stage_sampling=True, benchmark=True):
    m = MODELS[model_key]
    cmd = [
        BIN, "inference",
        "--model", m["path"], "--tokenizer", m["tokenizer"],
        "--prompt", prompt,
        "--steps", str(steps),
        "--ratios", ratios or m["ratios"],
        "--workers", *["127.0.0.1:{0}".format(p) for p in ports],
        "--gpu-index", "0", "--backend", "cuda", "--nthreads", "1",
        "--max-seq-len", str(seq),
        # Q40 weight/TP default, deliberately not varied by this suite.
        "--buffer-float-type", "q80",
        "--temperature", temperature, "--seed", "42",
        "--enable-stage-full-weights", "--enable-pp-migration",
    ]
    if pp_type is not None:
        cmd.extend(["--pp-float-type", pp_type])
    if last_stage_sampling:
        cmd.append("--last-stage-sampling")
    else:
        cmd.extend(["--last-stage-sampling", "0"])
    if benchmark:
        cmd.append("--benchmark")
    if extra:
        cmd.extend(extra)
    return cmd


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

TOKEN_E2E_RE = re.compile(
    r"\[token-e2e\] pos=(?P<pos>\d+) token=(?P<token>-?\d+) wall=(?P<wall>[\d.]+)ms")

MB_TRACE_RE = re.compile(
    r"\[mb-trace\] run_id=\S+ phase=prefill microbatch_id=(?P<mb>\d+) "
    r"token_start=(?P<ts>\d+) token_end=(?P<te>\d+) logical_position=(?P<pos>\d+) "
    r"batch_size=(?P<bs>\d+) stage_id=(?P<stage>\d+) node_id=(?P<node>\d+) "
    r"forward_wall_us=(?P<fwd>\d+) exec_us=(?P<exec>\d+) sync_us=(?P<sync>\d+)")

PP_COMM_RE = re.compile(
    r"\[pp-comm\] role=(?P<role>\w+) node=(?P<node>\d+) pp_float_type=(?P<type>\S+) "
    r"wire_bytes_per_tok=(?P<wire>\d+) fp32_bytes_per_tok=(?P<fp32>\d+) "
    r"send_calls=(?P<send_calls>\d+) send_wire_bytes=(?P<send_bytes>\d+) "
    r"recv_calls=(?P<recv_calls>\d+) recv_wire_bytes=(?P<recv_bytes>\d+)")

PP_PRECISION_RE = re.compile(
    r"\[pp-precision\] activation=(?P<type>\S+) role=(?P<role>\w+) node=(?P<node>\d+)")

PP_DYN_SAMPLE_RE = re.compile(
    r"\[pp-dynamic-sample\] pos=(?P<pos>\d+) wire=(?P<wire>\w+) "
    r"wall_mbps=(?P<wall>[\d.]+) tcp_mbps=(?P<tcp>[\d.]+) sim_mbps=(?P<sim>[\d.]+) "
    r"sample_mbps=(?P<sample>[\d.]+) bytes=(?P<bytes>\d+) elapsed_us=(?P<elapsed>[\d.]+) "
    r"rtt_us=(?P<rtt>[\d.]+)")

PP_DYN_SWITCH_RE = re.compile(
    r"\[pp-dynamic\] pos=(?P<pos>\d+) switch=(?P<from>\S+)->(?P<to>\S+) "
    r"bw_mbps=(?P<bw>[\d.]+) ewma_mbps=(?P<ewma>[\d.]+) rtt_us=(?P<rtt>[\d.]+)")

PP_DYN_SUMMARY_RE = re.compile(
    r"\[pp-dynamic-summary\] role=(?P<role>\w+) node=(?P<node>\d+) "
    r"bw_low_mbps=(?P<low>[\d.]+) bw_high_mbps=(?P<high>[\d.]+) "
    r"ewma_mbps=(?P<ewma>[\d.]+) last_sample_mbps=(?P<last>[\d.]+) "
    r"rtt_us=(?P<rtt>[\d.]+) samples=(?P<samples>\d+) "
    r"f32_sends=(?P<f32s>\d+) q80_sends=(?P<q80s>\d+) "
    r"f32_recvs=(?P<f32r>\d+) q80_recvs=(?P<q80r>\d+) "
    r"down_switches=(?P<down>\d+) up_switches=(?P<up>\d+) "
    r"f32_wire_bytes=(?P<f32b>\d+) q80_wire_bytes=(?P<q80b>\d+) "
    r"wire_mode=(?P<mode>\w+) send_calls=(?P<send_calls>\d+) recv_calls=(?P<recv_calls>\d+)")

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

KV_CONVERT_RE = re.compile(r"\[kv-takeover-convert\][^\n]*")
TAKEOVER_RE = re.compile(r"\[failover\] takeover deadNode=(?P<dead>\d+) stage=(?P<stage>\d+)")
TAKEOVER_STOP_RE = re.compile(
    r"\[failover\] stop deadNode=(?P<dead>\d+) stage=(?P<stage>\d+) layers=\[(\d+),(\d+)\) "
    r"prefix=(?P<prefix>\d+) suffix=(?P<suffix>\d+) reason=(?P<reason>[\w-]+)")

REDUNDANCY_RE = re.compile(r"^redundancy:\s*(?P<spec>[0-9,;]+)\s*$")
SHADOW_COVERAGE_RE = re.compile(r"^shadow-coverage:\s*(?P<spec>.+)$")
SHADOW_CAP_RE = re.compile(r"^shadow-cap:\s*(?P<spec>.+)$")
SHADOW_CAP_MIXED_RE = re.compile(
    r"^shadow-cap-mixed:\s*primary=(?P<primary>\S+) shadow=(?P<shadow>\S+) "
    r"fp32_equiv_ratio=primary=(?P<p_ratio>[\d.]+) shadow=(?P<s_ratio>[\d.]+)(?P<tail>.*)$")
SHADOW_OFF_RE = re.compile(r"^shadow-alloc:\s*(?P<reason>.+)$")
PLACEMENT_OVERRIDE_RE = re.compile(
    r"\[placement\] free-bytes override = (?P<mib>\d+) MiB")
MATERIALIZATION_RE = re.compile(r"\[Materialization\] total_redundant_layers=(?P<n>\d+)")
STAGE_COVER_RE = re.compile(
    r"stage(?P<stage>\d+)=\[(?P<begin>\d+),(?P<end>\d+)\)"
    r"(?P<rest>(?:[^ ]| (?!stage\d+=))*)")


def parse_tokens(text):
    out = []
    for line in text.splitlines():
        m = TOKEN_E2E_RE.search(line)
        if m:
            out.append({"pos": int(m.group("pos")),
                        "token": int(m.group("token")),
                        "wall_ms": float(m.group("wall"))})
    return out


def parse_mb_trace(text):
    out = []
    for line in text.splitlines():
        m = MB_TRACE_RE.search(line)
        if m:
            out.append({
                "microbatch": int(m.group("mb")),
                "token_start": int(m.group("ts")),
                "token_end": int(m.group("te")),
                "pos": int(m.group("pos")),
                "batch_size": int(m.group("bs")),
                "stage": int(m.group("stage")),
                "node": int(m.group("node")),
                "forward_wall_us": int(m.group("fwd")),
                "exec_us": int(m.group("exec")),
                "sync_us": int(m.group("sync")),
            })
    return out


def parse_pp_comm(texts):
    rows = []
    for source, txt in texts.items():
        for line in txt.splitlines():
            m = PP_COMM_RE.search(line)
            if not m:
                continue
            rows.append({
                "source": source, "role": m.group("role"),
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


def parse_pp_dynamic(texts):
    """Per-send samples, transitions and the per-node teardown summary."""
    samples, switches, summaries = [], [], []
    for source, txt in texts.items():
        for line in txt.splitlines():
            m = PP_DYN_SAMPLE_RE.search(line)
            if m:
                samples.append({
                    "source": source, "pos": int(m.group("pos")),
                    "wire": m.group("wire"),
                    "wall_mbps": float(m.group("wall")),
                    "tcp_mbps": float(m.group("tcp")),
                    "sim_mbps": float(m.group("sim")),
                    "sample_mbps": float(m.group("sample")),
                    "bytes": int(m.group("bytes")),
                    "elapsed_us": float(m.group("elapsed")),
                    "rtt_us": float(m.group("rtt")),
                })
                continue
            m = PP_DYN_SWITCH_RE.search(line)
            if m:
                switches.append({
                    "source": source, "pos": int(m.group("pos")),
                    "from": m.group("from"), "to": m.group("to"),
                    "bw_mbps": float(m.group("bw")),
                    "ewma_mbps": float(m.group("ewma")),
                    "rtt_us": float(m.group("rtt")),
                })
                continue
            m = PP_DYN_SUMMARY_RE.search(line)
            if m:
                summaries.append({
                    "source": source, "role": m.group("role"),
                    "node": int(m.group("node")),
                    "bw_low_mbps": float(m.group("low")),
                    "bw_high_mbps": float(m.group("high")),
                    "ewma_mbps": float(m.group("ewma")),
                    "last_sample_mbps": float(m.group("last")),
                    "rtt_us": float(m.group("rtt")),
                    "samples": int(m.group("samples")),
                    "f32_sends": int(m.group("f32s")),
                    "q80_sends": int(m.group("q80s")),
                    "f32_recvs": int(m.group("f32r")),
                    "q80_recvs": int(m.group("q80r")),
                    "down_switches": int(m.group("down")),
                    "up_switches": int(m.group("up")),
                    "f32_wire_bytes": int(m.group("f32b")),
                    "q80_wire_bytes": int(m.group("q80b")),
                    "wire_mode": m.group("mode"),
                    "send_calls": int(m.group("send_calls")),
                    "recv_calls": int(m.group("recv_calls")),
                })
    return samples, switches, summaries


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
                "meta_and_residual_bytes": int(m.group("meta")),
                "temp_scratch_bytes": int(m.group("scratch")),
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
                "source": role_hint, "node": int(m.group("node")),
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


def parse_stage_coverage(text):
    """Layer intervals per stage from the planner's ``shadow-coverage`` line.

    Returns a list of dicts with the stage span and, for middle stages, the
    measured prefix/suffix copy intervals and the covered fraction.
    """
    out = []
    for line in text.splitlines():
        m = SHADOW_COVERAGE_RE.search(line)
        if not m:
            continue
        spec = m.group("spec")
        for sm in re.finditer(
                r"stage(\d+)=\[(\d+),(\d+)\)"
                r"(?: (edge)"
                r"| prefix=\[(\d+),(\d+)\) suffix=\[(\d+),(\d+)\)"
                r" placement-cover=(\w+))", spec):
            stage, begin, end = int(sm.group(1)), int(sm.group(2)), int(sm.group(3))
            rec = {"stage": stage, "begin": begin, "end": end,
                   "edge": sm.group(4) == "edge", "prefix": None, "suffix": None,
                   "prefix_begin": None, "prefix_end": None,
                   "suffix_begin": None, "suffix_end": None,
                   "placement_cover": None, "covered_layers": None,
                   "coverage_pct": None}
            if not rec["edge"]:
                rec["prefix_begin"] = int(sm.group(5))
                rec["prefix_end"] = int(sm.group(6))
                rec["suffix_begin"] = int(sm.group(7))
                rec["suffix_end"] = int(sm.group(8))
                rec["placement_cover"] = sm.group(9)
                rec["prefix"] = rec["prefix_end"] - rec["prefix_begin"]
                rec["suffix"] = rec["suffix_end"] - rec["suffix_begin"]
                width = max(1, end - begin)
                covered = min(width, (rec["prefix_end"] - begin)) + \
                    min(width, (end - rec["suffix_begin"]))
                rec["covered_layers"] = min(width, covered)
                rec["coverage_pct"] = 100.0 * rec["covered_layers"] / float(width)
            out.append(rec)
    return out


def parse_redundancy(text):
    for line in text.splitlines():
        m = REDUNDANCY_RE.match(line.strip())
        if m:
            return m.group("spec")
    return None


def parse_materialization(text):
    for line in text.splitlines():
        m = MATERIALIZATION_RE.search(line)
        if m:
            return int(m.group("n"))
    return None


def parse_shadow_cap(text):
    """``shadow-cap`` / ``shadow-cap-mixed`` / ``shadow-alloc`` reasons."""
    out = {"shadow_cap": {}, "mixed": None, "bypass": None, "override_mib": None}
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("shadow-cap-mixed:"):
            m = SHADOW_CAP_MIXED_RE.match(stripped)
            if m:
                stages = []
                for sm in re.finditer(r"(\d+) shadow_mem_cap=(\d+) fp32=(\d+)",
                                      m.group("tail")):
                    stages.append({"stage": int(sm.group(1)),
                                   "shadow_mem_cap": int(sm.group(2)),
                                   "fp32_cap": int(sm.group(3))})
                out["mixed"] = {
                    "primary_type": m.group("primary"),
                    "shadow_type": m.group("shadow"),
                    "primary_ratio": float(m.group("p_ratio")),
                    "shadow_ratio": float(m.group("s_ratio")),
                    "stages": stages,
                }
        elif stripped.startswith("shadow-cap:"):
            for sm in re.finditer(
                    r"(\d+) mem=(\d+) bubble=(\S+) real=(\d+) effective=(\d+) placed=(\d+)",
                    stripped):
                bubble = sm.group(3)
                out["shadow_cap"][int(sm.group(1))] = {
                    "mem_layers": int(sm.group(2)),
                    "bubble_cap": None if bubble in ("unk", "unknown") else int(bubble),
                    "real_budget": int(sm.group(4)),
                    "effective": int(sm.group(5)),
                    "placed": int(sm.group(6)),
                }
        elif stripped.startswith("shadow-alloc:"):
            out["bypass"] = stripped.split(":", 1)[1].strip()
        m = PLACEMENT_OVERRIDE_RE.search(stripped)
        if m:
            out["override_mib"] = int(m.group("mib"))
    return out


def error_lines(text):
    bad = []
    for line in text.splitlines():
        low = line.lower()
        if ("critical error" in low or "out of memory" in low or
                "bad_alloc" in low or "worker session ended" in low or
                "std::runtime_error" in low or "terminate called" in low):
            bad.append(line.strip()[:240])
    return bad


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / float(len(values)) if values else None


def median(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    n = len(values)
    if n % 2 == 1:
        return values[n // 2]
    return 0.5 * (values[n // 2 - 1] + values[n // 2])


def percentile(values, pct):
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


def text_prefix_agreement(ref_text, alt_text):
    n = min(len(ref_text), len(alt_text))
    i = 0
    while i < n and ref_text[i] == alt_text[i]:
        i += 1
    return i, ref_text == alt_text


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def ensure_dirs():
    for path in (DATA_DIR, SCRIPT_DIR, LOG_DIR):
        os.makedirs(path, exist_ok=True)


def read_csv(path):
    import csv
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def done_keys(path, fields):
    keys = set()
    for row in read_csv(path):
        keys.add(tuple(row.get(k, "") for k in fields))
    return keys


def append_row(path, row, fields):
    import csv
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def write_csv(path, rows, fields):
    import csv
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def format_chat(model_key, body):
    """The chat framing the engine adds, applied here so the token count is exact."""
    if MODELS[model_key]["template"] == "qwen3":
        return ("<|im_start|>user\n" + body + "<|im_end|>\n"
                "<|im_start|>assistant\n")
    return ("<|start_header_id|>user<|end_header_id|>\n\n" + body +
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


def load_tokenizer(model_key):
    import sys
    if EV_TOK_DIR not in sys.path:
        sys.path.insert(0, EV_TOK_DIR)
    from ev_tok import Tokenizer
    return Tokenizer(MODELS[model_key]["tokenizer"])


def build_prompt_for_tokens(tok, body, total_tokens, model_key):
    """Cut the corpus so the fully formatted prompt is exactly `total_tokens`."""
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
    centre = best[0] if best else max(8, len(ids) // 2)
    for delta in range(0, 64):
        for n in (centre + delta, centre - delta):
            if 8 <= n <= len(ids):
                total, wrapped = total_for(n)
                if total == total_tokens:
                    return wrapped, n, total
    total, wrapped = total_for(centre)
    return wrapped, centre, total


def prompt_cache():
    """A long, semantically coherent corpus long enough for 960-token prompts."""
    with open(CORPUS_PATH) as fh:
        return fh.read()


def sized_prompt(model_key, total_tokens, tok_cache=None):
    """Exact-token prompt for (model, total_tokens), memoised on disk."""
    import json
    cache_path = os.path.join(DATA_DIR, "prompt_cache.json")
    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path) as fh:
                cache = json.load(fh)
        except ValueError:
            cache = {}
    key = "{0}@{1}".format(model_key, total_tokens)
    if key in cache:
        return cache[key]["prompt"], cache[key]["tokens"]
    tok = tok_cache or load_tokenizer(model_key)
    body = prompt_cache()
    prompt, _n, actual = build_prompt_for_tokens(tok, body, total_tokens, model_key)
    cache[key] = {"prompt": prompt, "tokens": actual}
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(cache_path, "w") as fh:
        json.dump(cache, fh, indent=1, sort_keys=True)
    return prompt, actual


def generated_text(root_text, prompt_text):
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


def extract_eval_text(res, prompt_text):
    """Generated continuation on the non-timing layout (after the last [ppl-eval])."""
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
        if line.startswith("[token-prof]") or line.startswith("[token-e2e]"):
            continue
        if "[token-e2e]" in line:
            line = line.split("[token-e2e]")[0]
        out.append(line)
    text = "".join(out)
    tail = prompt_text.strip()[-80:]
    idx = text.find(tail)
    if idx >= 0:
        text = text[idx + len(tail):]
    return text


def eval_summary(res):
    """(tokens_eval, mean_nll, ppl, split_pos, prompt_tokens) from the transcript."""
    tokens_eval = 0
    mean_nll = None
    ppl = None
    split_pos = None
    prompt_tokens = None
    for line in res.lines:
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


_NP = None


def _numpy():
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


def read_logits(path, vocab, rows):
    """The FP32 [rows, vocab] matrix the engine appended, newest rows last."""
    np = _numpy()
    size = os.path.getsize(path)
    want = rows * vocab * 4
    if size < want:
        raise RuntimeError("logits file %s has %d bytes, need %d" % (path, size, want))
    with open(path, "rb") as fh:
        fh.seek(size - want)
        raw = fh.read(want)
    return np.frombuffer(raw, dtype=np.float32).reshape(rows, vocab).astype(np.float64)


def compare_rows(ref, alt):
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
    return {"logits_mse": mse, "logits_mae": mae, "logits_max_abs": max_abs,
            "logits_cosine": cos, "kl_div": kl, "top1_match": top1}


def fmt(value, nd=2):
    if value is None or value == "":
        return "n/a"
    try:
        return ("{0:." + str(nd) + "f}").format(float(value))
    except (TypeError, ValueError):
        return str(value)
