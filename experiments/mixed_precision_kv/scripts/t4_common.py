#!/usr/bin/env python3
"""Shared helpers for the 4x Tesla T4 mixed-precision-KV experiments.

Everything here is read-only with respect to the C++ tree: it only launches the
already-built ``EdgeVisor/edgevisor`` binary and parses its stdout.

Safety rules encoded in this module (they come from the smoke runs):

* Shadow depth is pinned ONLY through ``EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS``
  ("D,D;D,D;D,D" for a 4-stage pipeline). ``--runtime-redundant-boundary-layers``
  is never passed: it marks the boundary layers explicit, which clears the
  pinned depths and silently lifts depth=1 to 2.
* Workers are started on their own port per run and are killed by PID only.
  ``pkill`` is never used.
* Workers take a *global* CUDA index (``--gpu-index 1..3``) plus root on 0;
  ``CUDA_VISIBLE_DEVICES`` is stripped so the ordinal stays honest.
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
DATA_DIR = os.path.join(REPO, "experiments", "mixed_precision_kv", "data")
LOG_DIR = "/tmp/ev_mpq_t4_logs"

MODELS = {
    "llama3.2-3b": {
        "path": "/home/byh/B01/models/llama3.2_3b_instruct_q40/dllama_model_llama3.2-3b-instruct_q40.m",
        "tokenizer": "/home/byh/B01/models/llama3.1_instruct_q40/dllama_tokenizer_llama_3_1.t",
        "ratios": "1@7*1@7*1@7*1@7",
        "file_bytes": 3383783584,
        "decode_steps": 32,
    },
    "qwen3-8b": {
        "path": "/home/byh/B01/models/qwen3_8b_q40/dllama_model_qwen3_8b_q40.m",
        "tokenizer": "/home/byh/B01/models/qwen3_8b_q40/dllama_tokenizer_qwen3_8b.t",
        "ratios": "1@9*1@9*1@9*1@9",
        "file_bytes": 6747607176,
        "decode_steps": 16,
    },
}

# G0..G3 = (primary KV type, shadow KV type). q4 is only legal for the primary
# and q2 only for the shadow (parseKvFloatTypeValue enforces it).
GROUPS = {
    "G0": ("f32", "f32"),
    "G1": ("f32", "q2"),
    "G2": ("q4", "f32"),
    "G3": ("q4", "q2"),
}
GROUP_ORDER = ("G0", "G1", "G2", "G3")

# The pipeline is 4 stages wide, so there are 3 boundaries and each boundary has
# a left/right copy count. depth -> "D,D;D,D;D,D".
def depth_spec(depth):
    return ";".join(["{0},{0}".format(depth)] * 3)


def depth_pairs(spec):
    """Sum both sides of every boundary in a "a,b;c,d;e,f" spec."""
    total = 0
    for chunk in spec.split(";"):
        for part in chunk.split(","):
            part = part.strip()
            if part:
                total += int(part)
    return total


def depth_geometry_cap(n_stages, n_layers):
    """Deepest per-side copy count the pipeline can physically admit.

    A redundant copy needs a layer the receiving stage does not already own, so
    a middle stage (which spends copies on both of its boundaries) is the
    binding one: it can only hand out half of its own layers per side. Edge
    stages have a single boundary and are not the constraint.
    """
    if n_stages < 2:
        return 0
    per_stage = n_layers // n_stages if n_stages else n_layers
    middle = max(1, per_stage // 2)
    return max(1, middle)


NVIDIA_SMI_QUERY = "index,memory.used,utilization.gpu,temperature.gpu,clocks.sm"


class GpuSampler:
    """Poll nvidia-smi every `interval` seconds and keep the peak per device."""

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
    """Return the PIDs nvidia-smi attributes to a device (diagnostics only)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout
        return [l.strip() for l in out.strip().splitlines() if l.strip()]
    except Exception:
        return []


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


def _port_open(port, host="127.0.0.1", timeout=0.25):
    """True when something is accepting connections on host:port."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


class PortAllocator:
    """Hand out a free 3-port block so two runs can never share a socket."""

    def __init__(self, base=31301, span=900):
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


def base_env(model_key=None, kv=None, depth=None, budget_gib=None,
             op_timing=False, token_timing=True, mb_trace=False, extra=None):
    """The environment every run shares, plus the per-run knobs."""
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS", None)
    env.pop("EDGEVISOR_RUNTIME_REDUNDANT_BOUNDARY_LAYERS", None)
    env.pop("EDGEVISOR_FREE_BYTES_OVERRIDE", None)
    env.pop("EDGEVISOR_SHADOW_BUDGET_CAP", None)
    env.pop("EDGEVISOR_KV_OP_TIMING", None)
    env.pop("EDGEVISOR_SYNC_ENV_VARS", None)
    env["EDGEVISOR_IGNORE_EOS"] = "1"
    env["EDGEVISOR_BUBBLE_SHADOW_KV"] = "1"
    env["EDGEVISOR_BUBBLE_SHADOW_KV_DURING_FORWARD"] = "1"
    if token_timing:
        env["EDGEVISOR_TOKEN_TIMING_PRINT"] = "1"
    if mb_trace:
        env["EDGEVISOR_MICROBATCH_TRACE"] = "1"
    if kv is not None:
        env["EDGEVISOR_KV_FLOAT_TYPE"] = kv[0]
        env["EDGEVISOR_SHADOW_KV_TYPE"] = kv[1]
    if depth is not None:
        env["EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS"] = depth_spec(depth)
    if budget_gib is not None:
        # Bytes, as the C++ side parses it with strtoull.
        env["EDGEVISOR_FREE_BYTES_OVERRIDE"] = str(int(round(budget_gib * (1024 ** 3))))
    if op_timing:
        env["EDGEVISOR_KV_OP_TIMING"] = "1"
        # The workers only see this because the root pushes it over the wire.
        env["EDGEVISOR_SYNC_ENV_VARS"] = "EDGEVISOR_KV_OP_TIMING"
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
            still = []
            for port in pending:
                if _port_open(port):
                    continue
                still.append(port)
            pending = still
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


def inference_cmd(model_key, seq, steps, ports, prompt, extra=None):
    m = MODELS[model_key]
    cmd = [
        BIN, "inference",
        "--model", m["path"], "--tokenizer", m["tokenizer"],
        "--prompt", prompt,
        "--steps", str(steps),
        "--ratios", m["ratios"],
        "--workers", *["127.0.0.1:{0}".format(p) for p in ports],
        "--gpu-index", "0", "--backend", "cuda", "--nthreads", "1",
        "--max-seq-len", str(seq),
        "--buffer-float-type", "q80",
        "--temperature", "0", "--seed", "42",
        "--enable-stage-full-weights", "--enable-pp-migration",
        "--last-stage-sampling", "--benchmark",
    ]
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

    # ---- lazily parsed views -------------------------------------------------
    @property
    def text(self):
        return "\n".join(self.lines)


def run_root(cmd, env, log_path, tag, timeout=7200, stream=True):
    """Run the root process, timestamping every stdout line.

    The per-line timestamps are what make a clean TTFT decomposition possible:
    ``t_spawn -> first [token-e2e]`` is the end-to-end load+prefill path, while
    the prefill-only figure comes from the microbatch trace.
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
            if time.monotonic() - t0 > timeout:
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

MB_TRACE_RE = re.compile(
    r"\[mb-trace\] run_id=\S+ phase=prefill microbatch_id=(?P<mb>\d+) "
    r"token_start=(?P<ts>\d+) token_end=(?P<te>\d+) logical_position=(?P<pos>\d+) "
    r"batch_size=(?P<bs>\d+) stage_id=(?P<stage>\d+) node_id=(?P<node>\d+) "
    r"forward_wall_us=(?P<fwd>\d+) exec_us=(?P<exec>\d+) sync_us=(?P<sync>\d+)")

PROMPT_TOKEN_RE = re.compile(r"nTokens: (\d+)")


def parse_kv_memory(texts):
    """Collect every [kv-memory] line from the root and the worker logs."""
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


def parse_shadow_cap(text):
    """shadow-cap / shadow-cap-mixed / redundancy as the planner printed them.

    ``shadow-cap`` prints, per stage:  mem=<spare layers> bubble=<bubble cap>
    real=<budget without the experiment cap> effective=<with it> placed=<copies>.
    ``shadow-cap-mixed`` prints, per stage: shadow_mem_cap=<exact per-layer
    budget> fp32=<the same budget priced at F32>.
    """
    out = {"shadow_cap": {}, "shadow_cap_mixed": {}, "redundancy": None,
           "shadow_equal": None, "coverage": None, "alloc_mode": None}
    for line in text.splitlines():
        if line.startswith("shadow-cap-mixed:"):
            m = re.search(r"primary=(\S+) shadow=(\S+)", line)
            ratio = re.search(r"fp32_equiv_ratio=primary=([\d.]+) shadow=([\d.]+)", line)
            if m:
                out["shadow_cap_mixed"]["primary_type"] = m.group(1)
                out["shadow_cap_mixed"]["shadow_type"] = m.group(2)
            if ratio:
                out["shadow_cap_mixed"]["primary_ratio"] = float(ratio.group(1))
                out["shadow_cap_mixed"]["shadow_ratio"] = float(ratio.group(2))
            for sm in re.finditer(r"(\d+) shadow_mem_cap=(\d+) fp32=(\d+)", line):
                out["shadow_cap_mixed"].setdefault("stages", []).append({
                    "stage": int(sm.group(1)),
                    "shadow_mem_cap": int(sm.group(2)),
                    "fp32_cap": int(sm.group(3)),
                })
        elif line.startswith("shadow-cap:"):
            for sm in re.finditer(
                    r"(\d+) mem=(\d+) bubble=(\S+) real=(\d+) effective=(\d+) placed=(\d+)", line):
                stage = int(sm.group(1))
                bubble = sm.group(3)
                out["shadow_cap"][stage] = {
                    "mem_layers": int(sm.group(2)),
                    "bubble_cap": None if bubble in ("unk", "unknown") else int(bubble),
                    "real_budget": int(sm.group(4)),
                    "effective": int(sm.group(5)),
                    "placed": int(sm.group(6)),
                }
        elif line.startswith("redundancy:"):
            out["redundancy"] = line.split(":", 1)[1].strip()
        elif line.startswith("shadow-equal:"):
            out["shadow_equal"] = line.split(":", 1)[1].strip()
        elif line.startswith("shadow-coverage: stage"):
            out["coverage"] = line.split(":", 1)[1].strip()
        elif line.startswith("shadow-priority:"):
            m = re.search(r"mode=(\S+)", line)
            if m:
                out["alloc_mode"] = m.group(1)
    return out


def parse_tokens(text):
    """Per-decode-token wall times and inter-token latencies.

    The first [token-e2e] line belongs to the first *generated* token, whose
    wall time contains the tail of the prefill, so it is dropped from the ITL
    series (``decode_walls`` keeps it for reference).
    """
    tokens = []
    for line in text.splitlines():
        m = TOKEN_E2E_RE.search(line)
        if m:
            tokens.append({"pos": int(m.group("pos")),
                           "token": int(m.group("token")),
                           "wall_ms": float(m.group("wall"))})
    return tokens


def parse_line_stamps_for_tokens(res):
    """Same series, but with the arrival time of each token line."""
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
    """The 'Prediction' block and the final tokens/s line."""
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
    """[Stage/Node Profile Summary] rows, per node."""
    rows = []
    for m in re.finditer(
            r"• Stage (\d+) Node (\d+): per-fwd total=\s*([\d.]+) ms \(exec=\s*([\d.]+) "
            r"sync=\s*([\d.]+) bubble=\s*([\d.]+)\) \| per-tok total=\s*([\d.]+) ms "
            r"\(exec=\s*([\d.]+) sync=\s*([\d.]+) bubble=\s*([\d.]+)\) \| "
            r"bubbleSeg=(\d+) bubbleOps=(\d+) fwd=(\d+) tok=(\d+)", text):
        rows.append({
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


# ---------------------------------------------------------------------------
# Stats helpers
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
    for path in (DATA_DIR, LOG_DIR,
                 os.path.join(REPO, "experiments", "mixed_precision_kv", "scripts")):
        os.makedirs(path, exist_ok=True)
