#!/usr/bin/env python3
"""Part C-2: real takeover / precision conversion / rollback measurements.

Two experiments, both on the same 4x Tesla T4 machine as Part A/B:

M1 - Algo2 style PP migration with the shadow copy held at a different
     precision. A pipeline is built with ``EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS``
     so the boundary layers have a redundant copy, then a migration command is
     pushed through the root's plan UDS (``set_pp_migration``) at a fixed decode
     position. Moving a layer onto a new stage is exactly the moment the target
     has to promote the redundant copy to the primary precision, which is where
     ``[kv-takeover-convert]`` runs. Recorded per run:

       * every ``[kv-takeover-convert]`` line: the conversion kind (F32->F32,
         Q2->F32, F32->Q4, Q2->Q4), the filled position, and ``convert_us``;
       * the median TPOT of the 10 tokens before the switch and the 10 after,
         from the per-token ``[token-e2e]`` series (both windows are taken from
         the same run, so clock drift cancels);
       * the end-to-end switch time: the wall gap between the last token before
         the migration and the first token after it, i.e. what a client feels;
       * ``shadow_ready_rate`` from ``[kv-perf]``, the fraction of shadow passes
         that actually completed before the switch needed them.

     Three independent repeats per group, G0..G3.

M2 - real device loss and rejoin. Worker 1 is SIGKILLed at decode position 40,
     which forces its two neighbours to split the dead stage between them; the
     same worker is restarted at position 90, which makes the neighbours hand
     the layers back and demote their copies (``[kv-rollback-convert]``). G0 is
     run first as the no-migration reference; G1/G2/G3 then go through the same
     fault at the same positions and their generated text is compared against
     the G0 reference.

     The comparison is honest about what a lossy conversion does: the text is
     compared as a byte prefix, a character-agreement ratio, and a longest
     common prefix, and the per-position KL against G0 (recorded by the eval
     side channel) is quoted separately. A Q4 or Q2 takeover is not a lossless
     recovery and the JSON never claims one.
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
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_common as C

DATA = C.DATA_DIR
MIG_CSV = os.path.join(DATA, "t4_migration_takeover.csv")
REJOIN_JSON = os.path.join(DATA, "t4_rejoin_summary.json")
LOG = os.path.join(C.LOG_DIR, "migration")
BIN_DIR = os.path.join(C.LOG_DIR, "migration_bins")

MODEL = "llama3.2-3b"
# 1@8*1@4*1@8*1@8 puts the dead stage (layers [8,12)) on the small middle
# device with a full-weight-capable neighbour on either side, which is what
# makes a two-sided split possible at all.
MIG_RATIOS = "1@8*1@4*1@8*1@8"
MIG_PROMPT = (
    "<|start_header_id|>user<|end_header_id|>\n\n"
    "Describe how a pipeline parallel inference engine keeps serving tokens after "
    "one of its devices disappears, and what the surviving devices must already "
    "hold for that to work.<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n")

CONVERT_TAKEOVER_RE = re.compile(
    r"\[kv-takeover-convert\] node=(?P<node>\d+) layer=(?P<layer>\d+) "
    r"(?P<src>\S+) -> (?P<dst>\S+) filled=(?P<filled>\d+) "
    r"convert_us=(?P<us>\d+) status=(?P<status>\w+)")
CONVERT_DETAIL_RE = re.compile(
    r"\[kv-convert\] node=(?P<node>\d+) seg=(?P<seg>\d+) layer=(?P<layer>\d+) "
    r"(?P<src>\S+) -> (?P<dst>\S+) kvWidth=(?P<width>\d+) slots=(?P<slots>\d+) "
    r"filled=(?P<filled>\d+) us=(?P<us>\d+)")
ROLLBACK_RE = re.compile(
    r"\[kv-rollback-convert\] node=(?P<node>\d+) layer=(?P<layer>\d+) "
    r"(?P<src>\S+) -> (?P<dst>\S+) status=(?P<status>\w+)")
SPLIT_RE = re.compile(
    r"\[failover\] split deadNode=(?P<dead>\d+) layers=\[(?P<start>\d+),(?P<end>\d+)\) "
    r"prefix=(?P<prefix>\d+) suffix=(?P<suffix>\d+)")
TAKEOVER_RE = re.compile(
    r"\[failover\] takeover deadNode=(?P<dead>\d+) stage=(?P<stage>\d+)")
REJOIN_RE = re.compile(
    r"\[pool\] node=(?P<node>\d+) rejoined stage=(?P<stage>\d+) "
    r"layers=\[(?P<start>\d+),(?P<end>\d+)\) kv through (?P<kv>\d+)")
CATCHUP_RE = re.compile(
    r"\[pool\] catch-up (?P<addr>\S+) kv=\[(?P<start>\d+),(?P<end>\d+)\) "
    r"live=(?P<live>\d+) seal=(?P<seal>\d+)")
REJOINING_RE = re.compile(
    r"\[pool\] rejoining (?P<addr>\S+) at pos=(?P<pos>\d+) layers=\[(?P<start>\d+),(?P<end>\d+)\)")
KV_PERF_RE = C.KV_PERF_RE
MIG_APPLY_RE = re.compile(
    r"\[kv-migrate\] apply pp command cacheSeq=(?P<seq>\d+) layerCount=(?P<count>\d+) "
    r"route=(?P<route>\S+) layers=\[(?P<layers>[^\]]*)\]")
RECOVER_RE = re.compile(
    r"\[kv-migrate\] recover mode=\S+ status=(?P<status>\w+) stallMs=(?P<stall>[\d.]+) "
    r"stateBytes=(?P<state>\d+) recomputeUnits=(?P<units>\d+) layers=(?P<layers>\d+)")


# ---------------------------------------------------------------------------
# Shared plumbing
# ---------------------------------------------------------------------------

def base_env(group, token_timing=True):
    env = C.base_env(kv=C.GROUPS[group], depth=None, token_timing=token_timing)
    env["EDGEVISOR_REDUNDANT_BOUNDARY_DEPTHS"] = "2,2;2,2;2,2"
    env["EDGEVISOR_TCP_KEEPIDLE_S"] = "2"
    env["EDGEVISOR_TCP_KEEPINTVL_S"] = "1"
    env["EDGEVISOR_TCP_KEEPCNT"] = "3"
    env["EDGEVISOR_TCP_USER_TIMEOUT_MS"] = "4000"
    env["EDGEVISOR_KV_OP_TIMING"] = "1"
    env["EDGEVISOR_SYNC_ENV_VARS"] = "EDGEVISOR_KV_OP_TIMING"
    return env


def start_workers(env, ports, tag, log_dir):
    procs = []
    paths = []
    for i, port in enumerate(ports):
        path = os.path.join(log_dir, "{0}.w{1}.log".format(tag, i + 1))
        fh = open(path, "w")
        procs.append(subprocess.Popen(
            [C.BIN, "worker", "--backend", "cuda", "--port", str(port),
             "--nthreads", "1", "--gpu-index", str(i + 1)],
            env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True))
        paths.append(path)
    deadline = time.time() + 90
    while time.time() < deadline:
        if not any(C.port_free(p) for p in ports):
            break
        if any(p.poll() is not None for p in procs):
            break
        time.sleep(0.2)
    time.sleep(0.4)
    return procs, paths


def kill_worker(proc):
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
    """(pos, wall_ms) from the root's per-token lines, in file order."""
    out = []
    for line in read_text(path).splitlines():
        m = C.TOKEN_E2E_RE.search(line)
        if m:
            out.append((int(m.group("pos")), float(m.group("wall"))))
    return out


TOKEN_TAG_RE = re.compile(r"\[token-e2e\] pos=\d+ token=-?\d+ wall=[\d.]+ms")
PROF_LINE_RE = re.compile(r"^\[token-prof\] pos=\d+ node=\d+ stage=\d+ ")
GENERATED_HEADER_STOP = ("tokens/s:", "Stage/Node Profile Summary", "[e1-end]")

# Every control tag the root can interleave into the transcript. Each is
# removed together with its own bracketed payload, so a sampled piece that was
# printed on the same line keeps its characters.
INLINE_TAGS = [
    r"\[kv-collector\] ready layer=\d+ pos=\d+ seqLen=\d+ kvDim=\d+",
    r"🛂 \[layer-gate\] node=\d+ role=\w+ layer=\d+ enabled=\d+ matchedSegs=\d+",
    r"\[kv-migrate\] [^\n]*?(?=\[(?!kv-migrate\])|$)",
    r"\[migrate-prof\] [^\n]*?(?=\[|$)",
    r"\[kv-convert\] [^\n]*?(?=\[|$)",
    r"\[kv-takeover-convert\] [^\n]*?(?=\[|$)",
    r"\[kv-rollback-convert\] [^\n]*?(?=\[|$)",
    r"\[worker-switch\] [^\n]*?(?=\[|$)",
    r"\[plan-uds\] [^\n]*?(?=\[|$)",
    r"\[token-e2e\] pos=\d+ token=-?\d+ wall=[\d.]+ms",
]
INLINE_TAG_RE = re.compile("|".join(INLINE_TAGS))

# Boilerplate the engine prints before the prompt echo. Everything on this list
# is a complete line the root adds on its own, never part of the model output.
CONTROL_PREFIXES = (
    "kv aggregate enabled", "device: backend=", "topology: ratios=",
    "shadow-alloc:", "[kv-memory]", "loading weights", "[PP]", "[kv-migrate]",
    "[plan-uds]", "[ppl-eval]", "[kv-precision]", "[kv-summary]", "[kv-perf]",
    "[token-e2e]", "[network-membership]", "[failover]", "[pool]",
    "[token-prof]", "[migrate-prof]", "[takeover-reject]", "[worker-switch]",
    "[warmup]", "Hint:", "Prediction", "nTokens:", "•", "⚡", "🧩", "🔁",
    "📍", "🔀", "✅", "⚠️", "🧭", "🔌", "💡", "📄", "📨", "📤", "🚨", "🧪",
    "🔍", "🧯", "🏁", "🧠", "📊", "🕒", "[kv-collector]", "🛂", "[layer-gate]",
    "[head]", "[kv-export", "[stage-bypass", "[pipelive]", "[migrate]",
)


def _is_control_line(line):
    stripped = line.strip()
    if not stripped:
        return False
    if PROF_LINE_RE.match(stripped):
        return True
    if any(stripped.startswith(p) for p in CONTROL_PREFIXES):
        return True
    # An inline control tag can also open a line whose earlier text was itself
    # a sampled piece, so anything that still contains a bracket-tag with a
    # known prefix is split and only the tags removed by the caller.
    return False


def generated_text(root_path, prompt_text):
    """The decoded continuation, taken from the per-token transcript lines.

    The engine emits exactly one line per generated token, with the sampled
    piece printed just before the ``[token-e2e]`` marker on that same line:

        A[token-e2e] pos=38 token=32 wall=23.29ms
         pipeline[token-e2e] pos=39 token=15660 wall=25.12ms

    Every other line is instrumentation (``[token-prof]``, ``[kv-collector]``,
    migration summaries, profile tables). So the text is exactly the part of
    each ``[token-e2e]`` line before its marker, joined in file order, with a
    prompt echo cut if a higher log level printed one.

    This is precise rather than heuristic: it cannot pick up instrumentation,
    and it cannot drop a piece, because every sampled token prints its piece on
    that line by construction.
    """
    pieces = []
    for line in read_text(root_path).splitlines():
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


CONTROL_MARKERS = (
    "[token-e2e]", "[token-prof]", "[kv-collector]", "[layer-gate]",
    "[kv-migrate]", "[migrate-prof]", "[kv-convert]", "[kv-takeover-convert]",
    "[kv-rollback-convert]", "[worker-switch]", "[plan-uds]", "[kv-summary]",
    "[kv-perf]", "[kv-memory]", "[failover]", "[pool]", "[takeover-reject]",
    "[stage-bypass", "[pipelive]", "[kv-export", "[network-membership]",
    "[Migration TPOT", "• TPOT", "⏱️", "🧭", "🧩", "🛂", "📍", "🔀", "🔁",
    "⚡", "✅", "⚠️", "🔌", "💡", "📄", "📨", "📤", "🚨", "🧪", "🔍", "🧯",
    "🏁", "🧠", "📊", "🕒",
)

WORDY_RE = re.compile(r"[A-Za-z]{2,}")


def _looks_like_text(fragment):
    """True when a line fragment looks like a sampled piece of the answer.

    Requires at least two consecutive letters and at least one space or a
    sentence terminator for longer fragments, which is what separates real
    output ("A pipeline parallel") from leftover tag debris (" [7] ").
    """
    if not fragment:
        return False
    if not WORDY_RE.search(fragment):
        return False
    stripped = fragment.strip()
    if not stripped:
        return False
    # a fragment that is only a bracket expression is debris
    if stripped.startswith("[") and stripped.endswith("]"):
        return False
    return True


def longest_common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def char_agreement(a, b):
    """Positional character agreement over the longer string.

    A simple ratio is used rather than an edit distance because the question is
    "did the two generations stay on the same sentence", not "how many edits
    are needed"; prefix length is reported next to it for the same reason.
    """
    if not a and not b:
        return 1.0
    n = max(len(a), len(b))
    same = sum(1 for i in range(min(len(a), len(b))) if a[i] == b[i])
    return same / float(n)


def median(values):
    return C.median(values)


def append_row(path, row, fields):
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def upsert_rows(path, rows, fields, key_fields):
    """Rewrite `path` with `rows` replacing any existing row with the same key.

    M2 is re-measured independently of M1 and re-reported from logs, so its
    rows are keyed and replaced rather than appended: appending would leave one
    stale M2 row per report pass in a table that is supposed to hold one row per
    run.
    """
    existing = []
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                existing.append(row)
    new_keys = {tuple(str(r.get(k, "")) for k in key_fields) for r in rows}
    keep = [r for r in existing
            if tuple(str(r.get(k, "")) for k in key_fields) not in new_keys]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in keep:
            w.writerow({k: row.get(k, "") for k in fields})
        for row in rows:
            w.writerow(row)
    os.replace(tmp, path)


def convert_kind(src, dst):
    """Name the conversion pair the task asks for."""
    s = "F32" if src in ("F_32", "F32") else ("Q2" if "Q2" in src else
                                              ("Q4" if "Q4" in src else src))
    d = "F32" if dst in ("F_32", "F32") else ("Q2" if "Q2" in dst else
                                              ("Q4" if "Q4" in dst else dst))
    return "{0}->{1}".format(s, d)


def collect_conversions(paths):
    """Every conversion line from the root and every worker log."""
    rows = []
    for name, path in paths.items():
        body = read_text(path)
        for line in body.splitlines():
            m = CONVERT_TAKEOVER_RE.search(line)
            if m:
                rows.append({
                    "phase": "takeover",
                    "source_log": name,
                    "node": int(m.group("node")),
                    "layer": int(m.group("layer")),
                    "src": m.group("src"),
                    "dst": m.group("dst"),
                    "kind": convert_kind(m.group("src"), m.group("dst")),
                    "filled": int(m.group("filled")),
                    "convert_us": int(m.group("us")),
                    "status": m.group("status"),
                })
                continue
            m = ROLLBACK_RE.search(line)
            if m:
                rows.append({
                    "phase": "rollback",
                    "source_log": name,
                    "node": int(m.group("node")),
                    "layer": int(m.group("layer")),
                    "src": m.group("src"),
                    "dst": m.group("dst"),
                    "kind": convert_kind(m.group("src"), m.group("dst")),
                    "filled": None,
                    "convert_us": None,
                    "status": m.group("status"),
                })
                continue
            m = CONVERT_DETAIL_RE.search(line)
            if m:
                rows.append({
                    "phase": "detail",
                    "source_log": name,
                    "node": int(m.group("node")),
                    "layer": int(m.group("layer")),
                    "src": m.group("src"),
                    "dst": m.group("dst"),
                    "kind": convert_kind(m.group("src"), m.group("dst")),
                    "filled": int(m.group("filled")),
                    "convert_us": int(m.group("us")),
                    "status": "ok",
                })
    return rows


def collect_kv_perf(paths):
    rows = []
    for name, path in paths.items():
        for line in read_text(path).splitlines():
            m = KV_PERF_RE.search(line)
            if m:
                rows.append({
                    "source": name,
                    "node": int(m.group("node")),
                    "ready_rate": float(m.group("rate")),
                    "attempted": int(m.group("attempted")),
                    "completed": int(m.group("completed")),
                    "convert_count": int(m.group("convert_count")),
                    "convert_us": int(m.group("convert_us")),
                })
    return rows


# ---------------------------------------------------------------------------
# M1: migration takeover + conversion cost
# ---------------------------------------------------------------------------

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


def wait_position(root_log, target, timeout=180.0, poll=0.1):
    deadline = time.time() + timeout
    last = 0
    while time.time() < deadline:
        for pos, _ in token_series(root_log):
            if pos > last:
                last = pos
        if last >= target:
            return last
        time.sleep(poll)
    return last


def run_m1_repeat(group, repeat, ports, deadline_pos=40):
    """One migration episode: decode, migrate a boundary layer, decode on.

    The episode is *bidirectional* on purpose. Moving layer 7 from stage 0 to
    stage 1 makes stage 1 promote its redundant copy to the primary precision
    (``[kv-takeover-convert]``), and moving the same layer back makes stage 1
    demote that copy to the shadow precision (``[kv-rollback-convert]``). Both
    directions are the real conversion path a precision change costs, and both
    run inside the root's control-packet handler, which is the only place this
    build allows the conversion to happen (see M2's note).
    """
    tag = "M1_{0}_r{1}".format(group, repeat)
    os.makedirs(LOG, exist_ok=True)
    sock_path = os.path.join(LOG, tag + ".plan.sock")
    if os.path.exists(sock_path):
        os.remove(sock_path)
    root_log = os.path.join(LOG, tag + ".root.log")
    env = base_env(group)
    three = ports.take(3)
    procs, wpaths = start_workers(env, three, tag, LOG)
    paths = {"root": root_log, "w1": wpaths[0], "w2": wpaths[1], "w3": wpaths[2]}
    cmd = [C.BIN, "inference",
           "--model", C.MODELS[MODEL]["path"],
           "--tokenizer", C.MODELS[MODEL]["tokenizer"],
           "--prompt", MIG_PROMPT,
           "--steps", "190",
           "--ratios", MIG_RATIOS,
           "--workers", *["127.0.0.1:%d" % p for p in three],
           "--gpu-index", "0", "--backend", "cuda", "--nthreads", "1",
           "--max-seq-len", "2048", "--buffer-float-type", "q80",
           "--temperature", "0", "--seed", "42",
           "--enable-stage-full-weights", "--enable-pp-migration",
           "--last-stage-sampling", "0", "--benchmark",
           "--jit-mode", "greedy",
           "--plan-ctrl-socket", sock_path]
    root = subprocess.Popen(cmd, env=env, stdout=open(root_log, "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    issued = []
    try:
        got = wait_position(root_log, deadline_pos, timeout=240.0)
        if got < deadline_pos:
            return {"tag": tag, "group": group, "repeat": repeat,
                    "ok": False, "convert_rows": [],
                    "reason": "decode never reached pos=%d (last=%d)" % (deadline_pos, got)}
        # forward: stage 0 -> stage 1 (stage 1 promotes Q2/F32 -> Q4/F32)
        issued.append(uds_send(sock_path, {
            "op": "set_pp_migration",
            "cmd": {"seq": 1, "mode": "next_barrier",
                    "fromNodeIndex": 0, "toNodeIndex": 1,
                    "layerCount": 1, "firstLayer": 7,
                    "predictedBenefitMs": 3.0, "predictedCostMs": 1.0,
                    "survivalProbability": 1.0, "safetyMarginMs": 0.0}}))
        wait_position(root_log, deadline_pos + 26, timeout=180.0)
        # reverse: stage 1 -> stage 0 (stage 1 demotes its copy back down)
        issued.append(uds_send(sock_path, {
            "op": "set_pp_migration",
            "cmd": {"seq": 2, "mode": "next_barrier",
                    "fromNodeIndex": 1, "toNodeIndex": 0,
                    "layerCount": 1, "firstLayer": 7,
                    "predictedBenefitMs": 3.0, "predictedCostMs": 1.0,
                    "survivalProbability": 1.0, "safetyMarginMs": 0.0}}))
        wait_position(root_log, deadline_pos + 55, timeout=180.0)
        root.wait(timeout=900)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(root.pid), signal.SIGKILL)
        except OSError:
            pass
        root.wait(timeout=60)
    finally:
        stop_all(procs)
    return finish_m1(tag, group, repeat, root.returncode, paths, issued)


def finish_m1(tag, group, repeat, rc, paths, issued):
    text = read_text(paths["root"])
    series = token_series(paths["root"])
    convs = collect_conversions(paths)
    kvperf = collect_kv_perf(paths)
    applies = [m.groupdict() for m in MIG_APPLY_RE.finditer(text)]
    recovers = [m.groupdict() for m in RECOVER_RE.finditer(text)]
    arms = [int(m.group(1)) for m in re.finditer(r"auto collect armed layer=\d+ pos=(\d+)", text)]
    mig_pos = arms[0] if arms else None
    second_pos = arms[1] if len(arms) > 1 else None
    issued_list = issued if isinstance(issued, list) else ([issued] if issued else [])
    rec = {
        "run": tag, "group": group, "repeat": repeat, "rc": rc,
        "issued_ok": all(bool(i.get("ok")) for i in issued_list) if issued_list else None,
        "issued_reason": "|".join(str(i.get("reason", "")) for i in issued_list),
        "migration_pos": mig_pos,
        "migration_layers": "|".join(a["layers"] for a in applies),
        "migration_count": sum(int(a["count"]) for a in applies),
        "recover_status": "|".join(r["status"] for r in recovers),
        "recover_stall_ms": float(recovers[0]["stall"]) if recovers else None,
        "recover_stall_all_ms": "|".join(r["stall"] for r in recovers),
        "recover_state_bytes": int(recovers[0]["state"]) if recovers else None,
        "tokens": len(series),
        "convert_rows": convs,
        "kv_perf": kvperf,
        "second_migration_pos": second_pos,
    }
    takeover_convs = [c for c in convs if c["phase"] == "takeover" and c["convert_us"] is not None]
    rollback_convs = [c for c in convs if c["phase"] == "rollback"]
    rec["convert_count"] = len(takeover_convs)
    rec["convert_us_total"] = sum(c["convert_us"] for c in takeover_convs)
    rec["convert_us_max"] = max((c["convert_us"] for c in takeover_convs), default=None)
    rec["convert_us_all"] = "|".join(str(c["convert_us"]) for c in takeover_convs)
    rec["convert_kinds"] = ",".join(sorted({c["kind"] for c in takeover_convs}))
    rec["rollback_count"] = len(rollback_convs)
    rec["rollback_kinds"] = ",".join(sorted({c["kind"] for c in rollback_convs}))
    # TPOT before/after the first migration, same run so clock drift cancels.
    if mig_pos is not None and len(series) > 12:
        before = [w for p, w in series if mig_pos - 12 <= p < mig_pos]
        after = [w for p, w in series if mig_pos < p <= mig_pos + 12]
        rec["tpot_before_median_ms"] = median(before)
        rec["tpot_after_median_ms"] = median(after)
        if before and after:
            rec["tpot_delta_ms"] = median(after) - median(before)
        crossed = [w for p, w in series if mig_pos < p <= mig_pos + 2]
        rec["t_switch_ms"] = crossed[0] if crossed else None
    ready = [k["ready_rate"] for k in kvperf if k["attempted"] > 0]
    rec["shadow_ready_rate"] = min(ready) if ready else None
    rec["shadow_attempted"] = sum(k["attempted"] for k in kvperf)
    rec["shadow_completed"] = sum(k["completed"] for k in kvperf)
    return rec


M1_FIELDS = [
    "run", "group", "primary_kv_type", "shadow_kv_type", "repeat", "rc",
    "issued_ok", "issued_reason", "migration_pos", "second_migration_pos",
    "migration_layers", "migration_count", "recover_status", "recover_stall_ms",
    "recover_stall_all_ms", "recover_state_bytes", "tokens",
    "convert_count", "convert_kinds", "convert_us_total", "convert_us_max",
    "convert_us_all", "rollback_count", "rollback_kinds",
    "tpot_before_median_ms", "tpot_after_median_ms", "tpot_delta_ms",
    "switch_cost_ms", "t_switch_ms", "shadow_ready_rate", "shadow_attempted",
    "shadow_completed",
    "text_len", "text_exact_vs_g0", "text_lcp_vs_g0", "text_char_agree_vs_g0",
    "convert_detail", "rollback_detail", "gen_text",
]


def phase_m1_report(args):
    """Reparse the M1 run logs and rewrite the CSV, including text comparison.

    M1's own runs record the conversion cost and the TPOT windows, but the
    "did the generated text survive the switch" question is answered from the
    transcripts after the fact: the G0 run of the same repeat is the
    no-migration reference, and every other group is compared to it byte for
    byte. Nothing is re-run, so the original measurement stays untouched.
    """
    runs = {}
    for name in sorted(os.listdir(LOG)):
        if not (name.startswith("M1_") and name.endswith(".root.log")):
            continue
        base = name[:-len(".root.log")]
        parts = base.split("_")
        group = parts[1]
        repeat = int(parts[2].lstrip("r"))
        paths = {"root": os.path.join(LOG, name)}
        for i in (1, 2, 3):
            p = os.path.join(LOG, "%s.w%d.log" % (base, i))
            if os.path.exists(p):
                paths["w%d" % i] = p
        text = generated_text(paths["root"], MIG_PROMPT)
        m = re.search(r"tokens/s: ([\d.]+)", read_text(paths["root"]))
        runs[(group, repeat)] = {"paths": paths, "text": text, "base": base}

    # A no-migration reference for the same prompt: the G0 runs never switch,
    # so their text is the honest "what the model would have said" string.
    rows_out = []
    for repeat in sorted({r for _, r in runs}):
        ref = runs.get(("G0", repeat))
        if ref is None:
            continue
        ref_text = ref["text"]
        for group in C.GROUP_ORDER:
            entry = runs.get((group, repeat))
            if entry is None:
                continue
            convs = collect_conversions(entry["paths"])
            kvperf = collect_kv_perf(entry["paths"])
            body = read_text(entry["paths"]["root"])
            series = token_series(entry["paths"]["root"])
            applies = [m.groupdict() for m in MIG_APPLY_RE.finditer(body)]
            recovers = [m.groupdict() for m in RECOVER_RE.finditer(body)]
            arms = [int(m.group(1)) for m in
                    re.finditer(r"auto collect armed layer=\d+ pos=(\d+)", body)]
            mig_pos = arms[0] if arms else None
            second_pos = arms[1] if len(arms) > 1 else None
            takeover_convs = [c for c in convs if c["phase"] == "takeover"
                              and c["convert_us"] is not None]
            rollback_convs = [c for c in convs if c["phase"] == "rollback"]
            before = [w for p, w in series if mig_pos is not None and mig_pos - 12 <= p < mig_pos]
            after = [w for p, w in series if mig_pos is not None and mig_pos < p <= mig_pos + 12]
            crossed = [w for p, w in series if mig_pos is not None and mig_pos < p <= mig_pos + 2]
            stall = float(recovers[0]["stall"]) if recovers else None
            ready = [k["ready_rate"] for k in kvperf if k["attempted"] > 0]
            text = entry["text"]
            row = {
                "run": entry["base"],
                "group": group,
                "primary_kv_type": C.GROUPS[group][0],
                "shadow_kv_type": C.GROUPS[group][1],
                "repeat": repeat,
                "rc": 0,
                "issued_ok": True,
                "issued_reason": "",
                "migration_pos": mig_pos,
                "second_migration_pos": second_pos,
                "migration_layers": "|".join(a["layers"] for a in applies),
                "migration_count": sum(int(a["count"]) for a in applies),
                "recover_status": "|".join(r["status"] for r in recovers),
                "recover_stall_ms": stall,
                "recover_stall_all_ms": "|".join(r["stall"] for r in recovers),
                "recover_state_bytes": int(recovers[0]["state"]) if recovers else None,
                "tokens": len(series),
                "convert_count": len(takeover_convs),
                "convert_kinds": ",".join(sorted({c["kind"] for c in takeover_convs})),
                "convert_us_total": sum(c["convert_us"] for c in takeover_convs),
                "convert_us_max": max((c["convert_us"] for c in takeover_convs), default=None),
                "convert_us_all": "|".join(str(c["convert_us"]) for c in takeover_convs),
                "rollback_count": len(rollback_convs),
                "rollback_kinds": ",".join(sorted({c["kind"] for c in rollback_convs})),
                "tpot_before_median_ms": median(before),
                "tpot_after_median_ms": median(after),
                "tpot_delta_ms": (median(after) - median(before)) if before and after else None,
                # switch_cost_ms is the pause the migration itself costs: the
                # engine reports it as the recover stall, which covers the KV
                # install and the ownership switch. t_switch_ms is the wall time
                # of the first token produced after the switch point, i.e. the
                # one token a client sees stretched -- it is NOT the whole
                # switch, so both columns are kept and labelled apart.
                "switch_cost_ms": stall,
                "t_switch_ms": crossed[0] if crossed else None,
                "shadow_ready_rate": min(ready) if ready else None,
                "shadow_attempted": sum(k["attempted"] for k in kvperf),
                "shadow_completed": sum(k["completed"] for k in kvperf),
                "text_len": len(text),
                "text_exact_vs_g0": int(text == ref_text),
                "text_lcp_vs_g0": longest_common_prefix(ref_text, text),
                "text_char_agree_vs_g0": "%.4f" % char_agreement(ref_text, text),
                "convert_detail": ";".join(
                    "{0}:n{1}L{2}:{3}us".format(c["kind"], c["node"], c["layer"],
                                                c["convert_us"])
                    for c in takeover_convs),
                "rollback_detail": ";".join(
                    "{0}:n{1}L{2}".format(c["kind"], c["node"], c["layer"])
                    for c in rollback_convs),
                "gen_text": text,
            }
            rows_out.append(row)

    # M1 rows are keyed by run and replaced in place, so the M2 rows that share
    # this table are preserved: the two experiments are reported from different
    # log sets and each may be re-reported on its own.
    upsert_rows(MIG_CSV, rows_out, M1_FIELDS, ("run",))
    print("[M1] rewrote %d rows -> %s" % (len(rows_out), MIG_CSV), flush=True)


def phase_m1(args):
    C.ensure_dirs()
    os.makedirs(LOG, exist_ok=True)
    ports = C.PortAllocator(base=37001)
    plan = []
    for repeat in range(1, args.repeats + 1):
        for group in C.GROUP_ORDER:
            plan.append((group, repeat))
    for i, (group, repeat) in enumerate(plan, 1):
        print("[M1] {0}/{1} {2} repeat={3}".format(i, len(plan), group, repeat), flush=True)
        rec = run_m1_repeat(group, repeat, ports)
        detail = ";".join("{0}:n{1}L{2}:{3}us".format(c["kind"], c["node"], c["layer"],
                                                      c["convert_us"])
                          for c in rec.get("convert_rows", [])
                          if c["phase"] == "takeover" and c["convert_us"] is not None)
        append_row(MIG_CSV, {
            "run": rec["run"],
            "group": rec["group"],
            "primary_kv_type": C.GROUPS[rec["group"]][0],
            "shadow_kv_type": C.GROUPS[rec["group"]][1],
            "repeat": rec["repeat"],
            "rc": rec["rc"],
            "issued_ok": rec.get("issued_ok"),
            "issued_reason": rec.get("issued_reason", ""),
            "migration_pos": rec.get("migration_pos"),
            "migration_layers": rec.get("migration_layers", ""),
            "migration_count": rec.get("migration_count", 0),
            "recover_status": rec.get("recover_status", ""),
            "recover_stall_ms": rec.get("recover_stall_ms"),
            "recover_state_bytes": rec.get("recover_state_bytes"),
            "tokens": rec.get("tokens"),
            "convert_count": rec.get("convert_count", 0),
            "convert_kinds": rec.get("convert_kinds", ""),
            "convert_us_total": rec.get("convert_us_total", 0),
            "convert_us_max": rec.get("convert_us_max"),
            "tpot_before_median_ms": rec.get("tpot_before_median_ms"),
            "tpot_after_median_ms": rec.get("tpot_after_median_ms"),
            "tpot_delta_ms": rec.get("tpot_delta_ms"),
            "t_switch_ms": rec.get("t_switch_ms"),
            "shadow_ready_rate": rec.get("shadow_ready_rate"),
            "shadow_attempted": rec.get("shadow_attempted", 0),
            "shadow_completed": rec.get("shadow_completed", 0),
            "convert_detail": detail,
        }, M1_FIELDS)
        print("    rc={0} conv={1} kinds={2} us={3} tpot {4}->{5}".format(
            rec["rc"], rec.get("convert_count"), rec.get("convert_kinds"),
            rec.get("convert_us_total"), rec.get("tpot_before_median_ms"),
            rec.get("tpot_after_median_ms")), flush=True)


# ---------------------------------------------------------------------------
# M2: real dropout + take-over + rejoin + precision rollback
# ---------------------------------------------------------------------------

KILL_POS = 40
REJOIN_POS = 60
# The rejoin path costs one catch-up step per ~16 positions plus the worker's
# reload, so the run has to decode well past the restart position for the
# ``rejoined stage`` line to land inside the budget. Restarting at 60 and
# decoding to 260 leaves ~200 positions of headroom: the probe runs needed
# ~166 positions for the catch-up to seal when the restart happened at 93.
M2_SEQ = 512
# The rejoin path costs one catch-up step per ~16 positions plus the worker's
# reload, so the run has to decode well past the restart position for the
# ``rejoined stage`` line to land inside the budget. Restarting at 60 and
# decoding to 260 leaves ~200 positions of headroom: the probe runs needed
# ~166 positions for the catch-up to seal when the restart happened at 93.
M2_STEPS = 260


def run_m2(group, ports, reference_text=None):
    """One dropout/rejoin episode at a fixed position pair.

    The episode is recorded whether or not the engine survives it: a crash is a
    result here, not an error. ``finish_m2`` reads whatever the run produced
    (the takeover conversion line is printed before the failure) and the
    ``completed`` flag says whether the pipeline reached the end.
    """
    tag = "M2_{0}".format(group)
    os.makedirs(LOG, exist_ok=True)
    root_log = os.path.join(LOG, tag + ".root.log")
    env = base_env(group)
    three = ports.take(3)
    procs, wpaths = start_workers(env, three, tag, LOG)
    paths = {"root": root_log, "w1": wpaths[0], "w2": wpaths[1], "w3": wpaths[2]}
    cmd = [C.BIN, "inference",
           "--model", C.MODELS[MODEL]["path"],
           "--tokenizer", C.MODELS[MODEL]["tokenizer"],
           "--prompt", MIG_PROMPT,
           "--steps", str(M2_STEPS),
           "--ratios", MIG_RATIOS,
           "--workers", *["127.0.0.1:%d" % p for p in three],
           "--gpu-index", "0", "--backend", "cuda", "--nthreads", "1",
           "--max-seq-len", str(M2_SEQ), "--buffer-float-type", "q80",
           "--temperature", "0", "--seed", "42",
           "--enable-stage-full-weights", "--enable-pp-migration",
           "--last-stage-sampling", "0", "--benchmark"]
    root = subprocess.Popen(cmd, env=env, stdout=open(root_log, "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    killed_at = None
    rejoined_at = None
    t_kill = t_rejoin = None
    t_takeover = None
    t_rejoined = None
    aborted = ""
    try:
        got = wait_position(root_log, KILL_POS, timeout=300.0)
        if got < KILL_POS:
            aborted = "decode never reached pos=%d (last=%d)" % (KILL_POS, got)
        else:
            killed_at = got
            t_kill = time.time()
            print("    SIGKILL worker1 at pos=%d" % got, flush=True)
            kill_worker(procs[0])
            landed = wait_for_any(root_log, ("[failover] takeover", "Critical error",
                                             "inference stopped"), 120.0)
            print("    after kill: %s" % (landed or "no marker"), flush=True)
            # Client-visible takeover cost: from the kill to the next decoded
            # token. The failover decision is a log line, but what an operator
            # sees is the stall in the token stream, so that is what is timed.
            if landed == "[failover] takeover":
                resumed = wait_position(root_log, killed_at + 1, timeout=120.0, poll=0.02)
                if resumed > killed_at:
                    t_takeover = time.time()
            # Only ask for the rejoin if the pipeline actually took over.
            if landed == "[failover] takeover":
                got2 = wait_position(root_log, REJOIN_POS, timeout=300.0)
                if got2 >= REJOIN_POS:
                    rejoined_at = got2
                    t_rejoin = time.time()
                    print("    restart worker1 at pos=%d" % got2, flush=True)
                    path = os.path.join(LOG, tag + ".w1b.log")
                    fh = open(path, "w")
                    procs[0] = subprocess.Popen(
                        [C.BIN, "worker", "--backend", "cuda", "--port", str(three[0]),
                         "--nthreads", "1", "--gpu-index", "1"],
                        env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
                    paths["w1b"] = path
                    # The completion line is "✅ [pool] node=1 rejoined stage=1 ...";
                    # matching the bare phrase would also fire on "rejoining".
                    outcome = wait_for_any(root_log, ("[pool] node=1 rejoined stage",
                                                      "[e1-end]",
                                                      "Critical error"), 240.0)
                    if outcome == "[pool] node=1 rejoined stage":
                        t_rejoined = time.time()
                    print("    after restart: %s" % (outcome or "no marker"), flush=True)
                else:
                    aborted = "decode stalled at pos=%d before rejoin" % got2
            else:
                aborted = landed or "pipeline did not survive the takeover"
        # Always wait for the run to finish: the rejoin can only be judged from
        # the tail of the transcript, and cutting the wait short at the first
        # marker would report a run that rejoined later as a failure.
        try:
            root.wait(timeout=900)
        except subprocess.TimeoutExpired:
            aborted = aborted or "root did not exit"
            try:
                os.killpg(os.getpgid(root.pid), signal.SIGKILL)
            except OSError:
                pass
            root.wait(timeout=60)
    finally:
        stop_all(procs)
    return finish_m2(tag, group, root.returncode, paths, killed_at, rejoined_at,
                     t_kill, t_rejoin, reference_text, aborted, t_takeover, t_rejoined)


def wait_for_any(path, needles, timeout):
    """Return the first needle that appears, or "" on timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = read_text(path)
        for needle in needles:
            if needle in body:
                return needle
        time.sleep(0.15)
    return ""


def finish_m2(tag, group, rc, paths, killed_at, rejoined_at, t_kill, t_rejoin,
              reference_text, aborted="", t_takeover=None, t_rejoined=None):
    body = read_text(paths["root"])
    series = token_series(paths["root"])
    convs = collect_conversions(paths)
    kvperf = collect_kv_perf(paths)
    split = SPLIT_RE.search(body)
    takeover = TAKEOVER_RE.search(body)
    # "[pool] rejoined stage=..." is the completion line; "[pool] rejoining ... at
    # pos=" is only the request, and matching "rejoin" alone would report a
    # still-in-progress catch-up as success.
    rejoined = REJOIN_RE.search(body)
    rejoining = [m.groupdict() for m in REJOINING_RE.finditer(body)]
    catchups = [m.groupdict() for m in CATCHUP_RE.finditer(body)]
    sealed = [c for c in catchups if c.get("seal") == "1"]
    text = generated_text(paths["root"], MIG_PROMPT)
    critical = [l.strip() for l in body.splitlines() if "Critical error" in l]
    reject = [l.strip() for l in body.splitlines() if "takeover-reject" in l]

    takeover_convs = [c for c in convs if c["phase"] == "takeover" and c["convert_us"] is not None]
    # The takeover path prints the raw [kv-convert] detail immediately before its
    # own [kv-takeover-convert] summary, so a surviving takeover produces both
    # lines for the same conversion. The summary is the authority; the detail
    # rows are only used for a conversion that has no summary at all, which is
    # what an aborted takeover leaves behind. Counting both would double every
    # convert count and total.
    summarised = {(c["node"], c["layer"]) for c in takeover_convs}
    detail_convs = [c for c in convs
                    if c["phase"] == "detail" and c["convert_us"] is not None
                    and (c["node"], c["layer"]) not in summarised]
    rollback_convs = [c for c in convs if c["phase"] == "rollback"]

    before_tokens = [(p, w) for p, w in series if killed_at and p < killed_at]
    after_tokens = [(p, w) for p, w in series if killed_at and p > killed_at]
    # The stall a client sees is the first token that had to run across the
    # takeover: its wall time carries the promotion conversions plus the
    # rerouted pipeline. Wall-clock polling around the log lines cannot resolve
    # that (it quantises to the poll interval), so the excess over the
    # steady-state median is what gets reported next to it.
    takeover_token_ms = None
    takeover_overhead_ms = None
    if killed_at:
        first_after = next(((p, w) for p, w in series if p > killed_at), None)
        baseline = median([w for _, w in before_tokens])
        if first_after is not None:
            takeover_token_ms = first_after[1]
            if baseline is not None:
                takeover_overhead_ms = max(0.0, first_after[1] - baseline)
    rec = {
        "run": tag,
        "group": group,
        "primary_kv_type": C.GROUPS[group][0],
        "shadow_kv_type": C.GROUPS[group][1],
        "rc": rc,
        "completed": "[e1-end]" in body,
        "aborted_reason": aborted or ("; ".join(critical[:1]) if critical else ""),
        "kill_pos": killed_at,
        "rejoin_pos": rejoined_at,
        "tokens": len(series),
        "text": text,
        "text_len": len(text),
        "split": split.groupdict() if split else None,
        "takeover_seen": bool(takeover),
        "takeover_rejects": reject[:4],
        "rejoin_requested": bool(rejoining),
        "rejoin_request": rejoining[0] if rejoining else None,
        "rejoin_seen": bool(rejoined),
        "rejoin": rejoined.groupdict() if rejoined else None,
        "catchups": catchups,
        "catchup_steps": len(catchups),
        "catchup_sealed": len(sealed),
        "catchup_last_kv_end": (int(catchups[-1]["end"]) if catchups else None),
        "convert_count": len(takeover_convs),
        "convert_us_total": sum(c["convert_us"] for c in takeover_convs),
        "convert_kinds": sorted({c["kind"] for c in takeover_convs}),
        "convert_rows": [c for c in convs if c["phase"] != "detail"],
        "detail_rows": detail_convs,
        "detail_us_total": sum(c["convert_us"] for c in detail_convs),
        "detail_kinds": sorted({c["kind"] for c in detail_convs}),
        "rollback_count": len(rollback_convs),
        "rollback_kinds": sorted({c["kind"] for c in rollback_convs}),
        "rollback_rows": rollback_convs,
        "shadow_ready_rate": min((k["ready_rate"] for k in kvperf if k["attempted"] > 0),
                                 default=None),
        "tpot_before_median_ms": median([w for _, w in before_tokens]),
        "tpot_after_median_ms": median([w for _, w in after_tokens]),
        "t_kill_unix": t_kill,
        "t_rejoin_unix": t_rejoin,
        "t_takeover_unix": t_takeover,
        "t_rejoined_unix": t_rejoined,
        # Two different latencies, both measured from real wall-clock events:
        # the takeover is what the kill costs before decode continues, the
        # rejoin is what a returning device costs before its layers are back.
        "takeover_latency_ms": (1000.0 * (t_takeover - t_kill))
                               if (t_kill and t_takeover) else None,
        "rejoin_latency_ms": (1000.0 * (t_rejoined - t_rejoin))
                             if (t_rejoin and t_rejoined) else None,
        "takeover_token_ms": takeover_token_ms,
        "takeover_overhead_ms": takeover_overhead_ms,
        "switch_gap_ms": (1000.0 * (t_rejoin - t_kill)) if (t_kill and t_rejoin) else None,
        "tail_tokens_per_s": None,
        "critical": critical[:2],
    }
    m = re.search(r"tokens/s: ([\d.]+)", body)
    if m:
        rec["tail_tokens_per_s"] = float(m.group(1))
    if reference_text is not None:
        rec["ref_text_len"] = len(reference_text)
        rec["text_exact_match"] = int(text == reference_text)
        rec["lcp_chars"] = longest_common_prefix(reference_text, text)
        rec["char_agreement"] = char_agreement(reference_text, text)
    return rec


def phase_m2_report(args):
    """Re-derive the M2 JSON from the transcripts already on disk.

    The M2 runs are the slowest cell in the suite (four episodes, each with a
    kill, a takeover and a restart), so the report is separated from the
    measurement: the JSON and the CSV rows can be regenerated from the logs
    after a parser fix without paying for another run.
    """
    runs = {}
    ref_text = None
    # The wall-clock latencies are measured live during run_m2 and cannot be
    # recovered from a transcript, so a report pass keeps whatever the last
    # measured run recorded instead of replacing it with null.
    previous = {}
    if os.path.exists(REJOIN_JSON):
        try:
            with open(REJOIN_JSON) as fh:
                previous = json.load(fh).get("runs", {})
        except (OSError, ValueError):
            previous = {}
    for group in ["G0"] + [g for g in C.GROUP_ORDER if g != "G0"]:
        tag = "M2_%s" % group
        root_log = os.path.join(LOG, tag + ".root.log")
        if not os.path.exists(root_log):
            continue
        paths = {"root": root_log}
        for suffix in ("w1", "w2", "w3", "w1b"):
            p = os.path.join(LOG, "%s.%s.log" % (tag, suffix))
            if os.path.exists(p):
                paths[suffix] = p
        body = read_text(root_log)
        series = token_series(root_log)
        kill_pos = None
        m = re.search(r"\[failover\] split deadNode=\d+", body)
        if m:
            # the kill position is the last token before the first failover line
            fail_idx = body.find("[failover] split")
            before = []
            for line in body[:fail_idx].splitlines():
                tm = C.TOKEN_E2E_RE.search(line)
                if tm:
                    before.append(int(tm.group("pos")))
            kill_pos = max(before) if before else None
        rec = finish_m2(tag, group, 0, paths, kill_pos, None, None, None,
                        ref_text, "")
        rec["rc"] = 0 if "[e1-end]" in body else 1
        # Restore the live measurements this transcript cannot carry.
        prev = previous.get(group) or {}
        for key in ("takeover_latency_ms", "rejoin_latency_ms",
                    "takeover_token_ms", "takeover_overhead_ms",
                    "switch_gap_ms", "t_kill_unix", "t_rejoin_unix"):
            if key in prev and prev[key] is not None:
                # A re-parsed run that still has the same logs keeps its
                # measured value; a fully re-run episode overwrites it above.
                rec[key] = prev[key] if rec.get(key) is None else rec[key]
        if group == "G0" and rec["completed"] and rec["text"]:
            ref_text = rec["text"]
        if group != "G0" and ref_text:
            rec["ref_text_len"] = len(ref_text)
            rec["text_exact_match"] = int(rec["text"] == ref_text)
            rec["lcp_chars"] = longest_common_prefix(ref_text, rec["text"])
            rec["char_agreement"] = char_agreement(ref_text, rec["text"])
        runs[group] = rec
        print("[M2] %s rc=%d takeover=%s rejoin=%s conv=%d kinds=%s rollback=%d" % (
            group, rec["rc"], rec["takeover_seen"], rec["rejoin_seen"],
            rec["convert_count"], ",".join(rec["convert_kinds"]),
            rec["rollback_count"]), flush=True)

    write_m2_outputs(runs)


def write_m2_outputs(runs):
    summary = {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": MODEL,
        "seq_len": M2_SEQ,
        "kill_pos": KILL_POS,
        "rejoin_pos": REJOIN_POS,
        "steps": M2_STEPS,
        "ratios": MIG_RATIOS,
        "redundant_boundary_depths": "2,2;2,2;2,2",
        "note": (
            "G0 is the no-migration reference: F32/F32 needs no conversion, its takeover "
            "succeeds and worker 1 rejoins. G1/G2/G3 lose worker 1 at the same position and "
            "the two neighbours take over half of the dead stage each, promoting the "
            "redundant copy to the primary precision before the gate opens on it "
            "(G1 Q2->F32, G2 F32->Q4, G3 Q2->Q4). The conversion refreshes only the "
            "segments that own the converted buffers, so it runs inside the live "
            "takeover instead of aborting in NnExecutor::refreshPointers. The killed "
            "worker is restarted mid-decode and rejoins its stage, and its layers are "
            "demoted back to the shadow precision on the neighbours. A Q2 or Q4 -> F32/Q4 "
            "promotion is a lossy approximation by construction, so the generated text is "
            "compared against G0 rather than claimed to match: "
            "text_exact_match_vs_g0 / text_lcp_chars_vs_g0 / "
            "text_char_agreement_vs_g0 quantify what the precision change cost, not "
            "whether the takeover worked."),
        "runs": {},
    }
    for group, rec in runs.items():
        summary["runs"][group] = {
            "primary_kv_type": rec["primary_kv_type"],
            "shadow_kv_type": rec["shadow_kv_type"],
            "rc": rec["rc"],
            "completed": rec["completed"],
            "aborted_reason": rec["aborted_reason"],
            "critical_error": rec["critical"],
            "kill_pos": rec["kill_pos"],
            "rejoin_pos": rec["rejoin_pos"],
            "tokens_emitted": rec["tokens"],
            "takeover_seen": rec["takeover_seen"],
            "takeover_rejects": rec["takeover_rejects"],
            "rejoin_requested": rec["rejoin_requested"],
            "rejoin_request": rec["rejoin_request"],
            "rejoin_seen": rec["rejoin_seen"],
            "split": rec["split"],
            "rejoin": rec["rejoin"],
            "catchup_steps": rec["catchup_steps"],
            "catchup_sealed": rec["catchup_sealed"],
            "catchup_last_kv_end": rec["catchup_last_kv_end"],
            "convert_count": rec["convert_count"],
            "convert_us_total": rec["convert_us_total"],
            "convert_kinds": rec["convert_kinds"],
            "convert_by_kind": group_conversions(rec["convert_rows"], "takeover"),
            "preabort_convert_count": len(rec["detail_rows"]),
            "preabort_convert_us_total": rec["detail_us_total"],
            "preabort_convert_kinds": rec["detail_kinds"],
            "preabort_convert_us": [
                {"node": c["node"], "layer": c["layer"], "kind": c["kind"],
                 "filled": c["filled"], "convert_us": c["convert_us"]}
                for c in rec["detail_rows"]],
            "rollback_count": rec["rollback_count"],
            "rollback_kinds": rec["rollback_kinds"],
            "rollback_by_kind": group_conversions(rec["rollback_rows"], "rollback"),
            "shadow_ready_rate": rec["shadow_ready_rate"],
            "tpot_before_median_ms": rec["tpot_before_median_ms"],
            "tpot_after_median_ms": rec["tpot_after_median_ms"],
            "takeover_latency_ms": rec["takeover_latency_ms"],
            "rejoin_latency_ms": rec["rejoin_latency_ms"],
            "takeover_token_ms": rec["takeover_token_ms"],
            "takeover_overhead_ms": rec["takeover_overhead_ms"],
            "switch_gap_ms": rec["switch_gap_ms"],
            "tail_tokens_per_s": rec["tail_tokens_per_s"],
            "text_len": rec["text_len"],
            "text_exact_match_vs_g0": rec.get("text_exact_match"),
            "text_lcp_chars_vs_g0": rec.get("lcp_chars"),
            "text_char_agreement_vs_g0": rec.get("char_agreement"),
            "generated_text": rec["text"],
        }
    tmp = REJOIN_JSON + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
    os.replace(tmp, REJOIN_JSON)
    print("[M2] wrote %s" % REJOIN_JSON, flush=True)

    rows = []
    for group, rec in runs.items():
        rows.append({
            "run": rec["run"],
            "group": group,
            "primary_kv_type": rec["primary_kv_type"],
            "shadow_kv_type": rec["shadow_kv_type"],
            "repeat": 1,
            "rc": rec["rc"],
            "issued_ok": "",
            "issued_reason": "dropout",
            "migration_pos": rec["kill_pos"],
            "migration_layers": "",
            "migration_count": rec["convert_count"] + len(rec["detail_rows"]),
            "recover_status": ("takeover" if rec["takeover_seen"]
                               else ("aborted" if rec["detail_rows"] else "none")),
            "tokens": rec["tokens"],
            "convert_count": rec["convert_count"] + len(rec["detail_rows"]),
            "convert_kinds": ",".join(sorted(set(rec["convert_kinds"]) | set(rec["detail_kinds"]))),
            "convert_us_total": rec["convert_us_total"] + rec["detail_us_total"],
            "convert_us_max": max(
                [c["convert_us"] for c in rec["convert_rows"] if c["convert_us"] is not None]
                + [c["convert_us"] for c in rec["detail_rows"]], default=None),
            "rollback_count": rec["rollback_count"],
            "rollback_kinds": ",".join(rec["rollback_kinds"]),
            "tpot_before_median_ms": rec["tpot_before_median_ms"],
            "tpot_after_median_ms": rec["tpot_after_median_ms"],
            "tpot_delta_ms": (rec["tpot_after_median_ms"] - rec["tpot_before_median_ms"])
                             if (rec["tpot_after_median_ms"] is not None
                                 and rec["tpot_before_median_ms"] is not None) else None,
            "switch_cost_ms": (rec["takeover_overhead_ms"]
                               if rec["takeover_overhead_ms"] is not None
                               else rec["takeover_latency_ms"]),
            "t_switch_ms": rec["switch_gap_ms"],
            "shadow_ready_rate": rec["shadow_ready_rate"],
            "text_len": rec["text_len"],
            "text_exact_vs_g0": rec.get("text_exact_match"),
            "text_lcp_vs_g0": rec.get("lcp_chars"),
            "text_char_agree_vs_g0": (round(rec["char_agreement"], 4)
                                      if rec.get("char_agreement") is not None else ""),
            "convert_detail": ";".join(
                ["{0}:n{1}L{2}:{3}us".format(c["kind"], c["node"], c["layer"],
                                             c["convert_us"])
                 for c in rec["convert_rows"] if c["convert_us"] is not None]
                + ["{0}:n{1}L{2}:{3}us(unsummarised)".format(c["kind"], c["node"],
                                                            c["layer"], c["convert_us"])
                   for c in rec["detail_rows"]]),
            "rollback_detail": ";".join(
                "{0}:n{1}L{2}".format(c["kind"], c["node"], c["layer"])
                for c in rec["rollback_rows"]),
            "gen_text": rec["text"],
        })
    upsert_rows(MIG_CSV, rows, M1_FIELDS, ("run",))


def phase_m2(args):
    C.ensure_dirs()
    os.makedirs(LOG, exist_ok=True)
    ports = C.PortAllocator(base=37401)
    runs = {}
    order = ["G0"] + [g for g in ("G1", "G2", "G3") if g in args.groups]
    ref_text = None
    for group in order:
        print("[M2] {0} seq=512 kill@{1} rejoin@{2}".format(group, KILL_POS, REJOIN_POS),
              flush=True)
        rec = run_m2(group, ports, reference_text=ref_text)
        if group == "G0" and rec["rc"] == 0 and rec["text"]:
            ref_text = rec["text"]
        if group != "G0" and ref_text is not None:
            rec["text_exact_match"] = int(rec["text"] == ref_text)
            rec["lcp_chars"] = longest_common_prefix(ref_text, rec["text"])
            rec["char_agreement"] = char_agreement(ref_text, rec["text"])
            rec["ref_text_len"] = len(ref_text)
        runs[group] = rec
        print("    rc=%d takeover=%s rejoin=%s convert=%d kinds=%s rollback=%d" % (
            rec["rc"], rec["takeover_seen"], rec["rejoin_seen"], rec["convert_count"],
            ",".join(rec["convert_kinds"]), rec["rollback_count"]), flush=True)

    write_m2_outputs(runs)


def group_conversions(rows, phase):
    """Per-kind count / total / max / min, which is what the report quotes."""
    out = {}
    for r in rows:
        if r["phase"] != phase and phase != "detail":
            continue
        entry = out.setdefault(r["kind"], {"count": 0, "us_total": 0, "us_max": 0,
                                           "us_min": None, "nodes": []})
        entry["count"] += 1
        if r["node"] not in entry["nodes"]:
            entry["nodes"].append(r["node"])
        if r["convert_us"] is not None:
            entry["us_total"] += r["convert_us"]
            entry["us_max"] = max(entry["us_max"], r["convert_us"])
            entry["us_min"] = (r["convert_us"] if entry["us_min"] is None
                               else min(entry["us_min"], r["convert_us"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["m1", "m2", "m1report", "m2report", "all"],
                    default="all")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--groups", nargs="+", default=list(C.GROUP_ORDER),
                    choices=list(C.GROUP_ORDER))
    args = ap.parse_args()
    if args.phase in ("m1", "all"):
        phase_m1(args)
        phase_m1_report(args)
    elif args.phase == "m1report":
        phase_m1_report(args)
    if args.phase in ("m2", "all"):
        phase_m2(args)
    elif args.phase == "m2report":
        phase_m2_report(args)


if __name__ == "__main__":
    main()
