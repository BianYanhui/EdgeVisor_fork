#!/usr/bin/env python3
"""Backfill ``decode_wire_bytes_per_tok`` into the 1A / 1C tables from saved logs.

The column is derived, not measured twice: every input (``[pp-comm]`` send
totals, the ``[mb-trace]`` batched prefill forwards and ``wire_bytes_per_tok``)
is already in the transcripts each run wrote, so recomputing it cannot drift
from the row it belongs to.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import t4_dyn_common as C
import run_dyn_suite as S


def logs_for(log_dir, tag):
    texts = {}
    root = os.path.join(log_dir, tag + ".root.log")
    if os.path.exists(root):
        with open(root, errors="ignore") as fh:
            texts["root"] = fh.read()
    for i in (1, 2, 3):
        p = os.path.join(log_dir, "{0}.w{1}.log".format(tag, i))
        if os.path.exists(p):
            with open(p, errors="ignore") as fh:
                texts["w{0}".format(i)] = fh.read()
    return texts


def backfill(csv_path, log_dir, fields, tag_key="run_id"):
    rows = C.read_csv(csv_path)
    if not rows:
        print("[backfill] {0} empty".format(csv_path))
        return
    for r in rows:
        tag = r[tag_key]
        texts = logs_for(log_dir, tag)
        if not texts:
            r["decode_wire_bytes_per_tok"] = ""
            continue
        comm = C.parse_pp_comm(texts)
        mb = C.parse_mb_trace(texts.get("root", ""))
        wire = next((x["wire_bytes_per_tok"] for x in comm
                     if x["role"] == "worker"), None)
        r["decode_wire_bytes_per_tok"] = C.fmt(
            S.decode_wire_per_per_tok(comm, mb, wire)
            if hasattr(S, "decode_wire_per_per_tok")
            else S.decode_wire_per_tok(comm, mb, wire), 1)
    C.write_csv(csv_path, rows, fields)
    print("[backfill] {0}: {1} rows".format(csv_path, len(rows)))


def main():
    backfill(S.ADAPT_CSV, os.path.join(C.LOG_DIR, "1a"), S.ADAPT_FIELDS)
    backfill(S.P14_CSV, os.path.join(C.LOG_DIR, "1c"), S.P14_FIELDS)


if __name__ == "__main__":
    main()
