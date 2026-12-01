#!/usr/bin/env python3
"""Build a sparse local replica of a dllama weight file on a disk-tight host.

The 5-node cluster runs Qwen3 8B with `rog` as a Vulkan *worker*, and rog has
only 2.8 GiB free against a 6.7 GB model.  The engine's loader mmaps each layer
range separately (``openMmapFileRange``) and never reads the layers a stage does
not own, so a file that is *sparse everywhere except the ranges this stage
needs* has exactly the same bytes at exactly the same offsets as the original.

That is what this tool writes:

    header              always copied (offset 0, headerSize bytes)
    token embedding     only when the stage is the pipeline head
    layer ranges        only the layers this stage owns (primary + redundant)
    final block         only when the stage is the pipeline tail

Everything else stays an unallocated hole, so the file costs the disk only what
the stage really needs while keeping ``fileSize`` and every layer offset intact.

Usage (run on the machine that holds the real model):

    python3 make_sparse_model.py --src <real.m> --dst <sparse.m> \
        --stage 2 --ratios '1@10*1@10*1@8*1@4*1@4'
"""

import argparse
import json
import os
import struct
import sys

# Header keys the loader understands; only the ones this tool needs are named.
KEY_N_LAYERS = None


def read_header(path):
    """Parse the dllama header the same way loadLlmHeader does."""
    with open(path, "rb") as fh:
        magic = struct.unpack("<i", fh.read(4))[0]
        if magic != 0xA00ABCD:
            raise SystemExit("unsupported magic 0x{0:X} in {1}".format(magic, path))
        header_size = struct.unpack("<i", fh.read(4))[0]
        raw = fh.read(header_size)
    values = struct.unpack("<{0}i".format(header_size // 4), raw)
    kv = {}
    for i in range(0, len(values), 2):
        kv[values[i]] = values[i + 1]
    return header_size, kv


# Key ids from llm.hpp. Only the ones that decide byte layout are needed.
KEYS = {
    "DIM": None, "HIDDEN_DIM": None, "N_LAYERS": None, "N_HEADS": None,
    "N_KV_HEADS": None, "N_EXPERTS": None, "VOCAB_SIZE": None,
    "HEAD_DIM": None, "MOE_HIDDEN_DIM": None, "WEIGHT_FLOAT_TYPE": None,
    "ARCH_TYPE": None,
}
KEY_NAME = {
    0: "VERSION", 1: "ARCH_TYPE", 2: "DIM", 3: "HIDDEN_DIM", 4: "N_LAYERS",
    5: "N_HEADS", 6: "N_KV_HEADS", 7: "N_EXPERTS", 8: "N_ACTIVE_EXPERTS",
    9: "VOCAB_SIZE", 10: "SEQ_LEN", 11: "HIDDEN_ACT", 12: "ROPE_THETA",
    13: "WEIGHT_FLOAT_TYPE", 14: "ROPE_SCALING_FACTOR",
    15: "ROPE_SCALING_LOW_FREQ_FACTOR", 16: "ROPE_SCALING_HIGH_FREQ_FACTORY",
    17: "ROPE_SCALING_ORIG_MAX_SEQ_LEN", 18: "ROPE_TYPE", 19: "HEAD_DIM",
    20: "NORM_EPSILON", 21: "MOE_HIDDEN_DIM",
}


def get_bytes(float_type, n):
    """Byte width of an n-element tensor, mirroring getBytes() and writer.py.

    Q40 is 18 B per 32 elements (fp16 scale + 16 packed nibble bytes) and Q80 is
    34 B (fp16 scale + 32 signed bytes); using 20 B for Q40 is the mistake that
    makes a layout check drift by megabytes at this scale.
    """
    if float_type == 0:      # F_32
        return n * 4
    if float_type == 1:      # F_16
        return n * 2
    if float_type == 2:      # F_Q40
        return (n // 32) * 18
    if float_type == 3:      # F_Q80
        return (n // 32) * 34
    raise SystemExit("unsupported weight float type {0}".format(float_type))


def parse_ratios(ratios, n_layers):
    """Stage -> (startLayer, endLayer) from '1@10*1@10*...'."""
    stages = []
    for part in ratios.split("*"):
        part = part.strip()
        if not part:
            continue
        if "@" in part:
            _nodes, layers = part.split("@", 1)
            stages.append(int(layers))
        else:
            raise SystemExit("ratio segment {0!r} has no @<layers>".format(part))
    if sum(stages) != n_layers:
        raise SystemExit("ratios cover {0} layers, model has {1}".format(
            sum(stages), n_layers))
    out, cursor = [], 0
    for count in stages:
        out.append((cursor, cursor + count))
        cursor += count
    return out


def layer_bytes(kv, weight_type):
    """Bytes of one transformer block, in converter write order.

    Order (convert-hf.py __preparePlan): q, k, v, o, gate, down, up, then for
    Qwen3 the q/k norms, then input/post layernorms as F32. The two norms are
    *not* extra: the q/k norms already cover them.
    """
    dim = kv["DIM"]
    head_dim = kv.get("HEAD_DIM", 0)
    q_dim = head_dim * kv.get("N_HEADS", 0)
    kv_dim = head_dim * kv.get("N_KV_HEADS", 0)
    ff_dim = kv.get("MOE_HIDDEN_DIM") or kv["HIDDEN_DIM"]
    n_experts = kv.get("N_EXPERTS", 0)

    total = 0
    total += get_bytes(weight_type, dim * q_dim)          # q
    total += get_bytes(weight_type, dim * kv_dim)         # k
    total += get_bytes(weight_type, dim * kv_dim)         # v
    total += get_bytes(weight_type, q_dim * dim)          # o
    if n_experts:
        total += get_bytes(0, n_experts * dim)            # moe gate (F32)
        for _ in range(n_experts):
            total += get_bytes(weight_type, dim * ff_dim)  # gate_proj
            total += get_bytes(weight_type, ff_dim * dim)  # down_proj
            total += get_bytes(weight_type, dim * ff_dim)  # up_proj
    else:
        total += get_bytes(weight_type, dim * ff_dim)      # gate_proj
        total += get_bytes(weight_type, ff_dim * dim)      # down_proj
        total += get_bytes(weight_type, dim * ff_dim)      # up_proj
    if kv.get("ARCH_TYPE", 0) in (0xABCD01, 0xABCD02):
        total += get_bytes(0, head_dim) * 2                # q_norm, k_norm
    total += get_bytes(0, dim) * 2                         # input/post layernorm
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--stage", type=int, required=True,
                    help="stage index whose layer ranges should be materialized")
    ap.add_argument("--ratios", required=True)
    ap.add_argument("--redundant", default="",
                    help="extra layer indices this stage also provisions, e.g. 8,9")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    header_size, raw_kv = read_header(args.src)
    kv = {KEY_NAME.get(k, str(k)): v for k, v in raw_kv.items()}
    n_layers = kv["N_LAYERS"]
    weight_type = kv["WEIGHT_FLOAT_TYPE"]
    stages = parse_ratios(args.ratios, n_layers)
    if args.stage >= len(stages):
        raise SystemExit("stage {0} outside {1} stages".format(args.stage, len(stages)))

    start, end = stages[args.stage]
    extra = [int(x) for x in args.redundant.split(",") if x.strip()]

    dim = kv["DIM"]
    vocab = kv["VOCAB_SIZE"]
    embedding_bytes = get_bytes(0, vocab * dim)     # stored F32 on disk
    per_layer = layer_bytes(kv, weight_type)
    final_bytes = get_bytes(0, dim) + get_bytes(weight_type, dim * vocab)

    # The file is laid out: header | embedding | layers... | final block.
    layer_base = header_size + embedding_bytes
    wanted = []                                  # (offset, size, label)
    wanted.append((0, header_size, "header"))
    if start == 0:
        wanted.append((header_size, embedding_bytes, "embedding"))
    for layer in sorted(set(list(range(start, end)) + extra)):
        if layer < 0 or layer >= n_layers:
            continue
        wanted.append((layer_base + layer * per_layer, per_layer,
                       "layer{0}".format(layer)))
    if end == n_layers:
        wanted.append((layer_base + n_layers * per_layer, final_bytes, "final"))

    src_size = os.path.getsize(args.src)
    needed = sum(w[1] for w in wanted)
    if os.path.exists(args.dst):
        os.remove(args.dst)

    # A sparse file of the full size, then only the wanted ranges copied in.
    with open(args.dst, "wb") as out:
        out.truncate(src_size)
    copied = 0
    with open(args.src, "rb") as src, open(args.dst, "r+b") as out:
        for offset, size, label in wanted:
            src.seek(offset)
            out.seek(offset)
            remaining = size
            while remaining > 0:
                chunk = src.read(min(8 * 1024 * 1024, remaining))
                if not chunk:
                    raise SystemExit("short read at {0} ({1})".format(offset, label))
                out.write(chunk)
                remaining -= len(chunk)
                copied += len(chunk)
        out.truncate(src_size)
    os.sync()

    info = {
        "src": args.src, "dst": args.dst, "stage": args.stage,
        "layer_range": [start, end], "n_layers": n_layers,
        "ratios": args.ratios, "per_layer_bytes": per_layer,
        "ranges": [{"label": w[2], "offset": w[0], "size": w[1]} for w in wanted],
        "logical_size_bytes": src_size, "needed_bytes": needed,
        "written_bytes": copied,
    }
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print("stage {0} layers [{1},{2}) of {3}: {4} ranges, {5:.2f} GiB needed "
              "of {6:.2f} GiB logical".format(
                  args.stage, start, end, n_layers, len(wanted),
                  needed / (1024.0 ** 3), src_size / (1024.0 ** 3)))
        for w in wanted:
            print("  {0:<10} offset={1:<14} size={2:>12}".format(w[2], w[0], w[1]))


if __name__ == "__main__":
    main()
