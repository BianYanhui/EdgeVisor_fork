#!/usr/bin/env python3
"""Exact re-implementation of EdgeVisor's Tokenizer (tokenizer.cpp).

The eval prompt has to hit an exact token count, and the only authority on that
is the engine's own tokenizer. This parses the .t file (magic 0x567123 old /
0x567124 new), then runs the same two-phase encode the C++ does:

1. greedy scan: prepend BOS if configured, match special tokens by prefix at the
   cursor, then accumulate bytes in a buffer and emit the first prefix that
   exists in the regular vocab;
2. BPE merge: repeatedly merge the adjacent pair whose concatenation has the
   highest vocab score (ties keep the leftmost pair, matching the C++
   ``vocabScores[id] > best_score`` comparison), until no pair merges.

The merge uses a max-heap with lazy invalidation; the C++ rescans every pair
each round, which produces the same order of merges.
"""

import heapq
import struct
import sys

MAGIC_OLD = 0x567123
MAGIC_NEW = 0x567124

TOK_VERSION = 0
TOK_VOCAB_SIZE = 1
MAX_TOKEN_LENGTH = 2
BOS_ID = 3
EOS_ID = 4
PAD_ID = 5
CHAT_EOS_ID = 6
CHAT_TEMPLATE = 7
CHAT_STOP = 8
N_EOS_TOKENS = 9
ADD_BOS = 10


class Tokenizer:
    def __init__(self, path):
        self.vocab = []
        self.scores = []
        self.bos_id = -1
        self.eos_ids = []
        self.add_bos = False
        self.chat_template = None
        self.max_token_length = 0
        self.vocab_size = 0
        self._load(path)
        self.regular_size = self.bos_id if self.bos_id >= 0 else self.vocab_size
        self._regular = {}
        for i in range(self.regular_size):
            self._regular.setdefault(self.vocab[i], i)
        # specialVocab is scanned in id order by findSpecialTokenStartWith
        self._special = [(self.vocab[i], i) for i in range(self.regular_size, self.vocab_size)]

    def _load(self, path):
        with open(path, "rb") as fh:
            buf = fh.read()
        pos = 0
        magic, = struct.unpack_from("<i", buf, pos)
        pos += 4
        if magic == MAGIC_OLD:
            vocab_size, max_token_length, bos, eos, pad = struct.unpack_from("<IIiii", buf, pos)
            pos += struct.calcsize("<IIiii")
            self.vocab_size = vocab_size
            self.max_token_length = max_token_length
            self.bos_id = bos
            self.eos_ids = [eos]
        elif magic == MAGIC_NEW:
            header_size, = struct.unpack_from("<i", buf, pos)
            pos += 4
            n_kv = (header_size - 2 * 4) // 4
            vals = struct.unpack_from("<%di" % n_kv, buf, pos)
            pos += n_kv * 4
            chat_template_length = -1
            n_eos = 0
            for i in range(0, n_kv, 2):
                key, value = vals[i], vals[i + 1]
                if key == TOK_VERSION:
                    if value != 1:
                        raise RuntimeError("tokenizer version != 1")
                elif key == TOK_VOCAB_SIZE:
                    self.vocab_size = value
                elif key == MAX_TOKEN_LENGTH:
                    self.max_token_length = value
                elif key == BOS_ID:
                    self.bos_id = value
                elif key in (EOS_ID, CHAT_EOS_ID):
                    self.eos_ids.append(value)
                elif key == CHAT_TEMPLATE:
                    chat_template_length = value
                elif key == CHAT_STOP:
                    pos += value
                elif key == PAD_ID:
                    pass
                elif key == N_EOS_TOKENS:
                    n_eos = value
                elif key == ADD_BOS:
                    self.add_bos = value == 1
                else:
                    raise RuntimeError("bad tokenizer header key %d" % key)
            if chat_template_length > 0:
                self.chat_template = buf[pos:pos + chat_template_length].decode("utf-8", "replace")
                pos += chat_template_length
            for _ in range(n_eos):
                v, = struct.unpack_from("<i", buf, pos)
                pos += 4
                self.eos_ids.append(v)
        else:
            raise RuntimeError("bad tokenizer magic 0x%x" % magic)

        for _ in range(self.vocab_size):
            score, = struct.unpack_from("<f", buf, pos)
            pos += 4
            length, = struct.unpack_from("<i", buf, pos)
            pos += 4
            self.vocab.append(buf[pos:pos + length].decode("latin-1"))
            self.scores.append(score)
            pos += length

    # ---- encode -----------------------------------------------------------
    def encode(self, text, add_special_tokens=True):
        tokens = []
        if self.add_bos and self.bos_id >= 0:
            tokens.append(self.bos_id)
        buf = ""
        i = 0
        n = len(text)
        while i < n:
            if add_special_tokens:
                hit = self._match_special(text, i)
                if hit is not None:
                    tokens.append(hit)
                    i += len(self.vocab[hit])
                    continue
            buf += text[i]
            i += 1
            tid = self._regular.get(buf)
            if tid is not None:
                tokens.append(tid)
                buf = ""
        return self._merge(tokens)

    def _match_special(self, text, i):
        for piece, tid in self._special:
            if piece and text.startswith(piece, i):
                return tid
        return None

    def _merge(self, tokens):
        n = len(tokens)
        if n < 2:
            return tokens
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        nxt[-1] = -1
        alive = [True] * n
        cur = list(tokens)
        heap = []
        vocab, scores, reg = self.vocab, self.scores, self._regular

        def push(i):
            if i < 0:
                return
            j = nxt[i]
            if j < 0:
                return
            tid = reg.get(vocab[cur[i]] + vocab[cur[j]])
            if tid is not None:
                heapq.heappush(heap, (-scores[tid], i, j, cur[i], cur[j], tid))

        for i in range(n - 1):
            push(i)

        while heap:
            negscore, i, j, ti, tj, tid = heapq.heappop(heap)
            if not alive[i] or not alive[j] or cur[i] != ti or cur[j] != tj or nxt[i] != j:
                continue
            cur[i] = tid
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] >= 0:
                prev[nxt[j]] = i
            push(prev[i])
            push(i)
        out = []
        i = 0
        while i >= 0 and i < n:
            out.append(cur[i])
            i = nxt[i]
        return out

    def decode_tokens(self, tokens):
        out = []
        for t in tokens:
            if t == self.bos_id or t in self.eos_ids:
                continue
            out.append(self.vocab[t])
        return "".join(out).replace("\u2581", " ")


if __name__ == "__main__":
    tok = Tokenizer(sys.argv[1])
    print("vocab=%d bos=%d eos=%s add_bos=%s max_len=%d regular=%d" % (
        tok.vocab_size, tok.bos_id, tok.eos_ids, tok.add_bos,
        tok.max_token_length, tok.regular_size))
    sample = sys.argv[2] if len(sys.argv) > 2 else "Hello world, this is a test."
    ids = tok.encode(sample)
    print("tokens:", ids)
    print("roundtrip:", repr(tok.decode_tokens(ids)))
