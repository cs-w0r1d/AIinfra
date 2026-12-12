"""Verify incremental GQA and RoPE against full causal recomputation, CPU only.

This is an untrained single-attention-layer decoder. The arithmetic uses Python
floats. BF16 counts describe a hypothetical layout, not Python object sizes.
"""
import argparse
import math
import random

HEADS, DIM, VOCAB = 4, 4, 13
PROMPT = (2, 5, 7)
TOL = 1e-10


def dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def rope(vector, position, base=10000):
    """Adjacent coordinate pairs, zero-based position and pair index."""
    if not vector or len(vector) % 2:
        raise ValueError("RoPE needs a nonempty even head dimension")
    result = []
    for j in range(0, len(vector), 2):
        angle = position / base ** (j / len(vector))
        c, s = math.cos(angle), math.sin(angle)
        x, y = vector[j:j + 2]
        result.extend((c*x - s*y, s*x + c*y))
    return result


def linear(matrix, x):
    return [dot(row, x) for row in matrix]


class Model:
    def __init__(self, kv_heads=2, seed=336):
        if kv_heads < 1 or HEADS % kv_heads:
            raise ValueError("KV heads must divide query heads")
        self.kv_heads = kv_heads
        rng = random.Random(seed)
        width = HEADS * DIM

        def matrix(rows, scale=.4):
            return [[rng.uniform(-scale, scale) for _ in range(width)] for _ in range(rows)]

        self.embedding = matrix(VOCAB, 1.)
        self.wq, self.wk, self.wv = matrix(width), matrix(kv_heads * DIM), matrix(kv_heads * DIM)
        self.wo, self.readout = matrix(width), matrix(VOCAB)

    def project(self, token, pos):
        x = self.embedding[token]

        def heads(matrix):
            y = linear(matrix, x)
            return [y[i:i + DIM] for i in range(0, len(y), DIM)]

        queries = [rope(q, pos) for q in heads(self.wq)]
        keys = [rope(k, pos) for k in heads(self.wk)]
        return queries, keys, heads(self.wv)

    def finish(self, token, heads):
        merged = linear(self.wo, [x for row in heads for x in row])
        residual = [x + y for x, y in zip(self.embedding[token], merged, strict=True)]
        return linear(self.readout, residual)

    def full(self, tokens):
        """Dense reference. Repeat KV heads explicitly and mask by prefix slicing."""
        projections = [self.project(token, i) for i, token in enumerate(tokens)]
        copies = HEADS // self.kv_heads
        keys = [[k for k in ks for _ in range(copies)] for _, ks, _ in projections]
        values = [[v for v in vs for _ in range(copies)] for _, _, vs in projections]
        logits = []
        for i, (queries, _, _) in enumerate(projections):
            heads = []
            for h, q in enumerate(queries):
                scores = [dot(q, row[h]) / math.sqrt(DIM) for row in keys[:i + 1]]
                peak = max(scores)
                weights = [math.exp(s - peak) for s in scores]
                denom = math.fsum(weights)
                probs = [w / denom for w in weights]
                heads.append([math.fsum(p * values[j][h][d] for j, p in enumerate(probs))
                              for d in range(DIM)])
            logits.append(self.finish(tokens[i], heads))
        return logits


def attend(query, group, pages, shift_v=False):
    """Merge independent page softmax summaries, without concatenating the history."""
    maximum, denominator, numerator = -math.inf, 0., [0.] * DIM
    for page in pages:
        scores = [dot(query, k[group]) / math.sqrt(DIM) for k, _ in page]
        peak = max(scores)
        weights = [math.exp(s - peak) for s in scores]
        local = [0.] * DIM
        for j, weight in enumerate(weights):
            # Fault: take V from the next valid slot, but leave K untouched.
            slot = (j + 1) % len(page) if shift_v else j
            value = page[slot][1][group]
            for d in range(DIM):
                local[d] += weight * value[d]
        new_max = max(maximum, peak)
        a, b = math.exp(maximum - new_max), math.exp(peak - new_max)
        denominator = a * denominator + b * math.fsum(weights)
        numerator = [a * x + b * y for x, y in zip(numerator, local, strict=True)]
        maximum = new_max
    return [v / denominator for v in numerator]


class Paged:
    """Single request, append-only. Physical page IDs follow 2,0,1,5,3,4,..."""
    def __init__(self, model, page_size, mode="clean"):
        if page_size < 1 or mode not in ("clean", "reverse", "reset", "modulo", "shift_v"):
            raise ValueError("invalid page size or mode")
        self.model, self.page_size, self.mode = model, page_size, mode
        self.table, self.storage = [], {}
        self.length = 0

    def append(self, token):
        page, offset = divmod(self.length, self.page_size)
        if offset == 0:
            physical = (page // 3) * 3 + (page + 2) % 3
            self.table.append(physical)
            self.storage[physical] = []
        pos = offset if self.mode == "reset" else self.length
        queries, keys, values = self.model.project(token, pos)
        self.storage[self.table[page]].append((keys, values))
        self.length += 1

        order = self.table[::-1] if self.mode == "reverse" else self.table
        pages = [self.storage[i] for i in order]
        groups = self.model.kv_heads
        heads = []
        for h, q in enumerate(queries):
            group = h % groups if self.mode == "modulo" else h // (HEADS // groups)
            heads.append(attend(q, group, pages, self.mode == "shift_v"))
        return self.model.finish(token, heads)


def argmax(row):
    return max(range(len(row)), key=row.__getitem__)


def run(kv_heads=2, page_size=3, steps=6, seed=336):
    """Use the reference trajectory for every candidate, even after a fault."""
    if steps < 1:
        raise ValueError("steps must be positive")
    model = Model(kv_heads, seed)
    tokens = list(PROMPT)
    reference = []
    for _ in range(steps):
        rows = model.full(tokens)
        reference.extend(rows if not reference else rows[-1:])
        tokens.append(argmax(rows[-1]))

    # The last sample has not been fed back to the decoder.
    n = len(tokens) - 1
    cases = {}
    for mode in ("clean", "reverse", "reset", "modulo", "shift_v"):
        cache = Paged(model, page_size, mode)
        errors, flips = [], 0
        for i, expected in enumerate(reference):
            actual = cache.append(tokens[i])
            diffs = [abs(a - b) for a, b in zip(expected, actual, strict=True)]
            if not all(map(math.isfinite, diffs)):
                raise ArithmeticError("nonfinite logit error")
            errors.append(max(diffs))
            if i >= len(PROMPT) - 1:
                flips += argmax(expected) != argmax(actual)
        first = next((i for i, e in enumerate(errors) if e > TOL), None)
        if mode in ("clean", "reverse") and first is not None:
            raise AssertionError(f"{mode}: first mismatch at {first}")
        cases[mode] = dict(first=first, max_error=max(errors), flips=flips, errors=errors)
        if mode == "clean":
            table = cache.table

    sizes = range(len(PROMPT), n + 1)
    slot_bytes = 2 * kv_heads * DIM * 2  # K and V in BF16
    return dict(outputs=tokens[len(PROMPT):], table=table, cases=cases,
                projected=(sum(sizes), n),
                pairs_per_head=(sum(t * (t + 1) // 2 for t in sizes), n * (n + 1) // 2),
                bf16_live=n * slot_bytes, bf16_allocated=len(table) * page_size * slot_bytes,
                last_flops=4 * HEADS * DIM * n,
                last_bytes=4 * HEADS * DIM + n * slot_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kv-heads", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--page-size", type=int, default=3)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=336)
    args = parser.parse_args()
    if args.page_size < 1 or not 1 <= args.steps <= 64:
        parser.error("page-size must be positive and steps in 1..64")
    r = run(args.kv_heads, args.page_size, args.steps, args.seed)
    print("greedy output IDs", r["outputs"], "page table", r["table"])
    print("full vs cached | projected positions", r["projected"],
          "causal pairs/head", r["pairs_per_head"])
    print("BF16 KV bytes | live", r["bf16_live"], "allocated", r["bf16_allocated"])
    print(f"last attention | {r['last_flops']} FLOP / {r['last_bytes']} B "
          f"= {r['last_flops']/r['last_bytes']:.3f} FLOP/B")
    print("mode       first_bad_position   max_abs_logit_error  greedy_flips")
    for mode, row in r["cases"].items():
        print(f"{mode:10} {str(row['first']):>18} {row['max_error']:21.6g} {row['flips']:13}")


if __name__ == "__main__":
    main()
