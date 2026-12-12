"""Check tiled attention gradients against an independent FP64 finite difference.

Run python3 labs/deep01.py --sweep. Pure Python, no accelerator or model required.
Coordinates are zero-based. Row i can read exactly keys j in [0, ends[i]).
"""

import argparse
import math
import random


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def zeros_like(matrix):
    return [[0.0] * len(row) for row in matrix]


def example(seed=42, dense=False):
    rng = random.Random(seed)

    def draw(rows, cols):
        return [[rng.uniform(-1, 1) for _ in range(cols)] for _ in range(rows)]

    # Q covers the final five positions of a seven-token sequence.
    # The first query is deliberately disabled to test the empty-row convention.
    ends = [7] * 5 if dense else [0, 4, 5, 6, 7]
    return draw(5, 3), draw(7, 3), draw(7, 2), draw(5, 2), ends


def forward(q, k, v, ends, tile):
    """Stream one query over K/V tiles. Only O and natural-log LSE survive."""
    if tile < 1 or not q or not k or len(k) != len(v) or len(q) != len(ends):
        raise ValueError("invalid tile or row count")
    if any(not 0 <= n <= len(k) for n in ends):
        raise ValueError("visible prefix must fit K/V")
    d, width = len(q[0]), len(v[0])
    if (not d or not width or any(len(row) != d for row in q + k)
            or any(len(row) != width for row in v)):
        raise ValueError("inconsistent head dimensions")

    scale = 1 / math.sqrt(d)
    out, lse = [], []
    for query, end in zip(q, ends, strict=True):
        peak, denom = -math.inf, 0.0
        acc = [0.0] * width
        for start in range(0, end, tile):
            js = range(start, min(start + tile, end))
            scores = [dot(query, k[j]) * scale for j in js]
            new_peak = max(peak, max(scores))
            alpha = math.exp(peak - new_peak)
            weights = [math.exp(s - new_peak) for s in scores]
            denom = alpha * denom + math.fsum(weights)
            for r in range(width):
                acc[r] = alpha * acc[r] + math.fsum(
                    p * v[j][r] for j, p in zip(js, weights, strict=True))
            peak = new_peak
        out.append([x / denom for x in acc] if end else acc)
        lse.append(peak + math.log(denom) if end else -math.inf)
    return out, lse


def backward(q, k, v, go, ends, out, lse, tile, *, omit_delta=False):
    """Two serial sweeps simulate output ownership, not hardware performance."""
    if tile < 1 or not len(q) == len(go) == len(ends) == len(out) == len(lse):
        raise ValueError("invalid tile or saved row count")
    if any(not 0 <= n <= len(k) for n in ends):
        raise ValueError("visible prefix must fit K/V")
    scale = 1 / math.sqrt(len(q[0]))
    dq, dk, dv = map(zeros_like, (q, k, v))
    delta = [dot(o, g) for o, g in zip(out, go, strict=True)]
    if omit_delta:  # Deliberately incorrect negative control.
        delta = [0.0] * len(q)
    ds_sum = [0.0] * len(q)
    visits = 0

    def reconstruct(i, j):
        nonlocal visits
        visits += 1
        p = math.exp(dot(q[i], k[j]) * scale - lse[i])
        ds = p * (dot(go[i], v[j]) - delta[i])
        return p, ds

    # Each K/V block owns the gradients for its keys, across all queries.
    for j0 in range(0, len(k), tile):
        for i0 in range(0, len(q), tile):
            for i in range(i0, min(i0 + tile, len(q))):
                for j in range(j0, min(j0 + tile, ends[i])):
                    p, ds = reconstruct(i, j)
                    for r, g in enumerate(go[i]):
                        dv[j][r] += p * g
                    for r, x in enumerate(q[i]):
                        dk[j][r] += scale * ds * x

    # Each Q block owns dQ. Recompute P and dS instead of sharing them.
    for i0 in range(0, len(q), tile):
        for j0 in range(0, len(k), tile):
            for i in range(i0, min(i0 + tile, len(q))):
                for j in range(j0, min(j0 + tile, ends[i])):
                    _, ds = reconstruct(i, j)
                    ds_sum[i] += ds
                    for r, x in enumerate(k[j]):
                        dq[i][r] += scale * ds * x
    return (dq, dk, dv), ds_sum, visits


def reference(q, k, v, ends):
    """Independent row softmax, with no online update or saved row statistics."""
    result = []
    for i, query in enumerate(q):
        n = ends[i]
        if n == 0:
            result.append([0.0] * len(v[0]))
            continue
        scores = [dot(query, key) / math.sqrt(len(query)) for key in k[:n]]
        peak = max(scores)
        weights = [math.exp(s - peak) for s in scores]
        denom = math.fsum(weights)
        result.append([dot(weights, col) / denom for col in zip(*v[:n], strict=True)])
    return result


def finite_difference(q, k, v, go, ends, h):
    """Differentiate the scalar loss <reference(Q,K,V), go> one entry at a time."""
    def loss():
        return math.fsum(dot(o, g) for o, g in zip(reference(q, k, v, ends), go, strict=True))

    grads = []
    for matrix in (q, k, v):
        grad = zeros_like(matrix)
        for i, row in enumerate(matrix):
            for j, x in enumerate(row):
                try:
                    row[j] = x + h
                    plus = loss()
                    row[j] = x - h
                    minus = loss()
                finally:
                    row[j] = x
                grad[i][j] = (plus - minus) / (2 * h)
        grads.append(grad)
    return tuple(grads)


def max_error(a, b):
    errors = [abs(x - y) for u, v in zip(a, b, strict=True)
              for x, y in zip(u, v, strict=True)]
    if not all(map(math.isfinite, errors)):
        raise ArithmeticError("non-finite comparison")
    return max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", type=int, default=3, help="query and key tile size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dense", action="store_true", help="let every query see all keys")
    parser.add_argument("--sweep", action="store_true", help="also vary the perturbation size")
    args = parser.parse_args()
    if args.tile < 1:
        parser.error("--tile must be positive")

    q, k, v, go, ends = example(args.seed, args.dense)
    out, lse = forward(q, k, v, ends, args.tile)
    inputs = q, k, v, go, ends, out, lse, args.tile
    grads, residuals, visits = backward(*inputs)
    out_error = max_error(out, reference(q, k, v, ends))
    row_error = max(map(abs, residuals))
    print(f"tile={args.tile} ends={ends} visible={sum(ends)} reconstructed={visits}")
    print(f"max_abs_output={out_error:.3e} max_abs_row_sum_dS={row_error:.3e}")
    print("h          max_abs_dQ   max_abs_dK   max_abs_dV")
    for h in ([1e-1, 1e-3, 1e-5, 1e-7, 1e-10] if args.sweep else [1e-5]):
        numeric = finite_difference(q, k, v, go, ends, h)
        errors = [max_error(a, b) for a, b in zip(grads, numeric, strict=True)]
        print(f"{h:.0e}      " + "    ".join(f"{e:.3e}" for e in errors))
        if h == 1e-5 and max(errors) > 1e-8:
            raise AssertionError("gradient check failed")
    _, bad, _ = backward(*inputs, omit_delta=True)
    print(f"omit_D max_abs_row_sum_dS={max(map(abs, bad)):.3e}")
    if out_error > 1e-12 or row_error > 1e-12 or visits != 2 * sum(ends):
        raise AssertionError("check the forward recurrence, masking and gradients")
    print("PASS")


if __name__ == "__main__":
    main()
