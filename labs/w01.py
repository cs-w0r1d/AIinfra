"""Week 1. Model BF16 GEMM and verify single-head attention using Python floats.

The GPU numbers are analytical lower bounds on runtime, not measurements.
Run from the repository root with python3 labs/w01.py --help.
"""

import argparse
import math
import random


def gemm_model(m, k, n, tflops, tbps):
    """BF16 A @ B -> C, no C read, one ideal pass through each matrix."""
    ops = 2 * m * k * n
    traffic = 2 * (m * k + k * n + m * n)
    compute_us = ops / (tflops * 1e6)
    memory_us = traffic / (tbps * 1e6)
    return ops / traffic, compute_us, memory_us


def score(q, k):
    return math.fsum(x * y for x, y in zip(q, k, strict=True)) / math.sqrt(len(q))


def reference(q, keys, values):
    """Stable softmax of one row followed by weighted sum over V."""
    logits = [score(q, k) for k in keys]
    peak = max(logits)
    weights = [math.exp(x - peak) for x in logits]
    total = math.fsum(weights)
    probs = [x / total for x in weights]
    return [math.fsum(p * x for p, x in zip(probs, column, strict=True))
            for column in zip(*values, strict=True)]


def online(q, keys, values, tile, end):
    """Use positions in [0, end). Callers guarantee end >= 1."""
    m, denom = -math.inf, 0.0
    acc = [0.0] * len(values[0])
    for start in range(0, end, tile):
        stop = min(start + tile, end)
        logits = [score(q, keys[i]) for i in range(start, stop)]
        new_m = max(m, max(logits))
        alpha = math.exp(m - new_m)
        denom *= alpha
        acc = [x * alpha for x in acc]
        for i, logit in enumerate(logits, start):
            weight = math.exp(logit - new_m)
            denom += weight
            for j, value in enumerate(values[i]):
                acc[j] += weight * value
        m = new_m
    return [x / denom for x in acc]


def compare(length, dim, tile, causal, seed):
    rng = random.Random(seed)
    queries, keys, values = [
        [[rng.uniform(-2, 2) for _ in range(dim)] for _ in range(length)]
        for _ in range(3)
    ]
    worst = 0.0
    for i, q in enumerate(queries):
        end = i + 1 if causal else length
        target = reference(q, keys[:end], values[:end])
        actual = online(q, keys, values, tile, end)
        for a, b in zip(target, actual, strict=True):
            if not math.isclose(a, b, abs_tol=1e-11, rel_tol=1e-11):
                raise AssertionError(f"row {i}: expected {a}, got {b}")
            worst = max(worst, abs(a - b))
    return worst


def self_check():
    # e^(1000 + ln 3) would overflow without subtracting the row maximum.
    q, keys, values = [1.0], [[1000.0], [1000.0 + math.log(3)]], [[2.0], [6.0]]
    for tile in (1, 2, 7):
        result = online(q, keys, values, tile, 2)
        if not math.isclose(result[0], 5.0, abs_tol=1e-12):
            raise AssertionError(f"wrong answer for a rising maximum: {result}")
        if online(q, keys, values, tile, 1) != [2.0]:
            raise AssertionError("future token leaked into the first row")
    for causal in (False, True):
        compare(7, 3, 4, causal, 1)
    # 1x1 @ 1x1 -> 1x1, 2 operations and 6 bytes.
    if gemm_model(1, 1, 1, 1, 1) != (1 / 3, 2e-6, 6e-6):
        raise AssertionError("check BF16 traffic or unit conversion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=1, help="GEMM rows, K=N=4096")
    parser.add_argument("--tflops", type=float, default=300, help="dense BF16 peak TFLOP/s")
    parser.add_argument("--tbps", type=float, default=2, help="HBM bandwidth in TB/s")
    parser.add_argument("--length", type=int, default=37, help="attention sequence length")
    parser.add_argument("--dim", type=int, default=16, help="attention head dimension")
    parser.add_argument("--tile", type=int, default=8, help="keys per tile")
    parser.add_argument("--causal", action="store_true", help="exclude future positions")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.m, args.length, args.dim, args.tile) < 1:
        parser.error("m, length, dim and tile must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (args.tflops, args.tbps)):
        parser.error("peak compute and bandwidth must be positive finite numbers")
    self_check()
    intensity, comp, mem = gemm_model(args.m, 4096, 4096, args.tflops, args.tbps)
    print(f"GEMM model: M={args.m}  intensity={intensity:.3f} FLOP/B  "
          f"ridge={args.tflops / args.tbps:.3f} FLOP/B")
    print(f"compute={comp:.3f} us  memory={mem:.3f} us  "
          f"lower_bound={max(comp, mem):.3f} us")
    error = compare(args.length, args.dim, args.tile, args.causal, args.seed)
    print(f"CPU attention: causal={args.causal}  rows={args.length}  "
          f"peak_logits_per_row={min(args.tile, args.length)}  max_abs_error={error:.3g}")
    print("PASS")


if __name__ == "__main__":
    main()
