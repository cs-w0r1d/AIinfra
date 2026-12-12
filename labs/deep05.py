"""Week 5. Scalar mixed precision and a small, inspectable GPTQ-style solver.

Python 3.11+ standard library. Fixed 4-bit narrow grid, no hardware timing.
"""
import argparse
from itertools import product
import math
from statistics import fmean


# Fraction bits, minimum normal exponent, maximum normal exponent.
FORMATS = {"fp16": (10, -14, 15), "bf16": (7, -126, 127), "fp32": (23, -126, 127)}


def cast(value, dtype):
    """Round a finite scalar to nearest, ties to even. Preserve subnormals."""
    fraction, low, high = FORMATS[dtype]
    if not math.isfinite(value):
        raise ValueError("finite values required")
    if value == 0:
        return value
    exponent = max(math.frexp(value)[1] - 1, low)
    if exponent > high:
        raise OverflowError(dtype)
    step = math.ldexp(1., exponent - fraction)
    rounded = round(value / step) * step
    if abs(rounded) >= 2 ** (high + 1):
        raise OverflowError(dtype)
    return rounded


def accumulate(count, increment, source, accumulator):
    """Store the addend once. Round after every scalar addition."""
    value = cast(increment, source)
    total = 0.
    for i in range(count):
        previous = total
        total = cast(previous + value, accumulator)
        if total == previous:
            # Every subsequent step has the same two operands.
            return total, i + 1
    return total, None


def sample_rows(rho, first_scale=1.):
    """Four centered rows, covariance [[a²,a*rho],[a*rho,1]]."""
    s = math.sqrt(1 - rho*rho)
    return [(first_scale*u, rho*u+s*v) for u, v in product((-1., 1.), repeat=2)]


def gram(rows, damping):
    """Return X^T X / n + damping I, with one calibration sample per row."""
    if not rows or not rows[0] or not math.isfinite(damping) or damping < 0:
        raise ValueError("nonempty calibration data and nonnegative damping required")
    cols = list(zip(*rows, strict=True))
    return [[fmean(x*y for x, y in zip(a, b, strict=True)) + damping*(i == j)
             for j, b in enumerate(cols)] for i, a in enumerate(cols)]


def inverse_spd(g):
    """Tiny dense reference. Form G = L L^T and return L^(-T) L^(-1)."""
    n = len(g)
    lower = [[0.]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            value = g[i][j] - math.fsum(lower[i][k]*lower[j][k] for k in range(j))
            if i == j:
                if value <= 0:
                    raise ValueError("singular Gram matrix, increase --damping")
                lower[i][j] = math.sqrt(value)
            else:
                lower[i][j] = value / lower[j][j]
    # Solve L Z = I, one column at a time.
    z = [[0.]*n for _ in range(n)]
    for j in range(n):
        for i in range(j, n):
            z[i][j] = ((i == j) - math.fsum(lower[i][k]*z[k][j] for k in range(j, i))) / lower[i][i]
    return [[math.fsum(row[i]*row[j] for row in z) for j in range(n)] for i in range(n)]


def project(w):
    """INT4 on [-7, 7], with fixed unit scale for every method."""
    return max(-7, min(7, round(w)))


def mse(w, q, rows):
    error = [b-a for a, b in zip(w, q, strict=True)]
    return fmean(math.fsum(x*d for x, d in zip(row, error, strict=True))**2 for row in rows)


def objective(w, q, rows, damping):
    return mse(w, q, rows) + damping * math.fsum((a-b)**2 for a, b in zip(w, q, strict=True))


def compensate(weights, rows, damping):
    """Quantize left-to-right. Each step re-optimizes the continuous suffix."""
    inv = inverse_spd(gram(rows, damping))
    if len(weights) != len(inv):
        raise ValueError("weight and feature dimensions must match")
    current = list(weights)
    trace = []
    for i in range(len(current)):
        before = current[i]
        q = project(before)
        delta = q - before
        pivot = inv[0][0]
        current[i] = q
        for j in range(1, len(inv)):
            current[i+j] += delta * inv[j][0] / pivot
        trace.append((before, q, tuple(current), delta**2/pivot))
        # The inverse of the trailing principal submatrix is not inv[1:,1:].
        inv = [[inv[j][k] - inv[j][0]*inv[0][k]/pivot
                for k in range(1, len(inv))] for j in range(1, len(inv))]
    return tuple(current), trace


def exhaustive(weights, rows, damping):
    """Compare with the exact discrete optimum for a two-column toy problem."""
    if len(weights) != 2:
        raise ValueError("enumeration is limited to two weights")
    return min(product(range(-7, 8), repeat=2), key=lambda q: objective(weights, q, rows, damping))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--increment", type=float, default=.01)
    p.add_argument("--rho", type=float, default=.95, help="correlation of the two calibration features")
    p.add_argument("--damping", type=float, default=.01, help="absolute diagonal shift")
    args = p.parse_args()
    if not 1 <= args.count <= 1_000_000 or not 0 < args.increment <= 65504:
        p.error("choose count in [1, 1000000] and increment in (0, 65504]")
    if not -1 <= args.rho <= 1 or not 0 <= args.damping <= 1e6:
        p.error("choose rho in [-1, 1] and damping in [0, 1e6]")
    print(f"Reference count * increment: {args.count * args.increment:.10g}")
    print("input  sum        stored input       final sum    first stall")
    for source, acc in (("fp32", "fp32"), ("fp16", "fp16"), ("fp16", "fp32"),
                        ("bf16", "bf16"), ("bf16", "fp32")):
        try:
            value, stall = accumulate(args.count, args.increment, source, acc)
        except OverflowError:
            print(f"{source}  {acc}  overflow")
            continue
        print(f"{source}  {acc} {cast(args.increment, source):17.11g} {value:15.11g} {stall or '-':>10}")
    for weights, scale in (((.49, .49), 1.), ((.4, 0.), 1.5)):
        rows = sample_rows(args.rho, scale)
        shifted = sample_rows(-args.rho, scale)
        print(f"\nw={weights} first_scale={scale} rho={args.rho} damping={args.damping}")
        try:
            q, trace = compensate(weights, rows, args.damping)
        except ValueError as e:
            p.error(str(e))
        for i, (old, code, state, cost) in enumerate(trace):
            print(f"  fix {i}: {old:.6f} -> {code}  state={tuple(round(t, 6) for t in state)}  delta_J={cost:.8f}")
        if not math.isclose(math.fsum(t[-1] for t in trace), objective(weights, q, rows, args.damping),
                            rel_tol=1e-9, abs_tol=1e-10):
            raise ArithmeticError("unstable inverse update, increase --damping")
        print("method       codes       calib_MSE   shifted_MSE   calib_J")
        for name, codes in (("nearest", tuple(map(project, weights))), ("compensated", q),
                            ("exact", exhaustive(weights, rows, args.damping))):
            print(f"{name:12} {str(codes):10} {mse(weights, codes, rows):10.6f}"
                  f" {mse(weights, codes, shifted):12.6f} {objective(weights, codes, rows, args.damping):10.6f}")


if __name__ == "__main__":
    main()
