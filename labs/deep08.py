"""Synthetic scaling curves, held-out budget, and lifetime inference costs.

N is measured in 10M parameters, D in 200M training tokens, Q in 600M
inference positions. Costs use 1.2e16 FLOP units. No hardware or API needed.
"""
import argparse
import math
from statistics import mean
from dataclasses import dataclass

# budget, center N, validation losses at half / nominal / double N
FIT = ((1, 1, (3.25, 3.20, 3.25)),
       (4, 2, (2.91, 2.85, 2.89)),
       (16, 4, (2.65, 2.60, 2.65)))
HOLDOUT = (64, 8, (2.51, 2.48, 2.75))
GRID = (2, 4, 8, 16)


def minimum(center, losses):
    """Interpolate only if the observations bracket a minimum."""
    left, mid, right = losses
    if not all(math.isfinite(z) for z in (center, *losses)) or center <= 0:
        raise ValueError('invalid profile')
    if not mid < min(left, right):
        raise ValueError('expand the sweep before inferring an optimum')
    curvature = (left + right - 2*mid)/2
    slope = (right-left)/2
    u = -slope / (2*curvature)
    return center*2**u, mid + slope*u + curvature*u*u


def log_fit(pairs):
    points = [(math.log2(x), math.log2(y)) for x, y in pairs]
    if len({x for x, _ in points}) < 2:
        raise ValueError("need at least two distinct budgets")
    mx = mean(x for x, _ in points)
    my = mean(y for _, y in points)
    a = sum((x-mx)*(y-my) for x, y in points)/sum((x-mx)**2 for x, y in points)
    return a, my - a*mx


def estimate(runs, target):
    a, b = log_fit((cost, minimum(center, losses)[0]) for cost, center, losses in runs)
    return a, b, (2**b)*target**a


@dataclass(frozen=True)
class Candidate:
    n: float
    d: float
    loss: float


def candidates(budget, q, grid=GRID):
    """Independent hypothetical loss model, not fitted to FIT or HOLDOUT."""
    if not math.isfinite(budget) or not math.isfinite(q) or budget <= 0 or q < 0:
        raise ValueError('positive budget and nonnegative finite serving demand required')
    plans = []
    for n in grid:
        if not math.isfinite(n) or n <= 0:
            raise ValueError('invalid model size')
        d = budget/n - q
        if d > 0:
            loss = 2 + .6/math.sqrt(n) + .6/math.sqrt(d)
            plans.append(Candidate(n, d, loss))
    return plans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--q', type=float, default=4, help='serving demand in 600M-position units')
    p.add_argument('--budget', type=float, default=64, help='lifetime budget in units of 1.2e16 FLOP')
    args = p.parse_args()
    try:
        plans = candidates(args.budget, args.q)
    except ValueError as exc:
        p.error(str(exc))
    print("A. Training-only scaling, synthetic profiles")
    for c, center, losses in FIT:
        n, loss = minimum(center, losses)
        print(f'c={c:2d} n*={n:.5f} d*={c/n:.5f} L*={loss:.5f}')
    c, center, losses = HOLDOUT
    a, b, n = estimate(FIT, c)
    ref, loss = minimum(center, losses)
    print(f'log2 n = {a:.5f} log2 c + {b:.5f}')
    print(f'holdout c={c} predicted n={n:.5f} d={c/n:.5f} '
          f'profile n*={ref:.5f} size_error={n/ref-1:+.2%}')
    print(f'grid best n={center} loss={losses[1]:.5f} interpolated L*={loss:.5f}')
    print("B. Independent analytic model, training + inference")
    for plan in plans:
        print(f'n={plan.n:2} d={plan.d:8.3f} train={plan.n*plan.d:7.2f} '
              f'serve={plan.n*args.q:7.2f} L={plan.loss:.6f}')
    if plans:
        print(f'best feasible grid n={min(plans, key=lambda item: item.loss).n}')
    else:
        print('No feasible grid point. Change demand, budget or candidate sizes.')


if __name__ == '__main__':
    main()
