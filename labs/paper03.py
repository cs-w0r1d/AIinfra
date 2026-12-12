"""Small exact GPU time-sharing oracle. Standard library, no GPU or LP solver."""
from __future__ import annotations

import argparse
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations
import json
from math import comb, lcm
from pathlib import Path

# Gavel (OSDI 2020), section 4.1. Rows = jobs, columns = V100, K80.
T = ((40, 10), (12, 4), (100, 50))
# Each round assigns the V100 and K80 to distinct single-GPU jobs.
PAIRS = tuple(permutations(range(3), 2))
BOUND = Fraction(12, 11)


def table3():
    # Gavel Table 3, units = tenths of an hour. Keep printed precision.
    cases = [("steady_state_mean_JCT_25", "LAS", 51, 34, 54, 37),
             ("static_makespan_100", "Gandiva", 213, 177, 221, 176)]
    return [dict(objective=metric, baseline=base, baseline_real_h=b / 10,
                 gavel_real_h=g / 10, baseline_sim_h=bs / 10, gavel_sim_h=gs / 10,
                 speedup=b / g, reduction_pct=100 * (b - g) / b,
                 gavel_abs_gap_h=abs(g - gs) / 10,
                 gavel_gap_over_physical_pct=100 * abs(g - gs) / g)
            for metric, base, b, g, bs, gs in cases]


def counts(plan):
    assigned = [[0, 0] for _ in range(3)]
    for p in plan:
        v, k = PAIRS[p]
        assigned[v][0] += 1
        assigned[k][1] += 1
    if any(x + y > len(plan) for x, y in assigned):
        raise AssertionError("a job ran on both devices simultaneously")
    return assigned


def ratios(matrix, assigned, rounds):
    # Equal baseline for each job = one third of a V100 + one third of a K80.
    return tuple(Fraction(3 * (v * x + k * y), rounds * (v + k))
                 for (v, k), (x, y) in zip(matrix, assigned))


@lru_cache(maxsize=None)
def exact(matrix, rounds):
    """Maximize minimum normalized progress, then sum; order does not matter."""
    if not 1 <= rounds <= 16:
        raise ValueError("exhaustive search supports 1..16 rounds")
    if len(matrix) != 3 or any(len(r) != 2 or min(r) <= 0 for r in matrix):
        raise ValueError("expected three positive two-column rows")
    # Common denominator removes floating point tie errors in the inner loop.
    denom = lcm(*(v + k for v, k in matrix))
    increments = []
    for vjob, kjob in PAIRS:
        delta = [0, 0, 0]
        for j, col in ((vjob, 0), (kjob, 1)):
            delta[j] = 3 * matrix[j][col] * (denom // sum(matrix[j]))
        increments.append(delta)
    best_key = (-1, -1)
    examined = 0
    for plan in combinations_with_replacement(range(len(PAIRS)), rounds):
        earned = [0, 0, 0]
        for p in plan:
            a, b, c = increments[p]
            earned[0] += a
            earned[1] += b
            earned[2] += c
        key = min(earned), sum(earned)
        if key > best_key:
            best_plan, best_key = plan, key
        examined += 1
    assigned = counts(best_plan)
    scores = ratios(matrix, assigned, rounds)
    if (examined != comb(rounds + 5, 5) or
            min(scores) != Fraction(best_key[0], rounds * denom)):
        raise AssertionError("search and independent score disagree")
    return dict(rounds=rounds, examined=examined, schedule_V_K=[PAIRS[p] for p in best_plan],
                counts_V_K=assigned, normalized=[str(s) for s in scores],
                minimum=str(min(scores)), minimum_float=float(min(scores)))


def partition_audit():
    """Two copies of each job. Each partition gets one V100 and one K80."""
    types = (0, 0, 1, 1, 2, 2)
    trials = []
    # Job 0 in group A removes partition duplicates from swapping A with B.
    for pair in combinations(range(1, 6), 2):
        group_a = (0, *pair)
        group_b = tuple(i for i in range(6) if i not in group_a)
        groups = ["".join(str(types[i]) for i in g) for g in (group_a, group_b)]
        scores = [Fraction(exact(tuple(T[types[i]] for i in g), 11)["minimum"])
                  for g in (group_a, group_b)]
        trials.append(dict(group_a=group_a, group_b=group_b, types=groups,
                           local_minima=[str(s) for s in scores], global_min=str(min(scores))))
    values = [Fraction(row["global_min"]) for row in trials]
    return dict(balanced_target=str(BOUND), partitions=trials,
                at_target=sum(s == BOUND for s in values),
                worst=str(min(values)), mean=str(sum(values) / len(values)),
                worst_loss_pct=float(100 * (1 - min(values) / BOUND)))


def experiment():
    sweep = [exact(T, r) for r in range(1, 13)]
    rounded = ratios(T, [[45, 0], [45, 9], [9, 91]], 100)
    # Counterfactual: job 2 is now four times faster on V100 than profiled.
    changed = (T[0], T[1], (400, 50))
    stale = ratios(changed, sweep[10]["counts_V_K"], 11)
    return dict(gavel_table3=table3(), example_T=T, bound=str(BOUND),
                printed_matrix_ratios=[str(x) for x in rounded], rounds=sweep,
                partitions=partition_audit(),
                drift=dict(new_T=changed, stale_ratios=[str(x) for x in stale],
                           recalibrated=exact(changed, 11)))


def self_test(result):
    rows = result["rounds"]
    assert rows[0]["minimum"] == "0"
    assert rows[10]["counts_V_K"] == [[5, 0], [5, 1], [1, 10]]
    assert all(Fraction(row["minimum"]) <= BOUND for row in rows)
    assert [r["rounds"] for r in rows if Fraction(r["minimum"]) == BOUND] == [11]
    # Equal performance on the two devices leaves no gain over equal sharing.
    assert exact(((2, 2), (7, 7), (9, 9)), 3)["minimum"] == "1"
    assert len(result["partitions"]["partitions"]) == 10
    assert min(map(Fraction, result["drift"]["stale_ratios"])) == Fraction(6, 11)
    assert Fraction(result["drift"]["recalibrated"]["minimum"]) > Fraction(6, 11)
    try:
        exact(T, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero-round plan accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("remove -O to enable self-tests")
    result = experiment()
    self_test(result)
    for row in result["gavel_table3"]:
        print(f"Table 3 {row['objective']}: {row['speedup']:.4f}x, time -{row['reduction_pct']:.2f}%")
    print("rounds  plans  minimum  V100/K80 counts per job")
    for r in result["rounds"]:
        print(f"{r['rounds']:6} {r['examined']:6} {r['minimum']:>8}  {r['counts_V_K']}")
    p, d = result["partitions"], result["drift"]
    print(f"split: {p['at_target']}/10 match target, worst={p['worst']}, mean={p['mean']}")
    print(f"drift: stale={d['stale_ratios']}, recalibrated minimum={d['recalibrated']['minimum']}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
