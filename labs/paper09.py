"""A controlled cache-pruning experiment using exact, synthetic attention distributions."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path

HEADS = ("local", "sink", "broad")
POLICIES = ("window", "initial_recent", "full")


def indices(n, policy):
    if policy == "full":
        return list(range(n))
    recent = list(range(n - 4, n))
    return recent if policy == "window" else [0] + recent


def attention(n, head, shift=False):
    # Mixture of a uniform background and a local, sink or distant signal.
    if shift and head == "sink":
        signal = [8]
    elif head == "local":
        signal = indices(n, "window")
    elif head == "sink":
        signal = [0]
    else:
        signal = indices(n, "full")
    return [F(1, 50*n) + (F(49, 50*len(signal)) if i in signal else 0) for i in range(n)]


def measure(n, head, policy, shift=False):
    p = attention(n, head, shift)
    assert sum(p) == 1
    keep = indices(n, policy)
    mass = sum(p[i] for i in keep)
    value = [-1 if i in (0, 8) else 1 for i in range(n)]
    dense = sum(w*v for w, v in zip(p, value))
    pruned = sum(p[i]*value[i] for i in keep) / mass
    delta = 1 - mass
    error = abs(dense - pruned)
    assert error <= 2 * delta
    return mass, error


def calibrate(tau):
    # Choose the smallest policy that retains the required probability on each calibration row.
    return {h: next(s for s in POLICIES
                    if all(measure(n, h, s)[0] >= tau for n in (24, 32, 40, 48))) for h in HEADS}


def run(tau):
    selected = calibrate(tau)
    rows = []
    for shift in (False, True):
        for policy in (*POLICIES, "adaptive"):
            modes = selected if policy == "adaptive" else dict.fromkeys(HEADS, policy)
            cases = [measure(n, h, modes[h], shift) for n in (64, 80, 96, 112, 128) for h in HEADS]
            last = [len(indices(128, modes[h])) for h in HEADS]
            rows.append({"shift": shift, "policy": policy, "kv_slots_128": last,
                         "min_mass": round(float(min(m for m, _ in cases)), 8),
                         "max_error": round(float(max(e for _, e in cases)), 8),
                         "mean_error": round(float(sum(e for _, e in cases) / len(cases)), 8)})
    return {"tau": float(tau), "selected": selected, "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tau", type=F, default=F(95, 100))
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    if not 0 < a.tau <= 1:
        p.error("tau must be in (0,1]")
    report = run(a.tau)
    print("choices:", report["selected"])
    print("drift, policy, slots@128, min retained, max error, mean error")
    for row in report["rows"]:
        print(*row.values())
    if a.json:
        with a.json.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
