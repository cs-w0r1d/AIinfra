"""Just Train Twice: table arithmetic and two-pass logistic regression on synthetic groups."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import mean

# Liu et al., ICML 2021, Table 1. Average and worst-group test accuracy, in %.
PAPER = {
    "Waterbirds": [(97.3, 72.6), (93.6, 86.0), (93.5, 91.4)],
    "CelebA": [(95.6, 47.2), (88.0, 81.1), (92.9, 88.9)],
    "MultiNLI": [(82.4, 67.9), (80.4, 72.3), (81.4, 77.7)],
    "CivilComments": [(92.6, 57.4), (91.1, 69.3), (88.9, 69.9)],
}


def recover(rows):
    erm, jtt, dro = rows
    return {"avg_delta_pp": round(jtt[0] - erm[0], 2),
            "worst_delta_pp": round(jtt[1] - erm[1], 2),
            "gap_recovered_pct": round(100 * (jtt[1] - erm[1]) / (dro[1] - erm[1]), 2)}


def make_rows(seed, aligned_pct, noise_pct):
    # Domain is observable for evaluation. The learner receives only x, z and the label.
    rng = random.Random(seed)
    counts = Counter()
    for y in (-1, 1):
        for i in range(1000):
            z = y if i < 10 * aligned_pct else -y
            x = y * rng.choice((1, 2, 3)) / 3
            if rng.random() < .13:
                x = -x
            label = -y if rng.random() < noise_pct / 100 else y
            counts[(x, z, label, y)] += 1
    return counts


def predict(x, z, weights):
    return 1 if x * weights[0] + z * weights[1] >= 0 else -1


def fit(data, epochs, first=None, multiplier=1):
    weighted = []
    for (x, z, label, _), n in data.items():
        wrong = first is not None and predict(x, z, first) != label
        weighted.append((x, z, label, n * (multiplier if wrong else 1)))
    total = sum(r[-1] for r in weighted)
    a = b = 0.0
    for _ in range(epochs):
        da = db = 0.0
        for x, z, label, count in weighted:
            residual = label * count / (1 + math.exp(label * (a*x + b*z)))
            da += x * residual
            db += z * residual
        a += 0.5 * da / total
        b += 0.5 * db / total
    return a, b


def evaluate(data, weights):
    groups, correct = Counter(), Counter()
    for (x, z, _, y), n in data.items():
        key = f"y{y:+}_z{z:+}"
        groups[key] += n
        correct[key] += n * (predict(x, z, weights) == y)
    rates = {g: correct[g] / n for g, n in sorted(groups.items())}
    return {"weights": [round(w, 6) for w in weights], "groups": rates,
            "avg": sum(correct.values()) / sum(groups.values()), "worst": min(rates.values())}


def trial(seed, noise, multiplier):
    train = make_rows(seed, 95, noise)
    test = make_rows(seed + 10000, 50, 0)
    first = fit(train, 5)
    mistakes = sum(n for (x, z, t, _), n in train.items() if predict(x, z, first) != t)
    errors_on_minority = sum(n for (x, z, t, y), n in train.items()
                             if z != y and predict(x, z, first) != t)
    final = fit(train, 100, first, multiplier)
    if multiplier == 1:
        assert final == fit(train, 100)
    return {"seed": seed, "selected": mistakes, "selected_minority": errors_on_minority,
            **evaluate(test, final)}


def run(multiplier):
    out = {"table1": {k: recover(v) for k, v in PAPER.items()}, "synthetic": []}
    for noise in (0, 10):
        for factor in sorted({1, multiplier, 100}):
            rows = [trial(seed, noise, factor) for seed in range(5)]
            out["synthetic"].append(dict(train_label_noise_pct=noise, factor=factor, runs=rows,
                                         mean_avg=round(mean(r["avg"] for r in rows), 6),
                                         mean_worst=round(mean(r["worst"] for r in rows), 6)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor", type=int, default=19)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not 1 <= args.factor <= 1000:
        parser.error("--factor must be in [1,1000]")
    record = run(args.factor)
    print("Paper | Avg Δpp, Worst Δpp, Gap recovered %")
    for name, values in record["table1"].items():
        print(name, *values.values())
    print("Synthetic | label_noise%, multiplier, average, worst")
    for row in record["synthetic"]:
        print(row["train_label_noise_pct"], row["factor"], row["mean_avg"], row["mean_worst"])
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
