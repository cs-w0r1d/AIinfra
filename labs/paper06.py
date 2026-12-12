"""DAPO Table 1 arithmetic and a one-action, fixed-policy dynamic sampling model.

No model training. Python 3.11+ standard library only. See docs/paper06.md.
"""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import fmean


# Explicit transcription, not measurements produced by this script.
SOURCE = ("https://raw.githubusercontent.com/BytedTsinghua-SIA/DAPO/"
          "33fe3176f0bb212588e84fc8ccf50dd554975144/dapo_paper.pdf#page=9")
TABLE = [
    ("Naive GRPO", 30),
    ("Overlong Filtering", 36),
    ("Clip-Higher", 38),
    ("Soft Overlong Punishment", 41),
    ("Token-level Loss", 42),
    ("Dynamic Sampling (DAPO)", 50),
]
PROBS = (.01, .5, .99)  # equal probability for each stratum, drawn with replacement


def check(test, message):
    if not test:
        raise AssertionError(message)


def table_one():
    scores = [s for _, s in TABLE]
    gains = [b - a for a, b in zip(scores, scores[1:])]
    check(gains == [6, 2, 3, 1, 8], "unexpected transcription")
    return dict(pdf=SOURCE, metric="AIME24 avg@32 (%)", external_baseline=47,
                cumulative_rows=TABLE, adjacent_pp=gains,
                full_gain_pp=sum(gains), last_relative_pct=100 * gains[-1] / scores[-2])


def gradient(k, g):
    """Derivative at the old logit of the normalized, unclipped group surrogate."""
    frac = k / g
    return math.sqrt(frac * (1 - frac))


def finite_difference(k=1, g=4, p=.3):
    """One Bernoulli action per answer. Advantages and behavior policy stay fixed."""
    actions = [1] * k + [0] * (g - k)
    rewards = [2 * a - 1 for a in actions]
    mu = fmean(rewards)
    sd = math.sqrt(fmean((r - mu)**2 for r in rewards))
    advantage = [(r - mu) / sd for r in rewards] if sd else [0.] * g

    def objective(shift):
        new = 1 / (1 + math.exp(-(math.log(p / (1 - p)) + shift)))
        ratios = [new / p if a else (1 - new) / (1 - p) for a in actions]
        return fmean(r * adv for r, adv in zip(ratios, advantage, strict=True))

    h = 1e-5
    numeric = (objective(h) - objective(-h)) / (2 * h)
    exact = gradient(k, g)
    check(math.isclose(numeric, exact, abs_tol=1e-9), "surrogate derivative mismatch")
    return dict(correct=k, group_size=g, p=p, analytic=exact, numeric=numeric)


def distribution(p, g, rho):
    """With probability rho the entire group shares one Bernoulli outcome."""
    masses = []
    for k in range(g + 1):
        iid = math.comb(g, k) * p**k * (1 - p)**(g - k)
        shared = (1 - p if k == 0 else p if k == g else 0.)
        masses.append((1 - rho) * iid + rho * shared)
    keep = math.fsum(masses[1:-1])
    check(math.isclose(math.fsum(masses), 1), "probability mass lost")
    check(math.isclose(math.fsum(k * m / g for k, m in enumerate(masses)), p, abs_tol=1e-12),
          "correlation changed marginal accuracy")
    check(math.isclose(keep, (1 - rho) * (1 - p**g - (1 - p)**g), abs_tol=1e-12),
          "retention mismatch")
    return dict(p=p, keep=keep, mean_gradient=math.fsum(m * gradient(k, g) for k, m in enumerate(masses)))


def exact_case(g, rho, target):
    groups = [distribution(p, g, rho) for p in PROBS]
    keep = fmean(s["keep"] for s in groups)
    raw = fmean(s["mean_gradient"] for s in groups)
    for s in groups:
        s["share_after"] = s["keep"] / (len(groups) * keep) if keep else None
    return dict(group_size=g, rho=rho, strata=groups, keep=keep, mean_grad_raw=raw,
                mean_grad_kept=raw / keep if keep else None,
                effective_groups_at_fixed_budget=target * keep,
                expected_groups_to_target=target / keep if keep else None,
                expected_answers_to_target=g * target / keep if keep else None)


def replay(g, rho, target, seed, trials=128):
    """Independent stopped batches. Count all proposals, including discarded ones."""
    rng = random.Random(seed)
    runs = []
    for _ in range(trials):
        proposals = 0
        scores, histogram = [], [0] * len(PROBS)
        while len(scores) < target:
            proposals += 1
            if proposals > 100 * target:
                raise RuntimeError("proposal budget exhausted")
            i = rng.randrange(len(PROBS))
            p = PROBS[i]
            if rng.random() < rho:
                k = g * int(rng.random() < p)
            else:
                k = sum(rng.random() < p for _ in range(g))
            if 0 < k < g:
                scores.append(gradient(k, g))
                histogram[i] += 1
        check(sum(histogram) == target, "wrong accepted batch size")
        runs.append(dict(proposed=proposals, accepted_by_stratum=histogram, mean_grad=fmean(scores)))
    counts = sorted(r["proposed"] for r in runs)
    return dict(group_size=g, rho=rho, seed=seed, trials=trials, target=target,
                mean_groups=fmean(counts), p95_groups=counts[math.ceil(.95 * trials) - 1],
                mean_grad=fmean(r["mean_grad"] for r in runs), runs=runs)


def experiment(target):
    cases = [exact_case(g, rho, target) for g in (4, 16, 32) for rho in (0., .5, 1.)]
    for a, b, c in zip(cases[::3], cases[1::3], cases[2::3], strict=True):
        check(math.isclose(a["mean_grad_kept"], b["mean_grad_kept"]), "selection mismatch")
        check(math.isclose(2 * a["expected_groups_to_target"], b["expected_groups_to_target"]),
              "unexpected proposal cost")
        check(c["expected_groups_to_target"] is None, "unreachable target")
    for g in (4, 16, 32):
        for k in range(g + 1):
            finite_difference(k, g)
    for p in (0., 1.):
        check(distribution(p, 16, 0.)["keep"] == 0, "constant rewards were retained")
    simulations = [replay(16, rho, target, 2026 + i) for i, rho in enumerate((0., .5))]
    return dict(table1=table_one(), derivative=finite_difference(), target=target,
                exact=cases, simulations=simulations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=512, help="retained groups per batch")
    parser.add_argument("--json", type=Path, metavar="PATH")
    args = parser.parse_args()
    if not 1 <= args.target <= 2048:
        parser.error("--target must be in 1..2048")
    if args.json and args.json.exists():
        parser.error("choose a new JSON path")
    result = experiment(args.target)
    print("DAPO Table 1, adjacent gains (pp):", result["table1"]["adjacent_pp"])
    print("G   rho   keep   middle_share   raw_grad   kept_grad   groups   answers")
    for row in result["exact"]:
        g, rho = row["group_size"], row["rho"]
        if not row["keep"]:
            print(f"{g:2}  {rho:.1f}   no mixed groups, target unreachable")
            continue
        print(f"{g:2}  {rho:.1f}  {row['keep']:6.2%}   {row['strata'][1]['share_after']:8.2%}"
              f"      {row['mean_grad_raw']:.5f}    {row['mean_grad_kept']:.5f}"
              f"  {row['expected_groups_to_target']:7.1f}  {row['expected_answers_to_target']:8.1f}")
    for r in result["simulations"]:
        print(f"128 batches G=16 rho={r['rho']} proposals: mean={r['mean_groups']:.2f}"
              f" p95={r['p95_groups']} grad={r['mean_grad']:.5f}")
    if args.json:
        with args.json.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print("PASS: finite differences, marginal probabilities, retention and budget checks")


if __name__ == "__main__":
    main()
