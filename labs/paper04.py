"""Exact toy speculative decoding and published-table arithmetic. No model timing."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import json
import math
from pathlib import Path


# A, B, C are the entire vocabulary. The row at the start equals the A row.
def tenths(*weights):
    if sum(weights) != 10 or min(weights) < 0:
        raise ValueError("expected nonnegative weights adding up to ten")
    return tuple(F(w, 10) for w in weights)


P = {"A": tenths(5, 3, 2), "B": tenths(1, 4, 5), "C": tenths(2, 1, 7)}
Q = {"A": tenths(7, 3, 0), "B": tenths(4, 2, 4), "C": tenths(2, 1, 7)}
VOCAB = "ABC"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def split(p, q, wrong=False):
    """Return the two *joint* masses for each next token, integrated over proposals."""
    accepted = tuple(min(x, y) for x, y in zip(p, q))
    rejection = 1 - sum(accepted)
    # Pr(reject) * Pr(token | reject). No division even if rejection is impossible.
    replaced = tuple(rejection * x if wrong else max(x - y, F(0))
                     for x, y in zip(p, q))
    check(sum(accepted) + sum(replaced) == 1, "lost mass")
    return accepted, replaced


def baseline(length):
    """One target-only step per token, with no verifier state."""
    result = {"": F(1)}
    for _ in range(length):
        result = {s + x: mass * prob for s, mass in result.items()
                  for x, prob in zip(VOCAB, P[s[-1:] or "A"])}
    return result


def enumerate_outputs(k, length, wrong=False):
    """Track the exact law of (prefix, remaining draft positions) to a fixed horizon."""
    state = {("", k): F(1)}
    rounds = F(0)
    for _ in range(length):
        nxt = defaultdict(F)
        for (s, left), mass in state.items():
            last = s[-1:] or "A"
            if left == k:
                rounds += mass  # probability of starting a verifier round at this step
            if left == 0:
                # Bonus token when every proposal passed, also the k=0 baseline.
                for x, prob in zip(VOCAB, P[last]):
                    nxt[s + x, k] += mass * prob
                continue
            accepted, replaced = split(P[last], Q[last], wrong)
            for x, a, b in zip(VOCAB, accepted, replaced):
                if a:
                    nxt[s + x, left - 1] += mass * a
                if b:
                    nxt[s + x, k] += mass * b  # discard stale tail and restart
        state = nxt
        check(sum(state.values()) == 1, "non-normalized verifier state")
    result = defaultdict(F)
    for (s, _), mass in state.items():
        result[s] += mass
    return dict(result), rounds


def tv(a, b):
    return sum(abs(a.get(x, 0) - b.get(x, 0)) for x in a.keys() | b.keys()) / 2


def distribution_test():
    ref = baseline(4)
    check(len(ref) == 81 and sum(ref.values()) == 1, "invalid baseline")
    check(split(P["C"], Q["C"])[0] == P["C"], "identical models must accept")
    check(split(tenths(0, 0, 10), tenths(10, 0, 0))[1][-1] == 1, "disjoint support")
    one_bad, _ = enumerate_outputs(1, 1, wrong=True)
    check(tv(one_bad, baseline(1)) == F(4, 25), "negative control failed")
    rows = []
    for k in (0, 1, 2, 3, 4):
        exact, rounds = enumerate_outputs(k, 4)
        bad, _ = enumerate_outputs(k, 4, wrong=True)
        check(exact == ref, "sequence distribution changed")
        check((tv(bad, ref) > 0) == (k > 0), "bad fallback undetected")
        rows.append(dict(k=k, exact_tv=str(tv(exact, ref)), bad_tv=str(tv(bad, ref)),
                         expected_rounds=str(rounds), bad_prob_AAAA=str(bad["AAAA"])))
    return dict(vocabulary=VOCAB, length=4, paths=len(ref), target_AAAA=str(ref["AAAA"]),
                one_step_bad_tv=str(tv(one_bad, baseline(1))), rows=rows)


# Leviathan et al., ICML 2023, Appendix A.3, Table 4. Last two columns are printed.
TABLE4 = [
    # task, T5 draft, temperature, gamma, alpha, c, EXP, EMP
    ("EnDe", "small", 0, 7, .75, .02, 3.2, 3.4),
    ("EnDe", "base",  0, 7, .80, .04, 3.3, 2.8),
    ("EnDe", "large", 0, 7, .82, .11, 2.5, 1.7),
    ("EnDe", "small", 1, 7, .62, .02, 2.3, 2.6),
    ("EnDe", "base",  1, 5, .68, .04, 2.4, 2.4),
    ("EnDe", "large", 1, 3, .71, .11, 2.0, 1.4),
    ("CNNDM", "small", 0, 5, .65, .02, 2.4, 3.1),
    ("CNNDM", "base",  0, 5, .73, .04, 2.6, 3.0),
    ("CNNDM", "large", 0, 3, .74, .11, 2.0, 2.2),
    ("CNNDM", "small", 1, 5, .53, .02, 1.9, 2.3),
    ("CNNDM", "base",  1, 3, .55, .04, 1.8, 2.2),
    ("CNNDM", "large", 1, 3, .56, .11, 1.6, 1.7),
]


def expected_tokens(alpha, k):
    return math.fsum(alpha ** j for j in range(k + 1))


def audit_table():
    rows = []
    for task, draft, temp, k, alpha, c, exp, emp in TABLE4:
        n = expected_tokens(alpha, k)
        estimate = n / (1 + k * c)
        rows.append(dict(task=task, draft=draft, temperature=temp, k=k, alpha=alpha,
                         c=c, printed_exp=exp, printed_emp=emp, tokens=n,
                         estimate=estimate, matches_one_decimal=round(estimate, 1) == exp))
    return dict(rows=rows, matching=sum(r["matches_one_decimal"] for r in rows))


def sweep(alpha, c, extra, max_k):
    # Illustrative surcharge per extra verification position, in target-step units.
    speeds = [expected_tokens(alpha, k) / (1 + k * (c + extra)) for k in range(max_k + 1)]
    return dict(alpha=alpha, c=c, extra=extra, speed_by_k=speeds,
                best_k=speeds.index(max(speeds)), best_speed=max(speeds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="write to a new output file")
    parser.add_argument("--max-k", type=int, default=16, help="last draft length in cost sweep")
    args = parser.parse_args()
    if not 1 <= args.max_k <= 256:
        parser.error("--max-k must be in 1..256")
    check(expected_tokens(1, 3) == 4 and expected_tokens(0, 3) == 1, "boundary case")
    law = distribution_test()
    table = audit_table()
    sweeps = [sweep(.75, .02, d, args.max_k) for d in (0, .15, .80)]
    result = dict(distribution=law, leviathan_table4=table, sweep=sweeps)
    print("Exact enumeration of 81 four-token outcomes")
    for r in law["rows"]:
        print(f"k={r['k']} TV={r['exact_tv']} bad_TV={r['bad_tv']} rounds={r['expected_rounds']}")
    print(f"Table 4: {table['matching']}/12 estimates match printed EXP to one decimal")
    for r in sweeps:
        print(f"extra={r['extra']:.2f} best_k={r['best_k']} modeled_speed={r['best_speed']:.4f}")
    if args.json:
        with args.json.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    main()
