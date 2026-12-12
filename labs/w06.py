"""Week 6. Replay a two-token model, then enumerate all eight response paths.

The cached scalar models prefix bookkeeping only. No GPU or ML packages needed.
"""

import argparse
from itertools import product
import math

PROMPT = (0, 1)
TRACE = (1, 0, 1)


def fold(tokens):
    """Rebuild a causal state from a prefix."""
    state = 0.0
    for token in tokens:
        state = state / 2 + token
    return state


def logprob(state, action, temperature):
    """Log-softmax at the chosen action for logits [0, z]."""
    z = math.log(4) * (2 * state - 1) / temperature
    return action * z - max(0, z) - math.log1p(math.exp(-abs(z)))


def replay(response, temperature, fault):
    """Return raw rollout, actual sampling and learner log-probabilities."""
    cached = fold(PROMPT)
    for t, action in enumerate(response):
        # 'shift' leaks the target into the learner's input.
        prefix = PROMPT + response[:t + int(fault == "shift")]
        yield (logprob(cached, action, 1.0),
               logprob(cached, action, temperature),
               logprob(fold(prefix), action, 1.0))
        # 'cache' accidentally discards history after each sampled token.
        cached = action if fault == "cache" else cached / 2 + action


def expectations(temperature, fault, cap):
    """Exact expectations under q with reward equal to the final token."""
    paths = []
    for response in product((0, 1), repeat=len(TRACE)):
        # A score with a leaked target is not a valid conditional probability.
        rows = list(replay(response, temperature, fault))
        log_q = sum(q for _, q, _ in rows)
        log_p = sum(p for _, _, p in rows)
        weight = math.exp(log_p - log_q)
        last_weight = math.exp(rows[-1][2] - rows[-1][1])
        paths.append((math.exp(log_q), math.exp(log_p), weight, last_weight, response[-1]))

    def average(fn):
        return math.fsum(q * fn(w, last, reward) for q, _, w, last, reward in paths)

    mean = average(lambda w, last, r: w)
    results = {
        "target": math.fsum(p * r for _, p, _, _, r in paths),
        "rollout": average(lambda w, last, r: r),
        "last_only": average(lambda w, last, r: last * r),
        "trajectory": average(lambda w, last, r: w * r),
        "capped": average(lambda w, last, r: min(w, cap) * r),
        "ess_fraction": mean ** 2 / average(lambda w, last, r: w ** 2),
    }
    assert math.isclose(sum(row[0] for row in paths), 1)
    assert math.isclose(mean, 1)
    assert math.isclose(results["trajectory"], results["target"])
    return results


def self_test():
    raw, sampled, train = next(replay(TRACE, 2, "none"))
    assert math.isclose(math.exp(sampled), 2 / 3)
    assert math.isclose(math.exp(train - sampled), 1.2)
    assert raw == train
    for fault, first in (("none", None), ("cache", 1), ("shift", 0)):
        rows = replay(TRACE, 1, fault)
        assert next((i for i, (a, _, b) in enumerate(rows) if a != b), None) == first
    matched = expectations(1, "none", 1.5)
    assert math.isclose(matched["ess_fraction"], 1)
    assert math.isclose(matched["rollout"], matched["target"])
    biased = expectations(2, "none", 1.5)
    assert abs(biased["last_only"] - biased["target"]) > 0.01
    assert biased["capped"] < biased["target"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--fault", choices=("none", "cache", "shift"), default="none")
    parser.add_argument("--cap", type=float, default=1.5)
    args = parser.parse_args()
    if not 0.25 <= args.temperature <= 5 or not 0 < args.cap < math.inf:
        parser.error("require 0.25 <= temperature <= 5 and finite cap > 0")
    self_test()
    print("t  id     raw_lp   sample_lp   train_lp   train-raw   exp(train-sample)")
    for t, (raw, q, p) in enumerate(replay(TRACE, args.temperature, args.fault)):
        print(f"{t}  {TRACE[t]}  {raw:10.5f}  {q:10.5f}  {p:9.5f}  {p-raw:10.5f}  {math.exp(p-q):12.5f}")
    if args.fault == "shift":
        print("Target leakage detected in this example. Fix alignment before weighting.")
        return
    for name, value in expectations(args.temperature, args.fault, args.cap).items():
        print(f"{name:>13} = {value:.6f}")


if __name__ == "__main__":
    main()
