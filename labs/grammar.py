"""Two legal JSON strings, one tiny vocabulary. Count candidate checks, not GPU time."""
import argparse
import json

ANSWERS = ('{"ok":true}', '{"ok":false}')
PREFIXES = {text[:end] for text in ANSWERS for end in range(len(text) + 1)}
EOS = "<eos>"
VOCAB = ('{"ok":', "true", "false", "}", "tr", "ue}", "trueX", EOS)


def allowed(state, vocabulary=VOCAB):
    """A state is the entire consumed prefix. Only accepting states can emit EOS."""
    return tuple(token for token in vocabulary
                 if (state in ANSWERS if token == EOS else state + token in PREFIXES))


def experiment(repeats):
    # A greedy model keeps preferring an invalid token, then tries to stop too early.
    preference = ("trueX", EOS, "tr", "ue}", "false", "true", "}", '{"ok":')
    cache = {}
    steps = 0
    trace = []
    for run in range(repeats):
        state = ""
        while True:
            steps += 1
            # Keep the naive scan as a reference even on a cache hit.
            valid = allowed(state)
            if state not in cache:
                cache[state] = valid
            assert cache[state] == valid
            chosen = next(token for token in preference if token in cache[state])
            if not run:
                trace.append((state, valid, chosen))
            if chosen == EOS:
                break
            state += chosen
        assert state in ANSWERS
    return {"trace": trace, "output": json.loads(state), "states_visited": len(cache),
            "naive_checks": steps * len(VOCAB), "cached_checks": len(cache) * len(VOCAB)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    print(json.dumps(experiment(args.repeats), indent=2))


if __name__ == "__main__":
    main()
