"""Train a four-token bigram model and audit a clipped GRPO update.

Standard library only. The two fixed trajectories isolate the objective.
They are deliberately reused for SFT and RL, with different supervision.
"""
import argparse
from dataclasses import dataclass, replace
import math
from statistics import fmean, stdev


END, CUE, A, B = range(4)
V = 4


@dataclass(frozen=True)
class Example:
    prompt: tuple[int, ...]
    response: tuple[int, ...]
    reward: float


@dataclass(frozen=True)
class Token:
    source: int
    target: int
    scored: bool


DEMO = (Example((B, CUE), (A, END), 1.), Example((B, CUE), (A, B, B, END), 0.))


def initial():
    """Logits per previous token. Softmax recovers the normalized row weights."""
    return [[math.log(x) for x in row] for row in
            ((1, 1, 1, 1), (1, 1, 3, 1), (2, 1, 1, 4), (4, 1, 1, 2))]


def encode(batch):
    """Right-pad with END. Shift the response mask along with the targets."""
    if not batch:
        raise ValueError("empty batch")
    width = max(len(e.prompt) + len(e.response) for e in batch)
    rows = []
    for e in batch:
        if not e.prompt or not e.response:
            raise ValueError("need a prompt and at least one response token")
        ids = e.prompt + e.response
        if not all(0 <= token < V for token in ids):
            raise ValueError("out-of-vocabulary token")
        padded = ids + (END,) * (width - len(ids))
        rows.append(tuple(Token(padded[j - 1], padded[j], len(e.prompt) <= j < len(ids))
                          for j in range(1, width)))
    return tuple(rows)


def log_softmax(logits):
    peak = max(logits)
    shifted = [z - peak for z in logits]
    log_z = math.log(math.fsum(math.exp(z) for z in shifted))
    return [z - log_z for z in shifted]


def drop_end_by_id(rows):
    """Deliberately broken mask: confuses a real END with right padding."""
    return tuple(tuple(replace(t, scored=t.scored and t.target != END) for t in row)
                 for row in rows)


def scores(weights, rows):
    """Snapshot *only* the supervised positions in each row."""
    lp = [log_softmax(w) for w in weights]
    return tuple(tuple(lp[t.source][t.target] for t in row if t.scored) for row in rows)


def advantages(batch, eps=1e-6):
    """Group by prompt identity, even when requests finish out of order."""
    groups = {}
    for i, e in enumerate(batch):
        groups.setdefault(e.prompt, []).append(i)
    result = [0.] * len(batch)
    for indices in groups.values():
        if len(indices) < 2:
            raise ValueError("need at least two responses per prompt")
        values = [batch[i].reward for i in indices]
        mean, sigma = fmean(values), stdev(values)
        for i in indices:
            result[i] = (batch[i].reward - mean) / (sigma + eps) if sigma else 0.
    return tuple(result)


def clipped(logp, old_logp, advantage, epsilon):
    """Return negative surrogate, derivative w.r.t. logp, and plateau flag.

    At an exact kink, take the zero one-sided derivative. Finite-difference
    checks are restricted to smooth points.
    """
    ratio = math.exp(logp - old_logp)
    bounded = min(1 + epsilon, max(1 - epsilon, ratio))
    plateau = ((advantage > 0 and ratio >= 1 + epsilon)
               or (advantage < 0 and ratio <= 1 - epsilon))
    loss = -min(advantage * ratio, advantage * bounded)
    return loss, 0. if plateau else -advantage * ratio, plateau


def loss_grad(weights, rows, reduction, *, old=None, adv=None, epsilon=.2):
    """SFT when old and adv are absent, clipped GRPO when both are present."""
    if (old is None) != (adv is None):
        raise ValueError("provide both old log-probs and advantages")
    if reduction not in ("sequence", "token") or not 0 < epsilon < 1:
        raise ValueError("invalid reduction or clipping range")
    live = [[t for t in row if t.scored] for row in rows]
    if not live or not all(live):
        raise ValueError("empty response")
    if old is not None and (len(old) != len(live) or len(adv) != len(live)
                            or list(map(len, old)) != list(map(len, live))):
        raise ValueError("rollout shapes disagree")
    log_probs = [log_softmax(w) for w in weights]
    n = sum(map(len, live))
    grad = [[0.] * V for _ in range(V)]
    loss, flat = 0., 0
    for i, response in enumerate(live):
        divisor = n if reduction == "token" else len(live) * len(response)
        for j, token in enumerate(response):
            lp = log_probs[token.source]
            if old is None:
                value, slope = -lp[token.target], -1.
            else:
                value, slope, plateau = clipped(lp[token.target], old[i][j], adv[i], epsilon)
                flat += int(plateau)
            loss += value / divisor
            # d log p(target) / d logit(v) = 1[v == target] - p(v)
            for v in range(V):
                grad[token.source][v] += slope * ((v == token.target) - math.exp(lp[v])) / divisor
    return loss, grad, flat


def step(weights, grad, lr):
    return [[x - lr * g for x, g in zip(row, delta, strict=True)]
            for row, delta in zip(weights, grad, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3, help="SFT steps, then RL replay steps")
    parser.add_argument("--lr", type=float, default=1., help="SGD learning rate")
    parser.add_argument("--clip", type=float, default=.2, help="ratio half-width")
    parser.add_argument("--reduction", choices=("sequence", "token"), default="sequence")
    args = parser.parse_args()
    if not (1 <= args.steps <= 100 and 0 < args.lr <= 5 and 0 < args.clip < 1):
        parser.error("need steps 1..100, 0 < lr <= 5 and 0 < clip < 1")

    rows = encode(DEMO)
    start = initial()
    old, adv = scores(start, rows), advantages(DEMO)
    for i, row in enumerate(rows):
        print(f"row {i} mask={''.join(str(int(t.scored)) for t in row)} "
              f"logp={[round(x, 6) for x in old[i]]} A={adv[i]:+.6f}")
    sft = start
    for _ in range(args.steps):
        _, grad, _ = loss_grad(sft, rows, "token")
        sft = step(sft, grad, args.lr)
    before, grad_ok, _ = loss_grad(start, rows, "token")
    broken, grad_bad, _ = loss_grad(start, drop_end_by_id(rows), "token")
    after = loss_grad(sft, rows, "token")[0]
    print(f"SFT token NLL {before:.6f} -> {after:.6f} ({args.steps} steps)")
    print(f"mask check: valid NLL={before:.6f} grad[A,END]={grad_ok[A][END]:+.6f}, "
          f"drop-END NLL={broken:.6f} grad[A,END]={grad_bad[A][END]:+.6f}")
    print("GRPO starts independently from the original weights, with frozen old logp.")
    for reduction in ("sequence", "token"):
        loss, grad, _ = loss_grad(start, rows, reduction, old=old, adv=adv, epsilon=args.clip)
        print(f"{reduction:8s} loss={loss:+.6f} grad[?,A]={grad[CUE][A]:+.6f}")

    def evaluate(w):
        return loss_grad(w, rows, args.reduction, old=old, adv=adv, epsilon=args.clip)

    for delta in (-math.log(3), math.log(3)):
        w = [row[:] for row in start]
        w[A][B] += delta
        _, grad, flat = evaluate(w)
        print(f"probe delta={delta:+.6f} plateau={flat}/6 grad[A,B]={grad[A][B]:+.6f}")
    policy = start
    for k in range(args.steps + 1):
        loss, grad, flat = evaluate(policy)
        print(f"replay {k:3} loss={loss:+.6f} plateau={flat}/6 "
              f"P(END|A)={math.exp(log_softmax(policy[A])[END]):.6f}")
        if k < args.steps:
            policy = step(policy, grad, args.lr)


if __name__ == "__main__":
    main()
