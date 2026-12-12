"""CPU lab: two-rank SGD equivalence and a separate per-rank tensor lifetime model."""
import argparse
from collections import Counter
from dataclasses import dataclass
import math


# A is a 2x2 matrix in row-major order, b is a 2-vector. Rank r owns A[r] and b[r].
INITIAL = (1., 0., 0., 1., 1., 2.)
SAMPLES = ((1., 2., 4.), (2., 1., 5.))
OWNERS = ((0, 1, 4), (2, 3, 5))


def split(vector):
    return tuple(tuple(vector[i] for i in ids) for ids in OWNERS)


def gather(parts):
    return (parts[0][0], parts[0][1], parts[1][0], parts[1][1],
            parts[0][2], parts[1][2])


def loss_grad(weights, sample):
    x, z, target = sample
    a00, a01, a10, a11, b0, b1 = weights
    h0 = max(0., x*a00 + z*a10)
    h1 = max(0., x*a01 + z*a11)
    error = h0*b0 + h1*b1 - target
    u = error*b0 if h0 > 0 else 0.
    v = error*b1 if h1 > 0 else 0.
    return error**2 / 2, (x*u, x*v, z*u, z*v, error*h0, error*h1)


def norm(xs):
    return math.sqrt(sum(x*x for x in xs))


def clipped_step(weights, grad, scale_norm):
    scale = 0.1 / max(1., scale_norm)  # SGD lr=0.1, norm limit=1
    return tuple(w - scale*g for w, g in zip(weights, grad, strict=True))


def reference(weights, samples):
    grads = [loss_grad(weights, sample)[1] for sample in samples]
    mean = tuple(sum(column) / len(grads) for column in zip(*grads))
    return mean, clipped_step(weights, mean, norm(mean))


def sharded_step(parts, samples, local_clip=False):
    """Reduce-scatter by coordinate ownership. No full global gradient is required."""
    # One local sample per rank. Each needs both full weights for its own math.
    locals_ = [loss_grad(gather(parts), samples[r])[1] for r in range(2)]
    grad_parts = tuple(tuple((locals_[0][i] + locals_[1][i]) / 2 for i in ids)
                       for ids in OWNERS)
    # A scalar SUM across ranks suffices for the global squared norm.
    sums = [sum(x*x for x in part) for part in grad_parts]
    updated = tuple(clipped_step(parts[r], grad_parts[r],
                                 math.sqrt(sums[r] if local_clip else sum(sums)))
                    for r in range(2))
    return grad_parts, updated


# Three sequential groups of tensors. All memory and traffic sizes below are in MiB.
GROUPS = "ABC"
WEIGHT = {"A": 8, "B": 16, "C": 8}  # full BF16 weight or full BF16 gradient
ACT = {"A": 2, "B": 4, "C": 2}     # saved activations at 1024 tokens per rank
SCHEMES = ("ddp", "opt", "reshard", "prefetch", "keep", "defer")


@dataclass(frozen=True)
class Event:
    micro: int
    label: str
    live: tuple[str, ...]
    total: float
    op: str
    sent: float


def timeline(scheme, dp=2, microbatches=2, tokens=1024):
    """One optimizer update. Ordered events model liveness, not wall-clock duration."""
    if scheme not in SCHEMES or dp not in (2, 4, 8) or microbatches < 1 or tokens < 1:
        raise ValueError("choose a supported scheme, dp=2/4/8 and positive counts")
    sharded = scheme not in ("ddp", "opt")
    # Permanent buffers for BF16 weights and gradients, FP32 master, m, v.
    params_mi = sum(WEIGHT.values()) / 2
    base = params_mi * {"ddp": 16, "opt": 4 + 12/dp}.get(scheme, 16/dp)
    active = {}
    events = []

    def record(label, op="", group=None):
        size = WEIGHT[group] if group else 0
        sent = size * (dp-1)/dp * (2 if op == "AR" else 1)
        events.append(Event(micro, label, tuple(sorted(active)),
                            base + sum(active.values()), op, sent))

    def materialize(g):
        if sharded and "w" + g not in active:
            active["w" + g] = WEIGHT[g]
            record("gather " + g, "AG", g)

    micro = 0
    record("base")
    for micro in range(1, microbatches + 1):
        last = micro == microbatches
        for i, g in enumerate(GROUPS):
            materialize(g)
            if scheme == "prefetch" and i + 1 < len(GROUPS):
                materialize(GROUPS[i + 1])
            active["x" + g] = ACT[g]*tokens/1024
            record("forward " + g)
            if sharded and scheme != "keep":
                del active["w" + g]
                record("release " + g)
        for i in reversed(range(len(GROUPS))):
            g = GROUPS[i]
            materialize(g)
            if scheme == "prefetch" and i > 0:
                materialize(GROUPS[i - 1])
            if sharded:
                # A subsequent microbatch may accumulate into a deferred full gradient.
                active.setdefault("g" + g, WEIGHT[g])
            record("backward " + g)
            del active["x" + g]
            if sharded:
                del active["w" + g]
                if scheme != "defer" or last:
                    record("reduce " + g, "RS", g)
                    del active["g" + g]  # wait for reduction before reusing storage
            elif last:
                record("sync " + g, "AR", g)
            record("done " + g)
    if active:
        raise RuntimeError(f"live temporaries at optimizer boundary: {active}")
    record("update")
    if scheme == "opt":
        for g in GROUPS:
            record("refresh " + g, "AG", g)
    return events


def summary(events):
    peak = max(events, key=lambda e: e.total)
    counts = Counter(e.op for e in events if e.op)
    return peak, counts, sum(e.sent for e in events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dp", type=int, choices=(2, 4, 8), default=2)
    parser.add_argument("--microbatches", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=1024, help="per rank per microbatch")
    parser.add_argument("--trace", choices=SCHEMES)
    a = parser.parse_args()
    if not 1 <= a.microbatches <= 1024 or a.tokens < 1:
        parser.error("use 1..1024 microbatches and positive tokens")
    grad, expected = reference(INITIAL, SAMPLES)
    parts, correct = sharded_step(split(INITIAL), SAMPLES)
    _, wrong = sharded_step(split(INITIAL), SAMPLES, local_clip=True)
    if gather(parts) != grad or gather(correct) != expected or gather(wrong) == expected:
        raise AssertionError("two-rank equivalence or negative control failed")
    print("Fixed two-rank example, gradient:", grad)
    for name, result in (("global", correct), ("local", wrong)):
        print(f"{name} clip: b[0]={gather(result)[4]:.8f}")
    print(f"Memory model: {a.dp*a.tokens*a.microbatches} tokens per update")
    print("scheme     peak_MiB  AG RS AR  send_MiB  first_peak")
    for name in SCHEMES:
        events = timeline(name, a.dp, a.microbatches, a.tokens)
        peak, calls, sent = summary(events)
        print(f"{name:10} {peak.total:8.2f} {calls['AG']:3} {calls['RS']:2} {calls['AR']:2}"
              f" {sent:9.2f}  m{peak.micro} {peak.label}")
    if a.trace:
        print("micro  event        live_MiB    op send_MiB   temporary buffers")
        for e in timeline(a.trace, a.dp, a.microbatches, a.tokens):
            print(f"{e.micro:5}  {e.label:12} {e.total:8.2f}   {e.op:3} {e.sent:8.2f}   {' '.join(e.live)}")


if __name__ == "__main__":
    main()
