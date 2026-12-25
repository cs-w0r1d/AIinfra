"""Replay a bounded async rollout queue and integrate a one-token RLOO gradient exactly.

One tick is a trainer step. Versions advance on consumption, but the distributions
are frozen to isolate the effect of scheduling. This is not a GPU benchmark.
"""
import argparse
from dataclasses import dataclass
from itertools import product
from math import exp, fsum, log


@dataclass(frozen=True)
class Job:
    uid: int
    task: str
    start: int
    ready: int
    version: int


@dataclass(frozen=True)
class Decision:
    job: Job
    tick: int
    version: int
    used: bool

    @property
    def span(self):
        """Inclusive count of versions from dispatch through decision."""
        return self.version - self.job.version + 1


def replay(durations, *, capacity=4, limit=2, strategy="drop"):
    """Alternate short and long tasks. Each slot holds one whole prompt group.

    At a tick boundary, retire the last update, evict stale completed groups,
    refill free slots, then select the oldest dispatched ready group. A group
    in training retains its slot through the end of its one-tick update.
    """
    if strategy not in ("drop", "wait"):
        raise ValueError("expected drop or wait")
    if type(capacity) is not int or capacity < 1 or type(limit) is not int or limit < 1:
        raise ValueError("capacity and inclusive limit must be positive integers")
    if strategy == "wait" and limit == 1:
        raise ValueError("wait requires a limit of at least 2")
    if not durations or any(type(d) is not int or d <= 0 for d in durations):
        raise ValueError("supply at least one group with positive integer duration")
    now = version = uid = 0
    queue = []
    history = []
    while queue or uid < len(durations):
        if strategy == "drop":
            kept = []
            for group in queue:
                if group.ready <= now and version - group.version + 1 > limit:
                    history.append(Decision(group, now, version, False))
                else:
                    kept.append(group)
            queue = kept
        while uid < len(durations) and len(queue) < capacity:
            task = "long" if uid % 2 else "short"
            queue.append(Job(uid, task, now, now + durations[uid], version))
            uid += 1

        pending = [g for g in queue if g.ready > now]
        blocked = strategy == "wait" and any(version - g.version + 1 >= limit for g in pending)
        selected = next((g for g in queue if g.ready <= now), None)
        if blocked or selected is None:
            if pending:
                now = min(g.ready for g in pending)
            continue

        queue.remove(selected)
        history.append(Decision(selected, now, version, True))
        now += 1
        version += 1
    return history


def expected_gradient(task, behavior, target):
    """Exact logit ascent gradient under independent two-sample RLOO and full pair IS."""
    if task not in ("short", "long") or not (0 < behavior < 1 and 0 < target < 1):
        raise ValueError("expected short or long and full-support probabilities")

    def probability(action, p):
        return p if action else 1 - p

    def reward(action):
        return 0.5 * action if task == "short" else 1 - action

    terms = []
    for a, b in product((0, 1), repeat=2):
        qa, qb = probability(a, behavior), probability(b, behavior)
        pa, pb = probability(a, target), probability(b, target)
        gradient = (reward(a) - reward(b)) * ((a - target) - (b - target)) / 2
        # Combine logs before exponentiating, even for subnormal behavior probabilities.
        log_q = log(qa) + log(qb)
        log_ratio = log(pa) + log(pb) - log_q
        terms.append(exp(log_q + log_ratio) * gradient)
    return fsum(terms)


def audit(history, behavior=0.5, target=0.5):
    """Stratify by task. Missing support cannot be fixed by reweighting observed groups."""
    tasks = ("short", "long")
    gradients = {k: expected_gradient(k, behavior, target) for k in tasks}
    total = {k: sum(d.job.task == k for d in history) for k in tasks}
    used = {k: sum(d.job.task == k and d.used for d in history) for k in tasks}
    count = sum(used.values())
    if not count:
        raise ValueError("no consumed groups")
    ticks = max(d.tick + int(d.used) for d in history)
    # Reciprocal pair-weight second moment, a large-sample ESS fraction at fixed task.
    q, p = behavior, target
    inverse_moment = q * (1 - q) / (q * (1 - q) + (p - q) ** 2)
    return {
        "total": total,
        "used": used,
        "ticks": ticks,
        "groups_per_tick": count / ticks,
        "assigned_gradient": fsum(gradients[k] * total[k] for k in tasks) / len(history),
        "used_gradient": fsum(gradients[k] * used[k] for k in tasks) / count,
        "ess_fraction": inverse_moment ** 2,
        "missing": tuple(k for k in tasks if total[k] and not used[k]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=12, help="number of short/long task pairs")
    parser.add_argument("--slow", type=int, default=6, help="ticks per long group")
    parser.add_argument("--capacity", type=int, default=4, help="maximum outstanding groups")
    parser.add_argument("--limit", type=int, default=2, help="inclusive version threshold")
    parser.add_argument("--behavior", type=float, default=0.5, help="P(action=1) during generation")
    parser.add_argument("--target", type=float, default=0.5, help="P(action=1) during training")
    parser.add_argument("--trace", action="store_true", help="print group-level decisions")
    args = parser.parse_args()
    if not (1 <= args.pairs <= 10000 and 1 <= args.capacity <= 256 and args.slow >= 1
            and args.limit >= 2 and 0 < args.behavior < 1 and 0 < args.target < 1):
        parser.error("pairs 1..10000, capacity 1..256, slow >= 1, limit >= 2, probabilities in (0,1)")
    for strategy in ("drop", "wait"):
        history = replay([1, args.slow] * args.pairs, capacity=args.capacity,
                         limit=args.limit, strategy=strategy)
        result = audit(history, args.behavior, args.target)
        print(f"{strategy} ticks={result['ticks']} groups/tick={result['groups_per_tick']:.3f} "
              f"used={result['used']} assigned_grad={result['assigned_gradient']:+.5f} "
              f"used_grad={result['used_gradient']:+.5f} "
              f"pair_ess={result['ess_fraction']:.4g} missing={result['missing']}")
        if args.trace:
            print("uid task  start ready decision version span status")
            for d in history:
                g = d.job
                print(f"{g.uid:3} {g.task:5} {g.start:5} {g.ready:5} {d.tick:8} "
                      f"{g.version:2}->{d.version:<2} {d.span:5} {'use' if d.used else 'drop'}")


if __name__ == "__main__":
    main()
