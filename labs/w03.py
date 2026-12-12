"""Two nodes, two GPUs per node. Offline placement model, no CUDA or K8s required."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class GPU:
    name: str
    node: str
    gib: int = 40
    units: int = 100


@dataclass(frozen=True)
class Job:
    name: str
    tenant: str
    cards: int
    gib: int
    units: int


def cluster() -> tuple[GPU, ...]:
    return tuple(GPU(f"{node}{i}", node) for node in "AB" for i in range(2))


def place(pool: tuple[GPU, ...], job: Job, policy: str, local: bool = True):
    """Return new pool and device IDs. Reject atomically when no whole gang fits."""
    if min(job.cards, job.gib, job.units) < 1 or policy not in {"pack", "spread"}:
        raise ValueError("positive requests and either pack or spread required")
    eligible = [g for g in pool if g.gib >= job.gib and g.units >= job.units]
    choices = (group for group in combinations(eligible, job.cards)
               if not local or len({g.node for g in group}) == 1)

    def rank(group):
        # Equal per-GPU capacities. Compare normalized free resources, then IDs.
        free = sum(g.gib * 100 + g.units * 40 for g in group)
        return (free if policy == "pack" else -free, tuple(g.name for g in group))

    selected = min(choices, key=rank, default=None)
    if selected is None:
        return pool, ()
    ids = tuple(g.name for g in selected)
    updated = tuple(GPU(g.name, g.node, g.gib - job.gib, g.units - job.units)
                    if g.name in ids else g for g in pool)
    return updated, ids


def dominant(jobs: list[Job], tenant: str) -> float:
    owned = [j for j in jobs if j.tenant == tenant]
    return max(sum(j.cards * j.gib for j in owned) / 160,
               sum(j.cards * j.units for j in owned) / 400)


def replay(policy: str, count: int, local: bool, quiet: bool = False):
    pool = cluster()
    jobs = [Job(f"api-{i+1}", "api", 1, 16, 40) for i in range(count)]
    jobs.append(Job("train", "train", 2, 32, 90))
    admitted = []
    for job in jobs:
        pool, ids = place(pool, job, policy, local)
        if ids:
            admitted.append(job)
        if not quiet:
            print(f"{policy:6} {job.name:7} -> {','.join(ids) or 'PENDING'}")
        if sum(g.gib for g in pool) + sum(j.gib * j.cards for j in admitted) != 160:
            raise AssertionError("memory imbalance")
        if sum(g.units for g in pool) + sum(j.units * j.cards for j in admitted) != 400:
            raise AssertionError("compute imbalance")
        if any(min(g.gib, g.units) < 0 for g in pool):
            raise AssertionError("capacity exceeded")
    if not quiet:
        print("free (GiB, units):", {g.name: (g.gib, g.units) for g in pool})
        print("dominant shares:", {t: dominant(admitted, t) for t in ("api", "train")})
    return pool, admitted


def self_test():
    packed, admitted = replay("pack", 4, True, quiet=True)
    assert len(admitted) == 5 and [g.gib for g in packed] == [8] * 4
    assert dominant(admitted, "train") == 0.45
    spread, admitted = replay("spread", 4, True, quiet=True)
    assert len(admitted) == 4 and [g.gib for g in spread] == [24] * 4
    # Two individually suitable devices on different nodes.
    split = (GPU("A0", "A"), GPU("A1", "A", 8, 20),
             GPU("B0", "B"), GPU("B1", "B", 8, 20))
    gang = Job("train", "train", 2, 32, 90)
    assert place(split, gang, "pack") == (split, ())
    assert place(split, gang, "pack", local=False)[1] == ("A0", "B0")
    assert place(cluster(), Job("x", "a", 1, 1, 101), "pack")[1] == ()
    assert place(cluster(), Job("x", "a", 1, 41, 1), "spread")[1] == ()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-jobs", type=int, default=4, choices=range(0, 13))
    parser.add_argument("--policy", choices=("pack", "spread", "both"), default="both")
    parser.add_argument("--allow-cross-node", action="store_true")
    args = parser.parse_args()
    self_test()
    for policy in ("pack", "spread") if args.policy == "both" else (args.policy,):
        replay(policy, args.small_jobs, not args.allow_cross_node)


if __name__ == "__main__":
    main()
