"""Deterministic GPU gang scheduling simulation. Synthetic ticks, no real GPU."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations, groupby
import json
import math
from pathlib import Path
import random
from statistics import mean

QUARTERS = 4
POLICIES = ("fcfs", "greedy", "reserve")


@dataclass(frozen=True)
class Job:
    arrival: int
    duration: int
    cards: int
    units: int = QUARTERS  # per physical card


@dataclass(frozen=True)
class Run:
    job: int
    start: int
    end: int
    devices: tuple[int, ...]


def fits(job, free, width):
    """Each job requires distinct physical GPUs on the same node."""
    return any(sum(v >= job.units for v in free[i:i + width]) >= job.cards
               for i in range(0, len(free), width))


def change(free, devices, delta):
    for d in devices:
        free[d] += delta
        if not 0 <= free[d] <= QUARTERS:
            raise AssertionError("per-device capacity violation")


def forecast(now, head, live, jobs, free, width):
    """Assuming no later starts, return earliest feasible time and free vector."""
    future = free.copy()
    if fits(head, future, width):
        return now, future
    for end, batch in groupby(sorted(live, key=lambda r: r.end), key=lambda r: r.end):
        # All releases at the same tick must be visible to the guard together.
        for run in batch:
            change(future, run.devices, jobs[run.job].units)
        if fits(head, future, width):
            return end, future
    raise AssertionError("unschedulable head")


def choose(job, free, width, guard=None):
    """Best-fit locally. A guard is (head, free_at_deadline) for overlapping runs."""
    best = None
    for i in range(0, len(free), width):
        ok = [d for d in range(i, i + width) if free[d] >= job.units]
        for ids in combinations(ok, job.cards):
            if guard is not None:
                head, before = guard
                after = before.copy()
                change(after, ids, -job.units)
                if not fits(head, after, width):
                    continue
            rank = (sum(free[d] for d in ids), ids)
            if best is None or rank < best:
                best = rank
    return None if best is None else best[1]


def percentile95(xs):
    return sorted(xs)[math.ceil(.95 * len(xs)) - 1] if xs else None


def simulate(jobs, policy, nodes=2, width=4):
    if policy not in POLICIES or not jobs or min(nodes, width) <= 0:
        raise ValueError("invalid policy, trace or cluster")
    if any(j.arrival < 0 or j.duration < 1 or not 1 <= j.cards <= width
           or not 1 <= j.units <= QUARTERS for j in jobs):
        raise ValueError("infeasible request")
    order = sorted(range(len(jobs)), key=lambda i: jobs[i].arrival)
    first = now = jobs[order[0]].arrival
    free = [QUARTERS] * (nodes * width)
    waiting, live, runs, promises = [], [], [], {}
    cursor = used_area = blocked = device_frag = node_frag = 0
    while cursor < len(jobs) or waiting or live:
        for r in live:
            if r.end == now:
                change(free, r.devices, jobs[r.job].units)
        live = [r for r in live if r.end > now]
        while cursor < len(jobs) and jobs[order[cursor]].arrival == now:
            waiting.append(order[cursor])
            cursor += 1

        def start(i, devices):
            change(free, devices, -jobs[i].units)
            r = Run(i, now, now + jobs[i].duration, devices)
            if now > promises.get(i, now):
                raise AssertionError("missed reservation")
            runs.append(r)
            live.append(r)

        while waiting:
            i = waiting[0]
            ids = choose(jobs[i], free, width)
            if ids is None:
                break
            start(waiting.pop(0), ids)

        if waiting and policy != "fcfs":
            i = waiting[0]
            head = jobs[i]
            if policy == "reserve":
                deadline, future = forecast(now, head, live, jobs, free, width)
                if deadline > promises.get(i, deadline):
                    raise AssertionError("reservation drift")
                promises[i] = deadline
            pending = [i]
            for k in waiting[1:]:
                job = jobs[k]
                guard = None
                if policy == "reserve" and now + job.duration > deadline:
                    guard = (head, future)
                ids = choose(job, free, width, guard)
                if ids is None:
                    pending.append(k)
                else:
                    start(k, ids)
                    if guard is not None:
                        # Subsequent admissions must see earlier backfills at T.
                        change(future, ids, -job.units)
            waiting = pending

        events = [r.end for r in live]
        if cursor < len(jobs):
            events.append(jobs[order[cursor]].arrival)
        if not events:
            if waiting:
                raise AssertionError("stuck queue")
            break
        dt = min(events) - now
        if dt <= 0:
            raise AssertionError("clock did not advance")
        used_area += (sum(QUARTERS - v for v in free)) * dt
        if waiting:
            blocked += dt
            h = jobs[waiting[0]]
            if sum(free) >= h.cards * h.units:
                if sum(v >= h.units for v in free) < h.cards:
                    device_frag += dt
                else:
                    node_frag += dt
        now += dt

    if any(v != QUARTERS for v in free):
        raise AssertionError("capacity leak after drain")
    if sorted(r.job for r in runs) != list(range(len(jobs))):
        raise AssertionError("lost or repeated jobs")
    if used_area != sum(j.duration * j.cards * j.units for j in jobs):
        raise AssertionError("work conservation failed")
    for r in runs:
        j = jobs[r.job]
        if (r.start < j.arrival or r.end - r.start != j.duration
                or len(set(r.devices)) != j.cards
                or len({d // width for d in r.devices}) != 1):
            raise AssertionError("invalid gang")
    span = now - first
    waits = [r.start - jobs[r.job].arrival for r in runs]
    slow = [1 + w / jobs[r.job].duration for w, r in zip(waits, runs)]
    gang = [w for w, r in zip(waits, runs) if jobs[r.job].cards > 1]
    stats = dict(span=span, util_pct=100 * used_area / (span * sum(free)),
                 blocked_ticks=blocked, device_frag_ticks=device_frag,
                 node_frag_ticks=node_frag, frag_pct=100 * (device_frag + node_frag) / span,
                 wait_p95=percentile95(waits), slowdown_p95=percentile95(slow),
                 gang_wait_p95=percentile95(gang), gang_max=max(gang, default=None))
    return stats, runs


def counter(n):
    return [Job(0, 4, 1), Job(1, 4, 2)] + [Job(2 + 3*i, 4, 1) for i in range(n)]


def witness(n, policy):
    stats, runs = simulate(counter(n), policy, nodes=1, width=2)
    return dict(followers=n, policy=policy, gang_start=next(r.start for r in runs if r.job == 1),
                metrics=stats, runs=[asdict(r) for r in runs])


def workload(seed, count, load):
    # Expected work = 34 GPU-ticks per job. Floor cumulative arrival times.
    rng = random.Random(seed)
    t = 0.0
    jobs = []
    for _ in range(count):
        p = rng.randrange(100)
        if p < 15:
            job = Job(int(t), rng.randint(20, 48), 4)
        elif p < 30:
            job = Job(int(t), rng.randint(12, 28), 2)
        elif p < 50:
            job = Job(int(t), rng.randint(10, 38), 1)
        else:
            job = Job(int(t), rng.randint(8, 24), 1, 2 if p < 70 else 1)
        jobs.append(job)
        t += rng.expovariate(8 * load / 34)
    return jobs


def self_test():
    for n in (1, 5, 30):
        for policy in POLICIES:
            expected = 3*n + 3 if policy == "greedy" else 4
            assert witness(n, policy)["gang_start"] == expected
    # Backfill that ends at the promised tick is safe.
    jobs = [Job(0, 8, 1), Job(1, 3, 2), Job(2, 6, 1)]
    _, runs = simulate(jobs, "reserve", 1, 2)
    assert {r.job: r.start for r in runs} == {0: 0, 1: 8, 2: 2}
    # Two long fillers are individually safe, jointly unsafe.
    jobs = [Job(0, 5, 2), Job(1, 8, 3), Job(1, 9, 1), Job(1, 9, 1)]
    _, runs = simulate(jobs, "reserve", 1, 4)
    assert {r.job: r.start for r in runs} == {0: 0, 1: 5, 2: 1, 3: 10}
    # A single long filler must avoid the node that the head will need.
    assert choose(Job(0, 8, 1), [0, 4, 4, 0], 2, (Job(1, 2, 2), [4, 4, 4, 0])) == (2,)
    one, _ = simulate([Job(7, 3, 1, 1)], "fcfs", 1, 1)
    assert one["util_pct"] == 25 and one["gang_wait_p95"] is None
    # Simultaneous fractional requests fill one card exactly.
    stats, _ = simulate([Job(0, 4, 1, 1)] * 4 + [Job(4, 1, 1)], "reserve", 1, 1)
    assert stats["util_pct"] == 100 and stats["wait_p95"] == 0
    # Enough aggregate units, but incompatible placement.
    split = [Job(0, 10, 1), Job(0, 3, 1), Job(0, 10, 1), Job(3, 3, 2)]
    stats, _ = simulate(split, "fcfs", 2, 2)
    assert stats["node_frag_ticks"] == 7 and stats["device_frag_ticks"] == 0
    shared = [Job(0, 10, 1, 3), Job(0, 10, 1, 3), Job(3, 3, 1, 2)]
    stats, _ = simulate(shared, "fcfs", 1, 2)
    assert stats["node_frag_ticks"] == 0 and stats["device_frag_ticks"] == 7
    for bad in (Job(0, 1, 3), Job(0, 0, 1), Job(0, 1, 1, 5)):
        try:
            simulate([bad], "reserve", 1, 2)
        except ValueError:
            continue
        raise AssertionError("expected invalid request")


def experiment(count, seeds, loads):
    output = dict(config=dict(nodes=2, cards_per_node=4, units_per_card=4,
                              jobs=count, seeds=seeds, loads=loads),
                  witness=[witness(n, p) for n in (5, 30) for p in POLICIES],
                  trials=[], summaries=[], paired=[])
    for load in loads:
        group = []
        for seed in range(seeds):
            jobs = workload(seed, count, load)
            fingerprint = hashlib.sha256(json.dumps([asdict(j) for j in jobs],
                                                    sort_keys=True).encode()).hexdigest()
            row = dict(load=load, seed=seed, trace_sha256=fingerprint,
                       gang_count=sum(j.cards > 1 for j in jobs),
                       metrics={p: simulate(jobs, p)[0] for p in POLICIES})
            output["trials"].append(row)
            group.append(row["metrics"])
        for p in POLICIES:
            averages = {}
            for key in group[0][p]:
                values = [g[p][key] for g in group if g[p][key] is not None]
                averages[key] = mean(values) if values else None
            output["summaries"].append(dict(load=load, policy=p, **averages))
        for baseline in ("fcfs", "greedy"):
            for key in group[0]["reserve"]:
                diffs = [g["reserve"][key] - g[baseline][key] for g in group
                         if g["reserve"][key] is not None]
                if diffs:
                    output["paired"].append(dict(load=load, baseline=baseline, metric=key,
                        n=len(diffs), mean_delta=mean(diffs), low=min(diffs), high=max(diffs),
                        positive=sum(d > 0 for d in diffs), negative=sum(d < 0 for d in diffs)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=200)
    parser.add_argument("--loads", type=float, nargs="+", default=[0.7, 0.95])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if min(args.seeds, args.jobs) < 1 or not all(math.isfinite(v) and v > 0 for v in args.loads):
        parser.error("jobs, seeds, loads must be positive and finite")
    self_test()
    result = experiment(args.jobs, args.seeds, args.loads)
    print("followers policy  gang_start")
    for r in result["witness"]:
        print(f"{r['followers']:9} {r['policy']:7} {r['gang_start']:10}")
    print("load policy   util%   frag% wait95 slow95 gang95 gang_max")
    for row in result["summaries"]:
        cols = ("util_pct", "frag_pct", "wait_p95", "slowdown_p95", "gang_wait_p95", "gang_max")
        print(f"{row['load']:.2f} {row['policy']:7}", *(
            f"{row[k]:6.2f}" if row[k] is not None else "    NA" for k in cols))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")


if __name__ == "__main__":
    main()
