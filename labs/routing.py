"""Route Mooncake FAST'25 arrivals into serial prefill queues (modeled times)."""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from dataclasses import dataclass
import json
from itertools import groupby
from math import ceil
from pathlib import Path

if __package__:
    from .mooncake import BLOCK, FILES, Row, load
else:
    from mooncake import BLOCK, FILES, Row, load

POLICIES = ("rr", "shortest", "prefix", "cost")


@dataclass(frozen=True)
class Model:
    replicas: int = 3
    pages: int = 512
    fixed_us: int = 2000
    token_us: int = 30
    hit_us: int = 1
    slo_ms: int = 800

    def service(self, row, hits):
        return self.fixed_us + (row.length - hits) * self.token_us + hits * self.hit_us


@dataclass(frozen=True)
class Pending:
    row: Row
    arrival: int
    predicted_hits: int
    predicted_us: int


class Replica:
    def __init__(self, model):
        self.model = model
        self.cache = OrderedDict()
        self.active = None
        self.end = 0
        self.queue = deque()
        self.queued_us = 0
        self.count = 0
        self.waits = []
        self.times = []
        self.saved = 0
        self.gained = self.lost = 0

    def hits(self, row):
        total = 0
        for page in row.pages[:(row.length - 1) // BLOCK]:
            if page not in self.cache:
                break
            total += BLOCK
        return total

    def start(self, req, now):
        if self.active is not None or req.arrival > now:
            raise AssertionError("invalid dispatch")
        # Recheck at actual start. Predicted cache hits can disappear or grow.
        actual = self.hits(req.row)
        self.active = req.row
        self.end = now + self.model.service(req.row, actual)
        self.waits.append(now - req.arrival)
        self.times.append(self.end - req.arrival)
        self.saved += actual
        self.gained += max(0, actual - req.predicted_hits)
        self.lost += max(0, req.predicted_hits - actual)

    def assign(self, req):
        self.count += 1
        if self.active is None:
            self.start(req, req.arrival)
        else:
            self.queue.append(req)
            self.queued_us += req.predicted_us

    def advance(self, until=None):
        while self.active is not None and (until is None or self.end <= until):
            # A prefill makes its pages visible on completion, never at admission.
            for page in reversed(self.active.pages):
                self.cache[page] = None
                self.cache.move_to_end(page)
                if len(self.cache) > self.model.pages:
                    self.cache.popitem(last=False)
            self.active = None
            if self.queue:
                req = self.queue.popleft()
                self.queued_us -= req.predicted_us
                self.start(req, self.end)

    def depth(self):
        return len(self.queue) + int(self.active is not None)

    def backlog(self, now):
        return max(0, self.end - now) + self.queued_us


def pick(policy, pool, estimates, index):
    turn = index % len(pool)
    if policy == "rr":
        return turn

    def score(i):
        replica, candidate = pool[i], estimates[i]
        tie = (i - turn) % len(pool)
        if policy == "shortest":
            return replica.depth(), tie
        if policy == "prefix":
            return -candidate.predicted_hits, replica.depth(), tie
        if policy == "cost":
            return replica.backlog(candidate.arrival) + candidate.predicted_us, tie
        raise ValueError("unknown policy")

    return min(range(len(pool)), key=score)


def replay(rows, model, policy, speed=1):
    if (not rows or speed < 1 or min(model.replicas, model.token_us, model.slo_ms) <= 0
            or min(model.fixed_us, model.hit_us, model.pages) < 0):
        raise ValueError("invalid input")
    pool = [Replica(model) for _ in range(model.replicas)]
    last = -1
    for index, row in enumerate(rows):
        now = row.timestamp * 1000 // speed
        if now < last:
            raise ValueError("input must be time sorted")
        last = now
        estimates = []
        for replica in pool:
            replica.advance(now)
            hit = replica.hits(row)
            estimates.append(Pending(row, now, hit, model.service(row, hit)))
        i = pick(policy, pool, estimates, index)
        pool[i].assign(estimates[i])
    for replica in pool:
        replica.advance()
        if (replica.depth() or replica.queued_us or len(replica.times) != replica.count
                or len(replica.cache) > model.pages):
            raise AssertionError("drain or capacity violation")
    times = sorted(x for r in pool for x in r.times)
    waits = sorted(x for r in pool for x in r.waits)
    total = sum(row.length for row in rows)
    saved = sum(r.saved for r in pool)
    if len(times) != len(rows) or not 0 <= saved < total:
        raise AssertionError("request or token count mismatch")
    p95 = ceil(.95 * len(rows)) - 1
    excess = [max(0, t - 1000 * model.slo_ms) for t in times]
    return dict(policy=policy, speed=speed, replica_requests=[r.count for r in pool],
                token_reuse_pct=100 * saved / total, saved=saved,
                gained_tokens=sum(r.gained for r in pool), lost_tokens=sum(r.lost for r in pool),
                wait_p95_ms=waits[p95] / 1000, ttft_p95_ms=times[p95] / 1000,
                pass_pct=100 * excess.count(0) / len(times),
                mean_excess_ms=sum(excess) / (1000 * len(times)))


def self_test():
    # Each cold job takes 1025 us. Waiting jobs see writes and evictions.
    cfg = Model(1, 1, 0, 1, 0, 1)
    a, b = Row(0, 1025, (1, 2)), Row(0, 1025, (3, 4))
    m = replay([a, a], cfg, "rr")
    assert m["gained_tokens"] == 512 and m["saved"] == 512
    assert m["wait_p95_ms"] == 1.025 and m["ttft_p95_ms"] == 1.538
    late = Row(2, 1025, (1, 2))
    m = replay([a, b, late], cfg, "shortest")
    assert m["lost_tokens"] == 512 and m["saved"] == 0
    # Exact multiples retain one block. Completion at arrival is visible.
    exact = Row(0, 1024, (1, 2))
    m = replay([exact, Row(1, 1024, (1, 2))], Model(1, 2, 976, 1, 0, 2), "cost")
    assert m["saved"] == 512 and m["pass_pct"] == 50 and m["mean_excess_ms"] == 0.244
    m = replay([Row(0, 1000, (1,)), Row(1, 1000, (1,))], cfg, "rr")
    assert m["saved"] == 512 and m["gained_tokens"] == m["lost_tokens"] == 0
    assert replay([a, a], Model(1, 0), "prefix")["saved"] == 0
    # A hot replica saves 512 us but its queue costs 1024 us.
    servers = [Replica(cfg), Replica(cfg)]
    servers[0].cache[1] = None
    servers[0].assign(Pending(b, 0, 0, 1025))
    estimates = [Pending(a, 1, 512, 513), Pending(a, 1, 0, 1025)]
    assert pick("prefix", servers, estimates, 0) == 0
    assert pick("cost", servers, estimates, 0) == 1
    # Two independent replicas, no cache teleportation.
    assert replay([a, a], Model(2, 8), "rr")["saved"] == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace-dir", type=Path)
    p.add_argument("--json", type=Path)
    p.add_argument("--speed", type=int, nargs="+", default=[1, 2])
    for key, default in vars(Model()).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    args = p.parse_args()
    if not __debug__:
        p.error("remove -O to enable self-tests")
    if args.json and not args.trace_dir:
        p.error("--json requires --trace-dir")
    self_test()
    if not args.trace_dir:
        print("Synthetic tests passed. See docs/trace.md to obtain FAST'25 files.")
        return
    model = Model(**{key: getattr(args, key) for key in vars(Model())})
    output = {"model": vars(model), "speed": args.speed, "block": BLOCK, "traces": {}}
    for name, digest in FILES.items():
        rows = load(args.trace_dir / name)
        print(name, len(rows))
        print("speed policy    saved% wait95_ms ttft95_ms   pass%  excess_ms")
        results = []
        for speed in args.speed:
            for policy in POLICIES:
                r = replay(rows, model, policy, speed)
                results.append(r)
                print(f"{speed:5} {policy:8} {r['token_reuse_pct']:6.2f} {r['wait_p95_ms']:9.2f}"
                      f" {r['ttft_p95_ms']:9.2f} {r['pass_pct']:7.2f} {r['mean_excess_ms']:10.2f}")
        output["traces"][name] = dict(sha256=digest, requests=len(rows),
            unique_timestamps=len({r.timestamp for r in rows}),
            largest_batch=max(len(list(batch)) for _, batch in groupby(rows, key=lambda r: r.timestamp)),
            input_tokens=sum(r.length for r in rows), results=results)
    if args.json:
        args.json.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
