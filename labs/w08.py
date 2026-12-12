"""Synthetic open-loop LLM serving replay. All times are modeled milliseconds."""
import argparse
import csv
import math
import random
from collections import deque
from dataclasses import dataclass, field
from statistics import mean


@dataclass(frozen=True)
class Request:
    rid: int
    arrival: float
    prompt: int
    output: int


@dataclass
class State:
    req: Request
    start: float
    consumed: int = 0
    tokens: list[float] = field(default_factory=list)


def traffic(count, rate, seed, long_share):
    rng = random.Random(seed)
    now = 0.0
    for i in range(count):
        if i:
            now += rng.expovariate(rate / 1000)
        prompt = 2048 if rng.random() < long_share else 128
        yield Request(i, now, prompt, rng.choice((16, 32, 64)))


def replay(requests, slots, chunk):
    """chunk=0 consumes a whole prompt. Otherwise, limit total prefill per step."""
    waiting, active, done = deque(requests), [], []
    now = 0.0
    while waiting or active:
        if not active:
            now = max(now, waiting[0].arrival)
        while waiting and waiting[0].arrival <= now and len(active) < slots:
            active.append(State(waiting.popleft(), now))
        decoders = [s for s in active if s.tokens]
        emit = decoders.copy()
        prefill = 0
        for s in active:
            if s.tokens:
                continue
            take = s.req.prompt - s.consumed
            if chunk:
                take = min(take, chunk - prefill)
            s.consumed += take
            prefill += take
            if s.consumed == s.req.prompt:
                emit.append(s)  # logits from the last prompt position give token 1
        # Calibrate with real mixed-step measurements before making predictions.
        now += 2.0 + 0.015 * prefill + 0.22 * len(decoders)
        for s in emit:
            s.tokens.append(now)
        survivors = []
        for s in active:
            if len(s.tokens) == s.req.output:
                done.append(s)
            else:
                survivors.append(s)
        active = survivors
    return sorted(done, key=lambda s: s.req.rid)


def measure(s, ttft_limit, tpot_limit):
    ts, r = s.tokens, s.req
    ttft = ts[0] - r.arrival
    tpot = (ts[-1] - ts[0]) / (len(ts) - 1) if len(ts) > 1 else 0.0
    return dict(id=r.rid, arrival=r.arrival, prompt=r.prompt, output=r.output,
                wait=s.start - r.arrival, ttft=ttft, tpot=tpot,
                max_gap=max((b-a for a, b in zip(ts, ts[1:])), default=0.0),
                e2e=ts[-1] - r.arrival, ok=int(ttft <= ttft_limit and tpot <= tpot_limit))


def percentile(values, q=0.95):
    return sorted(values)[math.ceil(q * len(values)) - 1]


def report(reqs, slots, chunk, ttft_limit, tpot_limit):
    states = replay(reqs, slots, chunk)
    assert [s.req for s in states] == reqs
    assert all(s.consumed == s.req.prompt and len(s.tokens) == s.req.output
               and s.tokens[0] > s.start >= s.req.arrival for s in states)
    rows = [measure(s, ttft_limit, tpot_limit) for s in states]
    duration = (max(s.tokens[-1] for s in states) - reqs[0].arrival) / 1000
    p95 = [percentile([r[k] for r in rows]) for k in ('wait', 'ttft', 'tpot', 'max_gap')]
    passed = sum(r['ok'] for r in rows)
    throughput = sum(r.output for r in reqs) / duration
    print(f'{chunk:5d}', *(f'{x:8.2f}' for x in p95),
          f'{throughput:9.1f} {passed/len(rows):7.1%} {passed/duration:8.2f}')
    return [dict(chunk=chunk, **r) for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n', type=int, default=1000)
    p.add_argument('--rate', type=float, default=20, help='offered requests/s')
    p.add_argument('--slots', type=int, default=16)
    p.add_argument('--chunks', type=int, nargs='+', default=[0, 128, 512])
    p.add_argument('--long-share', type=float, default=0.25)
    p.add_argument('--ttft', type=float, default=100)
    p.add_argument('--tpot', type=float, default=6)
    p.add_argument('--csv', help='write per-request metrics to this new path')
    a = p.parse_args()
    if (min(a.n, a.slots) < 1 or min(a.chunks) < 0 or not 0 <= a.long_share <= 1
            or not all(math.isfinite(x) and x > 0 for x in (a.rate, a.ttft, a.tpot))):
        p.error('expected positive limits, slots, n and rate, nonnegative chunks, share in [0,1]')
    reqs = list(traffic(a.n, a.rate, a.seed, a.long_share))
    print(f'n={a.n} rate={a.rate} slots={a.slots} seed={a.seed} '
          f'avg_prompt={mean(r.prompt for r in reqs):.1f} SLO={a.ttft}/{a.tpot}ms')
    print('chunk   wait95   ttft95   tpot95 maxgap95 out_tok/s    pass good_r/s')
    rows = []
    for chunk in a.chunks:
        rows.extend(report(reqs, a.slots, chunk, a.ttft, a.tpot))
    if a.csv:
        with open(a.csv, 'x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
