"""Engram-inspired conditional memory. Synthetic traffic, no actual device timing."""
import argparse
from collections import Counter, OrderedDict
import json
import math
from pathlib import Path
import random

DIM = 1280
MULT = (1000003, 2137841, 3177317)
STEPS = 32
LAUNCH_US = 4.0


def moduli(start, count):
    primes = []
    while len(primes) < count:
        if all(start % d for d in range(2, math.isqrt(start) + 1)):
            primes.append(start)
        start += 1
    return primes


def lookup(gram, primes):
    mixed = 0
    for token, factor in zip(reversed(gram), MULT):
        mixed ^= token * factor
    return tuple(mixed % p for p in primes)


def trace(seed, batch):
    """One newly observed token per sequence per step. Never mix sequences."""
    rng = random.Random(seed)
    history = [(0, 0)] * batch
    for step in range(STEPS):
        rows = []
        for i, (a, b) in enumerate(history):
            fresh = rng.randrange(1, 8193)
            token = 1 + (i + step) % 16 if i < batch // 2 else fresh
            rows.append(((b, token), (a, b, token)))
            history[i] = b, token
        yield rows


def simulate(stream, heads, start, cache_slots, gbps, window):
    primes = moduli(start, 2 * heads)
    width_bytes = 2 * DIM // (2 * heads)
    signatures = {}
    cache = OrderedDict()
    unique_counts, misses, stalls = [], [], []
    for batch in stream:
        active = {}
        for pair in batch:
            for order, gram in enumerate(pair):
                tables = primes[order * heads:(order + 1) * heads]
                signature = lookup(gram, tables)
                key = (order, gram)
                assert signatures.setdefault(key, signature) == signature
                for h, slot in enumerate(signature):
                    active[order, h, slot] = None
        # Snapshot hits before inserting anything. Model a separate step buffer.
        missing = sum(key not in cache for key in active)
        for key in active:
            cache[key] = None
            cache.move_to_end(key)
            if len(cache) > cache_slots:
                cache.popitem(last=False)
        transfer = LAUNCH_US + missing*width_bytes/(1000*gbps) if missing else 0
        unique_counts.append(len(active))
        misses.append(missing)
        stalls.append(max(0., transfer-window))
    counts = Counter((order, sig) for (order, _), sig in signatures.items())
    # Count excess distinct keys sharing a whole signature, not repeated observations.
    collisions = len(signatures) - len(counts)
    payload = max(misses) * width_bytes
    minimum = payload/(1000*(window-LAUNCH_US)) if window > LAUNCH_US else None
    return {"heads_per_order": heads, "moduli": primes, "row_bytes": width_bytes,
            "cache_slots": cache_slots, "distinct_grams": len(signatures),
            "signature_excess": collisions, "collision_fraction": collisions/len(signatures),
            "unique_lookups": sum(unique_counts), "host_lookups": sum(misses),
            "host_bytes": sum(misses)*width_bytes, "peak_bytes_per_step": payload,
            "required_GBps_for_zero_stall": minimum,
            "stall_steps": sum(s > 0 for s in stalls), "max_stall_us": max(stalls),
            "mean_stall_us": math.fsum(stalls)/len(stalls)}


def run(seed=23, batch=256, gbps=17., window=24.):
    if not (1 <= batch <= 2048 and math.isfinite(gbps) and gbps > 0
            and math.isfinite(window) and window >= 0):
        raise ValueError("use batch=1..2048, positive GB/s and nonnegative overlap window")
    assert lookup((7, 11), [257]) == (57,)
    stream = list(trace(seed, batch))
    cases = {}
    for heads, start, cache in [(1, 257, 0), (2, 257, 0), (4, 257, 0),
                                (4, 65537, 0), (4, 65537, 2048)]:
        key = f"h{heads}_from{start}_cache{cache}"
        cases[key] = simulate(stream, heads, start, cache, gbps, window)
    assert all(c["host_bytes"] <= STEPS*batch*DIM*2 for c in cases.values())
    large, cached = list(cases.values())[-2:]
    assert cached["host_lookups"] <= large["host_lookups"]
    assert cached["unique_lookups"] == large["unique_lookups"]
    assert cached["signature_excess"] == large["signature_excess"]
    if (seed, batch) == (23, 256):
        assert cases["h1_from257_cache0"]["signature_excess"] > cases["h2_from257_cache0"]["signature_excess"]
    if (seed, batch, gbps, window) == (23, 256, 17., 24.):
        assert large["stall_steps"] == 32 and cached["stall_steps"] == 3
        assert large["required_GBps_for_zero_stall"] == 18.432
    throughput = {}
    for name, base, host in [("4B", 9031.62, 8858.28), ("8B", 6315.52, 6140.02)]:
        throughput[name] = {"baseline": base, "offload": host,
                            "drop_pct": round(100*(1-host/base), 5)}
    return {"paper_table4_tok_s": throughput,
            "synthetic": {"seed": seed, "steps": STEPS, "batch": batch, "dim": DIM,
                          "GBps": gbps, "window_us": window, "launch_us": LAUNCH_US,
                          "raw_bytes_per_step": batch*DIM*2, "cases": cases}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--gbps", type=float, default=17., help="effective GB/s (decimal)")
    p.add_argument("--window-us", type=float, default=24.)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    report = run(a.seed, a.batch, a.gbps, a.window_us)
    for k, v in report["paper_table4_tok_s"].items():
        print(f"Table 4: {k} loss of throughput {v['drop_pct']:.3f}%")
    print("Simulation                 key excess   bytes/peak step   stall steps")
    for k, c in report["synthetic"]["cases"].items():
        print(f"{k:26} {c['signature_excess']:10} {c['peak_bytes_per_step']:16} {c['stall_steps']:13}")
    if a.json:
        a.json.parent.mkdir(exist_ok=True, parents=True)
        a.json.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
