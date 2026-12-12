"""FAST'25 Table 2 audit, followed by a hypothetical bandwidth sensitivity analysis."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path

# Name: expected SHA256, paper Table 2 [requests, mean input, mean output, cache ratio %]
TRACE = {
    "conversation": ("b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df", [12031, 12035, 343, 40]),
    "toolagent": ("48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71", [23608, 8596, 182, 59]),
    "synthetic": ("bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131", [3993, 15325, 149, 66]),
}
BLOCK = 512
# Aggregate counters from the pinned files. Each histogram index counts complete prefix blocks.
SNAPSHOT = {'conversation': [144793823, 4122048,
                  [10, 7391, 540, 337, 233, 202, 184, 165, 173, 178, 138, 146, 150, 112, 105, 100, 90,
                   92, 108, 59, 59, 58, 53, 53, 44, 48, 44, 53, 45, 57, 52, 39, 26, 26, 41, 37, 44, 35,
                   27, 21, 23, 17, 14, 18, 18, 19, 22, 26, 23, 22, 12, 22, 12, 19, 26, 19, 12, 13, 12, 7,
                   7, 9, 11, 10, 10, 7, 2, 6, 7, 2, 6, 3, 2, 4, 5, 4, 7, 3, 5, 5, 3, 2, 4, 2, 4, 2, 4, 1,
                   2, 4, 1, 2, 2, 1, 2, 2, 2, 6, 2, 5, 2, 4, 1, 1, 1, 2, 3, 1, 2, 1, 1, 3, 1, 0, 5, 2, 0,
                   3, 3, 2, 4, 0, 0, 1, 1, 1, 0, 2, 4, 4, 1, 3, 0, 0, 2, 3, 0, 0, 1, 0, 2, 2, 1, 2, 1,
                   12, 0, 0, 0, 0, 1, 1, 1, 0, 3, 0, 0, 0, 0, 2, 2, 1, 2, 1, 0, 1, 2, 0, 0, 0, 0, 0, 0,
                   0, 0, 0, 0, 1, 2, 2, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 2, 3, 0, 1, 2, 1, 0, 0, 0, 0, 0,
                   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                   2, 0, 0, 0, 2, 2, 0, 0, 0, 2]],
 'toolagent': [202940084, 4299817,
               [16, 6568, 512, 332, 225, 3534, 274, 158, 165, 172, 132, 137, 9102, 267, 142, 113, 88, 90,
                98, 57, 56, 54, 50, 56, 43, 46, 41, 49, 44, 54, 50, 35, 24, 25, 37, 35, 42, 31, 25, 20,
                21, 14, 14, 17, 17, 18, 21, 24, 19, 20, 12, 20, 10, 19, 25, 17, 11, 13, 12, 7, 7, 8, 11,
                10, 10, 7, 2, 6, 6, 2, 5, 3, 2, 3, 4, 4, 6, 3, 5, 4, 3, 2, 4, 2, 4, 2, 4, 1, 2, 3, 1, 2,
                2, 1, 2, 2, 2, 4, 2, 4, 2, 4, 1, 1, 1, 2, 3, 1, 2, 1, 1, 3, 1, 0, 5, 2, 0, 3, 3, 2, 4, 0,
                0, 1, 1, 1, 0, 2, 4, 4, 1, 3, 0, 0, 1, 2, 0, 0, 1, 0, 1, 1, 1, 2, 1, 11, 0, 0, 0, 0, 1,
                1, 1, 0, 3, 0, 0, 0, 0, 2, 1, 1, 2, 1, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 0,
                1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 2, 2, 0, 1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 1, 0, 0, 0,
                1]],
 'synthetic': [61194628, 595432,
               [2232, 13, 3, 1, 21, 116, 28, 59, 39, 37, 40, 33, 29, 23, 5, 23, 2, 20, 6, 5, 6, 47, 17,
                4, 0, 20, 22, 21, 27, 25, 35, 18, 25, 64, 49, 35, 35, 25, 20, 1, 3, 8, 6, 11, 25, 23, 15,
                1, 10, 21, 15, 11, 11, 4, 9, 14, 1, 7, 13, 18, 15, 21, 16, 4, 14, 19, 1, 4, 17, 22, 20,
                8, 22, 16, 38, 15, 30, 8, 15, 6, 1, 14, 14, 5, 4, 2, 2, 5, 0, 8, 0, 1, 2, 7, 4, 12, 5, 0,
                0, 8, 7, 13, 2, 1, 2, 2, 8, 16, 5, 6, 21, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 7, 0, 0, 0, 0, 0,
                0, 0, 12, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 8]]}


def count(rows):
    pages, histogram = set(), Counter()
    totals = [0, 0]
    for _, at_once in itertools.groupby(sorted(rows, key=lambda x: x["timestamp"]),
                                       key=lambda x: x["timestamp"]):
        pending = set()
        for row in at_once:
            n, ids = row["input_length"], row["hash_ids"]
            if n <= 0 or len(ids) != (n + BLOCK - 1) // BLOCK:
                raise ValueError("malformed block list")
            totals[0] += n
            totals[1] += row["output_length"]
            hits = 0
            for key in ids[:(n-1)//BLOCK]:
                if key not in pages:
                    break
                hits += 1
            histogram[hits] += 1
            pending.update(ids[:n//BLOCK])
        pages.update(pending)
    return totals + [[histogram[i] for i in range(max(histogram) + 1)]]


def load(directory, name):
    data = (directory / (name + "_trace.jsonl")).read_bytes()
    if hashlib.sha256(data).hexdigest() != TRACE[name][0]:
        raise ValueError(f"Unexpected input for {name}")
    return count([json.loads(line) for line in data.splitlines()])


def compare(hist, bandwidth, fixed_ms, local_ms):
    per_block = BLOCK * 128 * 1024 * 8 / (bandwidth * 1e6)
    # Only transfer non-empty prefixes. Strict ties go to local recomputation.
    rows = [(k, n, k * (local_ms - per_block) - fixed_ms)
            for k, n in enumerate(hist) if k and n]
    wins = sum(n for _, n, delta in rows if delta > 0)
    always = sum(n * delta for _, n, delta in rows)
    selective = sum(n * max(0, delta) for _, n, delta in rows)
    return dict(gbps=bandwidth, ms_per_block=round(per_block, 6),
                min_blocks=math.floor(fixed_ms / (local_ms - per_block)) + 1 if local_ms > per_block else None,
                beneficial=wins, always_ms_per_request=round(always / sum(hist), 4),
                selective_ms_per_request=round(selective / sum(hist), 4))


def run(trace_dir, fixed_ms, local_ms):
    results = {}
    for name, (_, table) in TRACE.items():
        snapshot = load(trace_dir, name) if trace_dir else SNAPSHOT[name]
        if snapshot != SNAPSHOT[name]:
            raise ValueError(f"{name}: replay differs from the checked-in counters")
        x, y, hist = snapshot
        n = sum(hist)
        if [n, round(x / n), round(y / n)] != table[:3]:
            raise ValueError(f"{name}: paper mismatch")
        hit = BLOCK * sum(i * h for i, h in enumerate(hist))
        results[name] = dict(table2=table, count=n, input_tokens=x, output_tokens=y,
                             mean_input=round(x/n, 4), mean_output=round(y/n, 4),
                             reuse_pct=round(100*hit/x, 4), nonempty=n-hist[0],
                             sweep=[compare(hist, b, fixed_ms, local_ms) for b in (24, 100, 200, 400)])
    return {"fixed_ms": fixed_ms, "local_ms_per_block": local_ms, "workloads": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace-dir", type=Path)
    p.add_argument("--fixed-ms", type=float, default=5.0)
    p.add_argument("--local-ms", type=float, default=6.0)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    if not (0 <= a.fixed_ms <= 1e6 and 0 < a.local_ms <= 1e6):
        p.error("require 0 <= fixed_ms <= 1e6, 0 < local_ms <= 1e6")
    r = run(a.trace_dir, a.fixed_ms, a.local_ms)
    print("verified trace files" if a.trace_dir else "offline aggregate counters")
    for name, record in r["workloads"].items():
        print(name, record["count"], record["mean_input"], record["mean_output"], record["reuse_pct"])
        print("Gb/s  min_blocks  beneficial  all_delta_ms  selective_delta_ms")
        for row in record["sweep"]:
            print(*(row[k] for k in ("gbps", "min_blocks", "beneficial",
                                     "always_ms_per_request", "selective_ms_per_request")))
    if a.json:
        with a.json.open("x", encoding="utf-8") as f:
            json.dump(r, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
