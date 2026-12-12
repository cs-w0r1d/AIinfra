"""Offline arithmetic for NCCL test rows and a finite prefetch queue (Python 3.11+)."""

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite


def bandwidth(op: str, ranks: int, size_bytes: int, time_us: float) -> tuple[float, float]:
    """Use the total size column, not the local shard's byte count."""
    if op not in ("all_reduce", "all_gather", "reduce_scatter"):
        raise ValueError("unknown collective")
    if ranks < 2 or size_bytes <= 0 or not isfinite(time_us) or time_us <= 0:
        raise ValueError("need >=2 ranks, positive bytes and a finite positive time")
    algbw = size_bytes / (time_us * 1000)  # bytes/us to decimal GB/s
    phases = 2 if op == "all_reduce" else 1
    return algbw, algbw * phases * (ranks - 1) / ranks


@dataclass(frozen=True)
class Batch:
    shard: int
    hit: bool
    read_start: int
    ready: int
    compute_start: int
    done: int
    idle: int


# Distinct sample ranges, four batches per visit to a shard, two passes over four shards.
VISITS = tuple(i // 4 % 4 for i in range(32))


def simulate(shards=VISITS, *, cache=4, depth=2, compute_ms=10, miss_ms=30, hit_ms=2,
             busy_at=100, busy_ms=0) -> list[Batch]:
    """One serial reader, one consumer, equal-sized shards, LRU and one I/O blackout.

    depth counts batches being read or ready, excluding the one in compute.
    A blackout pauses the reader, including any in-flight read, but not compute.
    """
    if min(cache, busy_at, busy_ms) < 0 or min(depth, compute_ms, miss_ms, hit_ms) < 1:
        raise ValueError("depth and service times must be positive; other inputs must be nonnegative")
    local = OrderedDict()
    rows = []
    reader_free = consumer_free = 0
    for i, shard in enumerate(shards):
        # Batch i-depth frees one queue slot when compute starts, not when it finishes.
        slot_free = rows[i - depth].compute_start if i >= depth else 0
        start = max(slot_free, reader_free)
        if busy_at <= start < busy_at + busy_ms:
            start = busy_at + busy_ms
        hit = shard in local
        ready = start + (hit_ms if hit else miss_ms)
        if start < busy_at < ready:
            ready += busy_ms
        if cache:
            local[shard] = None
            local.move_to_end(shard)
            if len(local) > cache:
                local.popitem(last=False)
        compute = max(consumer_free, ready)
        done = compute + compute_ms
        rows.append(Batch(shard, hit, start, ready, compute, done, compute - consumer_free))
        reader_free, consumer_free = ready, done
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    network = commands.add_parser("nccl", help="recalculate a row in decimal GB/s")
    network.add_argument("--op", choices=("all_reduce", "all_gather", "reduce_scatter"), default="all_reduce")
    network.add_argument("--ranks", type=int, default=8)
    network.add_argument("--bytes", type=int, default=128 * 2**20, dest="size_bytes", help="size column")
    network.add_argument("--us", type=float, default=8192, dest="time_us", help="operation time in microseconds")
    data = commands.add_parser("feed", help="simulate 32 batches (milliseconds)")
    data.add_argument("--cache", type=int, default=4, help="capacity in shards, zero disables cache")
    data.add_argument("--depth", type=int, default=2, help="prefetch slots, including in-flight reads")
    data.add_argument("--compute-ms", type=int, default=10)
    data.add_argument("--miss-ms", type=int, default=30)
    data.add_argument("--hit-ms", type=int, default=2)
    data.add_argument("--busy-at", type=int, default=100, help="start of a single reader blackout")
    data.add_argument("--busy-ms", type=int, default=0, help="reader blackout duration")
    data.add_argument("--trace", action="store_true")
    args = vars(parser.parse_args())
    try:
        if args.pop("mode") == "nccl":
            algbw, busbw = bandwidth(**args)
            print(f"calculated algbw={algbw:.6f} GB/s busbw={busbw:.6f} GB/s")
            return
        trace = args.pop("trace")
        rows = simulate(**args)
    except ValueError as exc:
        parser.error(str(exc))
    if trace:
        print("batch shard hit read_start ready compute_start done idle (ms)")
        for i, row in enumerate(rows):
            print(i, row.shard, int(row.hit), row.read_start, row.ready, row.compute_start, row.done, row.idle)
    idle = sum(r.idle for r in rows)
    print(f"simulated batches={len(rows)} hits={sum(r.hit for r in rows)} "
          f"total_ms={rows[-1].done} idle_ms={idle} startup_ms={rows[0].idle} "
          f"later_idle_ms={idle - rows[0].idle}")


if __name__ == "__main__":
    main()
