"""Causal MHA on idealized SMs. One KV tile per tick, independent of cache hits."""
import argparse
from collections import OrderedDict
from dataclasses import dataclass

# K and V together, each with 128 BF16 tokens of width 128.
KV_KIB = 2 * 128 * 128 * 2 // 1024
ORDERS = ("short", "global", "section")


def section_width(blocks, cache_blocks):
    """Power-of-two head count, falling back to one if a head does not fit."""
    if blocks < 1 or cache_blocks < 0:
        raise ValueError("require positive blocks and nonnegative cache capacity")
    fit = max(1, cache_blocks // blocks)
    return 1 << (fit.bit_length() - 1)


def tiles(heads, blocks, order, width):
    """Yield (head, query block) in dispatch order. All IDs start at zero."""
    if min(heads, blocks, width) < 1 or order not in ORDERS:
        raise ValueError("invalid grid or order")
    if order == "short":
        for h in range(heads):
            for q in range(blocks):
                yield h, q
    else:
        if order == "global":
            width = heads
        for start in range(0, heads, width):
            for q in reversed(range(blocks)):
                for h in range(start, min(start + width, heads)):
                    yield h, q


@dataclass(frozen=True)
class Schedule:
    ticks: int
    busy: tuple[int, ...]
    misses: int

    @property
    def idle(self):
        return self.ticks * len(self.busy) - sum(self.busy)


def simulate(heads, blocks, sms, cache_kib, order):
    """Issue in SM ID order within a tick. Model one work tile per SM at a time."""
    if sms < 1 or cache_kib < 0:
        raise ValueError("require positive SM count and nonnegative cache capacity")
    capacity = cache_kib // KV_KIB
    queue = tiles(heads, blocks, order, section_width(blocks, capacity))
    cache = OrderedDict()
    busy = [0] * sms
    # A worker's state is (head, next KV block), consumed in descending order.
    workers = [None] * sms
    ticks = misses = 0
    while True:
        active = False
        for sm, task in enumerate(workers):
            if task is None:
                task = next(queue, None)
                if task is None:
                    continue
            active = True
            head, key = task
            busy[sm] += 1
            if task in cache:
                cache.move_to_end(task)
            else:
                misses += 1
                cache[task] = None
                if len(cache) > capacity:
                    cache.popitem(last=False)
            workers[sm] = (head, key - 1) if key else None
        if not active:
            return Schedule(ticks, tuple(busy), misses)
        ticks += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=8, help="128-token blocks per head")
    parser.add_argument("--sms", type=int, default=3)
    parser.add_argument("--cache-kib", type=int, default=1024, help="L2 budget for KV only")
    parser.add_argument("--trace", action="store_true", help="show dispatch order and SM loads")
    args = parser.parse_args()
    h, n, p, cache = args.heads, args.blocks, args.sms, args.cache_kib
    if min(h, n, p) < 1 or cache < 0:
        parser.error("heads, blocks and sms must be positive, cache-kib nonnegative")
    work = h * n * (n + 1) // 2
    width = section_width(n, cache // KV_KIB)
    lower = max(n, (work + p - 1) // p)
    print(f"work={work} lower_bound={lower} KV_tile_KiB={KV_KIB} section_width={width}")
    print("order   ticks  idle  busy_fraction  KV_misses")
    for order in ORDERS:
        result = simulate(h, n, p, cache, order)
        fraction = work / (result.ticks * p)
        print(f"{order:7} {result.ticks:5} {result.idle:5} {fraction:14.3f} {result.misses:10}")
        if args.trace:
            print("  dispatch:", " ".join(f"h{i}q{j}" for i, j in tiles(h, n, order, width)))
            print("  SM busy:", result.busy)


if __name__ == "__main__":
    main()
