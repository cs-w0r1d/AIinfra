"""Count useful causal query/key pairs for three context-parallel layouts.

python3 labs/context.py --lengths 12 4 --ranks 2
The outer list in a partition is indexed by rank. Entries are global token IDs.
"""
import argparse
from bisect import bisect_left, bisect_right

LAYOUTS = ("contiguous", "zigzag", "document")


def partition(lengths, ranks, layout):
    """Pack consecutive documents without padding. Never drop a tail."""
    if not lengths or min(lengths) <= 0 or not 1 <= ranks <= sum(lengths) or layout not in LAYOUTS:
        raise ValueError("expected positive lengths and ranks, and a known layout")
    groups = [[] for _ in range(ranks)]
    start = 0
    for n in lengths if layout == "document" else [sum(lengths)]:
        chunks = ranks if layout == "contiguous" or ranks == 1 else 2 * ranks
        width, tail = divmod(n, chunks)
        if tail:
            raise ValueError(f"{layout}: length {n} is not divisible by {chunks}")
        for c in range(chunks):
            owner = c if c < ranks else chunks - 1 - c
            groups[owner].extend(range(start, start + width))
            start += width
    return groups


def work(lengths, ranks, layout):
    """Rows = query rank, columns = round (start locally, then receive from left)."""
    groups = partition(lengths, ranks, layout)
    starts = []
    for n in lengths:
        starts.extend([len(starts)] * n)
    rounds = []
    for rank, queries in enumerate(groups):
        counts = []
        for step in range(ranks):
            keys = groups[(rank - step) % ranks]
            # Each query sees only [document start, query], inclusive.
            counts.append(sum(bisect_right(keys, i) - bisect_left(keys, starts[i])
                              for i in queries))
        rounds.append(counts)
    return rounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[16])
    parser.add_argument("--ranks", type=int, default=2)
    args = parser.parse_args()
    for layout in LAYOUTS:
        try:
            rows = work(args.lengths, args.ranks, layout)
        except ValueError as err:
            parser.error(str(err))
        totals = list(map(sum, rows))
        barrier = sum(map(max, zip(*rows)))
        print(f"{layout:10} rounds={rows} pairs={totals} "
              f"peak/mean={max(totals)*args.ranks/sum(totals):.3f} "
              f"barrier={barrier}")


if __name__ == "__main__":
    main()
