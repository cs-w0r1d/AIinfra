"""Replay anonymized FAST'25 traces against a prefix page cache, offline."""
import argparse
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

BLOCK = 512
FILES = {
    "conversation_trace.jsonl": "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    "toolagent_trace.jsonl": "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
}


@dataclass(frozen=True)
class Row:
    timestamp: int
    length: int
    pages: tuple[int, ...]  # only complete input blocks


def load(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FILES[path.name]:
        raise ValueError(f"{path.name}: expected FAST'25 snapshot checksum mismatch")
    rows = []
    parent = {}
    for line in raw.splitlines():
        r = json.loads(line)
        n, ids = r["input_length"], r["hash_ids"]
        if n <= 0 or len(ids) != (n + BLOCK - 1) // BLOCK:
            raise ValueError("unexpected page count")
        # A remapped prefix ID should not have two different parent prefixes.
        prev = None
        for page in ids:
            if parent.setdefault(page, prev) != prev:
                raise ValueError("ambiguous prefix ID")
            prev = page
        rows.append(Row(r["timestamp"], n, tuple(ids[:n // BLOCK])))
    return sorted(rows, key=lambda r: r.timestamp)


def replay(rows, capacity):
    """Count requests with any hit, tokens reused and evictions. None = unlimited."""
    cache = OrderedDict()
    requests = tokens = evictions = 0
    for _, group in groupby(rows, key=lambda r: r.timestamp):
        batch = list(group)
        # All queries arriving in this millisecond see the previous snapshot.
        for r in batch:
            hit = 0
            for page in r.pages[:(r.length - 1) // BLOCK]:
                if page not in cache:
                    break
                hit += BLOCK
            requests += hit > 0
            tokens += hit
        if capacity == 0:
            continue
        # Within a request, touch the root last to protect reusable ancestors.
        for r in batch:
            for page in reversed(r.pages):
                cache[page] = None
                cache.move_to_end(page)
                if capacity is not None and len(cache) > capacity:
                    cache.popitem(last=False)
                    evictions += 1
    return requests, tokens, evictions


def self_test():
    x = [Row(0, 1025, (1, 2)), Row(0, 1025, (1, 3)),
         Row(1, 1024, (1, 2)), Row(2, 1025, (1, 2))]
    # Simultaneous arrivals do not help each other. Exact multiples retain a
    # final block for logits. A one-page cache holds the common ancestor.
    assert replay(x, 0) == (0, 0, 0)
    assert replay(x, 1)[:2] == (2, 1024)
    assert replay(x, None) == (2, 1536, 0)
    assert replay([Row(0, 511, ()), Row(1, 511, ())], 8) == (0, 0, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, help="directory with both pinned JSONL files")
    parser.add_argument("--pages", type=int, nargs="+", default=[128, 1024, 8192])
    args = parser.parse_args()
    if min(args.pages) <= 0:
        parser.error("page counts must be positive")
    if not __debug__:
        parser.error("remove -O to enable self-tests")
    self_test()
    if not args.trace_dir:
        print("Synthetic self-test OK. For FAST'25 data, see docs/trace.md and pass --trace-dir.")
        return
    for name in FILES:
        rows = load(args.trace_dir / name)
        total = sum(r.length for r in rows)
        print(name, f"requests={len(rows)} input_tokens={total}")
        print("pages  req_hit_pct  token_hit_pct  reused_tokens  remaining_tokens  evictions")
        for capacity in [0, *args.pages, None]:
            hits, saved, evictions = replay(rows, capacity)
            label = "all" if capacity is None else str(capacity)
            print(f"{label:>5}"
                  f"{100*hits/len(rows):13.2f}{100*saved/total:15.2f}"
                  f"{saved:15d}{total - saved:18d}{evictions:11d}")


if __name__ == "__main__":
    main()
