"""Cross-layer top-k reuse on a fixed decode trace. CPU, standard library."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math

Vector = tuple[float, ...]


@dataclass(frozen=True)
class Layer:
    # Same request, same query position. The indexer and attention scores differ.
    index: Vector
    logits: Vector
    values: Vector

    def __post_init__(self):
        if not self.index or not len(self.index) == len(self.logits) == len(self.values):
            raise ValueError("expected three equal nonempty rows")
        if not all(map(math.isfinite, self.index + self.logits + self.values)):
            raise ValueError("non-finite input")


@dataclass(frozen=True)
class Audit:
    overlap: float
    tv: float
    error: float
    bound: float


def topk(layer: Layer, k: int) -> tuple[int, ...]:
    """Only visible tokens are in the trace. Break ties by logical position."""
    if k <= 0:
        raise ValueError("k must be positive")
    return tuple(sorted(range(len(layer.index)), key=lambda i: -layer.index[i])[:k])


def distribution(logits: Vector, selected: tuple[int, ...]) -> Vector:
    """Scatter to the full row for an offline audit, not a sparse GPU kernel."""
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("empty or duplicate selection")
    if min(selected) < 0 or max(selected) >= len(logits):
        raise ValueError("index outside visible history")
    peak = max(logits[i] for i in selected)
    row = [0.] * len(logits)
    for i in selected:
        row[i] = math.exp(logits[i] - peak)
    total = math.fsum(row)
    return tuple(x / total for x in row)


def audit(layer: Layer, source: Layer, k: int) -> Audit:
    """Use source indices with this layer's own logits AND values."""
    if len(layer.index) != len(source.index):
        raise ValueError("different visible lengths")
    fresh, shared = topk(layer, k), topk(source, k)
    p = distribution(layer.logits, fresh)
    q = distribution(layer.logits, shared)
    delta = tuple(a - b for a, b in zip(p, q, strict=True))
    tv = math.fsum(map(abs, delta)) / 2
    error = abs(math.fsum(d * v for d, v in zip(delta, layer.values, strict=True)))
    return Audit(len(set(fresh) & set(shared)) / len(fresh), tv, error,
                 tv * (max(layer.values) - min(layer.values)))


def check_pattern(pattern: str, length: int) -> None:
    if not pattern.startswith("F") or len(pattern) != length or set(pattern) - set("FS"):
        raise ValueError("expected one F/S per layer, starting with F")


def replay(trace: list[Layer], pattern: str, k: int) -> list[Audit]:
    check_pattern(pattern, len(trace))
    result = []
    for layer, mode in zip(trace, pattern, strict=True):
        if mode == "F":
            source = layer
        result.append(audit(layer, source, k))
    return result


def plan(trace: list[Layer], k: int, limit: float) -> str:
    """Minimum F count with a per-layer error limit, assuming frozen layer inputs."""
    if not trace or not math.isfinite(limit) or limit < 0:
        raise ValueError("expected a trace and a finite nonnegative error limit")
    n = len(trace)
    cost = [0] + [n + 1] * n
    parent = [-1] * (n + 1)
    for start in range(n):
        for end in range(start, n):
            if audit(trace[end], trace[start], k).error > limit:
                break  # All longer segments would include this violation.
            if cost[start] + 1 < cost[end + 1]:
                cost[end + 1] = cost[start] + 1
                parent[end + 1] = start
    pattern = ["S"] * n
    while n:
        n = parent[n]
        pattern[n] = "F"
    return "".join(pattern)


def speedup(pattern: str, index_share: float, overhead: float) -> float:
    """Relative time model. overhead is incremental time / baseline step time."""
    if not 0 <= index_share <= 1 or not math.isfinite(overhead) or overhead < 0:
        raise ValueError("expected index share in [0,1] and finite overhead >= 0")
    check_pattern(pattern, len(pattern))
    if "S" not in pattern:
        return 1.0
    kept = pattern.count("F") / len(pattern)
    return 1 / (1 - index_share + index_share * kept + overhead)


def example(spike: float = 12) -> list[Layer]:
    """Eight scalar-value layers, two changes in the fourth selected token."""
    if not math.isfinite(spike) or spike <= 0:
        raise ValueError("spike must be finite and positive")
    result = []
    for target in (3, 4, 4, 4, 5, 5, 5, 5):
        index = [4., 3., 2., 0., 0., 0., 0., 0.]
        index[target] = 1.
        logits = [0.] * 8
        logits[target] = math.log(.03 if target == 4 else spike)
        values = [-1.] * 8
        values[target] = 1.
        result.append(Layer(tuple(index), tuple(logits), tuple(values)))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="FFSSSSSS", help="eight F/S flags")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--spike", type=float, default=12., help="relative softmax weight")
    parser.add_argument("--limit", type=float, default=.05, help="per-layer error limit")
    parser.add_argument("--index-share", type=float, default=.5)
    parser.add_argument("--overhead", type=float, default=.03)
    args = parser.parse_args()
    try:
        trace = example(args.spike)
        rows = replay(trace, args.pattern, args.k)
        best = plan(trace, args.k, args.limit)
        print("layer mode overlap       TV    error    bound")
        for i, row in enumerate(rows):
            print(f"{i:5} {args.pattern[i]:>4} {row.overlap:7.3f} {row.tv:8.4f} "
                  f"{row.error:8.4f} {row.bound:8.4f}")
        for label, pattern in (("input", args.pattern), ("plan", best)):
            gap = max(r.error for r in replay(trace, pattern, args.k))
            ratio = speedup(pattern, args.index_share, args.overhead)
            print(f"{label} {pattern} max_error={gap:.6g} modeled_speedup={ratio:.4f}")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
