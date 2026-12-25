"""Compare expanded and absorbed MLA on identical queries. CPU, standard library."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import random

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]


@dataclass(frozen=True)
class Head:
    key: Matrix      # P x C
    value: Matrix    # V x C


@dataclass(frozen=True)
class Entry:
    latent: Vector   # C, shared by all heads, after normalization
    rotary: Vector   # R, shared key after rotation


def dot(x: Vector, y: Vector) -> float:
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def project(matrix: Matrix, x: Vector) -> Vector:
    return tuple(dot(row, x) for row in matrix)


def rotate(x: Vector, position: int) -> Vector:
    """Adjacent-coordinate RoPE with base 10000."""
    if not x or len(x) % 2:
        raise ValueError("rotary width must be positive and even")
    out = []
    for i in range(0, len(x), 2):
        angle = position / 10000 ** (i / len(x))
        c, s = math.cos(angle), math.sin(angle)
        out.extend((x[i] * c - x[i + 1] * s, x[i] * s + x[i + 1] * c))
    return tuple(out)


def mix(scores: Vector, values: Matrix) -> Vector:
    peak = max(scores)
    weights = tuple(math.exp(x - peak) for x in scores)
    total = math.fsum(weights)
    return tuple(dot(weights, column) / total for column in zip(*values, strict=True))


def expanded(head: Head, q: Vector, qr: Vector, cache: list[Entry]) -> Vector:
    """Reference: form each full K and V, per head."""
    query = q + qr
    keys = [project(head.key, row.latent) + row.rotary for row in cache]
    values = tuple(project(head.value, row.latent) for row in cache)
    scores = tuple(dot(query, k) / math.sqrt(len(query)) for k in keys)
    return mix(scores, values)


def absorbed(head: Head, q: Vector, qr: Vector, cache: list[Entry],
             *, wrong_scale: bool = False) -> Vector:
    """Shift the K projection onto q and defer the V projection until after attention."""
    qc = project(tuple(zip(*head.key, strict=True)), q)
    scale_dim = len(qc if wrong_scale else q) + len(qr)
    scores = tuple((dot(qc, row.latent) + dot(qr, row.rotary)) / math.sqrt(scale_dim)
                   for row in cache)
    latent_out = mix(scores, tuple(row.latent for row in cache))
    return project(head.value, latent_out)


def compare(length: int = 8, latent: int = 5, seed: int = 336) -> dict[str, float]:
    """Max output errors over all causal prefixes and three heads."""
    if length <= 0 or latent <= 0:
        raise ValueError("length and latent width must be positive")
    rng = random.Random(seed)

    def vector(n):
        return tuple(rng.uniform(-1, 1) for _ in range(n))

    heads = [Head(tuple(vector(latent) for _ in range(2)),
                  tuple(vector(latent) for _ in range(3))) for _ in range(3)]
    cache = []
    error = {"absorbed": 0.0, "wrong_scale": 0.0}
    for position in range(length):
        cache.append(Entry(vector(latent), rotate(vector(2), position)))
        for head in heads:
            q, qr = vector(2), rotate(vector(2), position)
            reference = expanded(head, q, qr, cache)
            for path in error:
                out = absorbed(head, q, qr, cache, wrong_scale=path == "wrong_scale")
                for x, y in zip(reference, out, strict=True):
                    gap = abs(x - y)
                    if not math.isfinite(gap):
                        raise ArithmeticError("non-finite output")
                    error[path] = max(error[path], gap)
    return error


def cache_bytes(tp: int, tokens: int = 8192) -> tuple[int, int]:
    """Per rank, V3 671B backbone dimensions, BF16, no padding or context sharding."""
    if tp <= 0 or 128 % tp or tokens <= 0:
        raise ValueError("tp must divide 128 and token count must be positive")
    layer_bytes = 61 * tokens * 2
    return layer_bytes * (128 // tp) * (128 + 64 + 128), layer_bytes * (512 + 64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=8, help="toy sequence length")
    parser.add_argument("--latent", type=int, default=5, help="toy latent width")
    parser.add_argument("--tp", type=int, default=8, help="V3 capacity model only")
    args = parser.parse_args()
    if not 1 <= args.length <= 128 or not 1 <= args.latent <= 64:
        parser.error("use length 1..128 and latent 1..64")
    try:
        full, compressed = cache_bytes(args.tp)
    except ValueError as exc:
        parser.error(str(exc))
    for path, gap in compare(args.length, args.latent).items():
        print(f"toy max_abs_error {path}={gap:.6g}")
    print(f"V3 BF16 8192 tokens TP={args.tp}, MiB/rank: "
          f"expanded={full / 2**20:g} latent={compressed / 2**20:g}")


if __name__ == "__main__":
    main()
