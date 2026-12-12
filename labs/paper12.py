"""QLoRA lesson. NF4 payload, adapter training and an audit of released ratings."""
import argparse
import hashlib
import json
from math import fsum, sqrt
from pathlib import Path
import random
from statistics import fmean
import urllib.request

REV = "7f4e95a68dc076bea9b3a413d2b512eca6d004e5"
ROOT = f"https://raw.githubusercontent.com/artidoro/qlora/{REV}/eval/ratings-gpt4/vicuna/relative-gpt-3.5/"
NAME = "65b-guanaco-vicuna-generations-topp0.9-temp0.7"
FILES = (NAME + "-vs-gpt-3.5-gpt4-reviewer.jsonl", "gpt-3.5-vs-" + NAME + "-gpt4-reviewer.jsonl")
HASHES = ("fc20285c36ffd1b4f4ac0955d87d81cdf09dd1df5693e2493835a0273bb57d1a",
          "f291f05e43fd18745afaacf42978df176c46f4a6f8b80270c427de8545ae3506")
# Per ten consecutive questions, in answer-slot order, from the two files above.
TOTALS = [[[87, 86, 86, 88, 82, 83, 85, 90], [88.5, 88, 89, 89, 70.5, 84, 71.5, 83.5]],
          [[89, 85, 86, 88, 77, 89, 79, 88], [78.5, 85, 83, 80, 82, 79.5, 89, 91]]]


def ratings(verify):
    if verify:
        paired = []
        for name, digest, expected in zip(FILES, HASHES, TOTALS, strict=True):
            with urllib.request.urlopen(ROOT + name, timeout=30) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Published data changed")
            rows = [json.loads(line) for line in raw.splitlines()]
            assert len(rows) == len({r["question_id"] for r in rows}) == 80
            sums = [[fsum(r["score"][j] for r in rows[i:i+10]) for i in range(0, 80, 10)]
                    for j in (0, 1)]
            assert sums == expected
            paired.append(rows)
        for a, b in zip(*paired, strict=True):
            assert a["question_id"] == b["question_id"]
            assert (a["answer1_id"], a["answer2_id"]) == (b["answer2_id"], b["answer1_id"])
    (g1, c2), (c1, g2) = [[sum(slot) for slot in group] for group in TOTALS]
    return dict(files=[ROOT + n for n in FILES], sha256=HASHES, ten_row_subtotals=TOTALS,
                guanaco_first=[g1, c2], guanaco_second=[g2, c1],
                ratios=[g1/c2, g2/c1], pooled_ratio=(g1+g2)/(c1+c2))


def payload(n):
    blocks = (n + 63) // 64
    scales = (blocks + 255) // 256
    codes = (n + 1) // 2
    nested = codes + blocks + 4 * scales + 4
    return dict(weights=n, codes_bytes=codes, blocks=blocks, second_level_blocks=scales,
                plain_bytes=codes + 4 * blocks, nested_bytes=nested, nested_bits_per_weight=8*nested/n)


# Rounded values of get_4bit_type("nf4") in bitsandbytes 0.43.3.
NF4 = (-1., -.69619280, -.52507305, -.39491749, -.28444138, -.18477343, -.09105004,
       0., .07958030, .16093020, .24611230, .33791524, .44070983, .56261700, .72295684, 1.)


def dynamic_map():
    # Each successive decimal range gets twice as many midpoint bins.
    values = [0., 1.]
    for i in range(7):
        for j in range(2**i):
            midpoint = (0.1 + 0.9 * (j + .5) / 2**i) * 10**(i-6)
            values.extend((midpoint, -midpoint))
    return sorted(values)


def nearest(value, table):
    return min(range(len(table)), key=lambda j: abs(value - table[j]))


def nf4(weights):
    """Blockwise NF4 with mean-centered dynamic 8-bit scales, using Python floats."""
    scales, indices = [], []
    for start in range(0, len(weights), 64):
        block = weights[start:start+64]
        s = max(map(abs, block))
        scales.append(s)
        indices.extend(nearest(v / (s or 1), NF4) for v in block)
    # Classroom byte layout. Padding in the last low nibble is discarded.
    packed = bytes(16*t + u for t, u in zip(indices[::2], indices[1::2] + [0]))
    recovered = [t for byte in packed for t in (byte >> 4, byte & 15)][:len(weights)]
    assert recovered == indices
    table = dynamic_map()
    center = fmean(scales)
    nested = []
    for start in range(0, len(scales), 256):
        group = [s - center for s in scales[start:start+256]]
        peak = max(map(abs, group))
        nested.extend(center + peak*table[nearest(s/(peak or 1), table)] for s in group)
    return [[NF4[t]*sizes[i//64] for i, t in enumerate(recovered)] for sizes in (scales, nested)]


def transpose(w):
    return list(zip(*w, strict=True))


def mul(a, b):
    cols = transpose(b)
    return [[fsum(x*y for x, y in zip(row, col, strict=True)) for col in cols] for row in a]


def axpy(a, b, scale=1.):
    return [[x + scale*y for x, y in zip(u, v, strict=True)] for u, v in zip(a, b, strict=True)]


def sqnorm(w):
    return fsum(v*v for row in w for v in row)


def train(frozen, target, rank, dead=False):
    """All 16 unit vectors as inputs. Columns are their output predictions."""
    rng = random.Random(42)
    n = len(frozen)
    a = [[0. if dead else rng.uniform(-.2, .2) for _ in range(n)] for _ in range(rank)]
    b = [[0.]*rank for _ in range(n)]
    loss = {}
    for step in range(161):
        error = axpy(axpy(frozen, mul(b, a)), target, -1)
        if step in (0, 1, 10, 40, 160):
            loss[step] = .5 * sqnorm(error)
        if step == 160:
            break
        # Gradients use the same pre-update parameters.
        ga = mul(transpose(b), error)
        gb = mul(error, transpose(a))
        if step == 0:
            assert sqnorm(ga) == 0 and (sqnorm(gb) == 0) == dead
        a, b = axpy(a, ga, -.4), axpy(b, gb, -.4)
    return dict(rank=rank, trainable_params=2*rank*n, zero_both=dead, loss=loss)


def experiment():
    rng = random.Random(12)
    raw = [rng.gauss(0, .1) for _ in range(16*16)]
    simple, decoded = nf4(raw)
    original = [raw[i:i+16] for i in range(0, 256, 16)]
    frozen = tuple(tuple(decoded[i:i+16]) for i in range(0, 256, 16))
    delta = [[(1., .8, .6, .4)[i] if i == j and i < 4 else 0. for j in range(16)] for i in range(16)]
    target = axpy(frozen, delta)
    runs = {
        "rank1": train(frozen, target, 1),
        "rank4": train(frozen, target, 4),
        "zero_init": train(frozen, target, 4, dead=True),
        "original_plus_delta": train(frozen, axpy(original, delta), 4),
    }
    optimum = .5 * (.8**2 + .6**2 + .4**2)
    assert abs(runs["rank1"]["loss"][160] - optimum) < 1e-8
    assert runs["rank4"]["loss"][160] < 1e-10
    assert runs["zero_init"]["loss"][0] == runs["zero_init"]["loss"][160]
    assert [v for row in frozen for v in row] == decoded
    return dict(seed=12, initialization_seed=42, learning_rate=.4, rank1_lower_bound=optimum,
                rms_error={name: sqrt(fmean((u-v)**2 for u, v in zip(raw, w, strict=True)))
                           for name, w in (("nf4", simple), ("nested", decoded))}, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="create a new report")
    parser.add_argument("--verify-ratings", action="store_true", help="fetch and verify the two pinned JSONL files")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O for numerical checks")
    assert len(dynamic_map()) == 256 and nf4([0.] * 65) == [[0.] * 65] * 2
    assert nf4([1.] * 64 * 257)[1] == [1.] * 64 * 257
    report = dict(ratings=ratings(args.verify_ratings), training=experiment(),
                  payload=[payload(n) for n in (64, 256, 16384, 65_000_000_000)])
    print("Guanaco/GPT-3.5, ratio of pooled scores:", round(report["ratings"]["pooled_ratio"], 6))
    for row in report["payload"]:
        print(f"{row['weights']:>12} weights  NF4={row['plain_bytes']} B  nested={row['nested_bytes']} B")
    for name, item in report["training"]["runs"].items():
        print(f"{name:>20}  {item['loss'][0]:.6g} -> {item['loss'][160]:.6g}")
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
