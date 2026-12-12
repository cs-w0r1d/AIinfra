"""Recalculate three ICML tables and test two isolated quantization mechanisms."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import median, fmean

SQ = "https://raw.githubusercontent.com/mlresearch/v202/gh-pages/xiao23c/xiao23c.pdf"
QUIP = "https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf"


def audit():
    # Percent accuracies in Table 3. The WikiText perplexity column is separate.
    fp = [74.7, 59.3, 79.7, 72.6, 34.0, 59.9, 88.0]
    o3 = [74.6, 58.9, 79.7, 71.2, 33.4, 59.9, 90.0]
    latency = {"fp16": 343., "o1": 246.7, "o2": 240.2, "o3": 227.6}
    rht, rfft = [8.22, 6.06, 4.16], [8.30, 6.08, 4.17]
    return {
        "SmoothQuant_table3": {
            "pdf": SQ + "#page=6", "model": "OPT-175B",
            "tasks": ["LAMBADA", "HellaSwag", "PIQA", "WinoGrande", "OpenBookQA", "RTE", "COPA"],
            "fp16_pct": fp, "o3_pct": o3, "fp16_mean_pct": fmean(fp), "o3_mean_pct": fmean(o3),
            "delta_pp": fmean(o3) - fmean(fp), "wiki_ppl": {"fp16": 10.99, "o3": 11.17}},
        "SmoothQuant_table10": {
            "pdf": SQ + "#page=9", "model": "OPT-30B", "batch": 4, "length": 256,
            "latency_ms": latency, "fp16_over_o3": latency["fp16"] / latency["o3"],
            "latency_saved_pct": 100 * (1 - latency["o3"] / latency["fp16"])},
        "QuIP_sharp_table1": {
            "pdf": QUIP + "#page=5", "model": ["Llama-2-7B", "Llama-2-13B", "Llama-2-70B"],
            "bits": 2, "fine_tune": False, "context": 4096, "dataset": "WikiText2",
            "hadamard_ppl": rht, "fourier_ppl": rfft,
            "delta_nats_per_token": [math.log(a/b) for a, b in zip(rht, rfft, strict=True)]}}


def transpose(rows):
    return list(zip(*rows, strict=True))


def layer(xs, weights):
    return [[math.fsum(a*b for a, b in zip(x, w, strict=True)) for w in weights] for x in xs]


def peak(rows):
    return max(abs(x) for row in rows for x in row)


def quant(rows, bits, limit):
    """Single symmetric scale. Return dequantized floats and overflow fraction."""
    qmax = 2 ** (bits - 1) - 1
    step = limit / qmax if limit else 1.
    overflow = sum(abs(x) > limit for row in rows for x in row)
    return ([[step * max(-qmax, min(qmax, round(x/step))) for x in row] for row in rows],
            overflow / sum(map(len, rows)))


def relative_l2(y, ref):
    error = math.fsum((a-b)**2 for u, v in zip(y, ref, strict=True)
                      for a, b in zip(u, v, strict=True))
    return math.sqrt(error / math.fsum(b*b for row in ref for b in row))


def samples(rng, count, axis=None):
    return [[rng.uniform(-1, 1) * (64 if j == axis else 1) for j in range(16)]
            for _ in range(count)]


def smooth():
    rng = random.Random(101)
    w = samples(rng, 16)
    for row in w:
        row[0] /= 8
    calibration = samples(rng, 128, 0)
    a = list(map(lambda v: max(map(abs, v)), transpose(calibration)))
    b = list(map(lambda v: max(map(abs, v)), transpose(w)))

    def rescale(rows, s, inv=False):
        return [[v/t if inv else v*t for v, t in zip(row, s, strict=True)] for row in rows]

    results = {}
    for axis, tag in ((0, "matched"), (1, "moved")):
        # Regenerate identical base values so the sole change is the outlier axis.
        x = samples(random.Random(202), 128, axis)
        ref = layer(x, w)
        results[tag] = {}
        for alpha in (None, 0., .25, .5, .75, 1.):
            s = ([1.] * 16 if alpha is None else
                 [i**alpha / j**(1-alpha) for i, j in zip(a, b, strict=True)])
            xs, ws = rescale(x, s, True), rescale(w, s)
            assert relative_l2(layer(xs, ws), ref) < 1e-12
            limit = peak(rescale(calibration, s, True))
            xq, overflow = quant(xs, 8, limit)
            wq, _ = quant(ws, 8, peak(ws))
            results[tag]["base" if alpha is None else str(alpha)] = {
                "activation_limit": limit, "weight_limit": peak(ws),
                "overflow_fraction": overflow, "relative_l2": relative_l2(layer(xq, wq), ref)}
    return results


def had(x):
    """Normalized Walsh-Hadamard transform on a power-of-two length vector."""
    n = len(x)
    if not n or n & (n - 1):
        raise ValueError("need a power-of-two dimension")
    y = list(x)
    stride = 1
    while stride < n:
        for start in range(0, n, stride * 2):
            for j in range(start, start + stride):
                y[j], y[j+stride] = y[j] + y[j+stride], y[j] - y[j+stride]
        stride *= 2
    return [v / math.sqrt(n) for v in y]


def rotate(rows, signs, inverse=False):
    def flip(x):
        return [v*s for v, s in zip(x, signs, strict=True)]
    return [flip(had(x)) if inverse else had(flip(x)) for x in rows]


def rotation():
    rng = random.Random(303)
    x = samples(rng, 32)
    sparse_peak = samples(rng, 16)
    sparse_peak[0][0] = 32
    binary = [[rng.choice((-1., 1.)) for _ in range(16)] for _ in range(16)]
    result = {}
    for w, tag in ((sparse_peak, "single_peak"), (binary, "binary")):
        ref = layer(x, w)
        base = relative_l2(layer(x, quant(w, 4, peak(w))[0]), ref)
        rows = []
        for seed in range(21):
            signs = random.Random(seed)
            u, v = [[signs.choice((-1, 1)) for _ in range(16)] for _ in range(2)]
            # Column convention: transformed W = U W V^T; x' = V x.
            wr = transpose(rotate(transpose(rotate(w, v)), u))
            xr = rotate(x, v)
            assert relative_l2(rotate(layer(xr, wr), u, inverse=True), ref) < 1e-12
            wq, _ = quant(wr, 4, peak(wr))
            out = rotate(layer(xr, wq), u, inverse=True)
            rows.append({"seed": seed, "weight_peak": peak(wr), "relative_l2": relative_l2(out, ref)})
        result[tag] = {"base": base, "original_peak": peak(w), "trials": rows,
                       "median": median(r["relative_l2"] for r in rows)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="create a new report without overwriting a file")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O to enable numerical checks")
    assert had([2., 0., 0., 0.]) == [1.] * 4
    assert quant([[-2., 0., .5, 1.]], 4, 1.)[0][0] == [-1., 0., 4/7, 1.]
    tables, sq, rht = audit(), smooth(), rotation()
    for k, row in tables.items():
        print(k, {a: b for a, b in row.items() if a not in ("pdf", "tasks")})
    for case, variants in sq.items():
        print("W8A8", case, {k: round(v["relative_l2"], 6) for k, v in variants.items()})
    for case, row in rht.items():
        print(f"W4 {case} relative L2: base={row['base']:.6f} RHT median={row['median']:.6f}")
    if args.json:
        with args.json.open("x", encoding="utf-8") as handle:
            json.dump({"paper_tables": tables, "synthetic_w8a8": sq, "synthetic_w4": rht},
                      handle, indent=2, allow_nan=False)
            handle.write("\n")


if __name__ == "__main__":
    main()
