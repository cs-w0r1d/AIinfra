"""Audit DuQuant author measurements without executing GPU code."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

COMMIT = "ed1dd6915dd569a7580f669579a3ed246ae0c4f5"
# Source: Hsu1023/DuQuant at COMMIT, benchmarks/ampere/{gpu}/.
# (prefill, decode, wall) medians in ms to 6 decimals, peak allocated bytes.
# NLL = FP16, RTN, GPTQ. Linear timings in us = FP16, tile 4, best of 12.
EXCERPT = {
    "a100": dict(fp16=(63.458641, 361.163727, 424.682311, 14210623488),
                 rtn=(31.602304, 198.849167, 230.496116, 4240367616),
                 nll=(577548.238434, 598699.886843, 597130.973899),
                 linear=((25.30, 41.66, 19.35), (71.40, 89.24, 39.54),
                         (3202.99, 1014.99, 974.91))),
    "a40": dict(fp16=(140.852562, 792.146423, 933.045584, 14210623488),
                rtn=(62.747280, 284.987396, 347.720573, 4236244992),
                nll=(577547.457194, 598701.714718, 597132.354050),
                linear=((64.20, 53.98, 27.73), (168.38, 127.38, 63.29),
                        (7030.49, 2114.07, 2114.07))),
}
SHAPES = ((8, 4096, 4096), (16, 11008, 4096), (4096, 4096, 22016))  # M,K,N
FILES = ("performance/fp16", "performance/rtn_kv4", "performance/summary",
         "reconstruct_wikitext", "gemm_config_sweep")
SHA = {
    "a100": (
        "0cfb7a0925e29c7286d903f2c67191206352d5d570b90b3a69ffdefc56866881",
        "f0d564fea2e5004e6b55286f49dfbf3c0e0731fa84ab5ab9a28146f39260a097",
        "674c788bfbef92fe7472bd17f03c92fc5a894e717b30c4537b1dbdde775003e5",
        "45d04fed7c68d5b5bd5b35df8021ebc9cd3ff87399805fb192b2265357bc9879",
        "57a79eb94461f67f3671d4bf0eb488401a73bec552aa5810eb09ed7e6a343360"),
    "a40": (
        "98c7705a2b0ade028f6cfa7b77921055fb03834146a874c7bd1b8c3b9276f27c",
        "ac8587cff9b993792a5ae93eecef229934e601be67e994f638da24ef44bc6fe8",
        "1369fc21a2481251525edd7bff9e22fbcd74f7fcfacb602264bf9f1f0948e366",
        "d1c1d05fa5b5fe96e175e3630a7cc3a34b18f9fb4120dc5780659c3c3f879d16",
        "758a0c8b5c9b7d971bad8af7753b8ae6612c7665ddff583d677cff12d43547d5"),
}


def load(base, gpu):
    for name, expected in zip(FILES, SHA[gpu], strict=True):
        path = base / gpu / (name + ".json")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"wrong snapshot: {path}")
        yield json.loads(raw)


def measurements(record):
    assert (record["batch"], record["layers"], record["prompt_tokens"],
            record["new_tokens"], record["decode_forward_calls"]) == (1, 32, 1024, 32, 31)
    assert len(record["samples"]) == 10
    times = []
    for field in ("prefill_ms", "decode_ms", "wall_ms"):
        t = median(r[field] for r in record["samples"])
        assert math.isclose(t, record["medians"][field])
        times.append(round(t, 6))
    memory = record["memory"]
    peak = max(memory[key]["peak_allocated_bytes"] for key in ("inference", "capture_and_warmup"))
    assert peak == memory["inference_peak_allocated_bytes"]
    return (*times, peak)


def ppl(nll):
    return math.exp(nll / (166 * 2047))


def review(record):
    f, q = record["fp16"], record["rtn"]
    quality = {key: ppl(n) for key, n in zip(("fp16", "rtn", "gptq"), record["nll"], strict=True)}
    rows = []
    for shape, (fp, fixed, best) in zip(SHAPES, record["linear"], strict=True):
        rows.append(dict(mkn=shape, fp16_us=fp, tile4_us=fixed, best_us=best,
                         tile4_speedup=fp / fixed, best_speedup=fp / best))
    # For equal numbers of small and large projections, time is additive.
    small, _, large = record["linear"]
    loss = small[1] - small[0]
    saving = large[0] - large[1]
    return dict(speedup=f[2] / q[2], latency_reduction_pct=100 * (1 - q[2] / f[2]),
                prefill_speedup=f[0] / q[0], decode_speedup=f[1] / q[1],
                fp16_decode_per_token_ms=f[1] / 31, rtn_decode_per_token_ms=q[1] / 31,
                peak_gib=[f[3] / 2**30, q[3] / 2**30],
                peak_reduction_pct=100 * (1 - q[3] / f[3]),
                ppl=quality, linear=rows,
                tile4_break_even_small_calls_per_large=saving / loss if loss > 0 else None)


def tune(rows):
    """Fit one tile ID per device, hold out other M values. Equal shape weight."""
    train_m = {5, 16, 64, 256, 1024, 4096}
    train = [r for r in rows if r["M"] in train_m]
    test = [r for r in rows if r["M"] not in train_m]
    ids = {str(k) for k in range(12)}
    for r in rows:
        assert set(r["times"]) == ids
        assert r["times"][str(r["best"])] == min(r["times"].values())
    tile = min(sorted(ids), key=lambda k: mean(r["times"][k] / r["fp16"] for r in train))
    plans = {"fit": lambda r: r["times"][tile], "tile4": lambda r: r["times"]["4"],
             "logged_default": lambda r: r["times"][str(r["default"])],
             "oracle": lambda r: min(r["times"].values())}
    metrics = {}
    for label, select in plans.items():
        metrics[label] = dict(speedup_sum=sum(r["fp16"] for r in test) / sum(map(select, test)),
                              slower_shapes=sum(select(r) > r["fp16"] for r in test),
                              worst_vs_oracle=max(select(r) / min(r["times"].values()) for r in test))
    return dict(training_m=sorted(train_m), training_shapes=len(train), test_shapes=len(test),
                tile=int(tile), held_out=metrics)


def audit(base, gpu):
    fp, quant, summary, quality, sweep = load(base, gpu)
    assert summary["results"] == {"fp16": fp, "rtn_kv4": quant}
    assert fp["gpu"] == quant["gpu"] == quality["gpu"] == sweep["device"]
    assert fp["generated_token_ids"] == quant["generated_token_ids"]
    assert quality["protocol"]["scored_tokens"] == 166 * 2047
    nll = []
    for mode in ("fp16", "rtn", "gptq"):
        r = quality["results"][mode]
        assert math.isclose(ppl(r["nll_sum"]), r["wikitext_ppl"])
        nll.append(round(r["nll_sum"], 6))
    rows = sweep["rows"]
    by_shape = {(r["M"], r["K"], r["N"]): r for r in rows}
    assert len(by_shape) == len(rows)
    linear = tuple((r["fp16"], r["times"]["4"], min(r["times"].values()))
                   for r in (by_shape[s] for s in SHAPES))
    record = dict(fp16=measurements(fp), rtn=measurements(quant), nll=tuple(nll), linear=linear)
    assert record == EXCERPT[gpu]
    report = review(record)
    assert math.isclose(report["speedup"], summary["speedup"], rel_tol=1e-7)
    assert math.isclose(report["peak_reduction_pct"] / 100, summary["peak_allocated_reduction"])
    return report, tune(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="local benchmarks/ampere directory")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("remove -O to enable verification")
    result = dict(commit=COMMIT, devices={})
    for gpu, record in EXCERPT.items():
        report = review(record)
        if args.source:
            checked, sweep = audit(args.source, gpu)
            assert checked == report
            result.setdefault("verified_sweep", {})[gpu] = sweep
            print(gpu, "5 SHA-256 checks passed. Held out:", sweep)
        result["devices"][gpu] = report
        print(f"{gpu}: {report['speedup']:.4f}x, peak -{report['peak_reduction_pct']:.2f}%, "
              f"RTN PPL {report['ppl']['rtn']:.4f}, "
              "tile 4 speedups:", [round(r["tile4_speedup"], 3) for r in report["linear"]])
    assert result["devices"]["a100"]["linear"][0]["tile4_speedup"] < 1
    assert result["devices"]["a40"]["tile4_break_even_small_calls_per_large"] is None
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
