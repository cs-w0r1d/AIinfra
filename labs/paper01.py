"""Recalculate FA4 Tables 1 and 3 and examine two counterexamples (no GPU timing)."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

PAPERS = {
    "Saha_Ye_2024": {
        "pdf": "https://raw.githubusercontent.com/mlresearch/v235/main/assets/saha24a/saha24a.pdf",
        "sha256": "141e17808e01ef3a07353ebbd2dfefcd62d3ae645a3508d6a73718ce80c14143",
        "location": "Theorem 3.1, PDF page 4",
    },
    "FA4": {
        "pdf": "https://raw.githubusercontent.com/Dao-AILab/flash-attention/b4a674a0405241d66756abe10d9e1f455145ae8c/assets/fa4_paper.pdf",
        "sha256": "9b269854c3fe3f66db6fd607b122578fd3f453d13d4142c67b48892c2d2ad78c",
        "location": "Tables 1 and 3, section 3.1.4",
    },
}


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def io_terms():
    """Compare the asymptotic terms without unknown constants. C counts elements."""
    length, d = 4096, 128
    cases = []
    for root in (64, 128, 256):
        capacity = root**2
        a = length**2 * d // root
        b = length**2 * d**2 // capacity
        cases.append({"capacity": capacity, "sqrt_term": a, "flash_term": b,
                      "smaller": min(a, b)})
    check(cases[1]["smaller"] == length**2, "wrong IO crossover")
    return {"length": length, "d": d, "cases": cases}


def forward(m, n=128, d=128, mma_rate=8192, exp_rate=16):
    # Full 128-multiple tiles. Shared reads from both operands for QK, only V for PV.
    check(all(x > 0 and x % 128 == 0 for x in (m, n, d)), "whole tiles required")
    qk_words = (m // 128) * (n // 128) * 256 * d
    pv_words = (m // 128) * (d // 128) * 128 * n
    mma = 4 * m * n * d / mma_rate
    smem = 2 * (qk_words + pv_words) / 128
    exp = m * n / exp_rate
    costs = {"mma": mma, "smem": smem, "exp": exp}
    return {"m": m, "n": n, "d": d, "mma_rate": mma_rate, "exp_rate": exp_rate,
            "shared_bytes": 2 * (qk_words + pv_words), "cycles": costs,
            "floor": max(costs.values()),
            "binding": [key for key, value in costs.items() if value == max(costs.values())]}


def backward(pair, exchange):
    # Table 3 component values. Only the exchange term is varied in the what-if.
    smem = {"operands": 1536 if pair else 2048, "dS_write": 256,
            "dS_exchange": exchange if pair else 0, "dQ_read_write": 512 if pair else 1024}
    total = sum(smem.values())
    return {"cta": 2 if pair else 1, "smem_terms": smem, "smem_total": total,
            "mma": 2560, "exp": 1024, "floor": max(total, 2560, 1024),
            "smem_excess_over_mma": (total - 2560) / 2560}


def rescale(scores, values, threshold, broken=False):
    """Toy scalar row, one base-2 logit per block. Exact arithmetic isolates scale errors."""
    anchor = scores[0]
    num, den = Fraction(0), Fraction(0)
    log = []
    for index, (s, v) in enumerate(zip(scores, values, strict=True)):
        changed = s - anchor > threshold
        if changed:
            factor = Fraction(2) ** (anchor - s)
            num *= factor
            den *= factor
            anchor = s
        elif broken:
            # Intentional bug: change units without converting the old statistics.
            anchor = max(anchor, s)
        w = Fraction(2) ** (s - anchor)
        num += w * v
        den += w
        log.append({"index": index, "score": s, "anchor": anchor,
                    "rescaled": changed, "weight": str(w)})
    return {"threshold": threshold, "rescale_count": sum(x["rescaled"] for x in log),
            "ratio": str(num / den), "output": float(num / den), "trace": log}


def experiment(exchange, threshold):
    table1 = [forward(128), forward(256)]
    check(table1[0]["cycles"] == {"mma": 1024, "smem": 768, "exp": 1024}, "FA4 Table 1")
    check(table1[1]["cycles"] == {"mma": 2048, "smem": 1536, "exp": 2048}, "FA4 Table 1")
    table3 = [backward(False, 0), backward(True, 384)]
    check([x["smem_total"] for x in table3] == [3328, 2688], "FA4 Table 3")
    tie = table3[0]["floor"] - backward(True, 0)["smem_total"]
    check(backward(True, tie)["floor"] == table3[0]["floor"], "break-even")
    scores, values = [0, 4, 8, 9, 10, 18], [2, 4, 6, 8, 10, 12]
    exact = Fraction(sum(2**s * v for s, v in zip(scores, values)), sum(2**s for s in scores))
    policies = [rescale(scores, values, t) for t in sorted({0, 8, threshold})]
    for policy in policies:
        check(policy["ratio"] == str(exact), "inconsistent scale")
    broken = rescale(scores, values, 8, broken=True)
    check(broken["ratio"] != str(exact), "missing counterexample")
    alternative = backward(True, exchange)
    return {
        "sources": PAPERS, "scope": "analytical model and exact arithmetic, no GPU measurements",
        "io": io_terms(), "table1": table1, "table3": table3,
        "counterfactual": {
            "mma_only_x2": forward(128, mma_rate=16384),
            "exp_only_x2": forward(128, exp_rate=32),
            "both_x2": forward(128, mma_rate=16384, exp_rate=32),
            "exchange_tie": tie, "exchange_variant": alternative,
            "floor_ratio_1cta_over_variant": table3[0]["floor"] / alternative["floor"],
        },
        "conditional": {"logits_base2": scores, "values": values, "exact": str(exact),
                        "policies": policies, "broken_tau8": broken},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", type=int, default=1152, help="assumed DSMEM exchange cycles")
    parser.add_argument("--threshold", type=int, default=8, help="extra base-2 rescaling threshold")
    parser.add_argument("--json", type=Path, help="new output file (never overwrite)")
    args = parser.parse_args()
    if min(args.exchange, args.threshold) < 0:
        parser.error("exchange and threshold must be nonnegative")
    report = experiment(args.exchange, args.threshold)
    for row in report["table1"]:
        print(f"Table 1 M={row['m']}: {row['cycles']}  floor={row['floor']:.0f}")
    for row in report["table3"]:
        print(f"Table 3 {row['cta']}-CTA: shared={row['smem_total']}  "
              f"excess over MMA={row['smem_excess_over_mma']:.0%}")
    cf = report["counterfactual"]
    print(f"Exchange tie={cf['exchange_tie']}, assumed={args.exchange}, "
          f"floor ratio={cf['floor_ratio_1cta_over_variant']:.4f}")
    for row in report["conditional"]["policies"]:
        print(f"tau={row['threshold']}: corrections={row['rescale_count']}, output={row['output']:.8f}")
    print("Broken scale output:", report["conditional"]["broken_tau8"]["output"])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        try:
            with args.json.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
        except FileExistsError:
            parser.error(f"file exists: {args.json}")
    print("PASS: paper arithmetic and counterexamples, no GPU timing.")


if __name__ == "__main__":
    main()
