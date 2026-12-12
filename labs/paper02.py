"""DeepSeekMoE table audit and deterministic EP dispatch simulation (no GPU)."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import random

D, PER_GPU, K, H, F = 8, 20, 6, 5120, 1536


def audit():
    # Author PDFs. Table 1 of DeepSeekMoE v1 and Sec. 3.2.3 of DeepSeek-V2.
    old, new = 1.867, 1.808
    return {
        "table_1": {"models": ["GShard", "DeepSeekMoE"], "tokens_B": 100,
                    "parameters_B": [2.0, 2.0], "active_B": [0.3, 0.3],
                    "flops_per_2k_T": [4.3, 4.3], "pile_loss": [old, new],
                    "hellaswag_accuracy_pct": [50.5, 54.8],
                    "pile_loss_relative_drop_pct": round(100*(old-new)/old, 4),
                    "hellaswag_gain_pp": round(54.8-50.5, 1)},
        "possible_sets": {"large": comb(16, 2), "segmented": comb(64, 8),
                          "one_shared": comb(63, 7)},
        "v2_gpu_hours_per_trillion": {"dense_67b": 300600, "moe_v2": 172800,
                                       "saved_pct": round(100*(1-172800/300600), 4)}
    }


def select(ranked, cap):
    """Rank devices by their best expert, then fill K from the allowed devices."""
    allowed = set()
    picked = []
    for expert in ranked:
        device = expert // PER_GPU
        if device in allowed or len(allowed) < cap:
            allowed.add(device)
            picked.append(expert)
            if len(picked) == K:
                return tuple(picked)
    raise ValueError("too few candidates")


def simulate(seed, per_rank, hot, cap):
    rng = random.Random(seed)
    routes, shared = [], 0
    for i in range(D * per_rank):
        order = list(range(D * PER_GPU))
        rng.shuffle(order)
        if hot:
            order.remove(0)
            order.insert(0, 0)
        selected = select(order, cap)
        shared += len(set(selected) & set(order[:K]))
        routes.append((i % D, selected, tuple(e // PER_GPU for e in selected)))
    return routes, shared / (len(routes)*K)


def metrics(routes, cap):
    send, recv, work = [0]*D, [0]*D, [0]*D
    covered, violations = 0, 0
    for src, experts, placement in routes:
        assert len(experts) == len(set(experts)) == len(placement) == K
        targets = set(placement)
        covered += len(targets)
        violations += len(targets) > cap
        for dst in placement:
            work[dst] += 1
        for dst in targets - {src}:
            send[src] += 1
            recv[dst] += 1
    assert sum(send) == sum(recv) and sum(work) == K * len(routes)
    return {"devices_per_token": covered/len(routes), "cap_violations": violations,
            "dispatch_vectors": sum(send), "dispatch_bytes_bf16": sum(send)*H*2,
            "send": send, "recv": recv, "expert_assignments": work,
            "peak_over_mean": max(work)*D/sum(work)}


def replicate(routes, cap, strict):
    """Teaching heuristic: copy just expert 0, then split the work of ranks 0 and dst."""
    load = Counter(d for _, _, ranks in routes for d in ranks)
    dst = min(range(1, D), key=lambda d: load[d])
    budget = max(0, (load[0] - load[dst]) // 2)
    # Move in token order, leaving logical expert IDs and their order untouched.
    updated, moved = [], 0
    for src, experts, ranks in routes:
        if moved < budget and 0 in experts:
            proposal = tuple(dst if e == 0 else d for e, d in zip(experts, ranks))
            if not strict or len(set(proposal)) <= cap:
                ranks = proposal
                moved += 1
        updated.append((src, experts, ranks))
    assert all(a[:2] == b[:2] for a, b in zip(routes, updated))
    assert all(d == e // PER_GPU or (e == 0 and d == dst)
               for _, experts, ranks in updated for e, d in zip(experts, ranks))
    return {"replica_rank": dst, "moves": moved, **metrics(updated, cap)}


def run(seed=19, per_rank=64):
    if not 1 <= per_rank <= 4096:
        raise ValueError("tokens-per-rank must be 1..4096")
    expected = D * (1 - comb((D-1)*PER_GPU, K) / comb(D*PER_GPU, K))
    result = {"paper": audit(), "config": {"seed": seed, "tokens_per_rank": per_rank,
              "devices": D, "experts_per_device": PER_GPU, "top_k": K,
              "hidden": H, "intermediate": F}, "uniform_expected_devices": expected,
              "replica_weight_bytes_bf16": 3*H*F*2, "replica_grad_bytes_fp32": 3*H*F*4}
    # A hand-worked example. With a 2-device cap, the last four slots must be on 0 or 1.
    assert select([0, 20, 40, 60, 1, 21, 2, 22], 2) == (0, 20, 1, 21, 2, 22)
    for hot, label in [(False, "uniform"), (True, "hot")]:
        scenarios = {}
        for cap in (D, 3, 1):
            routes, fraction = simulate(seed, per_rank, hot, cap)
            row = metrics(routes, cap)
            assert not row["cap_violations"] and max(row["send"]) <= per_rank*cap
            if cap == D:
                assert fraction == 1
            scenarios[f"cap_{cap}"] = {"topk_overlap": fraction, **row}
            if hot and cap == 3:
                for strict, key in ((False, "copy"), (True, "copy_strict")):
                    scenarios[key] = replicate(routes, cap, strict)
                assert scenarios["copy_strict"]["cap_violations"] == 0
        result[label] = scenarios
    if (seed, per_rank) == (19, 64):
        hot = result["hot"]
        assert hot["cap_3"]["dispatch_vectors"] < hot["cap_8"]["dispatch_vectors"]
        assert hot["cap_3"]["peak_over_mean"] > hot["cap_8"]["peak_over_mean"]
        assert hot["copy"]["cap_violations"] > 0
        assert hot["copy_strict"]["peak_over_mean"] < hot["cap_3"]["peak_over_mean"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--tokens-per-rank", type=int, default=64)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    report = run(args.seed, args.tokens_per_rank)
    print("Table 1 audited Pile loss decrease, %:",
          report["paper"]["table_1"]["pile_loss_relative_drop_pct"])
    print("input    plan          vectors    max/mean   cap violations")
    for group in ("uniform", "hot"):
        for plan, s in report[group].items():
            print(f"{group:8} {plan:12} {s['dispatch_vectors']:8} "
                  f"{s['peak_over_mean']:11.3f} {s['cap_violations']:16}")
    if args.json:
        args.json.parent.mkdir(exist_ok=True, parents=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
