"""Identify cross-split copies, then measure label leakage in a tiny count model."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import blake2b
import math
import unicodedata


@dataclass(frozen=True)
class Ticket:
    name: str
    prompt: str  # Tokens are already separated by whitespace.
    label: str


EVAL = (
    Ticket("Q0", "北站 清晨 油泵 压力 骤降 值班 工单 AX", "红"),
    Ticket("Q1", "南站 夜间 风机 电流 升高 确认 工单 BY", "蓝"),
    Ticket("Q2", "水厂 周一 备用 电池 低压 告警 工单 CZ", "红"),
    Ticket("Q3", "东库 周三 货架 温度 升高 核对 工单 DW", "蓝"),
    Ticket("Q4", "西楼 午后 配电 模块 过热 上报 工单 EX", "红"),
    Ticket("Q5", "村口 凌晨 水位 标尺 突升 复查 工单 FY", "蓝"),
)
TRAIN = (
    Ticket("T0", "北站， 清晨 油泵 压力 骤降 值班 工单 ax。", "红"),
    Ticket("T1", "南区 夜间 风机 电流 升高 确认 工单 BY", "蓝"),
    Ticket("T2", "这里 汇编 本月 巡检 现场 报告 按照 提交 日期 依次 摘录 如下 水厂 周一 备用 电池 低压 告警 工单 CZ", "红"),
    Ticket("T3", "东库 周三 货架 温度 升高 核对 工单 EW", "红"),
    Ticket("T4", "公园 周四 路灯 开关 卡顿 已修 工单 GX", "蓝"),
    Ticket("T5", "港口 白天 气象 读数 波动 提醒 工单 HY", "蓝"),
)
# Independent annotation for scoring. Never passed into the retriever.
COPIES = {("T0", "Q0"), ("T1", "Q1"), ("T2", "Q2")}


def tokens(prompt):
    text = unicodedata.normalize("NFD", prompt.casefold())
    clean = "".join(" " if unicodedata.category(c).startswith("P") else c
                    for c in text if unicodedata.category(c) != "Mn")
    return tuple(clean.split())


def shingles(prompt, n):
    words = tokens(prompt)
    if n <= 0 or len(words) < n:
        raise ValueError("a shingle needs 1..len(words) tokens")
    return frozenset(words[i:i+n] for i in range(len(words)-n+1))


def jaccard(a, b):
    return len(a & b) / len(a | b)


def coverage(train, query):
    return len(train & query) / len(query)


def signature(items, k, seed):
    """Use the same k deterministic pseudo-random rankings for all documents."""
    if k < 1 or not items:
        raise ValueError("positive signature length and nonempty input required")
    encoded = [" ".join(item).encode() for item in items]
    return tuple(min(blake2b(x, key=f"{seed}/{i}".encode(), digest_size=8).digest()
                     for x in encoded) for i in range(k))


def band_keys(sig, bands):
    if bands < 1 or len(sig) % bands or not sig:
        raise ValueError("bands must divide a positive signature length")
    rows = len(sig) // bands
    return {(i, sig[i*rows:(i+1)*rows]) for i in range(bands)}


def candidates(train, held, bands):
    index = defaultdict(list)
    for name, sig in train.items():
        for key in band_keys(sig, bands):
            index[key].append(name)
    return {(name, query) for query, sig in held.items()
            for key in band_keys(sig, bands) for name in index.get(key, ())}


def hit_probability(sim, bands, rows):
    return 1 - (1 - sim**rows)**bands


def score(train, held):
    # Estimate p(label | last two prompt tokens) with add-one smoothing.
    counts = defaultdict(Counter)
    for row in train:
        counts[tokens(row.prompt)[-2:]][row.label] += 1
    nll = brier = correct = seen = 0
    for row in held:
        pair = counts[tokens(row.prompt)[-2:]]
        red = (1 + pair["红"]) / (2 + sum(pair.values()))
        target = row.label == "红"
        seen += bool(pair)
        correct += (red > 0.5) == target  # ties predict blue
        nll -= math.log(red if target else 1 - red)
        brier += (red - target)**2
    return dict(seen=seen, ppl=math.exp(nll / len(held)),
                brier=brier / len(held), correct=correct)


def experiment(n=2, threshold=.70, seed=17):
    if not 0 <= threshold <= 1 or not 1 <= n <= 8:
        raise ValueError("require threshold in [0,1] and n in [1,8]")
    docs = {t.name: shingles(t.prompt, n) for t in TRAIN + EVAL}
    pairs = [(a.name, b.name) for a in TRAIN for b in EVAL]
    sim = {(a, b): jaccard(docs[a], docs[b]) for a, b in pairs}
    cov = {(a, b): coverage(docs[a], docs[b]) for a, b in pairs}
    exhaustive = {pair for pair in pairs if sim[pair] >= threshold}
    policies = {
        "none": set(),
        "exact": {(a.name, b.name) for a in TRAIN for b in EVAL
                  if tokens(a.prompt) == tokens(b.prompt)},
        "all_J": exhaustive,
    }
    signatures = {name: signature(items, 24, seed) for name, items in docs.items()}
    train = {t.name: signatures[t.name] for t in TRAIN}
    held = {t.name: signatures[t.name] for t in EVAL}
    retrieval = []
    for bands in (12, 6, 3):
        found = candidates(train, held, bands)
        # Exact verification depends only on retrieved pairs. The exhaustive
        # baseline above is reserved for the tiny corpus recall audit.
        verified = {(a, b) for a, b in found if jaccard(docs[a], docs[b]) >= threshold}
        policies[f"LSH_{bands}x{24//bands}"] = verified
        retrieval.append(dict(bands=bands, rows=24//bands, candidates=len(found),
                              verified=len(verified), missed_J=sorted(exhaustive - found),
                              p75=hit_probability(.75, bands, 24//bands),
                              p10=hit_probability(.1, bands, 24//bands)))
    # Coverage needs a separate search. Here we can afford all 36 comparisons.
    policies["J_or_coverage"] = exhaustive | {p for p in pairs if cov[p] >= .95}
    policies["source_audit"] = COPIES.copy()
    rows = []
    for method, flagged in policies.items():
        exclude = {a for a, _ in flagged}
        keep = [t for t in TRAIN if t.name not in exclude]
        rows.append(dict(method=method, tp=len(flagged & COPIES), fp=len(flagged - COPIES),
                         fn=len(COPIES - flagged), excluded=sorted(exclude),
                         **score(keep, EVAL)))
    return sim, cov, retrieval, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=.70)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    try:
        sim, cov, retrieval, results = experiment(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    print(f"n={args.n} threshold={args.threshold} seed={args.seed} pairs={len(sim)}")
    for i in range(4):
        pair = f"T{i}", f"Q{i}"
        print(*pair, f"J={sim[pair]:.4f} coverage={cov[pair]:.4f} source_copy={pair in COPIES}")
    for s in retrieval:
        print(f"{s['bands']}x{s['rows']} p(.75)={s['p75']:.6f} p(.10)={s['p10']:.8f} candidates={s['candidates']} "
              f"verified={s['verified']} missed_J={s['missed_J']}")
    print("method         TP FP FN seen    PPL   Brier  correct  excluded")
    for d in results:
        print(f"{d['method']:14} {d['tp']:2} {d['fp']:2} {d['fn']:2} {d['seen']:4} "
              f"{d['ppl']:6.4f} {d['brier']:7.4f}  {d['correct']}/{len(EVAL)}      "
              f"{','.join(d['excluded']) or '-'}")


if __name__ == "__main__":
    main()
