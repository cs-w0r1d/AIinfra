"""参考实现。先完成 student.py，再来核对。"""
from collections import Counter
from statistics import median


def outcome(row, ttft, e2e):
    if row["status"] == 429:
        return "reject"
    if row["ttft_ms"] <= ttft and row["e2e_ms"] <= e2e:
        return "pass"
    return "late"


def summarize(runs, ttft, e2e):
    offered = Counter()
    passed = Counter()
    rejected = 0
    rates = []
    for run in runs:
        count = 0
        for row in run["rows"]:
            kind = row["kind"]
            offered[kind] += 1
            state = outcome(row, ttft, e2e)
            if state == "pass":
                passed[kind] += 1
                count += 1
            elif state == "reject":
                rejected += 1
        rates.append(count / run["seconds"])
    return dict(offered=offered.total(), rejected=rejected, passed=passed.total(),
                pass_rate=passed.total() / offered.total(),
                fast=passed["fast"] / offered["fast"], slow=passed["slow"] / offered["slow"],
                median_goodput=median(rates))


def transitions(trials, ttft, e2e):
    maps = {"unlimited": {}, "bounded": {}}
    for run in trials:
        index = maps[run["policy"]]
        for row in run["rows"]:
            key = run["trial"], row["rid"]
            if key in index:
                raise ValueError("重复配对键")
            index[key] = row["kind"], outcome(row, ttft, e2e)
    left, right = maps["unlimited"], maps["bounded"]
    if left.keys() != right.keys():
        raise ValueError("配对请求缺失")
    counts = Counter()
    for key, (kind, before) in left.items():
        other, after = right[key]
        if kind != other:
            raise ValueError("同一请求类别不一致")
        counts[f"{before}->{after}"] += 1
    return dict(counts)


def frontier(reports):
    def utility(r):
        return r["median_goodput"], min(r["fast"], r["slow"]), -r["rejected"] / r["offered"]

    def dominates(a, b):
        return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))

    points = {name: utility(r) for name, r in reports.items()}
    return sorted(name for name, p in points.items()
                  if not any(dominates(q, p) for q in points.values()))
