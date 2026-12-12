"""离线自测。默认评 student.py，--reference 核对参考答案。"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys


def small():
    def row(i, kind, first, end):
        return dict(rid=i, kind=kind, status=200 if first is not None else 429,
                    ttft_ms=first, e2e_ms=end, passed=False)

    def run(i, name, seconds, *rows):
        return dict(trial=i, policy=name, seconds=seconds, rows=list(rows))

    return [
        run(0, "unlimited", 1, row(0, "fast", 10, 20), row(1, "slow", 8, 21)),
        run(0, "bounded", 1, row(1, "slow", 10, 20), row(0, "fast", None, 1)),
        run(1, "bounded", 4, row(0, "fast", 7, 12), row(1, "slow", 11, 19)),
        run(1, "unlimited", 2, row(1, "slow", 9, 18), row(0, "fast", 11, 15)),
    ]


def check(actual, expected):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError(f"期望键 {sorted(expected)}，实际 {actual}")
        for key, value in expected.items():
            try:
                check(actual[key], value)
            except AssertionError as exc:
                raise AssertionError(f"{key} / {exc}") from exc
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-9):
            raise AssertionError(f"期望 {expected:.8g}，实际 {actual}")
    elif actual != expected:
        raise AssertionError(f"期望 {expected}，实际 {actual}")


def tests(api, real):
    def report(data, name, first, end):
        runs = [x for x in deepcopy(data) if x["policy"] == name]
        return api.summarize(runs, first, end)

    def pick(fields, name="bounded"):
        result = report(small(), name, 10, 20)
        return {key: result[key] for key in fields}

    def broken():
        for mode in ("missing", "duplicate", "kind"):
            t = small()
            rows = t[0]["rows"]
            if mode == "missing":
                rows.pop()
            elif mode == "duplicate":
                rows.append(rows[0])
            else:
                rows[0]["kind"] = "slow"
            try:
                api.transitions(t, 10, 20)
            except ValueError:
                continue
            raise AssertionError(f"未识别 {mode}")
        return True

    def point(good, fast, slow, rejected, offered):
        return dict(median_goodput=good, fast=fast, slow=slow, rejected=rejected, offered=offered)

    def real_frontier(first, end):
        return api.frontier({p: report(real, p, first, end) for p in ("unlimited", "bounded")})

    yield "小样本 / 到达与拒绝", lambda: pick(["offered", "rejected"]), dict(offered=4, rejected=1)
    yield "小样本 / 双时限与等号", lambda: pick(["passed", "pass_rate"]), dict(passed=2, pass_rate=0.5)
    yield "小样本 / 分组与逐轮速率", lambda: pick(["fast", "slow", "median_goodput"]), dict(fast=0.5, slow=0.5, median_goodput=0.625)
    yield "乱序及跨轮同 ID", lambda: api.transitions(small(), 10, 20), {"pass->reject": 1, "pass->late": 1, "late->pass": 2}
    yield "拒绝错误配对", broken, True
    yield "多目标 / 同分与分母", lambda: api.frontier({
        "z": point(4, 0.9, 0.6, 2, 20), "a": point(4, 0.6, 0.9, 1, 10),
        "b": point(4, 0.9, 0.6, 1, 5), "c": point(5, 0.5, 0.7, 0, 10),
        "d": point(4, 1.0, 0.4, 2, 20)}), ["a", "c", "z"]
    yield "实测 / 无界组", lambda: report(real, "unlimited", 75, 145), dict(
        offered=168, rejected=0, passed=44, pass_rate=44/168, fast=39/132, slow=5/36,
        median_goodput=14.647490673390838)
    yield "实测 / 更改时限", lambda: report(real, "bounded", 40, 100), dict(
        offered=168, rejected=69, passed=68, pass_rate=68/168, fast=62/132, slow=6/36,
        median_goodput=28.333333333333336)
    yield "实测 / 配对复盘", lambda: api.transitions(deepcopy(real), 75, 145), {
        "pass->pass": 37, "late->pass": 58, "pass->reject": 7, "late->reject": 62, "late->late": 4}
    yield "实测 / 目标变化", lambda: [real_frontier(75, 145), real_frontier(180, 240)], [
        ["bounded", "unlimited"], ["unlimited"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.reference:
        import reference as api
    else:
        import student as api
    path = Path(__file__).resolve().parents[1] / "results" / "gateway.json"
    real = json.loads(path.read_text(encoding="utf-8"))["trials"]
    score = 0
    for title, function, expected in tests(api, real):
        try:
            check(function(), expected)
        except Exception as exc:
            print(f"[ 0/10] {title} · {type(exc).__name__} {exc}")
        else:
            score += 10
            print(f"[10/10] {title}")
    print(f"{api.__name__}.py  {score}/100")
    if score != 100 and not args.reference:
        print("起始基线低分属预期，请修改 student.py 后再测。")
    return 0 if score == 100 else 1


if __name__ == "__main__":
    sys.exit(main())
