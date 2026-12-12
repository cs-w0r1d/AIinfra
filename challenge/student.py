"""学生起点。接口契约见 docs/challenge.md。请改进这份朴素基线。"""


def summarize(runs, ttft, e2e):
    """runs 只含同一种策略。基线错误地把 HTTP 200 都算达标。"""
    rows = [row for run in runs for row in run["rows"]]
    total = len(rows)
    rejected = sum(row["status"] == 429 for row in rows)
    completed = total - rejected
    # TODO 独立重算每条请求是否达标，分组，计算逐轮速率的中位数。
    return dict(offered=total, rejected=rejected, passed=completed,
                pass_rate=completed / total, fast=0.0, slow=0.0,
                median_goodput=completed / sum(run["seconds"] for run in runs))


def transitions(trials, ttft, e2e):
    """TODO 用 (trial, rid) 配对，核查输入完整性，统计非零转移。"""
    return {}


def frontier(reports):
    """基线只选拒绝数最少的一个方案。TODO 改成三目标 Pareto 前沿。"""
    return [min(reports, key=lambda name: reports[name]["rejected"])]
