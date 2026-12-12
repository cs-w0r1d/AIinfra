"""03 · 整组调度。运行 python3 starters/grade.py placement。"""
from itertools import combinations

from labs.w03 import GPU, Job


def place(pool: tuple[GPU, ...], job: Job, policy: str, local: bool = True):
    """返回 (新资源池, 卡名元组)。pool 已按卡名升序排列。"""
    if min(job.cards, job.gib, job.units) < 1 or policy not in {"pack", "spread"}:
        raise ValueError("请检查申请量和调度策略")
    # TODO 约 18 行。每张候选卡都必须同时满足显存和计算份额。
    # 用 combinations 枚举整组，local 为真时组内 node 必须相同。
    # 按组内 sum(g.gib * 100 + g.units * 40) 排序。
    # pack 取最小，spread 取最大，同分都按卡名元组取最小。
    # 拒绝时返回 (pool, ())。成功时构造扣减后的 GPU 和新资源池。
    raise NotImplementedError("整组可行后再扣资源")
