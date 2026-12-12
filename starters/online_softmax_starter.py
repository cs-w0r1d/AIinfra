"""01 · Online Softmax。运行 python3 starters/grade.py online_softmax。"""
import math

from labs.w01 import score


def online(q, keys, values, tile, end):
    """计算一行注意力，只读 [0, end)。tile 和 end 都至少为 1。"""
    m, denom = -math.inf, 0.
    acc = [0.] * len(values[0])
    for start in range(0, end, tile):
        stop = min(start + tile, end)
        # TODO 约 12 行。只计算本块的 score(q, keys[i])。
        # 合并本块峰值和旧峰值，按新基准缩放 denom 和 acc。
        # 再逐项累加本块指数权重及其与 values[i] 的乘积。
        # 最后更新 m。保留未归一化的 acc，直到离开循环。
        raise NotImplementedError("同步更新峰值、分母与加权向量")
    return [x / denom for x in acc]
