"""02 · 变长样本的梯度。运行 python3 starters/grade.py gradients。"""
import math


def token_mean(local, counts):
    """local 每行是一个 rank 的平均梯度，counts 是各自的有效 token 数。"""
    # TODO 约 12 行。空输入、行数与计数不匹配、负计数、
    # 空行、列数不一致或总计数为 0 时抛出 ValueError。
    # 遍历各列，把局部平均值还原成总量，再除以全局有效 token 数。
    # 跳过零计数行，其占位梯度可能为 NaN。返回一维列表。
    raise NotImplementedError("先确定全局分母，再归约每个参数的梯度")
