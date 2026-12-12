"""05 · 分组对称量化。运行 python3 starters/grade.py quantization。"""


def quantize(weights, bits, group, ratio=1.):
    """返回 (还原值列表, 整数码列表, 各组尺度列表)。"""
    # TODO 约 12 行。bits >= 2，group >= 1，0 < ratio <= 1。
    # 取对称码本 [-limit, limit]，limit = 2 ** (bits - 1) - 1。
    # 每组的 scale 为 ratio * 最大绝对值 / limit，全零组取 1。
    # 先除以 scale，用 round 取最近偶数处理半整数，再截断到码本。
    # 还原值为整数码乘以本组 scale。注意最后一组可能较短。
    raise NotImplementedError("分组计算尺度、整数码和还原值")
