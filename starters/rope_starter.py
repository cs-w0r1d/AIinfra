"""00 · RoPE 的相邻坐标对。运行 python3 starters/grade.py rope。"""
import math


def rope(vector, position, base=10000):
    """返回一个头旋转后的新列表。position 从 0 开始，base 为正。"""
    # TODO 约 10 行。拒绝空向量和奇数维，抛出 ValueError。
    # 按 (0,1)、(2,3) 依次取出坐标，首坐标下标记为 j。
    # 角度为 position / base ** (j / len(vector))，单位为弧度。
    # 用原来的 x 和 y 同时算出逆时针旋转的两个新分量。
    raise NotImplementedError("每一对都要使用对应的频率")
