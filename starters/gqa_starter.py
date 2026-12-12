"""04 · GQA 与 KV Cache。运行 python3 starters/grade.py gqa。"""
from labs.w01 import reference as attend


def append(queries, keys, values, cache):
    """输入当前 token 的 Q、K、V 和历史缓存，返回所有查询头的输出。"""
    # TODO 约 12 行。Q 有 H 个头，K、V 各 G 个头，每头 d 维。
    # 头数为零、K/V 头数不等或 H 不能被 G 整除时抛出 ValueError。
    # 验证后只向 cache 追加一次 (keys, values)，保留 G 个头。
    # 对每个查询头，找出它所在的连续分组。沿时间轴取出这组 K 和 V。
    # 用 attend(单个查询向量, 历史键列表, 历史值列表) 包括当前步。
    raise NotImplementedError("让相邻查询头共用同一组 KV")
