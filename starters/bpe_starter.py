"""00 · BPE 的一次合并。运行 python3 starters/grade.py bpe。"""


def replace(seq, pair, new_id):
    """把单个文档中相邻的 pair 合成 new_id，返回新的 ID 列表。"""
    result = []
    i = 0
    # TODO 约 10 行。用 i 记录第一个尚未处理的 ID。
    # 1. 若还有两项可读，比较它们组成的元组与 pair。
    # 2. 命中时写一个 new_id，跳过两项。否则原样写一项。
    # 3. 不能回看已经写出的 ID。检查 [7, 7, 7] 的末项。
    raise NotImplementedError("从左到右做一次不重叠合并")
