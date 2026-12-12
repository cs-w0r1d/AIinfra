"""06 · GRPO 组内优势。运行 python3 starters/grade.py grpo。"""
from statistics import fmean, stdev


def advantages(batch, eps=1e-6):
    """batch 的每项有 .prompt 和 .reward。按输入顺序返回优势元组。"""
    # TODO 约 12 行。收集同一 prompt 对应的全部下标，允许交错出现。
    # 任何一组少于两条回答都要抛出 ValueError。
    # 用 fmean、stdev 算组内均值与样本标准差，在标准差外加 eps。
    # 同分组的优势全为 0。按原下标回填，每条回答返回一个数。
    raise NotImplementedError("按完整提示分组，按输入顺序回填")
