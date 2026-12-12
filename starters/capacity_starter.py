"""08 · 双时限下的达标吞吐。运行 python3 starters/grade.py capacity。"""


def goodput(traces, ttft_limit, tpot_limit):
    """输入 (到达毫秒, 各 token 发出毫秒列表) 序列，返回 (达标数, 达标请求/秒)。"""
    # TODO 约 12 行。每条请求都已完成，时间戳有序，至少有一个 token。
    # 首字延迟 TTFT 从到达算起。TPOT 取相邻输出间隔均值，单字记 0。
    # 两个指标均不超过各自上限才算通过，所有时限以毫秒计。
    # 用整批最早到达至最晚完成的秒数作分母，包含超时请求。
    # 整批为空或总时长不为正时抛出 ValueError。
    raise NotImplementedError("逐请求判定，再按整批时间窗计算达标吞吐")
