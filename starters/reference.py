"""练习参考解。七题直接使用 labs 中已讲解的函数或类。"""
import math

from labs.deep00 import replace
from labs.deep04 import rope
from labs.deep06 import advantages
from labs.w01 import online, reference as attend
from labs.w03 import place
from labs.w04 import Pool
from labs.w05 import quantize


def token_mean(local, counts):
    if not local or len(local) != len(counts) or min(counts) < 0:
        raise ValueError("每个 rank 都需要一个非负计数")
    width = len(local[0])
    total = sum(counts)
    if not width or any(len(row) != width for row in local) or not total:
        raise ValueError("需要等长非空梯度，且至少有一个有效 token")
    result = []
    for column in zip(*local):
        weighted = math.fsum(n * g for n, g in zip(counts, column) if n)
        result.append(weighted / total)
    return result


def append(queries, keys, values, cache):
    heads, groups = len(queries), len(keys)
    if not heads or not groups or len(values) != groups or heads % groups:
        raise ValueError("需要整数个查询头共享一组 KV")
    cache.append((keys, values))
    copies = heads // groups
    outputs = []
    for head, q in enumerate(queries):
        group = head // copies
        history_k = [k[group] for k, _ in cache]
        history_v = [v[group] for _, v in cache]
        outputs.append(attend(q, history_k, history_v))
    return outputs


def snapshot(rows, at):
    newest = {}
    for entity, event, available, value in rows:
        if event > at or available > at:
            continue
        version = (event, available)
        if entity not in newest or version > newest[entity][0]:
            newest[entity] = (version, value)
    return {key: value for key, (_, value) in newest.items()}


def goodput(traces, ttft_limit, tpot_limit):
    if not traces:
        raise ValueError("需要至少一条请求")
    first = min(arrival for arrival, _ in traces)
    last = max(times[-1] for _, times in traces)
    if last <= first:
        raise ValueError("时间窗必须为正")
    passed = 0
    for arrival, times in traces:
        ttft = times[0] - arrival
        tpot = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 0.
        if ttft <= ttft_limit and tpot <= tpot_limit:
            passed += 1
    return passed, passed / ((last - first) / 1000)
