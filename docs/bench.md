# 选修实验｜测量本机推理服务的首段延迟和吞吐

> **30 秒直觉卡**　电话接通后先听见一个字，过一会儿才听完整句话。
>
> **核心问题**　客户端能从流式响应里可靠测出哪些时间？
>
> **先修清单**　□ HTTP 请求　□ 分位数

读完[第 4 周](04.md)后，用这个实验回答一个问题。将并发从 1 提到 4，成功输出量能否增加，同时守住首段延迟的目标？

## [核心直觉] 先在 CPU 上验证计时器

从仓库根目录运行 [stream_bench.py](../labs/stream_bench.py)，只需 Python 3.11+ 标准库。

```bash
python3 labs/stream_bench.py
```

无参模式会临时在本机回环地址的空闲端口运行模拟服务器，完成后关闭。预期看到 `Mock SSE OK`。模拟服务器先发心跳和角色，再等 25 ms 发第一段正文、等 15 ms 发下一段，最后报告 3 个生成 token。客户端必须识别出 2 段正文、3 个 token，不能把角色当成首段。自检还覆盖缺少 token 用量、HTTP 503 和未收到结束标志的断流。**这些检查已在 CPU 上运行，仅验证客户端。以下 GPU 实验尚未实测。**

### [数学推导 / 源码机制] 读一次流式响应

OpenAI 兼容的聊天接口常用 SSE（服务器发送事件）。空行结束一条事件，多个 `data:` 字段可以属于同一事件。HTTP 分包边界、SSE 事件边界和模型分词边界彼此独立。下面是省略元数据的示意。

```text
data: {"choices":[{"delta":{"role":"assistant"}}]}

data: {"choices":[{"delta":{"content":"a b"}}]}

data: {"choices":[{"delta":{"content":" c"}}]}

data: {"choices":[],"usage":{"completion_tokens":3}}

data: [DONE]
```

先看 `events` 怎样按空行拼接，再看 `request` 如何只在首个非空的 `delta.content` 记录首段时间，最后看 `benchmark` 如何用所有请求共享的墙钟窗口计算吞吐。脚本只支持单选文本输出，要求接口接受 `stream_options.include_usage`，忽略单独的思考字段和工具调用。

## [核心直觉] 用一张 GPU 做对照

准备一台已安装兼容驱动和 vLLM 0.35.0 的 Linux GPU 主机，以及获准使用、已完整下载的 Qwen2.5-1.5B-Instruct 本地模型目录。请记录模型快照提交号。对照已核查的 [vLLM 0.35.0 快速入门](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/quickstart.md#L209-L249)。本例把模型来源改为本地目录。没有这些条件时，仅完成上面的客户端自检。

**终端 A**　确认没有其他任务占用测试卡和 9009 端口。有占用就换空闲端口，并同步修改客户端参数。避开云端保留的 8000、8001、8080 等端口。只监听本机，不开启公网转发。把路径换成实际快照目录。

```bash
nvidia-smi
vllm --version
ss -ltn 'sport = :9009'
MODEL=/absolute/path/to/Qwen2.5-1.5B-Instruct
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" vllm serve "$MODEL" \
  --served-model-name lab --host 127.0.0.1 --port 9009 \
  --max-model-len 2048 --max-num-seqs 8 --dtype half \
  --gpu-memory-utilization 0.8 --no-enable-prefix-caching
```

**终端 B**　等服务加载完成，在仓库根目录运行。脚本固定连接 127.0.0.1，不跟随重定向，不读取密钥，不使用代理。只向自己启动的服务发送内置合成问题。输出只含计数、时间和错误类别。服务端仍可能自行记录输入，请避免使用任何私有样本。

```bash
python3 labs/stream_bench.py --model lab --requests 1 --timeout 180
python3 labs/stream_bench.py --model lab --requests 8 --concurrency 4
python3 labs/stream_bench.py --model lab --requests 100 --concurrency 1 --max-tokens 64
python3 labs/stream_bench.py --model lab --requests 100 --concurrency 4 --max-tokens 64
```

第一条同时验证模型能返回正文和结束标志，单独保存为服务就绪后的首请求，**不含模型加载时间**。第二条预热，后两条才是对照。交替顺序至少重复三组，记录每组成功数。要研究重复前缀，则在终端 A 用 Ctrl+C 结束自己启动的进程，改为 `--enable-prefix-caching` 后重跑全套。固定问题会偏向高复用场景，短提示还可能只命中少量整页，结合引擎缓存指标解释结果。实验结束关闭自己启动的服务。

## [数学推导 / 源码机制] 看懂结果再写结论

|输出|口径与陷阱|
|---|---|
|`first_ms`|发起 HTTP 请求到第一段非空正文，包含本机新建连接。是可见首段的 TTFT 近似，若服务合并 token 或先输出隐藏推理，就不能还原模型首 token 时刻。|
|`done_ms`|发起请求到完整读取 `[DONE]`，含流尾统计。不能用分段数估算逐 token 间隔。|
|`p50/p95/p99`|仅取成功样本，排序取向上取整的秩。例如 100 条中的第 99 条。样本少时 P99 很不稳定，报告失败率和样本量，正式结论扩大样本并观察多轮波动。|
|`requests_per_s`|成功请求数除以整批墙钟秒数。单次延迟从线程实际发起请求计，不含在线程池里等候的时间。|
|`completion_tokens_per_s`|成功请求报告的生成 token 总数除以整批墙钟秒数。任一成功请求缺少用量就显示 unavailable。输出长度上限不等于实际长度。|

这是闭环负载，每个工作线程完成才发下一条。服务一慢，客户端发出请求的速率也会下降，不能凭此推断固定到达率下的排队尾延迟。每请求使用新连接，`--timeout` 是套接字等待超时，非整条请求的硬截止时间。出现失败时脚本返回非零状态，先核对端口、模型别名、接口格式和服务日志，再重新测量。

## [工程反例 / 排障深水区] 样本 P95 达标，证据够强吗？

先做一个课堂构造。比较两个版本，各发 100 条请求，全都完成。甲有 95 条在 120 ms 收到正文，其余 5 条等了 900 ms。乙只有 1 条等了 900 ms。脚本对两组都报 P95 为 120 ms，因为排序后第 95 条落在快的一侧。假设工程目标为至少 95% 的尝试在 300 ms 内看到正文且最终完整结束，甲刚好踩线，乙留了余地。再把甲最慢的 5 条改为 HTTP 503，报告中的成功样本 P99 竟从 900 ms 降到了 120 ms。用户仍有 5 次未达目标。

**把每次尝试变成一道判断题。** 记超时或失败为一次未达标，同一条只计一次。若每次尝试相互独立、来自同一稳定分布，未达标概率为 q，则 n 条中的未达标数 X 服从二项分布。想用较强证据支持 `q < 0.05`，先反问，假如实际 `q ≥ 0.05`，观察到这么少甚至更少的未达标有多常见？q 越大，这件事越难发生，所以只需计算最宽松的边界 q=0.05。

观察到 k 条未达标时，把 `C(n,i) × 0.05ⁱ × 0.95ⁿ⁻ⁱ` 从 i=0 加到 k。若事先选定单侧检验的显著性水平为 5%，在 100 条中看到 1 条未达标，得到约 0.0371，可以拒绝上述假设。看到 2 条时为 0.1183，看到 5 条时达 0.6160，证据都不足。这些是给定假设下出现相应数据的概率，不能解释为系统有多大概率符合目标。即便全部达标，也需 `0.95ⁿ ≤ 0.05`，即至少 59 次独立尝试，才能通过这项检验。

**在仓库根目录做一次不发请求的复核。** 用合成结果替换网络调用，保留原来的线程池、错误处理与分位数计算。每行依次查看返回码、成功样本的首段分位数与上面的累积概率。合成的首段时间只用于核对统计逻辑，这次运行的墙钟吞吐没有性能含义。

```bash
python3 -B - <<'PY'
from contextlib import redirect_stdout
from io import StringIO
from math import comb
from types import SimpleNamespace
from unittest.mock import patch
from labs import stream_bench as b
args = SimpleNamespace(requests=100, concurrency=1, port=0,
                       model="fixture", max_tokens=8, timeout=1)
for k, fail in [(1, False), (2, False), (5, False), (5, True)]:
    rows = [b.Result(.12, .20, 2, 3)] * (100-k)
    rows += [b.StatusError("HTTP 503") if fail else b.Result(.9, 1, 2, 3)
             for _ in range(k)]
    buf = StringIO()
    with patch.object(b, "request", side_effect=rows), redirect_stdout(buf):
        code = b.benchmark(args)
    line = next(s for s in buf.getvalue().splitlines() if s.startswith("first_ms"))
    tail = sum(comb(100,i)*.05**i*.95**(100-i) for i in range(k+1))
    print(code, line, round(tail, 4))
PY
```

前三行返回码应为 0，最后一行为 1。若还有零失败的单独硬条件，最后一组直接淘汰。试把 5 个慢请求改成 6 个，观察第 95 个位置怎样跨过分界。最后回到真机，共享一个调度队列的请求会一起变慢，重复同一道题也无法代表真实输入分布。先用探索轮选并发，再用留出的会话和独立时间窗检验，保留各窗达标数与总数。若异常集中在少数窗口，应按独立窗口分析波动，不能把同一次阻塞影响的上百条请求当成上百次独立取证。

关联性到底能差多少？设有 4 个彼此独立的窗口，每窗 25 条请求。每窗有 5% 概率整窗阻塞，否则全部达标。随机挑一条仍有 5% 概率未达标，但观察到 100 条全通过的概率是 `0.95⁴ ≈ 81.45%`。若误按独立请求算，则只有 `0.95¹⁰⁰ ≈ 0.59%`。同一份完美成绩在两套流量结构下，足以得出相反的检验结论。

**交付练习。** 建表记录卡型、驱动、模型版本、缓存开关、并发、实际输出量、首段 P95、完成 P99、失败率和生成吞吐。假设目标为首段 P95 不超过 300 ms 且无失败，某组并发 4 的吞吐翻倍但首段 P95 达 410 ms，能否上线？该配置未达目标。补测并发 2 和 3，找出达标的最高吞吐，再用独立到达的请求和代表性长度分布复核。
