# 选修实验｜测量本机推理服务的首段延迟和吞吐

读完[第 4 周](04.md)后，用这个实验回答一个问题。将并发从 1 提到 4，成功输出量能否增加，同时守住首段延迟的目标？

## 先在 CPU 上验证计时器

从仓库根目录运行 [stream_bench.py](../labs/stream_bench.py)，只需 Python 3.11+ 标准库。

```bash
python3 labs/stream_bench.py
```

无参模式会临时在本机回环地址的空闲端口运行模拟服务器，完成后关闭。预期看到 `Mock SSE OK`。模拟服务器先发心跳和角色，再等 25 ms 发第一段正文、等 15 ms 发下一段，最后报告 3 个生成 token。客户端必须识别出 2 段正文、3 个 token，不能把角色当成首段。自检还覆盖缺少 token 用量、HTTP 503 和未收到结束标志的断流。**这些检查已在 CPU 上运行，仅验证客户端。以下 GPU 实验尚未实测。**

### 读一次流式响应

OpenAI 兼容的聊天接口常用 SSE（服务器发送事件）。空行结束一条事件，多个 `data:` 字段可以属于同一事件。HTTP 分包边界、SSE 事件边界和模型分词边界彼此独立。下面是省略元数据的示意。

```text
data: {"choices":[{"delta":{"role":"assistant"}}]}

data: {"choices":[{"delta":{"content":"a b"}}]}

data: {"choices":[{"delta":{"content":" c"}}]}

data: {"choices":[],"usage":{"completion_tokens":3}}

data: [DONE]
```

先看 `events` 怎样按空行拼接，再看 `request` 如何只在首个非空的 `delta.content` 记录首段时间，最后看 `benchmark` 如何用所有请求共享的墙钟窗口计算吞吐。脚本只支持单选文本输出，要求接口接受 `stream_options.include_usage`，忽略单独的思考字段和工具调用。

## 用一张 GPU 做对照

准备一台已安装兼容驱动和 vLLM 0.35.0 的 Linux GPU 主机，以及获准使用、已完整下载的 Qwen2.5-1.5B-Instruct 本地模型目录。请记录模型快照提交号。对照已核查的 [vLLM 0.35.0 快速入门](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/quickstart.md#L209-L249)。本例把模型来源改为本地目录。没有这些条件时，仅完成上面的客户端自检。

**终端 A**　确认没有其他任务占用测试卡和 9009 端口。有占用就换空闲端口，并同步修改客户端参数。避开云端保留的 8000、8001、8080 等端口。只监听本机，不开启公网转发。把路径换成实际快照目录。

```bash
nvidia-smi
vllm --version
ss -ltn 'sport = :9009'
MODEL=/absolute/path/to/Qwen2.5-1.5B-Instruct
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" \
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

## 看懂结果再写结论

|输出|口径与陷阱|
|---|---|
|`first_ms`|发起 HTTP 请求到第一段非空正文，包含本机新建连接。是可见首段的 TTFT 近似，若服务合并 token 或先输出隐藏推理，就不能还原模型首 token 时刻。|
|`done_ms`|发起请求到完整读取 `[DONE]`，含流尾统计。不能用分段数估算逐 token 间隔。|
|`p50/p95/p99`|仅取成功样本，排序取向上取整的秩。例如 100 条中的第 99 条。样本少时 P99 很不稳定，报告失败率和样本量，正式结论扩大样本并观察多轮波动。|
|`requests_per_s`|成功请求数除以整批墙钟秒数。单次延迟从线程实际发起请求计，不含在线程池里等候的时间。|
|`completion_tokens_per_s`|成功请求报告的生成 token 总数除以整批墙钟秒数。任一成功请求缺少用量就显示 unavailable。输出长度上限不等于实际长度。|

这是闭环负载，每个工作线程完成才发下一条。服务一慢，客户端发出请求的速率也会下降，不能凭此推断固定到达率下的排队尾延迟。每请求使用新连接，`--timeout` 是套接字等待超时，非整条请求的硬截止时间。出现失败时脚本返回非零状态，先核对端口、模型别名、接口格式和服务日志，再重新测量。

**交付练习。** 建表记录卡型、驱动、模型版本、缓存开关、并发、实际输出量、首段 P95、完成 P99、失败率和生成吞吐。假设目标为首段 P95 不超过 300 ms 且无失败，某组并发 4 的吞吐翻倍但首段 P95 达 410 ms，能否上线？该配置未达目标。补测并发 2 和 3，找出达标的最高吞吐，再用独立到达的请求和代表性长度分布复核。
