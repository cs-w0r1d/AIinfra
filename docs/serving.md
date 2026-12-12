# 单卡实战｜分块预填充、前缀缓存与语法约束

> **30 秒直觉卡**　餐厅既要快出第一道菜，还得照顾后续上菜的节奏和忌口清单。
>
> **核心问题**　分块、前缀复用和语法限制分别改变了哪一段延迟？
>
> **先修清单**　□ 连续批处理　□ 流式响应

同一台服务，一份 2,048 token 的长文和三份 128 token 的短问交替到达。你想让小问题先看到回答。把每步预算从 4,096 降到 512 有没有用？如果长文已经读过一次，答案会变吗？

先做[第 4 周的分页实验](04.md)，理解一页为什么必须带上历史。再复习[闭环流式测量](bench.md)和[开放环网关](gateway.md)。本节的 **CPU 自测验证协议与计数**，后面的 vLLM 命令供有设备时采集数据。没有随课提供 GPU 成绩。

## [核心直觉] 1. 算一轮调度，再运行客户端

假设已有 4 条请求在这几步里每步各要解码一个 token，剩下的预算全部给一份新长文。先忽略页对齐、抢占、其它请求和提前停止。

|本步总预算|先用掉|长文还能算|2,048 个位置至少用几步|
|---:|---:|---:|---:|
|4,096|4|2,048|1|
|512|4|508|5|

小预算把一次大计算拆成几次，可能缩短正在输出的请求等下一段文字的时间。每步调度和发射又有成本，长文的首段可能更迟。若长文已命中 2,032 个位置，剩余 16 个位置在两种预算下都能放进这一步。**先核实每条实际需要重算多少位置，再解释预算收益。** 参阅 [V1 分块策略](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/configuration/optimization.md#L87-L116)和[调度器中的 token 预算](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L735-L858)。

在仓库根目录运行，Python 3.11+ 标准库即可。

```bash
python3 -B gpu_labs/serve_bench.py --self-test
python3 -B labs/grammar.py
python3 -B -m unittest discover -s tests -p test_serving.py -v
```

第一条在回环地址临时启动模拟服务，应看到 `CPU mock OK`。它用集合模拟缓存、返回两段正文并报告 3 个生成 token。第二条的结果在第 5 节核对。第三条还构造了 HTTP 503、迟发、断流和用量不符等情况。

## [数学推导 / 源码机制] 2. 一张卡启动 Qwen2.5-7B

选择独占的 Linux NVIDIA GPU、兼容驱动和 Python 3.12。建议从支持 BF16 的 24 GiB 卡起步。以约 76 亿参数、每个 2 字节粗算，仅权重约 14.2 GiB。模型的实际层数、KV 头数和分词器以本地快照为准。假如是 28 层、每层 4 个 KV 头、头维 128、BF16，8 条各占 4,096 个位置的 KV 另需 1.75 GiB。

$$
2 \times 28 \times 4 \times 128 \times 2 \times 8 \times 4096
= 1{,}879{,}048{,}192\ \mathrm{bytes}
$$

运行时、激活和工作区还要留空间。准备好获准使用的完整 [Qwen2.5-7B-Instruct 快照](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)，记录提交号。按[上游安装说明](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/installation/gpu.cuda.inc.md)确认驱动支持下例的 CUDA 13.0 wheel。另建环境，避免改动其它实验的 PyTorch。

```bash
python3.12 -m venv .venv-serve
. .venv-serve/bin/activate
python -m pip install "vllm==0.35.0" --extra-index-url https://download.pytorch.org/whl/cu130
vllm download-kernels
vllm --version
vllm serve --help=all
nvidia-smi
ss -ltn 'sport = :9009'
```

**终端 A**　将路径改为本地快照目录。在 Bash 下执行下面的函数，保持前台运行。使用分配给本作业的单卡，保留原有设备掩码。首次选大预算并关闭自动前缀缓存（APC）。端口如已占用，同步替换两边端口。每换一行配置，先用 Ctrl+C 关闭自己启动的服务，确认卡已释放。

```bash
MODEL=/absolute/path/to/Qwen2.5-7B-Instruct
serve_qwen_lab() {
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" vllm serve "$MODEL" \
    --host 127.0.0.1 --port 9009 --served-model-name lab \
    --dtype bfloat16 --generation-config vllm --enforce-eager \
    --max-model-len 4096 --max-num-seqs 8 --block-size 16 \
    --gpu-memory-utilization 0.90 --enable-prompt-tokens-details \
    --enable-chunked-prefill --max-num-batched-tokens "$1" "$2"
}
serve_qwen_lab 4096 --no-enable-prefix-caching
```

留存启动命令、日志、GPU 型号与驱动、软件版本、实际可用 KV 块数和后端。这里固定 eager 以减少初次部署的图捕获开销。若显存不足，先核对其它进程和实际精度，再把所有组的 `--max-num-seqs` 一起降到 4，从头测。仍失败时保留日志并停止该配置，换有足够显存的卡。量化模型需要单独基线。

|组|终端 A 调用|终端 B 的 APC 声明|首选比较|
|---|---|---|---|
|A|`serve_qwen_lab 4096 --no-enable-prefix-caching`|off|基线|
|B|`serve_qwen_lab 512 --no-enable-prefix-caching`|off|和 A 比较预算|
|C|`serve_qwen_lab 4096 --enable-prefix-caching`|on|和 A 比较缓存|
|D|`serve_qwen_lab 512 --enable-prefix-caching`|on|和 B 比较缓存，和 C 比较预算|

保持分块功能打开。vLLM 0.35.0 对部分生成模型[明确警告强制关闭可能导致崩溃或结果错误](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py#L3107-L3129)。大预算允许整段预填充，忙时仍可能切块。实验只支持判断不同 token 预算的效果。

## [数学推导 / 源码机制] 3. 给四组服务发送同一份开放环流量

**终端 B**　在仓库根目录等服务就绪，用 `/v1/models` 核对别名。下例是 A 组的第一轮。下一组将 `group` 和 `apc` 按表一起替换，下一轮另取 `trial`。每轮新建目录，保留失败记录。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:9009/v1/models
group=A
apc=off
trial=1
out="serve-$group-$trial"
mkdir "$out" && (
  rc=0
  for prefix in cold warm; do
    curl --noproxy '*' -fsS http://127.0.0.1:9009/metrics > "$out/$prefix-before.txt" || rc=1
    status=0
    python3 -B gpu_labs/serve_bench.py --model lab --port 9009 \
      --prefix "$prefix" --apc "$apc" --requests 100 --rps 4 --workers 32 \
      --max-tokens 32 --first-ms 500 --done-ms 3000 --min-pass 0.95 \
      --max-lag-ms 25 --json "$out/$prefix.json" || status=$?
    echo "$prefix exit=$status"
    if [ "$status" -ne 0 ]; then rc=1; fi
    curl --noproxy '*' -fsS http://127.0.0.1:9009/metrics > "$out/$prefix-after.txt" || rc=1
  done
  exit "$rc"
)
```

[客户端源码](../gpu_labs/serve_bench.py)只连接本机，使用 `/v1/completions` 和内置的合成 ID。按每四条一长三短投放，不等上一条响应。先用低速验证协议，再逐档把所有组的到达率一起提高到能观察到重叠的区间。若 250 ms 内上一条早已完成，低负载下看不出干扰很合理。正式比较前固定速率、阈值和轮数。

**核对输入。** `payload` 在最后一页的首个位置放不同 ID，使请求只共享整段前缀。长短两类的第一个 ID 不同。关闭额外特殊 token，指定贪心解码、忽略 EOS、保留特殊 token 文本，核对返回的输入和输出长度。这是固定工作量的合成测试，无法评价回答质量。

**核对冷热。** 两组先各发一长一短预热，记录在 `warmup`，不计入吞吐。每次进程运行都生成新的[缓存隔离标识](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/prefix_caching.md#L85-L99)。cold 给每条请求不同的 `cache_salt`，warm 在预热和正式请求间共享。两边发送的 token ID 完全相同。这里的冷指前缀不可复用，模型已经加载。查看[补全接口的缓存统计](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/completion/serving.py#L637-L650)，逐条核对 `usage.prompt_tokens_details.cached_tokens`。

|配置|长文预期命中|短问预期命中|先检查什么|
|---|---:|---:|---|
|APC 关，两种盐策略|0|0|若有命中，检查进程和开关|
|APC 开，cold|0|0|若有命中，检查 salt 是否传递|
|APC 开，warm，页未驱逐|2,032|112|若只有部分命中，查抢占、驱逐及页长|

100 条无失败且完整复用时，预测命中比例为 59,200 / 60,800，约 97.37%。这个分母数 token，不能解读为 97.37% 的请求命中。用前后两份 `/metrics` 对照 [prefix_cache_hits 与 prefix_cache_queries](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/metrics/loggers.py#L675-L693) 的同标签计数器增量。外部采样窗口包含两条预热，且计数器可能延后更新。核对时间窗、预热、重算和其它流量后再解释差异。分母为零时留空。

## [工程反例 / 排障深水区] 4. 把退化写进验收条件

设第一个请求的计划时刻为零，总共 N 条，速率为 r。每条记录相对计划时刻的发包迟发量 `lag_ms`、第一段非空正文 `first_ms` 和完整结束标志 `done_ms`。客户端线程不足造成的等待也计入。计划投放是开环，但严重迟发会改变服务实际收到的流量，应标记本轮无效。超时设置是套接字等待上限。

$$
t_i = \frac{i}{r},\qquad
T = \max\left(\frac{N}{r},\ t_{\mathrm{drained}}\right),\qquad
G = \frac{N_{\mathrm{passed}}}{T}
$$

`stats` 同时给全体、长文和短问。G 的单位是达标请求每秒，三组用同一个窗口。成功请求报告的生成量除以 T 得到 `output_tps`。首段和完成的 P95 仅统计成功者、取向上取整的秩。失败进入总尝试数。原始行的 `max_chunk_gap_ms` 是相邻可见文本事件的最大间隔，只有一段时为 null。SSE 允许合并多个 token，不能把它当逐 token 间隔。

**先约定本次作业的判定。** 任何 HTTP 或协议失败、最长迟发超过 25 ms、预热异常、冷热命中方向不符，先查 `issues` 和原始行。无可用计数时拒绝推断。程序只检查每类是否观察到预期的零或正命中，部分驱逐需另查上表。成功且首段不超过 500 ms、完成不超过 3,000 ms 才算达标，长短两类各需至少 95%。任何一项不满足都返回非零。100 条里只有 25 条长文，出现两条超标就只剩 92%。

**再比较回归。** 每个负载至少做三轮配对，交替正序和逆序，组内也轮换冷热顺序。预先约定候选每轮须满足上述条件，且相对已达标基线的配对 goodput 变化中位数不得低于 −5%。基线未达标时先找双方均达标的负载。若两组都在 4 请求每秒全部通过且每轮正好 25 秒，二者都得到 4 请求每秒。此时只能断言通过该负载，继续扫速率并在留出窗口重测。三轮的波动范围不能当作置信区间。保留每轮配置、退出码、环境、日志、原始 JSON、计数器快照和失败解释。

## [数学推导 / 源码机制] 5. 让输出严格遵守语法要付多少代价

要求生成 `{"ok":true}` 或 `{"ok":false}`。读到 `{"ok":` 后，词表里的 `true`、`false` 和 `tr` 都有合法续写。`trueX` 多了一个字符，必须整枚拒绝。选了 `tr` 后，`ue}` 可以一步跨过值和右括号。此时才允许结束标记 EOS。试读 [grammar.py](../labs/grammar.py) 的 `allowed`，然后把重复次数改成 1。

```bash
python3 -B labs/grammar.py --repeats 1
python3 -B labs/grammar.py --repeats 100
```

这里用已消费的前缀表示有限状态机（FSM）的状态。把不合法 token 的 logit 置为负无穷，在剩余集合上重新归一化。若合法集合为空，应报告约束冲突。脚本用固定偏好顺序模拟贪心选择，4 步、每步 8 个候选，重复 100 次逐步扫描要检查 3,200 次。若按状态缓存合法集合，首次访问总共检查 32 次，以后查表。程序同时执行两条路径验证一致性。这个 100 倍只比较候选检查次数，未计入编译、查表、模型前向和显存访问。

|实现路径|可以预计算什么|每步还剩什么|
|---|---|---|
|[Outlines Core](https://github.com/dottxt-ai/outlines-core/blob/116a7c381b446814fdfc9b2b28bea7ca4f900aae/README.md#outlines-core) 的正则索引|把正则状态和词表合成状态到 token 转移的索引|按当前状态取合法 ID，采样后推进状态。更复杂的正则会增大编译和索引成本|
|[XGrammar 的经典设计](https://arxiv.org/abs/2411.15100)|文法预处理，缓存与栈上下文无关的 token 判断|按当前解析栈处理依赖上下文的候选，生成掩码并与模型执行重叠。无限制嵌套需记住未闭合的层级，普通有限状态机不够|

假设词表 128,000，每个候选只占 1 bit，一行掩码 16,000 字节，批量 64 的完整掩码每步 1,024,000 字节。若预存 1,024 行则为 15.625 MiB。真实实现还可能压缩、复用或在设备端生成。检查 CPU 文法编译队列、主机到设备拷贝、GPU 应用掩码和采样是否在关键路径，不能直接把字节数换算为额外时延。不同文法、词表或特殊 token 规则不能误用同一索引。

**真机小试。** 另开一轮，终端 A 在启动参数中加 `--structured-outputs-config.backend xgrammar`，按[当前版本接口](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/structured_outputs.md)提交严格枚举。这里的 Outlines 用于对照机制，不能直接当成该版本的服务端选项。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:9009/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model":"lab","temperature":0,"max_tokens":32,
    "messages":[{"role":"user","content":"Is 2+2=5? Return JSON with a boolean ok."}],
    "structured_outputs":{"choice":["{\"ok\":true}","{\"ok\":false}"]}
  }'
```

检查 `finish_reason`、完整 JSON、字段类型和答案是否为 false。若返回 true，语法通过、事实错误。不要沿用固定长度实验的忽略 EOS 设置。比较无约束、第一次使用文法、重复使用文法时，固定模型与提示、关闭 APC、先预热模型，分开记录编译时间、首段、输出长度、结束原因、每秒正确答案数。更换许多不同 schema 会降低编译复用率。缩短生成上限再试一次，看看截断如何让每步都合法的前缀最终无法解析。

接着用[部署选型](portable.md)检查换设备后还可沿用哪些证据。
