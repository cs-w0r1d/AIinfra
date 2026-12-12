# 双库术语与符号表｜同一组数，为什么算出两个答案

> **30 秒直觉卡**　把两张地图拼起来，先确认方向、图例和比例尺一致。
>
> **核心问题**　同一个字母或指标在两篇文章里量的是同一件事吗？
>
> **先修清单**　□ 读懂表格　□ 分数与乘法

从 [LLM Atlas](https://github.com/cs-w0r1d/LLM) 切换到 [AI Infra](../README.md) 时，先核对三件事。张量的每条轴是什么？数字以什么为单位？平均值除以谁？下面保留两边原有记号，便于沿着[联学路线](joint.md)来回查。

## [核心直觉] 1. 把轴写在字母旁边

|含义|[LLM 的 KV 课](https://github.com/cs-w0r1d/LLM/blob/main/docs/01-06-kv.md)|[AI Infra 第 4 周](04.md)的容量与算术强度推导|
|---|---|---|
|并发序列数、模型层数|`B, L`|`B, L`|
|每条已缓存的位置数|`T` 或键长度 `T_k`|`S`，算本步注意力时含当前写入位置|
|查询头数、KV 头数|`H_q, H_kv`|`N, H`|
|每组查询头数|`H_q / H_kv`|`G = N / H`|
|单头维度、每元素字节数|`d, s`|`D, b`|

**先读形状。** [预备课](00.md)的隐藏状态 `[B,T,D]` 里，D 指整个位置的特征宽度。投影分头后，可把查询写成 `[B,T_q,H_q,d]`，键和值写成 `[B,T_k,H_kv,d]`，这里假设 K、V 等宽。交换位置和头的顺序需要转置相应的轴。省掉长度为 1 的批次轴时，纸面上的 `[T,H,d]` 仍表示一条完整序列。

**再读动作。** Q 是查询，K 是键，V 是值。每个查询头独立沿键位置做 [softmax](https://github.com/cs-w0r1d/LLM/blob/main/docs/01-03-attention.md)，再用所得权重对 V 求和。GQA 把相邻查询头分组共享 K、V。4 个查询头对应 2 个 KV 头时，映射为 `[0,0,1,1]`。[GQA 练习](../starters/gqa_starter.py)里的 `H,G` 分别表示查询头数与 KV 头数，在这个例子里分别为 4 和 2。

**算一条缓存。** 对等长、等宽的全注意力层，按未共享的逻辑位置计算，因子 2 包含 K 和 V。

$$
M_{\mathrm{KV}}=2BLT H_{\mathrm{kv}}d s=2BLSHD b
$$

1 条序列、32 层、8,192 个位置、8 个 KV 头、每头 128 维、BF16 每元素 2 字节，得到 1,073,741,824 字节，恰好 1 GiB。改用 32 个 KV 头的 MHA 是 4 GiB，全部查询共用一个 KV 头的 MQA 是 128 MiB。[分页器](../labs/w04.py)还要核对物理页共享和尾页空位，估算整机显存还需权重、工作区与运行时开销。

## [核心直觉] 2. 单位里最容易丢掉的三个因子

|写法|读法|快速复核|
|---|---|---|
|GB、GiB|1 GB 为十亿字节，1 GiB 为 2 的 30 次方字节|7B 参数表示约 70 亿个参数。BF16 裸权重约 14 GB，即 13.04 GiB|
|Gb/s、GB/s|小写 b 是位，大写 B 是字节，1 字节为 8 位|[400 Gb/s 链路](network.md)的单向名义速率为 50 GB/s，应用有效载荷还受协议、拓扑与竞争影响|
|FLOP、FLOP/s、FLOP/B|计算量、计算速率、每搬一字节的计算量|[Roofline](01.md) 中一次乘加计 2 FLOP，300 TFLOP/s 除以 2 TB/s 得 150 FLOP/B|

## [核心直觉] 3. 从训练样本到并行作业

|术语|含义与核对方法|
|---|---|
|token、BPE|token 是分词后的单位，一个汉字可能拆成多个 token。对照 [BPE 合并](https://github.com/cs-w0r1d/LLM/blob/main/docs/02-01-tokenization.md)时保留原始字节和规则顺序|
|logits、logprob|logits 是归一化前的分数，logprob 是对数概率。比较[训推两端](parity.md)时固定上下文、目标 token、温度和采样过滤|
|SFT、LoRA、QLoRA|SFT 用示范答案监督训练，LoRA 学习低秩增量，QLoRA 在冻结的量化基座上训练适配器。分别查[监督位置](https://github.com/cs-w0r1d/LLM/blob/main/docs/03-01-sft.md)和[可训练参数](paper12.md)|
|rank、DP、TP、PP、EP|rank 是进程在通信组内的编号。四种并行分别分数据、张量、流水阶段和专家。画[进程组](02.md)时标出哪个轴需要交换数据|
|DDP、FSDP|DDP 通常每个副本持有完整参数并同步梯度。全分片 FSDP 将参数、梯度与优化器状态分片，计算前按需聚合参数。检查[聚合时的峰值](https://github.com/cs-w0r1d/LLM/blob/main/docs/06-03-sharding.md)|
|AllReduce、ReduceScatter、AllGather|依次为归约后人人持有完整结果、归约后各持一片、收齐各片。用[环形实验](../labs/w02.py)检查传输量，再核对求和后如何除以有效 token 数|

## [数学推导 / 源码机制] 4. GRPO 同一组奖励的两种分母

GRPO 用同题多份回答的相对得分构造优势。令 N 表示该题的回答数，对应 LLM 讲义里的 G。先按完整提示分组，再计算去均值后的奖励。下面两式分别对应两库的教学脚本。

$$
\Delta_i=r_i-\bar r,\qquad
A_i^{\mathrm{LLM}}=\frac{\Delta_i}{\max\!\left(\sqrt{\sum_j\Delta_j^2/N},10^{-8}\right)}
$$

$$
A_i^{\mathrm{Infra}}=\frac{\Delta_i}{\sqrt{\sum_j\Delta_j^2/(N-1)}+10^{-6}}
$$

|输入奖励均为 `[1,0,0,0]`|标准差|正确回答的优势|每条错误回答的优势|
|---|---:|---:|---:|
|[LLM 03-07](https://github.com/cs-w0r1d/LLM/blob/main/docs/03-07-grpo.md) · [group_advantage](https://github.com/cs-w0r1d/LLM/blob/main/examples/03_advantage.py)，总体标准差设下界|0.433013|1.732051|−0.577350|
|[AI Infra 第 6 周](06.md) · [advantages](../labs/deep06.py)，样本标准差加稳定项|0.5|1.499997|−0.499999|

两边同分组都给零优势。单条回答时，前者可得到零，后者因样本标准差无定义而拒绝。[DAPO 论文课](paper06.md)又用总体标准差推导混合组。迁移用例时还要写清损失按回答平均还是按有效 token 平均，长短回答的相对权重会变。

## [核心直觉] 5. 从首字到每秒达标请求

Prefill 处理提示，最后一行分数可用于采样首个输出。Decode 把已生成的 token 送回模型，逐步生成后续输出。若从 0 ms 开始计时，输出在 40、43、54、58 ms 到达，首字延迟 TTFT 为 40 ms，相邻间隔 ITL 为 3、11、4 ms，平均间隔 TPOT 为 6 ms，端到端时延 E2E 为 58 ms。

- [LLM 的 SLO 示例](https://github.com/cs-w0r1d/LLM/blob/main/docs/06-08-slo.md)从实际发出计时，单 token 请求没有 TPOT，单独处理。达标吞吐 goodput 用固定到达窗口作分母，跟踪窗口内请求直到结束。
- [AI Infra 的调度模拟](08.md)从计划到达计时，单 token 请求在判定中记 TPOT 为 0。分母从最早到达延伸至最后完成，包含排空时间。
- **复算**　60 秒内发出的一批请求有 580 条达标，最后一条在第 65 秒结束，第一条在第 0 秒到达。固定同一组达标判定，两种分母分别给出每秒 9.67 和 8.92 条。比较报告前把时钟起点、达标条件、拒绝处理和分母写在表头。
