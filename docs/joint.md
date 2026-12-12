# 双库联学｜12 周从读懂模型到交付实验报告

> **30 秒直觉卡**　转乘两条线路时只经过一次共同站点，省下的时间留给实地走路。
>
> **核心问题**　如何把模型原理和系统实验串成可验收的十二周？
>
> **先修清单**　□ 每周可用时间　□ 一个感兴趣的方向

如果一条请求的提示长度翻倍，首字要多等多久？前两周先弄清模型读了什么，中间六周算它要搬多少数据，最后四周挑一个真实任务核对预测。每周留下一个别人可以复核的结果。

[LLM Atlas](https://github.com/cs-w0r1d/LLM) 用来学架构、训练目标与应用，[AI Infra](../README.md) 用来追源码、做实验和定位故障。每周与 [LLM 联学路线](https://github.com/cs-w0r1d/LLM/blob/main/guides/route.md)对应。这里给出系统实验的命令和验收条件，同一主题做一次即可。若只学系统，可直接走[原版 56 天日历](plan.md)。遇到同一个字母换了含义，查[双库术语与符号表](glossary.md)。

## [核心直觉] 第一阶段 · 第 1–2 周，从图到可训练的模型

先翻 [LLM 的 52 张图](https://cs-w0r1d.github.io/LLM/figures.html)和 [AI Infra 的 12 张图](pictures.md)。每张图只问“输入是什么，哪一步改变了状态”。第一遍浏览 LLM 模块 01、02、03 的小节问题，复杂推导留到实验卡住时再查。

|联学周|动手前先读|周末验收|
|---|---|---|
|1|按需补读模块 00 的[张量与广播](https://github.com/cs-w0r1d/LLM/blob/main/docs/00-01-tensors.md)、[矩阵求导](https://github.com/cs-w0r1d/LLM/blob/main/docs/00-02-calculus.md)、[概率与信息量](https://github.com/cs-w0r1d/LLM/blob/main/docs/00-03-probability.md)、[矩阵几何](https://github.com/cs-w0r1d/LLM/blob/main/docs/00-04-geometry.md)。再读[解码器](https://github.com/cs-w0r1d/LLM/blob/main/docs/01-02-transformer.md)、[因果掩码](https://github.com/cs-w0r1d/LLM/blob/main/docs/01-03-attention.md)、[分词](https://github.com/cs-w0r1d/LLM/blob/main/docs/02-01-tokenization.md)|跟算[预备课](00.md)，画出三个 token 的可见区域，标出每行预测谁。做[填空题](practice.md)里的 BPE 和 RoPE|
|2|[预训练目标](https://github.com/cs-w0r1d/LLM/blob/main/docs/02-03-objectives.md)、[SFT](https://github.com/cs-w0r1d/LLM/blob/main/docs/03-01-sft.md)、[GRPO](https://github.com/cs-w0r1d/LLM/blob/main/docs/03-07-grpo.md) 和[复制序列实验](https://github.com/cs-w0r1d/LLM/blob/main/docs/08-02-training.md)|比较基线、移除位置向量、只读自身三组整串正确数。再做[网页自测](https://cs-w0r1d.github.io/LLM/practice.html)，留一道错题解释原因|

**跑一个模型就够了。** 在 LLM 仓库根目录用 Python 3.10+ 和独立虚拟环境运行 [08_train.py](https://github.com/cs-w0r1d/LLM/blob/main/examples/08_train.py)。以下命令适用于 Linux 或 macOS。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 examples/08_train.py
```

若只有 AI Infra 和 Python 3.11+ 标准库，在 AI Infra 根目录分别运行 `python3 labs/deep00.py` 和 `python3 labs/deep00.py --local`。改成交两组末行预测，解释为什么只看最后一个符号就分不清前面的 A 和 B。两份实验的任务不同，保留各自的评价指标。

## [核心直觉] 第二阶段 · 第 3–8 周，让预测经得起反例

这一段直接进 AI Infra 主课，LLM 模块 06 的[分块注意力](https://github.com/cs-w0r1d/LLM/blob/main/docs/06-02-flash-attention.md)、[并行策略](https://github.com/cs-w0r1d/LLM/blob/main/docs/06-04-parallelism.md)与[推理服务](https://github.com/cs-w0r1d/LLM/blob/main/docs/06-06-serving.md)留作速查。下列命令都在 AI Infra 根目录运行。每次先记预测，再固定随机种子、只改一个条件，最后写下什么结果会推翻预测。两章合读的周，第二章只做表中指定的对照。

|联学周|主课与实验|周末验收|
|---|---|---|
|3|[01 算子](01.md)与[硬件演进](hardware.md)。运行 `python3 labs/w01.py --m 161`，再把 161 换成 162|提交带单位的 Roofline 表，解释为何理论瓶颈在此处切换。完成 Online Softmax 填空|
|4|[02 分布式训练](02.md)。运行 `python3 labs/w02.py --dp 2`，结合[网络](network.md)与[存储](storage.md)追一条慢步|重算变长批次梯度，画出读数据、反向和归约的时间线，给等待与传输各找一项证据|
|5|[03 整组调度](03.md)与[可靠性](reliability.md)。运行 `python3 labs/w03.py --small-jobs 4`|对照两种放置策略，圈出双卡任务等待的原因。再读一次 Kineto 时间图，说明哪些区间重复计时|
|6|[04 推理](04.md)跑 `python3 labs/w04.py` 并对照 `--isolate`。[05 量化](05.md)跑 `python3 labs/w05.py` 比较组长 16 与 4|分别报告 KV 物理页数、权重存储字节估算和输出误差。说明还缺什么数据才能判断速度|
|7|[06 训推对账](06.md)与[RL 流水线](rlinfra.md)追一条轨迹。[07 数据回放](07.md)运行 `python3 labs/w07.py --lag 2`，再改为 3|给每条轨迹标出行为策略版本，复算一组优势。找出一条离线可见、决策时不可见的记录|
|8|[08 容量项目](08.md)运行 `python3 labs/w08.py --rate 45`，再用 `python3 labs/sweep.py` 复核|给出一页容量建议，分别标明单种子的总体达标率、多种子的长请求达标率和撤回条件。用[独立考核](challenge.md)检查拒绝请求如何计数|

**只选一个方向加深。** 从下表选一行，在第 3–8 周内用 2–3 个工程题和 4–6 篇[论文课](research.md)替换相应周的拓展阅读。工程题需额外依赖时，先按[复跑指南](reproduce.md)审计已有记录。

|方向|工程题候选|先读四篇论文课|
|---|---|---|
|算子与压缩|[注意力计时](attention.md)、[PTQ](ptq.md)、[编译](compiler.md)|[FA4](paper01.md)、[异常值](paper05.md)、[量化计时](paper11.md)、[QLoRA](paper12.md)|
|训练平台|[双进程梯度](ddp.md)、[断点恢复](restart.md)、[训推一致性](parity.md)|[专家并行](paper02.md)、[异构排班](paper03.md)、[动态采样](paper06.md)、[条件记忆](paper10.md)|
|推理服务|[缓存路由](routing.md)、[流式计时](bench.md)、[网关](gateway.md)|[投机解码](paper04.md)、[远端 KV](paper08.md)、[长上下文](paper09.md)、[量化计时](paper11.md)|
|调度与运维|[集群回放](cluster.md)、[恢复](restart.md)、[灰度](canary.md)|[专家热点](paper02.md)、[公平排班](paper03.md)、[分组风险](paper07.md)、[传输成本](paper08.md)|

## [核心直觉] 第三阶段 · 第 9–12 周，把一个问题带到真实工具里

**同一主题只选一套实验，两个仓库的依赖不要装进同一个虚拟环境。** 想追系统瓶颈、用 Nsight 看算子或比较 FP8 配方，选[AIinfra 实验](gpu.md)。想轻量试跑、用 `lm-eval` 做 ARC-Easy 标准评测，选[LLM 实验](https://github.com/cs-w0r1d/LLM/blob/main/gpu_labs/README.md)。两条路线的算子环境分别用 PyTorch 2.9.0 / Triton 3.5.0 和 PyTorch 2.8.0 / Triton 3.4.0。服务实验另建环境，分别用 vLLM 0.35.0 和 0.10.2。

每周选一个模型问题，再按设备选实验。先看 [GPU 实验入口](gpu.md)核对显存、软件版本和模型权限。只有 CPU 时也能交付可复核的对照结果，报告里标明哪些 GPU 结论仍待测。

|联学周|回到 LLM 拓展原理|设备实验与验收|
|---|---|---|
|9|[04 多模态](https://github.com/cs-w0r1d/LLM/blob/main/docs/04-04-vlm.md)追踪视觉特征进入序列后的位置数|做 [Triton 与 Nsight](hardware.md)，选 RMSNorm、softmax 或分块矩阵乘，提交误差、输入形状和热点。CPU 可改用[分块注意力](attention.md)记录|
|10|[05 Flow Matching](https://github.com/cs-w0r1d/LLM/blob/main/docs/05-06-flow.md)画出从初态到样本的多步计算|做 [SFT、QLoRA 与 GRPO](finetune.md)，记录留出题的逐题变化。再对原始模型做 BF16 与 NF4 配对评测。CPU 可复算[低秩适配器](paper12.md)并核对[优势](practice.md)|
|11|从 [07 RAG](https://github.com/cs-w0r1d/LLM/blob/main/docs/07-01-rag.md)、[Agent](https://github.com/cs-w0r1d/LLM/blob/main/docs/07-03-agents.md)和[评测](https://github.com/cs-w0r1d/LLM/blob/main/docs/07-04-evaluation.md)中选一个长提示场景。再从[上下文工程](https://github.com/cs-w0r1d/LLM/blob/main/docs/07-09-context.md)、[多智能体编排](https://github.com/cs-w0r1d/LLM/blob/main/docs/07-10-orchestration.md)、[智能体安全](https://github.com/cs-w0r1d/LLM/blob/main/docs/07-11-safety.md)、[进阶 RAG](https://github.com/cs-w0r1d/LLM/blob/main/docs/07-12-advanced-rag.md)中选一篇，说明哪段输入可以复用，哪段必须随请求更新|做 [vLLM 开放环压测](serving.md)，分别改变分块预算和前缀复用，报达标吞吐与迟发。CPU 可用[网关记录](gateway.md)。换设备先对照[部署选型](portable.md)|
|12|选一篇模块 09 论文，如 [Mega MoE](https://github.com/cs-w0r1d/LLM/blob/main/docs/09-11-mega-moe.md)，写出通信假设|有双卡时做 [NCCL 与 FSDP2](network.md)，用 PyTorch Profiler 对齐两端时间线，结合 [DCGM 指标](reliability.md)解释异常。单卡或 CPU 可分析现成时间图和环形模型，列出待采的跨卡证据|

**最后交付**　按[答辩任务书](defense.md)选一项主结论，附上环境版本、完整命令、输入或种子、原始记录和一个反例。把手算、模拟、他人公开日志复算和本机实测分别标注。读者能换一个条件检验你的结论，这条路线就完成了。
