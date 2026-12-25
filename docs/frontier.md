# 前沿研读｜从论文到发布版本

> **30 秒直觉卡**　选购相机前先查样片的镜头和光线，否则很容易把棚拍当成日常效果。
>
> **核心问题**　一条前沿结论搬到自己的工作负载时还缺哪些证据？
>
> **先修清单**　□ 一篇论文摘要　□ 基准与对照

**资料截点为 2026 年 12 月 12 日（北京时间）**。本页逐项查阅了下列 GitHub 发布说明、仓库说明或源码，并用 [PyPI](https://pypi.org/) 项目 JSON 的正式版本与文件上传日期交叉核对 Python 包。表内日期按 PyPI 文件的 UTC 日期列出，不代表功能首发日。不同项目独立选版，不能把这一列直接拼成安装清单。下文是版本索引。配套的[十二节论文课](research.md)逐项标明原文证据、复算范围和待验证问题。

**带着实验读新技术**　从[FA4 的周期上限](paper01.md)追到[专家路由与 UltraEP](paper02.md)。比较两种提前开始的工作，一类是 [DFlash 草稿生成](paper04.md)中提前猜出的 token，另一类是 [Engram](paper10.md) 中已知的查表地址。前者要验证，后者受带宽与可用窗口约束。再用 [DAPO](paper06.md) 验证每次更新的有效样本数，用 [DuQuant](paper11.md) 检查真机后端是否适合你的矩阵形状。

## [核心直觉] 追加核对 · 2026 年 12 月 25 日

这一轮沿固定提交检查实现。下表与后面的发布快照分开使用。研究论文提供问题和方法，配套小实验用独立构造的输入检验机制，未复现论文中的集群吞吐。各讲义内列出了原始材料和代码位置。

|问题|对照材料|回到实验验证|
|---|---|---|
|同一因果掩码在哪一级做均衡|FlashAttention-4 §3.3、Megatron Core 的两种切分|[SM 与 L2](sm.md) · [CP 环](context.md)|
|如何读新近的权重分片报告|GTP（2611.32057）及 Megatron 的逐权重预取|[第 2 周 §4](02.md) 对比两组同为八片的布局|
|解码少读什么，索引多久重算|DeepSeek-V2、V3.2-Exp、IndexCache（2603.12201）与 vLLM|[MLA](kv.md) · [索引复用](decode.md)|
|尺度策略与旋转如何影响点积|torchao 的 MX 路径和 DuQuant 后续研究|[MXFP4](microscale.md)|
|如何处理过期轨迹|AReaL、verl 的 streaming dataloader 和 TRIAGE 实现|[按题型检查覆盖和更新方向](rollout.md)|

## [核心直觉] 1. 只看一页就开工

|本周|核对的原始材料|带着问题读|
|---|---|---|
|1|[FlashAttention-4 CuTeDSL](https://github.com/Dao-AILab/flash-attention/tree/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute) · [SM100 前向实现](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/flash_fwd_sm100.py)|在不同架构上，哪个线程组等数据，哪个等矩阵乘？先对照支持的 head dim 与 dtype。|
|2|[PyTorch 2.15.0](https://github.com/pytorch/pytorch/releases/tag/v2.15.0) · 10-28|NCCL 后端切换、挂起时的 flight recorder、FSDP2 对精度与通信的控制分别解决什么问题？|
|3|[Kubernetes 1.37 更新](https://github.com/kubernetes/kubernetes/blob/v1.37.0/CHANGELOG/CHANGELOG-1.37.md#L279-L286)|调度器发现两个逻辑设备不能一起分配时，应该在哪一步拒绝？|
|4|[SGLang 1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) · 12-01|配置不再被静默调整、部分无效参数返回 4xx，升级后怎样区分拒绝与推理失败？|
|4、8|[vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · 12-08|P/D 的 `prefill_context_kv_only`、可调异步调度深度与生成就绪检查，哪一个可能改变首字路径？|
|5、6|[verl 0.10.0](https://github.com/verl-project/verl/releases/tag/v0.10.0) · 12-03|新权重同步成功，为什么量化 rollout 的 KL 还能突然升高？|
|5、6|[FlashInfer 0.7.7](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.7) · 12-10|低精度缓存、批次不变性、CUDA Graph 三者的支持范围能否直接取并集？|
|7|[Ray 2.61.0 路由实现](https://github.com/ray-project/ray/blob/ray-2.61.0/python/ray/serve/_private/router.py#L1026-L1068) · 12-05|客户端已经等了 200 ms，路由器却报告队列不长，少算的时间在哪里？|

## [数学推导 / 源码机制] 2. 三个值得向面试官讲清的近期方向

### [数学推导 / 源码机制] 方向 A · 让同一条序列换批次后保持数值稳定

线上连续批处理会改变同批邻居、矩阵形状和切分。浮点加法不满足严格结合律，同样的 token 可能走不同的归约树。若前两名 logit 极接近，差几个末位就能改变采样，之后序列越来越不适合逐位比较。

查 [FlashInfer v0.7.7 decode.py 的契约](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.7/flashinfer/decode.py#L1516-L1539)。`batch_invariant=True` 的这条路径要求 `backend="auto"`。同一种受支持的注意力计算可比较不同批次，KV 可为 BF16、指定 FP8 或打包 NVFP4，缩放与布局也属于契约。该版本这个入口对不支持的维度或掩码会报错。它没有承诺模型中所有层、不同权重精度或不同采样器完全等价。

**实验设计**　先固定权重、mask、位置、采样前 token 与计算精度，独跑一条序列。再换四个同批邻居，比较第一处差异。分别记录 attention 输出、残差、logits 和目标 token logprob。只改变 batch-invariant 开关，再只改变缓存精度。若 attention 一致而 logits 不一致，向后查 GEMM、MoE 路由和并行归约。若只在 refit 后出错，比较导出清单中的量化 scale 版本。

[verl 的发布说明](https://github.com/verl-project/verl/releases/tag/v0.10.0) 里检索 `8483` 和 `8494`，前者涉及量化 refit 后缓存尺度，后者涉及按 token 的激活量化。再读 [rollout_corr_helper.py](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/rollout_corr_helper.py#L531-L615) 的三处细节。

1. token 权重直接对数差取指数，序列权重先按 response mask 求和再指数化，忽略 padding。
2. 先有保护指数范围的截断，再有算法对大权重的截断，两者目的不同。单上界限制权重，双界模式会把区间外权重清零。
3. 核对 mask、批归一化与 ESS 口径。若目标概率质量在采样分布中根本不存在，后处理无法凭空补回样本。回到 [第 6 周](06.md) 复算三步轨迹。

### [数学推导 / 源码机制] 方向 B · 把负载均衡放到 MoE 的每层与每个微批次里

[UltraEP 论文](https://arxiv.org/abs/2606.04101) 与[项目说明](https://github.com/Dots-Infra/UltraEP) 使用当次 gating 后的负载，选择在高速互连域内复制热点专家并重排 token。对照 [DeepEP 的冗余专家接口](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)，把规划、权重搬运、分发与合并、梯度归并分开计时。

**手算**　四张卡的工作量是 80、20、20、20，若每份耗时相同且全部同步，理想上界为 80/35≈2.29 倍。若热点只能在前两张卡之间搬，两卡总量 100，理论最大负载至少为 50，上界降至 1.6 倍。还须扣掉规划、搬运和额外同步。若新增开销相当于 35 份且完全不重叠，50+35 已超过 80。面试时主动问清拓扑和梯度一致性。

### [数学推导 / 源码机制] 方向 C · 草稿并行化与分层 KV 存储

[DFlash 论文](https://arxiv.org/abs/2602.06036) 和[作者仓库](https://github.com/z-lab/dflash) 介绍块扩散草稿。自回归草稿要串行多次，改为并行生成块能缩短草拟路径，但仍需验证、接受或修正。把单位提交 token 成本写作 `(草稿时间+验证时间+额外调度时间)/平均提交数`，对不同批量、草稿块长和请求类型分别测。仓库同时列出后续 DFlash 2，阅读时不要混用两个版本的表格。

[Mooncake FAST’25](https://github.com/kvcache-ai/Mooncake/tree/b5e7c879815b694bc5862431e23d895c112516e0/FAST25-release) 公开匿名到达时间、长度和重映射的前缀块 ID。命中远端缓存并不保证省时。以 512 MiB、有效传输带宽 20 GiB/s 为例，理想传输下界是 25 ms。若本地重算只需 18 ms，且都在关键路径上，远端命中反而更慢。还要考虑排队时间、反序列化、格式变换和租户隔离。完成[真实轨迹实验](trace.md)后，给每个命中标一个最大可接受传输成本。

## [工程反例 / 排障深水区] 3. 搭建自己的资料库

用下面的顺序补足原理。把这些作为延伸入口，未逐页检查外站可用性。精读一篇的验收标准是能重画核心图、推一条公式、说出一项测量限制。

|问题|原始材料与公开课程|精读任务|
|---|---|---|
|如何从零实现模型并测吞吐|[Stanford CS336](https://stanford-cs336.github.io/spring2025/) · [D2L 中文版](https://zh.d2l.ai/)|推一次 attention 的张量形状，重写一次交叉熵|
|如何理解系统抽象|[CMU 10-414](https://dlsyscourse.org/) · [MLSys Book](https://mlsysbook.ai/)|画张量、自动微分图、内核、运行时的边界|
|GPU 怎样减少数据搬运|[CUDA 指南](https://docs.nvidia.com/cuda/cuda-programming-guide/) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [Triton 教程](https://triton-lang.org/main/getting-started/tutorials/index.html)|手画一轮分块，标出哪些值无需写回 HBM|
|训练为什么扩不动|[ZeRO](https://arxiv.org/abs/1910.02054) · [Megatron](https://arxiv.org/abs/1909.08053) · [GPipe](https://arxiv.org/abs/1811.06965)|给 8 卡排一次通信时间线，找空泡|
|集群怎样避免碎片和饥饿|[Gandiva](https://www.usenix.org/conference/osdi18/presentation/xiao) · [Tiresias](https://www.usenix.org/conference/nsdi19/presentation/gu) · [Pollux](https://www.usenix.org/conference/osdi21/presentation/qiao)|比较已知和未知作业时长下，调度目标如何变化|
|如何持续服务不同长度的请求|[Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [DistServe](https://arxiv.org/abs/2401.09670)|区分按迭代调度、KV 内存管理和阶段分离|
|质量下降来自哪里|[GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978) · [SmoothQuant](https://arxiv.org/abs/2211.10438)|对比三个方法在校准时收集的统计量|
|训练数据怎样泄漏未来|[Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) · [Feast](https://docs.feast.dev/)|找出能重建线上决策所需的最少时间字段|

**每周更新 30 分钟**　用 5 分钟看目标项目的 Releases，10 分钟跟一个改动到具体源码和测试，10 分钟找一个对照变量，5 分钟写卡片。按“日期、项目与标签、旧行为、新行为、支持条件、证据、尚未复现、面试追问”记录。升级前优先核实驱动、CUDA、PyTorch、算子库和模型配置支持矩阵。求职前一周重查，别把这份快照说成长期不变的结论。
