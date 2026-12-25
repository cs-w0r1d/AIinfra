# 分布式训练｜长序列切给谁，梯度传回哪张卡

> **30 秒直觉卡**　审稿时，每读完一句就要回看本段前面的所有句子。分给两人同样多的句子，最后一段的分界线却能决定谁先下班。
>
> **核心问题**　把 16 个 token 从一篇文档改成两篇，为什么原本均衡的分片会变成最慢的一种？
>
> **先修清单**　□ [在线 softmax 与反向](01.md)　□ [训练并行组](02.md)　□ [环形通信](network.md)

## [核心直觉] 1. 把第 8 讲的交换画成两轮

[Stanford CS336 2026 第 8 讲](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_08.pdf)在 “Context parallel / Ring attention” 之后对照各并行策略。沿用其中的区分，TP 把一层的矩阵运算切开，Megatron 传统 SP 切开 LayerNorm 等操作的序列维，CP（上下文并行）让不同 rank 分持同一段上下文的 token，连注意力的输入也分开。一篇超长文档仍是一篇训练样本。这里先固定一个头、单层、无 dropout，隔离 CP 的效果。

每个 rank 留下自己的 Q，先拿自己的 K、V 算一轮，然后把 K、V 传给右邻，从左邻接收下一份。两卡只交换一次。下面每个区间都包含两端。对一篇 16 token 的文章，rank 0 拿 0–3、12–15，rank 1 拿 4–11。

|谁在算|第 0 轮，本地 K/V|第 1 轮，远端 K/V|
|---|---|---|
|rank 0|按原始位置排序后，8 行各能看 1 到 8 个本地键，共 36 对|前四行看不到远端，后四行各看 8 个，共 32 对|
|rank 1|同样是 36 对|每行都能看到 0–3，共 32 对|

**改一个条件**　将位置 12 设为新文档起点。第 1 轮 rank 0 还能看到远端的键吗？在[标准库实验](../labs/context.py)中，`rounds` 的每一行是一个查询 rank，每一列是一轮，`pairs` 是行和。先预测，再运行。

```bash
python3 labs/context.py
python3 labs/context.py --lengths 12 4
python3 labs/context.py --ranks 3 --lengths 18 6
```

## [数学推导 / 源码机制] 2. 有效配对、同步等待与发送量

单篇长 N，P 个 rank，每卡 m=N/P 行。位置 i 从零开始，含对角线可见 i+1 个键。连续切分时第 r 卡的工作是等差数列求和。所有卡平均工作等于因果三角形面积除以 P。

$$
W_r= r m^2+\frac{m(m+1)}2,\qquad
\bar W=\frac{m(N+1)}2,\qquad
\frac{W_{P-1}}{\bar W}=\frac{2N-m+1}{N+1}.
$$

固定 P，N 很大时比值趋于 2−1/P。若 N 能被 2P 整除，将序列切成 2P 个等块，给 r 卡第 r 块和第 2P−1−r 块（zigzag）。每个 i 都能配上 N−1−i，两行可见键数之和恒为 N+1。每卡 m/2 对行，所以恰好等于平均工作。

多篇打包时，可见区间改为从**本篇起点**到当前行，总工作变成各篇三角形之和。全局镜像的两行可能来自长度不同的文章。把镜像限制到每篇内部（document），对每篇各应用一次证明再相加，就能恢复均衡。本实验对不能等分的输入报错。生产中若将每篇长度向上补齐为 2P 的倍数，要分开记录物理 token 和有效 token，尾部 padding 可以再次破坏有效工作均衡。

|文档长度|切法|每卡有效配对|最重卡 / 均值|逐轮同步工作量|
|---|---|---|---|---|
|16|连续|36、100|1.471|100|
|16|全局镜像|68、68|1.000|68|
|12、4|连续|36、52|1.182|68|
|12、4|全局镜像|20、68|1.545|68|
|12、4|逐篇镜像|44、44|1.000|44|

读第三行。两轮分别要等 36 和 32 对，逐轮强制同步的 `barrier` 为 68，超过了最重卡的总量 52。一般有下面的不等式，左边假定只在结尾等，右边每轮都等。

$$
\max_r\sum_s W_{rs}\ \le\ \sum_s\max_r W_{rs}.
$$

两边都只数有用配对。真实内核以 tile 为单位执行，屏蔽几行未必省下一条矩阵指令。下面的 Gloo 程序甚至先算完整小矩阵再屏蔽。不要把 68/44 当成实测加速比。对比[单卡 SM 调度](sm.md)，同一因果三角形在两种调度层次上有不同的等待点。

**消息量**　假设一个 CP 组内本地有 H 个 KV 头，K、V 每头等宽 d，每元素 b 字节。每轮每卡发送一个完整分片，前向共 P−1 次。取单向发送量，接收另计。

$$
S=2mHdb,\qquad B_{\mathrm{fwd}}=(P-1)S.
$$

例取 N=8192，P=4，H=8，d=128，BF16。整层每卡持有 8 MiB 的本地 KV，前向发送 24 MiB。改成 32 个 KV 头则发送 96 MiB。这样的比较要固定 TP 对头的切分、是否复制 KV 以及精度。实际记账还要加入接收缓冲。若每轮启动时间为 α、单向有效带宽为 β 字节/秒，传输一份的时间模型为 α+S/β。只有提前提交下一份并且当前轮独立计算足够长，才有机会遮住它。

## [数学推导 / 源码机制] 3. 从分块归一化走到远端梯度

把 [CS336 作业 2 §4.2.2 的前向和 flash_backward](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf) 延伸到跨进程的块。作业里要求保存的逐行 logsumexp 记为 L。对一行，旧输出 O 已按旧分母归一化，新块分数为 s，屏蔽处取负无穷。合并时用新分母同时缩放两部分。

$$
L'=\operatorname{logaddexp}(L,\operatorname{logsumexp}(s)),\qquad
O'=e^{L-L'} O+\sum_j e^{s_j-L'}V_j.
$$

先算本地块保证每行至少看见自己。后续整块全被屏蔽时，新项自然为零。若先对全空的新块单独做 softmax，就会遇到负无穷减负无穷。若允许整行 padding，须另行约定空行输出和梯度。

反向只保留最终 O、L 和本地输入。令 G 是输出上游梯度。每次收到一块 K、V，重算该块概率 A。softmax 的雅可比作用在梯度上时，要减掉所有列的加权平均。利用内积的线性性，这个平均等于每行 G 与**最终** O 的内积 D。

$$
A_{ij}=e^{s_{ij}-L_i},\quad
D_i=\sum_j A_{ij}(G_i\cdot V_j)=G_i\cdot O_i,\quad
E_{ij}=A_{ij}(G_i\cdot V_j-D_i).
$$

$$
dQ\mathrel{+}=EK/\sqrt d,\qquad
dK\mathrel{+}=E^\top Q/\sqrt d,\qquad
dV\mathrel{+}=A^\top G.
$$

dQ 的行跟着本地 Q。dK、dV 的行属于 K、V 的原主，在每个查询 rank 上都可能收到贡献。[双进程程序](../labs/cp_gloo.py)让部分和随 K、V 走 P−1 跳，再单送梯度一跳回到原主。同精度下反向每卡发送量是 (2P−1)S（P 大于 1）。这里求和，不除以 P。损失如何归一化另见 [DDP 实验](ddp.md)。

### [数学推导 / 源码机制] 读框架时先找索引，再找通信

1. 从 [Ring Attention](https://arxiv.org/abs/2310.01889) 的分块交换出发，读 [Megatron Core CP 说明](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/docs/user-guide/features/context_parallel.md#context-parallel-overview)。区分前向取齐 KV、反向重取 KV 和汇总梯度三件事。框架支持多种通信路径，本实验固定环形。
2. 逐行对照 [Megatron 的两种分配函数](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/megatron/core/utils.py#L2764-L2882)。逐篇分配通过 Transformer Engine 的 `thd_get_partitioned_indices` 选行，若有 `cu_seqlens_padded` 则优先用它取物理索引。整段分配直接选首尾两块。检查 tokens、labels、loss_mask、position_ids 是否用同一张表，累计长度元数据不能像 token 一样切。
3. 对照 [zigzag-ring 实现](https://github.com/zhuzilin/ring-flash-attention/blob/786677930bce4f6022166899c88ce2c00c814ee2/ring_flash_attn/zigzag_ring_flash_attn.py#L60-L115)。单篇场景下，本地轮用因果掩码，后面根据相对位置只取前半键或后半查询。先发起通信再计算。我们的实现保留显式文档判断，并在通信处等待，方便检验每一轮。

## [工程反例 / 排障深水区] 4. 输出对了，但更新仍然错

先跑[布局测试](../tests/test_context.py)，它枚举每对 token，独立验证二分计数和多跳方向。第二组命令使用[按复跑指南安装的 CPU PyTorch](reproduce.md)，在激活的环境中运行，需要本机进程通信权限。

```bash
python3 -B -m unittest discover -s tests -p test_context.py
```

```bash
torchrun --standalone --nproc-per-node=2 labs/cp_gloo.py
torchrun --standalone --nproc-per-node=3 labs/cp_gloo.py
```

脚本在每个进程单独生成同一份 FP64 小样本，逐篇独立做稠密注意力，用 autograd 作为参照。环上的计算只取本地输入与收到的消息。每列报跨 rank 最大绝对误差。最后一列故意在第一轮后就取本地 dV。它与前面四列共用正确的前向。

|本课 CPU 记录，PyTorch 2.8.0+cpu，种子 336|O|dQ|dK|dV|仅本地 dV|
|---|---|---|---|---|---|
|2 进程，12+4，逐篇镜像|4.44e−16|4.44e−16|4.44e−16|3.33e−16|1.78|
|3 进程，18+6，逐篇镜像|4.44e−16|5.34e−16|7.77e−16|1.11e−15|1.59|

**验收**　各布局前四列都必须有限且不超过 1e−12，多进程负对照必须达到 1e−5。这里阈值只为这个样本和精度设计。若两卡通过而三卡错，检查收发方向，两卡的左右邻居恰好相同。若只在拼接时错，先查文档边界与位置。若遇到挂起，查全空块是否让部分 rank 跳过了消息。即使本轮无需计算，该块也可能还要转发。

**再做一题**　换成滑动窗口，每行最多看最近 4 个键。N=16，P=2 时，全局镜像的工作量变为 26 和 32。因为早期四行只做 1+2+3+4，后面每行封顶为 4。尝试把 `work` 的左边界换成篇首与 i−3 的较大值，并同步改动稠密参照。只改通信端的 mask 应触发对账失败。
