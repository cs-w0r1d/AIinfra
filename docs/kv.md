# KV Cache｜MLA 怎样只存一份潜向量

> **30 秒直觉卡**　同一张底片可以洗成很多种照片。每个头都要看自己的版本，能不能只保留底片，等挑完照片再洗？
>
> **核心问题**　共用一份缓存时，每个头的分数和输出为什么仍然可以不同？
>
> **先修清单**　□ [第 4 周的 GQA、RoPE 与分页](04.md)　□ 矩阵转置　□ softmax

## [核心直觉] 1. 先在缓存里找那 64 个数

读 Stanford CS336 [第 10 讲的 MLA 段落](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_10.py#L407-L419)。512 维压缩后为什么还要保存 64 维？打开 [DeepSeek-V2 技术报告第 8–9 页，式 14–19 和表 1](https://github.com/deepseek-ai/DeepSeek-V2/blob/ec98ee3cbffc32104cd55dba8af884b3d772602a/deepseek-v2-tech-report.pdf)，把每个位置留给下一步的量圈出来。

- 内容部分保留一个经过下投影和归一化的潜向量 c，每个头有自己的两组权重，能从 c 恢复本头的内容键和值。
- 位置部分保留一份已经旋转的键 r。每个头另产生一个旋转后的查询，历史上的旋转查询可以释放。
- 一条请求有很多位置，每层、每个位置各留一对 (c, r)。头之间共享它，层与层之间仍分开。GQA 组内拿到同一组显式 K、V，MLA 的多个头却能从同一份 c 得到各自的 K、V。

举个实数例子。若 c 为 (2, 3)，两个头的值投影分别取第一维与两维之差，它们读同一份缓存却得到 2 和 −1。本课检验**同一个已经学好 MLA 投影的模型**能否换一种计算顺序。把现成 MHA 模型的 K、V 随意压到 512 维，不能沿用下面的等价证明。

## [数学推导 / 源码机制] 2. 一次矩阵乘法挪到查询前，一次挪到汇总后

固定一层、一个头，使用列向量。查询的内容部分 q 有 P 维，旋转部分 u 有 R 维。第 j 个可见位置保留 C 维的潜向量和 R 维的旋转键。令 A 是 P×C 的内容键投影，B 是 V×C 的值投影。显式展开时，键由两段拼接，值只有一段。先忽略长上下文缩放修正。

$$
k_j=[Ac_j;r_j],\qquad v_j=Bc_j,\qquad
s_j=\frac{q^\top A c_j+u^\top r_j}{\sqrt{P+R}}.
$$

同一条查询会扫过许多位置。把 A 转置后只乘一次 q，每个位置改用长度 C 的点积。两种顺序产生相同的分数，因而对同一可见集合产生相同的概率。再用矩阵乘法对加法的分配律，把 B 移到求和之后。

$$
\begin{aligned}
q^\top A c_j&=(A^\top q)^\top c_j,\\
p_j&=\exp(s_j)\big/\sum_i\exp(s_i),\\
o&=\sum_j p_j Bc_j=B\left(\sum_j p_j c_j\right).
\end{aligned}
$$

这样就能先在潜空间得到每个头各自的加权和，再还原成值的宽度。不同头的 p 一般不同，不能先跨头求一个公共加权和。若在 B 后接了逐位置的非线性函数，也要重新检查分配律。

**为什么另设位置分支？** 假设在内容键上直接加位置旋转，点积里将有 `qᵀ R(t)ᵀ R(j) A cⱼ`。从左边预先算出的向量会依赖历史位置 j。即使旋转和投影碰巧同形，也不能随意换序。例如把 (1,0) 的第一维放大 2 倍再旋转 90° 得 (0,2)，换序得 (0,1)。把旋转单独留给 u 和 r，上面的 A 才能独立于 j 只乘一次。

### [数学推导 / 源码机制] 3. 沿官方实现核对三个决策

1. [DeepSeek-V3 参考实现的缓存初始化](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L430-L444)区分 `naive` 和 `absorb`。前者在缓存里保留本卡头数这个轴，后者的 `kv_cache` 和 `pe_cache` 都没有这个轴。再读 [forward 的两条路径](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L465-L497)，定位 `kv_norm`、位置键的旋转和最后两次 `einsum`。
2. [vLLM v0.36.0 的 MLA 实现](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/layers/attention/mla_attention.py#L1526-L1558)在常规矩阵乘分支将查询与 `W_UK_T` 相乘，再在[输出端](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/layers/attention/mla_attention.py#L1810-L1831)寻找 `W_UV`。代码用行向量和批量矩阵乘法，先认缩并掉的是哪条轴，再比对转置方向。
3. [缩放因子的初值](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/deepseek_v2.py#L974-L984)取原始查询键宽度的平方根倒数，[YaRN 分支](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/deepseek_v2.py#L1068-L1075)还可能乘上额外因子。吸收投影后，虽然内核实参宽度变成 C+R，原有温度仍要传下去。

## [工程反例 / 排障深水区] 4. 哪两种单元测试抓不到错误温度？

取 P=2、R=2、C=1，查询内容为 (1,0)，位置项全零，两个位置的潜向量分别为 0、1。令 A 的两行为 2 ln 3 和 0，B 为 4。正确打分差为 ln 3，后一个位置的概率为 3/4，输出为 3。误用新宽度则打分差变成 `2 ln 3 / √3`，输出约 3.12。两条路径的缓存、形状和分数排序都相同。

在仓库根目录运行[标准库实验](../labs/kv.py)。`compare` 从已得到的潜向量开始，用三个头逐个回放所有因果前缀。每次都将 `expanded` 同正确和错误缩放的 `absorbed` 比较，记录所有输出坐标中的最大绝对误差。代码检查浮点等价性，未加载真实权重。

```bash
python3 labs/kv.py
python3 labs/kv.py --length 1
python3 labs/kv.py --latent 2
python3 -B -m unittest discover -s tests -p test_kv.py -v
```

|输入|正确重排误差|错误缩放误差|原因|
|---|---:|---:|---|
|默认 8 个位置，C=5|小于 1e−12|约 0.08357|两个分母分别为 √4 和 √7|
|只留一个位置|小于 1e−12|小于 1e−12|唯一位置的概率恒为 1|
|让 C=P=2|小于 1e−12|小于 1e−12|错误公式恰好等于正确公式|

[自动化测试](../tests/test_kv.py)另将内容键清零，只让位置项决定权重。迁移到低精度内核时，先固定同一组缓存和输入，按头比较打分、概率和输出，再单独引入量化。Python 双精度的容差不能直接用于 BF16。

## [工程反例 / 排障深水区] 5. 单卡省了七十倍空间，八卡还能省多少？

采用 [V3 671B 的主干形状](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/configs/config_671B.json)，按 BF16 缓存做容量题。这里只计 61 层、每层 128 头、每条请求 8192 个位置。张量并行度为 T，头均分，潜向量和旋转键在每张卡完整复制，没有上下文分片、跨请求共享、页内空位或额外预测层。展开布局和参考代码相同，每个头单独保留位置部分。

$$
\begin{aligned}
M_{\rm expanded}&=61\cdot8192\cdot2\cdot(128/T)\cdot(128+64+128),\\
M_{\rm latent}&=61\cdot8192\cdot2\cdot(512+64).
\end{aligned}
$$

|T|展开 MiB/卡|潜表示 MiB/卡|展开除以潜表示|
|---:|---:|---:|---:|
|1|39040|549|71.11|
|8|4880|549|8.89|
|128|305|549|0.56|

运行 `python3 labs/kv.py --tp 128`。这是复制代价的极端算例，实际拓扑与切分策略还需要验证。`--tp` 仅改变容量表，`--latent` 仅改变数值实验。两处使用的维度刻意分开。

**延迟追问。** 只数一个头一次查询与一个历史位置的两次乘加归约，展开时约为 `2(P+R+V)=640` FLOP，吸收后约为 `2(C+R+C)=2176` FLOP。这里省略了投影、softmax 和缓存搬运。上下文很长、查询很少时，读取较少的 KV 可能更重要。预填充时有很多查询能共用一次展开的结果，可以读 [vLLM 的分块预填充思路](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/layers/attention/mla_attention.py#L120-L143)，看它如何限制展开工作区。实测时固定可见长度，分别扫查询块长，记录内核时间和 HBM 读字节。

**升级反例。** 看到新内核写着 FP4 就把上表再除以四会错。[FlashMLA 的版本公告](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L1-L7)说明 2026 年 9 月 30 日的更新移除了此前的 V3 等支持，且更改了缓存布局。[该版 V4.1 的存储约定](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L144-L150)中，512 维 FP8 加上 16 个比例因子共 528 字节。FP4 的 256 字节数据加 32 字节比例因子共 288 字节，且只适用于指定的附加缓存。先确认模型、设备、主缓存与附加缓存的格式，再估算页池。

**下一题**　即使每个位置已经压缩到很小，每次解码仍要读完整段历史吗？到[稀疏解码实验](decode.md)区分减少每个位置的字节数、减少读取的位置数、减少重新选择位置的次数。
