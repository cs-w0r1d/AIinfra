# 填空练习｜从一次合并到一份容量报告

> **30 秒直觉卡**　学做菜先独立完成最关键的一步，尝过味道再对照做法。
>
> **核心问题**　能否只看输入、输出和边界条件写出核心算法？
>
> **先修清单**　□ Python 函数　□ 列表下标

只剩三个相同的 ID，合并相邻两个后，第三个还在吗？先把预测写下来，再用十来行 Python 验证。下面 11 道题覆盖预备课和八周主线，可以单独做任意一题。只用 Python 3.11+ 标准库，离线 CPU 即可。

## [核心直觉] 如何做第一题

1. 在课程根目录运行第一条命令，确认看到 `[待填写]`。打开 [bpe_starter.py](../starters/bpe_starter.py)，保留函数签名，用自己的实现替换 TODO 和 `raise NotImplementedError(...)`。
2. 再跑同一条命令。遇到 `[未通过]` 时，打开[公开用例](../starters/checks.py)的 `test_bpe`，用手指跟着下标走一遍。遇到 `[运行出错]` 时，先看异常类型和出错的题名。
3. 用第二条命令检查自己的整套练习，第三条命令可单独核对参考解。遇到难题时，先看下面的手算例子，最后再读[参考解索引](../starters/reference.py)。

```bash
python3 starters/grade.py bpe
python3 starters/grade.py
python3 starters/grade.py --reference
```

[评分器](../starters/grade.py)每题记 1 分，通过全部该题用例才得分。每题只显示首个失败，后续题目照常评分。数值近似比较采用相对和绝对容差各 `1e-9`，页号、计数、码字等离散结果按值核对。选中的题全通过时退出码为 0，有待填或失败的题时为 1。初始 `0/11` 属于预期。课程的[回归测试](../tests/test_starters.py)会验证参考解和诊断逻辑，独立保留你的练习进度。

|章节|练习源码|单题评分命令|参考实现|
|---|---|---|---|
|[预备课](00.md)|[BPE Merge](../starters/bpe_starter.py)|`python3 starters/grade.py bpe`|[replace](../labs/deep00.py)|
|[预备课](00.md)|[RoPE](../starters/rope_starter.py)|`python3 starters/grade.py rope`|[rope](../labs/deep04.py)|
|[第 1 周](01.md)|[Online Softmax](../starters/online_softmax_starter.py)|`python3 starters/grade.py online_softmax`|[online](../labs/w01.py)|
|[第 2 周](02.md)|[梯度归约](../starters/gradients_starter.py)|`python3 starters/grade.py gradients`|[token_mean](../starters/reference.py)|
|[第 3 周](03.md)|[整组调度](../starters/placement_starter.py)|`python3 starters/grade.py placement`|[place](../labs/w03.py)|
|[第 4 周](04.md)|[GQA 与 KV Cache](../starters/gqa_starter.py)|`python3 starters/grade.py gqa`|[append](../starters/reference.py)|
|[第 4 周](04.md)|[PagedAttention 分配器](../starters/paged_attention_starter.py)|`python3 starters/grade.py paged_attention`|[Pool.admit](../labs/w04.py)|
|[第 5 周](05.md)|[分组量化](../starters/quantization_starter.py)|`python3 starters/grade.py quantization`|[quantize](../labs/w05.py)|
|[第 6 周](06.md)|[GRPO Advantage](../starters/grpo_starter.py)|`python3 starters/grade.py grpo`|[advantages](../labs/deep06.py)|
|[第 7 周](07.md)|[时间点特征](../starters/point_in_time_starter.py)|`python3 starters/grade.py point_in_time`|[snapshot](../starters/reference.py)|
|[第 8 周](08.md)|[达标吞吐](../starters/capacity_starter.py)|`python3 starters/grade.py capacity`|[goodput](../starters/reference.py)|

## [核心直觉] 00 · 让位置和内容各就各位

### [核心直觉] BPE 的一次合并

**先会** 列表下标和 `while` 循环。统计相邻对时，三个 7 里有两处 `(7, 7)`，但中间的 7 只能消费一次。给 `replace(seq, pair, new_id)` 一个文档的 ID 列表、目标二元组和新 ID，从左到右返回合并后的新列表。

**手算与验收**　`replace([7, 7, 7], (7, 7), 256)` 应返回 `[256, 7]`。连续命中时别漏掉第二对，末尾只剩一个 ID 时别越界。还要保留原输入，处理空文档。本题只做一轮，挑选下一对交给 [learn](../labs/deep00.py)。

### [数学推导 / 源码机制] RoPE 的一对坐标

**先会** 弧度、正弦和余弦。同一句话里的 token 需要区分前后，不同坐标对承担不同的旋转频率。`rope(vector, position, base)` 接收单头向量、位置和正底数，返回等长的新列表。第 i 对使用相邻的第 2i、2i+1 个坐标，下标从 0 开始，d 为头维度。

$$
\theta_i = p\, b^{-2i/d}, \qquad
\begin{pmatrix}x'\\y'\end{pmatrix}
=\begin{pmatrix}\cos\theta_i & -\sin\theta_i\\ \sin\theta_i & \cos\theta_i\end{pmatrix}
\begin{pmatrix}x\\y\end{pmatrix}
$$

**手算与验收**　位置 p 为 3，底数 b 为 4，四维向量的两对分别转 3 和 1.5 弧度。位置 0 应原样返回，先转 p 再转负 p 能还原，空向量或奇数维必须抛出 `ValueError`。本题沿用第 4 周可调底数的相邻配对约定。

## [核心直觉] 01 · 新峰值出现时保留旧贡献

**先会** 点积与稳定 softmax。一次只装得下几列 K、V 时，要把前面读过的权重带到下一块。`online(q, keys, values, tile, end)` 接收查询向量、键和值的行列表、块长和可见上界，返回一行加权值向量。只访问下标小于 `end` 的行，使用给定的 `score` 做缩放点积。

**手算与验收**　旧块有两项同分，新块有一项高出 `ln(2)`。峰值升高后，两个旧权重都缩到 0.5，新权重为 1。值依次为 1、3、8，结果应为 5。用例还会改变块长、放入超过 1000 的分数和极大的不可见尾项。自己再检查中间分数是否最多只留一块，数值测试无法证明内存上限。

## [核心直觉] 02 · 让每个有效 token 权重相等

**先会** 加权平均和矩阵按列求和。两卡分别贡献 1 和 3 个有效 token，若本地梯度均值是 1 和 3，直接平均会得到 2。`token_mean(local, counts)` 接收每个 rank 一行的局部平均梯度及各行有效数，返回全局一维平均梯度列表。

$$
g=\frac{\sum_{r\, :\, n_r>0} n_r g_r}{\sum_r n_r}
$$

**手算与验收**　上例应为 2.5。某卡没有有效 token 时直接跳过该行，乘零仍可能传播 NaN。空输入、宽度不一致或为零、计数个数不符、负计数和总数为零都抛出 `ValueError`。这一步验证归约口径，实际通信顺序可接着看 [ring_sum](../labs/w02.py)。

## [核心直觉] 03 · 两张合适的卡能否一起交付

**先会** 元组、组合枚举和排序。`place(pool, job, policy, local=True)` 接收按卡名升序的 [GPU 元组和 Job](../labs/w03.py)，返回新资源池与选中卡名元组。每张卡都要同时满足显存和计算份额，默认还要求整组同机。

**手算与验收**　两台机器各有一张空卡，双卡任务默认返回 `(pool, ())`，允许跨机后才可扣减。候选组按各卡剩余 `gib * 100 + units * 40` 之和排名，`pack` 取最小，`spread` 取最大。40 GiB 与 100 份计算量是本题单卡容量。同分选字典序最小的卡名元组，失败时不扣资源。

## [核心直觉] 04 · 分清共享的是头还是页

### [数学推导 / 源码机制] GQA 与增量 KV Cache

**先会** 张量轴、整数除法和一行注意力。`append(queries, keys, values, cache)` 处理一个新 token，Q 形状为 `[H,d]`，K、V 各为 `[G,d]`。只往历史列表追加一对 `(keys, values)`，再调用给定的 `attend`，返回形状为 `[H,d]` 的列表。

**手算与验收**　H 为 4、G 为 2 时，查询头依次读组 `[0, 0, 1, 1]`。第二步需要同时看见第一步和当前步，各步缓存仍只有 G 组。头数为零、K 与 V 头数不同或 H 无法被 G 整除时，必须在写缓存前抛出 `ValueError`。

### [数学推导 / 源码机制] PagedAttention 的准入与回收

**先会** 整除、栈和引用计数。页表可以指向不连续的物理页。给定每页 token 数和总页数，新建 `Pool` 后补齐 `admit(name, namespace, tokens)`。已有的 `lookup` 会检查命名空间和完整历史，只复用整页，并为重算最后一个 token 留出空间。成功返回复用的 token 数，空间不足返回 `None`。

**手算与验收**　每页 2 个 token，共 3 页。A、B 依次请求同一段 4 个 token，B 可复用 2 个。此时 C 带同样的前缀请求 5 个 token，仍需一张新页。拒绝 C 前后页表、引用和空闲栈必须完全相同。释放 A 后，B 的共享页仍能用。最后释放所有请求，应找回全部 3 页。

## [核心直觉] 05 · 让小数落在整数刻度上

**先会** 分组切片和四舍六入五成双。离群值会挤压同组小权重的可用刻度。`quantize(weights, bits, group, ratio)` 接收权重、位宽、组长和裁剪比例，返回三个列表组成的元组，依次是还原值、整数码和各组尺度。

$$
L=2^{b-1}-1,\qquad s=\frac{\rho \max_j |w_j|}{L},\qquad
q_j=\operatorname{clip}\!\left(\operatorname{round}(w_j/s),-L,L\right)
$$

**手算与验收**　4 位、组内最大绝对值 14、比例 0.5，尺度为 1。此时 2.5 编为 2，3.5 编为 4，负 14 截到负 7。全零组用尺度 1，尾组按实际长度独立取尺度。还原时每个码乘回所在组的尺度。

## [核心直觉] 06 · 对交错完成的回答计算 GRPO 优势

**先会** 字典分组、均值和样本标准差。长回答可能晚于其他题目的回答完成。`advantages(batch, eps=1e-6)` 接收 [Example](../labs/deep06.py) 序列，按完整 `prompt` 分组，使用每条的 `reward`，按输入顺序返回优势元组。

$$
A_i=\frac{r_i-\bar r}{s+\varepsilon},\qquad
s=\sqrt{\frac{\sum_{j=1}^N(r_j-\bar r)^2}{N-1}}
$$

**手算与验收**　同题奖励为 1 和 0 时，样本标准差约为 0.7071，优势约为正负 0.7071。用例会穿插同分组、改动稳定项。组内同分时优势全为零，落单的回答会触发 `ValueError`。这里跟[第 6 周](06.md)用样本标准差，[论文课 06](paper06.md)另有总体标准差示例。

## [核心直觉] 07 · 还原决策时能查到的版本

**先会** 字典和元组比较。昨天的事件今天才更正，昨天的模型看不到今天的更正。`snapshot(rows, at)` 接收乱序的 `(实体, 事件时间, 可读时间, 值)` 和决策时刻，返回一份实体到值的字典。前三项联合唯一。

**手算与验收**　时刻 8 的值为 1，时刻 11 修正为 2。在 10 查询得到 1，在 11 查询得到 2。事件时间、可读时间都必须小于等于决策时刻，先按事件时间选最新，再按可读时间选最后可见的修订。缺少可见记录的实体不返回，值为 0 的实体要保留。

## [核心直觉] 08 · 一秒内究竟服务好了多少请求

**先会** 时间差、平均值与毫秒换秒。`goodput(traces, ttft_limit, tpot_limit)` 接收整批已完成请求和两个毫秒上限。每条记录是 `(到达时刻, 有序输出时刻列表)`，至少有一个 token。返回 `(达标请求数, 每秒达标请求数)`。

**手算与验收**　到达为 100，输出为 `[150, 160, 190]`，首字延迟 TTFT 为 50，后续平均间隔 TPOT 为 20。两项都等于上限也算达标，单 token 的 TPOT 记 0。若两条通过，整批最早到达到最晚完成共 500 毫秒，达标吞吐为每秒 4 条。分母覆盖超时请求，空批或非正时间窗抛出 `ValueError`。

这道题只验证完成请求的统计。继续做[流式服务考核](challenge.md)时，记得把拒绝也放回到达总数，并区分 TPOT 和端到端时延。以上练习验证算法与状态变化，硬件性能仍需另测。
