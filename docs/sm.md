# 第 1 周进阶｜因果注意力的 SM 调度与 L2 复用

> **30 秒直觉卡**　把最后一排大题先发下去，大家能同时交卷。若每人又要轮流从同一个小书架取不同的书，先发哪几份题还会影响取书次数。
>
> **核心问题**　同一批注意力计算，怎样让最后一个 SM 尽早完工，又避免反复搬回同一块 KV？
>
> **先修清单**　□ 因果掩码　□ 线程块与 warp　□ 分块注意力

**建议用时 40 分钟。** 先看[硬件专题](hardware.md)的单个线程块，接着看整张卡。下面的[实验](../labs/sm.py)只依赖 Python 3.11+ 标准库。它把调度与访存拆成两组可核对的计数。读到最后，再对照 FlashAttention-4 的论文和实现，判断哪条结论需要真机验证。

## [核心直觉] 1. 一个 SM 能放多少工作，整张卡又有多少工作

读 Stanford CS336 2026 春季[第 5 讲第 10–11 页](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf#page=10)。一个线程块（CTA）分配到一个流式多处理器（SM）。同一 CTA 的 warp 能用共享内存交换数据。调度下一个 CTA 时，它不会继承前者的共享内存内容。不同 SM 再读相同的全局地址，仍有机会命中片上的 L2 缓存。

先复算[第 6 讲的占用率代码](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_06.py#L93-L120)。取程序里的 128 线程、每线程 160 个 32 位寄存器、每 SM 65,536 个寄存器和 64 个 warp 槽。每个 CTA 要 20,480 个寄存器和 4 个 warp 槽。只计这两项，最多放 3 个 CTA，理论 warp 占用率上界为 12/64，即 18.75%。

再给这个教学 SM 分配 192 KiB 可用共享内存，假设一个 CTA 需要 32 KiB 的 Q 和每级 64 KiB 的 KV。预取级数为 s，忽略对齐、屏障、寄存器分区和其他限制，驻留 CTA 数上界为

$$
R(s)=\min\left(
\left\lfloor\frac{65536}{128\cdot160}\right\rfloor,
\left\lfloor\frac{64}{4}\right\rfloor,
\left\lfloor\frac{192}{32+64s}\right\rfloor
\right).
$$

单级能放 2 个，双级只能放 1 个。双级有机会把下一块 KV 的搬运藏在计算里，收益需要与同时驻留的 warp 数减少一起评估。这是给定资源预算的上界。具体 kernel 还要查编译后的寄存器、静态和动态共享内存、每块上限与集群要求。

**接下来固定一个 SM 同时处理一个任务**，只研究网格层面的负载。即使每个执行中的 CTA 都能完美隐藏延迟，任务长短不一也可能让部分 SM 提早空闲。

## [数学推导 / 源码机制] 2. 三角形里有多少块

取单条序列、H 个独立的多头注意力头（MHA），Q、K、V 等长，均为 BF16，头维 128。每 128 个 token 一块，恰好有 N 块。一个任务负责一个头的一整块 Q。对编号从 0 开始的查询块 q，只需扫描编号 0 到 q 的 KV 块。对角块内部仍要逐元素屏蔽未来位置。

每扫描一次 KV 记一个时间单位，含对角块。设 P 个相同的 SM，不可拆分单个任务。总工作量 W、完工时间 T 的下界和网格忙碌比例 U 为

$$
W=H\sum_{q=0}^{N-1}(q+1)=\frac{HN(N+1)}2,\quad
T\geq\max\left(N,\left\lceil W/P\right\rceil\right),\quad
U=\frac{W}{PT}.
$$

一个下界来自最长任务，另一个来自平均工作量。即便 P 大于任务数，最长任务也要 N 步。U 只看 SM 有无任务，无法给出 warp 占用率或 Tensor Core 利用率。

**手推一次。** 一个头、四个查询块、两个 SM。任务按队列发给最早空闲的 SM，同时空闲时按 SM 编号升序。表中数字为任务长度，括号里是执行区间，左闭右开。

|队列|SM 0|SM 1|完工时间|空闲槽数|
|---|---|---|---:|---:|
|1、2、3、4|1 (0–1)，3 (1–4)|2 (0–2)，4 (2–6)|6|2|
|4、3、2、1|4 (0–4)，1 (4–5)|3 (0–3)，2 (3–5)|5|0|

长任务优先（LPT）让末尾的小任务有机会填上空隙。第二行恰好达到下界。一般的 LPT 是启发式方法，不能由这个例子推断总能取到下界。

```bash
python3 labs/sm.py --heads 1 --blocks 4 --sms 2 --trace
```

## [数学推导 / 源码机制] 3. 跨几个头一起排

一个 KV 块对包含 K 和 V 两个矩阵，共占 **2 × 128 × 128 × 2 = 65,536 字节**。记留给 KV 的 L2 预算为 C 字节，一个头的完整工作集为 D 字节。为方便整除映射，取能容纳的头数向下舍入到 2 的幂，至少取 1。

$$
D=65536N,\qquad
G=2^{\left\lfloor\log_2\left(\max(1,\lfloor C/D\rfloor)\right)\right\rfloor}.
$$

取一个头只是对排队次序的约束。当 C 小于 D 时，连这个头也装不下。最后一组若不足 G 个头，只遍历实际头数。组间没有全局屏障，上一组的长任务仍可能在跑。

|实验选项|队列从外到内的遍历顺序|希望改善什么|
|---|---|---|
|`short`|每个头内，查询块从短到长|同一个头的任务相邻|
|`global`|查询块从长到短，每种长度遍历全部头|尽早启动所有长任务|
|`section`|按 G 个头分组，组内查询块从长到短，每种长度遍历组内各头|同时控制末尾空闲和活跃工作集|

**缓存如何计数。** 每个时间单位，按 SM 编号升序，让各活动任务读取一个 KV 块，块号从 q 递减到 0。缓存键为 `(头号, KV 块号)`，按 64 KiB 整块容纳，满时淘汰最久未使用的块。失效后立即插入，因而同一时间单位稍后发出的同址访问可以命中。命中和失效在调度器里都算一步，避免先假设一个未经测量的延迟。这里的失效次数用来比较访问顺序，实际 L2 有更细的缓存行、并行在途请求、替换策略和其他流量。

## [工程反例 / 排障深水区] 4. 负载完全均匀，为什么仍要看 L2

```bash
python3 labs/sm.py
python3 labs/sm.py --cache-kib 2048
python3 labs/sm.py --heads 5 --trace
```

默认 4 个头、8 块、3 个 SM、1024 KiB 的 KV 预算。每头 512 KiB，恰能容纳两个头。计算量 144 步，完工下界 48 步，至少访问 32 个不同的 KV 块。第二次运行只把预算翻倍。

|顺序|完工步数|空闲槽数|忙碌比例|1024 KiB 失效|2048 KiB 失效|
|---|---:|---:|---:|---:|---:|
|short|51|9|94.1%|32|32|
|global|48|0|100%|98|32|
|section|48|0|100%|32|32|

`global` 与 `section` 都把空闲槽降到 0。但当全体头的 KV 放不下时，`global` 多出 66 次失效。预算翻倍后，二者的访问顺序和计数都相同。不能把 98/32 当成加速比，负载、缓存失效与真实停顿之间还隔着预取、带宽和延迟隐藏。

**把结论反过来试。** 第三次运行改为 5 个头，恢复默认预算。分组大小依次是 2、2、1。`global` 用 60 步、失效 145 次，`section` 用 61 步、失效 40 次。若只比较忙碌比例，会偏好前者。若只比较失效次数，又看不见后者的最后 3 个空闲槽。再把预算设为 0，三种顺序应该都失效 W 次。[自动化测试](../tests/test_sm.py)还用按完工时间分配任务的另一种算法交叉检查逐步模拟。

## [工程反例 / 排障深水区] 5. 从论文找到实际执行的分支

[FlashAttention-4 作者技术稿 §3.3](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/assets/fa4_paper.pdf)讨论了因果掩码的 LPT 与 L2 分组。文中在 H200、BF16、头维 128 的 MHA 例子中报告 4%–8% 的 FLOPS 提升。该数值属于论文配置。上面的合成任务只验证这两种效应能同时发生。接着查 2026 年 12 月的官方 CuTe DSL 实现。

1. [SM100 调度器选择](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L424-L447)先判断变长查询，再判断因果、局部窗口等条件。固定长度的因果分支选 `SingleTileLPTScheduler`。另看[任务数的计算](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L1003-L1035)，两个 CTA 协作时会按组计任务。不能直接用物理 CTA 数套本课公式。
2. [构造分组](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/tile_scheduler.py#L565-L586)用 64 位整数计算一个头的 KV 字节，再从预算求 `swizzle`。若序列长为 4,194,304、头维均为 128、每元素 2 字节，乘积正好是 2 的 31 次方，已超出有符号 32 位整数上限。留意 `lpt_global` 可覆盖分组大小，且[仅部分路径允许启用](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L502-L509)。
3. [静态坐标映射](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/tile_scheduler.py#L739-L756)通过整除和余数得到头号和查询块，单独处理尾组，然后反转查询块编号。对照[主循环从高编号加载 KV](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/cute/flash_fwd_sm100.py#L2171-L2202)。前者是任务间顺序，后者是任务内顺序。网格坐标映射本身也不保证硬件按模拟器规定的 SM 编号顺序发射。

**真机验证方案。** 在同一支持的路径固定头数、头维、序列长、精度、CTA 形状和预热轮数，先验输出，再比较两个调度配置。按[分析器指南](hardware.md)分别记录脱离分析器的 Event 中位时间和 Nsight Compute 中的 L2 读命中率、DRAM 读字节、活跃 warp 比例及寄存器数。若改变顺序时还改变了 CTA 数或预取级数，先拆成两轮实验。若是 GQA，多条查询头还会共享同一份 KV，需要先把缓存键改为 KV 头号，重新验证任务到头的映射。
