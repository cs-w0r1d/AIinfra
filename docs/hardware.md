# 第 1、5 周进阶｜从 Ampere 到 Blackwell，亲手写三个 Triton 算子

> **30 秒直觉卡**　餐厅换了自动传菜带，厨师仍要等食材到齐，也不能提前收走还在用的盘子。
>
> **核心问题**　哪一代 GPU 能把搬运、矩阵乘和后处理真正重叠？
>
> **先修清单**　□ 线程块　□ 矩阵乘加

一张卡把矩阵乘的吞吐翻倍，RMSNorm 和 softmax 能快多少？先在这两个算子里找一次矩阵乘。找不到，就要改看每行搬了多少字节、做了几次归约，以及各个线程何时能拿到结果。

**两次实验各约 60 分钟。** 先接[第 1 周](01.md)做前向算子和性能分析，再接[第 5 周](05.md)跑低精度训练。只有 CPU 也能完成推导和第 4 节的数值检查。两个实验都用合成输入，无需下载模型。

## [核心直觉] 1. 跟一块矩阵走过三代 GPU

把计算一个输出块的线程块叫作 CTA。一个 CTA 内每 32 个线程组成一个 warp。在流式多处理器 SM 上，多个 warp 可以共享一块由程序管理的片上内存 SMEM。Tensor Core 负责小矩阵乘加，常写作 MMA。它可以把低精度乘积累加到更高精度的结果里。用哪一种输入、累加和输出格式，要查具体指令及内核。

![线程寄存器、线程块的共享内存、跨 SM 的 L2 和显存](../assets/system-01a.svg)

假设一个 CTA 要做矩阵乘，把相乘的公共维 K 切成很多块。每轮从显存地址读 A 的 128 × 64 块和 B 的 64 × 128 块，输入是 BF16。输出的 128 × 128 个累加值跨轮保留。暂且忽略首次读输出、最后写回、缓存及填充。

$$
B_{AB} = 2(128\times64+64\times128) = 32\,768\ \mathrm{B}
$$

$$
F = 2\times128\times128\times64 = 2\,097\,152\ \mathrm{FLOP},
\qquad I = F/B_{AB} = 64\ \mathrm{FLOP/B}
$$

一轮输入占 **32 KiB**，预取下一轮做双缓冲需要 **64 KiB**。若累加用 FP32，另有 **64 KiB** 的累加值。三笔账落在哪里，决定了还能否再多塞一个 CTA。这个算例描述数据块，实际需要多条 MMA 指令。

|代表芯片|怎样把下一块搬进来|谁发起乘加，累加结果放在哪|精度与适用边界|
|---|---|---|---|
|Ampere A100，SM80|各线程发出 `cp.async`，把全局内存的小段数据直接拷到 SMEM，省去中转寄存器|warp 协作执行 `mma.sync`，片段分散在各线程的寄存器里|第三代 Tensor Core 支持 TF32、BF16、FP16 等。A100 没有原生 FP8 MMA|
|Hopper H100，SM90|张量内存加速器 TMA 按张量描述符搬多维块，少数线程发起，硬件计算地址并跟踪事务|WGMMA（warp group 矩阵乘加）由连续 4 个 warp 共 128 个线程协作，B 从 SMEM 读取，A 可来自 SMEM 或寄存器，结果分布在寄存器|第四代支持 FP8。WGMMA 属于特定架构特性，编译此路径要核对 `sm_90a`|
|Blackwell B200，SM100|沿用 TMA，可在合适的 CTA 集群内多播，避免各 CTA 重读同一块|选出的单个线程可发出 `tcgen05.mma`，专用 Tensor Memory（TMEM）保存累加值。普通线程做后处理时再把结果读入寄存器|第五代支持特定的块缩放 FP8、FP4 等路径。可用单 CTA 或双 CTA 协作，查 `sm_100a` 目标与具体指令|

**别从产品系列推断编译目标。** Ada 的部分卡也能做 FP8。Blackwell 消费卡 SM120 和数据中心 SM100 的指令、内核与库支持不同。能创建 FP8 张量、能选中原生矩阵乘、端到端更快，这三项需要逐一验证。TF32 也容易误读，它允许特定 FP32 矩阵乘降低乘数精度，输入张量仍可按每项 4 字节存储。

## [数学推导 / 源码机制] 2. 异步搬运到底在等什么

先看两个缓冲槽的理想时序。假设搬一块耗时 3 单位，算一块耗时 5 单位，资源能重叠，无额外同步成本。每个槽在计算读完之前都不能重用。

|时间|搬运方|计算方|关键依赖|
|---|---|---|---|
|0–3|块 0 写槽 A|等待|A 的事务全部完成才能读|
|3–6|块 1 写槽 B|算块 0|两方碰不同的槽|
|6–8|等槽 A|继续算块 0|B 已经就绪，A 仍有人读|
|8–11|块 2 写槽 A|算块 1|槽 A 进入下一轮|
|11–13|没有新块|继续算块 1|块 2 已就绪|
|13–18|结束|算块 2|流水线排空|

三个块串行需要 24，双缓冲需要 18。把搬运耗时从 3 减到 1，同样三块变成 16，稳态出块间隔仍是 5。一般地，L 块在上述理想条件下耗时

$$
T(L) = t_{\mathrm{copy}} + t_{\mathrm{mma}} + (L-1)\max(t_{\mathrm{copy}},t_{\mathrm{mma}}).
$$

**Warp Specialization（warp 分工）**让不同 warp 长期扮演搬运、矩阵计算或后处理等角色。Hopper 可以让生产者 warp 里选出的线程发起 TMA，消费者 warp group 执行 WGMMA。生产者少用寄存器时，特定实现还能把更多寄存器预算让给消费者。双缓冲描述数据放在哪，warp 分工描述谁做哪一步，两者可分别实现。短 K、过多缓冲槽、等待分散或驻留 CTA 数下降，都可能吃掉重叠的收益。

### [数学推导 / 源码机制] 在 NVIDIA 的三个实现中找交接点

1. [CUTLASS v4.2.1 的 SM80 主循环](https://github.com/NVIDIA/cutlass/blob/v4.2.1/examples/cute/tutorial/sgemm_sm80.cu#L236-L292)里找 `cp_async_fence` 与 `cp_async_wait`。前者提交一组拷贝，后者允许指定数量的新组仍在执行。线程各自完成等待后，还要保证同伴写的共享数据可见。这个 SGEMM 示例用来读搬运时序。
2. [SM90 的 TMA 与 WGMMA](https://github.com/NVIDIA/cutlass/blob/v4.2.1/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L211-L250)里找两种屏障。`ProducerBarType::wait` 等数据到齐，`warpgroup_commit_batch` 提交计算组，`warpgroup_wait<0>` 等已提交的组全部完成，随后消费者才释放槽。写端等到释放后再用 `arrive_and_expect_tx` 登记下一轮字节数。循环索引绕回时用 phase 区分新旧轮次。若只等到“拷完”就重写 A，上一轮异步计算可能还在读。这个简化教程由部分参与计算的线程兼做搬运，另看[独立分工的 GEMM](https://github.com/NVIDIA/cutlass/tree/v4.2.1/examples/48_hopper_warp_specialized_gemm)。
3. [SM100 的单 CTA 版本](https://github.com/NVIDIA/cutlass/blob/v4.2.1/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu#L298-L366)先等 TMA 屏障，再发出 MMA、等完成信号，最后从 TMEM 读回做后处理。对照[双 CTA 版本](https://github.com/NVIDIA/cutlass/blob/v4.2.1/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L337-L383)，查 `elect_one_cta` 选出的领导者。减少重复读取后，还需支付协作与同步成本。到[论文课 01](paper01.md)复算双 CTA 何时亏损。

## [数学推导 / 源码机制] 3. 先写出尾块里应该放什么

打开 [triton_ops.py](../gpu_labs/triton_ops.py) 的 `kernels()`，先遮住前两个函数体。输入是行主序连续矩阵，每行有 N 列。前两例中一个 Triton program 负责一行，行号取自 `tl.program_id(0)`。`tl.arange` 生成一组逻辑列号，编译器把它们分给多个线程。一列不一定对应一个线程。前两例做归约与逐元素变换，第 4 节的第三例会改用二维网格做矩阵乘。

### [数学推导 / 源码机制] Fused RMSNorm，一次读入要保留什么

$$
y_j = x_j w_j \left(\epsilon + \frac{1}{N}\sum_{k=1}^N x_k^2\right)^{-1/2},
\qquad \epsilon=10^{-5}.
$$

一行只有三个数 3、4、0，权重全为 1。为便于心算先忽略微小的 epsilon。平方和为 25，均方根约为 2.887。向上取 2 的幂得到四个槽，空槽补 0。若误用槽数 4 作分母，均方根变成 2.5，第一项从约 1.039 变成 1.2。**屏蔽读取、使用真实列数、屏蔽写回**要同时做到。

在 `_rmsnorm` 里先把输入转成 FP32，再平方求和。即使 FP16 输入值 300 本身可表示，它的平方 90,000 也超过 FP16 的最大有限值。缩放、乘权重和写回都在一个 kernel 中，避免把整行平方等中间结果写回全局内存。代价是保留整行的压力，4096 列增至 4097 时，逻辑块会从 4096 翻到 8192。是否溢出到本地内存要看编译结果与计数器。

### [数学推导 / 源码机制] Online Softmax，为什么还有第二次读取

访问下一块之前，只保留已读部分的最大值 m 和相对它计算的指数和 l。对非空的新块 B，有

$$
m' = \max\left(m,\max_{j\in B}x_j\right),\qquad
\ell' = \ell\exp(m-m') + \sum_{j\in B}\exp(x_j-m').
$$

初值取负无穷与 0。先读两个 0，得到 m 为 0、l 为 2。下一块只有一个数 ln 2，旧和折半，新项贡献 1，最终分母仍为 2，输出依次是 1/4、1/4、1/2。忘了折算旧和，分母误成 3，三个概率加起来仅为 2/3。

`_online_softmax` 第一次遍历只求两个统计量。要输出全部概率，第二次需重新取得每个输入。若目标是注意力输出，可把对 V 的加权和也纳入递推，参看[第 1 周分块实现](../labs/deep01.py)。对比 [Triton v3.5.0 整行教程](https://github.com/triton-lang/triton/blob/v3.5.0/python/tutorials/02-fused-softmax.py#L85-L108)，本例用多次小归约降低单块规模，也增加循环、重读和指数计算。短行可能更适合一次整行处理。

**反例。** 全行都是 −100，尾块若补 0，虚构的 0 将压过所有真值。这里用负无穷补齐，让无效槽的指数为 0。示例限定输入有限且至少一列，若改成注意力掩码，还需处理整块或整行全被遮住的情形，否则负无穷相减会产生 NaN。

## [数学推导 / 源码机制] 4. 用解释器验数值，再上单卡计时

从仓库根目录运行。只用标准库可查看帮助并运行命令行、配方选择和计时单位测试。计时测试使用模拟事件。

```bash
python3 gpu_labs/triton_ops.py --help
python3 -B -m unittest discover -s tests -p test_hardware.py -v
```

**可选的 CPU 环境。** 以下以 Linux x86-64、Python 3.12 为例，虚拟环境装在临时目录。首次安装需联网。Triton 的解释器在 CPU 执行同一份内核源代码。用下面的命令复查尾块、不同输入类型和目标代码生成。

```bash
cpu=$(mktemp -d)
python3 -m venv "$cpu"
"$cpu/bin/python" -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
"$cpu/bin/python" -m pip install numpy==2.3.5 triton==3.5.0
"$cpu/bin/python" gpu_labs/triton_ops.py --interpret
cache=$(mktemp -d)
TRITON_CACHE_DIR="$cache" AIINFRA_TEST_TRITON=1 "$cpu/bin/python" -B -m unittest discover -s tests -p test_hardware.py -v
```

**本地复核。** 在 PyTorch 2.9.0+cpu、Triton 3.5.0、NumPy 2.3.5 下，默认解释器使用种子 17、5 × 513 的 FP16 矩阵、softmax 块宽 256。下表为 Triton 结果升回 FP32 后，与 FP32 参考逐元素比较所得的最大绝对差。边界样本另含零行、全 −100 行和末列才刷新最大值的行。

|算子|随机输入|边界样本|
|---|---:|---:|
|RMSNorm|0.00191689|0.00030518|
|Online Softmax|0.00000741|0.00010157|

[可选测试](../tests/test_hardware.py)用 FP16、FP32 检查两种算子，列数覆盖 1、255、256、257、4097、16384 等，另测 65536 列的 softmax，共通过 50 组。独立把 4097 列两种内核分别按 FP16、BF16、FP32 编译到 SM80、SM90、SM100，18 组都生成了 cubin。解释执行和离线编译均无法验证真实线程调度、GPU 数值、显存访问或速度。这里没有本课算子的 GPU 跑分或实机截图。

### [数学推导 / 源码机制] 单卡对照

在有兼容驱动的独立 Linux GPU 环境按下列示例安装。先用 `nvidia-smi` 确认设备和驱动。只让进程看到本次使用的卡，CPU 与 GPU 的虚拟环境分开。下面第一个算子命令专查尾块，后三个用于性能对照。

```bash
gpu=$(mktemp -d)
python3 -m venv "$gpu"
py="$gpu/bin/python"
"$py" -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
"$py" -m pip install triton==3.5.0 numpy==2.3.5
out=$(mktemp -d)
nvidia-smi > "$out/device.txt"
"$py" gpu_labs/triton_ops.py --cols 257 --rows 3 --warmup 1 --batches 1 --iters 1
"$py" gpu_labs/triton_ops.py --cols 4096 > "$out/aligned.jsonl"
"$py" gpu_labs/triton_ops.py --cols 4097 > "$out/tail.jsonl"
"$py" gpu_labs/triton_ops.py --op softmax --cols 4097 --tile 1024 > "$out/tile1024.jsonl"
```

先查 `config` 的卡名、计算能力、版本和参数，再查两路实现各自的 `verified`。脚本在检查前把 Triton 输出填为 NaN，漏写会失败。参考用 FP32 运算，输入仍是原精度已舍入的值。逐元素要求如下，softmax 另查每行概率和。以 FP16 为例，rtol 取 0.002，atol 取 0.000002。单看最大绝对差会掩盖某些接近零的错误。

$$
|y_j-y_j^{\mathrm{ref}}|\leq \mathrm{atol}+\mathrm{rtol}\,|y_j^{\mathrm{ref}}|.
$$

再读 `timing`。对照组调用 PyTorch 的 `rms_norm` 和 `softmax`。分配输出都在调用中完成，实际融合程度取决于框架版本。两组各预热 10 次并同步，交替先后顺序，用同一条流的 CUDA Event 计 7 批，每批 25 次，等结束事件再读取。保留每批折合的单次毫秒数 `samples_ms`，取中位数 t。很短的工作也会受 CPU 发射速度影响。

设 R 行、N 列、每元素 b 字节。逻辑流量只把必要的输入和输出各算一次，RMSNorm 再为整次调用计一份权重。十进制有效带宽为

$$
B_{\mathrm{softmax}}=2RNb,\quad B_{\mathrm{RMSNorm}}=(2RN+N)b,\quad
\mathrm{GB/s}=\frac{B}{10^6\,t_{\mathrm{ms}}}.
$$

例，4096 × 4097、FP16 的 softmax 逻辑流量为 67,125,248 B。这个实现两遍读输入，按源码还应多算一遍输入，实际去 DRAM 的字节数又会受缓存、事务和编译优化影响。有效带宽超过显存标称带宽时，先检查单位、缓存热度及实际硬件计数。对照[第 1 周 Roofline](01.md)时，两边必须用同一层存储的字节数。

### [数学推导 / 源码机制] 二维分块矩阵乘，复用发生在哪里

读 `_matmul` 时，先画输出。A 为 M × K，B 为 K × N。两个 `program_id` 分别选中输出 C 的一段行、一段列，交叉处的方块由一个 program 独占。它沿 K 每轮读 32 列 A 和 32 行 B，以 `tl.dot` 把部分积累加进 FP32 的 `acc`，最后按输入类型写回。M、N 越界处禁止读写，K 尾块两侧都补零。对照 [Triton v3.5.0 官方矩阵乘教程](https://github.com/triton-lang/triton/blob/v3.5.0/python/tutorials/03-matrix-multiplication.py)，本例直接用二维网格，没有对 program 的顺序做分组优化。

**手算一轮。** 输出块宽高各 64 时，每个 A 元素和 64 个 B 元素相乘。FP16 的两个输入块共 8192 B，做 262,144 FLOP，单看这轮输入得到 32 FLOP/B。块边长换成 32，复用减半。回到整次调用，若 A、B 各读一次、C 写一次，每项 b 字节，脚本按下式计算有效工作量和理想算术强度。

$$
F=2MNK,\qquad D=b(MK+KN+MN),\qquad I=F/D.
$$

先用第 4 节建好的 CPU 环境复算。显式选择 `--op matmul`，默认 `both` 仍只跑前两种算子。

```bash
"$cpu/bin/python" gpu_labs/triton_ops.py --op matmul --interpret --m 65 --n 67 --k 35
```

这组输入启动 2 × 2 个 program。右下角只有 1 × 3 个有效输出，最后一轮 K 也只剩 3 项。种子 17 的 FP16 解释执行中，Triton 相对 FP32 参考的最大绝对差为 0.00097632。用 304,850 FLOP 除以 17,950 B，得到 16.983 FLOP/B。脚本把 B 除以 K 的平方根以稳定输出量级，矩阵乘的绝对容差取 0.00005。可选测试新增 8 组 FP16、FP32 数值检查和 9 组 SM80、SM90、SM100 离线编译，均通过。这些检查无法测量 GPU 速度。

**怎样知道 `tl.dot` 编译成了什么？** 运行上面的可选测试后，用下面的循环同时读编译目标、输入类型与第一条乘加指令。编译缓存中的 `.ttir` 是 Triton 中间表示，`.ptx` 是交给 NVIDIA 汇编器的虚拟指令。

```bash
for file in "$cache"/*/_matmul.ptx; do
  grep -m1 -oE '!tt.ptr<[^>]+>' "${file%.ptx}.ttir" | head -1
  grep -m1 '^\.target' "$file"
  grep -m1 -oE 'mma\.sync|wgmma\.mma_async|tcgen05\.mma|fma\.rn\.f32(x2)?' "$file"
done
```

本例在 Triton 3.5.0 下固定输出块 64 × 64、4 个 warp。FP16 和 BF16 两组在 `sm_80`、`sm_90a`、`sm_100a` 上分别看到 `mma.sync`、`wgmma.mma_async` 和 `tcgen05.mma`。把输入换成 FP32，脚本指定 `input_precision="ieee"`，三份 PTX 分别出现 `fma.rn.f32`、`fma.rn.f32` 和 `fma.rn.f32x2`。因此，看到 `tl.dot` 还不能断言用了 Tensor Core。形状和编译选项改变后要重新检查，实际设备利用率仍需用 profiler 测量。

**单卡复现[第 1 周第 2 节](01.md)。** 在支持 BF16 的卡上固定 K、N，只改行数 M。另一次固定 M，把 `--block` 由 64 改成 32 或 128，预测哪些指标应该不变。

```bash
for m in 1 161 162 256; do
  "$py" gpu_labs/triton_ops.py --op matmul --dtype bf16 --m "$m" --n 4096 --k 4096 --block 64
done
```

先查 `verified`，再并排读 Triton 与 `torch.matmul` 的 `median_ms` 和 `TFLOP_s`。把毫秒换成秒后，用有效 FLOP 除以耗时再除以万亿。固定形状时，换块大小不会改变 `FLOP_per_byte`，却能改变实测吞吐。M 为 1 时，一个 64 行的块只有首行有效。性能差异要结合尾块浪费、缓存命中与并发度解释。下节的 NVTX 采集循环也可把 `op` 换成 `matmul`，同步把形状参数改成这里的 M、N、K。

## [工程反例 / 排障深水区] 5. 怎样拍两张能复核的 Nsight 图

**先读真实示例。** 以下均来自 [NVIDIA Accelerated Computing Hub 的开发工具教程](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/Accelerated_Python_User_Guide/notebooks/Chapter_10_Developer_Tools.ipynb)，工作负载分别为 CuPy 和 Numba，不能拿其中的毫秒数评价本课算子。

1. [Nsight Systems 官方时间线](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/Accelerated_Python_User_Guide/notebooks/images/chapter-10/cupy-profiling-4.png)中，找 Python 主线程的 NVTX 范围，再找 CUDA HW 下对应的 GPU 执行区间。两者起点可能错开，CPU 已发出请求时 GPU 还有前面的工作要做。官方图还采集了 GPU Metrics，下面的最小命令只采 CUDA 和 NVTX。
2. [Nsight Compute 官方 Details 页](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/Accelerated_Python_User_Guide/notebooks/images/chapter-10/numba-profiling-3.png)里先比 Compute 与 Memory 的相对利用率，再到 Memory Workload Analysis 找设备内存流量。作者用[基线对照图](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/Accelerated_Python_User_Guide/notebooks/images/chapter-10/numba-profiling-7.png)比较向量加法的 FP64 与 FP32，核查缩短的执行时间是否伴随更少的访存。

### [工程反例 / 排障深水区] 在自己的卡上复现对照

沿用第 4 节的 `py`。确认 Nsight 工具版本支持目标卡，准备一个新目录。Systems 负责看主机发射和设备时间线。Compute 通过 NVTX 名称只采计时批，跳过编译、验算、预热。`/` 表示匹配由 push/pop 标出的范围。每次只留一个批次和一次调用，若框架内部发出多次 kernel，报告中要全部核对。

```bash
prof=$(mktemp -d)
nsys --version
ncu --version
nsys profile --trace=cuda,nvtx --sample=none -o "$prof/rows" \
  "$py" gpu_labs/triton_ops.py --cols 4097 --batches 2 --iters 8
nsys stats --report cuda_gpu_kern_sum "$prof/rows.nsys-rep"
for op in rmsnorm softmax; do
  for impl in torch triton; do
    name="bench_${impl}_${op}"
    ncu --nvtx --nvtx-include "$name/" --set detailed -o "$prof/$name" \
      "$py" gpu_labs/triton_ops.py --op "$op" --cols 4097 --batches 1 --iters 1
  done
done
```

**图一，保留时间轴和流。** 在 `nsys-ui` 打开 `rows.nsys-rep`，对齐同一批的 `bench_torch_rmsnorm` 与 `bench_triton_rmsnorm`，再看 softmax。保留 NVTX、CUDA API、GPU stream、时间刻度和设备名。每个范围有 8 次调用，数一数每次调用包含几个内核。批末在等事件，空隙是刻意引入的。全程汇总表还包含校验与预热，不能拿总时长除以 8。

**图二，保留内核名和指标单位。** 在 `ncu-ui` 打开对应的 `.ncu-rep`，选 PyTorch 的主要内核设为 Baseline，切到对应 Triton 内核。截图保留形状记录、Duration、寄存器数、占用率和 DRAM 读写量。若有多内核，另列其余内核的工作，比较整次调用仍用关掉分析器的 Event 结果。Compute 会重放并可能清缓存，不把采集时的 Event 计时当基准。

|先写预测|只改一个变量|什么观察会推翻预测|
|---|---|---|
|RMSNorm 4097 列因寄存器溢出而慢|将命令中列数改成 4096，另存一套报告|本地内存访问未增加，检查尾部空槽、行首对齐和并发度|
|softmax 块更大会减少循环并缩短耗时|固定 4097 列，将 `--tile` 从 256 调到 1024|循环减少但跨 warp 归约、寄存器压力或等待增加，总时间上升|
|softmax 两遍读必然有两倍 DRAM 读量|保持宽度，提高行数让工作集明显大于 L2|同一行的第二遍访问仍命中缓存，对照 L2 与 DRAM 两层计数|

保留原始报告、无分析器的 JSONL 和命令。若 `ERR_NVGPUCTRPERM` 阻止采样，记录缺失项，在获准访问计数器的环境重采。遇到空报告时先用时间线核对实际 NVTX 名字，再查 [ncu 命令行文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)中的 NVTX Filtering。查越界可另跑 `compute-sanitizer --tool memcheck --error-exitcode 1 "$py" gpu_labs/triton_ops.py --rows 3 --cols 257 --warmup 1 --batches 1 --iters 1`。

## [数学推导 / 源码机制] 6. FP8 训练先问两件事，何时量、量多大一块

回到真正会调用矩阵乘的线性层。假设把一个张量的绝对值最大值记作 amax，缩放时乘以 s，反量化时除以 s。以下用 E4M3 的最大有限值 448，暂不考虑非有限输入。

$$
q_i = Q_{\mathrm{E4M3}}(s x_i),\qquad \widehat{x}_i = q_i/s.
$$

**何时量。** 当前缩放先求当前张量的 amax，再做量化，通常多一次数据访问或归约依赖。延迟缩放边转换边记录新峰值，本次采用过去 H 步的峰值来决定 s，避免先扫一遍当前张量。取历史最大值的简化公式如下，r 是预留量 margin，分母要求非零且有限。

$$
a_t = \max_i |x_{t,i}|,\qquad s_t = \frac{448}{2^r\max(a_{t-1},\ldots,a_{t-H})}.
$$

假设旧峰值为 4、r 为 0，本次乘 112。突遇 128 会得到 14,336，超出量程，饱和转换后反算只有 4。下一步若窗口里还有 128，缩放降到 3.5。此时微小值 0.0001 乘后仅为 0.00035，低于 E4M3 最小正次正规数的半格，按最近舍入变成 0。窗口越长，这个尖峰影响普通数据越久。把 r 调到 1 可留两倍余量，代价是小值更易归零。TE 的延迟配方初始 scale 为 1，零值与非有限峰值另有[保护分支](https://github.com/NVIDIA/TransformerEngine/blob/v2.8/transformer_engine/pytorch/fp8.py#L732-L756)。

**量多大一块。** 若只有第一个块含尖峰，第二个块的最大值仍为 4，按块缩放可让第二块的小值保留更多有效信息。代价是每块的尺度、对齐与额外转换。矩阵乘沿 K 分块时，各部分和的单位不同。以两个乘数都按块量化为例，不能在算完所有 K 后随意乘同一个常数。

$$
C_{ij} \approx \sum_g \frac{1}{s^A_{ig}s^B_{gj}}
\sum_{k\in g} q^A_{ik}q^B_{kj}.
$$

转置还会改变分组。行向量中连续 32 项与列向量中连续 32 项的最大值可能完全不同。需要两个方向时，优先从高精度原件分别量化，直接转置量化后的字节会错配尺度，从已量化数据再量化也会叠加误差。

|格式或配方|每组如何表示|选择前要验证什么|
|---|---|---|
|FP8 E4M3 与 E5M2|前者最大有限值 448，后者 57,344。1 右边的间隔分别为 1/8、1/4|HYBRID 前向用 E4M3，反向梯度可用 E5M2 以换取更大范围。范围变大并不保证小梯度或累加准确|
|TE `Float8BlockScaling`|默认激活和梯度按 1 × 128、权重按 128 × 128。FP32 容器存尺度，默认约束为 2 的幂|TE 2.8 的此实现要求 Hopper 和 PyTorch 的 CUDA 版本至少 12.9|
|MXFP8|连续 32 项共用一个 E8M0 尺度，每项理想开销为 8.25 位|TE 2.8 的训练检查接受计算能力至少 10.0 且低于 12.0 的设备，不能直接套到所有 Blackwell 卡|
|NVFP4|E2M1 最大有限值 6，典型一维方案每 16 项共用一个 E4M3 尺度，整张量再配 FP32 尺度。未计全局尺度时每项 4.5 位|训练还可能用二维权重块、随机舍入与变换。普通 INT4 权重、NF4 码本和原生 FP4 乘加的数值与内核路径各异|

这里的版本限制来自 [TE v2.8 的设备检查](https://github.com/NVIDIA/TransformerEngine/blob/v2.8/transformer_engine/pytorch/fp8.py#L35-L95)。查[四种 FP8 与 NVFP4 的配方定义](https://github.com/NVIDIA/TransformerEngine/blob/v2.8/transformer_engine/common/recipe/__init__.py#L116-L453)和[块长度与填充](https://github.com/NVIDIA/TransformerEngine/blob/v2.8/transformer_engine/pytorch/tensor/float8_blockwise_tensor.py#L127-L164)时，记得把硬件能力和这个库版本的可用布局分开看。

## [工程反例 / 排障深水区] 7. 两个小模型从同一起点训练，哪一步开始分叉

[fp8_recipe.py](../gpu_labs/fp8_recipe.py)创建两份参数相同的两层 `te.Linear`，中间接 GELU。用固定的 256 × 256 输入拟合逐元素正弦，输入和激活基线为 BF16，参数、AdamW 状态和损失用 FP32。实验组让 TE 在指定线性层启用 FP8。损失按通道求和、按样本平均，若改成全元素平均，反向梯度会额外缩小 256 倍。每步两边都做前向、反向和独立更新。它检验训练数值，不衡量吞吐或真实任务质量。

### [工程反例 / 排障深水区] 先核对设备与安装

新建独立环境，避免改动第 4 节的 PyTorch 与 Triton。以下给出 Transformer Engine（TE）2.8.0、PyTorch 2.8.0 的 CUDA 12.9 安装示例。需兼容驱动、CUDA Toolkit、cuDNN、NVCC 和 C++ 编译器，参考 [TE 的安装说明](https://github.com/NVIDIA/TransformerEngine/blob/v2.8/README.rst#L193-L215)。运行前核对 `torch.version.cuda`，它可能和 `nvidia-smi` 显示的驱动可支持版本不同。

```bash
teenv=$(mktemp -d)
python3 -m venv "$teenv"
tp="$teenv/bin/python"
"$tp" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
"$tp" -m pip install setuptools wheel packaging ninja numpy
"$tp" -m pip install --no-build-isolation 'transformer_engine[pytorch]==2.8.0'
"$tp" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())'
"$tp" gpu_labs/fp8_recipe.py --recipe delayed
```

脚本选用 [TE 2.8 的 fp8_autocast](https://github.com/NVIDIA/TransformerEngine/blob/v2.8/transformer_engine/pytorch/fp8.py#L646-L705)。每个模块在一个上下文里只调用一次，退出前向上下文后才执行反向。普通张量级 FP8 在 Ada 还要检查 CUDA 与 cuBLASLt。A100 及更早硬件不能直接完成这组 FP8 训练。脚本遇到不支持的组合会报告原因。

### [工程反例 / 排障深水区] 再制造一次可定位的尖峰

```bash
"$tp" gpu_labs/fp8_recipe.py --recipe delayed --history 4 --spike-step 3
"$tp" gpu_labs/fp8_recipe.py --recipe delayed --history 1 --spike-step 3
"$tp" gpu_labs/fp8_recipe.py --recipe current --spike-step 3
# 仅在对应设备上二选一
"$tp" gpu_labs/fp8_recipe.py --recipe block --spike-step 3
"$tp" gpu_labs/fp8_recipe.py --recipe mx --spike-step 3
```

1. **核对历史。** 第 3 步把左上角改成 128，观察 `input_amax` 和延迟配方的 `input_over_range`。后者按首层输入乘本步 `input_scale` 后超过 448 的元素计数，无法反映所有层或硬件饱和指令数。脚本在前向前读取 TE 2.8 的[内部缩放状态](https://github.com/NVIDIA/TransformerEngine/blob/v2.8/transformer_engine/pytorch/fp8.py#L889-L936)，退出后再读可能已经更新。若窗口取 4、其余步均无更大峰值，预测第 4 至 7 步受其影响，第 8 步才恢复。窗口取 1 时再验证一次。
2. **控制变量。** 默认各组前后向量化格式固定为 E4M3。先比 `delayed` 与 `current`，再在同一台机器上比 `current` 与它支持的块缩放。一次只换一个配方，记录实现间的累加策略差异。若专门看反向范围，再给张量级配方加 `--hybrid`。跨卡混合比较无法隔离缩放效应。
3. **排除误判。** 观察 `bf16_loss`、`fp8_loss`、两边的梯度范数和 `grad_cos`。第 1 步权重相同，之后梯度差也包含已累积的参数偏差。定位单步量化误差时，用同一组权重重放该批，保留此前的 FP8 历史，并从首个异常层查输入、权重、梯度。训练断点除优化器外还应验证 scale 和 amax 历史可恢复。多卡另查 `fp8_group` 与 `reduce_amax` 的范围。

**交付。** 一张表并列 PyTorch 与 Triton 的形状、误差、七批原始耗时和有效带宽，附两张可回溯到报告的截图。另一张表列第 2、3、4、8 步的峰值、尺度和梯度对照，写明哪些列只适用于延迟配方。没有相应硬件就交解释器记录、手算预测和待测项。本次制作核对了 TE 2.8 设备判断、配方定义及四种构造参数，尚未在 GPU 上运行 TE 训练或 Nsight 采集。
