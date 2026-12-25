# 第 5 周进阶｜MXFP4 打包、尺度与旋转误差

> **30 秒直觉卡**　同一组人共用一把只有八个正向刻度的尺子。把量程扩大一倍，最高的人终于量得下，最矮的几位却全落到了零。
>
> **核心问题**　一个值都没有超量程，点积误差为什么反而扩大了十倍？
>
> **先修清单**　□ 二进制浮点数　□ 量化与反量化　□ 向量点积

**建议用时 45 分钟。** [第 5 周](05.md)讨论 INT4 和校准集，本节做一次 4 位浮点数的逐字节验收。只用 Python 3.11+ 标准库。先写下 7.5 和 0.5 在同一组时该如何编码，再运行[配套实验](../labs/microscale.py)。

```bash
python3 labs/microscale.py
```

## [核心直觉] 1. 从 32 个数到 17 字节

打开 Stanford CS336 2026 春季[第 2 讲](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_02.py#L174-L179)，抄下 FP4 的取值，再看[第 5 讲第 27–29 页](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf#page=27)的块尺度。读材料时分别核对元素格式、组长和尺度编码。第 29 页标题写 MXFP4，页脚写每 16 项一个 E4M3 尺度，后者对应常见的 NVFP4 局部尺度。这里按 [torchao 的 MX 格式常量](https://github.com/pytorch/ao/blob/3e2683f61744f8de603b58414ce5ef837eb593d9/torchao/prototype/mx_formats/constants.py#L35-L64)采用 **32 个 E2M1 元素共用一个 E8M0 尺度**。NVFP4 的全局尺度与训练配方见[硬件专题](hardware.md)。

E2M1 从高位到低位分别是符号位、两位指数、一个尾数位。指数偏置为 1。指数域为 0 时，隐含首位为 0，得到 0 和 0.5。其余三档指数的隐含首位为 1，实际指数依次为 0、1、2。符号位为 0 时有下表，置 1 得负值，包含负零。

|低三位|000|001|010|011|100|101|110|111|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|幅值|0|0.5|1|1.5|2|3|4|6|

编码时就近舍入，恰落在中点则选最低位为 0 的编码。0.25 取 0，0.75 取 1，5 取 4，超量程时饱和到正负 6。相邻格点的间距会变，不能用一次整数舍入复现。每字节先放偶数下标的低四位，再把奇数下标的码移到高四位。例如 1 和 −2 分别编码为 2 和 12，合起来是 `0xc2`。

尺度字节 c 在 0 到 254 之间时，代表正数 `2^(c−127)`。255 保留给 NaN，0 表示最小正尺度。全零组可以取 c 为 0，再把各元素编码成零。一个组因此占 16 字节数据和 1 字节尺度，理想成本 **4.25 位/元素**。这个数字不含对齐、形状、转置副本和工作区。若一行 33 项需单独补齐两组，有效成本变为 34 × 8 / 33 ≈ 8.24 位/元素。

## [数学推导 / 源码机制] 2. 为什么 6 和 6.001 会选出不同尺度

本节 s 表示**反量化乘数**，正好与[FP8 延迟缩放](hardware.md)一节的量化乘数互为倒数。设组内绝对最大值为 a，先取 a 大于零，且暂不触及尺度指数边界。Q 表示到上表带符号格点的舍入与饱和。

$$
\widehat{x}_i=sQ(x_i/s),\qquad
s_F=2^{\lfloor\log_2 a\rfloor-2},\qquad
s_R=2^{\lceil\log_2(a/6)\rceil}.
$$

`floor` 用最大元素的指数减去 E2M1 的最大实际指数 2。这样 a 除以尺度后落在 [4, 8)，大于 6 时会饱和。`rceil` 取能覆盖 a 的最小 2 的幂。把 a 分解为下式，可以直接得到两种策略的分界。

$$
a=m\,2^e,\quad \tfrac12\le m<1,\qquad
s_F=2^{e-3},\qquad
s_R=\begin{cases}s_F,&m\le 3/4,\\2s_F,&m>3/4.\end{cases}
$$

原因是 `6 × 2^(e−3) = 0.75 × 2^e`。脚本用 `math.frexp` 直接比较二进制尾数，避免在阈值附近再做一次对数舍入。指数过小时钳到 −127。代码拒绝非有限值，要求进入编码器的组峰值小于 2 的 128 次方。教学实现使用 Python 浮点运算，真实 FP32 输入转换、次正规数处理及指令舍入可能改变临界值。

```bash
python3 labs/microscale.py --spike 6
python3 labs/microscale.py --spike 6.001
python3 labs/microscale.py --bytes
```

输入向量 x 的首项是尖峰，其余 31 项都等于 0.5。权重 w 全为 1。先读 `raw` 两行。尖峰为 6 时，两种尺度均为 1，点积同为 21.5。只增加 0.001，`rceil` 就把尺度升至 2。其余各项除以 2 得 0.25，恰落在中点，全部舍入到零。`rceil` 的输出变成 6。这里变的是 31 个未被改动的输入在新尺度下的编码。

## [工程反例 / 排障深水区] 3. 让两种验收指标给出相反的结论

第三条命令使用默认尖峰 7.5，精确点积为 23。权重每项为 1，量化尺度为 0.25，全部可以精确表示。`over_x` 统计原输入超出当前量程的项数。`lost_x` 只统计原本非零、复原后变零的项。

|策略|尺度字节与首个数据字节|超量程|归零|复原的 x|点积|绝对误差|
|---|---|---:|---:|---|---:|---:|
|floor|`7f`，`17`|1|0|6 和 31 个 0.5|21.5|1.5|
|rceil|`80`，`06`|0|31|8 和 31 个 0|8|15|

读 `17` 时，低四位 7 对应 6，高四位 1 对应 0.5。读 `06` 时，低四位 6 对应 4，还要乘当前尺度 2。**消除一次超量程让点积误差扩大十倍。** 换成 `--probe first`，只让首项权重为 1，另外 31 项权重为 0。量化后的 x 字节完全不变，参考点积为 7.5，两种策略的误差变为 1.5 与 0.5，优先级反转。

为什么按超量程比例选配方会失效？若输入和权重分别产生误差 u 和 v，点积误差由三项决定。

$$
(x+u)^\top(w+v)-x^\top w
=u^\top w+x^\top v+u^\top v.
$$

第一组实验里 v 为零，31 个小误差沿 w 同向叠加。第二组里 w 与这部分误差正交。为一层选精度时，至少保留分组尺度、归零率、超量程率，还应在有代表性的激活上比较输出误差。

## [数学推导 / 源码机制] 4. 把尖峰摊开，精度总会提高吗

[DuQuant++ 论文](https://arxiv.org/abs/2604.17789)研究细粒度旋转与 MXFP4。[2026 年 4 月作者仓库](https://github.com/Hsu1023/DuQuant-v2/blob/6c13ec07a3241f2d4ad6415a06403aef43919db9/README.md#L19-L27)把旋转块长对齐到 32。对照[旋转搜索实现](https://github.com/Hsu1023/DuQuant-v2/blob/6c13ec07a3241f2d4ad6415a06403aef43919db9/quantize/quantizer.py#L240-L299)中的候选变换和 `select_length`，再查[FP4 的各个中点](https://github.com/Hsu1023/DuQuant-v2/blob/6c13ec07a3241f2d4ad6415a06403aef43919db9/quantize/fp4_ops.py#L5-L28)。本节按作者公开实现核对机制，另选一个固定的正交变换做可手算的对照，不复现搜索、GPTQ 或模型评测。

令 H 为 32 阶 Walsh–Hadamard 矩阵，按下面的递推构造。由分块乘法归纳可得正交性。对 x 和 w 同时乘同一个归一化矩阵，精确点积不变。

$$
H_1=[1],\quad H_{2n}=\begin{bmatrix}H_n&H_n\\H_n&-H_n\end{bmatrix},
\qquad R=H_{32}/\sqrt{32},\quad R^\top R=I.
$$

`rotate` 用五轮蝶形加减实现，每一轮配对的下标间距依次为 1、2、4、8、16，最后统一除以 32 的平方根。默认输入变换后，x 的首项为 23/√32，其余各项为 7/√32，w 只在首项有值 √32。两组尺度均为 1，首项量化为 4 和 6，点积变成 24，误差降到 1。

```bash
python3 labs/microscale.py --spike 4 --background 0 --probe first
```

**换一个能精确表示的输入。** 原始 x 只有首项为 4，w 只有首项为 1，原始点积为 4，量化无误差。变换后 x 的峰值降至 4/√32 ≈ 0.707，各项恢复为 0.75。w 的每项恢复为 0.1875。两个向量上的舍入误差方向一致，得到 `32 × 0.75 × 0.1875 = 4.5`。即使旋转保持了高精度点积，也要比较量化后的点积。

## [工程反例 / 排障深水区] 5. 在 torchao 核对四个接口

1. 从 CS336 [第 10 讲的量化示例](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_10.py#L449-L459)出发，把均匀整数格点换成 E2M1。进入 torchao [`to_mx` 的形状断言](https://github.com/pytorch/ao/blob/3e2683f61744f8de603b58414ce5ef837eb593d9/torchao/prototype/mx_formats/mx_tensor.py#L227-L263)，这个入口要求最后一维整除块长且连续。33 项例子需要调用者显式补齐。
2. 在[尺度实现](https://github.com/pytorch/ao/blob/3e2683f61744f8de603b58414ce5ef837eb593d9/torchao/prototype/mx_formats/mx_tensor.py#L292-L346)分清 `FLOOR`、`CEIL` 和 [`RCEIL`](https://github.com/pytorch/ao/blob/3e2683f61744f8de603b58414ce5ef837eb593d9/torchao/prototype/mx_formats/mx_tensor.py#L162-L224)。普通 `CEIL` 先对峰值的对数向上取整再减 2。峰值为 5 时，`CEIL` 选 2，`RCEIL` 选 1。
3. 查[半字节顺序](https://github.com/pytorch/ao/blob/3e2683f61744f8de603b58414ce5ef837eb593d9/torchao/prototype/mx_formats/kernels.py#L139-L162)。若误把 `0xc2` 的高四位当成首项，向量 (1, −2) 就会变成 (−2, 1)。只用全 1 权重做点积会漏掉这个错误，改用 `--probe first` 的思路才能定位。
4. 查[乘法分派](https://github.com/pytorch/ao/blob/3e2683f61744f8de603b58414ce5ef837eb593d9/torchao/prototype/mx_formats/mx_tensor.py#L755-L807)。`AUTO` 分支检查布局，再把两份尺度和 `BlockWise1x32` 传给 `scaled_mm`。`EMULATED` 分支先反量化再做矩阵乘。验证数据格式与验证设备执行路径要分开进行。

**最后做一次多组验算。** 令 a 和 b 是按组解开后的元素格点值。每个 K 维分块都要先乘自己的尺度积，再合并部分和。

$$
\widehat{y}=\sum_g s^x_g s^w_g\sum_{i=1}^{32}a_{g,i}b_{g,i}.
$$

让第一组 x、w 都填 1，第二组分别填 4 和 2。四组的元素格点值都为 4，尺度依次为 0.25、0.25、1、0.5。正确结果是 `32 × (1 + 8) = 288`。等到最后才统一乘第一组的尺度积，只得到 64。[自动化测试](../tests/test_microscale.py)还覆盖全部 16 个码、舍入中点相邻的浮点数、全零组、非法尺度及旋转前后的点积。实验没有模拟设备上的乘加精度、重排开销或执行速度。
