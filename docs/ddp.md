# 第 2 周选修｜用两个真实进程复现梯度偏差

> **30 秒直觉卡**　两位记账员各抄一半账单，交换汇总后应该得出相同余额。
>
> **核心问题**　两进程同步后的梯度能否复现单进程更新？
>
> **先修清单**　□ 反向传播　□ 张量求和

在 [本周讲义](02.md) 里，我们用环形通信模拟器解释了两种平均数。这里用 [ddp.py](../labs/ddp.py) 启动两个独立的 CPU 进程。每个进程同时持有一个由 PyTorch DDP 管理的模型和一个独立的单进程参照模型，分别对比梯度与更新后的权重。预计用时 35 分钟。重点是分布式数值正确性，结果不能用于估计 GPU 通信性能。

## [核心直觉] 1. 建立隔离环境

已在 Linux x86-64、Python 3.12.14、PyTorch 2.8.0+cpu、NumPy 2.3.5 上验证。以下命令在仓库根目录执行。CPU 版 torch 的轮子约 184 MB，另有依赖和解压空间。只做基础实验可跳过本节。

```bash
VENV=$(mktemp -d /tmp/aiinfra-ddp-XXXXXX)
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip --no-cache-dir install --only-binary=:all: \
  'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/python" -m pip --no-cache-dir install --only-binary=:all: 'numpy==2.3.5'
"$VENV/bin/python" -m pip --no-cache-dir check
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 "$VENV/bin/torchrun" \
  --standalone --nproc-per-node=2 labs/ddp.py
```

同一终端内重复实验只需最后一条命令。若换终端，将 VENV 重新指向创建的目录。torchrun 会创建本机进程组，`lo` 指定 Linux 回环网卡，适用于这个单机实验。直接执行 `python3 labs/ddp.py` 缺少 torchrun 的进程环境。若启动卡住，先检查是否允许本机进程间套接字通信，再找两个 rank 中首个报错。只出现启动日志不能算通过。

## [核心直觉] 2. 先预测，再对照实测

模型是无偏置线性层，初始 w=0。每个有效 token 的损失是 (wx+1)²/2，梯度为 (wx+1)x，初始时恰好等于 x。rank 0 的每个输入为 1，rank 1 的每个输入为 2。用不同的有效 token 数模拟去掉 padding 和掩码后的两个批次。每行测试前都把参数重置，学习率为 0.1。

下面是实测记录，省略了 Gloo 连接信息。每一行的 counts 按 rank 顺序列出 token 数。naive 是各 rank 的局部均值再平均，局部为空时贡献零。fixed 是校正后的梯度，reference 是单模型拼接样本后的梯度，new_weight 是经校正的一步 SGD 结果。

```text
torch 2.8.0+cpu | Gloo | two CPU processes
counts   naive      fixed      reference  new_weight
(1, 2)   1.500000   1.666667   1.666667   -0.166667
(2, 2)   1.500000   1.500000   1.500000   -0.150000
(3, 0)   0.500000   1.000000   1.000000   -0.100000
(0, 0)   skip on both ranks (no valid tokens)
PASS: gradient and SGD update agree on both ranks
```

第一行单进程参考值为 (1+2+2)/3，朴素 DDP 得到 (1+2)/2。第二行恰好通过，说明只测等长样本会漏掉这个问题。第三行揭示局部为空时，即使避开了除零，默认副本平均仍可能稀释有效梯度。最后一行检查所有进程能否共同决定跳过更新。

## [数学推导 / 源码机制] 3. 从源码定位四个关键点

1. 找到 `run_case` 的 `dist.all_reduce(total)`。先对有效计数求和，每个 rank 都看到同一 N。只有全局 N=0 时才一起提前返回。真实语言模型应按目标位置统计有效标签数，特别注意 causal shift 和 ignore_index。
2. 跟踪 `ref` 与 `ddp` 两条路径。参照路径把合成数据沿第 0 维拼接，直接在所有有效 token 上求均值。分布式路径先重现偏差，再调用 `zero_grad` 清掉旧梯度。这里所有进程都能构造参照输入，生产训练无需为此收集完整数据。
3. 看 `tensor_split(2)` 与 `no_sync`。两卡都执行两个微批，首个微批的前向和反向都放入上下文，第二个触发同步。空微批仍通过模型计算与图相连的零和损失，保持反向顺序一致。所有微批累计的是总和。
4. 在 `weight.grad.mul_(world / n)` 设置断点前，默认 DDP 已把各 rank 的梯度和除以进程数 D。再乘 D/N 得到全局均值。脚本使用 float64，在两卡上都用绝对误差 10⁻¹² 对比梯度和 SGD 更新后的参数，最后过 barrier 才打印 PASS。若改为自定义通信钩子、加权样本或混合精度，需要重新确定分母、归约语义与误差容限。

### [数学推导 / 源码机制] 3.1 当一个损失按 token 平均、另一个只应加一次

一个容易引入的回归是把原来单独训练语言模型的脚本改成多目标训练。原来的 `world / n` 很有效，于是你把新损失直接加到原损失上，继续用这行代码缩放全部梯度。为什么全局批量一变，模型表现就变了？

先明确目标。假设要让模型拟合所有有效 token，另外希望参数 w 靠近一个历史参考值 −1。本节手算一个刻意简化的目标，`L = 所有 token 的损失之和 / N + R(w)`，其中 `R(w)=0.3(w+1)²`。这个惩罚项每次参数更新只出现一次。它是显式加入目标的可导项，与 AdamW 在优化器内执行的解耦权重衰减不同。

沿用第一组 (1, 2)，初始 w=0。两卡的数据梯度和分别为 1 和 4，惩罚项梯度为 0.6。正确的全局梯度是 `5/3 + 0.6 = 2.266667`。先用下面三种写法预测结果。

|每个 rank 在一个累积窗口里做什么|DDP 平均之后再乘 2/3|结果|
|---|---|---:|
|在最后一个微批加一次 R|两卡都贡献了一份 R，合计 (5+1.2)/3|2.066667|
|每个微批都加 R，包括空微批|每卡两份 R，合计 (5+2.4)/3|2.466667|
|只在最后一个微批加 1.5R|两卡合计补入 3 份 R，得到 (5+1.8)/3|2.266667|

一般地，若每个 rank 加入的惩罚系数之和为 c，默认 DDP 先除以 D，再统一乘 D/N，最后惩罚项的系数就是 `D×c/N`。要它等于 1，取 `c=N/D`。另一种更直接的写法是先知道全局有效数，把每个局部数据损失和乘 D/N，最后一个微批再加一次原始 R。此时同步结束就能使用梯度，不再对全部梯度二次缩放。

用基础实验中的模型做一个独立检查。在仓库根目录运行，下面用一个进程显式模拟两个局部求导结果的平均，逐项隔离损失定义的影响。上面的真实 Gloo 实验负责验证进程间同步。

```bash
"$VENV/bin/python" -B - <<'PY'
import torch
from labs.ddp import linear, losses

def local(x, copies):
    model = linear()
    inputs = torch.tensor(x, dtype=torch.float64).reshape(-1, 1)
    penalty = 0.3 * (model.weight + 1).square().sum()
    (losses(model, inputs).sum() + copies * penalty).backward()
    return model.weight.grad.item()

reference = local([1, 2, 2], 3) / 3
for c in (1, 2, 1.5):
    corrected = (local([1], c) + local([2, 2], c)) / 3
    print(c, round(corrected, 6), round(corrected - reference, 6))
    assert (abs(corrected - reference) < 1e-12) == (c == 1.5)
PY
```

**换一个会掩盖错误的测试。** 若两卡合计刚好有两个 token，最后一个微批加一次 R 的错误实现恰好通过，因为 N=D。验收时应固定同一批样本和初始权重，分别改变数据分卡方式、空微批位置和累积次数。再增减有效 token 数，单独测惩罚项相对纯数据梯度的增量，它必须一直是 0.6。若新目标按序列取平均，应单独统计全局序列数。遇到序列与 token 混合的目标，先写每一项的分子、分母和重复次数，才能决定在哪里做归约。

再用序列长度检验直觉。第一条序列只有一个有效位置，梯度为 1，第二条有九个有效位置，梯度都为 2。以序列为单位时先在各自内部平均，再取两条的均值，结果为 1.5。以 token 为单位时结果为 1.9。把第二条切成三个相同长度的独立训练片段，原始 token 一个未变，片段等权平均却变成 1.75。若任务规定原始序列等权，切片后必须保留原始序列标识和长度，才能还原贡献。

## [工程反例 / 排障深水区] 4. 练习与验收

在练习副本中加入 `(4, 1)` 和 `(0, 3)`。先写出预测，再运行并检查 PASS。第一组应从 1.5 校正到 1.2，第二组应从 1.0 校正到 2.0。再临时把校正因子改成 1/N，观察第一行梯度为何只有参照值的一半。保留失败断言，恢复 D/N 后再跑一次。

面试追问“换成实际 Transformer，为什么即使改了分母也不能逐位相等？”可以先排查 dropout、不同样本的掩码与位置、跨样本统计和浮点归约顺序。先固定同一批有效 token，关闭随机性，用高精度小模型比对梯度，再逐项恢复混合精度、通信钩子和并行度。

**源码入口**　[PyTorch 2.8.0 的 no_sync](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/parallel/distributed.py#L1424-L1450) 与 [Reducer 的梯度缩放](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/csrc/distributed/c10d/reducer.cpp#L355-L425) 可与实验并读。实验验证了 Gloo 的默认 DDP 路径，未运行 NCCL、多机网络或 GPU 混合精度。
