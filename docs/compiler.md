# AI 编译选修｜为什么换了 batch，服务突然变慢

> **30 秒直觉卡**　把常走的路线画成地图，路口一变，有时只需绕路，有时得重画。
>
> **核心问题**　怎样区分图被切开和已有图不再适用？
>
> **先修清单**　□ Python 控制流　□ 张量形状

一个推理服务用 batch=4 预热完毕，第一次收到 batch=8 时卡了一下。另一份代码输入尺寸始终相同，却每次都要回 Python 判断一次条件。这两种现象对应不同的优化方向。本节用 PyTorch 的图捕获报告、后端调用记录和梯度对照把它们分开。预计 60 分钟，CPU 即可完成。

## [核心直觉] 1. 从 Python 一路跟到 GPU

```mermaid
flowchart TD
    A["Python 调用"] --> B{"已有结果满足守卫条件吗？"}
    B -->|是| C["执行缓存版本"]
    B -->|否| D["Dynamo 捕获 FX 图和守卫"]
    D --> E["AOTAutograd 处理前向和必要的反向"]
    E --> F["Inductor 降低到内部表示、调度与融合"]
    F --> G["生成 Triton 或 C++，也可调用已有库"]
    G --> C
```

这是使用默认 Inductor 后端时的简化流程。守卫全部失配时，系统也可能因达到重编译限制而回退。训练时反向编译可能延迟到第一次求梯度。

1. **TorchDynamo** 在 Python 帧执行时分析字节码，把能捕获的张量操作记录为 FX 图。图中有输入、乘法、加法、方法调用和返回值。同时记下图成立的条件，称为 guard，例如张量的 dtype、设备、尺寸、步幅以及部分 Python 常量。调用 `torch.compile` 得到的包装函数通常到第一次执行时才开始编译。
2. **AOTAutograd** 把适合转换的原地更新表示为函数式操作，并在需要梯度时捕获前向与反向的计算关系。分图时要决定哪些中间量留到反向，哪些可以重新计算。只做推理时无需生成训练用的反向图。
3. **TorchInductor** 进一步处理算子、数据布局、循环和依赖关系。比如 `(2*x+1).relu()` 的三个逐元素操作可以合并进同一个循环。若每步都单独读写 FP32 大数组，每元素逻辑流量约 24 字节。若完全融合，只读一次写一次，理想值为 8 字节。缓存和调度会改变实测结果。
4. **代码生成** 可以在 GPU 上选用 Triton，把一个程序实例负责的元素范围映射到并行执行单元，也可能调用 cuBLAS 等已有库。CPU 常见路径包括生成 C++。一个 FX 图可产生多个内核，能完整捕获图并不保证内核数为一。

## [数学推导 / 源码机制] 2. 实验，定位两种停顿

准备有 PyTorch 2.8.0 的 Python 环境，CPU 版即可。把下列代码保存为 `compiler_lab.py`，运行 `python3 compiler_lab.py`。需要查看触发位置和原因时，在启动进程前设置日志开关。

```bash
TORCH_LOGS="graph_breaks,recompiles,dynamic" python3 compiler_lab.py
```

```python
import torch
from torch._dynamo import explain

def f(x):
    return (2 * x + 1).relu()

def branch(x):
    y = f(x)
    if y.sum() > 0:
        return y * 3
    return y - 1

x = torch.ones(4, 8)
report = explain(branch)(x)
print("graphs, breaks:", report.graph_count, report.graph_break_count)
for reason in report.break_reasons:
    print(reason.reason)

for dynamic in (False, True):
    torch._dynamo.reset()
    graphs = []
    def count(gm, inputs):
        graphs.append(gm)
        return gm.forward
    fast = torch.compile(f, backend=count, dynamic=dynamic, fullgraph=True)
    for n in (4, 4, 8, 16, 4):
        x = torch.linspace(-2, 2, n * 8).reshape(n, 8)
        torch.testing.assert_close(fast(x), f(x))
        print(dynamic, n, len(graphs))
    print(graphs[0].code)

def fixed(x):
    y = f(x)
    return torch.where(y.sum() > 0, y * 3, y - 1)

compiled = torch.compile(fixed, fullgraph=True, backend="aot_eager")
for value in (1., -1.):
    x = torch.full((4, 8), value, requires_grad=True)
    a, b = branch(x), compiled(x)
    torch.testing.assert_close(a, b)
    ga, = torch.autograd.grad(a.sum(), x)
    gb, = torch.autograd.grad(b.sum(), x)
    torch.testing.assert_close(ga, gb)
    print(value, b[0, 0].item(), gb[0, 0].item())
```

### [数学推导 / 源码机制] 第一段，固定尺寸也会断图

在 PyTorch 2.8.0+cpu 上运行得到 2 张图、1 次断图，原因为 `generic_jump TensorVariable()`。判断条件 `y.sum() > 0` 依赖运行时数据。Python 必须知道它的真假才能决定执行哪一段。Dynamo 可以先执行已捕获的部分，再回到 Python 选择后续路径。若在 GPU 上取回条件值，可能增加主机与设备间同步。

用 `fullgraph=True` 可以要求一次调用捕获为一张图，遇到无法捕获的操作时直接暴露错误。这个开关便于定位问题，并不能阻止下一次调用因尺寸变化而编译新版本。

### [数学推导 / 源码机制] 第二段，看守卫何时失效

`count` 是自定义后端。每当 Dynamo 交给它一张图，它记录图并返回 `gm.forward` 执行。两组实验之间重置 Dynamo 缓存，用相同输入顺序对照。这里记录的是后端调用次数，不能拿它当 GPU 性能数据。

| 输入行数 | 4 | 4 | 8 | 16 | 4 |
|---|---:|---:|---:|---:|---:|
| 静态尺寸，累计调用 | 1 | 1 | 2 | 3 | 3 |
| 动态尺寸，累计调用 | 1 | 1 | 1 | 1 | 1 |

读第一次打印的 `forward`，找到乘法、加法、ReLU 三个操作。再看动态版本的签名，出现了代表符号整数的 `SymInt`。允许一组尺寸用同一个表达式计算，便能复用图。最后一次静态输入回到 4，第一版仍可复用。

默认 `dynamic=None` 会尝试在观察到尺寸变化后自动泛化。显式打开动态形状也有边界，例如 0 或 1 维度值的特殊处理、依赖尺寸的 Python 分支、布局改变都可能引入新条件。动态代码还可能失去固定尺寸下的优化机会。

### [数学推导 / 源码机制] 第三段，修复后检查正反向

`fixed` 用张量选择替换 Python 分支，`aot_eager` 让我们单独检查 AOTAutograd 路径。输入全为 1 时，单元素输出为 9，求和后对相应输入的梯度为 6。输入全为 −1 时得到 −1 和 0。两条路径的输出与梯度对照均通过。

这里两边都是便宜且始终合法的表达式。`torch.where` 的两个候选张量都会计算，若未选择的一侧涉及除零、昂贵计算或副作用，应重新设计计算或评估受约束的 `torch.cond`。不能机械地替换所有分支。

### [工程反例 / 排障深水区] 反例，前向完全相同，为什么只有反向出现 NaN

给 `fixed` 换一个有实际约束的任务。张量中只有标为有效的元素需要取倒数，其余是填充，按接口约定直接输出 0。掩码由调用者给出且保持固定。令 `x=[2,0,−4]`，有效位为第一、三项，损失是输出之和。中间的填充值不管怎么改都不该影响损失，因此正确输出为 `[0.5,0,−0.25]`，梯度为 `[−0.25,0,−0.0625]`。

先试最直接的写法，先算所有倒数，再用 `where` 选出有效项。前向确实能把中间的无穷大盖住。反向时，`where` 给倒数分支传回的梯度为 `[1,0,1]`。倒数算子的局部导数为 `−(1/x)²`。把两者逐项相乘，中间位置出现 `0 × (−∞)`，在浮点运算中结果为 NaN。即使这个输入只占一个填充位，后续一次求和也可能把错误传播给整组共享参数。

把下面的代码接到第 2 节实验末尾。保留原有的全图捕获要求，额外比较原生调用、只捕获 FX 图、再加上 AOTAutograd 三条路径。固定输入形状，把无效位置依次改成 0、极小非零值和 1。先写下你预计哪几次会失败。

```python
import torch

def unsafe(x, valid):
    return torch.where(valid, x.reciprocal(), torch.zeros_like(x))

def safe(x, valid):
    divisor = torch.where(valid, x, torch.ones_like(x))
    return torch.where(valid, divisor.reciprocal(), torch.zeros_like(x))

valid = torch.tensor([True, False, True])
for fn in (unsafe, safe):
    for backend in (None, "eager", "aot_eager"):
        call = fn if backend is None else torch.compile(fn, backend=backend, fullgraph=True)
        for pad in (0., 1e-30, 1.):
            x = torch.tensor([2., pad, -4.], requires_grad=True)
            y = call(x, valid)
            g, = torch.autograd.grad(y.sum(), x)
            print(fn.__name__, backend, pad, y.tolist(), g.tolist())
            torch.testing.assert_close(y, torch.tensor([.5, 0., -.25]))
            if fn is safe:
                torch.testing.assert_close(g, torch.tensor([-.25, 0., -.0625]))
```

下面是本课在 PyTorch 2.8.0+cpu 默认 FP32 下的实测结果。三条路径的输出与手算完全一致，梯度的差异集中在中间项。`backend=None` 这一行在代码里直接调用原函数，没有传给 `torch.compile`。

| 无效位置的填充值 | unsafe 中间梯度，三条路径一致 | safe 中间梯度，三条路径一致 |
|---|---|---|
| 0 | NaN | 0 |
| 1e-30 | NaN | 0 |
| 1 | 0 | 0 |

第二行最值得检查。`1e30` 仍落在 FP32 的范围内，平方得到的 `1e60` 却超出约 `3.4e38` 的上限。仅检查前向中间量是否有限也可能漏检。若换后端后只在这一行出现差异，先核对反向中的乘法顺序和精度，再判断是否存在错误优化。

`safe` 在取倒数**之前**把无效分母换成 1，保证局部导数有限，之后再清零无效结果。替换值只作用于无效位，若有效位本身为零，应由输入契约决定是报错还是另行定义结果。给所有元素统一加一个小量会改变有效位的函数和梯度。

**验收方法**　要求填充值变化时，有效位输出和梯度保持一致，无效位输出和梯度都严格为零。若原生执行已不满足，优先修复算式。只有原生通过、某一编译层开始失败，才有证据把排查范围缩小到那一层。全图捕获成功只说明这段计算能被记录。

若在训练的末尾才调用 `nan_to_num`，中间的 NaN 可能已经进入参数梯度。试着让三个位置共用一个可学习的偏置 b，输入改成 `x+b`。在 b 等于零时，正确的偏置梯度是三项相加得到的 −0.3125。若中间出现 NaN，整个和也会变成 NaN，这时把和替换成零还会丢掉两个有效位置的贡献。

### [工程反例 / 排障深水区] 进阶排错，逐层替换后端

若训练脚本只在编译后出现梯度偏差，先固定输入、初始权重与随机性，缩小到一个训练步。把同一份代码依次放在原生 eager、`backend="eager"`、`backend="aot_eager"`、`backend="inductor"` 下运行。每轮恢复模型、优化器与随机数状态，比较输出、损失和逐层梯度。若前两者一致，从第三个开始偏离，优先排查原地更新、视图别名和反向分图。若只有第四个异常，检查混合精度、融合后归约顺序与生成的内核。首次出现偏差的层级只是缩小范围的线索，还需构造最小复现，排除随机数消耗顺序与正常舍入误差。

## [数学推导 / 源码机制] 3. CUDA Graph 与编译怎么一起用

CUDA Graph 捕获并重放一组 GPU 工作及依赖，主要降低重复提交许多小内核时的 CPU 开销。重放通常要求固定的内存地址、工作结构和形状，可把新输入拷入稳定缓冲区。它与 Dynamo 捕获 Python 操作处在不同层次。一张符号形状 FX 图即使能复用，也可能需要为多种实际尺寸分别维护 CUDA Graph。

**诊断题**：一个服务有 90% 的请求落在 4、8、16 三种 batch，余下长度分散。如何验证优化方案？

- 先回放同一份到达序列，分开记录首次延迟、稳定期 P99、吞吐、编译次数和峰值显存。按形状关联日志，确认长尾是否跟首次编译重合。
- 对比静态分桶并预热、动态编译两组。若采用填充，保持掩码和输出裁剪正确，计入多算的 token 和等待凑批的时间。
- 若没有重编译，时间线上却有大量短 kernel 和 CPU 提交空隙，再给热门桶评估 CUDA Graph。记录捕获开销、额外常驻显存和重放收益。若系统已受 HBM 带宽限制，减少提交次数未必有效。

## [数学推导 / 源码机制] 4. 源码阅读顺序

以下链接按 PyTorch v2.8.0 核对过路径和符号。先看 [Dynamo 的 explain](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_dynamo/eval_frame.py#L1146) 如何收集图与断图原因，再从 [compile_fx](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_inductor/compile_fx.py#L1977) 搜索 `aot_autograd` 和前后向编译器。跟进 [aot_module_simplified](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_functorch/aot_autograd.py#L1094)，最后看 [TritonKernel](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_inductor/codegen/triton.py#L1620) 如何组织生成的代码。内部 API 和日志文案可能随版本改变。

**验收**：交一张调用计数表，解释为什么断图次数和重编译次数不能相加当作内核数。上面的 CPU 实验已验证 Dynamo 和 AOTAutograd 路径。默认 Inductor 生成代码、Triton 和 CUDA Graph 的速度需另做目标硬件测量。
