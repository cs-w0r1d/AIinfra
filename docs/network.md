# 第 2 周进阶｜一次梯度同步经过哪些链路

> **30 秒直觉卡**　两车都能单独跑满一条路，一起出发却在同一个收费口排队。
>
> **核心问题**　一次集合通信是被端点、共享链路还是到达时间拖慢？
>
> **先修清单**　□ 环形归约　□ 吞吐与延迟

**故障现场**　两台服务器各两张卡。机内归约很快，跨机后第一台的 rank 0 在 NCCL 里等了 40 毫秒。换更快的网卡能省下多少时间？先查第二台什么时候提交了同一轮归约。若它晚到 35 毫秒，即使把传输时间压到零，前 35 毫秒仍在。

从 [第 2 周](02.md) 的环形模型出发，沿着物理路径走一遍。第 3 节只用 Python 标准库，第 4 节需要真实通信环境，第 5 节可以用两个 CPU 进程预演。读完应能为“网慢”提出至少两个可以排除的解释。

## [核心直觉] 1. 在拓扑图上找到同一组 rank

把系统画成两层。机内连线回答 GPU 怎样访问另一张卡和网卡。跨机连线回答流量会挤在哪个出口。下图只画两台机器和两条网络平面，省略 PCIe 交换机、CPU、上层交换机与冗余链路。

```mermaid
flowchart LR
  A["主机 A · GPU 0"] --- L["A 的 NVSwitch"] --- B["主机 A · GPU 1"]
  A --- H0["A 网卡 0"] --- R0["Rail 0 叶交换机"] --- J0["B 网卡 0"] --- C["主机 B · GPU 0"]
  B --- H1["A 网卡 1"] --- R1["Rail 1 叶交换机"] --- J1["B 网卡 1"] --- D["主机 B · GPU 1"]
  C --- M["B 的 NVSwitch"] --- D
```

**机内。** NVLink 是 GPU 间的高速互连，NVSwitch 能把多条 NVLink 接入交换网络。同样是两张卡，有的直连，有的经交换芯片，有的只能走 PCIe。PCIe 对等访问还受根端口、设备能力与虚拟化配置影响。标称的多链路双向总带宽不能直接代入单卡、单向、应用有效载荷的公式。

**跨机。** Fat-Tree（胖树）通过多条上行路径汇聚叶交换机的流量。假设一台叶交换机下接 8 个 400 Gb/s 端口，上接 4 个同速端口。若 8 个发送者同时向其他叶均匀发送，单向下行总需求为 3.2 Tb/s，上行最多 1.6 Tb/s，超售比为 2∶1。即使分流完美，平均每个发送者也最多分到 200 Gb/s。若目的地全在本叶，这条上限就不适用。等价多路径根据流做散列，同速上行也可能一条忙而另一条闲。

**Rail-Optimized 布线。** 把各主机同一位置的网卡接入同一组叶交换机或独立网络平面。图中 A0 到 B0 可留在 Rail 0，A1 到 B1 同时使用 Rail 1。机内先做部分归约，再把不同分块交给各自近端网卡，可能减少跨叶流量。每个平面内部仍可以是胖树。若两张卡都经 A 网卡 0 发送，或者专家并行的目的地集中在一张网卡，布线本身保证不了均衡。用实际 GPU 总线地址、网卡和交换机端口连线核对映射，容器内的卡号可能已重排。

## [数学推导 / 源码机制] 2. 把“走了 RDMA”拆成三个可检验的判断

**第一，使用哪套网络？** 远程直接内存访问（RDMA）允许网卡在已注册的内存区之间搬运数据。应用通常通过 verbs 接口创建队列对、投递工作请求、查询完成通知。对比常见的可靠连接传输，先把链路和地址分清。

|现场问题|InfiniBand（IB）|RoCEv2|
|---|---|---|
|包经过哪里|原生 IB 链路与交换机，子网管理器负责配置路由等|以太网上承载 UDP/IP，目的端口 4791，可跨三层路由|
|先看哪些配置|端口 ACTIVE、协商速率、LID、分区和路径|网卡与 IP 对应关系、RoCEv2 GID、全路径 MTU、优先级映射|
|拥塞时观测什么|按虚拟通道的链路信用流控，结合发送等待、错误、拥塞标记观察|队列占用、ECN 标记、CNP、按优先级的暂停时间、丢包与重传|

RoCEv2 的 UDP 封装不意味着上层可靠连接没有序号、确认或重传。两种网络都可能通过 NCCL 内置的 `NET/IB` 传输实现工作。看见这个名字后还要读网卡端口的 `link_layer` 和实际所选 GID，不能据此宣布用了原生 IB。

**第二，网卡直接访问的是哪块内存？** 没有 GPUDirect RDMA（GDR）时，数据可能先从显存复制到主机缓冲，网卡再读主存，接收端也可能中转。启用 GDR 后，网卡可对已注册的 GPU 内存发起 DMA，CPU 仍负责部分控制工作。需匹配 GPU、网卡、驱动、PCIe 路径及内存注册支持，常见机制包括 DMA-BUF 和 `nvidia-peermem`。没有看到后者也可能使用前者。分别检查读写方向，某些路径可能经同机另一张 GPU 转发。

在 NCCL v2.27.3-1 的 [ncclTopoCheckGdr](https://github.com/NVIDIA/nccl/blob/v2.27.3-1/src/graph/paths.cc#L388-L454) 中，先判断两端能力，再看读方向和拓扑距离。对照 [网卡能力探测](https://github.com/NVIDIA/nccl/blob/v2.27.3-1/src/transport/net_ib.cc#L814-L851) 和第 4 节的日志。支持注册、选用了 GDR、端到端性能提高是三个独立结论。

**第三，谁在让发送者减速？** 多张网卡同时打向一个出口，短时间的输入超过排出能力，队列就长起来。以常见 RoCEv2 部署为例，显式拥塞通知（ECN）让交换机对拥塞包做标记，接收端返回拥塞通知包 CNP，发送端按 DCQCN 等速率控制算法降速再逐渐恢复。基于优先级的流量控制（PFC）逐跳暂停上游的特定优先级流量，常用来应对速率反馈尚未生效时的突发。

一条 400 Gb/s 的输入在 4 微秒内就能送来约 200 kB。若出口此时完全堵住，暂停帧发出到对端停发之间仍要为在途字节留空间。真实余量还要看并发端口、跳数、缓冲共享和帧长，这个算例不能直接当阈值。若频繁依赖 PFC，碰巧同优先级的无关流量也会被挡住，暂停甚至会沿路径传播。反过来，ECN 标记增加也可能说明反馈正在奏效。对齐同一时间窗内的队列、暂停时长、重传与业务尾延迟，再与网络管理员核查端到端优先级映射。不要把开关 PFC 当成通用调优步骤。

## [数学推导 / 源码机制] 3. 把 nccl-tests 的一行输出算回来

假设每个 rank 有 S 字节，D 个 rank 做环形 AllReduce。先做 D−1 轮 ReduceScatter，每轮每卡发送一块，再做 D−1 轮 AllGather。记每轮启动开销为 α，B 为单向有效字节率。假设收发可同时进行、各链路同速、没有其他流量竞争。

$$
T_{\mathrm{ring}} \approx 2(D-1)\left(\alpha+\frac{S}{D B}\right)
$$

测试工具把表中 size 除以耗时得到 `algbw`。按每卡理论发送量折算得到 `busbw`。令 S 用字节计，t 用秒计，以下带宽单位都是十进制 GB/s。

$$
B_{\mathrm{alg}} = \frac{S}{10^9 t},\qquad
B_{\mathrm{bus}} = B_{\mathrm{alg}}\,\frac{D-1}{D}\,k
$$

AllReduce 取 k 为 2。单独做 AllGather 或 ReduceScatter 取 1，S 分别用完整输出或完整输入的大小。如果把 AllGather 的本地发送分片当成完整 size，会低估 D 倍。这里的换算是 [nccl-tests v2.16.7 的约定](https://github.com/NVIDIA/nccl-tests/blob/v2.16.7/doc/PERFORMANCE.md)。即使实际走树、机内外分层或交换机内归约，工具也会按约定报数，无法直接读出某根网线的吞吐。

**手算题**　假设 8 卡归约 128 MiB 用时 8192 微秒。先算字节数 134217728，再除以 0.008192 秒，得 16.384 GB/s。乘以 1.75 得 28.672 GB/s。把同一组输入改成 AllGather，折算值减半。这是教学输入。使用[换算脚本](../labs/io_pipeline.py)核对，或替换为自己表中同一行、同一列组的值。

```bash
python3 labs/io_pipeline.py nccl --ranks 8 --bytes 134217728 --us 8192
python3 labs/io_pipeline.py nccl --op all_gather --ranks 8 --bytes 134217728 --us 8192
```

400 Gb/s 端口原始单向速率折合 50 GB/s。仅当分子同样是一张网卡在相同方向和时间窗内传过的字节，才适合估算端口利用率。多卡平均的 busbw 除以 50，通常没有这个含义。

## [工程反例 / 排障深水区] 4. 真机实验，先隔离链路再改变一个选项

在获分配的 Linux 机器上运行，先保存每台的拓扑、驱动、CUDA、NCCL 和网卡固件版本。下列命令需要 NVIDIA 工具，跨机还需要 rdma-core 等工具。没有 RDMA 设备的单机只做前两行和单机测试。

```bash
nvidia-smi
nvidia-smi topo -m
ibv_devinfo
rdma link show
ip -br address
```

拓扑表的 `NV#` 表示经若干条绑定的 NVLink，`PIX`、`PXB`、`PHB`、`SYS` 依次提示不同的 PCIe 交换、主桥或跨 NUMA 路径。按表底的图例读。选同一机型的一对近卡和一对远卡，各测一次。若卡已由调度器隔离，使用它给出的可见设备。不要盲目覆盖设备列表。

在单独工作目录按 [NVIDIA 的编译说明](https://github.com/NVIDIA/nccl-tests/blob/v2.16.7/README.md) 构建。示例假设系统安装 CUDA Toolkit、NCCL 开发头和动态库，有两张可见卡。路径与默认值不同时，给 make 传实际的 `CUDA_HOME` 和 `NCCL_HOME`。仅有 PyTorch 轮子可能缺少编译环境。

```bash
git clone --depth 1 --branch v2.16.7 https://github.com/NVIDIA/nccl-tests.git
cd nccl-tests
make -j4
set -eo pipefail
for op in all_reduce all_gather reduce_scatter; do
  ./build/${op}_perf -b 8K -e 128M -f 2 -g 2 -w 5 -n 20 -c 1 | tee "${op}.log"
done
```

先查进程退出码和两组 `#wrong` 均为 0，再选 out-of-place 或 in-place 其中一组。核对 [v2.16.7 计时输出](https://github.com/NVIDIA/nccl-tests/blob/v2.16.7/src/common.cu#L572-L585) 的微秒单位。小消息看绝对时间，大消息找平台段，保存多次独立运行的原始行。不要把跨大小的平均值当作训练桶的带宽，20 次迭代的均值也给不出 p99。

跨机示例用 Open MPI，两台各一张卡，已分配两个节点且每台都能访问同一绝对路径的二进制和动态库。先设好 MPI 安装前缀 `MPI_HOME`，使用 MPI 版独立文件名，避免误用单机程序。若调度器没有提供节点清单，给 mpirun 追加实际的 `--hostfile`。以下为 Bash 命令。

```bash
make -j4 MPI=1 MPI_HOME="${MPI_HOME:?set MPI_HOME}" NAME_SUFFIX=_mpi
probe=(mpirun -np 2 --map-by ppr:1:node)
bench=("$PWD/build/all_reduce_perf_mpi" -b 8K -e 128M -f 2 -g 1 -w 5 -n 20 -c 1)
"${probe[@]}" -x NCCL_DEBUG=INFO -x NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH \
  "${bench[@]}" 2>&1 | tee cross-path.log
"${probe[@]}" "${bench[@]}" 2>&1 | tee cross-default.log
"${probe[@]}" -x NCCL_NET_GDR_LEVEL=LOC "${bench[@]}" 2>&1 | tee cross-no-gdr.log
"${probe[@]}" -x NCCL_IB_DISABLE=1 "${bench[@]}" 2>&1 | tee cross-no-ib.log
```

后三条分别使用默认选择、限制 GDR、停用内置 IB 传输。调试日志会引入开销，关键对照应另跑一遍 INFO 核查所选路径，计时时统一关掉。外部网络插件可能改变行为。只有日志证实变成 `NET/Socket`，才把最后一条归为套接字组。对照仅对单次启动生效。检查两进程是否实际分布在两台机器上，单机双卡无法验证跨机 GDR。

|先观察|下一项对照|怎样收窄结论|
|---|---|---|
|初始化就超时|核对节点互通、接口、容器可见设备、进程数和首条错误|引导时用 Socket 很常见，以实际数据通道的日志为准|
|单机也慢|同型号近卡与远卡对测，核对 P2P、共享内存及 NUMA|若只慢在指定卡对，先查机内路径|
|跨机走错口|按实测名称分别试 `NCCL_SOCKET_IFNAME` 和 `NCCL_IB_HCA`|前者筛 IP 接口，后者筛 RDMA 适配器，须确认两台命名|
|单流正常，多卡才慢|每台两进程重复测试，比较默认和 `NCCL_CROSS_NIC=0`，对齐每个端口字节增量|若某出口独忙，查 Rail 映射与路由，再查 ECN 和暂停时间|
|基准正常，训练卡住|核对各 rank 相同序号的 collective、形状、组和输入就绪时间|集体调用顺序不同会挂起，某卡取数迟到会让其他卡看似通信慢|

多卡时把 `probe` 改为 `(mpirun -np 4 --map-by ppr:2:node)`，仍用 `-g 1`。确认每台进程各绑不同 GPU。如果节点内 rank 连续，导出 `NCCL_TESTS_SPLIT="MOD 2"` 并给 mpirun 加 `-x NCCL_TESTS_SPLIT`，可以让两对同位置 GPU 分组并发测试，报数按组解释。参数语义见 [NCCL 环境变量表](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)、[GID 选择逻辑](https://github.com/NVIDIA/nccl/blob/v2.27.3-1/src/transport/net_ib.cc#L416-L450)。不要把另一套集群的 GID 索引或调试选项写入默认配置。

## [工程反例 / 排障深水区] 5. 回到训练，用真实调用次数检验 FSDP2 分组

[双进程脚本](../gpu_labs/fsdp2_profile.py) 用两个 512 维线性层加 GELU，再接一个 16 维输出层。每个 rank 用 128 条不同的合成样本，参数初始化相同。先分片两个子块，再分片根模块剩下的输出层，最后创建 AdamW。对照 [PyTorch v2.8.0 的 fully_shard](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/fsdp/_fully_shard/_fully_shard.py#L98-L154) 预测次数。

- 默认每步前向收齐三组参数。两个子块用完即释放，反向前再各收齐一次。根保留到反向。共 5 次 AllGather、3 次 ReduceScatter。
- 加 `--keep` 后两个子块也保留完整参数，每步少两次 AllGather。梯度仍按原来的三组归约分片。需要同时存活更多完整参数，显存紧时须另测峰值。

回到课程仓库根目录。无卡可使用 [DDP 实验](ddp.md) 的 PyTorch 2.8.0+cpu 环境。以下两条都启动两个真实进程。输出目录必须是新路径，确保不覆盖既有断点。

```bash
OUT=$(mktemp -d)
export OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo
"$VENV/bin/torchrun" --standalone --nproc-per-node=2 gpu_labs/fsdp2_profile.py --cpu --out "$OUT/normal"
"$VENV/bin/torchrun" --standalone --nproc-per-node=2 gpu_labs/fsdp2_profile.py --cpu --keep --out "$OUT/keep"
python3 gpu_labs/kineto.py render "$OUT/normal/rank0.json" "$OUT/host.svg"
```

**CPU 实测**　Linux x86-64、Python 3.12.14、PyTorch 2.8.0+cpu、Gloo。先预热一次更新，再记录两次。表中计数是每个 rank 在两步内的 `c10d::_allgather_base_` 与 `c10d::_reduce_scatter_base_` CPU 调用，最后一列是恢复后重放下一轮得到的各自局部损失。

|模式|各 rank 的 AllGather|各 rank 的 ReduceScatter|rank 0 / rank 1|
|---|---:|---:|---|
|默认|10|6|0.96294266 / 0.97251827|
|保留参数|6|6|0.96294266 / 0.97251827|

**双卡路线，待真机复核。** 需同机两张可见 NVIDIA GPU，兼容 CUDA 12.8 构建的驱动、NCCL 和可用的 CUPTI。为这条路线单建环境。下面采用 Linux x86-64 和 Python 3.12。若已有对应环境，可直接从创建输出根目录开始。

```bash
python3 -m venv .venv-fsdp
. .venv-fsdp/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.3.5
OUT=$(mktemp -d)
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 gpu_labs/fsdp2_profile.py --out "$OUT/normal"
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 gpu_labs/fsdp2_profile.py --keep --out "$OUT/keep"
python gpu_labs/kineto.py render "$OUT/normal/rank0.json" "$OUT/host.svg"
```

每次要求两条 PASS，GPU 模式还要求 trace 里有 CUDA kernel。用浏览器看 `host.svg`，找 `train_step` 下的 data、forward、backward 和 optimizer。[绘图脚本](../gpu_labs/kineto.py) 只画主机线程的嵌套时间。参考[火焰图读法](reliability.md)，再用本地 Perfetto 分别打开两份 rank JSON，在 GPU 流上找 NCCL 内核，沿关联箭头回到发起它的 CPU 调用。先看反向前少了哪一组收集，再看等它的计算能否提早开始。不同流上重叠的时长不能直接相加。微型模型、采集调用栈和两步窗口适合验证机制，不能由此推断吞吐提升。

**验收**　每个进程各留一份 trace 和原始日志。区分调用次数、GPU 实际执行时间、关键路径上无法隐藏的等待。若首个分叉落在取数或写断点上，转到[数据供给与异步恢复](storage.md)。保存与重放安排在采集窗口之外，下一篇会解释为什么损失相同仍需比更新后的参数。
