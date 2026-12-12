# 第 3 周进阶｜千卡训练超时，先查哪台机器？

> **30 秒直觉卡**　列车晚点时，等得最久的站台未必是最先出故障的地方。
>
> **核心问题**　怎样从最早的异常追到具体设备，并验证整组可恢复？
>
> **先修清单**　□ 进程编号　□ 训练步骤

[第 3 周](03.md)把进程放到了卡上。现在 128 台机器各跑 8 个进程，每进程一张卡。凌晨，rank 0 报集合通信超时。你换掉它，任务依然超时。为什么？

本课用**一份真实 CPU 火焰图**和**一场假设的千卡故障**练两种判断。先用手边的电脑分解一次慢步，再从运维记录决定隔离范围、恢复起点和复测条件。读图和运行解析器只需 Python 3.11+ 标准库。采集新图需要 PyTorch。集群命令供具备对应环境时实操，本课没有采集线上 GPU 遥测。

## [核心直觉] 1. 先读一张真图，找出多花的 5 毫秒

下面两步都在一个 CPU 线程上训练线性层。第 2 步在拿数据时额外请求休眠 4 ms。先猜两次总时长的差值，再看橙条右边的蓝条。

![PyTorch 2.8.0+cpu 实采的 Kineto 火焰时间图，第二步 data 与 backward 均变长](../assets/kineto-cpu.svg)

**横着看时间，竖着看调用。** 这是按时间排列的火焰图（flame chart）。上下两步各自从零开始，横轴比例相同。深蓝色是整个训练步，下一层依次为取数据、前向、反向和更新。第 1 步的 `aten::addmm` 已包含在 `aten::linear` 和 `forward` 里，把这三行相加会重复计时。聚合多次调用栈的 flame graph 可以找热点，不能照此读取先后顺序。

|同一段主线程的墙钟时间|第 1 步（ms）|第 2 步（ms）|变化（ms）|
|---|---:|---:|---:|
|取数据，含人为等待与复制|0.074|4.171|+4.097|
|前向|1.744|1.679|−0.065|
|反向|2.211|3.353|+1.142|
|更新与清梯度|0.139|0.305|+0.166|
|整个训练步|4.208|9.549|+5.341|

输入阶段解释了这次增量的约 77%。四段之差合计 5.340 ms，余下约 0.001 ms 还涉及区间外的开销与舍入。反向中的 `aten::mul` 值得再看，但只看两次无法断言它稳定变慢。把额外等待取消，另一轮实测两步的输入阶段为 0.120 和 0.042 ms，整步仍有 5.484 和 6.114 ms。**橙条下面大段留白**与此次未被 ATen 记录的休眠相符。在别人的 trace 中还可能是 Python 工作、线程被抢占或图中省略的小事件。凭留白无法定位磁盘。

### [工程反例 / 排障深水区] 复采与反证

从仓库根目录运行。采集用[双进程实验的 CPU 环境](ddp.md)，这里直接启动单进程。脚本固定随机种子，设 PyTorch 算子用一个 CPU 线程，给 256 × 512 输入做 512 → 512 映射、平方均值损失和 SGD，预热三步再记录两步。对照只改等待参数。

```bash
D=$(mktemp -d)
"$VENV/bin/python" gpu_labs/kineto.py capture "$D/wait.json" --delay-ms 4
"$VENV/bin/python" gpu_labs/kineto.py capture "$D/control.json" --delay-ms 0
python3 gpu_labs/kineto.py render "$D/wait.json" "$D/wait.svg"
python3 gpu_labs/kineto.py render "$D/control.json" "$D/control.svg"
python3 -B -m unittest discover -s tests -p test_kineto.py -v
```

这里验证了 Linux x86-64、Python 3.12.14、PyTorch 2.8.0+cpu。比较多轮，交替启动两种配置，记录每轮两步的输入时间差。检验加等待后差值的中位数是否随请求休眠时间一起移动。用关闭 profiler 的计时再测吞吐，别把带采集开销的两步当成基准。

[脚本](../gpu_labs/kineto.py)用 `record_function` 标注阶段，调用 [PyTorch v2.8.0 的 export_chrome_trace](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/profiler/profiler.py#L257-L279)。`render` 找最早两次 `train_step`，可用 `--scope forward` 缩小范围。只取该进程、该线程、完全包含在标注内的 `ph=X` 主机算子及标注，按起点排序，同起点长区间在前。Kineto 导出中的 `ts` 和 `dur` 按微秒读，显示毫秒。相交又不包含的事件不强行解释为父子。图中只留固定名称、相对位置和耗时，最多五层。原始 trace 可能包含源码路径、主机信息、张量形状和用户标签，留在受控目录。

## [核心直觉] 2. 报错的进程可能等得最久

回到开头。假设所有进程都在同一个通信组。每步都要等所有成员提交同一序号的集合操作。把各节点日志按 UTC 对齐，再按**作业、重启代次、通信组、集合操作序号**核对。不同组可以有相同序号。时钟误差大于事件间隔时保留不确定性。

|演练记录，时间相对第一次异常|观察|现在能下的结论|
|---|---|---|
|−1 s|某节点上 8 个 GPU UUID 齐全，rank 731 用其中的 U7|建立物理卡与进程对应关系|
|0 s|该节点内核记录 U7 所在 PCI 地址的 Xid 79|驱动失去对这张卡的总线访问|
|+1 s|rank 731 退出，同组其他进程等待序号 812|先查缺席成员的节点和驱动|
|+15 s|该节点 exporter 仍可抓取，但只看见 7 个 UUID|采集端点可用与卡数正确是两个条件|
|+600 s|rank 0 的 watchdog 超时，其他节点也出现类似告警|第一个报告超时的进程未必最先失效|

这里应先禁止异常节点继续接单，保留故障证据，终止失效的训练组并在健康资源上恢复。若缺少 Xid 和卡数变化的证据，只看到 rank 731 未到场，还要查其数据读取、内存不足被杀、条件分支漏调集合操作和网卡错误。延长超时不会让已退出的进程回来。

**为什么要为小概率事件准备恢复流程？** 只作量级估算。假设每卡独立、故障率恒定，平均每十万卡时有一次足以中断作业的故障。用指数分布举例，N 张卡连续跑 t 小时至少中断一次的概率为

$$
P(T \le t) = 1 - \exp\!\left(-\frac{N t}{100000}\right).
$$

取 1,024 张卡、24 小时，约为 21.8%。这是给定假设的结果。共享供电、交换机与驱动升级会同时影响多卡，应按故障域单独建模。生产复盘把同一根因触发的上千条超时合并成一次事故，再统计损失的训练时间。

### [数学推导 / 源码机制] 在设备消失前记下身份

入场时保存作业 ID、进程组与 rank、主机、GPU UUID、PCI 总线地址、驱动版本和拓扑快照。记录容器可见设备与宿主机 UUID 的映射。容器里的 0 号卡可能是宿主机的 7 号卡。MIG 还需记录父卡、GPU 实例与计算实例，实例重建后刷新。下列是 Linux 宿主机上的只读检查，需有访问对应日志的权限。

```bash
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,driver_version --format=csv
nvidia-smi topo -m
nvidia-smi nvlink -s
nvidia-smi -q
journalctl -k -b --utc --since "30 minutes ago" | grep -Ei 'NVRM|Xid|SXid|AER|PCIe'
```

取证时按实际事件时间扩大窗口，保留原始日志。若节点已重启，还需调取上次启动或远端归档。卡掉线后本机查询可能失败，回查入场清单与前一轮采样。不要为了先让图变绿而清计数器或重置设备。

## [工程反例 / 排障深水区] 3. 区分显式报错和静默破坏

Xid 是 NVIDIA 驱动报告的事件编号。对照 [NVIDIA 驱动 570.124.06 的错误码定义](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/570.124.06/src/common/sdk/nvidia/inc/nverror.h#L38-L101)和[与驱动版本匹配的 Xid 指南](https://docs.nvidia.com/deploy/xid-errors/index.html)。编号描述观察到的现象，处置还取决于型号、同一时间的其他事件和厂商恢复建议。

|线索|要区分的情况|下一步与隔离范围|
|---|---|---|
|Xid 31，地址转换异常|应用越界、驱动或硬件路径|记录最早的 CUDA 错误，在隔离环境缩小输入，用 Compute Sanitizer 的 memcheck 检查。若跨健康卡随同一程序复现，先修程序|
|Xid 48，双比特 ECC 错误|显存或其他受 ECC 保护部件，不可纠正错误可能中止上下文|停用受影响的计算结果，查错误位置、后续 63/64、待重映射和失败状态。暂停调度该设备并按平台指引检修|
|Xid 63 / 64|退休页或行重映射相关事件 / 失败，取决于架构|区分成功记录、待生效与失败。失败或反复增长时保持隔离，交运维与厂商判断|
|Xid 74，NVLink 异常|本端链路、对端掉线、交换路径|查拓扑中应当活动的链路、两端最早错误、重放与恢复增量、NVSwitch 的 SXid 和 Fabric Manager 日志。对端先掉线时本端也可能报错|
|Xid 79，掉总线|PCIe 访问丢失|核对 AER、上游桥、供电与同节点其他设备。先隔离节点，单靠一次超时不足以认定物理卡损坏|
|支持错误隔离的设备出现 94 / 95|错误被限制在受影响应用 / 未能隔离|94 先处理受影响应用并检查恢复要求。95 扩大排查到共享设备的其他作业，设备退出服务后再按维护流程处理|

**ECC 怎么看趋势？** 纠错码能检测并纠正部分错误。已纠正计数上涨要结合增长速度、位置和机型基线，不宜见到一个历史值就判定训练失真。把从驱动加载以来的 volatile 与跨更长周期的 aggregate 分栏，记录驱动重载和重置。按[内存错误管理说明](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/index.html)检查支持的页退休、行重映射、可用备份行和待处理状态。ECC 不覆盖整条计算、传输和持久化路径。

### [工程反例 / 排障深水区] 没有 Xid，为什么还要验证数值？

**静默数据损坏（SDC）**指数据出现了错误，常规检测机制没有报告。一个有限但错误的局部梯度参与 AllReduce 后，所有副本都可能一致地错。损失有限、副本摘要一致、文件哈希正确，这三项可以同时成立。文件哈希只能确认与取哈希时的字节一致。

例如两卡应各贡献 2 和 4，平均为 3。若第二卡在归约前把 4 错算为 6，两卡都会得到 4。要寻找分叉，必须保留**归约前**的检验机会。

1. 用固定批次和已知权重做哨兵测试。在不同故障域抽样重算局部梯度，比较各层输出，先排除数据顺序、随机性、低精度和非确定性归约。
2. 对可疑矩阵乘法抽查 `C = AB`。取独立随机向量 v，在可信路径上比较 `Cv` 与 `A(Bv)`，用更高精度和健康机器上测得的误差界。若误差矩阵恰好把 v 映到零，这次就漏检。不要把一次通过当作正确性证明。
3. 发现异常先暂停发布新权重，标记从最后可信验证点到现在的产物。相同输入和软件分别在原设备、替代设备重放，记录错误跟随设备还是输入。必要时从更早可信断点恢复，独立校验后再放行。若离线也随输入复现，还要查数据和代码。

## [数学推导 / 源码机制] 4. DCGM 与 Prometheus 怎样找到消失的卡？

NVIDIA DCGM 从设备采集状态，dcgm-exporter 暴露指标，Prometheus 定时抓取并查询时间序列。Grafana 负责展示。另从训练程序上报已提交的更新步和有效 token 吞吐。GPU 忙时也可能只在等通信，缺少训练进度就无法判断作业有没有前进。

以下固定 [dcgm-exporter 4.4.1-4.5.2](https://github.com/NVIDIA/dcgm-exporter/blob/4.4.1-4.5.2/README.md) 的[字段配置](https://github.com/NVIDIA/dcgm-exporter/blob/4.4.1-4.5.2/etc/default-counters.csv)。假设每台整卡节点已有一个 exporter，端点仅对受信任的监控网开放。检查 `/metrics` 中的 `HELP`、`TYPE`、标签和值。下面是单台主机的抓取配置示例，换成自己的目标地址，已有服务发现时避免重复抓取。

```bash
curl -fsS http://127.0.0.1:9400/metrics | grep -E 'GPU_UTIL|XID_ERRORS|ECC_DBE|NVLINK_RECOVERY|PCIE_REPLAY'
```

```yaml
scrape_configs:
  - job_name: dcgm
    scrape_interval: 15s
    static_configs:
      - targets: ["gpu-a:9400"]
```

**先查有没有数据。** 在 Prometheus 表格视图分别执行每个表达式。第一条检测抓取失败。第二条统计每个实例当前可见的非空 GPU UUID，重复标签先去重。若静态目标应有 8 张整卡，7 就值得查。第三条找端点仍能抓取、却连一条利用率都没有的实例，补上 `count` 不能返回零行的盲点。

```promql
up{job="dcgm"} == 0
```

```promql
count by (instance) (count by (instance, UUID) (DCGM_FI_DEV_GPU_UTIL{job="dcgm", UUID!=""}))
```

```promql
(up{job="dcgm"} == 1)
unless on (instance) DCGM_FI_DEV_GPU_UTIL{job="dcgm", UUID!=""}
```

若目标从服务发现中一起消失，`up` 也会消失，仍要和调度器的期望节点清单对账。按 UUID 对集合做差可发现数量没变但换了卡。设备不支持该字段、MIG 切换、权限不足或 exporter 缓存也会改变观测。核对宿主机枚举后再定性。

**再查哪张卡偏离同组。** 切换到图形视图，时间范围放在异常前后十分钟。每条线看一张卡。这里假设每卡只有一条有效序列，下列各查询可在选择器内加 `instance="gpu-a:9400"` 或指定 UUID。

```promql
avg_over_time(DCGM_FI_DEV_GPU_UTIL{job="dcgm"}[2m])
```

```promql
DCGM_FI_DEV_XID_ERRORS{job="dcgm"} != 0
```

```promql
increase(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL{job="dcgm"}[5m]) > 0
```

```promql
increase(DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_TOTAL{job="dcgm"}[5m]) > 0
```

```promql
rate(DCGM_FI_DEV_PCIE_REPLAY_COUNTER{job="dcgm"}[5m])
```

|图上看到什么|读法与陷阱|
|---|---|
|某卡利用率先降，其他卡稍后一起降|该版 `GPU_UTIL` 是百分比，2 分钟均值会抹平短峰。回看原采样点、最后完成的步号与各 rank 时间线。利用率不等于算力利用率|
|最后一条 Xid 值为 79，连续六个点没变|这是 gauge，展示最后看到的编号，不能数成六次。连续两次相同编号也可能不变。准确时序回查内核日志，掉卡后甚至看不到最后一个值|
|不可纠正 ECC 或 NVLink 恢复计数在 5 分钟内上升|两项在上述默认 CSV 中均被注释。按设备支持情况在自定义 CSV 启用后再查。老字段在新链路代际未必适用。用日志及两端状态交叉验证|
|PCIe 重放率由平时接近零变为持续增长|单位为次每秒，先和同负载、同平台的历史基线比较。重试增加提示检查传输路径，无法单独证明应用已读错数据|

[Prometheus 的 increase 和 rate](https://prometheus.io/docs/prometheus/latest/querying/functions/)会将计数的下降按重置处理并在窗口边界外推，增量可能是小数。每条 counter 先求变化再按需聚合。若 Pod 标签变化导致新序列、只剩一个采样点或设备直接消失，就可能看不到增量。超出物理范围的哨兵值、空值与采集故障单独报警，不能填成正常的 0。**反例**是该版 `DCGM_FI_PROF_PCIE_TX_BYTES`，虽以 BYTES 结尾，已是字节每秒的 gauge，再套一次 `rate` 会读错。

## [工程反例 / 排障深水区] 5. 卡还在，作业却没有进展

先用上面的指标缩小节点和时间范围，再去读单步。15 秒一次的抓取无法拆开一次 5 ms 的等待。用[网络实验](network.md)的[双进程 FSDP2 脚本](../gpu_labs/fsdp2_profile.py)采两份 Kineto trace。以下命令需两张可见的 NVIDIA GPU、适配驱动的 PyTorch 2.8.0 CUDA 构建、NCCL 与可用的 CUPTI。纯 CPU 演练用 CPU 环境的 `torchrun`，在脚本名之后加 `--cpu`。每次选新目录。

```bash
RUN=$(mktemp -d)
torchrun --standalone --nproc-per-node=2 gpu_labs/fsdp2_profile.py --out "$RUN/base"
python3 gpu_labs/kineto.py render "$RUN/base/rank0.json" "$RUN/rank0.svg"
python3 gpu_labs/kineto.py render "$RUN/base/rank1.json" "$RUN/rank1.svg"
torchrun --standalone --nproc-per-node=2 gpu_labs/fsdp2_profile.py --out "$RUN/keep" --keep
```

**本课复核了两组 CPU/Gloo 的四份 trace。** 例如默认策略第 2 个记录步，rank 0、1 主机反向区间分别为 12.755 和 12.961 ms。绝对差为 0.206 ms。这两个长度无法说明谁先到达集合操作，因为上面的 SVG 把每步起点都挪到了零。即使用 CUDA 版本，SVG 仍只画主线程。

### [工程反例 / 排障深水区] 在完整 trace 找等待对象

1. 在受信任的本地 [Perfetto](https://perfetto.dev/docs/visualization/legacy_json_format) 查看器分别打开原始 JSON。展开 CPU 线程，搜索 `train_step`、`forward`、`backward` 和 `FSDP::` 标注。先对齐第几个记录步、哪个模块和哪次集合操作，再比较两个 rank。跨机先校时，不能拿两台主机各自的零点直接相减。
2. CUDA 下展开设备和各 stream。沿 CPU 算子、CUDA runtime 启动调用、关联 ID 或流向箭头找到 GPU kernel，搜索 NCCL、矩阵乘与 memcpy。CPU 上的 AllGather 范围可能只包含提交工作，设备会异步执行。若没有设备 kernel，先检查 [CUPTI 与采集活动](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/profiler/profiler.py#L68-L75)，不可据此宣称通信被完全隐藏。
3. 选一个必须等通信结果才能开始的下游 kernel。若通信在设备上占据 3 到 8 ms，另一条流独立计算到 6 ms，且下游只差通信就绪，那么最早启动在 8 ms，暴露 2 ms 等待。不能把跨流的 5 ms 通信完整加到计算时长上。若下游到 11 ms 才启动，还需查 CPU 提交、其他依赖或资源争用。
4. 比较两次运行。默认策略在子块前向后重新分片，`--keep` 保留子块完整参数。核对反向前的参数收集次数、峰值显存和端到端步时。少一次收集也可能只少了被计算覆盖的时间。在无 profiler 的等价训练循环里预热、按窗口边界同步，取多步耗时及跨 rank 最大值，再决定是否保留副本。不要在每个算子后强行同步。

**判别题。** 若 A 的 NCCL kernel 很长，而 B 到达同一操作前的 `data` 多了 20 ms，先以预生成批次替换读取，固定张量形状。两者同时缩短支持供给迟到的解释。若到达相近、同一拓扑对的独立通信测试也退化，且链路计数同时异常，再查该路径。若各进程的集合操作形状或序列不同，先修程序的通信约定。

## [工程反例 / 排障深水区] 6. 从停接新任务到整组恢复

### [工程反例 / 排障深水区] 同一个两机十六卡请求，谁在等谁？

假设固定 16 个进程，每台 8 卡，每机一个启动器，每个启动器拉起 8 个进程。下面只讨论训练 worker，无额外协调 Pod。

|路径|请求写在哪里|卡明明空着，先查什么|
|---|---|---|
|Slurm|批作业请求 `--nodes=2 --ntasks-per-node=1 --gres=gpu:8`，用 `srun` 每节点运行一个启动器|分区、账号或 QoS、GRES 型号与每节点数量、节点状态、预约和优先级。分配后再查作业步可见设备和绑定|
|Kubernetes + Volcano|两个 worker Pod 各申请 8 份整卡资源，VolcanoJob 的 `minAvailable` 和相应 PodGroup 的 `minMember` 取 2，使用 Volcano 调度器及 gang 插件|检查 Queue、PodGroup 条件及逐 Pod 过滤原因。成员数按 Pod 算，填 16 会等不存在的成员。达到组条件后仍可能拉镜像或初始化失败|
|Kubernetes + Kueue|受支持的 Job 进入 LocalQueue，对应 ClusterQueue 按 ResourceFlavor 与配额准入 Workload|先看配额预留、准入检查与 Workload 条件，再看实际调度器能否绑定 Pod。必要时检查拓扑感知配置与 `waitForPodsReady` 的超时、驱逐、重排|

**可手算的反例。** 四台机器各空 4 张卡，总计 16 张。即使租户配额足够，两个各需 8 卡的 Pod 也无处可放。普通配额准入不能推出逐节点可放置。Volcano 的 gang 插件在调度时检查成组条件，Kueue 管工作负载排队与准入，启用相应拓扑策略时还能约束放置域。若使用多个控制器，明确由谁负责准入、绑定、重试和取消，避免各层同时拉起第二套 worker。

分别在对应环境查看状态。Kubernetes 命令只查本集群已安装的资源类型。

```bash
squeue -j "$JOB_ID" -o "%.18i %.10T %.30R"
scontrol show job "$JOB_ID"
scontrol show node "$NODE"
```

```bash
kubectl -n "$NS" get workloads.kueue.x-k8s.io -o yaml
kubectl -n "$NS" get podgroups.scheduling.volcano.sh -o yaml
kubectl -n "$NS" get pods -o wide
kubectl -n "$NS" describe pod "$POD"
kubectl describe node "$NODE"
```

可逐项对照 [Slurm GRES](https://slurm.schedmd.com/gres.html)、[sbatch 的 requeue 语义](https://slurm.schedmd.com/sbatch.html)、Volcano v1.12.2 的 [PodGroup 定义](https://github.com/volcano-sh/apis/blob/v1.12.2/pkg/apis/scheduling/v1beta1/types.go#L174-L177)与 [gang 插件](https://github.com/volcano-sh/volcano/blob/v1.12.2/pkg/scheduler/plugins/gang/gang.go#L60-L100)、Kueue v0.14.2 的[就绪等待](https://github.com/kubernetes-sigs/kueue/blob/v0.14.2/site/content/en/docs/tasks/manage/setup_wait_for_pods_ready.md)和[拓扑感知调度](https://github.com/kubernetes-sigs/kueue/blob/v0.14.2/site/content/en/docs/concepts/topology_aware_scheduling.md)。不同版本的默认开关可能不同。

### [工程反例 / 排障深水区] 故障处置要有退出条件

1. **入场前留基线。** 节点清单、设备数量、应有链路、驱动与 CUDA 组合通过后，在空闲设备运行小矩阵结果校验及组内、跨机通信探针。保留相同机型和相同消息尺寸的性能分布。在线比对训练步心跳、采集新鲜度、显式错误和数值抽检。
2. **先停止派发，再处理存量。** Slurm 的节点 `DRAIN` 与 Kubernetes 的 `cordon` 通常阻止新工作进入，已有任务仍可能运行。Device Plugin 上报不健康会减少可分配量，无法替应用恢复训练。保存证据，按影响范围通知共享设备上的作业，交由唯一的作业控制器协调终止、隔离和补位。
3. **重新组队。** [torchrun v2.8.0](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/run.py#L255-L275) 遇到 worker 失败会在重试预算内重启整组。节点或 agent 丢失还需要集群层补资源。固定规模等健康替补，弹性模式在允许规模内重新会合，rank 可能改变。给每次尝试独立代次，阻止旧进程发布结果。为启动器和调度器合计设重试上限、退避与人工接管条件。
4. **读最后可信断点。** Slurm requeue 会从批脚本开头再跑，重建 Pod 也不会自动恢复优化器。核对[分布式断点](storage.md)完整提交记录与校验和，再恢复权重、优化器、学习率计划、随机状态、已消费样本及全局步号。异步落盘尚未确认的最新目录不能选。疑似 SDC 时回到异常之前经独立验证的版本。用[恢复实验](restart.md)检查后续几步。
5. **验收训练与验收设备分开。** 新作业要核对有效样本、权重或容差、吞吐和所有 rank 的进展。原节点在维护窗口检修后，还须通过清单、诊断、拓扑、通信基线与小规模试跑，观察期内无新增异常再解除隔离。作业在别处跑通不能给原节点签字。

检查 DCGM 时，先用 `dcgmi health -f` 看本组启用了哪些监视项，再用 `dcgmi health -c` 查看已启用项的结果。按 [DCGM v4.3.1 命令定义](https://github.com/NVIDIA/DCGM/blob/v4.3.1/dcgmi/CommandLineParser.cpp#L1136-L1155)，PCIe、内存、温度功耗和 NVLink 等监视项启用后，首次查询前需等待 60 秒。无监视项或窗口未满不能判健康。仅在获授权且已排空的节点按[诊断级别](https://github.com/NVIDIA/DCGM/blob/v4.3.1/dcgmi/CommandLineParser.cpp#L1885-L1896)选择 `dcgmi diag -r 1` 快检或更完整检查，线上避免与训练争抢资源。

**最后一题。** 最后可信断点在更新 800，故障前已完成 812，第 810 步启动的异步保存尚未提交。若每次更新用 2 秒，故障后等替代资源与载入花了 90 秒，恢复到原进度最少还要多久？

**复盘。** 从 801 重放到 812 共 12 次，补算 24 秒。从故障发生到追平至少 114 秒，另加检测与验证等未计时间。若纯数据并行从 16 卡缩到 8 卡，原来每卡每微批 4 个样本、累积 2 次，全局每次更新 128 个样本。保持这个样本数需改为累积 4 次，同时重分数据和优化器分片。变长序列还要核对有效 token 的归一化与学习率进度。并行度、随机流或归约顺序改变后，不能直接沿用原步时或承诺逐比特一致。
