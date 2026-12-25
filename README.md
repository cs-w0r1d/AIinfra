# AI Infra｜56 天求职实战课

![AI Infra · 加速卡与多层存储概念插画](assets/accelerator.png)

为什么重启训练后损失对了，权重却错了？为什么命中更多前缀，首字反而更慢？这套课用 8 周带你从手算推导走到实际测量、故障定位与技术答辩。

**[下载完整课程 ZIP](https://github.com/cs-w0r1d/AIinfra/raw/refs/heads/main/AIinfra-56days.zip)** · [下载第七版 PDF](https://github.com/cs-w0r1d/AIinfra/raw/refs/heads/main/AIinfra-56days.pdf) · [下载 12 页图解](https://github.com/cs-w0r1d/AIinfra/raw/refs/heads/main/AIinfra-pictures.pdf) · [查看 56 天日历](docs/plan.md) · [从预备课开始](docs/00.md)

解压后用浏览器打开 [course.html](course.html)，就能按天打卡、搜索讲义、做闭卷题、调整实验参数和查看源代码。只想用手册也可以[单独下载 HTML](https://github.com/cs-w0r1d/AIinfra/raw/refs/heads/main/course.html)。运行实验时，在解压后的 `AIinfra` 目录打开终端。

## 怎么用这套课

AIinfra 侧重系统工程。预备课只把模型跑通，架构、预训练和后训练的原理可跟着[双库 12 周路线](docs/joint.md)到 [LLM 原理库](https://github.com/cs-w0r1d/LLM)继续学。遇到同名指标，先查[符号、单位和统计口径](docs/glossary.md)。

1. **先看图**。读[入门图解](docs/pictures.md)和章首的 30 秒直觉卡。第一遍只读「核心直觉」，先回答卡片上的问题。
2. **再动手**。读「数学推导 / 源码机制」，在 [11 道填空](docs/practice.md)中选本章一题。先写预测，填完 TODO 再跑评分器。空白模板会提示待填写。
3. **带着故障复读**。打开「工程反例 / 排障深水区」，改一个条件推翻自己的答案。在离线 HTML 里可以直接切换阅读层次，PDF 保留全文。

```bash
python3 starters/grade.py online_softmax
python3 starters/grade.py --reference
```

## 第七版 · 六项系统推演

把一次长上下文任务从训练跟到部署。每项先预测表中结果，再运行对应脚本，最后回到讲义对照 CS336、论文和框架实现。六个主实验仅用 Python 标准库，数字来自教学输入。分布式训练另附 CPU 多进程验证。

|从哪一周进入|只改一个条件|可运行实验|
|---|---|---|
|01 · [GPU 架构](docs/sm.md)|把长任务优先改成分组调度，完工时间相同，为什么 L2 失效从 98 次降到 32 次？|[sm.py](labs/sm.py)|
|02 · [分布式训练](docs/context.md)|把 16 个 token 分成两篇，原先均衡的两卡为什么变成 20 对和 68 对？|[context.py](labs/context.py) · [Gloo 前后向](labs/cp_gloo.py)|
|04 · [KV Cache](docs/kv.md)|把 MLA 解压矩阵移到查询侧，softmax 的缩放因子该跟着变吗？|[kv.py](labs/kv.py)|
|04 · [推理加速](docs/decode.md)|同样只选两次索引，调整重选位置能把最大误差从 1.6 降到多少？|[decode.py](labs/decode.py)|
|05 · [低精度计算](docs/microscale.md)|把 MXFP4 的尺度放大一倍避免溢出，为什么 31 个小值消失了？|[microscale.py](labs/microscale.py)|
|06 · [RL Infra](docs/rollout.md)|动作概率比全是 1，淘汰慢题怎么让梯度从负变正？|[rollout.py](labs/rollout.py)|

先试分片反例。离线手册的「训练 · 上下文并行」可切换文档边界，逐格查每轮要读哪些键。最后一条命令用干净的 Python 子进程检查这六篇讲义的实验命令。

```bash
python3 labs/context.py
python3 labs/context.py --lengths 12 4
python3 -B -m unittest discover -s tests -p test_extensions.py
```

## 系统专题和可选真机实验

|遇到的问题|跟读与实验|
|---|---|
|融合算子为什么没变快？|[三代 GPU、Triton、Nsight 与 FP8 配方](docs/hardware.md)|
|增加卡数后，谁在等谁？|[NVLink、RDMA、NCCL 和 FSDP2](docs/network.md) · [DataLoader、分层缓存与异步 DCP](docs/storage.md)|
|任务挂起或静默出错怎么查？|[Kineto 实测图、DCGM、Slurm 与 K8s](docs/reliability.md)|
|推理服务换模型或设备时怎样验收？|[7B 压测与语法约束](docs/serving.md) · [TensorRT-LLM、端侧与跨芯片适配](docs/portable.md)|
|采样器和训练器用的是同一版权重吗？|[RL 布局与权重热更新](docs/rlinfra.md) · [QLoRA、GRPO 和 BBH 配对评测](docs/finetune.md)|

**[查看五组实验的设备要求和验收清单](docs/gpu.md)**。八周基础路线只需 Python 标准库。选修实验另建环境，双卡训练也有 CPU 双进程练习。随课记录区分了模拟、CPU 实测和公开资料。真机任务提供脚本与采集步骤，尚无本课实测的 GPU 性能或预训练模型基准成绩。

## 从零实作 · CS336 对照

[打开 CS336 对照路线与九个实验](docs/studio.md)。这条路线把预备课和每周主课里的关键推导接到可运行的代码上。读完可以试着解释，为什么一个模型只看当前符号时，训练再久也猜不对前文的字母。

```bash
python3 labs/deep00.py
python3 labs/deep00.py --local
```

先比较两次运行的最后两行，再到[预备课第 5 节](docs/00.md)从字节合并、因果注意力一路跟到反向求导和 AdamW。若已经熟悉模型结构，可以从[分块反向](docs/01.md)、[分片训练峰值](docs/02.md)或[训练与服务预算](docs/08.md)切入。

课程参考 Stanford CS336 2026 春季公开讲稿和五份作业说明。这里提供原创小实验与独立测试，使用 Python 3.11+ 标准库即可完成。大模型训练、GPU 性能和线上流量需要另行验证。

## 看图入门

[打开 12 张图解](docs/pictures.md)，从熟悉的场景开始。每张图都有一个可以自己改的条件。离线手册还配了 12 道自测题，选错时会解释哪里容易想岔。

**试一道**　厨师每分钟能做 10 份菜，桥每分钟只能送来 6 份食材。把仓库扩大一倍，能让出餐更快吗？看图后，再想想有没有办法让食材少过几次桥。

![把 GPU 看作厨房，区分显存容量、带宽与算力](assets/learn-kitchen.png)

[01 练习和演奏](docs/pictures.md#核心直觉-01-练习和演奏)　·　[03 厨房里的 GPU](docs/pictures.md#核心直觉-03-厨房里的-gpu)　·　[07 图书馆里的 KV 缓存](docs/pictures.md#核心直觉-07-图书馆里的-kv-缓存)

## 论文实验

选一个问题，先手算，再读作者给出的表或公开记录，最后运行缩小实验并尝试推翻原来的判断。从[十二节论文课与高分论文筛选依据](docs/research.md)进入，或直接做[24 道闭卷迁移题](docs/viva.md)。每课附一张技术图、实验脚本与参考结果。

|学习阶段|前四周|后四周|深入选修|
|---|---|---|---|
|算子与内存|[01 · FlashAttention-4](docs/paper01.md)|[05 · SmoothQuant 与 QuIP#](docs/paper05.md)|[09 · StreamingLLM 与 FastGen](docs/paper09.md)|
|训练与通信|[02 · DeepSeekMoE 与 V2](docs/paper02.md)|[06 · DAPO 动态采样](docs/paper06.md)|[10 · Engram 条件记忆](docs/paper10.md)|
|资源与测量|[03 · Gavel 与 POP](docs/paper03.md)|[07 · JTT 与 WILDS](docs/paper07.md)|[11 · DuQuant 真机记录](docs/paper11.md)|
|推理与适配|[04 · 投机解码与 EAGLE](docs/paper04.md)|[08 · Mooncake 最佳论文复核](docs/paper08.md)|[12 · QLoRA 微调](docs/paper12.md)|

第一次建议读第 04 课，在交互手册里调节三个词的概率，自己算出拒绝草稿后该把概率补到哪里。再运行下面两条命令。第一条只做这一题，第二条在独立目录重跑全部 12 项并核对 JSON。只需 Python 3.11+ 标准库，无需联网。

```bash
python3 labs/paper04.py
python3 -B tools/papers.py
```

六篇高分选读附[公开评分复算](results/ratings.json)。[第 08 课](docs/paper08.md)可另行下载 39,632 条公开记录核对论文表 2，[第 11 课](docs/paper11.md)复核作者的 A100 与 A40 计时。讲义区分作者的硬件实测、公开数据重算和本地模拟。完整模型与集群训练另需硬件。

## 工程实验

基础路线保留原有八个小实验。进阶路线每周选一天做下面的工程题。按[复跑指南](docs/reproduce.md)先建立基线，再独立改变一个变量，保留命令、原始结果和失败样本。课程包附有八组参考记录，可以直接审计。

|周|要解决的问题|证据来源|重点验收|
|---|---|---|---|
|01|[为什么手写分块反而更慢](docs/attention.md)|PyTorch 单线程 CPU|三种实现、交错计时、算子内存记录|
|02|[断点恢复是否改变训练轨迹](docs/restart.md)|两代 Gloo 双进程|缺失状态、半写快照、逐步摘要|
|03|[空卡该不该借给小任务](docs/cluster.md)|离散事件模拟|整组准入、预约、饥饿反例|
|04|[前缀命中值得多等多久](docs/routing.md)|Mooncake 真实匿名轨迹与模拟队列|三副本、四策略、负载敏感性|
|05|[4 位权重是否值得上线](docs/ptq.md)|真实手写数字数据与 CPU 训练|字节级打包、校准、配对重采样|
|06|[输出相同能否证明训推一致](docs/parity.md)|两层 Transformer 实际前向|逐层定位、掩码泄漏、缓存交换|
|07|[老设备标签还没到，能否扩量](docs/canary.md)|合成设备记录与 SQLite|时间点关联、分组区间、版本保护|
|08|[流式服务应接收多少请求](docs/gateway.md)|本机 HTTP 实测，计时器模拟生成|开放环突发、拒绝成本、达标吞吐|

**独立考核**　[给 336 条流式请求写评估器](docs/challenge.md)，仓库提供起步代码、10 项自动评分和参考实现。**作品集**　用[答辩任务书](docs/defense.md)把自己的改动写成可复核的项目。

![双卡任务等待时间线](assets/plate-03.svg)

## 今天就开始

1. 用 10 分钟做[预备课](docs/00.md)第 4 节的诊断题。张量形状或损失求导不熟，先跟算前面的两行数字。
2. 用 25 分钟读[第 1 周](docs/01.md)前两节。先猜同一矩阵乘法的行数从 1 到 256，瓶颈会怎样变。
3. 打开终端运行下面两条命令。找到算术强度、瓶颈和最大误差，写下为什么估算吞吐不能当硬件实测。
4. 余下时间画出线程、线程块与一行数据的对应关系。不看笔记讲给同伴听。

```bash
python3 labs/w01.py
python3 labs/w01.py --m 256 --causal --tile 7
```

## 八周主线

按会基础 Python、每天约 90 分钟、每周约 10.5 小时编排。第 6 天可以集中做两小时实验，第 7 天只用一小时复盘。每周先写预测，再看答案。若只有一半时间，保留主实验、每周交付与第 8 周项目，跳过选修。**不需要 GPU 就能完成八周主线。**

|周|讲义|主实验|验收成果|
|---|---|---|---|
|01|[GPU、CUDA 与注意力](docs/01.md)|[Roofline 与在线 softmax](labs/w01.py)|算出瓶颈转换点，验证分块误差|
|02|[分布式训练与通信](docs/02.md)|[环形归约、梯度与分桶](labs/w02.py)|手绘通信时间线，解释变长样本偏差|
|03|[GPU 虚拟化与集群调度](docs/03.md)|[装箱、碎片与拓扑](labs/w03.py)|区分准入、分配和隔离，定位双卡排队|
|04|[推理服务与 KV 管理](docs/04.md)|[前缀共享与生命周期](labs/w04.py)|算每请求显存，分析一条长请求造成的卡顿|
|05|[压缩与低精度](docs/05.md)|[量化校准与分布偏移](labs/w05.py)|提交含失败分组的压缩评估表|
|06|[训推不一致与强化学习](docs/06.md)|[逐 token 对账与重要性采样](labs/w06.py)|找首个分叉点，解释偏差与方差|
|07|[ML 系统与发布](docs/07.md)|[训练分类器并在线回放](labs/w07.py)|一份数据泄漏复盘和回滚方案|
|08|[结课项目与评分](docs/08.md)|[服务调度模拟](labs/w08.py) · [多种子对照](labs/sweep.py)|一页容量决策、一个独立改动和现场答辩|

**配套**　[56 天逐日任务](docs/plan.md) · [前沿版本与论文库](docs/frontier.md) · [求职与两轮模拟面试](docs/interview.md) · [自测卡与参考答案](docs/cards.md)

## 选择一条求职方向

- **算子与编译**　主攻第 1、5 周，做 [CUDA 转置](docs/cuda.md) 和 [torch.compile](docs/compiler.md)。有 GPU 后补 Nsight 热点、带宽和正确性对照。
- **训练系统**　主攻第 2、6 周，做 [双进程 DDP](docs/ddp.md)。解释不等长梯度偏差，设计通信阻塞定位流程。
- **推理加速**　主攻第 4、5、8 周，做 [Mooncake 轨迹](docs/trace.md) 和 [流式测量](docs/bench.md)。以满足双重延迟约束的请求数为主指标。
- **平台调度**　主攻第 3、7、8 周。把调度器改为带资源回收和公平策略的版本，报告长短任务等待时间和资源碎片。

## 运行和验证

基础实验用 Python 3.11+ 标准库，在 Linux Python 3.12.14 验证。无需安装依赖、模型或密钥。Windows 可把 `python3` 换成 `py -3`。请保留断言，不要加 `-O`。每份主实验支持 `--help`。基础实验测试见 [test_course.py](tests/test_course.py)，图中算例见 [test_pictures.py](tests/test_pictures.py)。

```bash
python3 -B -m unittest discover -s tests -v
python3 tools/reproduce.py
python3 labs/stream_bench.py
python3 labs/mooncake.py
```

第二条串行复跑三个离线工程实验。第三条只在本机启动短暂模拟服务，第四条无参只测合成输入。公开轨迹的下载和校验见选修。PyTorch 选修需要单独环境。CUDA、真实推理引擎与 Kubernetes 集群部分提供实验或阅读路径，未在本机跑 GPU、集群或生产压测。CPU 估算、模拟器时间、真实进程与公开轨迹各有不同证据范围。

封面、集群与三张生活场景插画均为概念示意。技术图见 `assets/`，依据参考结果和教学算例绘制。重建讲义和配图的方法见 `tools/book/README.md`。

**版本说明**　第七版，六项系统推演于 2026-12-25 核对，原有专题保留各自的资料截点。基础源码按可读的固定版本讲解，新版本变化见前沿研读。讲义和实验源码均可离线查看，外部论文和上游源码链接需要联网。
