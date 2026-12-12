# 第 2 周进阶｜训练在等数据，断点却在抢带宽

> **30 秒直觉卡**　流水线旁备足原料能扛住一次迟到，进货长期慢于消耗仍会停工。
>
> **核心问题**　怎样让读数据和写快照都不拖住下一步训练？
>
> **先修清单**　□ 批大小　□ 读写带宽

**故障现场**　每 200 步保存一次断点。改成异步后，提交函数很快返回，接下来十几步却变慢了。训练日志显示许多进程在等梯度归约。怎样判断后台写盘是否影响了下一批输入？

先把读和写画在一起。以下是一种部署方式。对象存储可以直接供给节点缓存，也可以先落到并行文件系统。训练断点要单独规定何时算可恢复。先做第 4 节的标准库模拟即可入门，另外两组实测需要 [PyTorch CPU 环境](ddp.md)。

```mermaid
flowchart LR
  S["S3 · 数据集固定版本"] --> F["共享并行文件系统"]
  S --> N["节点 NVMe 缓存"]
  F --> N
  N --> R["读取、解码、拼批"] --> M["主存预取队列"] --> G["GPU 训练"]
  G --> C["更新边界的独立内存快照"]
  C --> W["断点分片落盘"] --> V["异地副本验证、发布清单"]
  W -. "可能共用磁盘和网络" .-> N
```

## [核心直觉] 1. 先算每秒要送多少，再找停在哪一段

设有 D 个独立取数的数据并行进程，每个进程每步消费 b 条样本，每条样本在远端平均占 s 字节，目标步时为 T 秒。若每个字节只读一次且没有缓存命中，持续带宽需求为

$$
B_{\mathrm{read}} = \frac{D b s}{T}
$$

8 个进程，每个进程每步 32 条，每条 256 KiB，目标 0.25 秒一步。合计每步 64 MiB，每秒 256 MiB。如果一个样本一个文件，每秒还要打开 1024 个文件。把文件合并后，字节总量可能不变，元数据请求却能少很多。若样本解码后变成 1 MiB，主存到设备每秒需传 1 GiB。张量并行组可能共享输入，切勿直接把机器上的全部 GPU 数代入 D。

**先定位。** 在同一批次顺序下做三次短跑。第一轮重用已在设备上的输入，第二轮换成驻留主存的批次，第三轮接回真实 DataLoader。记录每个 rank 的 `next(iterator)` 等待、解码和拼批时间、主机到设备（H2D）拷贝、训练步时和有效 token 数。把最慢 rank 的批次 ID 对回文件、对象请求和重试。多阶段可以并行，三次步时之差估计各自暴露的成本，不能当作孤立阶段的纯耗时。

每步都要等所有进程时，一个进程遇到长尾就足以拖慢整组。假如每个进程独立地有 1% 概率晚到，64 个进程至少一人晚到的概率约为 47.4%。

$$
P_{\mathrm{late}} = 1-(1-0.01)^{64}
$$

共用存储时慢请求往往相关，不能沿用独立假设。把同一步的跨进程最大等待也记下来，结合[主线程火焰时间图](reliability.md)核查进程是在读数据、等队列，还是已经进入通信。

## [核心直觉] 2. 真跑 DataLoader，先让它少开文件

下面用 Linux、Python 3.12 和 PyTorch 2.8.0+cpu 实际比较四条读取路径。把 1024 条等长样本分别存为小文件，再按顺序写成一个文件。每批连续取 32 条，利用 Dataset 的批量接口 `__getitems__` 合并读取。测量开始前刚写过数据，很可能命中页缓存。实验只在临时目录中产生约 8 MiB 数据。

```bash
OMP_NUM_THREADS=1 "$VENV/bin/python" -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from torch.utils.data import DataLoader, Dataset

class Files(Dataset):
    def __init__(self, root, packed):
        self.root, self.packed = root, packed

    def __len__(self):
        return 1024

    def __getitems__(self, ids):
        if self.packed:
            with (self.root / "part").open("rb") as f:
                f.seek(ids[0] * 4096)
                data = f.read(len(ids) * 4096)
            rows = [data[i:i+4096] for i in range(0, len(data), 4096)]
        else:
            rows = [(self.root / str(i)).read_bytes() for i in ids]
        return [int.from_bytes(r[:4], "little") for r in rows]

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    with (root / "part").open("wb") as f:
        for i in range(1024):
            row = i.to_bytes(4, "little") + bytes(4092)
            (root / str(i)).write_bytes(row)
            f.write(row)
    for workers in (0, 2):
        for packed in (False, True):
            loader = DataLoader(Files(root, packed), batch_size=32, num_workers=workers)
            t = perf_counter()
            it = iter(loader)
            waits, seen = [], []
            for _ in range(len(loader)):
                start = perf_counter()
                batch = next(it)
                waits.append((perf_counter() - start) * 1000)
                seen.extend(batch.tolist())
            assert seen == list(range(1024))
            print(workers, packed, "total_ms", (perf_counter()-t)*1000,
                  "first_next_ms", waits[0], "max_later_ms", max(waits[1:]))
            del it
PY
```

四组都应按顺序返回 ID 0 至 1023。只数读取数据的文件打开次数，逐条读需要 1024 次，整批连续读只需 32 次。一次本机运行中，0 个 worker 时两种路径分别约 14.7 和 2.6 ms，2 个 worker 时约 62.1 和 30.5 ms。总时间含迭代器启动、取数和 ID 收集，截止于最后一批核对，未计最终清理。数据集很小时，进程启动和进程间传递可能抵消并发收益。单次微实验无法决定生产配置。

**先改错再调速。** 把 `shuffle=True` 加进这个例子，连续读取的前提就被破坏了。即使放宽最终的顺序断言，拿第一条的位置向后连读也可能返回错误样本。正确做法是按分片和偏移把请求排序，合并相邻区间，校验样本 ID，再按原批次顺序还原。或者明确定义按分片再按窗口打乱的采样规则，检查标签分布和重复率。

**上训练机后，怎样调整加载参数？** 对照 [DataLoader 参数定义](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/data/dataloader.py#L148-L202) 和 [参数检查](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/data/dataloader.py#L274-L285)，每次只动一个。

|改变什么|可能省掉什么|何时停止增加|
|---|---|---|
|从 0 个 worker 开始逐步增加|并发读和解码，减少主线程等待|主机核数、内存带宽或存储先饱和，进程切换增多|
|多进程时调 `prefetch_factor`|每个 worker 提前准备多批，吸收短暂波动|常驻内存或共享内存紧张，等待没有下降|
|多进程且多轮时开 `persistent_workers`|减少重建进程与数据集的成本|跨轮状态无法正确更新，需先处理种子与数据版本|
|`pin_memory=True` 配合 `to(device, non_blocking=True)`|允许页锁定主存上的异步 H2D|锁页过多、复制引擎忙，或同一流依赖让传输无法重叠|

按每节点 8 个进程、每进程 4 个 worker、每个预取 2 批、每批解码后 32 MiB 粗算，队列装满时约有 2 GiB 批数据。还没计正在计算的批、解码中间量、页锁定副本、进程内对象和异步快照。用独立拷贝流时要显式建立“拷贝完成才消费”的依赖，源缓冲也要等 DMA 完成才能复用。记录真实 H2D 与计算流，快速返回的 Python 调用不足以证明两者重叠。

多进程读取 IterableDataset 时，每个 worker 会有自己的数据集副本。先按数据并行 rank、再按 worker 切分分片清单，用 ID 审计跨进程重复与遗漏。Map-style 数据集用分布式采样器时每轮调用 `set_epoch`，注意为对齐长度而补齐的重复样本。恢复时要保存已经参与更新的消费位置，队列里尚未使用的样本可以重放。

## [数学推导 / 源码机制] 3. 共享目录、对象和节点缓存各负责什么

|介质|数据怎样找到并读出来|先核查的瓶颈|
|---|---|---|
|Lustre|元数据服务处理目录和布局，客户端按条带到多个对象存储目标 OST 并行读写|小文件打开压力、同一 OST 过热、大文件条带宽度和并发写入数|
|IBM Storage Scale（GPFS）|并行文件系统按块分布数据，经共享磁盘或 NSD 服务器访问，令牌协调并发缓存与更新|NSD 服务器流量、存储池热点、多进程更新同一文件的协调成本|
|S3 对象存储|按对象键和可选版本发 GET，支持字节范围读取|小请求往返、并发数、重试、超时、为少量有效样本下载整对象的读放大|
|本地 NVMe 与主存|本地缓存复用可再取回的分片，主存放活跃批次|节点间重复下载、淘汰频率、读写争用、空间和内存压力|

**两个相反的例子。** 一份数十 GiB 的大文件被许多客户端并行访问，可以在新文件创建前试几种条带宽度，比较全作业吞吐。许多 rank 已经各写一个小分片时，再让每个文件横跨大量 OST，可能增加开销。在 Lustre 上先用 `lfs getstripe 文件名` 查真实布局，给目录设置的新默认布局通常只影响新文件。GPFS 有自己的块布局和策略，不能照搬 Lustre 命令。可查 [AWS 的 Lustre 布局说明](https://github.com/awsdocs/amazon-fsx-lustre-user-guide/blob/main/doc_source/performance.md#L143-L151) 和 [IBM Storage Scale 文档](https://www.ibm.com/docs/en/storage-scale)。

**给 S3 加节点缓存。** 先固定数据集清单，保存对象键、版本、长度、内容摘要及样本偏移。按清单分配节点，把相邻 Range GET 合并，限制全节点并发和重试预算。压缩格式需要可独立解码的块或索引。若整个对象是单一压缩流，任意字节区间未必能解出目标样本。参阅 [S3 性能指南](https://github.com/awsdocs/amazon-s3-userguide/blob/main/doc_source/optimizing-performance-guidelines.md)。

缓存键包含版本或内容摘要。首次未命中只允许一个下载者，其他本机进程等待同一结果。写临时文件、校验长度和摘要、同文件系统重命名后才让读者使用。不要普遍把 ETag 当成文件 MD5。优先淘汰没有读者的旧分片，给断点留独立空间与带宽预算。每轮同时报告按请求数和按有效字节计的命中率、远端总读字节、有效训练样本数。大量小文件命中可以掩盖少数超大对象造成的成本。

## [数学推导 / 源码机制] 4. 标准库实验，多四次命中能省多少时间

[模拟器](../labs/io_pipeline.py) 只有一个串行读取者和一个消费者。分片 0、1、2、3 各连续访问四批，再走一遍，批内样本各不相同。缓存按最近最少使用（LRU）淘汰，容量按等大分片计。首次取分片耗 30 ms，命中耗 2 ms，计算每批 10 ms。预取深度 q 包含正在读取或已读完待用的批，开始计算时释放一个位置。模型不会启动真实 DataLoader 或访问远端。

记第 i 批读完时刻为 R，开始计算时刻为 C，读服务时间为 s，固定计算时长为 g。无写入干扰时，先等上次读取完成和队列有空位，再等上一批计算完成。负下标的可用时刻按零处理，首批计算从读完时开始。

$$
R_i = \max(R_{i-1}, C_{i-q}) + s_i
$$

$$
C_0 = R_0,\qquad C_i = \max(R_i, C_{i-1}+g)\quad(i\ge 1)
$$

```bash
python3 labs/io_pipeline.py feed --trace
python3 labs/io_pipeline.py feed --depth 3 --cache 3
python3 labs/io_pipeline.py feed --depth 3 --cache 4
python3 labs/io_pipeline.py feed --depth 3 --busy-at 200 --busy-ms 40
python3 labs/io_pipeline.py feed --depth 6 --busy-at 200 --busy-ms 40
python3 -B tests/test_io_pipeline.py
```

先手算默认的第 5 批。前四批从 30、40、50、60 ms 开始计算。队列深度为 2，第 5 批在第 3 批开始计算时拿到空位，从 50 ms 读到 80 ms。上批在 70 ms 算完，消费者空等 10 ms。把深度增至 3 后，这次读取能提前到 40 ms，刚好赶上。

|深度|缓存分片数|读取暂停|命中批数|首批之后的等待|总耗时|
|---:|---:|---|---:|---:|---:|
|2|4|无|28|30 ms|380 ms|
|3|3|无|24|0 ms|350 ms|
|3|4|无|28|0 ms|350 ms|
|3|4|从 200 ms 起暂停 40 ms|28|12 ms|362 ms|
|6|4|同上|28|0 ms|350 ms|

第三行多命中四次，但原本的未命中已被计算覆盖。第四行把写盘争用简化为读取完全暂停 40 ms，只有 12 ms 暴露到关键路径。反过来试 `--cache 0 --depth 32`，每批都要串行读 30 ms，最后还要计算 10 ms，总共 970 ms。排队再深也无法弥补持续供给不足。模拟没有并行 worker、传输流或真实磁盘队列，表中的毫秒数只能用来验证因果假设。

## [工程反例 / 排障深水区] 5. 从内存快照到可恢复的分布式断点

重跑[网络实验第 5 节](network.md)的任一组命令。查看输出目录中的 `step-3`，对照 [FSDP2 脚本](../gpu_labs/fsdp2_profile.py) 跟踪以下四个时刻。PyTorch Distributed Checkpoint（DCP）按各 rank 的分片保存，不需要先把整个优化器集中到一台机器。

1. **冻结更新边界。** 完成三次 AdamW 更新后，下一批游标是 3。通过 [get_state_dict](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/checkpoint/state_dict.py#L1111-L1141) 取分片参数和优化器。仅拿到字典仍可能引用活跃张量。训练继续原地更新时，后台若读取这些引用，可能把第 3 步权重和第 4 步动量写到一起。
2. **创建独立副本。** PyTorch 2.8.0 的 [async_save](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/checkpoint/state_dict_saver.py#L244-L294) 需要支持 CPU 的进程组。脚本单建 Gloo 组做断点协调，避免后台通信与训练组的集合操作交错。默认 [BlockingAsyncStager](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/checkpoint/staging.py#L98-L115) 在返回前复制到独立 CPU 状态。GPU 到主存的这段成本仍可能阻塞训练。
3. **写入并等待结果。** 保存请求返回后，连续基线再训练一轮。无论这轮是否成功，都用 `pending.result()` 等待并传播保存错误，之后才允许恢复。后台线程有机会与训练重叠，脚本不承诺实际重叠了多少。一次只保留一份在途快照，写不过来时应限流、延迟或合并保存请求。
4. **重新构造并重放。** 用不同初始种子创建新模型和 AdamW，按目标布局分配状态，用 `dcp.load` 读分片，再用 [set_state_dict](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/checkpoint/state_dict.py#L1317-L1359) 装回。两进程分别检查游标、重放损失、更新后所有本地参数、AdamW 步数及一二阶矩。浮点容差为绝对 0.000001、相对 0.00001。只看首个损失会漏掉动量丢失。

这次双进程 CPU 实测验证了**同一作业内重建模型和优化器、重新加载分片、重放下一步**。实验数据由步号和 rank 确定，没有 Dropout。真实训练还要保存学习率调度、混合精度缩放、各随机数流、数据版本、采样器和已提交游标。要验证换进程、半写断点和遗漏状态，继续做[双进程故障注入](restart.md)。只加载可信来源的断点。

### [工程反例 / 排障深水区] 本地 NVMe 写完后，整机故障能否恢复

先确认输出路径。Linux 上用 `findmnt -T "$OUT"` 和 `df -h "$OUT"` 看挂载与剩余空间，临时目录可能是内存盘。若要复跑，先将 `NVME_ROOT` 设为已核实的 NVMe 卷挂载目录，用 `OUT=$(mktemp -d "$NVME_ROOT/fsdp.XXXXXX")` 创建输出根目录，再执行网络实验的 torchrun。两进程必须看见同一目录。多节点各自的本地路径即使同名，也不能直接充当共享 DCP 文件系统。

|已经完成的动作|还可能发生什么|上线前多做哪一步|
|---|---|---|
|复制到独立主存|掉电、进程退出，快照消失|保留上一份可信提交，监测快照内存上限|
|本地分片写完|断电时目录项未持久化，或节点永久丢失|按实际文件系统验证文件同步、同目录原子切换与父目录同步，复制到独立故障域|
|远端对象已上传|少一个分片、混入旧代、两个写入者竞争|校验同代清单、期望分片和摘要，以条件写发布唯一可见版本|
|清单已发布|加载器不兼容或游标错误|独立恢复作业校验下一次有效更新，保留上一代回退路径|

脚本用全新目录并启用 `sync_files=True`，可查 [FileSystemWriter 的文件同步](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/checkpoint/filesystem.py#L451-L469) 和 [元数据重命名](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/checkpoint/filesystem.py#L729-L751)。这没有演练断电、目录持久化或跨节点复制。若架构要求本地暂存再异地上传，需另行协调所有分片。对 S3 可用不可变代次前缀、清单及[条件写入](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html)，不能依赖目录重命名。恢复者只信已验证并发布的版本。

**最后算一笔账。** 每 200 步保存 600 GiB，目标每步 0.25 秒，持续排空至少要 12 GiB/s。若远端只有 8 GiB/s，每个周期会多积压 200 GiB。增加本地 NVMe 容量只能推迟耗尽。分别打点提交阻塞、本地完成、远端发布和首次恢复成功，观察保存窗口内的输入等待与训练步时。若输入先变慢，再出现别的 rank 等归约，限速后台上传或分离读写路径后重复同一批次，才能判断开头的猜测是否站得住。
