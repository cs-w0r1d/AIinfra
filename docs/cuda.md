# CUDA 真机选修｜三种矩阵转置的访存代价

**问题**：转置一个 FP32 矩阵，三个版本都只读一遍、写一遍，为什么耗时可能相差很大？用一次可复现的对照实验把全局内存的合并访问、共享内存的 bank 冲突和计时口径分开。

**前提**：读过[第一周](01.md)第 1、2 节，能使用有 NVIDIA 驱动、CUDA Toolkit 和兼容 C++ 编译器的 Linux 机器。预计 60–90 分钟。只需要一张 GPU，无需模型权重或 Python。源码在 [labs/transpose.cu](../labs/transpose.cu)。

> 本课程制作时的云机没有 nvcc 或可测的 NVIDIA GPU。已在临时 C++ 程序中把三版内核的索引循环分阶段串行模拟，8 种形状均与 CPU 参考一致。CUDA 编译、设备同步、性能计数器和实际速度仍待真机验证。以下命令为实验步骤，未填入虚构跑分。

## 1. 构建并先验证正确性

在仓库根目录执行。临时目录避免覆盖已有二进制，后续命令在同一个 shell 运行。

```bash
nvidia-smi
nvcc --version
workdir=$(mktemp -d)
bin="$workdir/transpose"
nvcc -O3 -lineinfo -std=c++17 -arch=native labs/transpose.cu -o "$bin"
"$bin" 1 1 20
"$bin" 31 33 20
"$bin" 33 65 20
"$bin"
```

若工具链不支持 `-arch=native`，改用该设备和工具链支持的目标，例如 A100 的 `-arch=sm_80`。有多张卡时先用 `CUDA_VISIBLE_DEVICES` 选定获准使用的卡，程序使用可见设备 0。参数依次是行、列、每批重复次数。默认 2051×3073、每批 30 次。每个维度上限为 65535×32，另受实际内存限制。

程序在 CPU 上生成固定种子的输入，显式计算 `ref[c*h+r] = input[r*w+c]`，每次测试结束逐元素检查最后一次输出。转置只搬运数据，所以用精确相等。预热后向输出填入全 1 比特的 NaN，若某个位置始终漏写，就无法通过检查。每次运行都应看到 `naive`、`shared`、`padded` 三行 `PASS`，任何失败先修正确性。微小矩阵仅用于边界检查，启动开销可能主导时间。

可选用 Compute Sanitizer 排查越界、共享内存读写冲突和同步问题。为了缩短工具检查时间，每批只跑一次。

```bash
compute-sanitizer --tool memcheck --error-exitcode 1 "$bin" 33 65 1
compute-sanitizer --tool racecheck --error-exitcode 1 "$bin" 33 65 1
compute-sanitizer --tool synccheck --error-exitcode 1 "$bin" 33 65 1
```

## 2. 跟踪一个 warp 的读写

给输入记作 h 行、w 列，输出为 w 行、h 列。每块 32×8 个线程负责 32×32 个元素。一个线程沿 y 方向处理 4 项，间隔 8 行。让同一个 warp 的 32 个线程具有同一个 ty，tx 从 0 到 31。

| 版本 | warp 的输入地址 | warp 的输出地址 | 想验证的假设 |
|---|---|---|---|
| `naive` | 连续 | 相邻线程相距 h 个 float | 分散写可能显著增加全局存储事务 |
| `tiled<0>` | 连续 | 连续 | 合并写改善，读共享内存时可能串行 |
| `tiled<1>` | 连续 | 连续 | 填充能减少共享内存 bank 冲突 |

**第一步，看 `naive`**。全局索引 x 随 tx 变化，读 `src[(y+j)*w+x]` 连续，写 `dst[x*h+y+j]` 却跨行。h 足够大时，32 次存储可能落在 32 个不同的 32 字节扇区。若 warp 写入连续且对齐的 128 字节，只需覆盖 4 个扇区。非对齐行首和尾块会改变这个数字。

**第二步，看 `tiled`**。先把输入按行读入共享内存，所有线程经过 `__syncthreads()`，再交换块的横纵坐标，从共享内存按列读出并沿输出行写入。位置 `tile[tx][ty+j]` 对应原矩阵行 `blockIdx.y*32+tx`、列 `blockIdx.x*32+ty+j`。写入条件恰好保证这两个坐标都有效。矩形转置后输出行宽为 h，不能继续用 w。边界线程也必须抵达同步点，某线程不负责有效输入，仍可能负责有效输出。

**第三步，解释为什么多一列有效**。按常见的 32 个 bank、每个 4 字节和单次 FP32 访问建模。若共享内存行跨度为 S 个 float，则固定列 c 的访问落到 `(tx*S+c) mod 32` 号 bank，省略共同的基址偏移。S=32 时，32 个不同地址都映到同一 bank，无法像同址读那样广播。S=33 时每个线程映到不同的 bank。每块只多分配 32×4=128 字节，但仍应检查是否跨过共享内存占用的分配阈值。

## 3. 基准与单位

先固定其它条件比较对齐和非对齐形状，再尝试显著大于 L2 的输入。最后一项约需 384 MiB 主机内存和 256 MiB 显存用于矩阵，另留运行时余量。

```bash
"$bin" 2048 3072 30
"$bin" 2051 3073 30
"$bin" 4096 8192 30
```

`measure` 先预热 5 次并同步，随后用同一默认流上的两个 CUDA Event 夹住一批连续启动。等待结束事件，读取间隔毫秒数并除以该批次数。共收集 7 批，取批均值的中位数。CPU 参考、主机与设备间拷贝、预热和输出校验都在区间外。对于极短 kernel，若 CPU 供给不足，事件间隔仍可能包含设备等待。

```text
有效字节数 = 2 × h × w × sizeof(float)
有效带宽 GB/s = 有效字节数 / (单次耗时 ms × 10^6)
相对加速比 = naive 单次耗时 / 当前版本单次耗时
```

例，2051×3073 需按逻辑读写 50,421,784 字节。假设某次耗时 0.100 ms，则得到约 504.22 GB/s。此处为算例。有效带宽只算对使用者有用的输入和输出，实际 DRAM 流量会受到缓存、内存事务和重复访问影响。比较程序打印的 L2 容量与工作集，若有效带宽高于 HBM 峰值，优先验证缓存命中和单位。

## 4. 用 Nsight 验证推断

先用 Nsight Systems 确认同一个进程中三组 kernel 的排列和空闲间隙。再用 Nsight Compute 做单内核采样。需要性能计数器访问权限，工具版本不同可用 `ncu --list-sections` 核对分区名。

```bash
nsys profile --trace=cuda -o "$workdir/timeline" "$bin" 2048 3072 1
nsys stats --report cuda_gpu_kern_sum "$workdir/timeline.nsys-rep"
for skip in 5 17 29; do
  ncu --kernel-name-base function --kernel-name 'regex:^(naive|tiled)' \
      --launch-skip "$skip" --launch-count 1 \
      --section MemoryWorkloadAnalysis --section SpeedOfLight \
      -o "$workdir/kernel-$skip" "$bin" 2048 3072 1
done
```

此处每批只重复 1 次，每版共启动 5+7=12 次，跳过匹配的 5、17、29 次分别选取各版本预热后的第一次。核对报告中的内核名、模板参数及 grid。调整批次数或预热后要重算偏移。若缺少图形界面，可用 `ncu --import "$workdir/kernel-17.ncu-rep" --page details` 查看。采集期间工具可能反复重放内核，计时采用不挂分析器的第 3 节结果。

- 对比 naive 与 shared 的全局写入扇区数和请求数。若每请求扇区数降低但时间改善很小，继续看共享内存读冲突。
- 对比 shared 与 padded 的 shared load bank conflicts 或额外 wavefront 数量。若冲突下降而耗时持平，检查是否已接近 DRAM 或 L2 吞吐上限。
- 若三版差距反常，记录设备占用、动态频率、缓存、矩阵尺寸与本机工具版本，重复独立进程并轮换测试顺序。不要依据单次排名下结论。

**交付**：填写下表，每个形状各一份。附最小可复现命令、GPU 型号、驱动、CUDA 版本、一项支持你判断的计数器、一项尚不能排除的解释。

| 版本 | CPU 对照 | ms/op | 有效 GB/s | 相对 naive 加速比 | 全局写扇区/请求 | 共享读冲突 |
|---|---|---:|---:|---:|---:|---:|
| naive | 待测 | — | — | 1 | — | 不适用 |
| shared | 待测 | — | — | — | — | — |
| padded | 待测 | — | — | — | — | — |

**面试追问**：将 `PAD` 从 1 改为 2 会怎样？按上述 FP32 模型，S=34 与 32 的最大公因数是 2，32 个线程映到 16 个 bank，每个 bank 有两个不同地址。可以用相同的对齐形状检查冲突计数。不同数据类型、向量化和访问粒度要重新推导。

对照阅读 [NVIDIA cuda-samples v12.8 的三种转置](https://github.com/NVIDIA/cuda-samples/blob/v12.8/Samples/6_Performance/transpose/transpose.cu#L120-L191)。上游示例这一段要求尺寸为 tile 整数倍，本实验额外处理边界。工具参考见 [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)、[Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。
