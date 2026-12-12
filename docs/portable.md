# 部署选型｜从单卡引擎到异构加速器

> **30 秒直觉卡**　把菜谱带到另一间厨房，原料相同，锅具和火力也会改变结果。
>
> **核心问题**　换引擎或芯片时，怎样分开验证语义、算子支持与性能？
>
> **先修清单**　□ 权重格式　□ 推理指标
>
> [推理压测](serving.md) · [LLM · 视觉语言](https://github.com/cs-w0r1d/LLM/blob/main/docs/04-04-vlm.md) · [LLM · 多模态序列](https://github.com/cs-w0r1d/LLM/blob/main/docs/04-06-omni.md)

一个离线问答助手准备同时部署在机房和随身设备上。机房允许多条请求合批，手机上通常只有一位用户，还要给操作系统、屏幕和其它应用留出余量。同一模型在两处该用什么证据验收？

先用[第 4 周](04.md)算 KV，用[第 5 周](05.md)看量化误差，再参考[单卡实战](serving.md)统一计时。本节是按上游源码与文档设计的可选部署实验。设备命令和第三方库样例需在对应环境验证，表中的算例均为推算。

## [核心直觉] 1. 先把可移植的部分写下来

|要固定的条件|可以随平台替换的实现|对账时留下什么|
|---|---|---|
|模型版本、对话模板、BOS/EOS、采样规则|权重容器、分词库、聊天入口|同一组原文及其 token ID、停止位置、模型与分词器摘要|
|张量形状、轴含义、掩码、位置编号、量化参数|融合内核、布局、图编译、分片策略|固定输入下的中间结果、最大误差、首个分叉位置|
|请求到达计划、输入和输出长度、延迟目标|批处理、缓存、设备调度、传输|每条的首段、完成、实际长度、拒绝与错误|
|任务正确性、内存和功耗限制|硬件、驱动、运行时、散热模式|分组正确率、峰值驻留、持续性能、每次成功任务能耗|

**常见混淆。** CUDA、ROCm 和 CANN 提供各自的设备软件栈。XLA 是可面向多种设备的编译器。TensorRT-LLM 和 llama.cpp 负责模型执行与服务。GGUF 是可携带张量与元数据的文件格式，里面可以放不同精度的权重。一次把底层设备、精度和服务引擎都换掉，只能比较两套完整方案。

## [核心直觉] 2. 机房路径，先分清批量和 KV 池

在配套的 NVIDIA 设备和独立 TensorRT-LLM 环境中，先按[官方快速开始](https://github.com/NVIDIA/TensorRT-LLM/blob/d9e28b2953b38d1cf93387950d1bfa5681bbe053/docs/source/quick-start-guide.md)确认支持的模型与版本。使用已有本地快照、空闲端口和可容纳模型的独占卡。以下按[该版命令入口](https://github.com/NVIDIA/TensorRT-LLM/blob/d9e28b2953b38d1cf93387950d1bfa5681bbe053/tensorrt_llm/commands/serve.py#L1307-L1375)使用 `trtllm-serve`，先让 `--help` 与本机版本对上。

```bash
MODEL=/absolute/path/to/supported-hf-snapshot
trtllm-serve --help
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" trtllm-serve "$MODEL" --host 127.0.0.1 --port 9010 \
  --tp_size 1 --max_batch_size 8 --max_seq_len 4096
```

另开终端核对 `curl --noproxy '*' -fsS http://127.0.0.1:9010/v1/models` 的模型 ID。若服务支持聊天、流式用量和该模型的模板，可以用 [stream_bench.py](../labs/stream_bench.py) 加 `--model 实际ID --port 9010 --requests 4 --concurrency 1` 核对协议。完成后用 Ctrl+C 停止自己的服务。保留版本、后端和启动日志。现代入口可直接接受受支持的模型目录，旧式 TensorRT 引擎文件另需核对构建配置、目标架构和兼容范围。

**想一想。** 最大批量设为 8，就一定能同时完成 8 条长请求吗？连续批处理会让完成的序列让出位置，每轮同时还受 token 预算和可用 KV 块限制。按每位置 128 KiB 估算，8 条各占 4,096 个位置就要 4 GiB KV。若可用池只有 3 GiB，且无共享、无卸载，最多放 6 条这样的完整历史。长短混合时应记录每轮活跃序列、等待长度、KV 水位与抢占，结合 [TensorRT-LLM 的块池与跨请求复用设计](https://github.com/NVIDIA/TensorRT-LLM/blob/d9e28b2953b38d1cf93387950d1bfa5681bbe053/docs/source/features/kvcache.md)检查缓存块何时可被驱逐。

先用一个共同支持的精度和相同输入测试，再只改变批量上限。即使两套引擎都提供 OpenAI 兼容 API，也要逐项验证用量、EOS、缓存统计和到达计划。[单卡客户端](../gpu_labs/serve_bench.py)依赖 vLLM 的 `cache_salt` 和 `cached_tokens` 扩展，不能把缺失字段自动补零。闭环冒烟测试同样不能代替开放环容量测试。

## [核心直觉] 3. 端侧路径，先问内存和持续功耗

假设 70 亿参数全部只用 4 bit，裸权重下界约 3.26 GiB。再给每个位置留 128 KiB KV，单会话 4,096 个位置就多占 0.5 GiB。还得加入分组比例因子、保留高精度的张量、工作区和应用开销。4 GiB 的设备很可能在加载或长对话时失败。映射文件的大小、虚拟地址空间和实际驻留内存各回答不同问题。统一内存设备尤其要避免把 CPU 与 GPU 可见的同一份内存加两次。

从小模型起步。准备获准使用、来源和量化版本明确的 1B 至 3B 指令模型 GGUF。在同一份 [llama.cpp 源码](https://github.com/ggml-org/llama.cpp/blob/a96a04da020c5ca9bc881d9752d67d409436295a/docs/build.md)根目录执行下面的 Linux CPU 示例。构建和实测时记录提交号、构建选项、线程数与模型摘要。

```bash
GGUF=/absolute/path/to/instruct-q4_k_m.gguf
git rev-parse HEAD
sha256sum "$GGUF"
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
cmake --build build-cpu --config Release -j 4 --target llama-bench llama-server
build-cpu/bin/llama-bench -m "$GGUF" -ngl 0 -t 4 -p 512 -n 128 -r 5 -o json
build-cpu/bin/llama-bench -m "$GGUF" -ngl 0 -t 4 -p 0 -n 128 -d 0,1024 -r 5 -o json
build-cpu/bin/llama-server -m "$GGUF" -ngl 0 -t 4 -c 2048 -np 1 \
  --alias edge --host 127.0.0.1 --port 9011
```

[llama-bench](https://github.com/ggml-org/llama.cpp/blob/a96a04da020c5ca9bc881d9752d67d409436295a/tools/llama-bench/README.md) 第一条分别给提示处理 pp512 与解码 tg128，两项默认独立测量。第二条固定生成 128 个 token，比较起始历史深度 0 和 1,024。要测一次先读再写的组合，可用 `-p 0 -n 0 -pg 512,128`。这些速度没有包括分词、采样和 HTTP。再通过[本机服务](https://github.com/ggml-org/llama.cpp/blob/a96a04da020c5ca9bc881d9752d67d409436295a/tools/server/README.md)核对模板、首段和完整回复，结束后停止进程。

**再动一个旋钮。** 在支持的设备上另建 Metal、Vulkan 或 CUDA 后端的构建，固定同一构建和 GGUF，在其上比较 `-ngl 0` 和 `-ngl 8`。查日志核对实际卸载层数、KV 落点和工作区。跨设备拷贝、同步开销或系统内存带宽争用都可能抵消计算加速。拿另一种量化再跑属于下一轮实验。

**移到手机。** 参考[官方 Android 示例](https://github.com/ggml-org/llama.cpp/blob/a96a04da020c5ca9bc881d9752d67d409436295a/docs/android.md)，在 Android Studio 打开 `examples/llama.android`。检查目标 ABI，先将同一 GGUF 放入应用私有目录，记录加载、模板处理、首次可见文本和取消生成后的内存。固定屏幕亮度、电源模式和环境温度，用同一任务集比较冷启动、预热后和连续运行十分钟末段的延迟。同步记录温度、降频、系统终止和内存压力。若有功率表，约定使用整机读数或扣除同状态空闲功率，失败尝试的能耗也计入分子。

$$
E_{\mathrm{per\ success}}
= \frac{\sum_i P_i\,\Delta t_i}{N_{\mathrm{successful}}}
$$

例如 60 秒平均整机 5 W，做对 10 条，每条 30 J。若事先约定扣除 2 W 空闲功耗，同一轮的增量能耗是每条 18 J。两列分开报告。零成功时没有可定义的每成功任务能耗。

## [数学推导 / 源码机制] 4. TPU 与 XLA，为什么只多一个位置就要重等

以 JAX 为例。Python 函数经过追踪、降低到编译器表示，再由 [XLA](https://github.com/openxla/xla/blob/4816cb78777b6f51c56cd2a6de83ca86c7b4f25a/docs/architecture.md)优化并生成目标设备可执行程序。TPU 的矩阵单元擅长规则的块状计算，[物理分块布局](https://github.com/openxla/xla/blob/4816cb78777b6f51c56cd2a6de83ca86c7b4f25a/docs/tiled_layout.md)会影响填充与访存。常用 `jax.jit` 路径里，输入形状、类型和静态参数等改变都可能触发新的编译。试在已有 JAX 环境运行，CPU 也能观察编译行为。只有输出设备确为 TPU，结果才可归到 TPU。

```python
import time
import jax
import jax.numpy as jnp

print(jax.devices())
jax.config.update("jax_log_compiles", True)

@jax.jit
def project(x, w):
    return x @ w

w = jnp.ones((1024, 1024), dtype=jnp.bfloat16).block_until_ready()
for length in (256, 256, 257, 256):
    x = jnp.ones((length, 1024), dtype=w.dtype).block_until_ready()
    start = time.perf_counter()
    y = project(x, w).block_until_ready()
    print(length, time.perf_counter() - start, y.shape, float(y[0, 0]))
```

只读 `project` 的编译日志，和创建输入的其它编译分开。预期每个输出元素为 1,024。首轮含跟踪、编译或缓存读取，重复同形状时才更接近稳态。[异步派发](https://github.com/jax-ml/jax/blob/afbde74709b8bdfa4fc38b5b8a6de55a3f0413d7/docs/async_dispatch.rst)使缺少 `block_until_ready` 的计时很容易只量到提交时间。参照 [JIT 缓存说明](https://github.com/jax-ml/jax/blob/afbde74709b8bdfa4fc38b5b8a6de55a3f0413d7/docs/jit-compilation.md)，不要在每次循环里重新创建被编译的函数。

**分桶练习。** 四条输入长度 129、255、257、511，合计 1,152 个有效位置。全补到 512 占 2,048 个槽，有效率 56.25%。改分两桶，前两条补到 256，后两条补到 512，只占 1,536 个槽，有效率 75%。多一套形状可能增加编译、缓存和等待凑批成本。按有效位置计数也没有反映注意力的二次工作量。分别记录编译次数、稳态时延和端到端 P95，并用掩码与 position ID 测试填充前后输出。多设备再检查网格上张量各轴如何分片，查 HLO 中新增的 all-gather、all-reduce 或重排。

## [工程反例 / 排障深水区] 5. ROCm 与国产算力，先迁移一个算子

|环节|AMD GPU|国产加速器示例，昇腾 NPU|
|---|---|---|
|先配套再安装|[ROCm 兼容矩阵](https://github.com/ROCm/ROCm/blob/63fd8390bf645ae3c0c715537025137127f892e3/docs/compatibility/compatibility-matrix.rst)核对 GPU、内核、运行时和 PyTorch wheel|[TorchNPU 版本配套](https://github.com/Ascend/pytorch/blob/12323a35d05ae9b20c8ca1c9051ea4641bca1148/COMPATIBILITY.md)核对固件、驱动、CANN、PyTorch 和 torch_npu|
|框架与自定义算子|[PyTorch HIP 语义](https://github.com/pytorch/pytorch/blob/v2.8.0/docs/source/notes/hip.rst)复用 `torch.cuda`，检查 `torch.version.hip`。CUDA 专用扩展另查 HIP 适配、线程束宽度与指令支持|[torch_npu](https://github.com/Ascend/pytorch/blob/12323a35d05ae9b20c8ca1c9051ea4641bca1148/README.zh.md) 注册设备，检查原生算子和布局支持，必要时再开发 Ascend C 内核|
|通信与服务|核对 [RCCL](https://github.com/ROCm/rocm-systems/blob/5c7464188b1677b234560d168d3d008140967c71/projects/rccl/README.md) 拓扑与归约，查 [vLLM ROCm 安装支持](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/installation/gpu.rocm.inc.md)|多卡先测 HCCL，按 [vLLM Ascend 插件版本](https://github.com/vllm-project/vllm-ascend/tree/v0.30.0/docs/source/user_guide/support_matrix)选配引擎，逐项核对量化、分页注意力与图模式|

在两套独立环境里各跑一次下面的 RMSNorm 检查。显式选定目标设备，缺少目标后端时停止。测试宽度 1,025 可暴露按整块加载时漏掉最后一列的问题。CPU 参考保持 FP32，归约沿最后一维，权重取全一。此处的容差只是教学起点。

```python
import torch

target = "rocm"  # 昇腾环境改为 "ascend"
if target == "ascend":
    import torch_npu
    assert torch.npu.is_available()
    device, synchronize = "npu:0", torch.npu.synchronize
elif target == "rocm":
    assert torch.version.hip and torch.cuda.is_available()
    device, synchronize = "cuda:0", torch.cuda.synchronize
else:
    raise ValueError(target)

x = torch.linspace(-1, 1, 3 * 1025).reshape(3, 1025)
x[0].zero_()
ref = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
y = torch.nn.functional.rms_norm(x.to(device), (1025,), eps=1e-6)
synchronize()
print(y.device, (y.cpu() - ref).abs().amax().item())
torch.testing.assert_close(y.cpu(), ref, rtol=1e-5, atol=1e-6)
```

设备输出正确还需检查执行位置。用对应平台的跟踪工具核对归约是否在设备上、是否夹着主机拷贝、布局转换或逐算子同步。若接口缺失，先在目标设备上逐项执行参考表达式，得到能对账的基础实现，再替换成支持的融合内核。改低精度时另建误差预算，参考也要读入相同的舍入后输入。其它国产设备需重查其框架插件、算子库、通信库和服务能力，不能套用上述设备名。

**验收作业。** 选一个原平台和一个目标平台。先过零行、奇数宽度、长序列边界与固定前缀测试，再过[逐层对账](parity.md)、多卡小张量归约和开放环回放。若算子快了 20%，服务 P95 却上升，沿请求时间线定位首次编译、队列、格式转换、通信或内存回收。提交最早分叉点、一次只改一个因素的复测和退回已验证配置的条件。没有目标卡时，只交容量计算、兼容项与待验证假设。
