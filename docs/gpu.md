# 可选实战｜租卡前先选一个要验证的判断

> **30 秒直觉卡**　预约实验室前先用替代材料演练一次，进场后才知道该记录哪几个读数。
>
> **核心问题**　手里的硬件能验证哪个假设，还缺什么证据？
>
> **先修清单**　□ 终端　□ 隔离环境

假设你只有一晚的机时，先写下一句话。例如“把前缀缓存打开后，短请求首段会更快”。再写出哪组数据能推翻它。只做一条路线也能交出完整实验。**八周主线可在 CPU 完成，以下五项没有随课提供的 GPU 实测成绩。**

## [核心直觉] 1. 按手里的设备选路线

|想解决的问题|真机条件|本课已经验证到哪里|
|---|---|---|
|① 融合或分块能否提速|单张支持对应 Triton 构建的 NVIDIA 卡|CPU 解释执行核对数值，SM80、90、100 离线编译|
|② 少一次通信能否缩短训练步|同机两张可见 NVIDIA 卡，NCCL、CUPTI|两个 CPU 进程实跑 FSDP2、Gloo、异步断点重放和 Kineto 采集|
|③ 7B 服务先调缓存还是预算|单张原生 BF16 卡，建议从 24 GiB 起|本机 HTTP 模拟服务验证投放、流式协议和缓存计数|
|④ 小模型训练是否真的改了权重|单张原生 BF16 卡，支持 bitsandbytes NF4|CPU 上用随机初始化的微型 Qwen2 跑通 SFT 与 GRPO|
|⑤ 量化后丢了哪些题|沿用④的环境，逐个加载两种精度|微型随机模型在 CPU 上完成 BBH 体育常识 250 题的 FP32 与 NF4 配对判分|

单卡可从①开始，再按方向选③或④⑤。②的双进程 CPU 路线也能验证收集次数。**不要在一张卡上挤两个 NCCL 进程来代替双卡。** 显存预算还要计入激活、缓存、运行时和工作区。FP8 练习另查芯片与配方支持，显存容量无法回答这个问题。

## [核心直觉] 2. 开机前先过一遍入口

在仓库根目录运行，只用 Python 3.11+ 标准库即可查看参数并完成模拟服务自检。实际实验跟随各讲义建立独立环境。Triton、FSDP2、vLLM 和后训练使用的软件版本不同。

```bash
for lab in triton_ops fp8_recipe fsdp2_profile kineto serve_bench finetune evaluate; do
  python3 -B "gpu_labs/$lab.py" --help || break
done
python3 -B gpu_labs/serve_bench.py --self-test
```

先准备获准使用的模型快照、数据和磁盘空间。拿到卡后用 `nvidia-smi` 核对型号、可用显存、驱动和占用，双卡再查 `nvidia-smi topo -m`。使用调度器分配的可见设备。给每组实验一个新输出目录，从最短测试开始。

下表每次只选一行。先按下一节链接装好并激活对应环境，确认当前目录下的输出路径尚不存在。③需要先按讲义启动关闭前缀缓存的 A 组服务。④⑤仅向进程暴露一张卡，默认会访问模型仓库。小样本只验证流程，正式测量用讲义的完整规模。

|路线|真机首次试跑|
|---|---|
|①| `python gpu_labs/triton_ops.py --rows 8 --cols 513 --batches 1 --iters 1` |
|②| `torchrun --standalone --nproc-per-node=2 gpu_labs/fsdp2_profile.py --out trial-fsdp` |
|③| `python gpu_labs/serve_bench.py --model lab --apc off --prefix cold --requests 4 --json trial-a.json` |
|④| `python gpu_labs/finetune.py --sft-steps 2 --grpo-steps 2 --out trial-train` |
|⑤| `python gpu_labs/evaluate.py --limit 8 --repeats 1 --out trial-bbh.json` |

## [数学推导 / 源码机制] 3. 每条路线交什么

**① [Triton 算子](hardware.md)**　用 [triton_ops.py](../gpu_labs/triton_ops.py) 的 `--interpret` 先查非整块尾列。上卡去掉该参数，从 Fused RMSNorm、Online Softmax 和二维分块矩阵乘中选一项与 PyTorch 对照。矩阵乘要加 `--op matmul`，固定形状再改 `--block`，核对理论强度和实测 TFLOP/s。交逐元素误差、交错计时的中位数和同一输入的 Nsight 时间线与计数器截图。若只能运行解释器，速度一栏留空。选做 [FP8 配方](../gpu_labs/fp8_recipe.py)，看输入尖峰之后的尺度和梯度。

**② [双卡通信](network.md)**　用 `torchrun` 拉起 [fsdp2_profile.py](../gpu_labs/fsdp2_profile.py)，默认与 `--keep` 各一轮。每轮核对两个 rank 均通过[断点重放](storage.md)。用 [kineto.py](../gpu_labs/kineto.py) 读主机区间，再按[火焰图排障](reliability.md)查看原始设备流。圈出一次下游计算真正等住的区间，区分调用次数和等待时长。

**③ [vLLM 服务](serving.md)**　先启动 Qwen2.5-7B-Instruct，再用 [serve_bench.py](../gpu_labs/serve_bench.py) 发开放环流量。组合两档预填充预算与前缀缓存开关，每组分冷、热两轮。交真实命中 token、长短请求各自的首段 P95、失败数和达标吞吐。换引擎前读[跨平台对照](portable.md)，先确认接口能报告哪些指标。

**④ [QLoRA 与 GRPO](finetune.md)**　[finetune.py](../gpu_labs/finetune.py) 默认用 Qwen2.5-1.5B-Instruct。保留两阶段适配器与 `report.json`，核对可训练参数、更新幅度和留出题输出。若奖励全同，追查零优势。要把生成独立部署，先读[训练与采样的权重同步](rlinfra.md)。

**⑤ [量化回归](finetune.md)**　[evaluate.py](../gpu_labs/evaluate.py) 比较同一原始模型的 BF16 与 NF4，默认不会载入④的适配器。用 `--reverse` 交换测量顺序复核。交改错、改对的题号，配对准确率变化、峰值分配字节和每秒判题数。这里测一次前向的二选一判分，无法推出长文本解码速度。

## [工程反例 / 排障深水区] 4. 别人怎样复核

每次保留一页记录和对应的原始输出。可以照下表填。

|记录|最低限度写清楚|
|---|---|
|环境|日期、卡型与数量、拓扑、驱动、软件版本、模型提交和数据摘要|
|对照|假设、唯一改变的变量、命令、种子、输入形状、精度、预热和重复次数|
|证据|正确性门槛、失败样本、计时边界与单位、原始日志和图中对应的事件|
|结论|支持或推翻预测的数字，尚未测试的条件，下一项能区分两种解释的对照|

保存结果时检查路径、身份标识、提示词和凭据，分享前脱敏。关闭自己启动的服务，确认文件已持久化，再按平台规则释放计费资源。
