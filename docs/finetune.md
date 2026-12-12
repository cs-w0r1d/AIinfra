# 单卡实战｜从 QLoRA 微调到量化回归评测

> **30 秒直觉卡**　试改教材时只替换少量勘误页，再让同一批读者重做同一套题。
>
> **核心问题**　怎样验证适配器确实更新，并分开测量量化的质量与时延代价？
>
> **先修清单**　□ 低秩适配　□ 奖励与优势
>
> [统计约定](glossary.md) · [LLM · 监督微调](https://github.com/cs-w0r1d/LLM/blob/main/docs/03-01-sft.md) · [LLM · 组内优势](https://github.com/cs-w0r1d/LLM/blob/main/docs/03-07-grpo.md)

“GRPO 训练损失接近零，模型一定没学到东西。” “量化前后都答对 180 题，质量肯定没变。” 这两句都可以用一份实验记录推翻。第一句要查参数是否真的改变，第二句需要逐题配对。

这里有两项独立实验。**实验 4** 让同一份 LoRA 适配器先模仿示范，再从自己生成的回答中学习。**实验 5** 在同一份原始基座上比较 BF16 与 NF4 的判题质量和速度。隔开这两个变量，才知道回归来自哪一步。先读[第 5 周量化](05.md)、[QLoRA 论文课](paper12.md)和[第 6 周的概率与梯度](06.md)。

## [核心直觉] 1. 先用标准库检查实验契约

在仓库根目录执行。帮助和测试都不下载模型，也不需要显卡。

```bash
python3 -B gpu_labs/finetune.py --help
python3 -B gpu_labs/evaluate.py --help
python3 -B -m unittest discover -s tests -p test_gpu_training.py -v
```

测试覆盖两阶段题目隔离、奖励函数、候选 token 边界、文件校验和配对统计。若只想在本机检查框架接口，文末有可选的 CPU 小模型。本文没有附带消费卡跑分或预训练模型涨分结论。

## [核心直觉] 2. 准备单卡环境

以 Linux x86-64、Python 3.12、一张支持原生 BF16 的 24 GB NVIDIA 显卡为目标。下面选用 PyTorch 2.8.0 的 CUDA 12.8 wheel，先按[官方安装表](https://pytorch.org/get-started/previous-versions/)确认驱动与显卡兼容。与 vLLM 分开建环境，避免它们改写彼此的依赖。请申请单卡任务，保留调度器分配的设备编号。仅在独占机器上未设置设备掩码时，示例才默认选 0 号卡。

```bash
python3.12 -m venv .venv-rl
. .venv-rl/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.55.4 peft==0.17.1 trl==0.22.2 \
  bitsandbytes==0.47.0 accelerate==1.10.1 datasets==4.0.0
python -m pip check
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported(including_emulation=False))'
```

默认从 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 获取浮点 safetensors 和 tokenizer。第一次运行需联网并有数 GB 缓存空间。脚本先解析远端提交号，再用同一提交加载 tokenizer 和模型。记录报告里的 `environment.revision`，复跑时传 `--revision` 固定它。也可以给两条命令都传 `--model /path/to/snapshot`，使用已下载的完整本地快照。此时提交号由你记录，保持目录内容不变。不要传适配器目录或已经量化过的基座。

按 15 亿个参数粗算，若全部存 BF16 约 3 GB，若全存 4 位约 0.75 GB。实际还有未量化的嵌入和输出头、量化常数、适配器、优化器、激活和 CUDA 工作区。脚本限制回答长度、微批量和可训练层，评测一次只加载一个模型。显存紧张时先检查是否有残留服务，再看峰值在哪一阶段，缩短步数通常省时间却不降低单步峰值。

## [数学推导 / 源码机制] 3. 实验 4，在 NF4 基座上连续做 SFT 和 GRPO

```bash
python gpu_labs/finetune.py --out runs/qlora
```

[训练脚本](../gpu_labs/finetune.py)用固定种子抽取两位数乘法，按无序因子对去重，避免把交换两个乘数当成一道全新的题。SFT 题库 256 道，GRPO 题库 252 道，留出 4 道做固定的贪心生成探针。默认只训练少量步数，并未遍历整个题库。

|阶段|喂给模型什么|哪些量在变|验收看哪里|
|---|---|---|---|
|起点|固定的 4 道探针|未挂适配器，基座已经量化|报告的 `initial`|
|SFT，默认 12 步|每步 2 份正确示范，只对回答和 EOS 计损失|NF4 基座冻结，注意力 q、v 投影的 LoRA 可训练|`sft.log`、`sft.max_abs_update`、`sft.probe`|
|GRPO，默认 8 步|每步同一道题采样 4 份，最多生成 12 个 token|保留 SFT 适配器，换新的优化器，按组内优势更新|`grpo.log`、`grpo.max_abs_update`、`grpo.probe`|

**QLoRA 描述如何存权重、训练哪些参数。** 它可以贯穿两阶段。[加载函数](../gpu_labs/helper.py)用 bitsandbytes 的 NF4 和双重量化，GPU 上采用 BF16 计算。假设线性层原来是 4096 行、4096 列，LoRA 秩为 8，缩放参数为 16，则有效映射和可训练参数量为

$$
y = \operatorname{dequant}(W_{\mathrm{NF4}})x + \frac{16}{8}B A x,
\qquad
N_{\mathrm{adapter}}=8(4096+4096)=65{,}536.
$$

这里 A 先把 4096 维压到 8 维，B 再映回去。这个方阵仅为演算，实际 q、v 投影的行数可能不同。脚本会核对所有可训练参数的名字，并把实际数量写入 `trainable`。详见 [PEFT 量化指南](https://github.com/huggingface/peft/blob/v0.17.1/docs/source/developer_guides/quantization.md#L30-L75)与 [SFT 对 prompt 和 completion 的处理](https://github.com/huggingface/trl/blob/v0.22.2/trl/trainer/sft_trainer.py#L904-L967)。

### [数学推导 / 源码机制] 为什么四个回答不能都拿满分

假设正确乘积是 144。回答 `144` 得 1 分，格式正确但答案错误时，每一位相同可得四分之一再除以总位数，例如 `143` 得六分之一。混入解释、前导零或多个答案都记零。部分分只是缓解奖励稀疏的教学设计，最终判题仍按完整数字串完全匹配。应警惕模型学会猜高频数位却没有提高整题正确率。

令四个回答为 `144`、`999`、`888`、`777`，奖励为 1、0、0、0，均值为 0.25。这里显式设 `scale_rewards="group"`，按 [TRL 0.22.2 的实现](https://github.com/huggingface/trl/blob/v0.22.2/trl/trainer/grpo_trainer.py#L1395-L1419)使用样本标准差，分母是组大小减一。

$$
s = \sqrt{\frac{0.75^2+3\times0.25^2}{4-1}}=0.5,
\qquad A_i=\frac{r_i-0.25}{s+10^{-4}}.
$$

四个优势约为 1.4997、−0.4999、−0.4999、−0.4999。它们相加接近零，作用到不同 token 上的梯度仍可能不同。若四个回答全对或全错且同分，优势才全部为零。本实验显式选择 [GRPO 的按回答归约](https://github.com/huggingface/trl/blob/v0.22.2/trl/trainer/grpo_trainer.py#L1608-L1622)，不加参考模型 KL，采样温度为 1，关闭 top-k 和 top-p 截断。生成与更新在同一进程交替完成，跨卡发布见[强化学习系统](rlinfra.md)。

### [工程反例 / 排障深水区] 两个目录怎样证明它真的更新了

`runs/qlora/sft/` 和 `runs/qlora/grpo/` 分别保存适配器与 tokenizer，重新推理时还需要相同基座。输出目录必须是新路径。脚本在每阶段开始前保存可训练张量的副本，在结束后逐元素比较。

```bash
python - <<'PY'
import json
from pathlib import Path
d = json.loads(Path("runs/qlora/report.json").read_text())
for stage in ("sft", "grpo"):
    x = d[stage]
    print(stage, x["steps"], x["trainable"], x["max_abs_update"])
    print("exact", sum(row["exact"] for row in x["probe"]), "/", len(x["probe"]))
    for row in x["log"]:
        if "grad_norm" in row:
            print(row["step"], row["grad_norm"], row.get("frac_reward_zero_std"))
PY
```

- 两阶段都应有可训练参数。若 GRPO 的 `max_abs_update` 为零，先查每步 `frac_reward_zero_std` 和 `grad_norm`。全组同分时尝试增加题数或调整题目难度，保留失败报告。
- 若存在奖励差异却没有可训练参数，追踪 [TRL 的 4 位模型准备逻辑](https://github.com/huggingface/trl/blob/v0.22.2/trl/models/utils.py#L514-L564)。它在第二次初始化时可能再次调用 [PEFT 的冻结循环](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/utils/other.py#L140-L143)。因此脚本在两个 Trainer 初始化后均通过 [set_adapter](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/peft_model.py#L1410-L1434)重新启用同一份适配器。
- 有变化只能证明训练确实改了参数。4 道留出题足以发现输出格式突然崩坏，不能用来宣称数学能力提升。

## [数学推导 / 源码机制] 4. 实验 5，用相同的题、不同的精度查回归

```bash
python gpu_labs/evaluate.py --out runs/bbh.json
python gpu_labs/evaluate.py --reverse --out runs/bbh-reverse.json
```

[评测脚本](../gpu_labs/evaluate.py)使用 [BIG-Bench Hard 体育常识任务](https://github.com/suzgunmirac/BIG-Bench-Hard/blob/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh/sports_understanding.json)全部 250 题。脚本验证原文件 SHA-256，拒绝意外变动。离线时先在可联网的机器下载原文件，运行时传 `--data sports_understanding.json`。这些题只用于评测，避免用来训练或调量化参数。

每题询问一句体育描述是否合理。在相同聊天模板后附上小写回答要求，比较下一个 token 为 `no` 和 `yes` 的两个 logits。若完全相等按候选顺序取 `no`。先分别编码前缀和“前缀加候选”，核对前缀不变且每个答案恰好多出一个独立 token。若改成多 token 答案，必须用整个答案的条件对数概率重新设计评分。这个零样本二选一协议与论文中的思维链提示不同。原题里有 135 个 `no`，所以永远选 `no` 也能达到 54%。

### [数学推导 / 源码机制] 一张报告同时读三件事

|读哪个字段|如何解释|
|---|---|
|`results.baseline.accuracy`、`results.nf4.accuracy`|同一批题的准确率，各取 0 到 1|
|`paired.lost`、`paired.gained`|浮点答对而量化答错、浮点答错而量化答对的原始题号，下标从 0 开始|
|`paired.delta_pp`|量化相对浮点的百分点变化，正数表示量化多答对了题|
|`seconds`、`samples_per_s`、`paired.speed_ratio`|各轮总秒数、题数除以耗时中位数、NF4 相对浮点的吞吐倍数|
|`peak_allocated_bytes`|预热后重置峰值，含常驻模型和已放入显存的输入，仅计 PyTorch 分配器跟踪到的显存|

假设两边各答对 180 题，其中 10 题由对变错，另有 10 题由错变对。总准确率都为 72%，但有 20 题翻转，占全部题目的 8%。一题就占 0.4 个百分点，别把一两题变化外推成普遍规律。

$$
\Delta_{\mathrm{pp}}=100\frac{N_{\mathrm{gained}}-N_{\mathrm{lost}}}{N},
\qquad
S=\frac{Q_{\mathrm{NF4}}}{Q_{\mathrm{BF16}}}.
$$

这里 Q 以题每秒计。两次命令交换加载次序，比较报告中的基座版本、`inputs_sha256`、题数、GPU 和软件版本，排查热机或其它进程干扰。两种精度共用一次分词结果，batch 为 1，关闭 KV 缓存，只计算[最后一行词表分数](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/qwen2/modeling_qwen2.py#L458-L465)。每组先热身至多 5 题，再完整计时 3 轮，每轮前后同步 CUDA。预测不稳定时脚本终止并要求排查。

**计时范围是单请求预填充与二选一判分。** 包含 Python 发射开销，排除下载、加载、分词、输入搬运与结果回传。权重更小仍可能因为解量化和小批量内核开销而更慢。要回答长文本生成有多快，另做[服务压测](serving.md)，分别看首 token 与逐 token 延迟。

## [工程反例 / 排障深水区] 5. 可选，用 CPU 跑一次真实接口

这一步需要额外依赖，普通课程的标准库测试不受影响。Linux x86-64 上另建虚拟环境，沿用第 2 节版本，把 PyTorch 的安装源改为 `https://download.pytorch.org/whl/cpu`。下面生成一个单层随机 Qwen2 和只认识数字、极少数词的分词器。保留的特殊符号会在解码时跳过。**其准确率没有任务意义**，适合检查 NF4 加载、适配器训练、奖励回调、保存和配对计时能否走通。

```bash
python - <<'PY'
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
torch.manual_seed(2026)
extra = [f"<extra{i}>" for i in range(49)]
words = ["<pad>", "<unk>", "<eos>", "yes", "no", *"0123456789", *extra]
tok = Tokenizer(models.WordLevel(dict(zip(words, range(64))), unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=True)])
tok.decoder = decoders.Fuse()
tokenizer = PreTrainedTokenizerFast(
    model_input_names=["input_ids", "attention_mask"],
    tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>",
    additional_special_tokens=extra, chat_template="{{ messages[0]['content'] }}\n")
cfg = Qwen2Config(vocab_size=64, hidden_size=128, intermediate_size=256,
                  num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=256, eos_token_id=2, pad_token_id=0, bos_token_id=1)
tokenizer.save_pretrained("runs/tiny")
Qwen2ForCausalLM(cfg).save_pretrained("runs/tiny")
PY
python gpu_labs/finetune.py --cpu-smoke --model runs/tiny --seed 4 --out runs/tiny-train
python gpu_labs/evaluate.py --cpu-smoke --model runs/tiny --limit 8 --repeats 1 --out runs/tiny-bbh.json
```

CPU 模式要求显式指定本地模型，浮点基线为 FP32，显存指标为空。评测仍需获取 BBH 文件或传入 `--data`。用上面版本在 CPU 试跑时，种子 4 的两阶段参数都发生了变化。改用默认种子 42 和新目录，GRPO 八组内的奖励标准差都为零，脚本提示权重未改变。换平台可能采到不同回答，优先查自己的逐组日志。切回真实任务时去掉 `--cpu-smoke`，更换模型和输出路径。
