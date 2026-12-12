"""Shared single-device model setup. Keep optional dependencies out of --help."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return value


def model_args(parser):
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="Hugging Face 模型名或本地 Qwen2.5 Instruct 快照目录")
    parser.add_argument("--revision", default="main", help="远端模型的分支或提交号")
    parser.add_argument("--cpu-smoke", action="store_true",
                        help="仅供本地小模型验证接口，用 CPU FP32 计算，不能代表显卡结果")


def setup(args):
    import torch
    from transformers import AutoConfig, AutoTokenizer

    local = Path(args.model).is_dir()
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise SystemExit("请用单进程 python 运行，不要使用 torchrun。")
    if args.cpu_smoke:
        if not local:
            raise SystemExit("--cpu-smoke 必须指定 --model 本地小模型目录。")
        device, dtype = "cpu", torch.float32
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise SystemExit("需要支持原生 BF16 的 CUDA 显卡，请先检查 PyTorch 与驱动。")
        if torch.cuda.device_count() != 1:
            raise SystemExit("请先用 CUDA_VISIBLE_DEVICES 选择一张显卡。")
        device, dtype = "cuda:0", torch.bfloat16

    # Resolve a moving branch only once, including for the tokenizer and both models.
    revision = None
    if not local:
        config = AutoConfig.from_pretrained(args.model, revision=args.revision)
        revision = config._commit_hash
        if not revision:
            raise RuntimeError("没有解析出远端模型提交号")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("需要有 chat_template 和 EOS 的指令模型")
    packages = ("torch", "transformers", "peft", "trl", "bitsandbytes", "datasets", "accelerate")
    info = dict(model=args.model, revision=revision, device=device, compute=str(dtype),
                gpu=None if args.cpu_smoke else torch.cuda.get_device_name(0),
                cuda=torch.version.cuda, packages={p: version(p) for p in packages})
    return tokenizer, info


def load_model(info, quantized):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = torch.float32 if info["device"] == "cpu" else torch.bfloat16
    quant = None
    if quantized:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        info["model"], revision=info["revision"], torch_dtype=dtype, device_map={"": info["device"]},
        quantization_config=quant, attn_implementation="sdpa", use_safetensors=True,
    )
    if bool(getattr(model, "is_loaded_in_4bit", False)) != quantized:
        raise RuntimeError("量化状态与预期不符，请从原始浮点模型开始")
    return model


def chat(tokenizer, text):
    return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                         tokenize=False, add_generation_prompt=True)
