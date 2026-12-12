"""在同一个 NF4 基座上先做 SFT，再用 GRPO 继续更新同一个 LoRA 适配器。"""
import argparse
import gc
import json
import math
from pathlib import Path
import random
import re

if __package__:
    from . import helper
else:
    import helper


def examples(seed):
    """Distinct two-digit products by unordered operands, with a fixed held-out split."""
    pairs = [(a, b) for a in range(11, 100) for b in range(a, 100)]
    random.Random(seed).shuffle(pairs)
    rows = [(f"What is {a} x {b}? Reply with only the product as digits.", str(a * b))
            for a, b in pairs[:512]]
    return rows[:256], rows[256:-4], rows[-4:]


def score(text, answer):
    # A wrong but well-formed number earns at most 1/4 for matching digit positions.
    text = text.strip()
    if text == answer:
        return 1.0
    if len(text) != len(answer) or not re.fullmatch(r"[1-9][0-9]*", text):
        return 0.0
    return 0.25 * sum(x == y for x, y in zip(text, answer)) / len(answer)


def product_reward(completions, answer, **kwargs):
    return [score(text, gold) for text, gold in zip(completions, answer, strict=True)]


def probe(model, tokenizer, rows):
    import torch

    model.eval()
    results = []
    with torch.inference_mode():
        for question, gold in rows:
            prompt = helper.chat(tokenizer, question)
            ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    max_new_tokens=12, do_sample=False)
            text = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True).strip()
            results.append(dict(question=question, gold=gold, output=text, exact=(text == gold)))
    return results


def train_stage(trainer, tokenizer, held_out, path):
    """Check for a real adapter update, including the all-zero-advantage case."""
    model = trainer.model
    model.set_adapter("default")  # TRL 0.22.2 can freeze an existing 4-bit PEFT adapter.
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in k for k in trainable):
        raise RuntimeError("请检查 LoRA 是否启用，以及基座是否已冻结")
    before = {k: p.detach().cpu().clone() for k, p in trainable.items()}
    result = trainer.train()
    changes = [(p.detach().cpu() - before[k]).abs().max().item() for k, p in trainable.items()]
    if not math.isfinite(result.training_loss) or not all(map(math.isfinite, changes)):
        raise RuntimeError("训练出现非有限数值")
    delta = max(changes)
    if delta == 0:
        print(f"警告：{path.name} 权重未改变。请检查 grad_norm 和 frac_reward_zero_std。")
    trainer.save_model(str(path))
    return dict(steps=result.global_step, loss=result.training_loss,
                trainable=sum(p.numel() for p in trainable.values()), max_abs_update=delta,
                log=trainer.state.log_history, probe=probe(model, tokenizer, held_out))


def run(args):
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import GenerationConfig, set_seed
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    tokenizer, info = helper.setup(args)
    args.out.mkdir(parents=True, exist_ok=False)
    set_seed(args.seed)
    model = helper.load_model(info, quantized=True)
    # Do not inherit a model-specific top-p or repetition penalty in GRPO.
    model.generation_config = GenerationConfig(
        eos_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    sft_rows, grpo_rows, held_out = examples(args.seed)
    report = dict(environment=info, seed=args.seed, initial=probe(model, tokenizer, held_out))
    common = dict(seed=args.seed, use_cpu=args.cpu_smoke, bf16=not args.cpu_smoke, fp16=False,
                  optim="adamw_torch", weight_decay=0.0, gradient_checkpointing=False,
                  logging_steps=1, save_strategy="no", report_to="none")
    sft = SFTTrainer(
        model=model, processing_class=tokenizer,
        train_dataset=Dataset.from_list([dict(prompt=helper.chat(tokenizer, q), completion=a)
                                         for q, a in sft_rows]),
        peft_config=LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
                               target_modules=["q_proj", "v_proj"]),
        args=SFTConfig(**common, output_dir=str(args.out / "sft"), max_steps=args.sft_steps,
                       per_device_train_batch_size=2, learning_rate=2e-4,
                       max_length=128, completion_only_loss=True),
    )
    report["sft"] = train_stage(sft, tokenizer, held_out, args.out / "sft")
    policy = sft.model
    del sft
    gc.collect()  # Release SFT optimizer state. Do not merge or reinitialize the adapter.
    grpo = GRPOTrainer(
        model=policy, processing_class=tokenizer, reward_funcs=product_reward,
        train_dataset=Dataset.from_list([dict(prompt=helper.chat(tokenizer, q), answer=a)
                                         for q, a in grpo_rows]),
        args=GRPOConfig(**common, output_dir=str(args.out / "grpo"), max_steps=args.grpo_steps,
                        per_device_train_batch_size=4, num_generations=4, learning_rate=1e-5,
                        max_prompt_length=128, max_completion_length=12, remove_unused_columns=False,
                        temperature=1.0, top_p=1.0, top_k=0, beta=0.0, loss_type="grpo",
                        scale_rewards="group", use_vllm=False),
    )
    report["grpo"] = train_stage(grpo, tokenizer, held_out, args.out / "grpo")
    output = args.out / "report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    helper.model_args(parser)
    parser.add_argument("--sft-steps", type=helper.positive, default=12)
    parser.add_argument("--grpo-steps", type=helper.positive, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/qlora"), help="使用新目录，保留两版适配器和报告")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("输出目录已存在，请指定新的 --out。")
    run(args)


if __name__ == "__main__":
    main()
