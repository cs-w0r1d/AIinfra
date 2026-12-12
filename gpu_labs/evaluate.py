"""对同一组 BBH 体育常识题，配对比较浮点和 NF4 的准确率、预填充判分速度。"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
import time
from urllib.request import urlopen

if __package__:
    from . import helper
else:
    import helper

DATA_URL = ("https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/"
            "9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh/sports_understanding.json")
DATA_SHA256 = "63ca262858f6176864515cd8cf53cdaa40839ebecc155b726d77930855d167bf"
LABELS = ("no", "yes")


def questions(path, limit):
    if path is None:
        with urlopen(DATA_URL, timeout=30) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError("BBH 文件校验失败，请按文档下载原始 JSON")
    rows = json.loads(raw)["examples"]
    if not 1 <= limit <= len(rows):
        raise ValueError(f"--limit 需在 1 到 {len(rows)} 之间")
    return rows[:limit]


def encode_question(tokenizer, question):
    prompt = helper.chat(tokenizer, question + "\nReply with only yes or no in lowercase.")
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    choices = []
    for label in LABELS:
        full = tokenizer.encode(prompt + label, add_special_tokens=False)
        if full[:-1] != prefix:
            raise ValueError("答案未形成独立的一个 token，不能用末行 logits 比较")
        choices.append(full[-1])
    if choices[0] == choices[1] or tokenizer.unk_token_id in choices:
        raise ValueError("yes/no 不能映射为同一 token 或未知 token")
    return prefix, choices


def compare(gold, baseline, nf4):
    lost, gained = [], []
    for i, (truth, a, b) in enumerate(zip(gold, baseline, nf4, strict=True)):
        if truth == a and truth != b:
            lost.append(i)
        if truth != a and truth == b:
            gained.append(i)
    return dict(lost=lost, gained=gained, delta_pp=100 * (len(gained) - len(lost)) / len(gold))


def measure(info, inputs, quantized, repeats):
    import torch

    device = info["device"]
    model = helper.load_model(info, quantized).eval()
    batch = [(torch.tensor([ids], device=device), torch.tensor(choices, device=device))
             for ids, choices in inputs]
    predictions = torch.empty(len(batch), device=device, dtype=torch.long)

    def synchronize():
        if device != "cpu":
            torch.cuda.synchronize()

    def forward(examples):
        for i, (ids, choices) in enumerate(examples):
            output = model(input_ids=ids, use_cache=False, logits_to_keep=1)
            predictions[i] = output.logits[0, -1].index_select(0, choices).argmax()

    durations = []
    labels = None
    with torch.inference_mode():
        forward(batch[:5])
        synchronize()
        if device != "cpu":
            torch.cuda.reset_peak_memory_stats()
        for _ in range(repeats):
            synchronize()
            start = time.perf_counter()
            forward(batch)
            synchronize()
            durations.append(time.perf_counter() - start)
            current = [LABELS[i] for i in predictions.tolist()]
            if labels is not None and current != labels:
                raise RuntimeError("同一配置重复判分不稳定，请先查数值差异")
            labels = current
    peak = None if device == "cpu" else torch.cuda.max_memory_allocated()
    return dict(predictions=labels, seconds=durations, samples_per_s=len(batch) / median(durations),
                peak_allocated_bytes=peak)


def run(args):
    import torch

    rows = questions(args.data, args.limit)
    tokenizer, info = helper.setup(args)
    inputs = [encode_question(tokenizer, row["input"]) for row in rows]
    gold = [row["target"] for row in rows]
    order = ["nf4", "baseline"] if args.reverse else ["baseline", "nf4"]
    results = {}
    for name in order:
        stats = measure(info, inputs, name == "nf4", args.repeats)
        stats["accuracy"] = sum(a == b for a, b in zip(gold, stats["predictions"], strict=True)) / len(rows)
        results[name] = stats
        print(name, "accuracy", stats["accuracy"], "samples/s", stats["samples_per_s"])
        gc.collect()
        if not args.cpu_smoke:
            torch.cuda.empty_cache()
    baseline, nf4 = results["baseline"], results["nf4"]
    paired = compare(gold, baseline["predictions"], nf4["predictions"])
    paired["speed_ratio"] = nf4["samples_per_s"] / baseline["samples_per_s"]
    print(paired)
    report = dict(environment=info, url=DATA_URL, sha256=DATA_SHA256, n=len(gold), gold=gold,
                  order=order, batch_size=1, warmup=min(5, len(rows)), results=results, paired=paired,
                  input_tokens=sum(len(ids) for ids, _ in inputs),
                  inputs_sha256=hashlib.sha256(json.dumps(inputs).encode()).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
    print(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    helper.model_args(parser)
    parser.add_argument("--data", type=Path, help="已下载的 BBH sports_understanding.json 原文件")
    parser.add_argument("--limit", type=helper.positive, default=250, help="取前 N 题，默认全 250 题")
    parser.add_argument("--repeats", type=helper.positive, default=3, help="每组完整计时轮数")
    parser.add_argument("--reverse", action="store_true", help="先测 NF4，再测浮点")
    parser.add_argument("--out", type=Path, default=Path("runs/bbh.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("报告已存在，请指定新的 --out。")
    run(args)


if __name__ == "__main__":
    main()
