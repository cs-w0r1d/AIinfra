"""Single-thread CPU attention experiment. Run with PyTorch 2.8+ and Python 3.11+.

All tensors have layout [batch, heads, tokens, head_dim]. Causal queries
represent a suffix of the key sequence, including the current token.
"""

import argparse
import json
import math
import platform
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention


def visible(nq, nk):
    """True means visible. Query i occupies absolute position nk - nq + i."""
    return torch.arange(nk)[None, :] <= (nk - nq + torch.arange(nq))[:, None]


def materialize(q, k, v, causal):
    scores = q @ k.transpose(-1, -2)
    scores.mul_(1 / math.sqrt(q.size(-1)))
    if causal:
        scores.masked_fill_(~visible(q.size(-2), k.size(-2)), -math.inf)
    return scores.softmax(dim=-1) @ v


def online(q, k, v, causal, tile):
    """Eager Python loops, both Q and KV blocked. Inference only."""
    nq, d = q.shape[-2:]
    nk = k.size(-2)
    scale = 1 / math.sqrt(d)
    result = torch.empty_like(q)
    for i in range(0, nq, tile):
        qi = q[..., i:i + tile, :]
        rows = qi.size(-2)
        first = nk - nq + i
        stop = first + rows if causal else nk
        m = q.new_full((*qi.shape[:-1], 1), -math.inf)
        denom = torch.zeros_like(m)
        acc = torch.zeros_like(qi)
        for j in range(0, stop, tile):
            end = min(j + tile, stop)
            s = qi @ k[..., j:end, :].transpose(-1, -2)
            s.mul_(scale)
            if causal and end - 1 > first:
                mask = torch.arange(j, end)[None, :] > (first + torch.arange(rows))[:, None]
                s.masked_fill_(mask, -math.inf)
            new_m = torch.maximum(m, s.amax(dim=-1, keepdim=True))
            alpha = (m - new_m).exp()
            weights = s.sub_(new_m).exp_()
            denom.mul_(alpha).add_(weights.sum(dim=-1, keepdim=True))
            acc.mul_(alpha).add_(weights @ v[..., j:end, :])
            m = new_m
        result[..., i:i + rows, :] = acc.div_(denom)
    return result


def sdpa(q, k, v, causal):
    nq, nk = q.size(-2), k.size(-2)
    # SDPA is_causal=True uses upper-left alignment for nonsquare matrices.
    # For a single final query, all the supplied keys are already visible.
    mask = visible(nq, nk) if causal and 1 < nq < nk else None
    return scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0,
                                        is_causal=causal and nq == nk)


def implementations(q, k, v, causal, tile):
    if q.size(-2) > k.size(-2):
        raise ValueError("suffix queries cannot outnumber keys")
    return {
        "materialize": lambda: materialize(q, k, v, causal),
        "online": lambda: online(q, k, v, causal, tile),
        "sdpa": lambda: sdpa(q, k, v, causal),
    }


def check(methods, ref):
    errors = {}
    for name, call in methods.items():
        y = call().double()
        torch.testing.assert_close(y, ref, rtol=2e-5, atol=3e-6, msg=lambda s: f"{name}: {s}")
        errors[name] = (y - ref).abs().max().item()
    return errors


def self_check():
    # Uniform scores give means with a known value, independent of the mask code.
    v = torch.arange(5.0).reshape(1, 1, 5, 1)
    k = torch.zeros_like(v)
    for nq, expected in [(1, [2.0]), (2, [1.5, 2.0]), (5, [0., .5, 1., 1.5, 2.])]:
        ref = torch.tensor(expected, dtype=torch.float64).reshape(1, 1, nq, 1)
        check(implementations(k[..., :nq, :], k, v, True, 3), ref)
    # Late maximum and large logits make an unshifted exponential overflow.
    q = torch.ones(1, 1, 1, 1)
    k = torch.tensor([1000., 1001.]).view(1, 1, 2, 1)
    v = torch.tensor([2., 6.]).view(1, 1, 2, 1)
    ref = torch.full_like(q, (2 + 6 * math.e) / (1 + math.e), dtype=torch.float64)
    check(implementations(q, k, v, False, 1), ref)


def profile_once(call):
    # An instrumented extra pass. Never mix these timings into the benchmark.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                profile_memory=True) as prof:
        output = call()
    events = prof.events()
    positive = [e.self_cpu_memory_usage for e in events if e.self_cpu_memory_usage > 0]
    calls = Counter(e.name for e in events if e.name.startswith("aten::"))
    return {
        "aten_events": sum(calls.values()),
        "bmm_calls": calls["aten::bmm"],
        "attention_ops": {k: v for k, v in calls.items() if "attention" in k},
        "sum_positive_self_cpu_bytes": sum(positive),
        "largest_positive_self_cpu_bytes": max(positive, default=0),
        "output_bytes": output.numel() * output.element_size(),
    }


def benchmark(case, nq, causal, args, rng):
    nk = args.length
    q, k, v = [torch.randn(1, 2, n, 64, dtype=torch.float32) for n in (nq, nk, nk)]
    methods = implementations(q, k, v, causal, args.tile)
    ref = materialize(q.double(), k.double(), v.double(), causal)
    errors = check(methods, ref)
    del ref
    order = list(methods)
    samples = {name: [] for name in order}
    rounds = []
    for r in range(-args.warmup, args.repeats):
        rng.shuffle(order)
        if r >= 0:
            rounds.append(order.copy())
        for name in order:
            call = methods[name]
            start = time.perf_counter_ns()
            result = call()
            elapsed_ns = time.perf_counter_ns() - start
            del result
            if r >= 0:
                samples[name].append(elapsed_ns)
    stats = {}
    for name, call in methods.items():
        us = [t / 1000 for t in samples[name]]
        q1, median, q3 = statistics.quantiles(us, n=4, method="inclusive")
        evidence = profile_once(call)
        stats[name] = {
            "max_abs_error": errors[name],
            "q1_us": q1, "median_us": median, "q3_us": q3,
            "samples_ns": samples[name], "profile": evidence,
        }
        print(f"{case:8} {name:12} {q1:9.1f} {median:9.1f} {q3:9.1f}"
              f"  {errors[name]:.2e}  {evidence['bmm_calls']:4d}"
              f"  {evidence['sum_positive_self_cpu_bytes'] / 1024:9.1f}")
    return {"case": case, "q_tokens": nq, "kv_tokens": nk, "causal": causal,
            "round_order": rounds, "methods": stats}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=513, help="KV length, 1..2048")
    parser.add_argument("--tile", type=int, default=64, help="Q and KV tile size")
    parser.add_argument("--repeats", type=int, default=31, help="measured rounds (>=5)")
    parser.add_argument("--warmup", type=int, default=5, help="untimed rounds (>=1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=Path, help="write raw samples and summaries")
    args = parser.parse_args()
    if not 1 <= args.length <= 2048 or args.tile < 1 or args.repeats < 5 or args.warmup < 1:
        parser.error("require 1<=length<=2048, tile>=1, repeats>=5, warmup>=1")
    if math.ceil(args.length / args.tile) > 32:
        parser.error("use at most 32 tiles per axis to bound CPU profiler memory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    self_check()
    print("case     method           Q1_us median_us     Q3_us   max_err   bmm   sum+_KiB")
    cases = [benchmark(case, nq, causal, args, rng) for case, nq, causal in (
        ("prefill", args.length, True), ("dense", args.length, False), ("decode", 1, True))]
    report = {
        "environment": {"torch": str(torch.__version__), "python": platform.python_version(),
                        "machine": platform.machine(), "device": "cpu", "dtype": "float32",
                        "intraop_threads": torch.get_num_threads(),
                        "interop_threads": torch.get_num_interop_threads()},
        "settings": {"batch": 1, "heads": 2, "head_dim": 64, "tile": args.tile,
                     "seed": args.seed, "warmup": args.warmup, "repeats": args.repeats},
        "measurement": "perf_counter_ns, one call per method per shuffled round, inclusive quartiles",
        "memory": "Separate CPU profiler pass. Positive per-event net self bytes, not peak RSS.",
        "cases": cases,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("PASS: CPU outputs agree with analytic cases and FP64 references.")


if __name__ == "__main__":
    main()
