"""Replay a fixed batch on a two-layer CPU Transformer. Requires PyTorch 2.8.

The oracle recomputes each unpadded prefix with an explicit triangular mask.
The candidate uses batched SDPA with a left-padded, append-only KV cache.
"""
import argparse
import json
import math
from pathlib import Path
import platform

import torch
from torch import nn
from torch.nn import functional as F


D, HEADS, VOCAB = 32, 4, 41
PROMPTS = [[3, 9, 6, 8], [1, 4], [7]]
RESPONSES = [[11, 5, 2, 14, 1], [4, 5, 4, 8, 2], [3, 2, 1, 3, 2]]
STAGES = ("embedding", "kv1", "block1", "kv2", "block2", "logits")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * D),
                                 nn.GELU(), nn.Linear(2 * D, D))

    def project(self, x):
        b, t, _ = x.shape
        packed = self.qkv(self.norm(x)).view(b, t, 3, HEADS, D // HEADS)
        return packed.permute(2, 0, 3, 1, 4).unbind(0)  # each [B, H, T, d]

    def finish(self, x, attention):
        y = x + self.out(attention.transpose(1, 2).reshape_as(x))
        return y + self.mlp(y)


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(VOCAB, D)
        self.position = nn.Embedding(32, D)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, VOCAB))

    def full(self, prefix):
        """Unpadded teacher: no SDPA, no cache reads, explicit causal mask."""
        ids = torch.tensor([prefix])
        t = len(prefix)
        x = self.token(ids) + self.position(torch.arange(t))
        states, kv = [x], []
        future = torch.ones(t, t, dtype=torch.bool).triu(1)
        for block in self.blocks:
            q, k, v = block.project(x)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
            weights = scores.masked_fill(future, -torch.inf).softmax(-1)
            x = block.finish(x, weights @ v)
            states.append(x)
            kv.append((k, v))
        return self.head(x), states, kv

    def cached(self, ids, valid, past, fault):
        """Batched prefill or append. valid covers both past and new keys."""
        n = ids.size(1)
        width = valid.size(1)
        offset = width - n
        pos = (valid.long().cumsum(-1) - 1).clamp_min(0)[:, -n:]
        if fault == "position":
            pos = torch.full_like(pos, offset)  # deliberate physical/logical mixup
        x = self.token(ids) + self.position(pos)
        states, kv = [x], []
        query_slots = torch.arange(offset, width)
        allowed = valid[:, None, None, :] & (torch.arange(width) <= query_slots[:, None])
        # Padded queries are never read. Give them one safe key to avoid empty rows.
        padding_self = (~valid[:, None, -n:, None]) & (torch.arange(width) == query_slots[:, None])
        allowed = allowed | padding_self
        for layer, block in enumerate(self.blocks):
            q, k, v = block.project(x)
            if past is not None:
                old_k, old_v = past[layer]
                if fault == "swap" and layer == 1:
                    order = torch.tensor([1, 0, 2])
                    old_k, old_v = old_k[order], old_v[order]
                k = torch.cat((old_k, k), dim=2)
                v = torch.cat((old_v, v), dim=2)
            mask = allowed
            if fault == "mask" and layer == 1:
                # Upper-left triangular submatrix ignores the cached query offset.
                # Apply it in logical coordinates so even short prompts keep one key.
                logical_key = valid.long().cumsum(-1) - 1
                mask = allowed & (logical_key[:, None, None, :] <= torch.arange(n)[:, None])
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.)
            x = block.finish(x, y)
            states.append(x)
            kv.append((k, v))
        return self.head(x), states, kv


def prefill(prefixes):
    width = max(map(len, prefixes))
    ids = torch.tensor([[0] * (width - len(p)) + p for p in prefixes])
    # The value 0 can be a real token. Validity is a function of length.
    valid = torch.arange(width)[None, :] >= width - torch.tensor(list(map(len, prefixes)))[:, None]
    return ids, valid


def maxdiff(x, y):
    require(x.shape == y.shape, f"shape mismatch: {x.shape} vs {y.shape}")
    value = (x - y).abs().max().item()
    require(math.isfinite(value), "non-finite activation")
    return value


def compare(teacher, student, valid, i, action, tol):
    """Measure only aligned live slots. A prefill checks *all* real queries."""
    ref_logits, ref_states, ref_kv = teacher
    logits, states, kv = student
    live = valid[i]
    newest = live[-logits.size(1):]
    n = int(newest.sum())
    errors = {"embedding": maxdiff(ref_states[0][0, -n:], states[0][i, newest])}
    for j in range(2):
        errors[f"kv{j+1}"] = max(maxdiff(ref[0], got[i, :, live, :])
                                 for ref, got in zip(ref_kv[j], kv[j], strict=True))
        errors[f"block{j+1}"] = maxdiff(ref_states[j+1][0, -n:], states[j+1][i, newest])
    errors["logits"] = maxdiff(ref_logits[0, -n:], logits[i, newest])
    first = next((s for s in STAGES if errors[s] > tol), None)
    p, q = [z.double().log_softmax(-1) for z in (ref_logits[0, -1], logits[i, -1])]
    kl = (p.exp() * (p - q)).sum().item()
    require(math.isfinite(kl) and kl >= -1e-12, "invalid KL")
    return dict(first_stage=first, max_abs=errors, kl_nats=max(kl, 0.),
                reference_top1=int(p.argmax()), cached_top1=int(q.argmax()),
                action_id=action, action_logprob_delta=(q[action] - p[action]).item())


def replay(model, fault, tol, rebuild=False):
    prefixes = [p[:] for p in PROMPTS]
    rows, cache = [], None
    trigger = 2 if fault == "swap" else 1
    for t, actions in enumerate(zip(*RESPONSES, strict=True)):
        if t == 0 or (rebuild and t == trigger + 1):
            ids, valid = prefill(prefixes)
            cache = None
        else:
            ids = torch.tensor([[p[-1]] for p in prefixes])
            valid = F.pad(valid, (0, 1), value=True)
        candidate = model.cached(ids, valid, cache, fault if t == trigger else "none")
        cache = candidate[2]
        for i, (prefix, action) in enumerate(zip(prefixes, actions, strict=True)):
            row = compare(model.full(prefix), candidate, valid, i, action, tol)
            rows.append(dict(t=t, request=i, prefix_length=len(prefix), **row))
            prefix.append(action)  # never follow either backend's independent argmax
    bad = [r for r in rows if r["first_stage"]]
    first = [bad[0][k] for k in ("t", "request", "first_stage")] if bad else None
    summary = dict(first=first, mismatches=len(bad),
                   top1_flips=sum(r["reference_top1"] != r["cached_top1"] for r in rows),
                   max_kl_nats=max(r["kl_nats"] for r in rows),
                   max_abs_logits=max(r["max_abs"]["logits"] for r in rows))
    return dict(summary=summary, rows=rows)


def validate(model, tol, cases):
    expected = {"clean": None, "position": [1, 1, "embedding"],
                "mask": [1, 0, "block2"], "swap": [2, 0, "kv2"],
                "swap_rebuild": [2, 0, "kv2"]}
    for name, case in cases.items():
        require(case["summary"]["first"] == expected[name], f"{name}: wrong first divergence")
        require(len(case["rows"]) == 15, "missing replay rows")
        for row in case["rows"]:
            i, t = row["request"], row["t"]
            affected = {"clean": False, "position": i != 0 and t >= 1,
                        "mask": t == 1, "swap": i < 2 and t >= 2,
                        "swap_rebuild": i < 2 and t == 2}[name]
            require(bool(row["first_stage"]) == affected, f"unexpected path: {name}, {i}, {t}")
            if affected:
                require(row["kl_nats"] > 1e-10, "fault failed to move the distribution")
            else:
                require(row["kl_nats"] < 1e-10, "clean distribution drifted")
    # A legal token ID 0, single-element sequence, and a non-square chunk append.
    for prefixes in ([[0]], [[0, 0, 9], [0]]):
        ids, valid = prefill(prefixes)
        initial = model.cached(ids, valid, None, "none")
        for i, prefix in enumerate(prefixes):
            row = compare(model.full(prefix), initial, valid, i, 1, tol)
            require(row["first_stage"] is None, "boundary prefill failed")
        chunk = torch.tensor([[1, 2]] * len(prefixes))
        valid = F.pad(valid, (0, 2), value=True)
        result = model.cached(chunk, valid, initial[2], "none")
        for i, prefix in enumerate(prefixes):
            row = compare(model.full(prefix + [1, 2]), result, valid, i, 3, tol)
            require(row["first_stage"] is None, "two-token append failed")
    # Intervention: appending another token must not alter earlier outputs.
    before = model.full([0, 1, 3])[0]
    after = model.full([0, 1, 3, 4])[0]
    require(maxdiff(before, after[:, :-1]) <= tol, "future token leaked")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument("--json", type=Path, metavar="PATH")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    model = TinyLM().to(dtype=getattr(torch, args.dtype)).eval()
    tol = 1e-10 if args.dtype == "float64" else 1e-5
    cases = {name: replay(model, name, tol) for name in ("clean", "position", "mask", "swap")}
    cases["swap_rebuild"] = replay(model, "swap", tol, rebuild=True)
    validate(model, tol, cases)
    for name, case in cases.items():
        s = case["summary"]
        print(f"{name:12} first={str(s['first']):24} bad={s['mismatches']:2} "
              f"flips={s['top1_flips']:2} maxKL={s['max_kl_nats']:.3e} "
              f"max|logit diff|={s['max_abs_logits']:.3e}")
    report = dict(torch=str(torch.__version__), python=platform.python_version(), device="cpu",
                  dtype=args.dtype, threads=torch.get_num_threads(), seed=args.seed,
                  parameters=sum(p.numel() for p in model.parameters()), atol=tol,
                  prompts=PROMPTS, responses=RESPONSES, cases=cases)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("PASS: replay, fault localization, cache recovery and boundary checks")


if __name__ == "__main__":
    main()
