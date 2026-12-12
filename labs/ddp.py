"""Run with torchrun --standalone --nproc-per-node=2 labs/ddp.py (CPU)."""
import os
from contextlib import nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def linear():
    model = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    nn.init.zeros_(model.weight)
    return model


def losses(model, inputs):
    # y=-1, w=0, so each token contributes gradient x at the initial weight.
    return (model(inputs) + 1).square() / 2


def run_case(ddp, counts):
    rank = dist.get_rank()
    world = dist.get_world_size()
    xs = [torch.full((n, 1), r + 1.0, dtype=torch.float64)
          for r, n in enumerate(counts)]
    x = xs[rank]
    opt = torch.optim.SGD(ddp.parameters(), lr=0.1)
    weight = ddp.module.weight
    nn.init.zeros_(weight)
    opt.zero_grad(set_to_none=True)

    # Both ranks must see the same decision to skip a globally empty batch.
    total = torch.tensor(len(x), dtype=torch.long)
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    n = total.item()
    assert n == sum(counts)
    if n == 0:
        if rank == 0:
            print(f"{counts}   skip on both ranks (no valid tokens)")
        return

    # Ground truth: an unwrapped model on the concatenated batch.
    ref = linear()
    ref_opt = torch.optim.SGD(ref.parameters(), lr=0.1)
    losses(ref, torch.cat(xs)).mean().backward()
    ref_opt.step()

    # Baseline: a mean per rank, with a zero contribution if a rank is empty.
    (losses(ddp, x).sum() / max(1, len(x))).backward()
    naive = weight.grad.item()
    expected_naive = sum(r + 1 for r, c in enumerate(counts) if c) / world
    assert naive == expected_naive
    if counts[0] != counts[1]:
        assert abs(naive - ref.weight.grad.item()) > 1e-6

    # Accumulate sums over two microbatches, including empty ones.
    opt.zero_grad(set_to_none=True)
    for i, part in enumerate(x.tensor_split(2)):
        with ddp.no_sync() if i == 0 else nullcontext():
            losses(ddp, part).sum().backward()

    # DDP has already averaged the local sums. Undo that factor and divide by N.
    weight.grad.mul_(world / n)
    torch.testing.assert_close(weight.grad, ref.weight.grad, atol=1e-12, rtol=0)
    opt.step()
    torch.testing.assert_close(weight, ref.weight, atol=1e-12, rtol=0)
    if rank == 0:
        print(f"{counts}   {naive:.6f}   {weight.grad.item():.6f}   "
              f"{ref.weight.grad.item():.6f}   {weight.item():.6f}")


def main():
    if os.getenv("WORLD_SIZE") != "2":
        raise SystemExit("Use torchrun --standalone --nproc-per-node=2 labs/ddp.py")
    dist.init_process_group("gloo", timeout=timedelta(seconds=45))
    try:
        model = DDP(linear())
        if dist.get_rank() == 0:
            print(f"torch {torch.__version__} | Gloo | two CPU processes")
            print("counts   naive      fixed      reference  new_weight")
        for counts in [(1, 2), (2, 2), (3, 0), (0, 0)]:
            run_case(model, counts)
        dist.barrier()
        if dist.get_rank() == 0:
            print("PASS: gradient and SGD update agree on both ranks")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
