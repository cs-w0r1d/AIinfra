"""Profile two FSDP2 ranks and replay one update from an asynchronous DCP save.

PyTorch 2.8.0. From the repository root:
  torchrun --standalone --nproc-per-node=2 gpu_labs/fsdp2_profile.py --out /tmp/fsdp-run
Add --cpu for a Gloo-only rehearsal. Each run needs a new output directory.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="new directory for traces and the checkpoint")
    parser.add_argument("--cpu", action="store_true", help="run two CPU workers with Gloo instead of CUDA/NCCL")
    parser.add_argument("--keep", action="store_true", help="retain unsharded blocks between forward and backward")
    args = parser.parse_args()
    if os.getenv("WORLD_SIZE") != "2" or os.getenv("LOCAL_WORLD_SIZE") != "2":
        parser.error("launch with torchrun --standalone --nproc-per-node=2")
    if args.out.exists():
        parser.error("--out must be a new directory")
    return args


def check_trace(path, cpu):
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    # CUDA traces can mirror the CPU scope under gpu_user_annotation.
    counts = Counter((e.get("cat"), e.get("name")) for e in events if e.get("ph") == "X")
    steps = counts["user_annotation", "train_step"]
    kernels = sum(n for (cat, _), n in counts.items() if cat == "kernel")
    if steps != 2:
        raise RuntimeError(f"{path}: expected two train_step scopes, found {steps}")
    if not cpu and not kernels:
        raise RuntimeError(f"{path}: no CUDA kernels recorded, check CUPTI availability and permissions")
    gathers = counts["cpu_op", "c10d::_allgather_base_"]
    scatters = counts["cpu_op", "c10d::_reduce_scatter_base_"]
    return f"cuda_kernels={kernels} c10d_all_gather={gathers} c10d_reduce_scatter={scatters}"


def experiment(args, torch, dist, device):
    import torch.distributed.checkpoint as dcp
    from torch import nn
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor
    from torch.profiler import ProfilerActivity, profile, record_function

    rank = dist.get_rank()
    # DCP uses CPU collectives. Background saves must not interleave with training collectives.
    io_group = dist.new_group(backend="gloo")
    if rank == 0:
        args.out.mkdir(parents=True)
    dist.barrier(group=io_group)
    mesh = init_device_mesh(device.type, (2,))

    def build(seed):
        torch.manual_seed(seed)  # identical full parameters on both ranks before sharding
        blocks = [nn.Sequential(nn.Linear(512, 512), nn.GELU()) for _ in range(2)]
        model = nn.Sequential(*blocks, nn.Linear(512, 16)).to(device)
        for block in blocks:
            fully_shard(block, mesh=mesh, reshard_after_forward=not args.keep)
        fully_shard(model, mesh=mesh, reshard_after_forward=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        return model, optimizer

    def update(model, optimizer, step):
        with record_function("train_step"):
            optimizer.zero_grad(set_to_none=True)
            with record_function("data"):
                # No dropout or loader state. This cursor determines the entire batch.
                rng = torch.Generator(device=device).manual_seed(100 + 2 * step + rank)
                x = torch.randn(128, 512, device=device, generator=rng)
            with record_function("forward"):
                loss = nn.functional.mse_loss(model(x), x[:, :16])
            with record_function("backward"):
                loss.backward()
            with record_function("optimizer"):
                optimizer.step()
        return loss.detach()

    def state(model, optimizer, cursor):
        params, optim = get_state_dict(model, optimizer)
        return {"model": params, "optim": optim, "cursor": torch.tensor(cursor)}

    model, optimizer = build(42)
    update(model, optimizer, 0)  # warm up FSDP hooks and AdamW state
    activities = [ProfilerActivity.CPU]
    if not args.cpu:
        activities.append(ProfilerActivity.CUDA)
        torch.cuda.synchronize()
    dist.barrier(group=io_group)
    with profile(activities=activities, record_shapes=True, with_stack=True) as prof:
        for step in (1, 2):
            update(model, optimizer, step)
            prof.step()
        if not args.cpu:
            torch.cuda.synchronize()
    trace = args.out / f"rank{rank}.json"
    prof.export_chrome_trace(str(trace))
    counters = check_trace(trace, args.cpu)

    # The 2.8 FileSystemWriter stages a CPU copy before async_save returns.
    checkpoint = args.out / "step-3"
    pending = dcp.async_save(
        state(model, optimizer, 3),
        storage_writer=dcp.FileSystemWriter(checkpoint, sync_files=True, overwrite=False),
        process_group=io_group,
    )
    try:
        reference = update(model, optimizer, 3)
    finally:
        pending.result()  # propagate write errors, even at shutdown

    restored, resumed = build(99)
    target = state(restored, resumed, -1)
    dcp.load(target, checkpoint_id=checkpoint, process_group=io_group)
    set_state_dict(restored, resumed, model_state_dict=target["model"], optim_state_dict=target["optim"])
    cursor = target["cursor"].item()
    if cursor != 3:
        raise RuntimeError(f"bad next-batch cursor {cursor}")
    replay = update(restored, resumed, cursor)

    def compare(expected, actual):
        if isinstance(expected, DTensor):
            expected, actual = expected.to_local(), actual.to_local()
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    compare(reference, replay)
    for param, loaded in zip(model.parameters(), restored.parameters(), strict=True):
        compare(param, loaded)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            compare(optimizer.state[param][key], resumed.state[loaded][key])
    dist.barrier(group=io_group)
    print(f"PASS rank={rank} torch={torch.__version__} backend={dist.get_backend()} "
          f"keep={args.keep} trace={trace} {counters} "
          f"cursor={cursor} local_replay_loss={replay.item():.8f}", flush=True)
    dist.destroy_process_group(io_group)


def main():
    args = arguments()
    import torch
    import torch.distributed as dist

    if args.cpu:
        device = torch.device("cpu")
    else:
        if torch.cuda.device_count() < 2 or not dist.is_nccl_available():
            raise SystemExit("Two visible NVIDIA GPUs and NCCL are required. Use --cpu for Gloo.")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group(backend="gloo" if args.cpu else "nccl")
    try:
        experiment(args, torch, dist, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
