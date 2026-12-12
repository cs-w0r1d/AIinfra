"""Two fresh generations of two CPU/Gloo workers. See docs/restart.md."""
import argparse
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch import nn
from torch.multiprocessing import spawn
from torch.nn.parallel import DistributedDataParallel as DDP


WORLD, BATCH = 2, 4


def gather(value):
    rows = [None] * WORLD
    dist.all_gather_object(rows, value)
    return rows


def digest(tensor):
    return sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def fingerprint(model, opt):
    """All replicas share these tensors in this particular dense DDP model."""
    params = list(model.parameters())
    moments = [digest(opt.state[p][key]) for p in params if p in opt.state
               for key in ("step", "exp_avg", "exp_avg_sq")]
    return [digest(torch.cat([p.flatten() for p in params])),
            sha256("".join(moments).encode()).hexdigest()]


def pack(model, opt, step, cursor):
    local = {"rank": dist.get_rank(), "rng": torch.get_rng_state(), "cursor": cursor}
    ranks = gather(local)
    payload = {"version": 1, "world": WORLD, "step": step, "ranks": ranks,
               "weights": model.module.state_dict(), "optimizer": opt.state_dict()}
    buf = BytesIO()
    torch.save(payload, buf)
    data = buf.getvalue()
    return sha256(data).digest() + data


def unpack(blob):
    if sha256(blob[32:]).digest() != blob[:32]:
        raise ValueError("damaged checkpoint")
    state = torch.load(BytesIO(blob[32:]), weights_only=True, map_location="cpu")
    assert state["version"] == 1 and state["world"] == WORLD
    assert [r["rank"] for r in state["ranks"]] == list(range(WORLD))
    assert all(r["cursor"] == BATCH * state["step"] for r in state["ranks"])
    assert len({digest(r["rng"]) for r in state["ranks"]}) == WORLD
    return state


def publish(path, data, interrupt=False):
    """One writer. The temporary and live names are on the same filesystem."""
    pending = path.with_suffix(".pending")
    with pending.open("xb") as f:
        f.write(data[:len(data)//2] if interrupt else data)
        f.flush()
        os.fsync(f.fileno())
    if interrupt:
        return  # simulate losing the writer before the rename
    os.replace(pending, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def train(root, end, cut, mode):
    rank = dist.get_rank()
    live = root / "checkpoint.pt"
    torch.manual_seed(42)
    model = DDP(nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Dropout(0.3),
                              nn.Linear(8, 1)).double())
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, foreach=False)
    torch.manual_seed(7100 + rank)
    cursor = start = 0
    if mode != "reference":
        blob = live.read_bytes()
        assert len(set(gather(sha256(blob).hexdigest()))) == 1
        state = unpack(blob)
        start = state["step"]
        assert start == cut
        model.module.load_state_dict(state["weights"])
        local = state["ranks"][rank]
        # Negative controls deliberately skip just one component on restore.
        if mode != "missing_optimizer":
            opt.load_state_dict(state["optimizer"])
        if mode != "missing_cursor":
            cursor = local["cursor"]
        if mode != "missing_rng":
            torch.set_rng_state(local["rng"])  # after initializing the new model

    committed = None
    rows = []
    for step in range(start + 1, end + 1):
        ids = torch.arange(cursor, cursor + BATCH) * WORLD + rank
        z = ids.double() / 7
        x = torch.stack([z.sin(), z.cos()], dim=1)
        y = x[:, :1] - 0.4 * x[:, 1:]
        rng = digest(torch.get_rng_state())
        opt.zero_grad(set_to_none=True)
        loss = (model(x) - y).square().mean()
        loss.backward()
        opt.step()
        cursor += BATCH

        shared = fingerprint(model, opt)
        replicas = gather((shared, loss.item(), ids[0].item(), rng))
        assert all(rep[0] == shared for rep in replicas), "rank divergence"
        rows.append({"step": step, "mean_loss": sum(r[1] for r in replicas) / WORLD,
                     "first_ids": [r[2] for r in replicas], "pre_rng": [r[3] for r in replicas],
                     "weights": shared[0], "adam": shared[1]})

        if mode == "reference" and step in (cut, cut + 1):
            data = pack(model, opt, step, cursor)
            if rank == 0:
                publish(live, data, interrupt=step == cut + 1)
            dist.barrier()
            visible = live.read_bytes()
            assert unpack(visible)["step"] == cut
            if step == cut:
                committed = sha256(visible).digest()
            else:
                assert sha256(visible).digest() == committed
                try:
                    unpack(live.with_suffix(".pending").read_bytes())
                except ValueError as err:
                    assert str(err) == "damaged checkpoint"
                else:
                    raise AssertionError("truncated data accepted")
    return rows


def worker(rank, folder, end, cut, phase):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(folder)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD,
                            init_method=(root / phase).as_uri(), timeout=timedelta(seconds=45))
    try:
        modes = (["reference"] if phase == "first" else
                 ["complete", "missing_rng", "missing_cursor", "missing_optimizer"])
        for mode in modes:
            rows = train(root, end, cut, mode)
            if rank == 0:
                (root / f"{mode}.json").write_text(json.dumps(rows), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def compare(root, end, cut):
    traces = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in root.glob("*.json")}
    ref = traces.pop("reference")
    assert len(ref) == end and traces["complete"] == ref[cut:]
    expected = {"complete": set(), "missing_rng": {"pre_rng", "mean_loss", "weights", "adam"},
                "missing_cursor": {"first_ids", "mean_loss", "weights", "adam"},
                "missing_optimizer": {"weights", "adam"}}
    cases = {}
    for mode, changes in expected.items():
        trace = traces[mode]
        assert len(trace) == end - cut
        first = {key: next((row["step"] for row, target in zip(trace, ref[cut:])
                            if row[key] != target[key]), None) for key in ref[0] if key != "step"}
        assert {k for k, v in first.items() if v == cut + 1} == changes
        if mode == "missing_optimizer":
            assert first["mean_loss"] == cut + 2
        if mode != "complete":
            assert trace[-1]["weights"] != ref[-1]["weights"]
        cases[mode] = {"first_difference": first, "trace": trace}
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "backend": "gloo", "world_size": WORLD, "threads_per_rank": 1,
            "batch_per_rank": BATCH, "steps": end, "checkpoint_step": cut,
            "half_write_step": cut + 1, "half_write_rejected": True,
            "replicas_equal_each_step": True, "reference": ref, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cut", type=int, default=3, help="save after this update")
    parser.add_argument("--json", type=Path, help="write measured trajectories")
    args = parser.parse_args()
    if __debug__ is False:
        parser.error("Do not disable checks with -O")
    if not 1 <= args.cut <= args.steps - 2:
        parser.error("leave at least one step before and two steps after checkpoint")
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    with TemporaryDirectory(prefix="ddp-replay-") as folder:
        for phase in ("first", "restart"):
            spawn(worker, args=(folder, args.steps, args.cut, phase), nprocs=WORLD, join=True)
        result = compare(Path(folder), args.steps, args.cut)
    print(f"checkpoint={args.cut}, half write rejected at step {args.cut+1}")
    for name, case in result["cases"].items():
        print(name, case["first_difference"])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("PASS: complete replay matches every step, all three faults detected")


if __name__ == "__main__":
    main()
