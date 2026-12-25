"""torchrun --standalone --nproc-per-node=2 labs/cp_gloo.py

Float64 validation of a single attention head. Gloo sends real messages.
The dense oracle lives on each worker for testing only. No overlap or dropout.
"""
from datetime import timedelta
import math

import torch
import torch.distributed as dist

from context import LAYOUTS, partition


def rotate(block):
    """Send right, receive left. Every rank participates, even for masked tiles."""
    incoming = torch.empty_like(block)
    rank, size = dist.get_rank(), dist.get_world_size()
    ops = [dist.P2POp(dist.isend, block, (rank + 1) % size),
           dist.P2POp(dist.irecv, incoming, (rank - 1) % size)]
    for request in dist.batch_isend_irecv(ops):
        request.wait()
    return incoming


@torch.no_grad()
def ring(q, kv, dout, groups, docs):
    rank, size = dist.get_rank(), dist.get_world_size()
    rows = torch.tensor(groups[rank])
    scale = 1 / math.sqrt(q.shape[-1])

    def scores(k, step):
        cols = torch.tensor(groups[(rank - step) % size])
        keep = (rows[:, None] >= cols) & (docs[rows, None] == docs[cols])
        return (q @ k.T * scale).masked_fill(~keep, -torch.inf)

    # Step zero always sees the diagonal, so the merged LSE stays finite.
    lse = torch.full_like(q[:, :1], -torch.inf)
    out = torch.zeros_like(q)
    packet = kv
    for step in range(size):
        k, v = packet
        s = scores(k, step)
        new = torch.logaddexp(lse, s.logsumexp(dim=1, keepdim=True))
        out = (lse - new).exp() * out + (s - new).exp() @ v
        lse = new
        if step + 1 < size:
            packet = rotate(packet)

    # Revisit the same K,V owners. Carry their gradient sums along with them.
    dq = torch.zeros_like(q)
    delta = (dout * out).sum(dim=1, keepdim=True)
    packet = torch.cat((kv, torch.zeros_like(kv)))
    for step in range(size):
        k, v, dk, dv = packet
        prob = (scores(k, step) - lse).exp()
        ds = prob * (dout @ v.T - delta)
        dq += ds @ k * scale
        dk += ds.T @ q * scale
        dv += prob.T @ dout
        if step == 0:
            local_dv = dv.clone()
        if step + 1 < size:
            packet = rotate(packet)
    # The last partial sums still belong to the neighbour on our right.
    grads = rotate(packet[2:]) if size > 1 else packet[2:]
    return out, dq, grads[0], grads[1], local_dv


def check(lengths):
    size, rank = dist.get_world_size(), dist.get_rank()
    torch.manual_seed(336)
    q, k, v, dout = torch.randn(4, sum(lengths), 5, dtype=torch.float64)
    for x in (q, k, v):
        x.requires_grad_()
    # Independent oracle: separate, unsharded documents and autograd.
    parts = []
    for qi, ki, vi in zip(*(x.split(lengths) for x in (q, k, v)), strict=True):
        score = qi @ ki.T / math.sqrt(qi.shape[1])
        future = torch.ones_like(score, dtype=torch.bool).triu(1)
        parts.append(score.masked_fill(future, -torch.inf).softmax(1) @ vi)
    out = torch.cat(parts)
    out.backward(dout)
    docs = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    for layout in LAYOUTS:
        groups = partition(lengths, size, layout)
        idx = groups[rank]
        result = ring(q[idx], torch.stack([k[idx], v[idx]]), dout[idx], groups, docs)
        refs = [x[idx] for x in (out.detach(), q.grad, k.grad, v.grad)]
        errors = torch.stack([(a - b).abs().max() for a, b in
                              zip(result, refs + [refs[-1]], strict=True)])
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        if not torch.isfinite(errors).all() or errors[:4].max() > 1e-12:
            raise AssertionError(errors)
        if size > 1 and errors[-1] < 1e-5:
            raise AssertionError("local-only dV control failed to expose missing gradients")
        if rank == 0:
            print(f"{lengths} {layout:10}", " ".join(f"{e:.2e}" for e in errors))


def main():
    dist.init_process_group("gloo", timeout=timedelta(seconds=45))
    try:
        if dist.get_rank() == 0:
            print("lengths layout | max abs error across ranks: O dQ dK dV local-only-dV")
        n = dist.get_world_size()
        check([8 * n])
        check([6 * n, 2 * n])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
