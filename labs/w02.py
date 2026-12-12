"""CPU-only DDP thought experiment. Scalar chunks, one link per rank, no GPU."""
import argparse
import math


def ring_sum(rows):
    """One row per rank, one scalar per chunk. Return both collective results."""
    d = len(rows)
    if not d or any(len(row) != d for row in rows):
        raise ValueError("expected D ranks with D chunks each")
    state = [list(row) for row in rows]
    for phase in ("reduce_scatter", "all_gather"):
        for step in range(d - 1):
            # Simultaneous send to next rank. Snapshot before any writes.
            packets = []
            for r in range(d):
                chunk = (r - step + int(phase == "all_gather")) % d
                packets.append((chunk, state[r][chunk]))
            for r in range(d):
                i, value = packets[r - 1]
                if phase == "reduce_scatter":
                    state[r][i] += value
                else:
                    state[r][i] = value
        if phase == "reduce_scatter":
            owned = {r: ((r + 1) % d, state[r][(r + 1) % d]) for r in range(d)}
    return owned, state


def gradient_demo(d):
    # Rank r has r+1 valid tokens, all with the same gradient vector.
    counts = list(range(1, d + 1))
    local = [[n * j for j in counts] for n in counts]
    sums = [[n * x for x in row] for n, row in zip(counts, local)]
    owned, result = ring_sum(sums)
    direct = [sum(col) for col in zip(*sums)]
    for r, (i, value) in owned.items():
        assert value == direct[i] and result[r] == direct
    naive = ring_sum(local)[1][0][0] / d
    weighted = result[0][0] / sum(counts)
    return naive, weighted


def state_gb(params_b, d):
    # Decimal GB. BF16 weights and gradients, FP32 master and two FP32 moments.
    return {stage: params_b * value for stage, value in {
        "DDP": 16, "Z1": 4 + 12/d, "Z2": 2 + 14/d, "Z3": 16/d
    }.items()}


def ring_ms(payload_gb, d, gbps, latency_us):
    return 2*(d-1)*(latency_us/1000 + 1000*payload_gb/(d*gbps))


def tail_ms(backward_ms, buckets, total_gb, d, gbps, latency_us):
    # Equal-sized buckets ready at equal intervals, one serialized link.
    duration = ring_ms(total_gb/buckets, d, gbps, latency_us)
    end = 0.0
    for i in range(1, buckets + 1):
        ready = backward_ms * i / buckets
        end = max(end, ready) + duration
    return end - backward_ms


def self_check():
    for d in (1, 2, 3, 4, 7):
        gradient_demo(d)
    assert gradient_demo(2) == (1.5, 5/3)
    assert state_gb(7, 8) == {"DDP":112, "Z1":38.5, "Z2":26.25, "Z3":14}
    assert ring_ms(14, 8, 100, 0) == 245
    assert math.isclose(tail_ms(320, 8, 14, 8, 100, 5), 30.695)
    assert tail_ms(100, 8, 2, 1, 10, 5) == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dp", type=int, default=8, help="data parallel group size (1..64)")
    p.add_argument("--params-b", type=float, default=7, help="billion parameters")
    p.add_argument("--gbps", type=float, default=100, help="effective one-way GB/s")
    p.add_argument("--latency-us", type=float, default=5, help="per ring step")
    p.add_argument("--backward-ms", type=float, default=320, help="compute only")
    p.add_argument("--buckets", type=int, default=8, help="equal-size gradient buckets")
    a = p.parse_args()
    if not 1 <= a.dp <= 64 or not 1 <= a.buckets <= 100000:
        p.error("dp in [1,64] and buckets in [1,100000] required")
    if (not all(math.isfinite(x) for x in vars(a).values())
            or min(a.params_b, a.gbps, a.backward_ms) <= 0 or a.latency_us < 0):
        p.error("use finite positive values, latency can be zero")
    self_check()
    print("self-check OK | CPU simulation, decimal GB")
    naive, weighted = gradient_demo(a.dp)
    print(f"first gradient: mean of means={naive:.6f}, token mean={weighted:.6f}")
    print("state GB/rank:", {k: round(v, 4) for k, v in state_gb(a.params_b, a.dp).items()})
    args = (2*a.params_b, a.dp, a.gbps, a.latency_us)
    print(f"DDP ring send GB/rank={2*(a.dp-1)/a.dp*args[0]:.3f}")
    for count in sorted({1, a.buckets, 1024}):
        tail = tail_ms(a.backward_ms, count, *args)
        print(f"buckets={count:6d} communication={count*ring_ms(args[0]/count, *args[1:]):.3f} ms"
              f" exposed={tail:.3f} ms backward+tail={a.backward_ms+tail:.3f} ms")


if __name__ == "__main__":
    main()
