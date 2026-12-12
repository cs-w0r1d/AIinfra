"""Enumerate legal rank mappings and cost their collective critical paths.

Two hosts, two accelerators per host. All byte counts use decimal MB.
Numbers are illustrative, not sampled from a machine.
"""
import argparse
from dataclasses import dataclass
from itertools import permutations
import math

DEVICES = ('A0', 'A1', 'B0', 'B1')
TP = ((0, 1), (2, 3))
DP = ((0, 2), (1, 3))
COMPUTE_MS = 30.


@dataclass(frozen=True)
class Plan:
    placement: tuple
    tp_remote: bool
    dp_remote: bool
    tp_ms: float
    dp_ms: float
    tail_ms: float

    @property
    def step_ms(self):
        return COMPUTE_MS + self.tp_ms + self.tail_ms


def across(mapping, pairs):
    # With exactly two devices per host both pairs have the same locality.
    locations = {mapping[a][0] != mapping[b][0] for a, b in pairs}
    if len(locations) != 1:
        raise ValueError("the two-pair cost model requires symmetric placement")
    return locations.pop()


def allreduce_ms(mb, remote, nic):
    """A two-rank ring sends half the buffer per phase, two phases."""
    if remote:
        # Both simultaneous pairs share a single full-duplex NIC on each host.
        return 2 * .04 + 2 * mb / nic
    return 2 * .005 + mb / 200.


def evaluate(placement, window=6., nic=25., calls=12):
    if sorted(placement) != list(DEVICES):
        raise ValueError('assign each physical device to one rank')
    if not 0 <= window <= COMPUTE_MS or not math.isfinite(nic) or nic <= 0:
        raise ValueError('invalid overlap window or NIC bandwidth')
    if type(calls) is not int or calls < 1:
        raise ValueError('calls must be a positive integer')
    tr, dr = across(placement, TP), across(placement, DP)
    # Splitting into more calls holds the total tensor size constant.
    tp = calls * allreduce_ms(96/calls, tr, nic)
    dp = allreduce_ms(160, dr, nic)
    return Plan(tuple(placement), tr, dr, tp, dp, max(0., dp-window))


def representatives(window=6., nic=25., calls=12):
    classes = {}
    for placement in permutations(DEVICES):
        plan = evaluate(placement, window, nic, calls)
        key = plan.tp_remote, plan.dp_remote
        classes.setdefault(key, []).append(plan)
    return {key: (plans[0], len(plans)) for key, plans in classes.items()}


def completion_ms(plan, steps, wait_ms=0.):
    if steps < 1 or not math.isfinite(wait_ms) or wait_ms < 0:
        raise ValueError('positive steps and nonnegative wait required')
    return wait_ms + steps * plan.step_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window', type=float, default=6., help='ms of DP overlap')
    parser.add_argument('--nic', type=float, default=25., help='per-host GB/s per direction')
    parser.add_argument('--calls', type=int, default=12, help='split 96 MB across this many TP calls')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--wait', type=float, default=800., help='ms waiting for the TP-local map')
    args = parser.parse_args()
    try:
        groups = representatives(args.window, args.nic, args.calls)
        print('rank0..3    maps  TP     DP     TP_ms  DP_ms  tail_ms  step_ms  finish_ms')
        for (tr, dr), (plan, count) in groups.items():
            wait = 0. if tr else args.wait
            finish = completion_ms(plan, args.steps, wait)
            print(' '.join(plan.placement), f'{count:4}', 'remote' if tr else 'local ',
                  'remote' if dr else 'local ',
                  f'{plan.tp_ms:6.2f} {plan.dp_ms:6.2f} {plan.tail_ms:7.2f}',
                  f'{plan.step_ms:8.2f} {finish:10.2f}')
        fast_now = min(p.step_ms for p, n in groups.values() if p.tp_remote)
        local = groups[False, True][0]
        print(f'TP-local wait budget vs best immediate alternative: '
              f'{args.steps*(fast_now-local.step_ms):.2f} ms')
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
