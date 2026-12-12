"""Paired experiment. Summaries weight each seed equally."""
import argparse
import statistics as st

from w08 import measure, percentile, replay, traffic


def sample(requests, chunk, ttft, tpot):
    states = replay(requests, 16, chunk)
    rows = [measure(s, ttft, tpot) for s in states]
    duration = (max(s.tokens[-1] for s in states) - requests[0].arrival) / 1000
    return (sum(r['ok'] for r in rows) / duration,
            percentile([r['max_gap'] for r in rows]),
            percentile([r['ttft'] for r in rows]),
            st.mean(r['ok'] for r in rows if r['prompt'] == 2048))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--ttft', type=int, default=100)
    p.add_argument('--tpot', type=int, default=6)
    a = p.parse_args()
    if min(a.seeds, a.ttft, a.tpot) <= 0:
        p.error('expected positive seed count and SLO limits')
    print('rate chunk  good/s gap95_ms ttft95_ms long_pass  delta/s [min, max]')
    for rate in (10, 20, 30, 45):
        traces = [list(traffic(1000, rate, i, 0.25)) for i in range(a.seeds)]
        for chunk in (0, 128, 512):
            results = [sample(trace, chunk, a.ttft, a.tpot) for trace in traces]
            if chunk == 0:
                base = results
            delta = [x[0]-b[0] for x, b in zip(results, base)]
            good, gap, ttft, long_pass = map(st.mean, zip(*results))
            print(f'{rate:4} {chunk:5} {good:7.2f} {gap:8.2f} {ttft:9.2f} '
                  f'{long_pass:9.1%} {st.mean(delta):+8.2f} [{min(delta):+.2f}, {max(delta):+.2f}]')


if __name__ == '__main__':
    main()
