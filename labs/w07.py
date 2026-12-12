"""Point-in-time features, fit a real classifier, then replay the deployment."""
import argparse
import math
import random
from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class Row:
    event: int
    available: int
    value: float


def snapshot(rows, at, retrospective=False):
    # Return the newest event that was actually readable at decision time.
    visible = (r for r in rows if r.event <= at and
               (retrospective or r.available <= at))
    return max(visible, key=lambda r: (r.event, r.available)).value


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def dataset(n, lag, seed):
    rng = random.Random(seed)
    for i in range(n):
        at = i * 100
        x = rng.uniform(-2, 2)
        y = int(rng.random() < sigmoid(2 * x - 0.4))
        # The latest measurement exists but may not yet have arrived.
        rows = [Row(at - 60, at - 30, x * 0.35 + rng.gauss(0, 1)),
                Row(at - 2, at - 2 + lag, x),
                Row(at + 1, at + 1, 99.0)]
        yield snapshot(rows, at), snapshot(rows, at, True), y


def fit(data, column):
    w = b = 0.0
    for _ in range(80):
        dw = db = 0.0
        for row in data:
            x = row[column]
            diff = sigmoid(w * x + b) - row[2]
            dw += diff * x
            db += diff
        w -= 0.25 * dw / len(data)
        b -= 0.25 * db / len(data)
    return w, b


def brier(model, data, column):
    w, b = model
    return mean((sigmoid(w * row[column] + b) - row[2]) ** 2 for row in data)


def run(n, lag, seed):
    rows = list(dataset(n, lag, seed))
    train, holdout = rows[:n * 7 // 10], rows[n * 7 // 10:]
    assert all(99 not in r[:2] for r in rows)
    print(f'train={len(train)} holdout={len(holdout)} '
          f'feature_skew={mean(a != b for a, b, _ in holdout):.1%}')
    for index, name in [(1, 'backfilled'), (0, 'point_in_time')]:
        model = fit(train, index)
        offline = brier(model, holdout, index)
        replay = brier(model, holdout, 0)
        if index == 0 or lag <= 2:
            assert replay == offline
        print(f'{name:14} w={model[0]:.3f} b={model[1]:.3f} '
              f'offline={offline:.4f} replay={replay:.4f} gap={replay-offline:+.4f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lag', type=int, default=8, help='ingestion lag in seconds')
    p.add_argument('--n', type=int, default=2500)
    p.add_argument('--seed', type=int, default=17)
    args = p.parse_args()
    if args.n < 10 or args.lag < 0:
        p.error('n must be >=10 and lag >=0')
    run(args.n, args.lag, args.seed)
