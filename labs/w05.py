"""CPU study of weight-only quantization and calibration shift. Standard library only."""
import argparse
import math
import random
from statistics import fmean

# One output channel, 16 inputs. The first weight is a deliberate outlier.
WEIGHTS = (7., .31, -.23, .16, .11, -.12, .21, -.07,
           .83, -.32, .18, -.44, .37, .29, -.51, .41)
RATIOS = (1., .95, .9, .75, .5, .25, .125, .0625)


def quantize(weights, bits, group, ratio=1.):
    """Return dequantized weights, signed integer codes and per-group scales."""
    limit = (1 << (bits - 1)) - 1
    restored, codes, scales = [], [], []
    for start in range(0, len(weights), group):
        block = weights[start:start + group]
        scale = ratio * max(map(abs, block)) / limit or 1.
        scales.append(scale)
        for w in block:
            q = min(limit, max(-limit, round(w / scale)))
            codes.append(q)
            restored.append(q * scale)
    return restored, codes, scales


def inputs(seed, gain):
    """Synthetic tokens. Vary only how strongly they activate the first weight."""
    rng = random.Random(seed)
    for _ in range(512):
        x = [rng.uniform(-1., 1.) for _ in WEIGHTS]
        x[0] *= gain
        yield x


def mse(weights, restored, xs):
    # x·w - x·w_hat = x·(w - w_hat)
    delta = [a - b for a, b in zip(weights, restored, strict=True)]
    return fmean(sum(xi * di for xi, di in zip(x, delta, strict=True)) ** 2
                 for x in xs)


def choose_ratio(calibration, bits, group):
    calibration = tuple(calibration)  # Replay the same samples for every ratio.

    def loss(ratio):
        restored, _, _ = quantize(WEIGHTS, bits, group, ratio)
        return mse(WEIGHTS, restored, calibration)
    return min(RATIOS, key=loss)


def self_check():
    check, codes, scales = quantize([7., .31, -1., 0., 0.], 4, 3)
    assert codes == [7, 0, -1, 0, 0] and scales == [1., 1.]
    assert check == [7., 0., -1., 0., 0.]
    assert quantize([7., .31, -1.], 4, 3, .5)[0] == [3.5, .5, -1.]
    assert mse([1., 1.], [1., 0.], [[1., 2.], [2., 0.]]) == 2.
    for bits in (4, 8):
        for group in (3, 4, 16):
            restored, codes, scales = quantize(WEIGHTS, bits, group)
            assert len(scales) == math.ceil(len(WEIGHTS) / group)
            assert max(map(abs, codes)) < 2 ** (bits - 1)
            for i, w in enumerate(WEIGHTS):
                assert abs(w - restored[i]) <= scales[i // group] / 2 + 1e-12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--group", type=int, choices=(2, 4, 8, 16), default=4)
    parser.add_argument("--calib", choices=("quiet", "loud", "mixed"), default="quiet")
    args = parser.parse_args()
    self_check()
    print("Self-check passed. MSE = squared output error averaged over tokens.")
    quiet, loud = list(inputs(21, .005)), list(inputs(22, 1.))
    cal_a, cal_b = list(inputs(11, .005)), list(inputs(12, 1.))
    cal = {"quiet": cal_a, "loud": cal_b, "mixed": cal_a[:256] + cal_b[:256]}[args.calib]
    print(f"calibration={args.calib}; modeled bytes include one FP16 scale per group")
    print("bits group ratio bytes    cal_MSE  quiet_MSE   loud_MSE")
    for group in dict.fromkeys((len(WEIGHTS), args.group)):
        best = choose_ratio(cal, args.bits, group)
        for ratio in dict.fromkeys((1., best)):
            restored, _, scales = quantize(WEIGHTS, args.bits, group, ratio)
            size = math.ceil(len(WEIGHTS) * args.bits / 8) + 2 * len(scales)
            errors = [mse(WEIGHTS, restored, xs) for xs in (cal, quiet, loud)]
            print(f"{args.bits:4} {group:5} {ratio:5g} {size:5}",
                  " ".join(f"{e:10.6f}" for e in errors))
        assert mse(WEIGHTS, restored, cal) <= mse(
            WEIGHTS, quantize(WEIGHTS, args.bits, group)[0], cal) + 1e-12


if __name__ == "__main__":
    main()
