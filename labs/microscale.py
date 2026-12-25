"""MXFP4 dot product with explicit scale bytes and E2M1 pairs, using Python arithmetic."""
import argparse
from dataclasses import dataclass
import math

SIZE = 32
LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e2m1(x):
    """Finite value to saturated E2M1 code. Ties go to an even low bit."""
    if not math.isfinite(x):
        raise ValueError("nonfinite element")
    magnitude = min(abs(x), LEVELS[-1])
    code = min(range(8), key=lambda i: (abs(magnitude - LEVELS[i]), i % 2))
    return code | (8 if math.copysign(1, x) < 0 else 0)


def scale_byte(peak, mode):
    """Biased E8M0 exponent, computed without log2 near power-of-two thresholds."""
    if mode not in ("floor", "rceil"):
        raise ValueError("unknown scale mode")
    if not 0 <= peak < 2**128:
        raise ValueError("expected a finite peak in [0, 2**128)")
    if peak == 0:
        return 0  # Smallest positive scale. Element codes carry the zeros.
    fraction, exponent = math.frexp(peak)
    power = exponent - 3
    if mode == "rceil" and fraction > 0.75:
        power += 1
    return max(0, power + 127)


@dataclass(frozen=True)
class Block:
    exponent_byte: int
    packed: bytes

    def __post_init__(self):
        if not isinstance(self.exponent_byte, int) or not 0 <= self.exponent_byte < 255:
            raise ValueError("expected a finite E8M0 scale byte")
        if not isinstance(self.packed, bytes) or len(self.packed) != SIZE // 2:
            raise ValueError("expected 16 data bytes")

    @property
    def scale(self):
        return math.ldexp(1.0, self.exponent_byte - 127)

    def unpack(self):
        for pair in self.packed:
            for code in (pair & 15, pair >> 4):
                yield (-1 if code & 8 else 1) * LEVELS[code & 7]

    def restore(self):
        return [x * self.scale for x in self.unpack()]


def encode(values, mode):
    if len(values) != SIZE or not all(math.isfinite(x) for x in values):
        raise ValueError("expected 32 finite values")
    biased = scale_byte(max(map(abs, values)), mode)
    codes = [e2m1(math.ldexp(x, 127 - biased)) for x in values]
    packed = bytes(lo | hi << 4 for lo, hi in zip(codes[::2], codes[1::2]))
    return Block(biased, packed)


def dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def block_dot(xs, ys):
    """Apply both scales to each partial sum before combining groups."""
    return math.fsum(dot(x.unpack(), y.unpack()) * x.scale * y.scale
                     for x, y in zip(xs, ys, strict=True))


def rotate(values):
    """Orthonormal Walsh-Hadamard transform of one group of 32."""
    if len(values) != SIZE:
        raise ValueError("expected one 32-element block")
    out = list(values)
    stride = 1
    while stride < SIZE:
        for base in range(0, SIZE, 2 * stride):
            for j in range(base, base + stride):
                a, b = out[j], out[j + stride]
                out[j], out[j + stride] = a + b, a - b
        stride *= 2
    return [x / math.sqrt(SIZE) for x in out]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spike", type=float, default=7.5)
    parser.add_argument("--background", type=float, default=0.5)
    parser.add_argument("--probe", choices=("sum", "first"), default="sum")
    parser.add_argument("--bytes", action="store_true", help="show packed X as hex")
    args = parser.parse_args()
    if not all(abs(v) < 2**125 for v in (args.spike, args.background)):
        parser.error("supply finite magnitudes below 2**125 to leave room for rotation")
    x = [args.spike] + [args.background] * (SIZE - 1)
    w = [1.0] + [float(args.probe == "sum")] * (SIZE - 1)
    reference = dot(x, w)
    print(f"reference={reference:g} group={SIZE} bytes_per_vector=17")
    print("basis    mode    peak_x   scale_x   scale_w  over_x  lost_x    dot   abs_err")
    for basis, a, b in (("raw", x, w), ("rotated", rotate(x), rotate(w))):
        for mode in ("floor", "rceil"):
            ax, bw = encode(a, mode), encode(b, mode)
            pred = block_dot([ax], [bw])
            over = sum(abs(v) > 6 * ax.scale for v in a)
            lost = sum(v != 0 and r == 0 for v, r in zip(a, ax.restore()))
            print(f"{basis:8} {mode:5} {max(map(abs, a)):8.4g} {ax.scale:9g} {bw.scale:9g}"
                  f" {over:7} {lost:7} {pred:6g} {abs(pred - reference):9g}")
            if args.bytes:
                print(f"  X scale=0x{ax.exponent_byte:02x} data={ax.packed.hex(' ')}")


if __name__ == "__main__":
    main()
