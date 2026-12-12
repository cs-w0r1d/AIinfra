"""CPU weight-only PTQ on UCI optical digits. The pinned wheel supplies data only."""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import struct
import urllib.request
import zipfile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

URL = ("https://files.pythonhosted.org/packages/5c/d0/0c577d9325b05594fdd33aa970bf53fb673f051a45496842caee13cfd7fe/"
       "scikit_learn-1.7.2-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl")
SHA = "e5bf3d930aee75a65478df91ac1225ff89cd28e9ac7bd1196853a9229b6adb0b"
DATA_SHA = "09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22"
HEADER = struct.Struct("<4sBBHHH")
GRID = (1., .98, .96, .94, .92, .9, .85, .8)
SEEDS = (11, 22, 33, 44, 55)
MODES = {"fp32": (32, False), "w8_row": (8, True), "w4_tensor": (4, False),
         "w4_row": (4, True), "w4_cal": (4, True)}


def data(path):
    if path:
        wheel = path.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=45) as response:
            wheel = response.read()
    if hashlib.sha256(wheel).hexdigest() != SHA:
        raise ValueError("Unexpected wheel SHA-256")
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        raw = archive.read("sklearn/datasets/data/digits.csv.gz")
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("Unexpected digits SHA-256")
    arr = np.loadtxt(io.BytesIO(gzip.decompress(raw)), delimiter=",", dtype=np.float32)
    assert arr.shape == (1797, 65) and np.unique(arr[:, :-1], axis=0).shape[0] == 1797
    x, y = torch.from_numpy(arr[:, :-1] / 16), torch.from_numpy(arr[:, -1]).long()
    rng = np.random.default_rng(2026)
    parts = [rng.permutation(np.flatnonzero(y.numpy() == i)) for i in range(10)]
    train, cal, test = [np.concatenate([p[sl] for p in parts])
                        for sl in (slice(64, None), slice(40, 64), slice(40))]
    assert len(np.unique(np.concatenate((train, cal, test)))) == len(arr)
    return x[train], y[train], x[cal], x[test], y[test], test.tolist()


def fit(x, y, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    for _ in range(25):
        for ids in torch.randperm(len(y)).split(64):
            loss = F.cross_entropy(model(x[ids]), y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def encode(w, bits, row, ratio):
    """Float32 scales, symmetric narrow range, offset by Q for unsigned storage."""
    qmax = 2 ** (bits - 1) - 1
    maximum = w.abs().amax(1, keepdim=True) if row else w.abs().amax().view(1, 1)
    scale = (maximum * ratio / qmax).masked_fill(maximum == 0, 1.)
    code = ((w / scale).round().clamp(-qmax, qmax) + qmax).byte().flatten().numpy()
    if bits == 4:
        assert len(code) % 2 == 0
        code = code[::2] | (code[1::2] << 4)
    return scale.numpy().astype("<f4").tobytes() + code.tobytes()


def pack(params, bits, row, ratios):
    blob = bytearray(HEADER.pack(b"PTQ1", bits, int(row), 64, 64, 10))
    for (w, b), ratio in zip(params, ratios, strict=True):
        blob.extend(w.numpy().astype("<f4").tobytes() if bits == 32 else encode(w, bits, row, ratio))
        blob.extend(b.numpy().astype("<f4").tobytes())
    return bytes(blob)


def unpack(blob):
    """Read the exact bytes used for inference. Reject reserved codes or trailing data."""
    magic, bits, row, d, h, c = HEADER.unpack_from(blob)
    assert magic == b"PTQ1" and bits in (4, 8, 32) and row in (0, 1) and (d, h, c) == (64, 64, 10)
    pos = HEADER.size

    def take(dtype, n):
        nonlocal pos
        arr = np.frombuffer(blob, dtype=dtype, offset=pos, count=n)
        pos += arr.nbytes
        return arr.copy()

    params = []
    for out, inp in ((h, d), (c, h)):
        n = out * inp
        if bits == 32:
            w = torch.from_numpy(take("<f4", n)).view(out, inp)
        else:
            scale = torch.from_numpy(take("<f4", out if row else 1)).view(-1, 1)
            q = take("u1", n * bits // 8)
            if bits == 4:
                q = np.column_stack((q & 15, q >> 4)).ravel()
            assert q.max() < 2 ** bits - 1
            w = (torch.from_numpy(q).view(out, inp).float() - (2 ** (bits - 1) - 1)) * scale
        params.append((w, torch.from_numpy(take("<f4", out))))
    assert pos == len(blob)
    return params


def check_roundtrip(original, loaded, bits, row, ratios):
    for (w, b), (restored, bias), ratio in zip(original, loaded, ratios, strict=True):
        expected = w
        if bits != 32:
            qmax = 2 ** (bits - 1) - 1
            scale = (w.abs().amax(1) if row else w.abs().max()).reshape(-1, 1) * ratio / qmax
            scale[scale == 0] = 1.
            expected = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
        assert torch.equal(expected, restored) and torch.equal(bias, b)


def logits(x, params):
    return F.linear(F.relu(F.linear(x, *params[0])), *params[1])


def mse(x, y):
    return F.mse_loss(x, y).item()


@torch.no_grad()
def evaluate(model, cal, x, y):
    params = [(model[i].weight, model[i].bias) for i in (0, 2)]
    teacher_cal = model(cal)

    def loss(pair):
        return mse(logits(cal, unpack(pack(params, 4, True, pair))), teacher_cal)

    # Exhaustive grid. Freeze the winner before accessing held-out labels.
    best = min(((a, b) for a in GRID for b in GRID), key=loss)
    assert loss(best) <= loss((1., 1.))
    reference = model(x)
    records = {}
    for mode, (bits, row) in MODES.items():
        ratios = best if mode == "w4_cal" else (1., 1.)
        blob = pack(params, bits, row, ratios)
        loaded = unpack(blob)
        check_roundtrip(params, loaded, bits, row, ratios)
        outputs = logits(x, loaded)
        if bits == 32:
            assert torch.equal(outputs, reference)
        pred = outputs.argmax(1)
        records[mode] = dict(ratios=ratios, bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(),
                             cal_mse=mse(logits(cal, loaded), teacher_cal),
                             test_mse=mse(outputs, reference), nll=F.cross_entropy(outputs, y).item(),
                             predictions="".join(map(str, pred.tolist())),
                             correct=int((pred == y).sum()))
    return records


def summarize(records, labels):
    # Paired two-way bootstrap. All methods and seeds see the same resampled examples.
    rng = np.random.default_rng(17)
    seeds = rng.integers(len(records), size=(2000, len(records)))
    ids = (rng.integers(40, size=(2000, 10, 40)) + 40 * np.arange(10)[None, :, None]).reshape(2000, 400)
    correct = {}
    summary = {}
    for mode in MODES:
        rows = [rec[mode] for rec in records]
        scores = np.array([list(r["predictions"]) for r in rows], dtype=int) == labels
        correct[mode] = scores.astype(np.int8)
        delta = correct[mode] - correct["fp32"]
        boot = delta[seeds[:, :, None], ids[:, None, :]].mean((1, 2)) * 100
        summary[mode] = dict(
            bytes=rows[0]["bytes"], accuracy_pct=scores.mean() * 100,
            per_digit_pct=(scores.reshape(len(rows), 10, 40).mean((0, 2)) * 100).tolist(),
            delta_pp=delta.mean() * 100, delta_ci95_pp=np.percentile(boot, [2.5, 97.5]).tolist(),
            lost=int((delta < 0).sum()), gained=int((delta > 0).sum()),
            mean_cal_mse=np.mean([r["cal_mse"] for r in rows]),
            mean_test_mse=np.mean([r["test_mse"] for r in rows]), mean_nll=np.mean([r["nll"] for r in rows]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="offline copy of pinned scikit-learn wheel")
    parser.add_argument("--json", type=Path, help="create a new report")
    args = parser.parse_args()
    if not __debug__:
        parser.error("do not run with -O")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tx, ty, cal, x, y, ids = data(args.wheel)
    records = [evaluate(fit(tx, ty, s), cal, x, y) for s in SEEDS]
    summary = summarize(records, y.numpy())
    report = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  threads=torch.get_num_threads(), wheel=URL, wheel_sha256=SHA, data_sha256=DATA_SHA,
                  split_seed=2026, train=len(tx), calibration=len(cal), test_ids=ids, labels=y.tolist(),
                  model="64-64-ReLU-10", epochs=25, batch_size=64, lr=.005, optimizer="Adam",
                  grid=GRID, seeds=SEEDS, bootstrap_seed=17, bootstrap_count=2000,
                  summary=summary, runs=records)
    print(json.dumps(summary, indent=2))
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
