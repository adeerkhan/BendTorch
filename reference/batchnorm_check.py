#!/usr/bin/env python3
"""BatchNorm2d against torch.nn.BatchNorm2d, in both modes.

  reference/.venv/bin/python reference/batchnorm_check.py .scratch/bn_probe

`demo/batchnorm_probe.bend` prints y, the running mean and the running variance as raw
32-bit words for one train forward and one eval forward on the same parameters. This
rebuilds the same parameters and input in PyTorch, runs BatchNorm2d the same two ways,
and compares every number. The normalised output is compared by value (the two kernels
sum in different orders, so the tolerance is stated); the running buffers too.
"""
import os
import struct
import subprocess
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = 4
ROWS = 8


def f32(u):
    return struct.unpack("f", struct.pack("I", u))[0]


def vals(n, start):
    return [((i * 7) % 11 - 5) / 3 for i in range(start, start + n)]


def main():
    binary = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, ".scratch", "bn_probe")
    out = subprocess.run([binary, "+RTS", "--threads", "1", "-RTS"], capture_output=True, text=True, check=True).stdout
    lines = {}
    seq = []
    for line in out.splitlines():
        parts = line.split()
        if not parts:
            continue
        seq.append((parts[0], [f32(int(w)) for w in parts[1:]]))
    if len(seq) != 6:
        raise SystemExit(f"expected 6 lines from the probe, got {len(seq)}: {seq}")

    bn = nn.BatchNorm2d(C, eps=1e-5, momentum=0.1)
    with torch.no_grad():
        bn.weight[:] = torch.tensor(vals(C, 1))
        bn.bias[:] = torch.tensor(vals(C, 3))
        bn.running_mean[:] = torch.tensor(vals(C, 5))
        bn.running_var[:] = torch.tensor([0.5, 1.5, 2.0, 0.25])
    x = torch.tensor(vals(ROWS * C, 0), dtype=torch.float32).reshape(ROWS, C, 1, 1)

    bn.train()
    y_t = bn(x).flatten()
    mean_t = bn.running_mean.clone()
    var_t = bn.running_var.clone()
    # the probe's eval forward starts from the same parameters again, so it must not see
    # the buffers the train forward moved: a second instance with the original values
    bn2 = nn.BatchNorm2d(C, eps=1e-5, momentum=0.1)
    with torch.no_grad():
        bn2.weight[:] = torch.tensor(vals(C, 1))
        bn2.bias[:] = torch.tensor(vals(C, 3))
        bn2.running_mean[:] = torch.tensor(vals(C, 5))
        bn2.running_var[:] = torch.tensor([0.5, 1.5, 2.0, 0.25])
    bn2.eval()
    y_e = bn2(x).flatten()

    (tag_y1, y1), (tag_m, m1), (tag_v, v1), (tag_y2, y2), (_, m2), (_, v2) = seq
    ok = True
    for label, got, ref in (("train y", y1, y_t), ("eval y", y2, y_e),
                           ("running mean", m1, mean_t), ("running var", v1, var_t)):
        got_t = torch.tensor(got)
        ref_t = ref.detach().to(torch.float32)
        exact = int((got_t == ref_t).sum())
        worst = float((got_t - ref_t).abs().max())
        tol = 1e-5 if label.endswith("y") else 1e-6
        good = worst <= tol
        ok &= good
        print(f"{label:<13} {exact}/{len(got)} bit-identical, max |diff| {worst:.3e}  {'ok' if good else 'FAIL'}")
    # eval must not move the buffers: the probe starts the eval forward from the same
    # parameters, so the eval lines must still carry the original running values
    orig_m = [struct.unpack("f", struct.pack("f", v))[0] for v in vals(C, 5)]
    orig_v = [0.5, 1.5, 2.0, 0.25]
    same = all(a == b for a, b in zip(m2, orig_m)) and all(a == b for a, b in zip(v2, orig_v))
    ok &= same
    print(f"eval buffers  unchanged: {same}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
