"""Shows four test images going through the accelerator. Run with `make show-mnist`.

DIGIT=<n> starts at test image n (0 to 9996). The ten scores are the INT32 sums read from the
hardware plus the bias; the largest one is the answer.
"""
import os

import cocotb
import numpy as np

from accel_driver import make_accel
from quantize import load, quantize_images
from test_mnist import infer_on_hardware

SHADES = " .:-=+*#%@"


@cocotb.test()
async def show(dut):
    acc = await make_accel(dut)
    first = int(os.environ.get("DIGIT", "0"))
    q, test = load("mnist_int8.npz"), load("mnist_test.npz")
    images, labels = test["images"][first:first + 4], test["labels"][first:first + 4]
    X = quantize_images(images)
    got, cycles = await infer_on_hardware(acc, q, X)
    for k, (x, label, scores) in enumerate(zip(X, labels, got["scores"])):
        best = int(np.argmax(scores))
        print(f"\nTest image {first + k}, label {label}   " + "-" * 40)
        art = ["".join(SHADES[int(v) * 9 // 127] * 2 for v in row) for row in x.reshape(14, 14)]
        text = ["", "digit      score", *(f"  {d}  {s:>10,}{'   <- answer' if d == best else ''}"
                                           for d, s in enumerate(scores))]
        text += [f"  {'correct' if best == label else 'WRONG'}"]
        for a, t in zip(art, text + [""] * (len(art) - len(text))):
            print(f"  |{a}|   {t}".rstrip())
    print(f"\n{len(X)} images on the {acc.N} x {acc.N} array: {cycles[0]:,} cycles for 196 -> 64, "
          f"{cycles[1]:,} for 64 -> 10\n")
