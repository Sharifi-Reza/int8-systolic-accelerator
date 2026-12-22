"""MNIST on the accelerator (Phase 4). Run with `make mnist` in tb/.

The host part (bias, ReLU, rescale, argmax) runs in Python with the functions of model/quantize.py;
both matrix multiplications run in the Verilog. The sums from the hardware feed the next step, and
are compared bit for bit with the NumPy integer network, which runs on its own.

IMAGES and FIRST_IMAGE choose the test images; the Makefile splits 1,000 images over several
simulations so that `make -j4` runs them side by side. summary_mnist.py adds up their results.
"""
import json
import os

import cocotb
import numpy as np

from accel_driver import make_accel
from quantize import (accuracy, add_bias, float_scores, infer, load, quantize_images,
                      relu_requantize)

BATCH = 100
FIRST = int(os.environ.get("FIRST_IMAGE", "0"))
IMAGES = int(os.environ.get("IMAGES", "100"))


async def infer_on_hardware(acc, q, X):
    """One batch through both layers. Returns the intermediate results and the cycles per layer."""
    sums1, cycles1, _ = await acc.layer(X, q["W1"])
    hidden = relu_requantize(add_bias(sums1, q["b1"]), q["M0"], q["shift"])
    sums2, cycles2, _ = await acc.layer(hidden, q["W2"])
    return dict(sums1=sums1, hidden=hidden, sums2=sums2, scores=add_bias(sums2, q["b2"])), \
        (cycles1, cycles2)


@cocotb.test()
async def mnist(dut):
    """Test images in batches of 100: every sum equal, so the accuracy is equal too."""
    acc = await make_accel(dut)
    q, test, p = load("mnist_int8.npz"), load("mnist_test.npz"), load("mnist_fp32.npz")
    images = test["images"][FIRST:FIRST + IMAGES]
    labels = test["labels"][FIRST:FIRST + IMAGES]
    assert len(images) == IMAGES > 0
    X = quantize_images(images)
    want = infer(q, X)

    parts, cycles = [], np.zeros(2, np.int64)
    for i in range(0, IMAGES, BATCH):
        got, c = await infer_on_hardware(acc, q, X[i:i + BATCH])
        for name, value in got.items():
            ref = want[name][i:i + BATCH]
            assert np.array_equal(value, ref), \
                f"{name} differs from NumPy in {np.sum(value != ref)} places, " \
                f"images {FIRST + i} to {FIRST + i + len(value) - 1}, N={acc.N}"
        parts.append(got["scores"])
        cycles += c
    acc.report()

    # Percent back to a number of images, so that summary_mnist.py can add the parts up exactly.
    def right(scores):
        return round(accuracy(scores, labels) * IMAGES / 100)

    result = dict(N=acc.N, double=acc.double, first=FIRST, images=IMAGES,
                  hardware=right(np.concatenate(parts)), numpy=right(want["scores"]),
                  fp32=right(float_scores(p, images)), cycles=cycles.tolist(), macs=acc.macs,
                  sums=int(want["sums1"].size + want["sums2"].size))
    assert result["hardware"] == result["numpy"]
    if "MNIST_RESULT" in os.environ:
        with open(os.environ["MNIST_RESULT"], "w") as f:
            json.dump(result, f)
