"""One configuration of the evaluation sweep. eval/sweep.py runs it for every configuration.

Runs one batch of MNIST test images through both layers and writes the counters of the hardware to
a file. Accel.layer() already fails if a sum, a cycle count or an access count is not as expected,
so what is written here comes from a correct run.
"""
import json
import os

import cocotb
import numpy as np

from accel_driver import make_accel
from quantize import add_bias, infer, load, quantize_images, relu_requantize

M = int(os.environ["SWEEP_M"])


@cocotb.test()
async def sweep(dut):
    acc = await make_accel(dut)
    q = load("mnist_int8.npz")
    X = quantize_images(load("mnist_test.npz")["images"][:M])
    sums1, cycles1, counts1 = await acc.layer(X, q["W1"])
    hidden = relu_requantize(add_bias(sums1, q["b1"]), q["M0"], q["shift"])
    sums2, cycles2, counts2 = await acc.layer(hidden, q["W2"])
    assert np.array_equal(add_bias(sums2, q["b2"]), infer(q, X)["scores"])

    rows = [dict(N=acc.N, M=M, double=int(acc.double), layer=name, K=W.shape[0], J=W.shape[1],
                 cycles=cycles, **counts)
            for name, W, cycles, counts in (("196->64", q["W1"], cycles1, counts1),
                                            ("64->10", q["W2"], cycles2, counts2))]
    with open(os.environ["SWEEP_RESULT"], "w") as f:
        json.dump(rows, f)
