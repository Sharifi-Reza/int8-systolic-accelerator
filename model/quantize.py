"""Turns the trained network into integers and runs it with integer arithmetic only. NumPy only.

    python model/quantize.py    # reads mnist_fp32.npz, writes mnist_int8.npz, prints accuracies

Scales (real value = scale x integer, zero is always 0):

    pixels    1/127                       0..127
    weights   max|W| / 127, per layer     -127..127
    hidden    largest value / 127         0..127, largest value over the calibration images
    biases    input scale x weight scale  INT32, the scale of the sums they are added to

The hidden sums have to be multiplied by (input scale x weight scale / hidden scale), a real number
below 1. It is stored as M0 / 2^shift with M0 a 31-bit integer, so the rescale needs one integer
multiplication, one addition for rounding and one right shift. gemmlowp and TFLite do the same, but
round twice (after the multiplication and after the shift). Here it is rounded once.

The accelerator computes X x W. The rest (bias, ReLU, rescale, argmax) is what the host does.
"""
from pathlib import Path

import numpy as np

from golden import INT32_MAX, matmul_int8

HERE = Path(__file__).resolve().parent
PIXEL_SUM_MAX = 4 * 255         # images are stored as sums of four pixels


def accuracy(scores, labels):
    """Percent of rows whose largest score is at the label."""
    return 100.0 * float(np.mean(np.argmax(scores, axis=1) == labels))


# --------------------------------------------------------------- floating point

# In float64, so that every computer finds the same hidden range and the same M0.

def float_hidden(p, images):
    return np.maximum(images / PIXEL_SUM_MAX @ p["W1"].astype(np.float64) + p["b1"], 0)


def float_scores(p, images):
    return float_hidden(p, images) @ p["W2"] + p["b2"]


# --------------------------------------------------------------- quantizing

def quantize_weights(W):
    scale = float(np.abs(W).max()) / 127
    return np.rint(W / scale).astype(np.int8), scale


def multiplier_and_shift(real):
    """real (between 0 and 1) as (M0, shift): real = M0 / 2^shift, 2^30 <= M0 < 2^31."""
    if not 0 < real < 1:
        raise ValueError(f"the rescale factor must be between 0 and 1, got {real}")
    mantissa, exponent = np.frexp(real)         # real = mantissa * 2^exponent, 0.5 <= mantissa < 1
    m0, shift = int(round(float(mantissa) * 2**31)), 31 - int(exponent)
    if m0 == 2**31:                             # the mantissa was rounded up to 1
        m0, shift = m0 // 2, shift - 1
    return m0, shift


def quantize(p):
    """Float parameters (with calibration images) to the integers of the INT8 network."""
    W1, s_w1 = quantize_weights(p["W1"])
    W2, s_w2 = quantize_weights(p["W2"])
    s_x = 1 / 127
    s_h = float(float_hidden(p, p["calibration"]).max()) / 127
    M0, shift = multiplier_and_shift(s_x * s_w1 / s_h)
    return {"W1": W1, "b1": np.rint(p["b1"] / (s_x * s_w1)).astype(np.int32),
            "W2": W2, "b2": np.rint(p["b2"] / (s_h * s_w2)).astype(np.int32),
            "M0": np.int32(M0), "shift": np.int32(shift)}


# --------------------------------------------------------------- integer-only inference

def quantize_images(images):
    """Sums of four pixels (0..1020) to 0..127, rounded to nearest."""
    return ((images.astype(np.int32) * 127 + PIXEL_SUM_MAX // 2) // PIXEL_SUM_MAX).astype(np.int8)


def add_bias(sums, bias):
    total = sums.astype(np.int64) + bias
    if np.abs(total).max(initial=0) > INT32_MAX:
        raise OverflowError("sum + bias does not fit in INT32")
    return total.astype(np.int32)


def relu_requantize(sums, M0, shift):
    """INT32 sums to 0..127: ReLU, then x M0 / 2^shift rounded to nearest, then limited to 127."""
    product = np.maximum(sums, 0).astype(np.int64) * int(M0)        # below 2^62
    return np.minimum((product + (1 << (int(shift) - 1))) >> int(shift), 127).astype(np.int8)


def infer(q, X, matmul=matmul_int8):
    """Run INT8 images X (M x 196). Returns every intermediate result."""
    sums1 = matmul(X, q["W1"])
    hidden = relu_requantize(add_bias(sums1, q["b1"]), q["M0"], q["shift"])
    sums2 = matmul(hidden, q["W2"])
    return {"sums1": sums1, "hidden": hidden, "sums2": sums2, "scores": add_bias(sums2, q["b2"])}


# --------------------------------------------------------------- files

def load(name):
    with np.load(HERE / name) as f:
        return {k: f[k] for k in f.files}


def main():
    p, test = load("mnist_fp32.npz"), load("mnist_test.npz")
    q = quantize(p)
    np.savez_compressed(HERE / "mnist_int8.npz", **q)
    images, labels = test["images"], test["labels"]
    r = infer(q, quantize_images(images))
    fp = float_scores(p, images)
    print(f"weights        {q['W1'].size + q['W2'].size:,} INT8, biases {q['b1'].size + q['b2'].size} INT32")
    print(f"hidden rescale x {q['M0']} / 2^{q['shift']} = {q['M0'] / 2.0**int(q['shift']):.6f}")
    print(f"largest sums   layer 1: {np.abs(r['sums1']).max():,}, layer 2: {np.abs(r['sums2']).max():,}")
    print(f"hidden at 127  {100 * np.mean(r['hidden'] == 127):.3f}% of values")
    for n in (len(labels), 1000):
        print(f"accuracy on {n:>6,} test images: FP32 {accuracy(fp[:n], labels[:n]):.2f}%, "
              f"INT8 {accuracy(r['scores'][:n], labels[:n]):.2f}%")
    print(f"same digit from both networks: {100 * np.mean(fp.argmax(1) == r['scores'].argmax(1)):.2f}%")


if __name__ == "__main__":
    main()
