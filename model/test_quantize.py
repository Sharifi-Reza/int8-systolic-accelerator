"""Phase 4 tests of the integer network. Run from the repo root: python -m pytest model -s

They use the saved files, so PyTorch is not needed.
"""
import os
from fractions import Fraction

import numpy as np
import pytest

from golden import INT32_MAX
from quantize import (accuracy, float_scores, infer, load, multiplier_and_shift, quantize,
                      quantize_images, relu_requantize)

SEED = int(os.environ.get("SEED", "2026"))


@pytest.fixture(scope="module")
def q():
    return load("mnist_int8.npz")


@pytest.fixture(scope="module")
def mnist():
    return load("mnist_test.npz")


def round_half_up(x):
    return (x + Fraction(1, 2)).__floor__()


def test_multiplier_is_close_to_the_real_number():
    rng = np.random.default_rng([SEED, 1])
    for real in [*(10.0 ** rng.uniform(-6, 0, 500)), 0.5, 0.25, np.nextafter(1, 0), 2**-20]:
        m0, shift = multiplier_and_shift(real)
        assert 2**30 <= m0 < 2**31
        assert abs(Fraction(m0, 2**shift) / Fraction(float(real)) - 1) <= Fraction(1, 2**31)
    for bad in (0, 1, -0.5):
        with pytest.raises(ValueError):
            multiplier_and_shift(bad)


def test_requantize_matches_exact_fractions():
    """Compared with exact rational arithmetic, including ties, negatives and the INT32 limits."""
    rng = np.random.default_rng([SEED, 2])
    for m0, shift in [(2**30, 31), (2**31 - 1, 31), (2**30, 38), (1234567890, 40)]:
        near = [k * 2**shift // m0 + d for k in range(0, 130) for d in (-1, 0, 1)]
        half = [(2 * k + 1) * 2**(shift - 1) // m0 + d for k in range(0, 130) for d in (-1, 0, 1)]
        sums = np.array([*near, *half, *rng.integers(-2**31, 2**31, 500), -2**31, 2**31 - 1])
        sums = sums[(sums >= -2**31) & (sums < 2**31)].astype(np.int32)
        want = [min(127, round_half_up(max(0, int(s)) * Fraction(m0, 2**shift))) for s in sums]
        got = relu_requantize(sums, m0, shift)
        assert got.dtype == np.int8 and got.tolist() == want


def test_pixels_match_exact_fractions():
    sums = np.arange(1021, dtype=np.uint16)
    assert quantize_images(sums).tolist() == [round_half_up(Fraction(127 * int(s), 1020)) for s in sums]


def test_no_image_can_overflow(q):
    """The largest sum any input could give, not only the ones in the test set."""
    for W, b in ((q["W1"], q["b1"]), (q["W2"], q["b2"])):
        assert (127 * np.abs(W.astype(np.int64)).sum(axis=0) + np.abs(b.astype(np.int64))).max() < INT32_MAX


def test_types_and_shapes(q):
    assert {k: (v.dtype.name, v.shape) for k, v in q.items()} == {
        "W1": ("int8", (196, 64)), "b1": ("int32", (64,)), "W2": ("int8", (64, 10)),
        "b2": ("int32", (10,)), "M0": ("int32", ()), "shift": ("int32", ())}
    assert np.abs(q["W1"].astype(int)).max() == np.abs(q["W2"].astype(int)).max() == 127


def test_saved_integers_come_from_the_saved_floats(q):
    again = quantize(load("mnist_fp32.npz"))
    for k in q:
        assert np.array_equal(q[k], again[k]), k


def test_int8_accuracy_is_within_one_point_of_fp32(q, mnist):
    images, labels = mnist["images"], mnist["labels"]
    assert images.shape == (10000, 196) and images.max() <= 1020
    fp32 = accuracy(float_scores(load("mnist_fp32.npz"), images), labels)
    int8 = accuracy(infer(q, quantize_images(images))["scores"], labels)
    print(f"\ntest accuracy: FP32 {fp32:.2f}%, INT8 {int8:.2f}%")
    assert fp32 > 95 and int8 > fp32 - 1
