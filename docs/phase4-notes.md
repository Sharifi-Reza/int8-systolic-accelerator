# Phase 4 notes: quantized MNIST

## Run it

```text
cd tb
make show-mnist              # prints four digits and the scores from the hardware, a few seconds
make show-mnist DIGIT=151    # starts at test image 151, which the network gets wrong
make -j4 mnist               # 1,000 test images, then accuracy and cycles, under a minute
make -j4                     # everything, Phases 1 to 4
cd ..
python -m pytest model       # Python tests, Phases 0 and 4
```

The trained weights and the test images are in `model/`, so none of this needs PyTorch.
To train again (optional, about 15 s plus the MNIST download):

```text
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python model/train_mlp.py    # writes mnist_fp32.npz and mnist_test.npz
python model/quantize.py     # writes mnist_int8.npz
```

Another PyTorch version can give slightly different weights, and so a slightly different accuracy.
The saved ones come from PyTorch 2.15.0 (CPU), seed 1.

## Results

| Network | 10,000 test images | First 1,000 test images |
| --- | --- | --- |
| FP32 | 97.49% | 97.50% |
| INT8, NumPy | 97.50% | 97.50% |
| INT8, hardware at N = 8 | not run | 97.50% |

All 74,000 hardware sums of the 1,000 images equal the NumPy integer network. FP32 and INT8 choose
the same digit for 99.93% of the 10,000 images. The 0.01 point in favour of INT8 is one image, not
an improvement.

| N | Images | Cycles per image | Spec, c = 0 | Utilization |
| --- | --- | --- | --- | --- |
| 1 | 100 | 13,184.08 | 13,184.0 | 100.0% |
| 2 | 200 | 3,296.14 | 3,296.1 | 100.0% |
| 4 | 200 | 832.26 | 832.2 | 99.0% |
| 8 | 1,000 | 216.50 | 216.4 | 95.2% |
| 16 | 200 | 56.98 | 56.9 | 90.4% |

The difference is the overhead from Phase 3: 3 cycles per layer, 6 per batch of 100. Only the cycles
of the matrix multiplications count, not the host's work or loading the buffers.
Use `MNIST_N=4` with `make mnist` or `make show-mnist` for another array size. N = 1 is slow: about
one minute per 100 images.

## Files

| File | What it is |
| --- | --- |
| `model/train_mlp.py` | Trains 196 -> 64 -> 10 with ReLU, 15 epochs of Adam |
| `model/quantize.py` | Float to integers, integer-only inference, accuracy |
| `model/test_quantize.py` | Tests of the integer arithmetic and of the saved files |
| `model/mnist_fp32.npz` | Float weights, and 1,000 training images for calibration |
| `model/mnist_int8.npz` | INT8 weights, INT32 biases, M0 and shift |
| `model/mnist_test.npz` | The 10,000 test images at 14 x 14, with labels |
| `tb/test_mnist.py` | The hardware test, on `accel_driver.py` from Phase 3 |
| `tb/summary_mnist.py` | Accuracy and cycles over all parts of `make mnist` |
| `tb/show_mnist.py` | `make show-mnist` |

The RTL did not change.

## One image through the network

1. A 28 x 28 image becomes 14 x 14 by averaging 2 x 2 pixels, and pixels become 0 to 127.
2. **Hardware:** sums = pixels x W1.
3. Python: add b1, set negative values to 0, multiply by M0 / 2^40 with rounding, limit to 127.
4. **Hardware:** sums = hidden x W2.
5. Python: add b2. The largest of the ten sums is the digit.

M0 = 1739499289, so step 3 scales by 0.001582. This is (pixel scale x W1 scale) / hidden scale.

## Design choices

- **Zero is always 0.** Pixels and hidden values are never negative, so they use 0 to 127 and need no
  zero point. A zero point would add correction terms to every sum.
- **Range of the hidden layer.** The largest value over 1,000 training images. The test images are not
  used for it, and not for choosing the training settings either.
- **One rounding in the rescale.** The spec refers to gemmlowp, which rounds twice, once after the
  multiplication and once after the shift. Here the 64-bit product is rounded once, which is simpler
  to state and to build in hardware later. The two can differ by 1 in rare cases.
- **No overflow for any image.** Not only the test images: a test bounds the largest possible sum of
  each output from the weights and biases.
- **Batches.** `make mnist` splits the 1,000 images over five simulations of two batches each, so
  that `-j4` can run them side by side. The summary fails if a part is missing.
