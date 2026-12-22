# MNIST images in this folder

The MIT license of this repository does not cover the MNIST images stored here:

| File | MNIST content |
| --- | --- |
| `mnist_test.npz` | `images` and `labels`: the 10,000 test images and their labels |
| `mnist_fp32.npz` | `calibration`: 1,000 training images. The weights and biases in this file are not MNIST data |

- **Source:** the [MNIST database of handwritten digits](http://yann.lecun.com/exdb/mnist/) by Yann LeCun,
  Corinna Cortes and Christopher J.C. Burges, made from NIST data.
  Copyright © 1998 Yann LeCun and Corinna Cortes.
- **License:** [Creative Commons Attribution-ShareAlike 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
  The MNIST page itself names no license, and some copies of the data are labelled MIT. This project
  follows the stricter of the two.
- **Changes:** each 28 × 28 image was reduced to 14 × 14 by summing blocks of 2 × 2 pixels
  (`shrink` in `train_mlp.py`). The reduced images are under the same license.
