"""Trains the 196 -> 64 -> 10 network on MNIST in floating point. Needs torch and torchvision.

    python model/train_mlp.py            # downloads MNIST into data/ on the first run

Images are shrunk to 14 x 14 by averaging 2 x 2 pixels, and pixels run from 0 to 1. Writes two files:

    model/mnist_fp32.npz    float weights and biases, and 1,000 training images that quantize.py
                            uses to find the range of the hidden layer
    model/mnist_test.npz    the 10,000 test images (14 x 14) and their labels

Both are in the project already, so quantize.py and the hardware test run without training.
Images are stored as the sum of the four pixels (0 to 1020), which loses nothing.
"""
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PIXEL_SUM_MAX = 4 * 255
CALIBRATION_IMAGES = 1000


def shrink(images):
    """(n, 28, 28) bytes to (n, 196) sums of 2 x 2 pixels."""
    n = len(images)
    return images.reshape(n, 14, 2, 14, 2).astype(np.uint16).sum(axis=(2, 4)).reshape(n, 196)


def load_mnist(root):
    from torchvision.datasets import MNIST
    out = []
    for train in (True, False):
        d = MNIST(root, train=train, download=True)
        out += [shrink(d.data.numpy()), d.targets.numpy().astype(np.uint8)]
    return out


def train(images, labels, epochs, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    x = torch.from_numpy(images.astype(np.float32) / PIXEL_SUM_MAX)
    y = torch.from_numpy(labels.astype(np.int64))
    net = nn.Sequential(nn.Linear(196, 64), nn.ReLU(), nn.Linear(64, 10))
    batch, steps = 128, -(-len(x) // 128)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    # The learning rate falls to zero, so the last epoch is the one to keep.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    for epoch in range(epochs):
        order, total = torch.randperm(len(x)), 0.0
        for i in range(0, len(x), batch):
            pick = order[i:i + batch]
            loss = nn.functional.cross_entropy(net(x[pick]), y[pick])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(pick)
        print(f"epoch {epoch + 1:>2}/{epochs}  training loss {total / len(x):.4f}", flush=True)
    # PyTorch keeps W as J x K; the accelerator and the spec use K x J.
    return {"W1": net[0].weight.detach().numpy().T, "b1": net[0].bias.detach().numpy(),
            "W2": net[2].weight.detach().numpy().T, "b2": net[2].bias.detach().numpy()}


def main():
    p = argparse.ArgumentParser(description="Train the MNIST network in floating point")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data", default=HERE.parent / "data", help="where MNIST is downloaded to")
    a = p.parse_args()
    x_train, y_train, x_test, y_test = load_mnist(a.data)
    params = train(x_train, y_train, a.epochs, a.seed)
    pick = np.random.default_rng(a.seed).choice(len(x_train), CALIBRATION_IMAGES, replace=False)
    np.savez_compressed(HERE / "mnist_fp32.npz", calibration=x_train[pick], **params)
    np.savez_compressed(HERE / "mnist_test.npz", images=x_test, labels=y_test)

    from quantize import accuracy, float_scores
    print(f"FP32 accuracy: training {accuracy(float_scores(params, x_train), y_train):.2f}%, "
          f"test {accuracy(float_scores(params, x_test), y_test):.2f}%")
    print("Next: python model/quantize.py")


if __name__ == "__main__":
    main()
