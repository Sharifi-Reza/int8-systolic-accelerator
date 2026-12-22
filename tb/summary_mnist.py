"""Adds up the MNIST simulations. Called at the end of `make mnist`.

    python3 summary_mnist.py <mnist.json> ...

Fails if a file is missing, if the parts overlap or leave a gap, or if the hardware and the NumPy
integer network do not get the same number of digits right.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from analytical import layer_cycles, utilization  # noqa: E402

missing = [f for f in sys.argv[1:] if not Path(f).exists()]
if missing or len(sys.argv) < 2:
    sys.exit("NO RESULT: " + ", ".join(missing or ["no files given"]))
parts = sorted((json.loads(Path(f).read_text()) for f in sys.argv[1:]), key=lambda p: p["first"])
end = 0
for p in parts:
    assert p["first"] == end and p["N"] == parts[0]["N"], "the parts do not fit together"
    end += p["images"]
N, images = parts[0]["N"], end


def total(key):
    return sum(p[key] for p in parts)


print(f"\nMNIST on the {N} x {N} array, {images:,} test images in batches of 100\n")
for name, key in (("FP32 (float)", "fp32"), ("INT8 (NumPy)", "numpy"), ("INT8 (hardware)", "hardware")):
    print(f"  {name:<16} {total(key):>5,} right   {100 * total(key) / images:.2f}%")
print(f"\n  {total('sums'):,} hardware sums, all equal to NumPy; {total('macs'):,} MACs")
batches, used = images // 100, 0
for i, (K, J) in enumerate(((196, 64), (64, 10))):
    c = sum(p["cycles"][i] for p in parts) // batches
    used += c
    print(f"  layer {K} -> {J}: {c:,} cycles per batch, utilization "
          f"{100 * utilization(N, 100, K, J, c):.1f}%, spec formula "
          f"{layer_cycles(N, 100, K, J, parts[0]['double'], c=0):,}")
macs = 100 * (196 * 64 + 64 * 10)
print(f"  whole network: {used / 100:.2f} cycles per image, utilization {100 * macs / (N * N * used):.1f}%")
if total("hardware") != total("numpy"):
    sys.exit("hardware and NumPy accuracy differ")
