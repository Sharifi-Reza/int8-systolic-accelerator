"""Cycle-by-cycle model of the N x N weight-stationary array (Phase 0).

SystolicArray.step() is one clock edge: every next value is computed from the
values held before the edge, as flip-flops do. The model has the PE registers,
the shadow weight registers, the input skew and the output de-skew, so its
printout can be compared with the RTL register by register.

Cycle numbers: cycle c is the interval in which the array sees the inputs
passed to the c-th step() call. Registers written by that step are visible in
cycle c + 1.

    python model/cycle_model.py              all three demos
    python model/cycle_model.py grid         N = 3 grid, load + first 8 streaming cycles
    python model/cycle_model.py b2b          two back-to-back tiles
    python model/cycle_model.py early        preload one cycle too early
"""
import sys
from dataclasses import dataclass, field

import numpy as np

from golden import as_int8, matmul_int8

BUBBLE = -1  # tag of a cycle with no valid vector


def clog2(n):
    return int(n - 1).bit_length()


class SystolicArray:
    """Registers of the array. Row i is the top-to-bottom index, column j left to right."""

    def __init__(self, N, rng=None):
        """rng: if given, registers power up with random values instead of zero."""
        self.N = N
        self.PSW = 16 + clog2(N)  # partial-sum width from the spec
        shape = (N, N)
        if rng is None:
            i8 = lambda s: np.zeros(s, np.int64)
        else:
            i8 = lambda s: rng.integers(-128, 128, s, dtype=np.int64)
        # PE registers
        self.w_shadow = i8(shape)
        self.w_active = i8(shape)
        self.a = i8(shape)
        self.ps = i8(shape)
        self.swap = np.zeros(shape, bool)
        # `tag` stands for the valid bit. It also remembers which vector this is,
        # which the RTL does not need but the printout does.
        self.tag = np.full(shape, BUBBLE)
        # Input skew: row i uses the first i entries. De-skew: column j uses N-1-j.
        self.sk_a, self.sk_swap = i8(shape), np.zeros(shape, bool)
        self.sk_tag = np.full(shape, BUBBLE)
        self.ds_ps, self.ds_tag = i8(shape), np.full(shape, BUBBLE)
        self.cycle = 0
        self.trace = None

    def output(self):
        """Aligned output row after the de-skew: (tags, sums), one entry per column."""
        N = self.N
        tags, sums = np.empty(N, np.int64), np.empty(N, np.int64)
        for j in range(N):
            d = N - 1 - j
            tags[j] = self.ds_tag[d - 1, j] if d else self.tag[N - 1, j]
            sums[j] = self.ds_ps[d - 1, j] if d else self.ps[N - 1, j]
        return tags, sums

    def step(self, x_in, tag_in=BUBBLE, swap_in=False, load_w=False, w_in=None, en=True):
        """One clock edge.

        x_in    N activations, all from the same vector (the skew is inside)
        tag_in  vector number, or BUBBLE when x_in is not valid
        swap_in high with the first vector of a new tile
        load_w  shift the weight chain by one row; w_in enters at the top
        en      moves activations, sums, flags, skew and de-skew. Loading does not need it.
        """
        N = self.N

        # ---- values seen by the PEs during this cycle (combinational) ----
        left_a = np.array([x_in[i] if i == 0 else self.sk_a[i - 1, i] for i in range(N)])
        left_tag = np.array([tag_in if i == 0 else self.sk_tag[i - 1, i] for i in range(N)])
        left_swap = np.array([swap_in if i == 0 else self.sk_swap[i - 1, i] for i in range(N)])
        a_in = np.column_stack([left_a, self.a[:, :-1]])
        tag_in_pe = np.column_stack([left_tag, self.tag[:, :-1]])
        swap_pe = np.column_stack([left_swap, self.swap[:, :-1]]).astype(bool)
        ps_in = np.vstack([np.zeros((1, N), np.int64), self.ps[:-1]])
        w = np.where(swap_pe, self.w_shadow, self.w_active)
        ps_next = ps_in + a_in * w

        if self.trace is not None:
            self.trace.append(dict(
                cycle=self.cycle, tag=tag_in_pe.copy(), a=a_in.copy(), w=w.copy(),
                swap=swap_pe.copy(), ps_in=ps_in.copy(), ps_out=ps_next.copy(),
                shadow=self.w_shadow.copy(), load_w=load_w,
                w_in=None if w_in is None else np.array(w_in), en=en))

        # ---- clock edge: all next values were computed from the old ones ----
        if load_w:
            self.w_shadow = np.vstack([np.asarray(w_in, np.int64)[None], self.w_shadow[:-1]])
        if en:
            lim = 2 ** (self.PSW - 1)
            valid = tag_in_pe != BUBBLE
            if np.any(valid & ((ps_next < -lim) | (ps_next >= lim))):
                raise OverflowError(f"partial sum exceeds PSW={self.PSW} in cycle {self.cycle}")
            self.ds_ps = np.vstack([self.ps[-1:], self.ds_ps[:-1]])
            self.ds_tag = np.vstack([self.tag[-1:], self.ds_tag[:-1]])
            self.a, self.ps, self.tag, self.swap = a_in, ps_next, tag_in_pe, swap_pe
            self.w_active = w
            self.sk_a = np.vstack([np.asarray(x_in, np.int64)[None], self.sk_a[:-1]])
            self.sk_tag = np.vstack([np.full((1, N), tag_in), self.sk_tag[:-1]])
            self.sk_swap = np.vstack([np.full((1, N), swap_in), self.sk_swap[:-1]])
        self.cycle += 1


@dataclass
class Run:
    outputs: list               # one M x N int64 array per tile
    cycles: int                 # first load cycle to last aligned output registered
    preload_start: list         # cycle of each tile's first weight-load cycle
    stream_start: list          # cycle in which each tile's first vector enters PE(0,0)
    trace: list = field(repr=False, default=None)


def run_tiles(tiles, preload_shift=0, start_shift=0, freeze_when_waiting=False,
              rng=None, trace=False):
    """Stream a list of (X, W) tiles back to back with double-buffered weights.

    Schedule from the spec, for a tile whose first vector enters in cycle s:
        next preload starts in cycle s + 2N - 2
        next tile starts in cycle    s + max(M, 3N - 2)

    preload_shift, start_shift  move those two events (-1 is one cycle too early)
    freeze_when_waiting         when M < 3N - 2, drop `en` while waiting instead of
                                sending bubbles (shows why that is wrong)
    rng                         random power-up state, and junk on idle inputs
    """
    tiles = [(as_int8("X", X).astype(np.int64), as_int8("W", W).astype(np.int64)) for X, W in tiles]
    N = tiles[0][1].shape[0]
    for X, W in tiles:
        if W.shape != (N, N) or X.shape[1] != N or X.shape[0] < 1:
            raise ValueError(f"expected X M x {N} and W {N} x {N}, got {X.shape} and {W.shape}")

    # When does each tile load and stream?
    preload, start = [0], [N]
    for X, _ in tiles[:-1]:
        s = start[-1]
        preload.append(s + 2 * N - 2 + preload_shift)
        start.append(s + max(X.shape[0], 3 * N - 2) + start_shift)

    loads, streams = {}, {}
    for t, (X, W) in enumerate(tiles):
        for r in range(N):  # the bottom row goes in first
            if preload[t] + r in loads:
                raise ValueError("two preloads overlap")
            loads[preload[t] + r] = W[N - 1 - r]
        for m in range(X.shape[0]):
            if start[t] + m in streams:
                raise ValueError("two tiles overlap")
            streams[start[t] + m] = (X[m], t, m)

    base = np.cumsum([0] + [X.shape[0] for X, _ in tiles])
    out = [np.zeros((X.shape[0], N), np.int64) for X, _ in tiles]
    arr = SystolicArray(N, rng)
    if trace:
        arr.trace = []
    junk = (lambda: np.zeros(N, np.int64)) if rng is None else (lambda: rng.integers(-128, 128, N))
    total, got, limit = base[-1], 0, start[-1] + tiles[-1][0].shape[0] + 10 * N + 10
    done_cycle = None
    while got < total:
        c = arr.cycle
        if c > limit:
            raise RuntimeError("outputs did not all arrive")
        load = c in loads
        x, tag, swap, en = junk(), BUBBLE, False, True
        if c in streams:
            x, t, m = streams[c]
            tag, swap = base[t] + m, m == 0
        elif freeze_when_waiting and start[0] < c < start[-1]:
            en = False
        arr.step(x, tag, swap, load, loads[c] if load else junk(), en)
        tags, sums = arr.output()
        if en and np.any(tags != BUBBLE):
            if not np.all(tags == tags[0]):
                raise RuntimeError(f"de-skew misaligned after cycle {c}: {tags}")
            t = int(np.searchsorted(base, tags[0], side="right") - 1)
            out[t][tags[0] - base[t]] = sums
            got += 1
            done_cycle = arr.cycle  # edges seen so far, counted from the first load cycle
    return Run(out, done_cycle, preload, start, arr.trace)


# ---------------------------------------------------------------- printing

def format_grid(rec, names):
    """One traced cycle as text. Each cell: vector, a x w (* = swapping), ps_in -> ps_out."""
    N = rec["a"].shape[0]
    head = f"cycle {rec['cycle']}"
    if rec["load_w"]:
        head += f"   load: row {rec['w_in'].tolist()} enters at the top"
    lines = [head]
    width = 25
    for i in range(N):
        cells = []
        for j in range(N):
            tag = rec["tag"][i, j]
            if tag == BUBBLE:
                cells.append(f"{'.':^{width}}")
            else:
                star = "*" if rec["swap"][i, j] else " "
                text = (f"{names[tag]:>3} {rec['a'][i, j]:>3}x{rec['w'][i, j]:<3}{star}"
                        f"{rec['ps_in'][i, j]:>4}->{rec['ps_out'][i, j]:<4}")
                cells.append(f"{text:<{width}}")
        lines.append(f"  row {i} |" + "|".join(cells) + "|   shadow " +
                     " ".join(f"{v:>3}" for v in rec["shadow"][i]))
    return "\n".join(lines)


X_DEMO = np.array([[1, 2, 3], [4, 5, 6], [-1, 0, 2], [7, -8, 9]])
W_DEMO = np.array([[1, 2, 3], [4, 5, 6], [7, 8, -9]])
W_DEMO2 = np.array([[11, 12, 13], [14, 15, 16], [17, 18, 19]])

LEGEND = ("Cell: vector, a x w, ps_in->ps_out. '*' = swap flag here, so w comes from the shadow "
          "register.\n'.' = no valid vector. 'shadow' = shadow registers during the cycle.")


def demo_grid():
    r = run_tiles([(X_DEMO, W_DEMO)], trace=True)
    print("== N = 3, one tile, M = 4: load (cycles 0-2), then the first 8 streaming cycles ==")
    print(f"X = {X_DEMO.tolist()}\nW = {W_DEMO.tolist()}\n{LEGEND}\n")
    for rec in r.trace[:3 + 8]:
        print(format_grid(rec, ["x0", "x1", "x2", "x3"]), "\n")
    print("Y from the array =", r.outputs[0].tolist())
    print("matmul_int8      =", matmul_int8(X_DEMO, W_DEMO).tolist())
    print(f"cycles = {r.cycles}, M + 3N - 2 = {4 + 9 - 2}\n")


def demo_b2b():
    M = 7  # = 3N - 2, the shortest tile that hides the whole preload
    X = np.resize(X_DEMO, (M, 3))
    r = run_tiles([(X, W_DEMO), (X, W_DEMO2)], trace=True)
    names = [f"A{m}" for m in range(M)] + [f"B{m}" for m in range(M)]
    print("== N = 3, two back-to-back tiles A and B, M = 7 = 3N - 2 ==")
    print(f"A streams from cycle {r.stream_start[0]}, B preloads from cycle {r.preload_start[1]}, "
          f"B streams from cycle {r.stream_start[1]}\n{LEGEND}\n")
    for rec in r.trace[r.preload_start[1] - 1:r.stream_start[1] + 5]:
        print(format_grid(rec, names), "\n")
    for name, W, Y in zip("AB", (W_DEMO, W_DEMO2), r.outputs):
        print(f"tile {name} equals matmul_int8:", np.array_equal(Y, matmul_int8(X, W)))
    print(f"cycles = {r.cycles}, max(M, 3N-2) + M + 3N - 2 = {7 + 7 + 7}\n")


def demo_early():
    M = 7
    X = np.resize(X_DEMO, (M, 3))
    tiles = [(X, W_DEMO), (X, W_DEMO2)]
    good, bad = run_tiles(tiles, trace=True), run_tiles(tiles, preload_shift=-1, trace=True)
    c = good.stream_start[0] + 4  # the swap flag reaches PE(2,2) here
    names = [f"A{m}" for m in range(M)] + [f"B{m}" for m in range(M)]
    print("== N = 3, preload of tile B one cycle too early ==")
    print(f"The swap flag reaches PE(2,2) in cycle {c}.\n{LEGEND}\n")
    for title, r in (("on time", good), ("one cycle early", bad)):
        print(f"--- {title}: preload of B starts in cycle {r.preload_start[1]}")
        for rec in r.trace[c - 1:c + 1]:
            print(format_grid(rec, names), "\n")
    print(f"PE(2,2) weight for tile A: on time {good.trace[c]['w'][2, 2]}, "
          f"early {bad.trace[c]['w'][2, 2]}  (W_A[2][2] = {W_DEMO[2, 2]}, W_A[1][2] = {W_DEMO[1, 2]})")
    for name, W, Y in zip("AB", (W_DEMO, W_DEMO2), bad.outputs):
        diff = Y - matmul_int8(X, W)
        print(f"tile {name} errors by column (rows are vectors):\n{diff}")
    print()


if __name__ == "__main__":
    demos = {"grid": demo_grid, "b2b": demo_b2b, "early": demo_early}
    picked = sys.argv[1:] or list(demos)
    for name in picked:
        if name not in demos:
            sys.exit(f"unknown demo {name!r}; choose from {', '.join(demos)}")
        demos[name]()
