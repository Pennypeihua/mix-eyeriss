# conv.py
# Conv-layer reference models, written directly from the definition (no CSC,
# no windows, no SPads) so PE / cluster testbenches have an independent answer.
#
# Eyeriss v2 §II (also docs/plan-v0.5.md §3.3):
#   - iact and weight are 8b fixed point; iact can be configured signed or
#     unsigned (ReLU outputs); weight is signed (project decision, 2026-10-28)
#   - psums accumulate in 20b. The paper does not say what happens on overflow;
#     the RTL wraps (decided 2026-11-07), modelled by wrap(). Every accumulation
#     that wraps prints a warning and is recorded in OVERFLOW_LOG with its layer
#     and position, so a mapping that overflows is visible.
#
# conv1d : one PE's work in the RS dataflow -- one filter row against one
#          ifmap row, C0 input channels, M0 output channels, stride U
#            out[m][e] = sum_{c,s} W[m][c][s] * x[c][e*U + s]
# conv2d : one layer (no padding), = sum over filter rows of conv1d; used by
#          the cluster-level testbenches later
# conv2d_dw : depth-wise CONV (§III, Fig. 9b; MobileNet DW layers): channel
#          groups G = C with one input and one output channel each
#            out[c][f][e] = sum_{r,s} W[c][r][s] * x[c][f*U + r][e*U + s]
# fc     : fully-connected layer (§III, Fig. 9c) = CONV whose filter covers the
#          whole input (R = H, S = W), output M × 1 × 1 -> M values
#
# Bias (U11, decided 2026-11-11): the psum starts at bias[m] instead of 0, then
# the MACs accumulate onto it (bias = initial psum value). bias = None: start
# at 0. The bias width and format are not settled (U12): any int is taken, and
# a bias or a bias + MAC sum that does not fit 20b is warned and logged like any
# other overflow (term = "bias" / "mac").
#
# Raw 8b values: iact_value() turns an 8b iact pattern into its signed or
# unsigned value; check_operands() rejects values outside the 8b ranges.
#
# INT8 only for now; INT4 / INT2 / FP16 references come with Q5 / Q6.

import random
import sys

PSUM_BITS = 20


def wrap(v: int, bits: int = PSUM_BITS) -> int:
    """Two's complement wrap to `bits` (what a bits-wide accumulator holds)."""
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def iact_value(raw: int, signed: bool) -> int:
    """8b iact bit pattern -> value: -128..127 (signed) or 0..255 (unsigned)."""
    raw &= 0xFF
    return raw - 256 if signed and raw >> 7 else raw


def _flat(v):
    if isinstance(v, list):
        for e in v:
            yield from _flat(e)
    else:
        yield v


def check_operands(x, W, iact_signed: bool):
    """iacts in the signed / unsigned 8b range, weights signed 8b."""
    lo, hi = (-128, 127) if iact_signed else (0, 255)
    assert all(lo <= v <= hi for v in _flat(x)), f"iact outside {lo}..{hi}"
    assert all(-128 <= v <= 127 for v in _flat(W)), "weight outside -128..127"


# 20b overflow record: one dict per wrapped accumulation
#   {layer, term, m, f, e, c, r, s, before, product}; f, r = 0 for conv1d;
#   term "bias" (the initial value) has c = r = s = -1
OVERFLOW_LOG = []
OVERFLOW_PRINT_MAX = 5                  # warnings printed per layer, the rest only logged


def _accumulate(acc: int, product: int, bits: int, layer: str, term: str = "mac", **pos) -> int:
    """acc + product, wrapped; records and warns when it does not fit `bits`."""
    total = acc + product
    wrapped = wrap(total, bits)
    if wrapped != total:
        same_layer = sum(o["layer"] == layer for o in OVERFLOW_LOG)
        OVERFLOW_LOG.append(dict(layer=layer, term=term, before=acc, product=product, **pos))
        if same_layer < OVERFLOW_PRINT_MAX:
            print(f"WARNING {bits}b overflow: layer {layer} {term} {pos}: "
                  f"{acc} + {product} = {total} wraps to {wrapped}", file=sys.stderr)
        elif same_layer == OVERFLOW_PRINT_MAX:
            print(f"WARNING layer {layer}: more overflows, see OVERFLOW_LOG", file=sys.stderr)
    return wrapped


def out_width(width: int, s: int, u: int) -> int:
    return (width - s) // u + 1


def _start(bias, m, bits, layer, **pos):
    """Initial psum: 0, or bias[m] (checked against `bits`)."""
    if bias is None:
        return 0
    return _accumulate(0, bias[m], bits, layer, term="bias", m=m, c=-1, r=-1, s=-1, **pos)


def conv1d(x, W, u: int, bits: int = PSUM_BITS, layer: str = "conv1d", bias=None):
    """x: C0 × width iacts, W: M0 × C0 × S weights, bias: M0 values or None.
    Returns M0 × E psums. Accumulation wraps at `bits` after every add, like
    the hardware."""
    c0, width = len(x), len(x[0])
    m0, s = len(W), len(W[0][0])
    assert all(len(W[m]) == c0 for m in range(m0))
    E = out_width(width, s, u)
    out = [[0] * E for _ in range(m0)]
    for m in range(m0):
        for e in range(E):
            acc = _start(bias, m, bits, layer, f=0, e=e)
            for c in range(c0):
                for k in range(s):
                    acc = _accumulate(acc, W[m][c][k] * x[c][e * u + k], bits, layer,
                                      m=m, f=0, e=e, c=c, r=0, s=k)
            out[m][e] = acc
    return out


def conv2d(x, W, u: int, bits: int = PSUM_BITS, layer: str = "conv2d", bias=None):
    """x: C × H × Wd, W: M × C × R × S, bias: M values or None. No padding.
    Returns M × F × E."""
    C, H, Wd = len(x), len(x[0]), len(x[0][0])
    M, R, S = len(W), len(W[0][0]), len(W[0][0][0])
    F, E = out_width(H, R, u), out_width(Wd, S, u)
    out = [[[0] * E for _ in range(F)] for _ in range(M)]
    for m in range(M):
        for f in range(F):
            for e in range(E):
                acc = _start(bias, m, bits, layer, f=f, e=e)
                for c in range(C):
                    for r in range(R):
                        for k in range(S):
                            acc = _accumulate(acc, W[m][c][r][k] * x[c][f * u + r][e * u + k],
                                              bits, layer, m=m, f=f, e=e, c=c, r=r, s=k)
                out[m][f][e] = acc
    return out


def conv2d_dw(x, W, u: int, bits: int = PSUM_BITS, layer: str = "conv2d_dw", bias=None):
    """Depth-wise: x: C × H × Wd, W: C × R × S (one filter per channel),
    bias: C values or None.
    Channel multiplier 1 (docs/baseline-deviations.md). No padding. Returns
    C × F × E. An overflow's layer name carries the channel, its c and m are 0."""
    assert len(W) == len(x)
    return [conv2d([x[c]], [[W[c]]], u, bits, f"{layer} ch{c}",
                   None if bias is None else [bias[c]])[0] for c in range(len(x))]


def fc(x, W, bits: int = PSUM_BITS, layer: str = "fc", bias=None):
    """x: C × H × Wd, W: M × C × H × Wd, bias: M values or None. Returns M outputs."""
    assert len(W[0]) == len(x) and len(W[0][0]) == len(x[0]) and len(W[0][0][0]) == len(x[0][0])
    return [o[0][0] for o in conv2d(x, W, 1, bits, layer, bias)]


def rand_iact(rng, shape, sparsity: float, signed: bool):
    """Nested list of 8b iacts; zero with probability `sparsity`."""
    if len(shape) == 1:
        lo, hi = (-128, 127) if signed else (1, 255)
        return [0 if rng.random() < sparsity else (rng.choice([v for v in range(lo, hi + 1) if v]))
                for _ in range(shape[0])]
    return [rand_iact(rng, shape[1:], sparsity, signed) for _ in range(shape[0])]


def rand_weight(rng, shape, sparsity: float):
    """Nested list of signed 8b weights; zero with probability `sparsity`."""
    return rand_iact(rng, shape, sparsity, signed=True)


if __name__ == "__main__":
    rng = random.Random(0)

    # 1. hand-checked conv1d: C0=1, M0=1, S=3, U=1
    assert conv1d([[1, 2, 3, 4]], [[[1, 0, -1]]], 1) == [[-2, -2]]
    # stride 2, two channels, two filters
    assert conv1d([[1, 2, 3, 4, 5], [1, 1, 1, 1, 1]], [[[1, 1, 1], [0, 0, 0]],
                                                         [[0, 0, 0], [2, 2, 2]]], 2) == [[6, 12], [6, 6]]
    print("conv1d hand cases: PASS (2/2)")

    # 2. 20b wrap: 255 * 127 * 40 = 1 295 400 > 2^19 - 1 = 524 287 -> wraps
    acc = conv1d([[255] * 40], [[[127] * 40]], 1)[0][0]
    assert acc == wrap(255 * 127 * 40) and acc != 255 * 127 * 40
    assert OVERFLOW_LOG and OVERFLOW_LOG[0]["layer"] == "conv1d" and OVERFLOW_LOG[0]["s"] > 0
    OVERFLOW_LOG.clear()
    conv2d([[[100] * 3]], [[[[1] * 3]]], 1)
    assert not OVERFLOW_LOG
    print("20b wrap, overflow recorded: PASS (3/3)")

    # 3. conv2d == sum over filter rows of conv1d (the RS decomposition)
    n = 0
    for _ in range(200):
        C, M, R, S, u = rng.randint(1, 3), rng.randint(1, 4), rng.randint(1, 3), rng.randint(1, 4), rng.randint(1, 2)
        H, Wd = R + u * rng.randint(0, 3), S + u * rng.randint(0, 4)
        x = rand_iact(rng, (C, H, Wd), 0.4, signed=bool(rng.getrandbits(1)))
        W = rand_weight(rng, (M, C, R, S), 0.4)
        ref = conv2d(x, W, u, bits=64)
        F, E = out_width(H, R, u), out_width(Wd, S, u)
        for m in range(M):
            for f in range(F):
                row_sum = [0] * E
                for r in range(R):
                    part = conv1d([x[c][f * u + r] for c in range(C)],
                                  [[W[m][c][r] for c in range(C)]], u, bits=64)[0]
                    row_sum = [a + b for a, b in zip(row_sum, part)]
                assert row_sum == ref[m][f], (m, f)
        n += 1
    print(f"conv2d == sum of conv1d rows: PASS ({n}/{n})")

    # 4. depth-wise == conv2d with a single channel per group; FC == dot product
    n = 0
    for _ in range(100):
        C, R, S, u = rng.randint(1, 4), rng.randint(1, 3), rng.randint(1, 3), rng.randint(1, 2)
        H, Wd = R + u * rng.randint(0, 3), S + u * rng.randint(0, 3)
        x = rand_iact(rng, (C, H, Wd), 0.3, signed=bool(rng.getrandbits(1)))
        Wdw = rand_weight(rng, (C, R, S), 0.3)
        out = conv2d_dw(x, Wdw, u)
        for c in range(C):
            assert out[c] == conv2d([x[c]], [[Wdw[c]]], u)[0]
        M = rng.randint(1, 5)
        Wfc = rand_weight(rng, (M, C, H, Wd), 0.3)
        flat_x = list(_flat(x))
        assert fc(x, Wfc) == [wrap(sum(a * b for a, b in zip(_flat(Wfc[m]), flat_x))) for m in range(M)]
        n += 1
    print(f"depth-wise / FC: PASS ({n}/{n})")

    # 5. 8b operand ranges and raw iact patterns
    assert iact_value(0xFF, True) == -1 and iact_value(0xFF, False) == 255
    check_operands([[0, 255]], [[[-128, 127]]], iact_signed=False)
    for bad in (([[-1]], [[[0]]], False), ([[128]], [[[0]]], True), ([[0]], [[[128]]], True)):
        try:
            check_operands(*bad)
            raise SystemExit(f"FAIL (accepted {bad})")
        except AssertionError:
            pass
    print("operand ranges: PASS (5/5)")

    # 6. bias = initial psum: equals no-bias result + bias while nothing wraps
    n = 0
    for _ in range(100):
        C, M, R, S, u = rng.randint(1, 3), rng.randint(1, 4), rng.randint(1, 3), rng.randint(1, 3), 1
        H, Wd = R + rng.randint(0, 2), S + rng.randint(0, 2)
        x = rand_iact(rng, (C, H, Wd), 0.3, signed=True)
        W = rand_weight(rng, (M, C, R, S), 0.3)
        b = [rng.randint(-50000, 50000) for _ in range(M)]
        ref, got = conv2d(x, W, u), conv2d(x, W, u, bias=b)
        assert got == [[[wrap(v + b[m]) for v in row] for row in ref[m]] for m in range(M)]
        n += 1
    assert conv1d([[1, 2]], [[[3, 4]]], 1, bias=[100]) == [[111]]
    assert conv2d_dw([[[1]], [[2]]], [[[5]], [[7]]], 1, bias=[1, -1]) == [[[6]], [[13]]]
    assert fc([[[1, 1]]], [[[[2, 3]]], [[[1, 1]]]], bias=[10, -2]) == [15, 0]
    print(f"bias as initial psum: PASS ({n + 3}/{n + 3})")

    # 7. bias overflow: the bias itself, and bias + MACs past 2^19 - 1
    OVERFLOW_LOG.clear()
    conv1d([[1]], [[[1]]], 1, bias=[1 << 19], layer="Lb")
    assert OVERFLOW_LOG[-1]["term"] == "bias" and OVERFLOW_LOG[-1]["layer"] == "Lb"
    OVERFLOW_LOG.clear()
    conv1d([[127, 127]], [[[127, 127]]], 1, bias=[(1 << 19) - 20000], layer="Lc")
    o = OVERFLOW_LOG[0]
    assert (o["term"], o["layer"], o["m"], o["e"], o["s"]) == ("mac", "Lc", 0, 0, 1)
    OVERFLOW_LOG.clear()
    print("bias overflow recorded: PASS (2/2)")
