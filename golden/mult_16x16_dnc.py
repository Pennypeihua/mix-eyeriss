# mult_16x16_dnc.py
# Python reference for rtl/MAC/mult_16x16_dnc.v (unsigned, v1).
#
# 16-bit operand bus, Devic-style D&C tree, 4 output taps:
#   MODE_INT2 (0) : 8 lanes × (2b × 2b) → 8 × 4b
#   MODE_INT4 (1) : 4 lanes × (4b × 4b) → 4 × 8b
#   MODE_INT8 (2) : 2 lanes × (8b × 8b) → 2 × 16b
#   MODE_W16  (3) : 1 lane  × (16b × 16b) → 32b
#                   (FP16 mantissa = {4'b0, mant[11:0]} on this tap)
# Output is always 32b, lane 0 in the LSBs.
#
# `mult_16x16_dnc` is the reference the testbench checks against. It is
# written per-lane (plain a*b on each lane) so it does NOT share structure
# with the RTL. `mult_16x16_dnc_tree` models the RTL's tree level by level
# and is only used in the self-test to confirm the diagonal-tap claim.

import random
from pathlib import Path

MODE_INT2 = 0
MODE_INT4 = 1
MODE_INT8 = 2
MODE_W16  = 3

# mode -> lane width (bits) of each operand
LANE_W = {MODE_INT2: 2, MODE_INT4: 4, MODE_INT8: 8, MODE_W16: 16}
MODE_NAME = {MODE_INT2: "INT2", MODE_INT4: "INT4", MODE_INT8: "INT8", MODE_W16: "W16"}


def mult_16x16_dnc(a: int, b: int, mode: int) -> int:
    """Per-lane reference: each lane is an independent unsigned multiply."""
    assert 0 <= a < 1 << 16 and 0 <= b < 1 << 16 and mode in LANE_W
    w = LANE_W[mode]
    mask = (1 << w) - 1
    out = 0
    for k in range(16 // w):
        ak = (a >> (w * k)) & mask
        bk = (b >> (w * k)) & mask
        out |= (ak * bk) << (2 * w * k)
    return out & 0xFFFFFFFF


def mult_16x16_dnc_tree(a: int, b: int, mode: int) -> int:
    """Level-by-level model of the RTL tree (self-test only)."""
    A = [(a >> (2 * i)) & 0x3 for i in range(8)]
    B = [(b >> (2 * j)) & 0x3 for j in range(8)]
    L0 = [[A[i] * B[j] for j in range(8)] for i in range(8)]
    L1 = [[(L0[2*p+1][j] << 2) + L0[2*p][j] for j in range(8)] for p in range(4)]
    L2 = [[(L1[p][2*q+1] << 2) + L1[p][2*q] for q in range(4)] for p in range(4)]
    L3 = [[(L2[2*r+1][q] << 4) + L2[2*r][q] for q in range(4)] for r in range(2)]
    L4 = [[(L3[r][2*s+1] << 4) + L3[r][2*s] for s in range(2)] for r in range(2)]
    L5 = [(L4[1][s] << 8) + L4[0][s] for s in range(2)]
    L6 = (L5[1] << 8) + L5[0]

    if mode == MODE_INT2:
        return sum(L0[k][k] << (4 * k) for k in range(8))
    if mode == MODE_INT4:
        return sum(L2[k][k] << (8 * k) for k in range(4))
    if mode == MODE_INT8:
        return sum(L4[k][k] << (16 * k) for k in range(2))
    return L6


# -----------------------------------------------------------------------------
# Test vector generation
# -----------------------------------------------------------------------------
def _pack_lanes(vals, w):
    out = 0
    for k, v in enumerate(vals):
        out |= v << (w * k)
    return out


def gen_vectors(seed: int = 0):
    """
    Returns list of (mode, a, b).
    Per-lane exhaustive for INT2 / INT4 / INT8: vector k gives lane i the
    operand pair index (k + offset_i) mod N, so every lane sees every pair
    exactly once and the lanes carry different values at the same time.
    W16: corners + FP16-mantissa-shaped + random (4096² exhaustive is too big
    for a vector file; revisit if needed).
    """
    rng = random.Random(seed)
    vecs = []

    for mode, offsets in ((MODE_INT2, [0, 3, 6, 9, 12, 15, 2, 5]),
                          (MODE_INT4, [0, 67, 134, 201]),
                          (MODE_INT8, [0, 12345])):
        w = LANE_W[mode]
        n = 1 << (2 * w)            # number of (a_lane, b_lane) pairs
        for k in range(n):
            idx = [(k + off) % n for off in offsets]
            a = _pack_lanes([x >> w for x in idx], w)
            b = _pack_lanes([x & ((1 << w) - 1) for x in idx], w)
            vecs.append((mode, a, b))

    corners = [0x0000, 0x0001, 0xFFFF, 0x8000, 0x7FFF, 0x5555, 0xAAAA,
               0x00FF, 0xFF00, 0x0FFF, 0x0800]
    for mode in LANE_W:
        for a in corners:
            for b in corners:
                vecs.append((mode, a, b))
        for _ in range(5000):
            vecs.append((mode, rng.getrandbits(16), rng.getrandbits(16)))

    # FP16 mantissa through MODE_W16: {4'b0, 1, frac[9:0]} padded to 12b
    for _ in range(5000):
        ma = 0x400 | rng.getrandbits(10)
        mb = 0x400 | rng.getrandbits(10)
        vecs.append((MODE_W16, ma, mb))
    return vecs


if __name__ == "__main__":
    rng = random.Random(1)

    # self-test 1: tree model == per-lane reference
    for _ in range(20000):
        a, b, m = rng.getrandbits(16), rng.getrandbits(16), rng.randrange(4)
        assert mult_16x16_dnc_tree(a, b, m) == mult_16x16_dnc(a, b, m), (m, a, b)
    print("tree model vs per-lane reference: PASS (20000 cases)")

    # self-test 2: W16 tap == plain 16x16 product
    for _ in range(20000):
        a, b = rng.getrandbits(16), rng.getrandbits(16)
        assert mult_16x16_dnc(a, b, MODE_W16) == a * b
    print("MODE_W16 == a*b: PASS (20000 cases)")

    # write vectors for tb/unit/mult_16x16_dnc_tb.v
    vecs = gen_vectors()
    out = Path(__file__).resolve().parent.parent / "build" / "mult_16x16_dnc_vectors.hex"
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as f:
        for mode, a, b in vecs:
            f.write(f"{mode:x} {a:04x} {b:04x} {mult_16x16_dnc(a, b, mode):08x}\n")
    print(f"wrote {len(vecs)} vectors -> {out}")
