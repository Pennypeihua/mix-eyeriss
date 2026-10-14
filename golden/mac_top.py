# mac_top.py
# Python reference for rtl/MAC/mac_top.v: the precision-dependent arithmetic
# of PE stages 6-7 (docs/module-spec.md, 2026-10-14).
#
#   stage 6 : products of the operand lanes, held in a register inside mac_top
#             a = iact container (16b), b = weight container (16b)
#   stage 7 : acc_out[l] = acc_in[l] + product[l]     (add_sel = 0)
#             acc_out[l] = acc_in[l] + addend[l]      (add_sel = 1, psum output:
#                                                      local + psum from below)
#
# Implemented: MODE_INT8 only -- 2 lanes, lane l = bits [8l+7 : 8l]; iact lane
# signed or unsigned (Eyeriss v2 §II), weight lane signed (Q2-b, not settled);
# 20b two's-complement accumulate. In the PE both iact lanes carry the same
# iact (a = {iact, iact}, SIMD-2 = same iact, two weights), but mac_top treats
# the lanes independently.
# PENDING: INT4 / INT2 (Q6 / Q8 lane count), FP16 (multiplier + FP16 add,
# Q2-c), signed handling inside mult_16x16_dnc (Q2-a / Q2-b).

import random
from pathlib import Path

from conv import wrap

MODE_INT2, MODE_INT4, MODE_INT8, MODE_W16 = 0, 1, 2, 3
LANES = 2
PSUM_BITS = 20


def _s8(v):
    return v - 256 if v & 0x80 else v


def mac_mul(mode, iact_signed, a, b):
    """Stage 6: per-lane products."""
    if mode != MODE_INT8:
        raise NotImplementedError("only MODE_INT8 (PENDING: Q2-a/b, Q2-c, Q6)")
    out = []
    for l in range(LANES):
        x = (a >> (8 * l)) & 0xFF
        w = (b >> (8 * l)) & 0xFF
        out.append((_s8(x) if iact_signed else x) * _s8(w))
    return out


def mac_add(acc_in, rhs):
    """Stage 7: acc_in + product (or + addend), 20b wrap per lane."""
    return [wrap(acc_in[l] + rhs[l], PSUM_BITS) for l in range(LANES)]


# -----------------------------------------------------------------------------
# Vectors for tb/unit/mac_top_tb.v (hex, one per line):
#   M <iact_signed> <a> <b> <acc0> <acc1> <exp0> <exp1>   multiply-accumulate
#   A <acc0> <acc1> <add0> <add1> <exp0> <exp1>            add only (add_sel=1)
# INT8 per lane is exhaustive for both signednesses: vector k gives lane 0 the
# (iact, weight) pair k and lane 1 the pair (k + 12345) mod 65536.
# -----------------------------------------------------------------------------
def write_rtl_vectors(out_dir, seed=0):
    rng = random.Random(seed)
    m20 = (1 << PSUM_BITS) - 1
    corners = [0, 1, -1, (1 << 19) - 1, -(1 << 19), (1 << 19) - 100, -(1 << 19) + 100]
    rnd_acc = lambda: rng.choice(corners) if rng.random() < 0.2 else wrap(rng.getrandbits(20))
    path = Path(out_dir) / "mac_top_vectors.hex"
    n = 0
    with path.open("w") as f:
        for signed in (1, 0):
            for k in range(65536):
                p0, p1 = k, (k + 12345) % 65536
                a = (p0 >> 8) | ((p1 >> 8) << 8)
                b = (p0 & 0xFF) | ((p1 & 0xFF) << 8)
                acc = [rnd_acc(), rnd_acc()]
                exp = mac_add(acc, mac_mul(MODE_INT8, signed, a, b))
                f.write(f"M {signed} {a:x} {b:x} {acc[0] & m20:x} {acc[1] & m20:x} "
                        f"{exp[0] & m20:x} {exp[1] & m20:x}\n")
                n += 1
                if rng.random() < 0.05:                     # interleave add-only cycles
                    acc, add = [rnd_acc(), rnd_acc()], [rnd_acc(), rnd_acc()]
                    exp = mac_add(acc, add)
                    f.write(f"A {acc[0] & m20:x} {acc[1] & m20:x} {add[0] & m20:x} {add[1] & m20:x} "
                            f"{exp[0] & m20:x} {exp[1] & m20:x}\n")
                    n += 1
    return path, n


if __name__ == "__main__":
    assert mac_mul(MODE_INT8, 1, 0x80FF, 0x7F80) == [(-1) * (-128), (-128) * 127]
    assert mac_mul(MODE_INT8, 0, 0x80FF, 0x7F80) == [255 * (-128), 128 * 127]
    assert mac_add([(1 << 19) - 1, 0], [1, -5]) == [-(1 << 19), -5]          # 20b wrap
    print("hand cases: PASS (3/3)")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    path, n = write_rtl_vectors(out)
    print(f"wrote {n} vectors -> {path}")
