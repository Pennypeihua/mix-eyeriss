# pe_psum.py
# Python reference for rtl/pe/pe_psum.v: PE pipeline stages 6-7 (MAC + psum
# update) and the psum output phase.
#
# Eyeriss v2:
#   - §II: psums accumulate at 20b; iact signed or unsigned, weight signed
#   - §IV-A / Fig. 17: last two stages do the MAC and write the psum back to
#     the psum SPad or out of the PE; SIMD = 2 -> two psums per cycle
#   - §IV-B: an all-zero count-data pair (gated lane) is not computed
#   - §III-C-3: psums accumulate vertically across the PEs of a column; a PE
#     receives psums from the PE below (or the GLB) and sends the updated
#     psums up. Psum ports carry two psums per transfer (Table II: 40b/port).
#
# When the incoming psum is added is not stated in the paper. Here (as in
# OpenEye's PE.v): a window accumulates locally from 0; at the end the PE
# streams its M0 psums out, two per transfer, each = local + incoming.
#
# The multiplier is a placeholder (plain x * w) until mac_top is ready.

import random
from pathlib import Path

from conv import wrap

PSUM_DEPTH = 32
LANES = 2


def local_psums(beats, iact_signed):
    """beats: list of (iact8, [(row, w8_signed, gated) per lane]).
    Returns the 32-entry psum SPad contents after the window (20b wrapped)."""
    psum = [0] * PSUM_DEPTH
    for x, lanes in beats:
        x = (x & 0xFF) if not iact_signed else (x - 256 if x & 0x80 else x)
        for row, w, gated in lanes:
            if not gated:
                psum[row] = wrap(psum[row] + x * w)
    return psum


def psum_output(local, m0, psum_in):
    """psum_in: list of (in0, in1) pairs, ceil(m0/2) of them.
    Returns list of (out0, out1, last). Rows >= m0 in the last pair carry
    just the incoming value (nothing was accumulated there)."""
    n = (m0 + 1) // 2
    assert len(psum_in) == n
    return [(wrap(local[2 * k] + psum_in[k][0]),
             wrap(local[2 * k + 1] + psum_in[k][1]) if 2 * k + 1 < PSUM_DEPTH else 0,
             k == n - 1) for k in range(n)]


# -----------------------------------------------------------------------------
# Unit vectors for tb/unit/pe_psum_tb.v (hex):
#   C <m0> <iact_signed> <n_beats>
#   <n_beats lines>  <gap> <iact8> then per lane: <row> <w8> <gated>
#   <ceil(m0/2) lines>  I <in0> <in1>
#   <ceil(m0/2) lines>  O <out0> <out1> <last>
# gap = idle cycles before the beat (forwarding with and without gaps).
# Rows: lane 1 row > lane 0 row, as in a decoded column; rows are often drawn
# from a tiny set so the same psum is updated in back-to-back beats.
# -----------------------------------------------------------------------------
def _beat(rng, m0, hot):
    def pick():
        return rng.randrange(min(m0, 3)) if hot else rng.randrange(m0)
    r0 = pick()
    g0 = rng.random() < 0.1
    w0 = 0 if g0 else rng.randint(-128, 127)
    if r0 + 1 < m0 and rng.random() < 0.8:
        r1 = rng.randint(r0 + 1, min(m0 - 1, r0 + 16))
        g1 = rng.random() < 0.1
    else:
        r1, g1 = r0 + 1, True                       # SIMD pad lane
    w1 = 0 if g1 else rng.randint(-128, 127)
    return rng.getrandbits(8), [(r0, w0, g0), (r1, w1, g1)]


def gen_cases(rng, n_random=300):
    cases = []
    for i in range(n_random):
        m0 = rng.choice([1, 2, 3, 4, 7, 12, 16, 31, 32]) if i % 3 else rng.randint(1, 32)
        signed = bool(rng.getrandbits(1))
        hot = rng.random() < 0.5
        beats = [_beat(rng, m0, hot) for _ in range(rng.randint(0, 60))]
        gaps = [0 if rng.random() < 0.6 else rng.randint(1, 3) for _ in beats]
        local = local_psums(beats, signed)
        psum_in = [(wrap(rng.getrandbits(20)), wrap(rng.getrandbits(20))) for _ in range((m0 + 1) // 2)]
        cases.append(dict(m0=m0, signed=signed, beats=beats, gaps=gaps, psum_in=psum_in,
                          out=psum_output(local, m0, psum_in)))
    # large magnitudes: 20b wrap inside the accumulation
    beats = [(0xFF, [(0, 127, False), (1, -128, False)])] * 40
    psum_in = [(0, 0)]
    cases.append(dict(m0=2, signed=False, beats=beats, gaps=[0] * 40, psum_in=psum_in,
                      out=psum_output(local_psums(beats, False), 2, psum_in)))
    return cases


def write_rtl_vectors(out_dir, seed=0):
    rng = random.Random(seed)
    cases = gen_cases(rng)
    path = Path(out_dir) / "pe_psum_vectors.hex"
    m20 = (1 << 20) - 1
    with path.open("w") as f:
        for c in cases:
            f.write(f"C {c['m0']:x} {int(c['signed'])} {len(c['beats']):x}\n")
            for gap, (x, lanes) in zip(c["gaps"], c["beats"]):
                f.write(f"{gap:x} {x:x} " + " ".join(f"{r:x} {w & 0xFF:x} {int(g)}" for r, w, g in lanes) + "\n")
            for a, b in c["psum_in"]:
                f.write(f"I {a & m20:x} {b & m20:x}\n")
            for a, b, last in c["out"]:
                f.write(f"O {a & m20:x} {b & m20:x} {int(last)}\n")
    return path, len(cases)


if __name__ == "__main__":
    # hand check: two beats on the same row, unsigned iact 200
    beats = [(200, [(0, 3, False), (1, 0, True)]), (200, [(0, -1, False), (2, 5, False)])]
    loc = local_psums(beats, iact_signed=False)
    assert loc[0] == 400 and loc[1] == 0 and loc[2] == 1000
    assert local_psums(beats, iact_signed=True)[0] == -112      # 200 as signed = -56
    assert psum_output(loc, 3, [(1, 2), (3, 4)]) == [(401, 2, False), (1003, 4, True)]
    print("hand cases: PASS (4/4)")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    path, n = write_rtl_vectors(out)
    print(f"wrote {n} cases -> {path}")
