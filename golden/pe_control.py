# pe_control.py
# Python reference for rtl/pe/pe_control.v, pipeline stages 1-5 (one window).
#
# Eyeriss v2 §IV-A (sparse PE):
#   - iact stream is split into non-overlapping C0×U segments, each CSC
#     encoded separately; the PE works on a window of C0×S iacts.
#   - weight matrix is M0 × (C0·S), one CSC column per window position.
#   - iact is read before weight; a weight column is read only for a
#     non-zero iact (stages 1-2 iact, stages 3-5 weight; 6-7 MAC + psum).
#   - every MAC of one window accumulates into the same M0 psums.
#
# Window position -> weight column (this project's mapping; the paper gives
# the window / segment sizes but not the RTL addressing):
#   segment k of the window holds window positions k*C0U .. k*C0U + C0U-1, so
#   an iact at row r of segment k is window position p = k*C0U + r, and it
#   multiplies weight column p. The window covers ceil(C0S / C0U) segments;
#   positions p >= C0S (tail of the last segment, i.e. the next window) are
#   skipped. Required ordering inside a segment: (spatial u, channel c) ->
#   r = u*C0 + c, and weight column (s, c) -> p = s*C0 + c, so the two agree.
#
# Zero iacts (data == 0: dense-mode zeros and count-overflow placeholders) do
# not fetch weights. Window sliding (replacing the front segment) is NOT part
# of this model yet: segments 0 .. n_seg-1 of the iact SPad are one window.
#
# Output (one per weight-SPad word = one MAC-stage beat, SIMD = 2):
#   (iact, [(row, weight, gated) for lane 0, 1])   row = psum address

import math
import random
from pathlib import Path

from csc_encode import csc_encode_columns, iact_spad_image, weight_spad_image, SIMD
from csc_decode import column_beats


def pe_window_ops(segments, W, c0u, c0s, iact_dense=False, wght_dense=False):
    """segments: list of iact segments (each C0U ints), W: M0 × C0S weights.
    Returns (images, ops). images = dict of SPad images + config."""
    m0 = len(W)
    n_seg = math.ceil(c0s / c0u)
    assert len(segments) == n_seg and all(len(s) == c0u for s in segments)
    i_starts, i_words, i_fill = iact_spad_image(csc_encode_columns(segments, dense=iact_dense))
    w_cols = [[W[m][p] for m in range(m0)] for p in range(c0s)]
    w_starts, w_words, w_fill = weight_spad_image(csc_encode_columns(w_cols, dense=wght_dense))
    i_dcw = c0u if iact_dense else None
    w_dcw = math.ceil(m0 / SIMD) if wght_dense else None

    ops = []
    for k in range(n_seg):
        for _, [(r, x, _g)] in column_beats(i_starts, i_words, i_fill, 1, k, i_dcw):
            p = k * c0u + r
            if x == 0 or p >= c0s:
                continue
            for _, lanes in column_beats(w_starts, w_words, w_fill, SIMD, p, w_dcw):
                ops.append((x, lanes))

    images = dict(i_sparse=int(not iact_dense), i_n_cols=len(i_starts), i_fill=i_fill,
                  i_dcw=i_dcw or 0, i_addr=[] if iact_dense else i_starts, i_data=i_words,
                  w_sparse=int(not wght_dense), w_n_cols=len(w_starts), w_fill=w_fill,
                  w_dcw=w_dcw or 0, w_addr=[] if wght_dense else w_starts, w_data=w_words,
                  c0u=c0u, c0s=c0s, n_seg=n_seg)
    return images, ops


def psums_from_ops(ops, m0):
    psum = [0] * m0
    for x, lanes in ops:
        for row, w, gated in lanes:
            if not gated:
                psum[row] += x * w
    return psum


def psums_dense(segments, W, c0u, c0s):
    window = [v for seg in segments for v in seg][:c0s]
    return [sum(W[m][p] * window[p] for p in range(c0s)) for m in range(len(W))]


# -----------------------------------------------------------------------------
# RTL vectors for tb/unit/pe_control_tb.v (hex, one item per line):
#   C i_sparse i_n_cols i_fill i_dcw w_sparse w_n_cols w_fill w_dcw c0u c0s n_seg
#     n_iaddr n_idata n_waddr n_wdata n_ops
#   <iact addr words> <iact data words> <weight addr words> <weight data words>
#   <n_ops lines> iact(8b) then per lane: row weight(8b) gated
# -----------------------------------------------------------------------------
def _nz(rng):
    return rng.choice([v for v in range(-128, 128) if v])


def gen_cases(rng, n_random=500):
    cases = []

    def add(segments, W, c0u, c0s, idn=False, wdn=False):
        try:
            img, ops = pe_window_ops(segments, W, c0u, c0s, idn, wdn)
        except AssertionError:           # does not fit the SPads
            return
        assert psums_from_ops(ops, len(W)) == psums_dense(segments, W, c0u, c0s)
        cases.append((img, ops))

    # directed: CONV1-like window (C0=1, S=11, U=4 -> 3 segments, tail of the
    # last one skipped), all-zero iacts, all-zero weights, one 16-wide segment
    # against a 32×16 weight matrix
    add([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], [[1] * 11] * 4, 4, 11)
    add([[0] * 4] * 3, [[3] * 11] * 4, 4, 11)
    add([[1] * 4] * 3, [[0] * 11] * 4, 4, 11)
    add([[7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], [[_nz(rng) for _ in range(16)] for _ in range(32)], 16, 16)

    for i in range(n_random):
        c0 = rng.randint(1, 4)
        u = rng.randint(1, 4)
        s = rng.randint(1, 16 // c0)
        c0u, c0s = c0 * u, c0 * s
        n_seg = math.ceil(c0s / c0u)
        if n_seg > 9:
            continue
        m0 = rng.randint(1, 32)
        isp, wsp = rng.choice([0.0, 0.3, 0.6, 0.9]), rng.choice([0.0, 0.3, 0.6, 0.9, 1.0])
        segments = [[0 if rng.random() < isp else _nz(rng) for _ in range(c0u)] for _ in range(n_seg)]
        W = [[0 if rng.random() < wsp else _nz(rng) for _ in range(c0s)] for _ in range(m0)]
        add(segments, W, c0u, c0s, idn=(i % 5 == 3), wdn=(i % 5 == 4))
    return cases


def write_rtl_vectors(out_dir, seed=0):
    rng = random.Random(seed)
    cases = gen_cases(rng)
    path = Path(out_dir) / "pe_control_vectors.hex"
    n_ops = 0
    with path.open("w") as f:
        for img, ops in cases:
            f.write("C " + " ".join(f"{img[k]:x}" for k in (
                "i_sparse", "i_n_cols", "i_fill", "i_dcw", "w_sparse", "w_n_cols", "w_fill",
                "w_dcw", "c0u", "c0s", "n_seg")) +
                f" {len(img['i_addr']):x} {len(img['i_data']):x} {len(img['w_addr']):x}"
                f" {len(img['w_data']):x} {len(ops):x}\n")
            for key in ("i_addr", "i_data", "w_addr", "w_data"):
                for v in img[key]:
                    f.write(f"{v:x}\n")
            for x, lanes in ops:
                f.write(f"{x & 0xFF:x} " + " ".join(
                    f"{row:x} {w & 0xFF:x} {int(g)}" for row, w, g in lanes) + "\n")
            n_ops += len(ops)
    return path, len(cases), n_ops


if __name__ == "__main__":
    rng = random.Random(1)

    # self-test: the MAC op stream reproduces the dense window psums
    n = 0
    for _ in range(3000):
        c0, u = rng.randint(1, 4), rng.randint(1, 4)
        s = rng.randint(1, 16 // c0)
        c0u, c0s = c0 * u, c0 * s
        if math.ceil(c0s / c0u) > 9:
            continue
        m0 = rng.randint(1, 32)
        sp = rng.random()
        segs = [[0 if rng.random() < sp else _nz(rng) for _ in range(c0u)]
                for _ in range(math.ceil(c0s / c0u))]
        W = [[0 if rng.random() < sp else _nz(rng) for _ in range(c0s)] for _ in range(m0)]
        for idn, wdn in ((False, False), (True, False), (False, True), (True, True)):
            try:
                _, ops = pe_window_ops(segs, W, c0u, c0s, idn, wdn)
            except AssertionError:
                continue
            assert psums_from_ops(ops, m0) == psums_dense(segs, W, c0u, c0s)
            n += 1
    print(f"op stream == dense window psums: PASS ({n}/{n})")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    path, n_cases, n_ops = write_rtl_vectors(out)
    print(f"wrote {n_cases} cases / {n_ops} MAC beats -> {path}")
