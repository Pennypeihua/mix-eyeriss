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
# of this model yet: segments 0 .. n_segment-1 of the iact SPad are one window.
#
# Output (one per weight-SPad entry = one MAC-stage beat, SIMD = 2):
#   (iact, [(row, weight, gated) for lane 0, 1])   row = psum address

import math
import random
from pathlib import Path

from csc_encode import csc_encode_columns, iact_spad_image, weight_spad_image, SIMD
from csc_decode import column_beats
from conv import conv1d, wrap, rand_iact, rand_weight


def pe_window_ops(segments, W, c0u, c0s, iact_dense=False, wght_dense=False):
    """segments: list of iact segments (each C0U ints), W: M0 × C0S weights.
    Returns (images, ops). images = dict of SPad images + config."""
    m0 = len(W)
    n_segment = math.ceil(c0s / c0u)
    assert len(segments) == n_segment and all(len(s) == c0u for s in segments)
    i_starts, i_entries, i_n_entry = iact_spad_image(csc_encode_columns(segments, dense=iact_dense))
    w_cols = [[W[m][p] for m in range(m0)] for p in range(c0s)]
    w_starts, w_entries, w_n_entry = weight_spad_image(csc_encode_columns(w_cols, dense=wght_dense))
    i_dcw = c0u if iact_dense else None
    w_dcw = math.ceil(m0 / SIMD) if wght_dense else None

    ops = []
    for k in range(n_segment):
        for _, [(r, x, _g)] in column_beats(i_starts, i_entries, i_n_entry, 1, k, i_dcw):
            p = k * c0u + r
            if x == 0 or p >= c0s:
                continue
            for _, lanes in column_beats(w_starts, w_entries, w_n_entry, SIMD, p, w_dcw):
                ops.append((x, lanes))

    images = dict(i_sparse=int(not iact_dense), i_n_segment=len(i_starts), i_n_entry=i_n_entry,
                  i_dcw=i_dcw or 0, i_addr=[] if iact_dense else i_starts, i_data=i_entries,
                  w_sparse=int(not wght_dense), w_n_segment=len(w_starts), w_n_entry=w_n_entry,
                  w_dcw=w_dcw or 0, w_addr=[] if wght_dense else w_starts, w_data=w_entries,
                  c0u=c0u, c0s=c0s, n_segment=n_segment, m0=m0)
    return images, ops


def psums_from_ops(ops, m0, iact_signed=True):
    """Accumulate the MAC op stream. The SPads hold raw 8b iacts; an unsigned
    iact (iact_signed=False) is reinterpreted as 0..255 like the MAC would."""
    psum = [0] * m0
    for x, lanes in ops:
        if not iact_signed:
            x &= 0xFF
        for row, w, gated in lanes:
            if not gated:
                psum[row] += x * w
    return psum


def psums_dense(segments, W, c0u, c0s):
    window = [v for segment in segments for v in segment][:c0s]
    return [sum(W[m][p] * window[p] for p in range(c0s)) for m in range(len(W))]


# -----------------------------------------------------------------------------
# RTL vectors for tb/unit/pe_control_tb.v (hex, one item per line):
#   C i_sparse i_n_segment i_n_entry i_dcw w_sparse w_n_segment w_n_entry w_dcw c0u c0s n_segment
#     n_iaddr n_idata n_waddr n_wdata n_ops
#     sw_head sw_newest sw_tail sw_full(9b mask) sw_dense_base m0
#   <iact addr entries> <iact data entries> <weight addr entries> <weight data entries>
#   (sliding-row cases: the 9 addr / 16 data entries are the whole iact buffer)
#   <n_ops lines> iact(8b) then per lane: row weight(8b) gated
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# One PE, one 1D convolution (RS dataflow): one filter row × one ifmap row.
#   x: C0 × width iacts, W: M0 × C0 × S weights, stride U
#   iact segment j = positions j*U .. j*U+U-1, all channels, r = u*C0 + c
#   weight column p = s*C0 + c
#   window f = segments f .. f + n_segment - 1, n_segment = ceil(S / U); it produces
#   output column f (M0 psums).
# Window sliding in the RTL (2026-10-14, paper §IV-A): one segment replaced
# per slide -- the iact SPads are a sliding-window buffer (golden/pe_load.py IactSlidingWindow); window 0
# loads its ceil(S/U) segments (reset), every later window loads one segment
# (loads[f]); weights are loaded once per row. The per-window SPad images
# below are what a full reload would write (still used by the stage 1-5 unit
# testbenches); write_pe_top_vectors sends the sliding packets.
# -----------------------------------------------------------------------------
def row_segments(x, u):
    c0, width = len(x), len(x[0])
    n = math.ceil(width / u)
    return [[x[c][j * u + k] if j * u + k < width else 0
             for k in range(u) for c in range(c0)] for j in range(n)]


def weight_matrix(W):
    """M0 × C0 × S -> M0 × (C0·S), column p = s*C0 + c."""
    c0, s = len(W[0]), len(W[0][0])
    return [[W[m][p % c0][p // c0] for p in range(c0 * s)] for m in range(len(W))]


def pe_conv1d(x, W, u, iact_dense=False, wght_dense=False):
    """Returns (windows, loads): windows[e] = (images, ops) of window e,
    loads[e] = segment indices written into the iact SPad before window e."""
    c0, s = len(x), len(W[0][0])
    F = (len(x[0]) - s) // u + 1
    n_segment = math.ceil(s / u)
    segment_list = row_segments(x, u)
    segment_list += [[0] * (c0 * u)] * max(0, F - 1 + n_segment - len(segment_list))
    Wm = weight_matrix(W)
    windows, loads = [], []
    for f in range(F):
        loads.append(list(range(n_segment)) if f == 0 else [f + n_segment - 1])
        windows.append(pe_window_ops(segment_list[f:f + n_segment], Wm, c0 * u, c0 * s, iact_dense, wght_dense))
    return windows, loads


# -----------------------------------------------------------------------------
# PE 1D-conv vectors for tb/pe/pe_conv1d_tb.v (v1 = full iact reload per window)
#   R <c0> <u> <s> <m0> <F> <iact_signed> <w_sparse> <w_n_segment> <w_n_entry> <w_dcw>
#     <c0u> <c0s> <n_segment> <n_waddr> <n_wdata>
#   <weight addr entries> <weight data entries>
#   per window:
#   W <i_sparse> <i_n_segment> <i_n_entry> <i_dcw> <n_iaddr> <n_idata> <n_ops>
#   <iact addr entries> <iact data entries>
#   <n_ops lines>  iact(8b) then per lane: row weight(8b) gated
#   P <M0 psums, 20b two's complement, hex>
# -----------------------------------------------------------------------------
def gen_conv1d_cases(rng, n_random=150):
    from pe_mapping import map_pe, PEMappingError
    cases = []

    def add(x, W, u, signed, idn, wdn):
        try:            # limit checks + op stream == conv1d (golden/pe_mapping.py)
            m = map_pe(x, W, len(W), len(x), len(W[0][0]), u, signed, idn, wdn)
        except PEMappingError:
            return
        cases.append(m.as_case())

    # directed: AlexNet CONV1 filter row (S=11, U=4; Eyeriss v2 Table III gives
    # C0=1, M0=12 for CONV1), unsigned iacts
    add(rand_iact(rng, (1, 11 + 4 * 6), 0.3, False), rand_weight(rng, (12, 1, 11), 0.5), 4, False, False, False)
    # CONV3-like S=3, U=1, signed
    add(rand_iact(rng, (4, 12), 0.5, True), rand_weight(rng, (32, 4, 3), 0.6), 1, True, False, False)
    for i in range(n_random):
        c0, u = rng.randint(1, 4), rng.randint(1, 4)
        s = rng.randint(1, 16 // c0)
        if math.ceil(s / u) > 9:
            continue
        m0, width = rng.randint(1, 32), s + u * rng.randint(0, 5)
        signed = bool(rng.getrandbits(1))
        sp = rng.choice([0.0, 0.3, 0.6, 0.9])
        add(rand_iact(rng, (c0, width), sp, signed), rand_weight(rng, (m0, c0, s), sp), u, signed,
            i % 4 == 2, i % 4 == 3)
    return cases


def write_conv1d_vectors(out_dir, seed=0, cases=None, name="pe_conv1d"):
    if cases is None:
        cases = gen_conv1d_cases(random.Random(seed))
    path = Path(out_dir) / f"{name}_vectors.hex"
    n_win = n_ops = 0
    with path.open("w") as fh:
        for c in cases:
            img0 = c["windows"][0][0]
            m0, c0, s = len(c["W"]), len(c["x"]), len(c["W"][0][0])
            fh.write(f"R {c0:x} {c['u']:x} {s:x} {m0:x} {len(c['windows']):x} {int(c['signed'])} "
                    + " ".join(f"{img0[k]:x}" for k in ("w_sparse", "w_n_segment", "w_n_entry", "w_dcw",
                                                       "c0u", "c0s", "n_segment"))
                    + f" {len(img0['w_addr']):x} {len(img0['w_data']):x}\n")
            for v in img0["w_addr"] + img0["w_data"]:
                fh.write(f"{v:x}\n")
            for f, (img, ops) in enumerate(c["windows"]):
                assert img["w_data"] == img0["w_data"] and img["w_addr"] == img0["w_addr"]
                fh.write(f"W {img['i_sparse']:x} {img['i_n_segment']:x} {img['i_n_entry']:x} {img['i_dcw']:x} "
                        f"{len(img['i_addr']):x} {len(img['i_data']):x} {len(ops):x}\n")
                for v in img["i_addr"] + img["i_data"]:
                    fh.write(f"{v:x}\n")
                for x, lanes in ops:
                    fh.write(f"{x & 0xFF:x} " + " ".join(
                        f"{row:x} {w & 0xFF:x} {int(g)}" for row, w, g in lanes) + "\n")
                fh.write("P " + " ".join(f"{c['ref'][m][f] & 0xFFFFF:x}" for m in range(m0)) + "\n")
                n_ops += len(ops)
            n_win += len(c["windows"])
    return path, len(cases), n_win, n_ops


# -----------------------------------------------------------------------------
# pe_top vectors for tb/pe/pe_top_conv1d_tb.v: the same rows as above, sent
# through the PE input ports as load packets (golden/pe_load.py), plus a psum
# coming from the PE below for every window (Eyeriss v2 §III-C-3).
#   R <c0> <u> <s> <m0> <F> <iact_signed> <w_sparse> <w_dcw> <c0u> <c0s> <n_segment> <n_wbeats>
#   <weight packet beats>
#   per window:
#   W <i_sparse> <i_dcw> <n_ibeats>
#   <iact packet beats>
#   ceil(M0/2) lines  I <in0> <in1>
#   ceil(M0/2) lines  O <out0> <out1> <last>     out = conv1d + in (20b)
# -----------------------------------------------------------------------------
def write_pe_top_vectors(out_dir, seed=0, cases=None, name="pe_top_conv1d"):
    from pe_psum import psum_output
    from pe_load import encode_packet, iact_row_packets, IactSlidingWindow
    from csc_encode import csc_encode_columns
    rng = random.Random(seed)
    if cases is None:
        cases = gen_conv1d_cases(rng)
    rng_in = random.Random(seed + 1)
    path = Path(out_dir) / f"{name}_vectors.hex"
    m20 = (1 << 20) - 1
    n_win = 0
    with path.open("w") as fh:
        for c in cases:
            img0 = c["windows"][0][0]
            m0, c0, s = len(c["W"]), len(c["x"]), len(c["W"][0][0])
            w_beats = encode_packet("weight", img0["w_addr"] or [0] * img0["w_n_segment"],
                                    img0["w_data"], img0["w_n_entry"], not img0["w_sparse"], m0=img0["m0"])
            fh.write(f"R {c0:x} {c['u']:x} {s:x} {m0:x} {len(c['windows']):x} {int(c['signed'])} "
                    + " ".join(f"{img0[k]:x}" for k in ("w_sparse", "w_dcw", "c0u", "c0s", "n_segment"))
                    + f" {len(w_beats):x}\n")
            for v in w_beats:
                fh.write(f"{v:x}\n")
            # sliding iact packets; check the buffer holds exactly each window's segments
            n_segment, c0u = img0["n_segment"], img0["c0u"]
            dense = not img0["i_sparse"]
            segment_list = row_segments(c["x"], c["u"])
            segment_list += [[0] * c0u] * max(0, len(c["windows"]) - 1 + n_segment - len(segment_list))
            pkts = iact_row_packets(segment_list[:len(c["windows"]) - 1 + n_segment], n_segment, dense)
            sw = IactSlidingWindow()
            for f, pk in enumerate(pkts):
                if f:
                    sw.drop(dense, c0u)
                sw.load(pk, dense, n_segment)
                for kk in range(n_segment):
                    exp = csc_encode_columns([segment_list[f + kk]], dense=dense)
                    assert sw.segment_words(kk, dense, c0u) == \
                        [((cn & 0xF) << 8) | (d & 0xFF) for d, cn in zip(exp.data, exp.count)]
            for f, (img, _ops) in enumerate(c["windows"]):
                i_beats = pkts[f]
                fh.write(f"W {img['i_sparse']:x} {img['i_dcw']:x} {len(i_beats):x}\n")
                for v in i_beats:
                    fh.write(f"{v:x}\n")
                local = [c["ref"][m][f] for m in range(m0)] + [0] * (32 - m0)
                psum_in = [(wrap(rng_in.getrandbits(20)), wrap(rng_in.getrandbits(20)))
                           for _ in range((m0 + 1) // 2)]
                for a, b in psum_in:
                    fh.write(f"I {a & m20:x} {b & m20:x}\n")
                for a, b, last in psum_output(local, m0, psum_in):
                    fh.write(f"O {a & m20:x} {b & m20:x} {int(last)}\n")
            n_win += len(c["windows"])
    return path, len(cases), n_win


# -----------------------------------------------------------------------------
# SIMD pad vectors for tb/pe/pe_top_simd_pad_tb.v: same format as
# write_pe_top_vectors, but every weight column has an odd number of
# non-zeros, so its last 24b entry ends in the all-zero pad pair (§IV-B).
# Weights are sparse (dense weights have real zero pairs too), so every gated
# lane-1 beat is a pad. Trailer line:
#   T <pad beats>    lane-1 gated MAC beats over the whole file
# Directed rows: pad row = M0 = 32 (outside the 5b psum address), and pads
# whose row is a real psum row that other columns accumulate into.
# -----------------------------------------------------------------------------
def _odd_weight(rng, m0, c0, s, rows=None):
    """M0 × C0 × S weights, each (c, s) column with an odd number of
    non-zeros; rows(c, s) may force the non-zero rows."""
    W = [[[0] * s for _ in range(c0)] for _ in range(m0)]
    for c in range(c0):
        for j in range(s):
            nz = rows(c, j) if rows else \
                rng.sample(range(m0), rng.randrange(1, m0 + 1, 2))
            assert len(nz) % 2 == 1
            for m in nz:
                W[m][c][j] = _nz(rng)
    return W


def gen_simd_pad_cases(rng, n_random=60):
    from pe_mapping import map_pe, PEMappingError
    cases = []

    def add(x, W, u, signed, idn):
        try:
            m = map_pe(x, W, len(W), len(x), len(W[0][0]), u, signed, idn, False)
        except PEMappingError:
            return
        cases.append(m.as_case())

    # pad row = 32: last non-zero of every column in row 31
    add(rand_iact(rng, (1, 8), 0.0, True),
        _odd_weight(rng, 32, 1, 3, lambda c, j: [31] if j != 1 else [0, 15, 31]), 1, True, False)
    # pad row 1, 3, 5 ... = rows the other columns accumulate into
    add(rand_iact(rng, (2, 9), 0.0, False),
        _odd_weight(rng, 8, 2, 3, lambda c, j: [2 * ((c + j) % 4)]), 2, False, False)
    # one non-zero per column, M0 odd, dense iacts
    add(rand_iact(rng, (1, 10), 0.0, True),
        _odd_weight(rng, 7, 1, 4, lambda c, j: [j]), 1, True, True)
    while len(cases) < n_random:
        c0, u = rng.randint(1, 4), rng.randint(1, 4)
        s = rng.randint(1, 16 // c0)
        if math.ceil(s / u) > 9:
            continue
        m0, width = rng.randint(1, 32), s + u * rng.randint(0, 5)
        signed = bool(rng.getrandbits(1))
        add(rand_iact(rng, (c0, width), rng.choice([0.0, 0.3, 0.6]), signed),
            _odd_weight(rng, m0, c0, s), u, signed, rng.random() < 0.25)
    return cases


def write_simd_pad_vectors(out_dir, seed=0):
    cases = gen_simd_pad_cases(random.Random(seed))
    n_pad = 0
    for c in cases:
        for _img, ops in c["windows"]:
            for _x, lanes in ops:
                (_r0, w0, g0), (_r1, w1, g1) = lanes
                assert not g0 and (not g1 or w1 == 0)          # sparse weights: gated = pad
                n_pad += g1
    assert n_pad > 0
    path, n_rows, n_win = write_pe_top_vectors(out_dir, seed, cases, "pe_top_simd_pad")
    with path.open("a") as f:
        f.write(f"T {n_pad:x}\n")
    return path, n_rows, n_win, n_pad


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
    # iact count-overflow placeholder (data 0, count 15): needs > 15 zeros in
    # one segment, so C0U > 16 (here C0 = 4, U = 5, S = 4 -> n_segment = 1, the
    # tail p >= C0S is skipped). The placeholder must not fetch weights.
    add([[3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0]],
        [[_nz(rng) for _ in range(16)] for _ in range(8)], 20, 16)

    for i in range(n_random):
        c0 = rng.randint(1, 4)
        u = rng.randint(1, 4)
        s = rng.randint(1, 16 // c0)
        c0u, c0s = c0 * u, c0 * s
        n_segment = math.ceil(c0s / c0u)
        if n_segment > 9:
            continue
        m0 = rng.randint(1, 32)
        isp, wsp = rng.choice([0.0, 0.3, 0.6, 0.9]), rng.choice([0.0, 0.3, 0.6, 0.9, 1.0])
        segments = [[0 if rng.random() < isp else _nz(rng) for _ in range(c0u)] for _ in range(n_segment)]
        W = [[0 if rng.random() < wsp else _nz(rng) for _ in range(c0s)] for _ in range(m0)]
        add(segments, W, c0u, c0s, idn=(i % 5 == 3), wdn=(i % 5 == 4))
    return cases


def _full_reload_sw(img):
    """Sliding-window state seen by pe_control when the window was written as one packet
    from address index 0 / word 0 (the gen_cases images)."""
    n, n_entry = img["i_n_segment"], img["i_n_entry"]
    full = 0
    if img["i_sparse"] and n and n_entry - img["i_addr"][-1] == 16:
        full = 1 << (n - 1)
    return dict(head=0, newest=(n - 1) % 9, tail=n_entry % 16, full=full, dense_base=0)


def gen_sw_cases(rng, n_rows=60):
    """Sliding rows through the iact sw (golden/pe_load.py IactSlidingWindow): each case
    is one window, with the sw as it is after the previous windows' drops and
    the new packet -- head != 0, data ranges wrapping past word 15, full segments,
    dense dense_base != 0. Replaces the old csc_decode_sw_tb coverage."""
    from pe_load import IactSlidingWindow, iact_row_packets
    cases = []
    directed = [(4, 4, 4, False), (4, 4, 4, False), (16, 1, 1, False), (8, 1, 2, False)]
    for row in range(n_rows):
        if directed:
            c0, u, s, idn = directed.pop()          # 16-word segments (full flag) first
        else:
            c0, u = rng.randint(1, 4), rng.randint(1, 4)
            s = rng.randint(1, 16 // c0)
            idn = rng.random() < 0.25
        c0u, c0s = c0 * u, c0 * s
        n_segment = math.ceil(c0s / c0u)
        if n_segment > 9:
            continue
        m0 = rng.randint(1, 32)
        isp = 0.0 if row < 4 else rng.choice([0.0, 0.3, 0.6, 0.9])
        wsp = rng.choice([0.0, 0.3, 0.6, 0.9])
        segment_list = [[0 if rng.random() < isp else _nz(rng) for _ in range(c0u)]
                for _ in range(n_segment + rng.randint(1, 10))]
        W = [[0 if rng.random() < wsp else _nz(rng) for _ in range(c0s)] for _ in range(m0)]
        try:
            pkts = iact_row_packets(segment_list, n_segment, idn)
        except AssertionError:
            continue
        sw = IactSlidingWindow()
        row_cases = []
        for f, pk in enumerate(pkts):
            if f:
                sw.drop(idn, c0u)
            sw.load(pk, idn, n_segment)
            if sw.live_words(idn, c0u) > 16:
                row_cases = []
                break
            try:
                img, ops = pe_window_ops(segment_list[f:f + n_segment], W, c0u, c0s, idn, False)
            except AssertionError:
                row_cases = []
                break
            assert psums_from_ops(ops, m0) == psums_dense(segment_list[f:f + n_segment], W, c0u, c0s)
            img = dict(img, i_addr=list(sw.addr), i_data=list(sw.data))
            sw_st = dict(head=sw.head, newest=sw.newest, tail=sw.tail, dense_base=sw.dense_base,
                           full=sum(1 << i for i, f in enumerate(sw.full) if f))
            row_cases.append((img, ops, sw_st))
        cases.extend(row_cases)
    return cases


def write_rtl_vectors(out_dir, seed=0):
    rng = random.Random(seed)
    cases = [(img, ops, _full_reload_sw(img)) for img, ops in gen_cases(rng)]
    cases += gen_sw_cases(rng)
    path = Path(out_dir) / "pe_control_vectors.hex"
    n_ops = 0
    with path.open("w") as f:
        for img, ops, rs in cases:
            f.write("C " + " ".join(f"{img[k]:x}" for k in (
                "i_sparse", "i_n_segment", "i_n_entry", "i_dcw", "w_sparse", "w_n_segment", "w_n_entry",
                "w_dcw", "c0u", "c0s", "n_segment")) +
                f" {len(img['i_addr']):x} {len(img['i_data']):x} {len(img['w_addr']):x}"
                f" {len(img['w_data']):x} {len(ops):x}" +
                f" {rs['head']:x} {rs['newest']:x} {rs['tail']:x} {rs['full']:x} {rs['dense_base']:x}"
                f" {img['m0']:x}\n")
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
        segment_list = [[0 if rng.random() < sp else _nz(rng) for _ in range(c0u)]
                for _ in range(math.ceil(c0s / c0u))]
        W = [[0 if rng.random() < sp else _nz(rng) for _ in range(c0s)] for _ in range(m0)]
        for idn, wdn in ((False, False), (True, False), (False, True), (True, True)):
            try:
                _, ops = pe_window_ops(segment_list, W, c0u, c0s, idn, wdn)
            except AssertionError:
                continue
            assert psums_from_ops(ops, m0) == psums_dense(segment_list, W, c0u, c0s)
            n += 1
    print(f"op stream == dense window psums: PASS ({n}/{n})")

    # self-test: windowed PE schedule == conv1d reference (20b wrapped),
    # signed and unsigned iacts, sparse and dense SPads
    n = rejected = 0
    for _ in range(1500):
        c0, u = rng.randint(1, 4), rng.randint(1, 4)
        s = rng.randint(1, 16 // c0)
        if math.ceil(s / u) > 9:
            continue
        m0, width = rng.randint(1, 32), s + u * rng.randint(0, 6)
        signed = bool(rng.getrandbits(1))
        sp = rng.choice([0.0, 0.4, 0.8])
        x = rand_iact(rng, (c0, width), sp, signed)
        W = rand_weight(rng, (m0, c0, s), sp)
        ref = conv1d(x, W, u)
        try:
            windows, loads = pe_conv1d(x, W, u, iact_dense=rng.random() < 0.3,
                                       wght_dense=rng.random() < 0.3)
        except AssertionError:          # window does not fit the SPads
            rejected += 1
            continue
        for f, (_, ops) in enumerate(windows):
            got = [wrap(v) for v in psums_from_ops(ops, m0, signed)]
            assert got == [ref[m][f] for m in range(m0)], (f, got)
        assert sum(len(l) for l in loads) == len(windows) - 1 + math.ceil(s / u)
        n += 1
    print(f"PE 1D conv (windowed) == conv1d: PASS ({n}/{n}, {rejected} rejected as not fitting)")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    path, n_cases, n_ops = write_rtl_vectors(out)
    print(f"wrote {n_cases} cases / {n_ops} MAC beats -> {path}")
    path, n_rows, n_win, n_ops = write_conv1d_vectors(out)
    print(f"wrote {n_rows} conv rows / {n_win} windows / {n_ops} MAC beats -> {path}")
    path, n_rows, n_win = write_pe_top_vectors(out)
    print(f"wrote {n_rows} conv rows / {n_win} windows (with psum in/out) -> {path}")
    path, n_rows, n_win, n_pad = write_simd_pad_vectors(out)
    print(f"wrote {n_rows} odd-column rows / {n_win} windows / {n_pad} pad beats -> {path}")
