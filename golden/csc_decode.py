# csc_decode.py
# Python reference for CSC decoding (CSC -> dense). Format: see csc_encode.py.
#
# Decode rule per column c (Eyeriss v2 §IV-A):
#   entries addr[c] .. addr[c+1]-1 belong to column c;
#   row position starts at -1, each entry advances it by count+1.
# SPad images (csc_encode.iact_spad_image / weight_spad_image) are walked the
# same way, entry by entry and lane by lane; column c ends at starts[c+1], the
# last column at `n_entry`. An all-zero count-data pair (SIMD pad, or a real zero
# in dense mode) still advances the row but is flagged `gated` (§IV-B).
#
# RTL reference: column_beats() gives, for one column request, the exact beat
# sequence the CSC column reads in rtl/pe/pe_control.v must emit (one beat =
# one data-SPad entry = LANES pairs, `last` on the column's final entry, nothing
# at all for an empty column); golden/pe_control.py builds the pe_control_tb
# vectors from it. (The standalone csc_decode.v and its testbenches were
# merged into pe_control, 2026-12-01.)

import random

from csc_encode import (CSC, csc_encode, csc_encode_columns, COUNT_BITS, DATA_BITS,
                        PAIR_BITS, SIMD, iact_spad_image, weight_spad_image)


def csc_decode_walk(csc: CSC):
    """Yield (row, col, data) for every stored entry, in storage order."""
    for c in range(csc.n_cols):
        row = -1
        lo, hi = csc.col_range(c)
        for k in range(lo, hi):
            row += csc.count[k] + 1
            yield row, c, csc.data[k]


def csc_decode_columns(csc: CSC, col_len):
    """col_len: int (all columns same length) or list of per-column lengths."""
    lens = [col_len] * csc.n_cols if isinstance(col_len, int) else list(col_len)
    cols = [[0] * n for n in lens]
    for row, c, v in csc_decode_walk(csc):
        assert row < lens[c], f"col {c}: row {row} out of range {lens[c]}"
        cols[c][row] = v
    return cols


def csc_decode(csc: CSC, n_rows: int):
    """CSC -> row-major matrix (n_rows × n_cols)."""
    cols = csc_decode_columns(csc, n_rows)
    return [[cols[c][r] for c in range(csc.n_cols)] for r in range(n_rows)]


def _unpack_pair(p: int):
    """12b pair -> (count, signed data)."""
    data = p & ((1 << DATA_BITS) - 1)
    if data >> (DATA_BITS - 1):
        data -= 1 << DATA_BITS
    return p >> DATA_BITS, data


def column_range(starts, n_entry, c, dense_col_entries=None):
    """Entry range [lo, hi) of column c. Sparse: starts[c] .. starts[c+1] (or
    n_entry for the last column). Dense: address SPad unused, c * col_entries."""
    if dense_col_entries is not None:
        return c * dense_col_entries, (c + 1) * dense_col_entries
    return starts[c], (starts[c + 1] if c + 1 < len(starts) else n_entry)


def column_beats(starts, entries, n_entry, lanes: int, c, dense_col_entries=None):
    """Beats csc_decode.v emits for one request of column c:
    list of (last, [(row, data, gated) per lane]). Empty column -> []."""
    lo, hi = column_range(starts, n_entry, c, dense_col_entries)
    row, beats = -1, []
    for w in range(lo, hi):
        lanes_out = []
        for lane in range(lanes):
            count, data = _unpack_pair((entries[w] >> (PAIR_BITS * lane)) & ((1 << PAIR_BITS) - 1))
            row += count + 1
            lanes_out.append((row, data, count == 0 and data == 0))
        beats.append((w == hi - 1, lanes_out))
    return beats


def beats_from_entries(entries, lanes: int):
    """Same beat rule as column_beats, for a list of SPad entries."""
    row, beats = -1, []
    for w_i, w in enumerate(entries):
        lanes_out = []
        for lane in range(lanes):
            count, data = _unpack_pair((w >> (PAIR_BITS * lane)) & ((1 << PAIR_BITS) - 1))
            row += count + 1
            lanes_out.append((row, data, count == 0 and data == 0))
        beats.append((w_i == len(entries) - 1, lanes_out))
    return beats


def column_beats_sw(sw, k, dense, dcw):
    """iact sliding-window buffer (golden/pe_load.py IactSlidingWindow): beats for window segment k.
    Returns (address index, beats)."""
    idx = sw.segment_range(k, dense, dcw)[0]
    return idx, beats_from_entries(sw.segment_words(k, dense, dcw), 1)


def spad_walk(starts, entries, n_entry, lanes: int):
    """Yield (col, lane, row, data, gated) per stored pair, in SPad read order."""
    for c in range(len(starts)):
        for _, lanes_out in column_beats(starts, entries, n_entry, lanes, c):
            for lane, (row, data, gated) in enumerate(lanes_out):
                yield c, lane, row, data, gated


def spad_decode_columns(starts, entries, n_entry, lanes: int, col_len):
    lens = [col_len] * len(starts) if isinstance(col_len, int) else list(col_len)
    cols = [[0] * n for n in lens]
    for c, _, row, data, gated in spad_walk(starts, entries, n_entry, lanes):
        if gated:
            continue
        assert row < lens[c], f"col {c}: row {row} out of range {lens[c]}"
        cols[c][row] = data
    return cols


def check_csc_invariants(csc: CSC, count_bits: int = COUNT_BITS):
    assert csc.addr[0] == 0
    assert all(x <= y for x, y in zip(csc.addr, csc.addr[1:])), "addr not monotonic"
    assert csc.addr[-1] == len(csc.data) == len(csc.count)
    assert all(0 <= n < 1 << count_bits for n in csc.count)
    assert all(-128 <= v < 128 for v in csc.data)


def random_sparse(rng, n_rows, n_cols, sparsity):
    """INT8 signed matrix, each element zero with probability `sparsity`."""
    return [[0 if rng.random() < sparsity else rng.choice([v for v in range(-128, 128) if v])
             for _ in range(n_cols)] for _ in range(n_rows)]


if __name__ == "__main__":
    from csc_encode import FIG16_MAT

    enc = csc_encode(FIG16_MAT)
    assert csc_decode(enc, 4) == FIG16_MAT
    print("Fig. 16 decode: PASS (1/1)")

    # round trip over shapes that matter for Eyeriss v2 SPads:
    #   M0 up to 32 (psum SPad 32×20b, Fig. 17) -> count overflow is reachable
    #   iact segment up to 16 (iact data SPad 16×12b)
    rng = random.Random(0)
    shapes = [(1, 1), (4, 8), (16, 1), (16, 9), (32, 6), (32, 16), (40, 3)]
    sparsities = [0.0, 0.3, 0.5, 0.7, 0.9, 0.97, 1.0]
    n = errs = 0
    n_overflow = 0
    for (rows, cols) in shapes:
        for sp in sparsities:
            for _ in range(200):
                mat = random_sparse(rng, rows, cols, sp)
                enc = csc_encode(mat)
                check_csc_invariants(enc)
                n_overflow += sum(1 for d in enc.data if d == 0)
                if sp == 0.0:
                    assert all(x == 0 for x in enc.count)
                n += 1
                if csc_decode(enc, rows) != mat:
                    errs += 1
    print(f"round trip: {'PASS' if errs == 0 else 'FAIL'} "
          f"({n - errs}/{n}, {n_overflow} overflow placeholders exercised)")

    # ragged columns via the column API
    cols = [[0, 3, 0], [], [0] * 17 + [9], [7]]
    enc = csc_encode_columns(cols)
    assert csc_decode_columns(enc, [len(c) for c in cols]) == cols
    print("ragged columns: PASS (1/1)")

    # SPad image round trips (sparse + dense), sized to Fig. 17 SPads.
    # Cases that do not fit (too many entries / start address overflow) are
    # rejected by the image builder and counted separately.
    def spad_round_trip(build, lanes, gen_shape, label):
        n = errs = rejected = gated = 0
        for dense in (False, True):
            for sp in sparsities:
                for _ in range(300):
                    lens = gen_shape()
                    cols = [[0 if rng.random() < sp else rng.choice([v for v in range(-128, 128) if v])
                             for _ in range(L)] for L in lens]
                    try:
                        starts, entries, n_entry = build(csc_encode_columns(cols, dense=dense))
                    except AssertionError:
                        rejected += 1
                        continue
                    n += 1
                    gated += sum(g for *_, g in spad_walk(starts, entries, n_entry, lanes))
                    if spad_decode_columns(starts, entries, n_entry, lanes, lens) != cols:
                        errs += 1
        print(f"{label} SPad round trip: {'PASS' if errs == 0 else 'FAIL'} "
              f"({n - errs}/{n}, {rejected} rejected as not fitting, {gated} gated pairs)")

    def iact_shape():                       # up to 9 segments, window <= 16 iacts
        n_segment = rng.randint(1, 9)
        cuts = sorted(rng.randint(0, rng.randint(1, 16)) for _ in range(n_segment - 1))
        total = max(cuts + [0]) + rng.randint(0, 3)
        return [b - a for a, b in zip([0] + cuts, cuts + [total])]

    def weight_shape():                     # M0 <= 32 rows, <= 16 columns
        return [rng.choice([1, 3, 4, 12, 16, 31, 32])] * rng.randint(1, 16)

    spad_round_trip(iact_spad_image, 1, iact_shape, "iact")
    spad_round_trip(weight_spad_image, SIMD, weight_shape, "weight")

