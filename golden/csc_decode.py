# csc_decode.py
# Python reference for CSC decoding (CSC -> dense). Format: see csc_encode.py.
#
# Decode rule per column c (Eyeriss v2 §IV-A):
#   entries addr[c] .. addr[c+1]-1 belong to column c;
#   row position starts at -1, each entry advances it by count+1.
# SPad images (csc_encode.iact_spad_image / weight_spad_image) are walked the
# same way, word by word and lane by lane; column c ends at starts[c+1], the
# last column at `fill`. An all-zero count-data pair (SIMD pad, or a real zero
# in dense mode) still advances the row but is flagged `gated` (§IV-B).
#
# csc_decode.v reference: column_beats() gives, for one column request, the
# exact beat sequence the RTL must emit (one beat = one data-SPad word = LANES
# pairs, `last` on the column's final word, nothing at all for an empty
# column). write_rtl_vectors() dumps test cases for tb/unit/csc_decode_tb.v.

import random
from pathlib import Path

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


def column_range(starts, fill, c, dense_col_words=None):
    """Word range [lo, hi) of column c. Sparse: starts[c] .. starts[c+1] (or
    fill for the last column). Dense: address SPad unused, c * col_words."""
    if dense_col_words is not None:
        return c * dense_col_words, (c + 1) * dense_col_words
    return starts[c], (starts[c + 1] if c + 1 < len(starts) else fill)


def column_beats(starts, words, fill, lanes: int, c, dense_col_words=None):
    """Beats csc_decode.v emits for one request of column c:
    list of (last, [(row, data, gated) per lane]). Empty column -> []."""
    lo, hi = column_range(starts, fill, c, dense_col_words)
    row, beats = -1, []
    for w in range(lo, hi):
        lanes_out = []
        for lane in range(lanes):
            count, data = _unpack_pair((words[w] >> (PAIR_BITS * lane)) & ((1 << PAIR_BITS) - 1))
            row += count + 1
            lanes_out.append((row, data, count == 0 and data == 0))
        beats.append((w == hi - 1, lanes_out))
    return beats


def beats_from_words(words, lanes: int):
    """Same beat rule as column_beats, for a list of SPad words."""
    row, beats = -1, []
    for w_i, w in enumerate(words):
        lanes_out = []
        for lane in range(lanes):
            count, data = _unpack_pair((w >> (PAIR_BITS * lane)) & ((1 << PAIR_BITS) - 1))
            row += count + 1
            lanes_out.append((row, data, count == 0 and data == 0))
        beats.append((w_i == len(words) - 1, lanes_out))
    return beats


def column_beats_ring(ring, k, dense, dcw):
    """iact ring (golden/pe_load.py IactRing): beats for window segment k.
    Returns (slot, beats)."""
    slot = ring.segment_range(k, dense, dcw)[0]
    return slot, beats_from_words(ring.segment_words(k, dense, dcw), 1)


def spad_walk(starts, words, fill, lanes: int):
    """Yield (col, lane, row, data, gated) per stored pair, in SPad read order."""
    for c in range(len(starts)):
        for _, lanes_out in column_beats(starts, words, fill, lanes, c):
            for lane, (row, data, gated) in enumerate(lanes_out):
                yield c, lane, row, data, gated


def spad_decode_columns(starts, words, fill, lanes: int, col_len):
    lens = [col_len] * len(starts) if isinstance(col_len, int) else list(col_len)
    cols = [[0] * n for n in lens]
    for c, _, row, data, gated in spad_walk(starts, words, fill, lanes):
        if gated:
            continue
        assert row < lens[c], f"col {c}: row {row} out of range {lens[c]}"
        cols[c][row] = data
    return cols


# -----------------------------------------------------------------------------
# RTL test vectors for tb/unit/csc_decode_tb.v
#
# File = sequence of test cases. Per case, hex, one item per line:
#   C <sparse_en> <n_cols> <fill> <dense_col_words> <n_addr> <n_data> <n_req> <n_beat>
#   <n_addr lines>  addr SPad words (column start addresses)
#   <n_data lines>  data SPad words
#   <n_req lines>   <col> <side>
#   <n_beat lines>  <col> <side> <last> then per lane: <row> <data(8b)> <gated>
# -----------------------------------------------------------------------------
SIDE_BITS = 12


def _rand_cols(rng, lens, sp):
    return [[0 if rng.random() < sp else rng.choice([v for v in range(-128, 128) if v])
             for _ in range(L)] for L in lens]


def _case(rng, build, lanes, cols, dense, reqs=None):
    """Build one case from explicit columns; None if it does not fit the SPads."""
    try:
        starts, words, fill = build(csc_encode_columns(cols, dense=dense))
    except AssertionError:
        return None
    n_cols = len(starts)
    dcw = None
    if dense:
        dcw = fill // n_cols
        assert all(starts[c] == c * dcw for c in range(n_cols))
    if reqs is None:
        reqs = list(range(n_cols)) + [rng.randrange(n_cols) for _ in range(rng.randint(0, 24))]
    reqs = [(c, rng.getrandbits(SIDE_BITS)) for c in reqs]
    beats = []
    for c, side in reqs:
        for last, lanes_out in column_beats(starts, words, fill, lanes, c, dcw):
            beats.append((c, side, last, lanes_out))
    return dict(sparse=int(not dense), n_cols=n_cols, fill=fill, dcw=dcw or 0,
                addr=[] if dense else starts, data=words, reqs=reqs, beats=beats)


def gen_decode_cases(kind: str, rng, n_random=400):
    if kind == "iact":
        build, lanes, max_cols, max_rows = iact_spad_image, 1, 9, 16
    else:
        build, lanes, max_cols, max_rows = weight_spad_image, SIMD, 16, 32
    cases = []

    def add(c):
        if c is not None:
            cases.append(c)

    # directed
    if kind == "weight":
        from csc_encode import FIG16_MAT
        cols = [[FIG16_MAT[r][c] for r in range(4)] for c in range(8)]
        add(_case(rng, build, lanes, cols, False, reqs=[0, 1, 2, 3, 4, 5, 6, 7, 3, 6, 7, 0]))
    add(_case(rng, build, lanes, [[0] * 4] * 3, False))                          # all empty
    add(_case(rng, build, lanes, [[1] * max_rows], False))                       # one full column
    if kind == "iact":
        add(_case(rng, build, lanes, [[0, 0], [5] * 16], False))                 # last col ends at fill=16
        add(_case(rng, build, lanes, [[3] * 16], True))                          # dense, full SPad
    add(_case(rng, build, lanes, [[0] * 19 + [7, 0, 9]], False))                 # count-overflow placeholder

    # random
    for i in range(n_random):
        dense = i % 4 == 3
        n_cols = rng.randint(1, max_cols)
        if dense:
            lens = [rng.randint(1, max_rows)] * n_cols
        else:
            lens = [rng.randint(0, max_rows) for _ in range(n_cols)]
        sp = rng.choice([0.0, 0.3, 0.6, 0.85, 0.95, 1.0])
        add(_case(rng, build, lanes, _rand_cols(rng, lens, sp), dense))
    assert all(c["n_cols"] > 0 for c in cases)
    return cases


def write_rtl_vectors(out_dir, seed=0):
    paths = []
    for kind in ("iact", "weight"):
        rng = random.Random(seed)
        cases = gen_decode_cases(kind, rng)
        path = Path(out_dir) / f"csc_decode_{kind}_vectors.hex"
        n_beats = 0
        with path.open("w") as f:
            for c in cases:
                f.write(f"C {c['sparse']:x} {c['n_cols']:x} {c['fill']:x} {c['dcw']:x} "
                        f"{len(c['addr']):x} {len(c['data']):x} {len(c['reqs']):x} {len(c['beats']):x}\n")
                for a in c["addr"]:
                    f.write(f"{a:x}\n")
                for w in c["data"]:
                    f.write(f"{w:x}\n")
                for col, side in c["reqs"]:
                    f.write(f"{col:x} {side:x}\n")
                for col, side, last, lanes_out in c["beats"]:
                    f.write(f"{col:x} {side:x} {int(last)} " + " ".join(
                        f"{row:x} {data & 0xFF:x} {int(g)}" for row, data, g in lanes_out) + "\n")
                n_beats += len(c["beats"])
        paths.append((path, len(cases), n_beats))
    return paths


# -----------------------------------------------------------------------------
# Ring vectors for tb/unit/csc_decode_ring_tb.v (iact, LANES = 1), hex:
#   R <dense> <dcw> <head> <newest> <tail> <full mask> <dbase> <n_req> <n_beat>
#   9 lines addr SPad, 16 lines data SPad
#   <n_req lines>  <slot> <rel k> <side>
#   <n_beat lines> <slot> <side> <last> <row> <data> <gated>
# One case = the ring state at the start of one window of a sliding row.
# -----------------------------------------------------------------------------
def gen_ring_cases(rng, n_rows=120):
    from pe_load import IactRing, iact_row_packets
    cases = []
    # directed first: 16-word sparse segments (full flag), then random
    directed = [(16, 1, False, 0.0)] * 3 + [(8, 2, False, 0.0)] * 2
    while len(cases) < n_rows * 4 and n_rows > 0:
        n_rows -= 1
        if directed:
            c0u, n_seg, dense, sp = directed.pop()
        else:
            c0u = rng.choice([1, 2, 3, 4, 5, 8, 12, 16])
            n_seg = rng.randint(1, 9)
            dense = rng.random() < 0.25
            if dense and c0u * n_seg > 16:
                n_seg = max(1, 16 // c0u)
            sp = rng.choice([0.0, 0.3, 0.6, 0.85, 0.95])
        segs = [[0 if rng.random() < sp else rng.choice([v for v in range(-128, 128) if v])
                 for _ in range(c0u)] for _ in range(n_seg + rng.randint(0, 10))]
        try:
            pkts = iact_row_packets(segs, n_seg, dense)
        except AssertionError:
            continue
        ring = IactRing()
        ok = True
        states = []
        for e, pk in enumerate(pkts):
            if e:
                ring.drop(dense, c0u)
            ring.load(pk, dense, n_seg)
            if ring.live_words(dense, c0u) > 16:
                ok = False
                break
            reqs = list(range(n_seg)) + [rng.randrange(n_seg) for _ in range(rng.randint(0, 6))]
            reqs = [(k, rng.getrandbits(4)) for k in reqs]
            beats = []
            req_rows = []
            for k, side in reqs:
                slot, bts = column_beats_ring(ring, k, dense, c0u)
                req_rows.append((slot, k, side))
                for last, lanes_out in bts:
                    beats.append((slot, side, last, lanes_out[0]))
            states.append(dict(dense=int(dense), dcw=c0u, head=ring.head, newest=ring.newest,
                               tail=ring.tail, full=sum(1 << i for i, f in enumerate(ring.full) if f),
                               dbase=ring.dbase, addr=list(ring.addr), data=list(ring.data),
                               reqs=req_rows, beats=beats))
        if ok:
            cases.extend(states)
    return cases


def write_ring_vectors(out_dir, seed=0):
    rng = random.Random(seed)
    cases = gen_ring_cases(rng)
    path = Path(out_dir) / "csc_decode_ring_vectors.hex"
    n_beats = 0
    with path.open("w") as f:
        for c in cases:
            f.write(f"R {c['dense']} {c['dcw']:x} {c['head']:x} {c['newest']:x} {c['tail']:x} "
                    f"{c['full']:x} {c['dbase']:x} {len(c['reqs']):x} {len(c['beats']):x}\n")
            for v in c["addr"] + c["data"]:
                f.write(f"{v:x}\n")
            for slot, k, side in c["reqs"]:
                f.write(f"{slot:x} {k:x} {side:x}\n")
            for slot, side, last, (row, data, g) in c["beats"]:
                f.write(f"{slot:x} {side:x} {int(last)} {row:x} {data & 0xFF:x} {int(g)}\n")
            n_beats += len(c["beats"])
    return path, len(cases), n_beats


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
    # Cases that do not fit (too many words / start address overflow) are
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
                        starts, words, fill = build(csc_encode_columns(cols, dense=dense))
                    except AssertionError:
                        rejected += 1
                        continue
                    n += 1
                    gated += sum(g for *_, g in spad_walk(starts, words, fill, lanes))
                    if spad_decode_columns(starts, words, fill, lanes, lens) != cols:
                        errs += 1
        print(f"{label} SPad round trip: {'PASS' if errs == 0 else 'FAIL'} "
              f"({n - errs}/{n}, {rejected} rejected as not fitting, {gated} gated pairs)")

    def iact_shape():                       # up to 9 segments, window <= 16 iacts
        n_seg = rng.randint(1, 9)
        cuts = sorted(rng.randint(0, rng.randint(1, 16)) for _ in range(n_seg - 1))
        total = max(cuts + [0]) + rng.randint(0, 3)
        return [b - a for a, b in zip([0] + cuts, cuts + [total])]

    def weight_shape():                     # M0 <= 32 rows, <= 16 columns
        return [rng.choice([1, 3, 4, 12, 16, 31, 32])] * rng.randint(1, 16)

    spad_round_trip(iact_spad_image, 1, iact_shape, "iact")
    spad_round_trip(weight_spad_image, SIMD, weight_shape, "weight")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    for path, n_cases, n_beats in write_rtl_vectors(out):
        print(f"wrote {n_cases} cases / {n_beats} beats -> {path}")
    path, n_cases, n_beats = write_ring_vectors(out)
    print(f"wrote {n_cases} ring windows / {n_beats} beats -> {path}")
