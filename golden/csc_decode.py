# csc_decode.py
# Python reference for CSC decoding (CSC -> dense). Format: see csc_encode.py.
#
# Decode rule per column c (Eyeriss v2 §IV-A):
#   entries addr[c-1] .. addr[c]-1 belong to column c (addr[-1] = 0);
#   row position starts at -1, each entry advances it by count+1.
# This is the same walk csc_decode.v will do, so the RTL testbench can also
# check the (row, col) sequence from csc_decode_walk, not only the final matrix.

import random

from csc_encode import CSC, csc_encode, csc_encode_columns, COUNT_BITS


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


def check_csc_invariants(csc: CSC, count_bits: int = COUNT_BITS):
    assert all(x <= y for x, y in zip([0] + csc.addr, csc.addr)), "addr not monotonic"
    assert (csc.addr[-1] if csc.addr else 0) == len(csc.data) == len(csc.count)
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
