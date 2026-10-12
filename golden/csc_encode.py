# csc_encode.py
# Python reference for CSC (compressed sparse column) encoding, Eyeriss v2 style.
# INT8-only for now (Q5: count field under multi-precision is still open).
#
# Source: Chen et al., Eyeriss v2, JETCAS 2019, §IV-A + Fig. 16.
#   - Each column (weights: one column of M0; iacts: one C0×U segment) is
#     encoded separately.
#   - data vector    : non-zero values, column-major
#   - count vector   : per non-zero, # of zeros since the previous non-zero
#                      *in the same column* (= run length, resets per column)
#   - address vector : Fig. 16 lists the start of each column plus a final end
#                      (8 columns -> 9 addresses). An all-zero column repeats
#                      the next start address.
#                      Stored here END-ONLY (as OpenEye does): addr[c] = number
#                      of data entries through the end of column c. Column c is
#                      data[addr[c-1] : addr[c]] with addr[-1] taken as 0.
#                      = Fig. 16's vector without its leading 0.
#   - count = 4b, data = 8b, one count-data pair = one 12b data-SPad word.
#
# Not specified by the paper (this file's choice, revisit if needed):
#   - Count overflow: a run of zeros > 15 is broken by a placeholder entry
#     (data=0, count=15). The decoder needs no special case: it advances
#     count+1 positions and writes a 0 into an already-zero slot.
#     Trailing zeros at the end of a column need no entry at all.
#   - 12b word layout {count[3:0], data[7:0]} (count in MSBs), see pack_word.
#   - End-only address vector (see above). Open: the last end address of a
#     full 16-entry iact data SPad is 16, which does not fit the 4b iact addr
#     SPad word of Fig. 17.
#   - iact and weight use the same run-length count (paper §IV-A). OpenEye
#     uses an absolute index for iacts instead; we do not follow that.

from dataclasses import dataclass, field

COUNT_BITS = 4
DATA_BITS = 8


@dataclass
class CSC:
    data: list = field(default_factory=list)
    count: list = field(default_factory=list)
    addr: list = field(default_factory=list)

    @property
    def n_cols(self) -> int:
        return len(self.addr)

    def col_range(self, c: int):
        return (self.addr[c - 1] if c else 0), self.addr[c]


def csc_encode_columns(cols, count_bits: int = COUNT_BITS) -> CSC:
    """Encode a list of columns (each a list of ints). Columns may differ in length."""
    max_count = (1 << count_bits) - 1
    out = CSC()
    for col in cols:
        run = 0
        for v in col:
            if v == 0:
                run += 1
                continue
            while run > max_count:
                # placeholder covers max_count zeros + its own (zero) slot
                out.data.append(0)
                out.count.append(max_count)
                run -= max_count + 1
            out.data.append(v)
            out.count.append(run)
            run = 0
        out.addr.append(len(out.data))
    return out


def csc_encode(mat, count_bits: int = COUNT_BITS) -> CSC:
    """Encode a row-major matrix (list of rows, M rows × N cols) column by column."""
    n_rows = len(mat)
    n_cols = len(mat[0]) if n_rows else 0
    cols = [[mat[r][c] for r in range(n_rows)] for c in range(n_cols)]
    return csc_encode_columns(cols, count_bits)


def pack_word(data: int, count: int) -> int:
    """One 12b data-SPad word: {count[3:0], data[7:0]}, data as 8b two's complement."""
    assert 0 <= count < 1 << COUNT_BITS
    assert -(1 << (DATA_BITS - 1)) <= data < 1 << DATA_BITS
    return (count << DATA_BITS) | (data & ((1 << DATA_BITS) - 1))


# -----------------------------------------------------------------------------
# Fig. 16 example (M0 = 4 rows, 8 columns). Letters -> 1..12 so they are non-zero.
# Row placement reconstructed from the figure and checked against its
# count / address vectors.
# -----------------------------------------------------------------------------
_a, _b, _c, _d, _e, _f, _g, _h, _i, _j, _k, _l = range(1, 13)
FIG16_MAT = [
    #  0   1   2   3   4   5   6   7
    [  0, _c,  0,  0,  0,  0,  0, _j],
    [ _a, _d,  0,  0,  0, _h,  0, _k],
    [ _b,  0, _f,  0,  0,  0,  0, _l],
    [  0, _e,  0,  0, _g, _i,  0,  0],
]
FIG16_DATA = [_a, _b, _c, _d, _e, _f, _g, _h, _i, _j, _k, _l]
FIG16_COUNT = [1, 0, 0, 0, 1, 2, 3, 1, 1, 0, 0, 0]
FIG16_ADDR = [2, 5, 6, 6, 7, 9, 9, 12]   # Fig. 16 minus its leading 0


if __name__ == "__main__":
    enc = csc_encode(FIG16_MAT)
    assert enc.data == FIG16_DATA, enc.data
    assert enc.count == FIG16_COUNT, enc.count
    assert enc.addr == FIG16_ADDR, enc.addr
    print("Fig. 16 example: PASS (1/1)")

    # count overflow: 20-row column, only the last element non-zero
    enc = csc_encode_columns([[0] * 19 + [5]])
    assert enc.data == [0, 5] and enc.count == [15, 3] and enc.addr == [2], enc
    print("count overflow: PASS (1/1)")

    # all-zero matrix
    enc = csc_encode([[0] * 5 for _ in range(4)])
    assert enc.data == [] and enc.addr == [0] * 5
    print("all-zero: PASS (1/1)")

    assert pack_word(-1, 15) == 0xFFF and pack_word(0x12, 3) == 0x312
    print("pack_word: PASS (2/2)")
