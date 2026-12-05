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
#   - address vector : START address of each column in the data vector, plus a
#                      final end (Fig. 16: 8 columns -> 9 addresses). Column c
#                      is data[addr[c] : addr[c+1]]. An all-zero column repeats
#                      the next start address.
#   - count = 4b, data = 8b, one count-data pair = one 12b word (§IV-A).
#   - iact and weight use the same run-length count. (OpenEye uses an absolute
#     index for iacts instead; we do not follow that.)
#   - SIMD = 2 weight entries (§IV-B): 24b = two 12b pairs; a column with an odd
#     number of non-zeros pads the second 12b of its last entry with zero. The
#     PE clock-gates the second MAC on an all-zero count-data pair.
#   - Dense mode (§IV-A, end): address SPads unused, count fixed to 0
#     -> csc_encode_columns(..., dense=True) stores every value with count 0.
#
# Not specified by the paper (this file's choice, revisit if needed):
#   - Count overflow: same rule as the Eyeriss v1 RLC (JSSC 2017 §IV-B: run
#     at its max, the next value is stored as-is and the run restarts), i.e. a
#     placeholder entry (data=0, count=15) per 16 zeros. The decoder needs no
#     special case. Trailing zeros at the end of a column need no entry.
#   - 12b word layout {count[3:0], data[7:0]} (count in MSBs), see pack_word.
#     24b weight entry: lane 0 (earlier entry) in [11:0], lane 1 in [23:12].
#   - SPad images store only the column START addresses, not the final end:
#     the last column ends at the data SPad entry count n_entry, which the PE knows from
#     loading. Reason: a full 16-entry iact data SPad has end = 16, which does
#     not fit the 4b iact addr entry (Fig. 17: 9×4b). Same rule for weights so
#     16 columns fit the 16-entry weight addr SPad.
#     Constraint (mapper must guarantee, asserted below): every stored start
#     address fits the addr entry, i.e. no empty iact segment starts at 16.

from dataclasses import dataclass, field

COUNT_BITS = 4
DATA_BITS = 8


@dataclass
class CSC:
    data: list = field(default_factory=list)
    count: list = field(default_factory=list)
    addr: list = field(default_factory=lambda: [0])

    @property
    def n_cols(self) -> int:
        return len(self.addr) - 1

    def col_range(self, c: int):
        return self.addr[c], self.addr[c + 1]


def csc_encode_columns(cols, count_bits: int = COUNT_BITS, dense: bool = False) -> CSC:
    """Encode a list of columns (each a list of ints). Columns may differ in length.
    dense=True: store every value (zeros too) with count 0."""
    max_count = (1 << count_bits) - 1
    out = CSC()
    for col in cols:
        run = 0
        for v in col:
            if v == 0 and not dense:
                run += 1
                continue
            while run > max_count:
                # placeholder covers max_count zeros + its own (zero) position
                out.data.append(0)
                out.count.append(max_count)
                run -= max_count + 1
            out.data.append(v)
            out.count.append(run)
            run = 0
        out.addr.append(len(out.data))
    return out


def csc_encode(mat, count_bits: int = COUNT_BITS, dense: bool = False) -> CSC:
    """Encode a row-major matrix (list of rows, M rows × N cols) column by column."""
    n_rows = len(mat)
    n_cols = len(mat[0]) if n_rows else 0
    cols = [[mat[r][c] for r in range(n_rows)] for c in range(n_cols)]
    return csc_encode_columns(cols, count_bits, dense)


PAIR_BITS = COUNT_BITS + DATA_BITS


def pack_word(data: int, count: int) -> int:
    """One 12b word (count-data pair): {count[3:0], data[7:0]}, data as 8b two's complement."""
    assert 0 <= count < 1 << COUNT_BITS
    assert -(1 << (DATA_BITS - 1)) <= data < 1 << DATA_BITS
    return (count << DATA_BITS) | (data & ((1 << DATA_BITS) - 1))


# -----------------------------------------------------------------------------
# SPad images (what is actually written into the PE scratchpads)
#   starts : addr SPad contents, one START address per column (no final end)
#   entries : data SPad contents
#   n_entry : # of data SPad entries written = end of the last column
# Sizes: Eyeriss v2 Fig. 17 / Table IV.
# -----------------------------------------------------------------------------
IACT_ADDR_DEPTH, IACT_ADDR_BITS, IACT_DATA_DEPTH = 9, 4, 16
WGHT_ADDR_DEPTH, WGHT_ADDR_BITS, WGHT_DATA_DEPTH = 16, 7, 96
SIMD = 2


class SpadLimitError(AssertionError):
    """The data does not fit a PE SPad. Subclass of AssertionError so callers
    that skip non-fitting random cases with `except AssertionError` keep working."""


def padded_pairs(csc: CSC, lanes: int = SIMD) -> int:
    """12b pairs the data SPad stores: non-zeros + count-overflow placeholders,
    each column padded to a multiple of `lanes` (§IV-B zero pad)."""
    return sum(-(-(hi - lo) // lanes) * lanes for lo, hi in map(csc.col_range, range(csc.n_cols)))


def _spad_image(csc: CSC, lanes: int, addr_depth: int, addr_bits: int, data_depth: int):
    starts, entries = [], []
    for c in range(csc.n_cols):
        lo, hi = csc.col_range(c)
        pairs = [pack_word(csc.data[k], csc.count[k]) for k in range(lo, hi)]
        pairs += [0] * (-len(pairs) % lanes)            # §IV-B zero padding
        starts.append(len(entries))
        for w in range(0, len(pairs), lanes):
            entries.append(sum(p << (PAIR_BITS * i) for i, p in enumerate(pairs[w:w + lanes])))
    if len(starts) > addr_depth:
        raise SpadLimitError(f"{len(starts)} columns > addr SPad depth {addr_depth}")
    if len(entries) > data_depth:
        raise SpadLimitError(f"{len(entries)} entries > data SPad depth {data_depth}")
    if any(s >= 1 << addr_bits for s in starts):
        raise SpadLimitError(f"start address {max(starts)} does not fit {addr_bits}b addr entry")
    return starts, entries, len(entries)


def iact_spad_image(csc: CSC):
    """iact addr SPad (9×4b) + iact data SPad (16×12b)."""
    return _spad_image(csc, 1, IACT_ADDR_DEPTH, IACT_ADDR_BITS, IACT_DATA_DEPTH)


def weight_spad_image(csc: CSC):
    """weight addr SPad (16×7b) + weight data SPad (96×24b, SIMD = 2), addresses in entries."""
    return _spad_image(csc, SIMD, WGHT_ADDR_DEPTH, WGHT_ADDR_BITS, WGHT_DATA_DEPTH)


# -----------------------------------------------------------------------------
# Fig. 16 example (M0 = 4 rows, 8 columns). Letters -> 1..12 so they are non-zero.
# Row placement read off the figure (ref paper/2019_jetcas_eyerissv2.pdf,
# p. 11) and checked against its count / address vectors. Unit test:
# golden/test_golden.py.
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
FIG16_ADDR = [0, 2, 5, 6, 6, 7, 9, 9, 12]


if __name__ == "__main__":
    enc = csc_encode(FIG16_MAT)
    assert enc.data == FIG16_DATA, enc.data
    assert enc.count == FIG16_COUNT, enc.count
    assert enc.addr == FIG16_ADDR, enc.addr
    print("Fig. 16 example: PASS (1/1)")

    # Fig. 16 as a SIMD-2 weight SPad image: per-column non-zeros 2,3,1,0,1,2,0,3
    # -> padded to 2,4,2,0,2,2,0,4 pairs -> 1,2,1,0,1,1,0,2 entries
    starts, entries, n_entry = weight_spad_image(enc)
    assert starts == [0, 1, 3, 4, 4, 5, 6, 6] and n_entry == 8, (starts, n_entry)
    assert entries[2] == pack_word(_e, 1)              # column 1's last entry: e + zero pad
    assert entries[0] == pack_word(_a, 1) | pack_word(_b, 0) << PAIR_BITS
    print("Fig. 16 weight SPad image: PASS (1/1)")

    # count overflow: 20-row column, only the last element non-zero
    enc = csc_encode_columns([[0] * 19 + [5]])
    assert enc.data == [0, 5] and enc.count == [15, 3] and enc.addr == [0, 2], enc
    print("count overflow: PASS (1/1)")

    # all-zero matrix
    enc = csc_encode([[0] * 5 for _ in range(4)])
    assert enc.data == [] and enc.addr == [0] * 6
    print("all-zero: PASS (1/1)")

    # dense mode: zeros stored, count always 0
    enc = csc_encode_columns([[3, 0, 0, 7]], dense=True)
    assert enc.data == [3, 0, 0, 7] and enc.count == [0] * 4 and enc.addr == [0, 4]
    print("dense mode: PASS (1/1)")

    # iact constraint: full 16-entry data SPad followed by an empty segment
    # would need start address 16 -> must be rejected
    enc = csc_encode_columns([[1] * 16, [0, 0]])
    try:
        iact_spad_image(enc)
        raise SystemExit("FAIL (start address 16 accepted)")
    except SpadLimitError:
        pass
    assert iact_spad_image(csc_encode_columns([[0, 0], [1] * 16]))[0] == [0, 0]
    print("iact start-address constraint: PASS (2/2)")

    assert pack_word(-1, 15) == 0xFFF and pack_word(0x12, 3) == 0x312
    print("pack_word: PASS (2/2)")
