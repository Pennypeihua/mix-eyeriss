# pe_mapping.py
# PE-level mapping for ONE PE: one filter row against one ifmap row (RS
# dataflow), with M0 / C0 / S / U given by the caller. There is deliberately
# no mapping or tiling search: the paper does not publish its mapper, so the
# caller (the user) chooses M0 / C0 / S / U and this file only checks them.
#
# Limits, Eyeriss v2 §IV-A (SPad sizes Fig. 17 / Table IV):
#   M0 <= 32                     psum SPad 32×20b ("maximum number of output channels M0")
#   C0·S <= 16                   "maximum iact window size of 16" (window = C0×S iacts)
#   compressed weights <= 192    weight data SPad 96×(24b/12b); counted as stored
#                                12b pairs = non-zeros + count-overflow placeholders
#                                + the §IV-B zero pad of odd columns
# Limits of this project's SPad layout (csc_encode.py / pe_load.py), checked too:
#   ceil(S/U) <= 9               one iact addr SPad entry per C0U segment (9×4b)
#   iact words per window <= 16  the window's ceil(S/U) segments as stored
#                                (dense: ceil(S/U)·C0·U words; sparse: non-zeros
#                                + placeholders), iact data SPad 16×12b.
#                                Whole segments are stored, so this can exceed
#                                C0·S: C0=3, S=5, U=4 -> 2 segments × 12 = 24
#                                words for a window of 15. Over 16 is an error,
#                                never truncated (decided 2026-11-07).
# Every violation raises PEMappingError (an AssertionError, see SpadLimitError).
#
# Output of map_pe(): per window the SPad images (iact addr / data, weight addr /
# data), the MAC op stream (stages 1-5) and the expected M0 psums (conv.conv1d,
# 20b), plus the sliding iact packets. write_vectors() writes the same hex
# formats as tb/pe/pe_conv1d_tb.v and tb/pe/pe_top_conv1d_tb.v read
# (pe_control.write_conv1d_vectors / write_pe_top_vectors), so those testbenches
# run on any mapping with +vec=<file>.
#
# Usage:
#   python pe_mapping.py                       self-test (limits, Table III shapes)
#   python pe_mapping.py --m0 32 --c0 5 --s 3 --u 1 --width 13 [--sparsity 0.6]
#        [--unsigned] [--iact-dense] [--wght-dense] [--seed 0] [--rows 4]
#                                              -> build/pe_map_{conv1d,top}_vectors.hex

import argparse
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from conv import conv1d, wrap, check_operands, rand_iact, rand_weight
from csc_encode import SpadLimitError, csc_encode_columns, padded_pairs, SIMD

M0_MAX = 32
IACT_WINDOW_MAX = 16
WEIGHT_PAIRS_MAX = 192
SEGMENTS_MAX = 9


class PEMappingError(SpadLimitError):
    """M0 / C0 / S / U or the data do not fit one PE."""


def check_shape(m0: int, c0: int, s: int, u: int):
    """Shape limits that do not depend on the data."""
    for name, v in (("M0", m0), ("C0", c0), ("S", s), ("U", u)):
        if v < 1:
            raise PEMappingError(f"{name} = {v} < 1")
    if m0 > M0_MAX:
        raise PEMappingError(f"M0 = {m0} > {M0_MAX} (psum SPad 32×20b)")
    if c0 * s > IACT_WINDOW_MAX:
        raise PEMappingError(f"iact window C0·S = {c0}·{s} = {c0 * s} > {IACT_WINDOW_MAX}")
    if math.ceil(s / u) > SEGMENTS_MAX:
        raise PEMappingError(f"ceil(S/U) = {math.ceil(s / u)} segments > {SEGMENTS_MAX} (iact addr SPad)")


def weight_pairs(W, wght_dense: bool = False) -> int:
    """Stored 12b weight pairs for M0 × C0 × S weights (column p = s*C0 + c)."""
    from pe_control import weight_matrix
    Wm = weight_matrix(W)
    cols = [[Wm[m][p] for m in range(len(Wm))] for p in range(len(Wm[0]))]
    return padded_pairs(csc_encode_columns(cols, dense=wght_dense), SIMD)


@dataclass
class PEMapping:
    m0: int
    c0: int
    s: int
    u: int
    iact_signed: bool
    x: list                      # C0 × width iacts
    W: list                      # M0 × C0 × S weights
    windows: list                # per window: (SPad images, MAC op stream)
    loads: list                  # per window: segments written before it
    ref: list                    # M0 × E expected psums (20b)
    weight_pairs: int = 0
    iact_words: list = field(default_factory=list)   # stored iact words per window

    def as_case(self) -> dict:
        """Case dict used by pe_control's vector writers."""
        return dict(x=self.x, W=self.W, u=self.u, signed=self.iact_signed,
                    windows=self.windows, ref=self.ref)


def map_pe(x, W, m0: int, c0: int, s: int, u: int, iact_signed: bool,
           iact_dense: bool = False, wght_dense: bool = False, layer: str = "pe") -> PEMapping:
    """One PE, one 1D conv: x C0 × width, W M0 × C0 × S, stride U."""
    from pe_control import pe_conv1d, psums_from_ops
    check_shape(m0, c0, s, u)
    if len(x) != c0 or len(W) != m0 or any(len(W[m]) != c0 or any(len(r) != s for r in W[m])
                                           for m in range(m0)):
        raise PEMappingError("x / W shapes do not match M0, C0, S")
    if len(x[0]) < s or any(len(r) != len(x[0]) for r in x):
        raise PEMappingError(f"ifmap row width {len(x[0])} < S = {s}")
    check_operands(x, W, iact_signed)

    n_pairs = weight_pairs(W, wght_dense)
    if n_pairs > WEIGHT_PAIRS_MAX:
        raise PEMappingError(f"compressed weights = {n_pairs} pairs > {WEIGHT_PAIRS_MAX}")
    try:
        windows, loads = pe_conv1d(x, W, u, iact_dense, wght_dense)
    except SpadLimitError as err:
        raise PEMappingError(f"iact window does not fit the iact SPads: {err}") from None

    ref = conv1d(x, W, u, layer=layer)
    for e, (_, ops) in enumerate(windows):         # op stream must give the reference
        got = [wrap(v) for v in psums_from_ops(ops, m0, iact_signed)]
        assert got == [ref[m][e] for m in range(m0)], f"window {e}: op stream != conv1d"
    return PEMapping(m0, c0, s, u, iact_signed, x, W, windows, loads, ref,
                     n_pairs, [img["i_n_entry"] for img, _ in windows])


def write_vectors(mappings, out_dir, name="pe_map", seed=0):
    """Hex files for tb/pe/pe_conv1d_tb.v and tb/pe/pe_top_conv1d_tb.v."""
    from pe_control import write_conv1d_vectors, write_pe_top_vectors
    cases = [m.as_case() for m in mappings]
    p1 = write_conv1d_vectors(out_dir, seed, cases, f"{name}_conv1d")[0]
    p2 = write_pe_top_vectors(out_dir, seed, cases, f"{name}_top")[0]
    return p1, p2


# -----------------------------------------------------------------------------
# Eyeriss v2 Table III: sparse AlexNet, per PE (M0, C0, S, # non-zero weights
# after compression). U: AlexNet strides (CONV1 4, others 1; FC as CONV with a
# filter row as wide as the input row).
# -----------------------------------------------------------------------------
TABLE3 = {           # name: (M0, C0, S, nominal, compressed, U)
    "CONV1": (12, 1, 11, 132, 64, 4),
    "CONV2": (32, 2, 5, 320, 86, 1),
    "CONV3": (32, 5, 3, 480, 126, 1),
    "CONV4": (24, 4, 3, 288, 100, 1),
    "CONV5": (32, 4, 3, 384, 174, 1),
    "FC6":   (32, 2, 6, 384, 92, 1),
    "FC7":   (32, 15, 1, 480, 84, 1),
    "FC8":   (32, 15, 1, 480, 170, 1),
}


def table3_weights(rng, m0, c0, s, nnz):
    """M0 × C0 × S signed weights with exactly nnz non-zeros, spread over the
    columns (round robin) so no column needs a count-overflow placeholder."""
    W = [[[0] * s for _ in range(c0)] for _ in range(m0)]
    cols = [(c, j) for j in range(s) for c in range(c0)]
    per_col = [nnz // len(cols) + (i < nnz % len(cols)) for i in range(len(cols))]
    for (c, j), n in zip(cols, per_col):
        rows = sorted(rng.sample(range(m0), n))
        # at most 15 zeros between non-zeros and before the first one
        assert all(b - a <= 16 for a, b in zip([-1] + rows, rows)), "placeholder needed"
        for m in rows:
            W[m][c][j] = rng.choice([v for v in range(-128, 128) if v])
    return W


def _table3_mappings(seed=0, width_windows=3):
    rng = random.Random(seed)
    out = {}
    for name, (m0, c0, s, nominal, nnz, u) in TABLE3.items():
        assert m0 * c0 * s == nominal, name                  # Table III self-consistency
        width = s + u * (width_windows - 1) if not name.startswith("FC") else s
        x = rand_iact(rng, (c0, width), 0.5, signed=False)   # post-ReLU iacts
        for _ in range(100):
            try:
                W = table3_weights(rng, m0, c0, s, nnz)
                break
            except AssertionError:
                continue
        out[name] = map_pe(x, W, m0, c0, s, u, iact_signed=False)
    return out


def _expect_error(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except PEMappingError as err:
        return str(err)
    raise SystemExit(f"FAIL (no PEMappingError for {fn.__name__}{args})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("m0", "c0", "s", "u", "width"):
        ap.add_argument(f"--{k}", type=int)
    ap.add_argument("--sparsity", type=float, default=0.5)
    ap.add_argument("--unsigned", action="store_true")
    ap.add_argument("--iact-dense", action="store_true")
    ap.add_argument("--wght-dense", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=1, help="ifmap rows (independent random data)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "build"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    if args.m0 is not None:
        rng = random.Random(args.seed)
        width = args.width or args.s
        signed = not args.unsigned
        maps = []
        for _ in range(args.rows):
            x = rand_iact(rng, (args.c0, width), args.sparsity, signed)
            W = rand_weight(rng, (args.m0, args.c0, args.s), args.sparsity)
            maps.append(map_pe(x, W, args.m0, args.c0, args.s, args.u, signed,
                               args.iact_dense, args.wght_dense))
        p1, p2 = write_vectors(maps, out, seed=args.seed)
        m = maps[0]
        print(f"M0={m.m0} C0={m.c0} S={m.s} U={m.u}: {len(m.windows)} windows/row, "
              f"weight pairs {m.weight_pairs}/{WEIGHT_PAIRS_MAX}, iact words {max(m.iact_words)}/16")
        print(f"wrote {p1}\nwrote {p2}")
        raise SystemExit(0)

    # 1. shape limits
    n = 0
    for bad in ((33, 1, 3, 1), (32, 2, 9, 1), (1, 17, 1, 1), (1, 1, 10, 1), (0, 1, 3, 1), (4, 1, 3, 0)):
        _expect_error(check_shape, *bad)
        n += 1
    check_shape(32, 1, 16, 2)
    check_shape(32, 16, 1, 1)
    print(f"shape limits: PASS ({n + 2}/{n + 2})")

    # 2. weight limit: Table III CONV3 dense (480 > 192) rejected, 96 pairs fit
    rng = random.Random(0)
    x = rand_iact(rng, (5, 5), 0.0, True)
    msg = _expect_error(map_pe, x, rand_weight(rng, (32, 5, 3), 0.0), 32, 5, 3, 1, True)
    assert "480 pairs > 192" in msg, msg
    # exactly 192 pairs (12 columns × 16) fits, 193 non-zeros -> 194 pairs does not
    W = table3_weights(rng, 32, 4, 3, 192)
    assert weight_pairs(W) == 192
    map_pe(rand_iact(rng, (4, 3), 0.0, True), W, 32, 4, 3, 1, True)
    W = table3_weights(rng, 32, 4, 3, 193)
    assert "194 pairs" in _expect_error(map_pe, rand_iact(rng, (4, 3), 0.0, True), W, 32, 4, 3, 1, True)
    # SIMD pads count: 13 columns × 1 non-zero = 26 pairs
    W = table3_weights(rng, 4, 13, 1, 13)
    assert weight_pairs(W) == 26
    print("weight limit (192 pairs incl. SIMD pad): PASS (4/4)")

    # 3. iact SPad limit of this layout: C0·S = 15 <= 16 but dense C0=3, S=5,
    #    U=4 stores 2 segments × 12 = 24 words
    msg = _expect_error(map_pe, rand_iact(rng, (3, 9), 0.0, True), rand_weight(rng, (2, 3, 5), 0.5),
                        2, 3, 5, 4, True, iact_dense=True)
    assert "iact SPads" in msg, msg
    # operand ranges: unsigned iact 255 fine, -1 rejected
    map_pe([[255, 0, 1]], [[[1, -1, 2]]], 1, 1, 3, 1, iact_signed=False)
    try:
        map_pe([[-1, 0, 1]], [[[1, -1, 2]]], 1, 1, 3, 1, iact_signed=False)
        raise SystemExit("FAIL (unsigned iact -1 accepted)")
    except AssertionError:
        pass
    print("iact SPad / operand limits: PASS (3/3)")

    # 4. Table III shapes fit one PE with their compressed weight counts
    maps = _table3_mappings()
    for name, m in maps.items():
        print(f"  {name:5s} M0={m.m0:2d} C0={m.c0:2d} S={m.s:2d} U={m.u}  "
              f"weights {TABLE3[name][4]:3d} nz -> {m.weight_pairs:3d} pairs, "
              f"iact words/window <= {max(m.iact_words):2d}, {len(m.windows)} windows")
    print(f"Table III shapes: PASS ({len(maps)}/{len(maps)})")
    p1, p2 = write_vectors(list(maps.values()), out, "pe_map_table3")
    print(f"wrote {p1}\nwrote {p2}")
