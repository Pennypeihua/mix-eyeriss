# layer_split.py
# Golden-only helpers that fit a real CONV layer onto the existing RTL without
# any RTL change (2026-12-14, docs/baseline-deviations.md B53 / B54):
#
# split_rows(layer, rows=4)
#   Strip mining along E (output rows), Eyeriss v1 JSSC 2017 §III: one
#   cluster's mapping computes 4 output rows (cluster.py: PE column j = output
#   row j, COLS = 4), so the layer is cut into segments of `rows` output rows.
#   Segment k starts at output row e = k*rows and needs input rows
#       e*U .. e*U + U*(rows-1) + R - 1          (inclusive)
#   If the last segment has fewer than `rows` real output rows, the input rows
#   past the end of the layer are zero iacts, and the output rows they produce
#   are marked as padding (pad_rows) to be dropped.
#
# pad_channels(layer, C0)
#   Appends all-zero input channels (zero iacts and zero weights) until C is a
#   multiple of C0, so the layer runs as P = C / C0 passes of C0 channels
#   (cluster.py "Input channels in passes of C0"). Zero channels add 0 to every
#   psum, so the outputs do not change.
#
# check_split(layer, rows, C0)
#   pad_channels, then split_rows, then conv.conv2d on every segment (with its
#   bias); the real output rows of all segments, put back at their E position,
#   must equal conv.conv2d over the whole unpadded layer. Every output (m, e, f)
#   must come from exactly one segment, so the bias is added exactly once.
#
# split_cols(layer, n=1) / check_cols(layer, chunks)
#   Cut the output width F into n chunks (B58), each with its own input
#   columns; see the docstring. n = 1 keeps the layer as it is.
#
# Layer dict: the fields of cluster.layer() -- C, M, H, Wd, R, S, C0, P, x
# (C × H × Wd), W (M × C × R × S), bias (M values or None) -- plus an optional
# stride U (default 1; cluster.py takes ifmap row i + U·j, B41). Other keys are copied.
#
# Run:  cd golden && python layer_split.py

import copy
import math
import random

from conv import conv2d, out_width, rand_iact, rand_weight


def _stride(layer):
    return layer.get("U", 1)


def pad_channels(layer, C0):
    """Copy of `layer` with C rounded up to a multiple of C0 by zero channels.
    Adds C0, P = C / C0 and n_pad_ch (the number of zero channels added)."""
    C, H, Wd, R, S = layer["C"], layer["H"], layer["Wd"], layer["R"], layer["S"]
    Cp = math.ceil(C / C0) * C0
    n_pad = Cp - C
    out = copy.deepcopy(layer)
    out["x"] = out["x"] + [[[0] * Wd for _ in range(H)] for _ in range(n_pad)]
    out["W"] = [filt + [[[0] * S for _ in range(R)] for _ in range(n_pad)] for filt in out["W"]]
    out.update(C=Cp, C0=C0, P=Cp // C0, n_pad_ch=n_pad)
    return out


def fold_rows(layer, rows=3):
    """Copy of `layer` with R > rows folded into virtual input channels (this
    project's design for R > 3, user decision 2026-12-14, docs/baseline-
    deviations.md B57; the paper does not do this).

    K = ceil(R / rows). Virtual channel (c, k), k = 0..K-1, is input channel c
    restricted to filter rows rows·k .. rows·k + rows - 1. Virtual channels are
    ordered c major, k minor: index c·K + k.
      E  = floor((H - R) / U) + 1   unchanged
      H' = U·(E - 1) + rows
      x'[c·K + k] row h    = x[c] row rows·k + h    (h = 0..H'-1; 0 past H)
      W'[m][c·K + k] row r = W[m][c] row rows·k + r (0 when rows·k + r >= R)
    C' = C·K, R' = rows; S, U, bias and the other keys unchanged; adds
    n_fold = K. Output (m, e, f) of the folded layer = output of the layer:
    every (c, r) term appears once (r = rows·k + r', r' < rows), the zero
    weight rows only meet the zero (or unused) iact rows past R.
    Apply after the conv padding, before pad_channels / split_rows."""
    U, R, S, H, Wd = _stride(layer), layer["R"], layer["S"], layer["H"], layer["Wd"]
    E = out_width(H, R, U)                     # (H - R) // U + 1
    assert E >= 1, f"H = {H} < R = {R}"
    K = math.ceil(R / rows)
    Hf = U * (E - 1) + rows
    x = []
    for ch in layer["x"]:
        for k in range(K):
            x.append([list(ch[rows * k + h]) if rows * k + h < H else [0] * Wd for h in range(Hf)])
    W = [[[list(filt[c][rows * k + r]) if rows * k + r < R else [0] * S for r in range(rows)]
          for c in range(layer["C"]) for k in range(K)] for filt in layer["W"]]
    out = copy.deepcopy({k: v for k, v in layer.items() if k not in ("x", "W")})
    out.update(C=layer["C"] * K, H=Hf, R=rows, x=x, W=W, n_fold=K)
    return out


def check_fold(layer, rows=3):
    """fold_rows, then conv2d of the folded layer == conv2d of the layer
    (bias included). Returns the folded layer."""
    U = _stride(layer)
    fl = fold_rows(layer, rows)
    ref = conv2d(layer["x"], layer["W"], U, bias=layer["bias"])
    got = conv2d(fl["x"], fl["W"], U, bias=fl["bias"])
    assert got == ref, "folded layer differs from the layer"
    return fl


def split_rows(layer, rows=4):
    """List of segments, one per `rows` output rows along E. Each segment is a
    layer dict with H = U*(rows-1) + R and E = rows, plus
      e0        first output row of the layer it computes
      n_real    real output rows (rows of the segment that are kept)
      pad_rows  output rows of the segment that are padding (dropped)
      n_pad_in  input rows that are zero padding (past the end of the layer)"""
    U, R, H, Wd = _stride(layer), layer["R"], layer["H"], layer["Wd"]
    E = out_width(H, R, U)
    assert E >= 1, f"H = {H} < R = {R}"
    Hs = U * (rows - 1) + R
    segs = []
    for e0 in range(0, E, rows):
        n_real = min(rows, E - e0)
        h0 = e0 * U                                   # input rows h0 .. h0 + Hs - 1
        x = []
        n_pad_in = max(0, h0 + Hs - H)
        for ch in layer["x"]:
            x.append([list(ch[h]) if h < H else [0] * Wd for h in range(h0, h0 + Hs)])
        seg = copy.deepcopy({k: v for k, v in layer.items() if k != "x"})
        seg.update(H=Hs, x=x, e0=e0, n_real=n_real, pad_rows=list(range(n_real, rows)), n_pad_in=n_pad_in)
        segs.append(seg)
    return segs


def check_split(layer, rows=4, C0=None):
    """pad_channels (if C0) + split_rows, then compare the real outputs of all
    segments with conv2d over the whole unpadded layer. Returns the segments.
    Raises AssertionError on any mismatch, a missing or a doubled output."""
    work = pad_channels(layer, C0) if C0 else layer
    segs = split_rows(work, rows)
    check_segments(layer, segs, rows)
    return segs


def check_segments(layer, segs, rows=4):
    """The check of check_split on given segments (also used to show that a
    wrong split is caught)."""
    U, M = _stride(layer), layer["M"]
    ref = conv2d(layer["x"], layer["W"], U, bias=layer["bias"])
    E, F = len(ref[0]), len(ref[0][0])
    got = [[[None] * F for _ in range(E)] for _ in range(M)]
    seen = [[[0] * F for _ in range(E)] for _ in range(M)]
    for seg in segs:
        out = conv2d(seg["x"], seg["W"], U, bias=seg["bias"])
        assert len(out[0]) == rows, f"segment at e0 = {seg['e0']}: {len(out[0])} output rows, expected {rows}"
        for m in range(M):
            for j in range(seg["n_real"]):           # pad_rows (j >= n_real) are dropped
                e = seg["e0"] + j
                assert e < E, f"segment at e0 = {seg['e0']} keeps row {e} past E = {E}"
                for f in range(F):
                    got[m][e][f] = out[m][j][f]
                    seen[m][e][f] += 1
    for m in range(M):
        for e in range(E):
            for f in range(F):
                assert seen[m][e][f] == 1, f"output (m={m}, e={e}, f={f}) produced {seen[m][e][f]} times"
                assert got[m][e][f] == ref[m][e][f], \
                    f"output (m={m}, e={e}, f={f}): segments {got[m][e][f]}, conv2d {ref[m][e][f]}"


def split_cols(layer, n=1):
    """Cut the output width F into n chunks along F, as even as possible, the
    larger ones first (55, n = 3 -> 19 / 18 / 18). This project's design for an
    iact bank that cannot hold a whole row stream (user decision 2026-12-14,
    docs/baseline-deviations.md B58; not in the paper). Chunk i keeps output
    columns f0 .. f0 + n_real_f - 1 and takes input columns
        f0·U .. f0·U + U·(n_real_f - 1) + S - 1      (inclusive)
    (neighbouring chunks share S - U input columns, the outputs do not overlap).
    Every chunk is a layer dict with Wd = U·(n_real_f - 1) + S, plus
      f0        first output column of the layer it computes
      n_real_f  its output columns (all real: no padding along F)
    (n_real_f, not n_real: a chunk of a split_rows segment keeps the segment's
    n_real = real output rows). The bias is unchanged: every output belongs to
    one chunk, so it is added once; no psum is added across chunks.
    n = 1: one chunk, the layer's data unchanged (f0 = 0, n_real_f = F)."""
    U, S, Wd = _stride(layer), layer["S"], layer["Wd"]
    F = out_width(Wd, S, U)
    assert 1 <= n <= F, f"n = {n} chunks for F = {F}"
    sizes = [F // n + (1 if i < F % n else 0) for i in range(n)]
    chunks, f0 = [], 0
    for nf in sizes:
        c0, wd = f0 * U, U * (nf - 1) + S
        ch = copy.deepcopy({k: v for k, v in layer.items() if k != "x"})
        x = layer["x"] if n == 1 else [[row[c0:c0 + wd] for row in chn] for chn in layer["x"]]
        ch.update(Wd=wd, x=copy.deepcopy(x), f0=f0, n_real_f=nf)
        chunks.append(ch)
        f0 += nf
    return chunks


def check_cols(layer, chunks):
    """Every output (m, e, f) comes from exactly one chunk, and the chunks put
    back at f0 equal conv2d over the whole layer (bias included)."""
    U, M = _stride(layer), layer["M"]
    ref = conv2d(layer["x"], layer["W"], U, bias=layer["bias"])
    E, F = len(ref[0]), len(ref[0][0])
    got = [[[None] * F for _ in range(E)] for _ in range(M)]
    seen = [[[0] * F for _ in range(E)] for _ in range(M)]
    for ch in chunks:
        out = conv2d(ch["x"], ch["W"], U, bias=ch["bias"])
        assert len(out[0][0]) == ch["n_real_f"], f"chunk at f0 = {ch['f0']}: {len(out[0][0])} columns"
        for m in range(M):
            for e in range(E):
                for j in range(ch["n_real_f"]):
                    f = ch["f0"] + j
                    assert f < F, f"chunk at f0 = {ch['f0']} keeps column {f} past F = {F}"
                    got[m][e][f] = out[m][e][j]
                    seen[m][e][f] += 1
    for m in range(M):
        for e in range(E):
            for f in range(F):
                assert seen[m][e][f] == 1, f"output (m={m}, e={e}, f={f}) produced {seen[m][e][f]} times"
                assert got[m][e][f] == ref[m][e][f], \
                    f"output (m={m}, e={e}, f={f}): chunks {got[m][e][f]}, conv2d {ref[m][e][f]}"


def rand_layer(rng, C, M, H, Wd, R, S, U=1, sparsity=0.3, iact_signed=False, bias=True):
    """A random layer dict in the cluster.layer() format (no mapping checks)."""
    x = rand_iact(rng, (C, H, Wd), sparsity, iact_signed)
    W = rand_weight(rng, (M, C, R, S), sparsity)
    b = [rng.randint(-40000, 40000) for _ in range(M)] if bias else None
    return dict(C=C, M=M, H=H, Wd=Wd, R=R, S=S, U=U, x=x, W=W, bias=b,
                iact_dense=False, wght_dense=False, iact_signed=iact_signed)


if __name__ == "__main__":
    import cluster as Cl

    rng = random.Random(14)
    n = 0
    # (C, M, H, Wd, R, S, U, C0): E = out_width(H, R, U)
    cases = [
        (5, 4, 6, 6, 3, 3, 1, 5),       # E = 4: one segment, no padding
        (7, 4, 13, 6, 3, 3, 1, 5),      # E = 11: 4 + 4 + 3, last segment 1 pad row; C 7 -> 10
        (3, 6, 15, 7, 3, 3, 1, 2),      # E = 13 = 4 + 4 + 4 + 1: 3 pad rows; C 3 -> 4
        (2, 2, 5, 5, 3, 3, 1, 2),       # E = 3 < 4: one segment, 1 pad row
        (4, 3, 16, 8, 3, 3, 2, 3),      # U = 2: E = 7 = 4 + 3; C 4 -> 6
        (3, 2, 19, 9, 5, 5, 4, 2),      # U = 4, R = 5: E = 4; C 3 -> 4
        (6, 4, 9, 6, 1, 1, 1, 4),       # R = 1: E = 9 = 4 + 4 + 1; C 6 -> 8
        (5, 4, 15, 15, 3, 3, 1, 5),     # CONV3-like 13 × 13 outputs: E = 13
    ]
    for C, M, H, Wd, R, S, U, C0 in cases:
        L = rand_layer(rng, C, M, H, Wd, R, S, U, iact_signed=bool(n % 2))
        segs = check_split(L, 4, C0)
        E = out_width(H, R, U)
        pads = [len(s["pad_rows"]) for s in segs]
        print(f"C={C}->{segs[0]['C']} (P={segs[0]['P']}) H={H} R={R} U={U} E={E}: {len(segs)} segments, "
              f"pad output rows {pads}, zero input rows {[s['n_pad_in'] for s in segs]}: "
              f"outputs == conv2d, each once: PASS")
        n += 1
    # no bias, signed iacts
    L = rand_layer(rng, 3, 2, 10, 6, 3, 3, 1, iact_signed=True, bias=False)
    check_split(L, 4, 2)
    n += 1
    # a segment of a U = 1 layer is a valid cluster.py layer (E = 4, C % C0 = 0)
    L = rand_layer(rng, 7, 4, 9, 6, 3, 3, 1)
    for seg in check_split(L, 4, 5):
        v = Cl.build(seg)
        assert len(v["passes"]) == seg["P"] == 2
    n += 1
    # the check catches a wrong split: an output row kept twice, a row missing,
    # a bias added twice (one segment starting from 2 * bias)
    L = rand_layer(rng, 2, 2, 13, 5, 3, 3, 1)                 # E = 11: segments 4, 4, 3

    def twice(segs):
        segs[2]["e0"] -= 1                                    # rows 7..9: row 7 twice, row 10 missing

    def missing(segs):
        segs[2]["n_real"] -= 1                                # row 10 dropped as padding

    def bias2(segs):
        segs[1]["bias"] = [2 * b for b in segs[1]["bias"]]

    for mut in (twice, missing, bias2):
        segs = split_rows(L, 4)
        mut(segs)
        try:
            check_segments(L, segs)
        except AssertionError:
            n += 1
            continue
        raise SystemExit(f"FAIL: {mut.__name__} not caught")
    print(f"layer_split: PASS ({n}/{n})")
