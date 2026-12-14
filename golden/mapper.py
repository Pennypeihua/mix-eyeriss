# mapper.py
# Mapping search for a real CONV layer on the 8×2 mesh (192 PEs), INT8 only,
# and the command + vectors for tb/top/top_conv_tb.v (2026-12-14).
#
# Scope, version 1 (user decisions 2026-12-14):
#   - R > 3 (AlexNet CONV1 / CONV2): no psum chain across clusters (it needs
#     P = 1, B36). layer_split.fold_rows folds the filter rows into virtual
#     input channels of R = 3 (B57), then the layer runs like CONV3-5. The
#     whole-layer check compares with numpy_ref of the UNFOLDED layer.
#     R <= 3: unchanged.
#   - Vertical stride U: cluster.build, PE(i, j) takes ifmap row i + U·j (B41).
#   - groups = 2: every group is mapped as its own layer; the outputs are
#     concatenated along M.
#   - Split across clusters as Fig. 9a (weight grouped, iact interleaved, B40; the 8×2
#     division of work is B56): all 16
#     clusters compute the same 4 output rows, cluster k computes its own M0
#     output channels, the iacts are broadcast from cluster (0,0) (iact routers
#     BCAST, routing mask = the RS diagonal, the same in every cluster), every
#     cluster gets its own weights (weight routers unicast) and its own bias.
#     Tile t (along M, B46) gives cluster k channels (16t + k)·M0 .. + M0 - 1,
#     so only M = 16·M0·T is accepted (no partial tile, no zero filters).
#   - E: golden/layer_split.split_rows (4 output rows per segment, last segment
#     zero-padded, B54); C: layer_split.pad_channels to a multiple of C0 (B55).
#     --col-splits n (default 1): every row segment is also cut along the output
#     width into n chunks (layer_split.split_cols, B58), for a layer whose iact
#     row streams do not fit the 512-entry iact bank (CONV1). Segment index =
#     row segment · n + chunk.
#     Every segment is one layer of the vector file; all segments share one
#     command, only the data differs.
#   - Weights sparse (wsp = 1) or dense weight mode (wsp = 0). The "dense"
#     runs of version 1 use the SAME pruned weights in dense weight mode; they
#     test the dense weight path, they are not a dense AlexNet (the unpruned
#     model is not quantized yet).
#
# Search space: M0 = 1..32 with M = 16·M0·T (T integer), C0 = 1..floor(16 / S).
# Legality = the existing checks, unchanged: per (cluster, tile) cluster.build
# (map_pe with the real weights of every PE and pass: compressed weights <= 192
# pairs, iact window limits; per-pass deadlock check; check_agen of every iact
# stream <= 512; check_psum_tile / psum agen, W <= 384), then on the 8×2 record
# mesh.finish (iact / weight planes, psum layout, the deadlock check with every
# PE of the 16 clusters) and command.fields (command checks).
#
# Scoring:
#   stage 1 (Python): busiest-PE MAC ops = max over the 192 PEs of the ops of
#     the op streams map_pe produces (cluster.build n_ops), summed over tiles,
#     passes and row segments. This is ONLY A LOWER BOUND on compute time: it
#     ignores iact / weight load stalls, the NoC, the GLB and the psum drain.
#   stage 2 (RTL): top_conv_tb on 8×2 with +in_pct=100 +out_pct=100; the
#     start -> done cycle count. Ranking uses the first row segment only (output
#     rows 0-3); the chosen mapping then runs all segments and the whole layer is
#     checked bit-exact (see check_layer).
#
# Usage (from golden/):
#   python mapper.py search  --layer conv3 [--wmode sparse|dense] [--jobs 18]
#   python mapper.py vectors --layer conv3 --m0 24 --c0 5 [--segments 0] [--wmode ...] [--col-splits 3]
#   python mapper.py sim     --layer conv3 --m0 24 --c0 5 --vec <hex> [--tag seg0]
# Outputs: build/mapper/<layer>_<wmode>.csv (+ .json state), build/mapper/*.hex

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import cluster as Cl
import command as Cmd
import mesh as Mh
from layer_split import fold_rows, pad_channels, split_cols, split_rows

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
OUT_DIR = BUILD / "mapper"
IMAGE_DIR = BUILD / "alexnet_reg" / "00"
DIMS = Mh.DIMS_8
NC = Mh.NC8
ROWS_PER_SEG = Cl.COLS                       # one cluster computes 4 output rows
LANE = 20


class MapperError(ValueError):
    """A layer version 1 of the mapper does not handle."""


# -----------------------------------------------------------------------------
# layer
# -----------------------------------------------------------------------------
def load_layers(name, image_dir=IMAGE_DIR):
    """npz -> one layer dict per group (cluster.layer() fields + U), iacts
    zero-padded by the layer's pad (the conv padding, not B54). R > 3: the
    group is folded (fold_rows, after the padding, B57); the unfolded group
    is kept in L["orig"] for the whole-layer check. n_fold = 1 when R <= 3."""
    d = np.load(Path(image_dir) / f"{name}.npz")
    G, U, p = int(d["groups"]), int(d["stride"]), int(d["pad"])
    w = d["weight"].astype(np.int64)
    M, Cg, R, S = w.shape
    x = np.pad(d["iact"].astype(np.int64), ((0, 0), (p, p), (p, p)))
    signed = bool(x.min() < 0)
    lo, hi = (-128, 127) if signed else (0, 255)
    assert lo <= x.min() and x.max() <= hi, "iact outside 8b"
    assert -128 <= w.min() and w.max() <= 127, "weight outside 8b"
    b = d["bias_q"].astype(np.int64)
    Mg = M // G
    out = []
    for g in range(G):
        xs = x[g * Cg:(g + 1) * Cg]
        L = dict(C=Cg, M=Mg, H=xs.shape[1], Wd=xs.shape[2], R=R, S=S, U=U,
                 x=xs.tolist(), W=w[g * Mg:(g + 1) * Mg].tolist(), bias=b[g * Mg:(g + 1) * Mg].tolist(),
                 iact_dense=False, wght_dense=False, iact_signed=signed, group=g)
        if R > 3:
            L = dict(fold_rows(L), orig=L)
        else:
            L["n_fold"] = 1
        out.append(L)
    return out, d


def candidates(L):
    """(M0, T, C0) the 8×2 command can express with the Fig. 9a split."""
    per_cluster, rem = divmod(L["M"], NC)
    if rem:
        raise MapperError(f"M = {L['M']} is not a multiple of 16 clusters")
    out = []
    for m0 in range(1, Cmd.M0_MAX + 1):
        if per_cluster % m0:
            continue
        for c0 in range(1, 16 // L["S"] + 1):
            out.append((m0, per_cluster // m0, c0))
    return out


def numpy_ref(L):
    """Independent reference (numpy int64, nothing from golden/): bias + sum, 20b two's complement wrap.
    A folded layer is checked against its unfolded layer (L["orig"]). Stride U both ways."""
    L = L.get("orig", L)
    U = L.get("U", 1)
    x, w = np.array(L["x"], np.int64), np.array(L["W"], np.int64)
    R, S = L["R"], L["S"]
    E, F = (x.shape[1] - R) // U + 1, (x.shape[2] - S) // U + 1
    out = np.repeat(np.array(L["bias"], np.int64)[:, None, None], E, 1).repeat(F, 2)
    for r in range(R):
        for s in range(S):
            out += np.einsum("mc,cef->mef", w[:, :, r, s],
                             x[:, r:r + U * (E - 1) + 1:U, s:s + U * (F - 1) + 1:U])
    return ((out + (1 << 19)) & ((1 << 20) - 1)) - (1 << 19)   # 20b two's complement wrap


# -----------------------------------------------------------------------------
# one (cluster, tile) of a segment: cluster.build, in a worker process
# -----------------------------------------------------------------------------
_W = {}


def _init(layers):
    _W["layers"] = layers
    _W["segs"] = {}


def segments_of(L, c0, ncol=1):
    """pad_channels, split_rows (4 output rows), then split_cols (ncol chunks
    along the width) of every row segment: row segment major, chunk minor."""
    return [ch for seg in split_rows(pad_channels(L, c0), ROWS_PER_SEG) for ch in split_cols(seg, ncol)]


def _segments(gi, c0, wdense, ncol):
    key = (gi, c0, wdense, ncol)
    if key not in _W["segs"]:
        L = dict(_W["layers"][gi], wght_dense=wdense)
        _W["segs"][key] = segments_of(L, c0, ncol)
    return _W["segs"][key]


def _unit(job):
    gi, wdense, m0, T, c0, ncol, si, t, k = job
    seg = _segments(gi, c0, wdense, ncol)[si]
    ms = range((t * NC + k) * m0, (t * NC + k + 1) * m0)
    Lk = dict(seg, M=m0, W=[seg["W"][m] for m in ms], bias=[seg["bias"][m] for m in ms] if seg["bias"] else None)
    try:
        v = Cl.build(Lk)
    except Exception as err:                          # any check of cluster.build
        return job, None, f"{type(err).__name__}: {str(err)[:200]}"
    return job, v, None


# -----------------------------------------------------------------------------
# 8×2 record of one segment (Fig. 9a)
# -----------------------------------------------------------------------------
def assemble(name, seg, m0, T, builds):
    """builds[(t, k)] = cluster.build of cluster k, tile t. Runs mesh.finish
    per tile and command.fields; returns the record."""
    F = (seg["Wd"] - seg["S"]) // seg.get("U", 1) + 1
    R = seg["R"]
    planes = [({c: Mh.BCAST for c in Mh._clusters(DIMS)}, [(0, 0)], set(Mh._clusters(DIMS)))] * 3
    wplanes = [({c: 0 for c in Mh._clusters(DIMS)}, Mh._clusters(DIMS), set(Mh._clusters(DIMS)))] * R
    columns = [[k * Mh.N_PE + Cl.pe_index(i, j) for i in range(R)] for k in range(NC) for j in range(Cl.COLS)]
    cl_ref, clusters, tiles = None, None, []
    for t in range(T):
        v0 = builds[(t, 0)]
        P = len(v0["passes"])
        cls, passes = [], []
        for k in range(NC):
            v = builds[(t, k)]
            c = Cmd._cluster_dict(v)
            c.update(imode=[Mh.BCAST] * 3, wmode=[0] * 3, pmode=[0] * 4)
            cls.append(c)
            for q in range(P):                        # the broadcast iacts are the same for every cluster
                assert v["passes"][q]["i_streams"] == v0["passes"][q]["i_streams"], (t, k, q)
        cfg = {kk: vv for kk, vv in cls[0].items()}
        for k, c in enumerate(cls):
            Cmd._need(c == cfg, f"tile {t} cluster {k} needs another config")
        Cmd._need(cl_ref is None or cfg == cl_ref, f"tile {t} needs another config")
        cl_ref, clusters = cfg, cls
        for q in range(P):
            passes.append([(builds[(t, k)]["passes"][q]["w_streams"],
                            v0["passes"][q]["i_streams"] if k == 0 else [[], [], []]) for k in range(NC)])
        orders = []                                   # every PE of the 16 clusters takes the broadcast
        iact_plan = []
        for q in range(P):
            o = [[([kk * Mh.N_PE + p for kk in range(NC) for p in pes], f, n) for pes, f, n in rq]
                 for rq in v0["passes"][q]["i_order"]]
            iact_plan.append((planes, o))
        Mh.finish(f"{name} tile {t}", cls, passes, iact_plan, wplanes, columns, F, DIMS)
        tiles.append(dict(passes=passes, bias=[builds[(t, k)]["bias"] for k in range(NC)],
                          out=[builds[(t, k)]["out"] for k in range(NC)]))
    rec = dict(name=name, dims=DIMS, clusters=clusters, tiles=tiles, M=T * m0)
    lay, per = Cmd.fields(rec)                        # command checks
    Cmd.encode(lay, per)
    return rec, lay


def _unpack(entries, m0, F):
    k = -(-m0 // 2)
    assert len(entries) == k * F
    v = np.zeros((2 * k, F), np.int64)
    for f in range(F):
        for j in range(k):
            e = entries[f * k + j]
            for lane in range(2):
                u = (e >> (LANE * lane)) & ((1 << LANE) - 1)
                v[2 * j + lane, f] = u - (1 << LANE) if u >> (LANE - 1) else u
    return v[:m0]


def segment_outputs(rec, seg, m0, T):
    """Expected output entries of a record -> M × n_real × F (padding rows dropped)."""
    F = (seg["Wd"] - seg["S"]) // seg.get("U", 1) + 1
    got = np.zeros((T * NC * m0, seg["n_real"], F), np.int64)
    for t, tl in enumerate(rec["tiles"]):
        for k in range(NC):
            for j in range(seg["n_real"]):
                ch = (t * NC + k) * m0
                got[ch:ch + m0, j] = _unpack(tl["out"][k][j], m0, F)
    return got


# -----------------------------------------------------------------------------
# evaluation of one mapping
# -----------------------------------------------------------------------------
def evaluate(pool, gi, L, wdense, m0, T, c0, seg_ids=None, keep=False, log=print, ncol=1):
    """Legality + stage-1 count over all segments (or seg_ids). keep: also
    return the records (for vectors). ncol: chunks along the width (B58)."""
    segs = segments_of(dict(L, wght_dense=wdense), c0, ncol)
    seg_ids = range(len(segs)) if seg_ids is None else seg_ids
    ops = np.zeros((NC, Mh.N_PE), np.int64)
    info = dict(M0=m0, C0=c0, T=T, n_fold=L["n_fold"], P=segs[0]["P"], n_segments=len(segs), pad_channels=segs[0]["n_pad_ch"],
                col_splits=ncol, pad_rows=sum(len(s["pad_rows"]) for s in segs if s["f0"] == 0),
                legal=True, reason="", iact_bank_max=[])
    recs, lays = [], []
    for si in seg_ids:
        seg = segs[si]
        jobs = [(gi, wdense, m0, T, c0, ncol, si, t, k) for t in range(T) for k in range(NC)]
        builds = {}
        for job, v, err in pool.imap_unordered(_unit, jobs):
            if err:
                info.update(legal=False, reason=f"segment {si} tile {job[7]} cluster {job[8]}: {err}")
                return info, None
            builds[(job[7], job[8])] = v
        try:
            rec, lay = assemble(f"{m0}x{T} C0={c0} seg{si}", seg, m0, T, builds)
        except Exception as err:
            info.update(legal=False, reason=f"segment {si}: {type(err).__name__}: {str(err)[:200]}")
            return info, None
        for (t, k), v in builds.items():
            for p in v["passes"]:
                for pe, n in p["n_ops"].items():
                    ops[k, pe] += n
        # off-chip iact beats into cluster (0,0), the broadcast source (Fig. 9a), length beats included;
        # the other 15 clusters only get a zero length beat per pass and bank
        ins0 = Cmd.streams(rec)[0][0]
        info["iact_beats"] = info.get("iact_beats", 0) + sum(len(st) for st in ins0[:3])
        # longest iact bank stream (routing beats included, no length beat) per bank, over tiles and passes
        info["iact_bank_max"].append([max(len(pc[k][1][b]) for tl in rec["tiles"] for pc in tl["passes"]
                                          for k in range(NC)) for b in range(3)])
        info["max_iact_beats"] = max(info.get("max_iact_beats", 0),
                                     max(len(s) for cl in Cmd.streams(rec)[0] for s in cl[:3]))
        if keep:
            recs.append((si, seg, rec))
        lays.append(lay)
        log(f"  {m0}x{T} C0={c0} segment {si}: legal")
    info["stage1_ops_busiest_pe"] = int(ops.max())
    return info, recs


def iact_beats_unfolded(L, c0):
    """Estimate for B57: off-chip iact beats if the UNFOLDED layer (L["orig"])
    ran with the same C0 and 4-row segments and every pass sent each input row
    it needs ONCE (rows i + U·j, i < R, j < 4, of the segment's
    rows e0·U .. e0·U + U·3 + R - 1 of C0 original channels; rows no PE would
    use are not sent, as in cluster.build), i.e. what a psum chain of R PE rows
    would get. Built with the same packet code as cluster.build (row_segments,
    iact_row_packets, one routing beat per packet) plus one length beat per
    pass and iact bank (B44)."""
    from noc_local import frame
    from pe_control import row_segments
    from pe_load import iact_row_packets
    O = L.get("orig", L)
    S, R, U = O["S"], O["R"], O.get("U", 1)
    F = (O["Wd"] - S) // U + 1
    n_segment = math.ceil(S / U)
    used = sorted({i + U * j for i in range(R) for j in range(ROWS_PER_SEG)})
    total = 0
    for seg in split_rows(pad_channels(O, c0), ROWS_PER_SEG):
        for q in range(seg["P"]):
            total += Cl.N_IACT_ROUTERS                        # length beat of each iact bank
            for h in used:
                xr = [seg["x"][c][h] for c in range(q * c0, (q + 1) * c0)]
                sl = row_segments(xr, U)
                sl += [[0] * (c0 * U)] * max(0, F - 1 + n_segment - len(sl))
                total += sum(len(frame(0, p)) for p in
                             iact_row_packets(sl[:F - 1 + n_segment], n_segment, O["iact_dense"]))
    return total


def _place(seg):
    """(rows, columns) of the layer's output a segment computes."""
    nf = seg.get("n_real_f", (seg["Wd"] - seg["S"]) // seg.get("U", 1) + 1)
    f0 = seg.get("f0", 0)
    return slice(seg["e0"], seg["e0"] + seg["n_real"]), slice(f0, f0 + nf)


def check_layer(L, m0, T, recs):
    """Whole layer bit-exact: the expected outputs of all segments, padding rows
    dropped, put back at their (E, F) position == numpy_ref of the unfolded,
    unsplit layer (independent of conv.py). Every output must be written once."""
    ref = numpy_ref(L)
    got = np.full(ref.shape, np.iinfo(np.int64).min, np.int64)
    seen = np.zeros(ref.shape, np.int64)
    for _, seg, rec in recs:
        o = segment_outputs(rec, seg, m0, T)
        e, f = _place(seg)
        got[:, e, f] = o
        seen[:, e, f] += 1
    assert np.all(seen == 1), "an output is written twice or never"
    n_bad = int(np.sum(got != ref))
    return n_bad, int(ref.size)


# -----------------------------------------------------------------------------
# CSV / state
# -----------------------------------------------------------------------------
FIELDS = ["group", "M0", "C0", "T", "n_fold", "col_splits", "P", "n_segments", "pad_channels", "pad_rows", "legal",
          "stage1_ops_busiest_pe", "iact_beats", "iact_beats_unfolded_est", "numpy_equal", "stage2_cycles_seg0", "stage2_seg0", "full_cycles", "full_result",
          "sim_seconds", "full_sim_seconds", "reason"]


def header_lines(layer, wmode):
    lines = [f"# layer {layer}, image build/alexnet_reg/00 (dataset row 513), INT8, 8x2 mesh, Fig. 9a split",
             "# stage1_ops_busiest_pe: MAC ops of the busiest PE (map_pe op streams, all tiles / passes /"
             " segments); a LOWER BOUND on compute, ignores load stalls",
             "# stage2_cycles_seg0: top_conv_tb start->done cycles of the FIRST ROW SEGMENT ONLY (output"
             " rows 0-3), +in_pct=100 +out_pct=100; not the whole layer",
             "# full_cycles: all row segments, summed (chosen mapping only), each segment its own run;"
             " full_result: PASS = every segment's RTL outputs == golden expected outputs, and the golden"
             " expected outputs of the whole layer == an independent numpy reference (mapper.py vectors)",
             "# sim_seconds: wall-clock of the segment-0 run; full_sim_seconds: sum over the segment runs"]
    if wmode == "dense":
        lines.append("# dense weight mode (wsp = 0) with the SAME PRUNED weights; NOT a dense AlexNet"
                     " (imagenet-caffe-alex.mat is not quantized yet)")
    else:
        lines.append("# sparse weight mode (wsp = 1), pruned weights (AlexNet_EnergyAwarePruning)")
    return lines


def state_path(layer, wmode):
    return OUT_DIR / f"{layer}_{wmode}.json"


def load_state(layer, wmode):
    p = state_path(layer, wmode)
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(layer, wmode, st):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state_path(layer, wmode).write_text(json.dumps(st, indent=1))
    rows = sorted(st.values(), key=lambda r: (r["group"], not r["legal"], r.get("stage1_ops_busiest_pe") or 0,
                                              r["M0"], r["C0"]))
    with (OUT_DIR / f"{layer}_{wmode}.csv").open("w", newline="") as f:
        for ln in header_lines(layer, wmode):
            f.write(ln + "\n")
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def key_of(g, m0, c0, ncol=1):
    return f"g{g}_m{m0}_c{c0}" + (f"_cs{ncol}" if ncol > 1 else "")


# -----------------------------------------------------------------------------
# commands
# -----------------------------------------------------------------------------
def cmd_search(a):
    layers, _ = load_layers(a.layer)
    wdense = a.wmode == "dense"
    st = load_state(a.layer, a.wmode)
    with mp.Pool(a.jobs, _init, (layers,)) as pool:
        for gi, L in enumerate(layers):
            for m0, T, c0 in candidates(L):
                k = key_of(gi, m0, c0, a.col_splits)
                if k in st and "stage1_ops_busiest_pe" in st[k] or (k in st and not st[k]["legal"]):
                    continue
                t0 = time.time()
                info, _ = evaluate(pool, gi, L, wdense, m0, T, c0, log=lambda *_: None, ncol=a.col_splits)
                info["group"] = gi
                st[k] = dict(st.get(k, {}), **info)
                save_state(a.layer, a.wmode, st)
                print(f"group {gi} M0={m0} T={T} C0={c0}: {'legal' if info['legal'] else 'ILLEGAL'} "
                      f"{info.get('stage1_ops_busiest_pe', '')} {info['reason']} ({time.time() - t0:.0f} s)",
                      flush=True)


def cmd_vectors(a):
    layers, _ = load_layers(a.layer)
    wdense = a.wmode == "dense"
    gi = a.group
    L = layers[gi]
    m0, c0 = a.m0, a.c0
    T = L["M"] // (NC * m0)
    assert (m0, T, c0) in candidates(L), "not a candidate"
    segs = None if a.segments is None else a.segments
    with mp.Pool(a.jobs, _init, (layers,)) as pool:
        info, recs = evaluate(pool, gi, L, wdense, m0, T, c0, seg_ids=segs, keep=True, ncol=a.col_splits)
    if not info["legal"]:
        raise SystemExit(f"illegal: {info['reason']}")
    if segs is None:
        n_bad, n = check_layer(L, m0, T, recs)
        print(f"whole layer (group {gi}): expected outputs vs numpy reference: {n - n_bad}/{n} equal")
        info["numpy_equal"] = f"{n - n_bad}/{n}"
        if L["n_fold"] > 1:
            info["iact_beats_unfolded_est"] = iact_beats_unfolded(L, c0)
        print(f"off-chip iact beats: {info['iact_beats']}"
              + (f", unfolded estimate {info['iact_beats_unfolded_est']}, ratio "
                 f"{info['iact_beats'] / info['iact_beats_unfolded_est']:.3f}" if L["n_fold"] > 1 else ""))
        if n_bad:
            raise SystemExit("FAIL: expected outputs differ from the numpy reference")
    else:
        for si, seg, rec in recs:                    # the rows / columns the segment covers
            e, f = _place(seg)
            ref = numpy_ref(L)[:, e, f]
            got = segment_outputs(rec, seg, m0, T)
            assert np.array_equal(ref, got), f"segment {si}: expected outputs differ from numpy"
        print(f"segments {segs}: expected outputs == numpy reference")
    if segs is None:                             # whole layer: legality + stage 1 into the CSV
        with _state_lock(a.layer, a.wmode):
            st = load_state(a.layer, a.wmode)
            k = key_of(gi, m0, c0, a.col_splits)
            st[k] = dict(st.get(k, {}), group=gi, **info)
            save_state(a.layer, a.wmode, st)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "all" if segs is None else "seg" + "_".join(map(str, segs))
    cs = f"_cs{a.col_splits}" if a.col_splits > 1 else ""
    path = OUT_DIR / f"{a.layer}_{a.wmode}_g{gi}_m{m0}_c{c0}{cs}_{tag}_vectors.hex"
    Cmd.write_vectors([rec for _, _, rec in recs], path)
    lim = dict(max_beats=info["max_iact_beats"] + 16, passes=T * info["P"])
    (path.with_suffix(".json")).write_text(json.dumps(lim))
    print("wrote", path, lim)


def _pow2(n):
    return 1 << max(10, math.ceil(math.log2(max(n, 1))))


def sim_binary(max_beats, max_passes):
    """top_conv_tb 8×2 compiled for these array sizes (cached; compile before running sims in parallel)."""
    mb, mpz = _pow2(max_beats), _pow2(max_passes)
    sim_dir = OUT_DIR / "sim"
    sim_dir.mkdir(parents=True, exist_ok=True)
    binp = sim_dir / f"top_8x2_b{mb}_p{mpz}.vvp"
    rtl = [str(p.relative_to(ROOT)) for d in ("MAC", "pe", "cluster", "glb", "noc", "top")
           for p in sorted((ROOT / "rtl" / d).glob("*.v"))]
    if not binp.exists():
        subprocess.run(["iverilog", "-g2012", "-I", "rtl/include", "-DROWS=8", "-DCOLS=2",
                        f"-DMAX_BEATS={mb}", f"-DMAX_PASSES={mpz}", "-s", "top_conv_tb",
                        "-o", str(binp), *rtl, "tb/top/top_conv_tb.v"], cwd=ROOT, check=True)
    return binp


def run_sim(vec, max_beats, max_passes, timeout, log_path):
    """Run top_conv_tb 8×2; returns (result, cycles list, seconds)."""
    binp = sim_binary(max_beats, max_passes)
    t0 = time.time()
    with open(log_path, "w") as lf:
        subprocess.run(["vvp", "-n", str(binp), f"+vec={Path(vec).as_posix()}", "+in_pct=100", "+out_pct=100",
                        f"+timeout={timeout}"], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
    sec = time.time() - t0
    text = Path(log_path).read_text()
    cycles = [int(c) for c in re.findall(r"layer \d+: T=\d+ P=\d+, (\d+) cycles", text)]
    res = "PASS" if re.search(r"^PASS \(", text, re.M) and "FAIL" not in text else "FAIL"
    return res, cycles, sec


def cmd_sim(a):
    vec = Path(a.vec).resolve()
    lim = json.loads(vec.with_suffix(".json").read_text())
    log = vec.with_suffix(".log")
    res, cycles, sec = run_sim(vec, lim["max_beats"], lim["passes"], a.timeout, log)
    print(f"{vec.name}: {res}, cycles {cycles}, {sec:.0f} s simulation, log {log}")
    with _state_lock(a.layer, a.wmode):          # two sims may finish together
        st = load_state(a.layer, a.wmode)
        k = key_of(a.group, a.m0, a.c0, a.col_splits)
        r = st.setdefault(k, dict(group=a.group, M0=a.m0, C0=a.c0, legal=True))
        m = re.fullmatch(r"seg(\d+)", a.tag)
        if m:                                    # one row segment per run
            si = int(m.group(1))
            runs = r.setdefault("seg_runs", {})
            runs[str(si)] = dict(result=res, cycles=cycles[0] if cycles else None, seconds=round(sec))
            if si == 0:
                r.update(stage2_cycles_seg0=cycles[0] if cycles else "", stage2_seg0=res, sim_seconds=round(sec))
            n = r.get("n_segments")
            if n and all(str(i) in runs for i in range(n)):
                ok = all(runs[str(i)]["result"] == "PASS" for i in range(n))
                r.update(full_cycles=sum(runs[str(i)]["cycles"] for i in range(n)) if ok else "",
                         full_result="PASS" if ok else "FAIL",
                         full_sim_seconds=sum(runs[str(i)]["seconds"] for i in range(n)))
        else:                                    # one vectors file with every segment
            r.update(full_cycles=sum(cycles) if res == "PASS" else "", full_result=res,
                     full_sim_seconds=round(sec))
        save_state(a.layer, a.wmode, st)


class _state_lock:
    """Exclusive lock file next to the state (os.O_EXCL)."""
    def __init__(self, layer, wmode):
        self.p = state_path(layer, wmode).with_suffix(".lock")

    def __enter__(self):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                os.close(os.open(self.p, os.O_CREAT | os.O_EXCL))
                return self
            except FileExistsError:
                time.sleep(0.2)

    def __exit__(self, *exc):
        self.p.unlink()


def image_info():
    m = json.loads((BUILD / "alexnet_reg" / "manifest.json").read_text(encoding="utf-8"))
    img = next(i for i in m["images"] if i["index"] == "00")
    q = json.loads((BUILD / "alexnet_q" / "manifest.json").read_text(encoding="utf-8"))
    cal = q["rows"]["calibration"]
    return dict(row=img["row"], sha256=img["sha256"], parquet=img["parquet"], row_in_file=img["row_in_file"],
                calibration_rows=cal, in_calibration=cal[0] <= img["row"] <= cal[1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("search", "vectors", "sim", "image"):
        p = sub.add_parser(name)
        p.add_argument("--layer", default="conv3")
        p.add_argument("--wmode", choices=("sparse", "dense"), default="sparse")
        p.add_argument("--group", type=int, default=0)
        p.add_argument("--jobs", type=int, default=18)
        p.add_argument("--m0", type=int)
        p.add_argument("--c0", type=int)
        p.add_argument("--segments", type=int, nargs="*")
        p.add_argument("--col-splits", type=int, default=1, help="chunks along the output width (B58)")
        p.add_argument("--vec")
        p.add_argument("--tag", default="seg0")
        p.add_argument("--timeout", type=int, default=5_000_000)
    a = ap.parse_args(argv)
    if a.cmd == "image":
        print(json.dumps(image_info(), indent=1))
        return
    {"search": cmd_search, "vectors": cmd_vectors, "sim": cmd_sim}[a.cmd](a)


if __name__ == "__main__":
    main()
