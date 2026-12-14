# cluster.py
# Python reference for rtl/cluster/cluster_top.v: one Eyeriss v2 cluster
# (GLB cluster + router cluster + 3×4 PEs, Table II) running one CONV layer.
#
# Mapping (given, no search; Step 4 decision 7, Eyeriss v1 RS mapping):
#   PE(i, j), i = PE row 0..R-1 (0 = bottom), j = column 0..3
#     filter row i, ifmap row h = i + U·j, output row j (vertical stride U,
#     B41, the rule of mesh.py; horizontal stride inside the PE, map_pe)
#   column j accumulates its R PEs bottom to top (§III-C-3), psum chain length
#   L = R (decision 4); PE rows >= R are idle.
#   Input channels in passes of C0: pass q uses channels q*C0 .. q*C0+C0-1;
#   P = C / C0 passes per tile, one tile = the whole layer here.
# Data paths (decisions 1-6):
#   iact   off-chip -> iact bank r -> iact router r (unicast) -> noc_local
#          ifmap row h is held by bank / router h % 3; PE(i, j) listens to
#          router (i + U·j) % 3; every packet is framed with a routing beat whose
#          mask = the PEs with i + U·j = h. Rows no PE uses (U > R, e.g. rows
#          3, 7, 11 for U = 4, R = 3) are not sent (user decision 2026-12-14).
#          Router r sends window by window: for f: for h of r (ascending):
#          the packet of window f of row h. (A whole row before the next one
#          would deadlock: PEs of different rows share a psum column.)
#   weight off-chip -> weight router i -> noc_local of PE row i, mask 1111
#   psum   bias (off-chip) -> psum bank j (write run 0); pass q: bank j ->
#          psum router j -> PE(0, j) ... PE(R-1, j) -> psum router j -> bank j
#          (write run q+1), the last pass -> off-chip (B25-B27).
# Expected output = conv.conv2d(x, W, U, bias): column j sends output row j,
# per position f ceil(M/2) entries {out[2k+1], out[2k]}.
#
# Deadlock check (U17): check_deadlock() plays a send order beat by beat with
# the rules of noc_local / pe_load / pe_top / the column chain:
#   a router offers the next beat of its head packet; it leaves when every PE
#     of the mask has a free input FIFO entry (noc_local, all at once);
#   a PE buffers up to PE_BUF beats it cannot write yet: the 2-entry input FIFO
#     plus the beat register of pe_load (the header waits there for room);
#   a PE writes the packet of window f once it has computed window f-1 (the
#     sliding-window buffer holds one window; the oldest segment is dropped when the
#     computation ends); window 0 is the reset packet, always written;
#   a PE computes window f once it has written that packet and its column has
#     sent window f-1 out;
#   a column sends window f out once all its PEs have computed it.
# GLB, weights and the off-chip side are assumed never to block. The order
# build() uses must pass; an order flagged here must also hang in the RTL.

import math
import random
from pathlib import Path

from conv import conv1d, conv2d, wrap, rand_iact, rand_weight
from glb import bias_entries, check_psum_tile, check_agen, IACT, PSUM
from noc_local import frame, deliver
from pe_control import row_segments
from pe_load import encode_packet, iact_row_packets
from pe_mapping import map_pe

ROWS, COLS, N_IACT_ROUTERS = 3, 4, 3
# a send order that blocks (R = 3, F = 4), found by a random search: router 1
# sends all of row 4 before row 1 (each router still sends whole rows)
DEADLOCK_ORDER = {
    0: [(0, 0), (0, 1), (0, 2), (0, 3), (3, 0), (3, 1), (3, 2), (3, 3)],
    1: [(4, 0), (4, 1), (4, 2), (4, 3), (1, 0), (1, 1), (1, 2), (1, 3)],
    2: [(2, 0), (5, 0), (2, 1), (2, 2), (2, 3), (5, 1), (5, 2), (5, 3)],
}
PSUM_LANE = (1 << 20) - 1


def pe_index(i, j):
    return i * COLS + j


class DeadlockError(AssertionError):
    """The send order can block for ever."""


PE_BUF = 3                                # pe_load: 2-entry FIFO + beat register


def check_deadlock(order, R, F, buf=PE_BUF, columns=None):
    """order[r]: list of (PE indices, window e, packet beats) router r sends.
    columns: the psum chains as lists of PE indices (default: the R used rows
    of each column of one cluster); a chain may span clusters (mesh.py)."""
    if columns is None:
        columns = [[pe_index(i, j) for i in range(R)] for j in range(COLS)]
    col_of = {p: k for k, col in enumerate(columns) for p in col}
    used = [p for col in columns for p in col]
    occ = {p: 0 for p in used}            # beats buffered, not yet written
    pend = {p: [] for p in used}          # [window, beats received, beats total]
    got = {p: -1 for p in used}           # last window packet written
    ran = {p: -1 for p in used}           # last window computed
    out = [-1] * len(columns)             # last window the column sent out
    pos = [[0, 0] for _ in order]         # (packet, beat) per router
    while True:
        moved = False
        for r, seq in enumerate(order):
            k, beat = pos[r]
            if k < len(seq):
                pes, f, n = seq[k]
                if all(occ[p] < buf for p in pes):
                    for p in pes:
                        if beat == 0:
                            pend[p].append([f, 0, n])
                        pend[p][-1][1] += 1
                        occ[p] += 1
                    pos[r] = [k + 1, 0] if beat + 1 == n else [k, beat + 1]
                    moved = True
        for p in used:
            # write buffered beats of the oldest pending packet once there is room
            if pend[p]:
                f, have, n = pend[p][0]
                assert f == got[p] + 1, f"PE {p} gets window {f} after {got[p]}"
                if (f == 0 or ran[p] >= f - 1) and occ[p] > 0:
                    occ[p] -= have
                    if have == n:
                        got[p] = f
                        pend[p].pop(0)
                    else:
                        pend[p][0] = [f, 0, n - have]
                    moved = True
            f = ran[p] + 1
            if f < F and got[p] >= f and out[col_of[p]] >= f - 1:
                ran[p] = f
                moved = True
        for j, col in enumerate(columns):
            f = out[j] + 1
            if f < F and all(ran[p] >= f for p in col):
                out[j] = f
                moved = True
        if all(o == F - 1 for o in out) and all(pp[0] == len(s) for pp, s in zip(pos, order)):
            return
        if not moved:
            heads = {r: seq[pp[0]][:2] for r, (seq, pp) in enumerate(zip(order, pos)) if pp[0] < len(seq)}
            raise DeadlockError(f"blocked: router heads {heads}, computed {ran}, out {out}")


def layer(rng, C, M, H, Wd, R, S, C0, iact_dense, wght_dense, iact_signed, sparsity, bias=True, U=1):
    E = (H - R) // U + 1
    assert E == COLS and R <= ROWS and C % C0 == 0
    x = rand_iact(rng, (C, H, Wd), sparsity, iact_signed)
    W = rand_weight(rng, (M, C, R, S), sparsity)
    b = [rng.randint(-40000, 40000) for _ in range(M)] if bias else None
    L = dict(C=C, M=M, H=H, Wd=Wd, R=R, S=S, C0=C0, P=C // C0, x=x, W=W, bias=b,
             iact_dense=iact_dense, wght_dense=wght_dense, iact_signed=iact_signed)
    if U != 1:
        L["U"] = U
    return L


def build(L, order="window", expect_deadlock=False):
    """Everything the TB needs for one layer; checks the mapping on the way.
    order: "window" (window by window, the default), "row" (a whole ifmap row
    before the next one), or {router: [(row h, window e), ...]} for every pass.
    The order must pass check_deadlock unless expect_deadlock (then it must fail)."""
    C, M, R, S, C0, P = L["C"], L["M"], L["R"], L["S"], L["C0"], L["P"]
    x, W = L["x"], L["W"]
    U = L.get("U", 1)
    F = (L["Wd"] - S) // U + 1
    n_segment = math.ceil(S / U)
    listen = [((i + U * j) % N_IACT_ROUTERS if i < R else 0) for i in range(ROWS) for j in range(COLS)]
    passes = []
    psum = [[[0] * F for _ in range(M)] for _ in range(COLS)]       # per column: running psums
    if L["bias"]:
        psum = [[[L["bias"][m]] * F for m in range(M)] for _ in range(COLS)]
    img0 = None
    for q in range(P):
        cs = range(q * C0, (q + 1) * C0)
        rows_pkts, w_beats = {}, {}
        n_ops = {}                                          # MAC ops of each used PE (stages 1-5 op stream)
        for i in range(R):
            Wi = [[W[m][c][i] for c in cs] for m in range(M)]
            for j in range(COLS):
                h = i + U * j
                xr = [x[c][h] for c in cs]
                m_ = map_pe(xr, Wi, M, C0, S, U, L["iact_signed"], L["iact_dense"], L["wght_dense"],
                            layer=f"pass{q} PE({i},{j})")
                img0 = m_.windows[0][0]
                n_ops[pe_index(i, j)] = sum(len(ops) for _, ops in m_.windows)
                for m in range(M):                                  # the column chain
                    for f in range(F):
                        psum[j][m][f] = wrap(psum[j][m][f] + m_.ref[m][f])
                if h not in rows_pkts:
                    segment_list = row_segments(xr, U)
                    segment_list += [[0] * (C0 * U)] * max(0, F - 1 + n_segment - len(segment_list))
                    rows_pkts[h] = iact_row_packets(segment_list[:F - 1 + n_segment], n_segment, L["iact_dense"])
                if i not in w_beats:
                    w_beats[i] = encode_packet("weight", img0["w_addr"] or [0] * img0["w_n_segment"],
                                               img0["w_data"], img0["w_n_entry"], L["wght_dense"], m0=img0["m0"])
        # iact streams: window by window, rows of a router ascending
        i_streams = [[] for _ in range(N_IACT_ROUTERS)]
        i_order = [[] for _ in range(N_IACT_ROUTERS)]
        if isinstance(order, dict):
            sends = [(f, h) for r in sorted(order) for h, f in order[r]]
        elif order == "row":
            sends = [(f, h) for h in sorted(rows_pkts) for f in range(F)]
        else:
            sends = [(f, h) for f in range(F) for h in sorted(rows_pkts)]
        for f, h in sends:
            pes = [pe_index(i, (h - i) // U) for i in range(R) if (h - i) % U == 0 and 0 <= (h - i) // U < COLS]
            i_streams[h % N_IACT_ROUTERS] += frame(sum(1 << p for p in pes), rows_pkts[h][f])
            i_order[h % N_IACT_ROUTERS].append((pes, f, len(rows_pkts[h][f])))
        try:
            check_deadlock(i_order, R, F)
            assert not expect_deadlock, "expected a deadlock"
        except DeadlockError:
            if not expect_deadlock:
                raise
        w_streams = [frame(0b1111, w_beats[i]) if i < R else [] for i in range(ROWS)]
        # rule (a) / (b): every PE gets exactly its row's packets, from its router
        got = deliver(i_streams, listen, ROWS * COLS)
        for i in range(ROWS):
            for j in range(COLS):
                want = [b for f in range(F) for b in rows_pkts[i + U * j][f]] if i < R else []
                assert got[pe_index(i, j)] == want, (q, i, j)
        for i in range(ROWS):
            assert deliver([w_streams[i]], [0] * COLS, COLS) == [w_beats.get(i, [])] * COLS
        for s in i_streams:
            check_agen(IACT["depth"], 0, len(s), 0, 1)
        passes.append(dict(i_streams=i_streams, w_streams=w_streams, i_order=i_order, n_ops=n_ops))

    ref = conv2d(x, W, U, bias=L["bias"], layer="cluster")
    for j in range(COLS):                                           # chain == conv2d
        assert psum[j] == [ref[m][j] for m in range(M)], j
    entries = -(-M // 2) * F
    check_psum_tile([entries * 2] * COLS)
    check_agen(PSUM["depth"], 0, entries, 0, 1)
    out = []
    for j in range(COLS):
        col = []
        for f in range(F):
            v = [ref[m][j][f] for m in range(M)] + [0] * (M % 2)
            col += [(v[2 * k] & PSUM_LANE) | ((v[2 * k + 1] & PSUM_LANE) << 20) for k in range(len(v) // 2)]
        out.append(col)
    bias = [bias_entries(L["bias"], M, F) if L["bias"] else [] for _ in range(COLS)]
    cfg = dict(P=P, bias_en=int(bool(L["bias"])), R=R, F=F, M=M, iact_signed=int(L["iact_signed"]),
               i_sparse=int(not L["iact_dense"]), w_sparse=int(not L["wght_dense"]),
               i_dcw=C0 * U if L["iact_dense"] else 0, w_dcw=-(-M // 2) if L["wght_dense"] else 0,
               c0u=C0 * U, c0s=C0 * S, n_segment=n_segment, entries=entries, listen=listen, chain=[R] * COLS)
    return dict(cfg=cfg, bias=bias, passes=passes, out=out)


# -----------------------------------------------------------------------------
# tb/cluster/cluster_conv_tb.v vectors (hex):
#   L <P> <bias_en> <R> <F> <M> <iact_signed> <i_sparse> <w_sparse> <i_dcw> <w_dcw>
#     <c0u> <c0s> <n_segment> <psum entries per bank> <listen × 12> <chain length × 4>
#   4 lines   bias stream per psum bank:  <n> <entries>
#   per pass:  Q, then 3 lines weight stream per weight router, 3 lines iact
#              stream per iact bank (routing beats included): <n> <beats>
#   4 lines   expected off-chip output per psum bank: <n> <entries>
#   E
# -----------------------------------------------------------------------------
def _mutate(v, kind):
    """Stimulus mutations; cluster_conv_tb must FAIL on each.
    mask : the first packet of iact router 0 goes to another PE listening to
           router 0 (PE(0,3) instead of PE(0,0)), so no simulation check sees it
    count: the first routing beat of iact router 0 says one beat too many"""
    s = v["passes"][0]["i_streams"][0]
    if kind == "mask":
        assert s[0] & 0xFFF == 1 << pe_index(0, 0)
        s[0] = (s[0] & ~0xFFF) | 1 << pe_index(0, 3)
    elif kind == "count":
        s[0] += 1 << 12


def write_vectors(layers, path, chain_override=None, mutate=None, order="window", expect_deadlock=False):
    with Path(path).open("w") as f:
        for L in layers:
            v = build(L, order, expect_deadlock)
            if mutate:
                _mutate(v, mutate)
            c = v["cfg"]
            chain = chain_override or c["chain"]
            f.write("L " + " ".join(f"{c[k]:x}" for k in (
                "P", "bias_en", "R", "F", "M", "iact_signed", "i_sparse", "w_sparse", "i_dcw", "w_dcw",
                "c0u", "c0s", "n_segment", "entries"))
                + " " + " ".join(f"{s:x}" for s in c["listen"]) + " " + " ".join(f"{s:x}" for s in chain) + "\n")
            for s in v["bias"]:
                f.write(f"{len(s):x} " + " ".join(f"{w:x}" for w in s) + "\n")
            for p in v["passes"]:
                f.write("Q\n")
                for s in p["w_streams"] + p["i_streams"]:
                    f.write(f"{len(s):x} " + " ".join(f"{w:x}" for w in s) + "\n")
            for s in v["out"]:
                f.write(f"{len(s):x} " + " ".join(f"{w:x}" for w in s) + "\n")
        f.write("E\n")
    return Path(path)


def step4_layers(seed=0):
    rng = random.Random(seed)
    # 7B: C=4, C0=2 (P=2), M=8, H=W=6, R=S=3, bias; dense once, sparse once
    dense = layer(rng, 4, 8, 6, 6, 3, 3, 2, True, True, False, 0.3)
    sparse = layer(rng, 4, 8, 6, 6, 3, 3, 2, False, False, True, 0.5)
    # R = 2: chain length 2, PE row 2 idle
    r2 = layer(rng, 4, 8, 5, 6, 2, 3, 2, False, False, True, 0.4)
    return dense, sparse, r2


if __name__ == "__main__":
    dense, sparse, r2 = step4_layers()
    for name, L in (("dense", dense), ("sparse", sparse), ("R=2", r2)):
        v = build(L)
        n_i = [sum(len(s) for s in p["i_streams"]) for p in v["passes"]]
        print(f"{name}: P={L['P']} R={L['R']} M={L['M']}, iact beats per pass {n_i}, "
              f"{sum(len(o) for o in v['out'])} output entries: chain == conv2d, rules (a)(b): PASS")
    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    print("wrote", write_vectors([dense, sparse], out / "cluster_conv_vectors.hex"))
    print("wrote", write_vectors([r2], out / "cluster_conv_r2_vectors.hex"))
    # deadlock check. Whole rows in ascending order do not block with this
    # mapping (every column's 3 rows sit on 3 different routers, and a PE can
    # buffer a small packet); whole rows with row 4 before row 1 on router 1 do.
    for L in (dense, sparse, r2):
        build(L, order="row")                                   # passes the check
    n = 0
    for L in (dense, sparse):
        build(L, order=DEADLOCK_ORDER, expect_deadlock=True)
        n += 1
    print(f"deadlock check: window and row order pass, a blocking order is flagged: PASS ({n}/{n})")

    # mutation stimulus: cluster_conv_tb must FAIL on each of these
    print("wrote", write_vectors([r2], out / "cluster_conv_r2_bad_chain_vectors.hex", chain_override=[3] * 4))
    print("wrote", write_vectors([dense], out / "cluster_conv_bad_mask_vectors.hex", mutate="mask"))
    print("wrote", write_vectors([dense], out / "cluster_conv_bad_count_vectors.hex", mutate="count"))
    # the RTL must agree with the check: row order runs, the blocking order hangs
    print("wrote", write_vectors([dense], out / "cluster_conv_row_order_vectors.hex", order="row"))
    print("wrote", write_vectors([dense], out / "cluster_conv_deadlock_vectors.hex", order=DEADLOCK_ORDER,
                                 expect_deadlock=True))
