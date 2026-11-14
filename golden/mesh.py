# mesh.py
# Python reference for rtl/top/mesh_top.v: clusters on the HM-NoC mesh
# (Eyeriss v2 §III, Fig. 8, Table II). Step 5 starts with a 2×1 mesh
# (cluster 0 north, cluster 1 south).
#
# Fig. 8 operating modes -> this project's configuration (B34, from the figure
# on p. 6 as read by the user; the figure is 2×1, 2 routers / 2 PEs per cluster):
#   router mode (per router)  decides which clusters a word reaches
#   routing beat mask (B29)   decides which PEs inside each cluster take it
#   8b high bandwidth     unicast routers  + one PE per packet
#   8d grouped multicast  unicast routers  + several PEs per packet
#   8c high reuse         one source, routed over the mesh to every target
#                         cluster (broadcast) + all PEs
#   8e interleaved mcast  sources of one cluster, each routed over the mesh to
#                         every target cluster + part of the PEs
# The routing beat travels with the data, so every cluster on the path gets the
# same mask (U19). Off-mesh dsts have ready tied to 1 (U5): data leaves there.
#
# Checks before any vector is written:
#   router level  every plane: noc_router.mesh_walk (B11 (a): conflicts, loops,
#                 dead ends) and check_no_comb_loop, on 2×1 and on 8×2
#   cluster level noc_local.deliver per cluster (rules (a)(b) of B29)
#   deadlock      cluster.check_deadlock with global PE ids and psum chains
#                 that may span clusters (U17)
#   psum chain    across clusters only with P = 1 (U15, decided 2026-11-14)
#
# Scenarios (2×1): 8b, 8d + a psum chain across both clusters (P = 1), 8c, 8e.
# write_vectors(): tb/mesh/mesh_conv_tb.v

import math
import random
from pathlib import Path

from conv import conv1d, conv2d, wrap, rand_iact, rand_weight
from glb import bias_words, check_agen, check_psum_tile, IACT, PSUM
from noc_local import frame, deliver
from noc_router import (mesh_walk, check_no_comb_loop, MeshDeadEndError, RouteConflictError,
                        GLB, N, S, PE)
from cluster import check_deadlock, DeadlockError, pe_index, ROWS as PE_ROWS, COLS as PE_COLS
from pe_control import row_segments
from pe_load import encode_packet, iact_row_packets
from pe_mapping import map_pe

N_PE = PE_ROWS * PE_COLS
UNI, HMC, VMC, BCAST = 0, 1, 2, 3
PSUM_LANE = (1 << 20) - 1


class MeshConfigError(ValueError):
    """A configuration the mesh must not get."""


# -----------------------------------------------------------------------------
# Fig. 8 table at router level
# -----------------------------------------------------------------------------
def fig8_planes(pattern, dims):
    """iact router config per plane for one Fig. 8 mode on a rows×cols mesh:
    [(modes {(r, c): mode}, origins [(r, c)], expected clusters)]."""
    rows, cols = dims
    allc = {(r, c) for r in range(rows) for c in range(cols)}
    if pattern in ("8b", "8d"):              # every GLB to its own cluster
        return [({k: UNI for k in allc}, sorted(allc), allc)]
    if pattern == "8c":                      # one source to every cluster
        return [({k: BCAST for k in allc}, [(0, 0)], allc)]
    if pattern == "8e":                      # two sources of cluster 0, two planes
        return [({k: BCAST for k in allc}, [(0, 0)], allc)] * 2
    raise ValueError(pattern)


def check_planes(planes, dims):
    """B11 (a) + dead ends + combinational loops for every plane."""
    for modes, origins, want in planes:
        got = mesh_walk("iact", modes, origins, dims=dims)
        if set(got) != set(want) or any(v != 1 for v in got.values()):
            raise MeshConfigError(f"plane reaches {sorted(got)}, expected {sorted(want)}")
        check_no_comb_loop("iact", modes, dims=dims)


def psum_chain_modes(rows, cols):
    """Psum routers for chains down whole columns (P = 1, U15): the top cluster
    reads its GLB (bias), the bottom cluster writes its GLB, the others pass on.
    Mode = {out_sel, in_sel}."""
    m = {}
    for r in range(rows):
        for c in range(cols):
            in_sel = 0 if r == 0 else 1
            out_sel = 1 if r < rows - 1 else 0
            m[(r, c)] = out_sel << 1 | in_sel
    return m


def check_psum_chain(modes, dims):
    rows, cols = dims
    origins = [(0, c, GLB) for c in range(cols)] + [(r, c, PE) for r in range(rows) for c in range(cols)]
    got = mesh_walk("psum", modes, origins, dims=dims)
    if set(got) != {(r, c) for r in range(rows) for c in range(cols)} or any(v != 1 for v in got.values()):
        raise MeshConfigError(f"psum chain reaches bottom PEs {got}")
    check_no_comb_loop("psum", modes, dims=dims)


# -----------------------------------------------------------------------------
# PE-level pieces (same mapping helpers as cluster.py)
# -----------------------------------------------------------------------------
def pe_work(xr, Wr, M, C0, S, iact_dense, wght_dense, signed, label):
    """One PE's row: iact packets per window, weight packet beats, psums."""
    E = len(xr[0]) - S + 1
    m = map_pe(xr, Wr, M, C0, S, 1, signed, iact_dense, wght_dense, layer=label)
    img = m.windows[0][0]
    segs = row_segments(xr, 1)
    segs += [[0] * C0] * max(0, E - 1 + S - len(segs))
    pkts = iact_row_packets(segs[:E - 1 + S], S, iact_dense)
    w = encode_packet("weight", img["w_addr"] or [0] * img["w_n_cols"], img["w_data"], img["w_fill"], wght_dense)
    return pkts, w, m.ref


def out_words(vals_per_m, M, E):
    """Psum words a column sends: per position e, {v[2k+1], v[2k]}."""
    col = []
    for e in range(E):
        v = [vals_per_m[m][e] for m in range(M)] + [0] * (M % 2)
        col += [(v[2 * k] & PSUM_LANE) | ((v[2 * k + 1] & PSUM_LANE) << 20) for k in range(len(v) // 2)]
    return col


def new_cluster(M, R_used, C0, S, iact_dense, wght_dense, signed, E):
    return dict(P=1, bias_en=0, do_bias=0, psum_rd=0, psum_wr=0, words=-(-M // 2) * E, R=R_used, M=M,
                sgn=int(signed), isp=int(not iact_dense), wsp=int(not wght_dense),
                idcw=C0 if iact_dense else 0, wdcw=-(-M // 2) if wght_dense else 0,
                c0u=C0, c0s=C0 * S, nseg=S, imode=[UNI] * 3, wmode=[0] * 3, pmode=[0] * 4,
                listen=[0] * N_PE, chain=[R_used] * PE_COLS, bias=[[] for _ in range(4)],
                out=[[] for _ in range(4)])


def finish(name, clusters, passes, iact_plan, weight_plan, columns, E, dims):
    """Checks shared by every scenario, then the vector record.
    passes[q] = per cluster (3 weight streams, 3 iact streams).
    iact_plan[q] = per plane: (modes, origins, want) and for each origin
    cluster the order list; weight_plan: per cluster the PE packets."""
    for planes, _ in iact_plan:
        check_planes(planes, dims)
    for q, (planes, orders) in enumerate(iact_plan):
        try:                                  # orders: one send list per router
            check_deadlock(orders, None, E, columns=columns)
        except DeadlockError as err:
            raise MeshConfigError(f"{name} pass {q}: {err}") from None
    for c in clusters:
        check_agen(PSUM["depth"], 0, c["words"], 0, 1)
        check_psum_tile([c["words"] * 2] * 4)
        for s in passes[0][clusters.index(c)][1]:
            check_agen(IACT["depth"], 0, len(s), 0, 1)
    return dict(name=name, clusters=clusters, passes=passes)


def check_local(arriving, listen, want):
    """rules (a)(b): what the PEs of one cluster get from the streams that
    reach its iact routers."""
    got = deliver(arriving, listen, N_PE)
    for p in range(N_PE):
        assert got[p] == want.get(p, []), f"PE {p}"


# -----------------------------------------------------------------------------
# Scenarios on 2×1
# -----------------------------------------------------------------------------
DIMS = (2, 1)


def scen_8b(rng):
    """8b: unicast routers, one PE per packet. Each cluster its own layer, R = 1:
    PE(0, j) takes ifmap row j, filter row 0, output row j. P = 2, no bias
    (the banks write zeros, B26)."""
    C, C0, M, H, Wd, S = 4, 2, 8, 4, 6, 3
    E = Wd - S + 1
    clusters, passes = [], [[None, None] for _ in range(C // C0)]
    planes = fig8_planes("8b", DIMS)
    iact_plan = [(planes, []) for _ in range(C // C0)]
    for k in range(2):
        x = rand_iact(rng, (C, H, Wd), 0.4, False)
        W = rand_weight(rng, (M, C, 1, S), 0.4)
        cl = new_cluster(M, 1, C0, S, False, False, False, E)
        cl.update(P=C // C0, bias_en=0, do_bias=1, psum_rd=1, psum_wr=1, chain=[1] * PE_COLS)
        cl["listen"] = [(j % 3 if p < PE_COLS else 0) for p, j in ((p, p % PE_COLS) for p in range(N_PE))]
        for q in range(C // C0):
            cs = range(q * C0, (q + 1) * C0)
            i_streams, w_pkts, orders, want = [[] for _ in range(3)], [], [[] for _ in range(3)], {}
            for j in range(PE_COLS):
                pkts, w, _ = pe_work([x[c][j] for c in cs], [[W[m][c][0] for c in cs] for m in range(M)],
                                     M, C0, S, False, False, False, f"8b c{k} q{q} PE(0,{j})")
                want[pe_index(0, j)] = [b for pk in pkts for b in pk]
                w_pkts.append(w)
                for e in range(E):
                    i_streams[j % 3] += frame(1 << pe_index(0, j), pkts[e])
                    orders[j % 3].append(([k * N_PE + pe_index(0, j)], e, len(pkts[e])))
            # the order interleaves rows by window inside each router
            for r in range(3):
                i_streams[r], orders[r] = _interleave(i_streams[r], orders[r])
            check_local(i_streams, cl["listen"], want)
            w_streams = [sum((frame(1 << j, w_pkts[j]) for j in range(PE_COLS)), []), [], []]
            passes[q][k] = (w_streams, i_streams)
            iact_plan[q][1].extend(orders)
        ref = conv2d(x, W, 1, layer=f"8b c{k}")
        cl["out"] = [out_words([ref[m][j] for m in range(M)], M, E) for j in range(PE_COLS)]
        clusters.append(cl)
    columns = [[k * N_PE + pe_index(0, j)] for k in range(2) for j in range(PE_COLS)]
    return finish("8b", clusters, passes, iact_plan, None, columns, E, DIMS)


def _interleave(stream, order):
    """Re-sort framed packets of one router by window (stable by row)."""
    pk, k = [], 0
    for pes, e, n in order:
        pk.append((e, len(pk), stream[k:k + 1 + n], (pes, e, n)))
        k += 1 + n
    pk.sort(key=lambda t: (t[0], t[1]))
    return [b for t in pk for b in t[2]], [t[3] for t in pk]


def scen_8d_chain(rng):
    """8d + psum chain across both clusters (P = 1, U15): R = 6 filter rows,
    PE(k, i, j) takes filter row 3k + i and ifmap row 3k + i + j; column j of
    cluster 0 continues in column j of cluster 1 (cluster 0 reads the bias,
    cluster 1 writes the outputs off-chip). Each cluster's GLB holds the ifmap
    rows its PEs need, unicast routers, several PEs per packet."""
    C, C0, M, R, S = 2, 2, 8, 6, 3
    H, Wd = R + PE_COLS - 1, 6
    E = Wd - S + 1
    x = rand_iact(rng, (C, H, Wd), 0.4, True)
    W = rand_weight(rng, (M, C, R, S), 0.4)
    bias = [rng.randint(-30000, 30000) for _ in range(M)]
    planes = fig8_planes("8d", DIMS)
    pm = psum_chain_modes(*DIMS)
    check_psum_chain(pm, DIMS)
    clusters, passes, orders_all = [], [[None, None]], []
    for k in range(2):
        cl = new_cluster(M, 3, C0, S, False, False, True, E)
        cl["pmode"] = [pm[(k, 0)]] * 4
        cl["listen"] = [((i + j) % 3) for i in range(PE_ROWS) for j in range(PE_COLS)]
        if k == 0:
            cl.update(bias_en=1, do_bias=1, psum_rd=1)
            cl["bias"] = [bias_words(bias, M, E)] * 4
        rows = {}
        w_streams = []
        for i in range(PE_ROWS):
            Wi = [[W[m][c][3 * k + i] for c in range(C)] for m in range(M)]
            for j in range(PE_COLS):
                h = 3 * k + i + j
                pkts, w, _ = pe_work([x[c][h] for c in range(C)], Wi, M, C0, S, False, False, True,
                                     f"8d c{k} PE({i},{j})")
                rows.setdefault(h, (pkts, []))[1].append(pe_index(i, j))
            w_streams.append(frame(0b1111, w))
        i_streams, orders = [[] for _ in range(3)], [[] for _ in range(3)]
        for e in range(E):
            for h in sorted(rows):
                pkts, pes = rows[h]
                i_streams[h % 3] += frame(sum(1 << p for p in pes), pkts[e])
                orders[h % 3].append(([k * N_PE + p for p in pes], e, len(pkts[e])))
        check_local(i_streams, cl["listen"],
                    {p: [b for pk in rows[h][0] for b in pk] for h in rows for p in rows[h][1]})
        passes[0][k] = (w_streams, i_streams)
        orders_all += orders
        clusters.append(cl)
    ref = conv2d(x, W, 1, bias=bias, layer="8d chain")
    clusters[1]["out"] = [out_words([ref[m][j] for m in range(M)], M, E) for j in range(PE_COLS)]
    columns = [[pe_index(i, j) for i in range(PE_ROWS)] + [N_PE + pe_index(i, j) for i in range(PE_ROWS)]
               for j in range(PE_COLS)]
    return finish("8d+chain", clusters, passes, [(planes, orders_all)], None, columns, E, DIMS)


def scen_8c(rng):
    """8c: one iact source (cluster 0, bank 0) broadcast to every PE of both
    clusters. A synthetic layer so that all 24 PEs use the same ifmap row:
    PE(k, i, j) has its own weights W[k][j][i], column (k, j) outputs
    bias + sum_i conv1d(x, W[k][j][i]) for its 8 output channels."""
    C0, M, S, Wd = 2, 8, 3, 6
    E = Wd - S + 1
    x = rand_iact(rng, (C0, Wd), 0.3, True)
    planes = fig8_planes("8c", DIMS)
    pkts, _, _ = pe_work(x, [[[1] * S] * C0] * M, M, C0, S, False, False, True, "8c iact")
    stream = []
    order = []
    for e in range(E):
        stream += frame((1 << N_PE) - 1, pkts[e])
        order.append((list(range(2 * N_PE)), e, len(pkts[e])))
    clusters = []
    passes = [[None, None]]
    for k in range(2):
        cl = new_cluster(M, 3, C0, S, False, False, True, E)
        cl.update(bias_en=1, do_bias=1, psum_rd=1, imode=[BCAST, UNI, UNI], listen=[0] * N_PE)
        w_streams = [[] for _ in range(3)]
        outs = []
        for j in range(PE_COLS):
            b = [rng.randint(-20000, 20000) for _ in range(M)]
            acc = [[b[m]] * E for m in range(M)]
            for i in range(PE_ROWS):
                Wij = rand_weight(rng, (M, C0, S), 0.4)
                _, w, ref = pe_work(x, Wij, M, C0, S, False, False, True, f"8c c{k} PE({i},{j})")
                acc = [[wrap(acc[m][e] + ref[m][e]) for e in range(E)] for m in range(M)]
                w_streams[i] += frame(1 << j, w)
            cl["bias"][j] = bias_words(b, M, E)
            outs.append(out_words(acc, M, E))
        cl["out"] = outs
        want = {p: [bb for pk in pkts for bb in pk] for p in range(N_PE)}
        check_local([stream, [], []], cl["listen"], want)
        passes[0][k] = (w_streams, [stream if k == 0 else [], [], []])
        clusters.append(cl)
    columns = [[k * N_PE + pe_index(i, j) for i in range(PE_ROWS)] for k in range(2) for j in range(PE_COLS)]
    return finish("8c", clusters, passes, [(planes, [order])], None, columns, E, DIMS)


def scen_8e(rng):
    """8e: two iact sources of cluster 0 (banks 0 and 1), each broadcast over
    the mesh to part of the PEs of both clusters: ifmap row i goes to PE row i
    (mask 0x00F / 0x0F0), R = 2, chain length 2. Column (k, j) computes its own
    8 output channels of a 2-row CONV (one output row)."""
    C0, M, R, S, Wd = 2, 8, 2, 3, 6
    E = Wd - S + 1
    x = rand_iact(rng, (C0, R, Wd), 0.3, False)
    planes = fig8_planes("8e", DIMS)
    pk = [pe_work([x[c][i] for c in range(C0)], [[[1] * S] * C0] * M, M, C0, S, False, False, False,
                  f"8e row {i}")[0] for i in range(R)]
    streams = [[], [], []]
    orders = [[], []]
    for i in range(R):
        mask = 0xF << (PE_COLS * i)
        for e in range(E):
            streams[i] += frame(mask, pk[i][e])
            orders[i].append(([k * N_PE + pe_index(i, j) for k in range(2) for j in range(PE_COLS)], e, len(pk[i][e])))
    clusters, passes = [], [[None, None]]
    for k in range(2):
        cl = new_cluster(M, R, C0, S, False, False, False, E)
        cl.update(bias_en=1, do_bias=1, psum_rd=1, imode=[BCAST, BCAST, UNI], chain=[R] * PE_COLS)
        cl["listen"] = [(p // PE_COLS if p // PE_COLS < R else 0) for p in range(N_PE)]
        w_streams = [[] for _ in range(3)]
        outs = []
        for j in range(PE_COLS):
            Wg = rand_weight(rng, (M, C0, R, S), 0.4)
            b = [rng.randint(-20000, 20000) for _ in range(M)]
            for i in range(R):
                _, w, _ = pe_work([x[c][i] for c in range(C0)], [[Wg[m][c][i] for c in range(C0)] for m in range(M)],
                                  M, C0, S, False, False, False, f"8e c{k} PE({i},{j})")
                w_streams[i] += frame(1 << j, w)
            ref = conv2d(x, Wg, 1, bias=b, layer=f"8e c{k} col {j}")
            cl["bias"][j] = bias_words(b, M, E)
            outs.append(out_words([ref[m][0] for m in range(M)], M, E))
        cl["out"] = outs
        want = {pe_index(i, j): [bb for p_ in pk[i] for bb in p_] for i in range(R) for j in range(PE_COLS)}
        check_local([streams[0], streams[1], []], cl["listen"], want)
        passes[0][k] = (w_streams, streams if k == 0 else [[], [], []])
        clusters.append(cl)
    columns = [[k * N_PE + pe_index(i, j) for i in range(R)] for k in range(2) for j in range(PE_COLS)]
    return finish("8e", clusters, passes, [(planes, orders)], None, columns, E, DIMS)


# -----------------------------------------------------------------------------
# tb/mesh/mesh_conv_tb.v vectors (hex):
#   L <n clusters> <P>
#   per cluster:  K <bias_en> <do_bias> <psum_rd> <psum_wr> <psum words> <used PE rows> <M>
#                   <iact_signed> <i_sparse> <w_sparse> <i_dcw> <w_dcw> <c0u> <c0s> <n_seg>
#                   <iact mode × 3> <weight mode × 3> <psum mode × 4> <listen × 12> <chain × 4>
#   per cluster:  4 lines bias stream per psum bank          <n> <words>
#   per pass:     Q, then per cluster 3 weight + 3 iact streams
#   per cluster:  4 lines expected off-chip output per psum bank
#   E
# -----------------------------------------------------------------------------
def write_vectors(scens, path, tweak=None):
    with Path(path).open("w") as f:
        for sc in scens:
            if tweak:
                tweak(sc)
            cls = sc["clusters"]
            f.write(f"L {len(cls):x} {len(sc['passes']):x}\n")
            for c in cls:
                f.write("K " + " ".join(f"{c[k]:x}" for k in (
                    "bias_en", "do_bias", "psum_rd", "psum_wr", "words", "R", "M", "sgn", "isp", "wsp",
                    "idcw", "wdcw", "c0u", "c0s", "nseg"))
                    + " " + " ".join(f"{v:x}" for v in c["imode"] + c["wmode"] + c["pmode"] + c["listen"] + c["chain"])
                    + "\n")
            for c in cls:
                for s in c["bias"]:
                    f.write(f"{len(s):x} " + " ".join(f"{w:x}" for w in s) + "\n")
            for per_cluster in sc["passes"]:
                f.write("Q\n")
                for w_streams, i_streams in per_cluster:
                    for s in list(w_streams) + list(i_streams):
                        f.write(f"{len(s):x} " + " ".join(f"{w:x}" for w in s) + "\n")
            for c in cls:
                for s in c["out"]:
                    f.write(f"{len(s):x} " + " ".join(f"{w:x}" for w in s) + "\n")
        f.write("E\n")
    return Path(path)


def scenarios(seed=0):
    rng = random.Random(seed)
    return [scen_8b(rng), scen_8d_chain(rng), scen_8c(rng), scen_8e(rng)]


if __name__ == "__main__":
    # 1. Fig. 8 table at router level, 2×1 and 8×2
    n = 0
    for dims in ((2, 1), (8, 2)):
        for pat in ("8b", "8c", "8d", "8e"):
            check_planes(fig8_planes(pat, dims), dims)
            n += 1
        check_psum_chain(psum_chain_modes(*dims), dims)
        n += 1
    print(f"Fig. 8 modes + psum chains, 2×1 and 8×2 (B11 (a), dead ends, comb loops): PASS ({n}/{n})")

    # 2. the checks reject bad configs
    bad = 0
    for dims in ((2, 1), (8, 2)):
        modes = {k: BCAST for k in [(r, c) for r in range(dims[0]) for c in range(dims[1])]}
        modes[(1, 0)] = UNI                                     # one router not set for 8c
        for planes in ([(modes, [(0, 0)], set(modes))], [({k: BCAST for k in modes}, [(0, 0), (1, 0)], set(modes))]):
            try:
                check_planes(planes, dims)
            except (MeshDeadEndError, RouteConflictError, MeshConfigError):
                bad += 1
        pm = psum_chain_modes(*dims)
        pm[(dims[0] - 1, 0)] = 0b00                             # last cluster: bottom PE from GLB
        try:
            check_psum_chain(pm, dims)
        except (MeshDeadEndError, MeshConfigError):
            bad += 1
    assert bad == 6, bad
    print(f"bad router configs rejected: PASS ({bad}/{bad})")

    # 3. scenarios: every PE's stream, deadlock, references
    sc = scenarios()
    for s in sc:
        n_out = sum(len(o) for c in s["clusters"] for o in c["out"])
        print(f"{s['name']}: {len(s['passes'])} pass(es), {n_out} output words: checks PASS")
    try:
        check_psum_tile([769])
        raise SystemExit("FAIL")
    except Exception:
        pass

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    print("wrote", write_vectors(sc, out / "mesh_2x1_vectors.hex"))

    # mutation stimulus: mesh_conv_tb must FAIL on each
    def bad_mode(s):                    # 8c: cluster 1's plane-0 router left in unicast
        if s["name"] == "8c":
            s["clusters"][1]["imode"][0] = UNI

    def bad_mask(s):                    # 8e: row-0 data sent to PE row 2 (also listens to router 0)
        if s["name"] == "8e":
            w = s["passes"][0][0][1][0]
            k = 0
            while k < len(w):
                n_b = w[k] >> 12
                w[k] = (w[k] & ~0xFFF) | 0xF00
                k += 1 + n_b
    print("wrote", write_vectors(scenarios(), out / "mesh_2x1_bad_mode_vectors.hex", bad_mode))
    print("wrote", write_vectors(scenarios(), out / "mesh_2x1_bad_mask_vectors.hex", bad_mask))
