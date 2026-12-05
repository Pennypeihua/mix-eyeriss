# mesh.py
# Python reference for rtl/top/mesh_top.v: clusters on the HM-NoC mesh
# (Eyeriss v2 §III, Fig. 8, Table II). Step 5 starts with a 2×1 mesh
# (cluster 0 north, cluster 1 south).
#
# Fig. 8 operating modes -> this project's configuration (B34, from the figure
# on p. 6 as read by the user; the figure is 2×1, 2 routers / 2 PEs per cluster):
#   router mode (per router)  decides which clusters a beat reaches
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
# Scenarios
#   2×1 (vertical): 8b, 8d + a psum chain across both clusters (P = 1), 8c, 8e
#   1×2 (horizontal): 8c and 8e over H (H multicast); a depth-wise layer whose
#     weights go to both clusters over H (Fig. 9b); an FC layer with unicast
#     weights and H-multicast iacts (Fig. 9c)
#   8×2 (Table II scale, simulation only): Fig. 9c FC (iact broadcast, mask
#     all PEs, weights unicast), Fig. 9a CONV (iact interleaved from (0,0) over
#     H and down every column, weights grouped per cluster), a psum chain over 4
#     clusters (R = S = 11, U = 4, P = 1, the AlexNet CONV1 shape of Table III:
#     M0 = 12, C0 = 1, S = 11), Fig. 9b DW (weights H-multicast from each row's
#     column-0 cluster, iacts unicast)
# Vertical stride: PE(i, j) takes ifmap row i + U·j. U >= 2 for S = 11 because
# the iact sliding-window buffer holds at most 9 segments (B5, ceil(S/U) <= 9; this project's
# limit, not the paper's).
# Psum never goes horizontally (§III-C-3: no horizontal psum links):
# check_psum_layout() rejects any psum chain with a horizontal step.
# write_vectors(): tb/mesh/mesh_conv_tb.v

import math
import random
from pathlib import Path

from conv import conv1d, conv2d, conv2d_dw, fc, wrap, rand_iact, rand_weight
from glb import bias_entries, check_agen, check_psum_tile, IACT, PSUM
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


def _clusters(dims):
    return [(r, c) for r in range(dims[0]) for c in range(dims[1])]


def check_psum_layout(chains):
    """chains: per psum chain, the clusters it runs through, top to bottom.
    Every step must go one cluster down the same column (§III-C-3)."""
    for ch in chains:
        for (r0, c0), (r1, c1) in zip(ch, ch[1:]):
            if (r1, c1) != (r0 + 1, c0):
                raise MeshConfigError(f"psum chain step {(r0, c0)} -> {(r1, c1)} is not one cluster down")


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
def pe_work(xr, Wr, M, C0, S, iact_dense, wght_dense, signed, label, U=1):
    """One PE's row: iact packets per window, weight packet beats, psums."""
    E = (len(xr[0]) - S) // U + 1
    n_segment = math.ceil(S / U)
    m = map_pe(xr, Wr, M, C0, S, U, signed, iact_dense, wght_dense, layer=label)
    img = m.windows[0][0]
    segment_list = row_segments(xr, U)
    segment_list += [[0] * (C0 * U)] * max(0, E - 1 + n_segment - len(segment_list))
    pkts = iact_row_packets(segment_list[:E - 1 + n_segment], n_segment, iact_dense)
    w = encode_packet("weight", img["w_addr"] or [0] * img["w_n_segment"], img["w_data"], img["w_n_entry"], wght_dense, m0=img["m0"])
    return pkts, w, m.ref


def out_entries(vals_per_m, M, E):
    """Psum entries a column sends: per position e, {v[2k+1], v[2k]}."""
    col = []
    for e in range(E):
        v = [vals_per_m[m][e] for m in range(M)] + [0] * (M % 2)
        col += [(v[2 * k] & PSUM_LANE) | ((v[2 * k + 1] & PSUM_LANE) << 20) for k in range(len(v) // 2)]
    return col


def new_cluster(M, R_used, C0, S, iact_dense, wght_dense, signed, E, U=1):
    return dict(P=1, bias_en=0, do_bias=0, psum_rd=0, psum_wr=0, entries=-(-M // 2) * E, R=R_used, M=M,
                sgn=int(signed), isp=int(not iact_dense), wsp=int(not wght_dense),
                idcw=C0 * U if iact_dense else 0, wdcw=-(-M // 2) if wght_dense else 0,
                c0u=C0 * U, c0s=C0 * S, n_segment=math.ceil(S / U), imode=[UNI] * 3, wmode=[0] * 3, pmode=[0] * 4,
                listen=[0] * N_PE, chain=[R_used] * PE_COLS, bias=[[] for _ in range(4)],
                out=[[] for _ in range(4)])


def finish(name, clusters, passes, iact_plan, weight_planes, columns, E, dims, psum_chains=None):
    """Checks shared by every scenario, then the vector record.
    passes[q] = per cluster (3 weight streams, 3 iact streams).
    iact_plan[q] = (iact planes [(modes, origins, want)], per-router send orders).
    weight_planes: weight router planes, checked like the iact ones.
    psum_chains: clusters each psum chain runs through (default: one cluster)."""
    for planes, _ in iact_plan:
        check_planes(planes, dims)
    for modes, origins, want in weight_planes or []:
        got = mesh_walk("weight", modes, origins, dims=dims)
        if set(got) != set(want) or any(v != 1 for v in got.values()):
            raise MeshConfigError(f"weight plane reaches {sorted(got)}, expected {sorted(want)}")
        check_no_comb_loop("weight", modes, dims=dims)
    check_psum_layout(psum_chains or [[k] for k in _clusters(dims)])
    for q, (planes, orders) in enumerate(iact_plan):
        try:                                  # orders: one send list per router
            check_deadlock(orders, None, E, columns=columns)
        except DeadlockError as err:
            raise MeshConfigError(f"{name} pass {q}: {err}") from None
    for c in clusters:
        check_agen(PSUM["depth"], 0, c["entries"], 0, 1)
        check_psum_tile([c["entries"] * 2] * 4)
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
        cl["out"] = [out_entries([ref[m][j] for m in range(M)], M, E) for j in range(PE_COLS)]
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
            cl["bias"] = [bias_entries(bias, M, E)] * 4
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
    clusters[1]["out"] = [out_entries([ref[m][j] for m in range(M)], M, E) for j in range(PE_COLS)]
    columns = [[pe_index(i, j) for i in range(PE_ROWS)] + [N_PE + pe_index(i, j) for i in range(PE_ROWS)]
               for j in range(PE_COLS)]
    return finish("8d+chain", clusters, passes, [(planes, orders_all)], None, columns, E, DIMS,
                  psum_chains=[[(0, 0), (1, 0)]])


def scen_8c(rng, dims=DIMS, mode=BCAST, name="8c"):
    """8c: one iact source (cluster 0, bank 0) broadcast to every PE of both
    clusters. A synthetic layer so that all 24 PEs use the same ifmap row:
    PE(k, i, j) has its own weights W[k][j][i], column (k, j) outputs
    bias + sum_i conv1d(x, W[k][j][i]) for its 8 output channels."""
    C0, M, S, Wd = 2, 8, 3, 6
    E = Wd - S + 1
    x = rand_iact(rng, (C0, Wd), 0.3, True)
    planes = [({k: mode for k in _clusters(dims)}, [(0, 0)], set(_clusters(dims)))]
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
        cl.update(bias_en=1, do_bias=1, psum_rd=1, imode=[mode, UNI, UNI], listen=[0] * N_PE)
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
            cl["bias"][j] = bias_entries(b, M, E)
            outs.append(out_entries(acc, M, E))
        cl["out"] = outs
        want = {p: [bb for pk in pkts for bb in pk] for p in range(N_PE)}
        check_local([stream, [], []], cl["listen"], want)
        passes[0][k] = (w_streams, [stream if k == 0 else [], [], []])
        clusters.append(cl)
    columns = [[k * N_PE + pe_index(i, j) for i in range(PE_ROWS)] for k in range(2) for j in range(PE_COLS)]
    return finish(name, clusters, passes, [(planes, [order])], None, columns, E, dims)


def scen_8e(rng, dims=DIMS, mode=BCAST, name="8e"):
    """8e: two iact sources of cluster 0 (banks 0 and 1), each broadcast over
    the mesh to part of the PEs of both clusters: ifmap row i goes to PE row i
    (mask 0x00F / 0x0F0), R = 2, chain length 2. Column (k, j) computes its own
    8 output channels of a 2-row CONV (one output row)."""
    C0, M, R, S, Wd = 2, 8, 2, 3, 6
    E = Wd - S + 1
    x = rand_iact(rng, (C0, R, Wd), 0.3, False)
    planes = [({k: mode for k in _clusters(dims)}, [(0, 0)], set(_clusters(dims)))] * 2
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
        cl.update(bias_en=1, do_bias=1, psum_rd=1, imode=[mode, mode, UNI], chain=[R] * PE_COLS)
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
            cl["bias"][j] = bias_entries(b, M, E)
            outs.append(out_entries([ref[m][0] for m in range(M)], M, E))
        cl["out"] = outs
        want = {pe_index(i, j): [bb for p_ in pk[i] for bb in p_] for i in range(R) for j in range(PE_COLS)}
        check_local([streams[0], streams[1], []], cl["listen"], want)
        passes[0][k] = (w_streams, streams if k == 0 else [[], [], []])
        clusters.append(cl)
    columns = [[k * N_PE + pe_index(i, j) for i in range(R)] for k in range(2) for j in range(PE_COLS)]
    return finish(name, clusters, passes, [(planes, orders)], None, columns, E, dims)


# -----------------------------------------------------------------------------
# Scenarios on 1×2
# -----------------------------------------------------------------------------
DIMS_H = (1, 2)


def scen_dw(rng, dims=DIMS_H):
    """Fig. 9b: a depth-wise layer (one channel, channel multiplier 1, B14);
    the weights go to both clusters over H, the iacts are unique per PE.
    Cluster k computes output rows 4k .. 4k+3: PE(k, i, j) takes filter row i
    and ifmap row 4k + i + j. Each cluster's GLB holds its own ifmap rows
    (unicast iact routers); cluster 0's weight routers send to its PE row i and
    over H to cluster 1's (weight mode H multicast in both)."""
    C0, M, R, S, Wd = 1, 1, 3, 3, 6
    H = 4 * 2 + R - 1
    E = Wd - S + 1
    x = rand_iact(rng, (1, H, Wd), 0.3, False)
    W = rand_weight(rng, (1, R, S), 0.3)
    b = [rng.randint(-20000, 20000)]
    ref = conv2d_dw(x, W, 1, bias=b, layer="dw")[0]                 # F × E
    iplanes = [({k: UNI for k in _clusters(dims)}, _clusters(dims), set(_clusters(dims)))]
    wplanes = [({k: 1 for k in _clusters(dims)}, [(0, 0)], set(_clusters(dims)))] * R
    clusters, passes, orders_all = [], [[None, None]], []
    for k in range(2):
        cl = new_cluster(M, R, C0, S, False, False, False, E)
        cl.update(bias_en=1, do_bias=1, psum_rd=1, wmode=[1, 1, 1])
        cl["listen"] = [((i + j) % 3) for i in range(PE_ROWS) for j in range(PE_COLS)]
        rows, w_streams = {}, []
        for i in range(PE_ROWS):
            for j in range(PE_COLS):
                h = i + j                                            # row inside this cluster's slice
                pkts, w, _ = pe_work([x[0][4 * k + h]], [[W[0][i]]], M, C0, S, False, False, False,
                                     f"dw c{k} PE({i},{j})")
                rows.setdefault(h, (pkts, []))[1].append(pe_index(i, j))
            w_streams.append(frame(0b1111, w) if k == 0 else [])
        i_streams, orders = [[] for _ in range(3)], [[] for _ in range(3)]
        for e in range(E):
            for h in sorted(rows):
                pkts, pes = rows[h]
                i_streams[h % 3] += frame(sum(1 << p for p in pes), pkts[e])
                orders[h % 3].append(([k * N_PE + p for p in pes], e, len(pkts[e])))
        check_local(i_streams, cl["listen"],
                    {p: [bb for pk in rows[h][0] for bb in pk] for h in rows for p in rows[h][1]})
        cl["bias"] = [bias_entries(b, M, E)] * 4
        cl["out"] = [out_entries([ref[4 * k + j]], M, E) for j in range(PE_COLS)]
        passes[0][k] = (w_streams, i_streams)
        orders_all += orders
        clusters.append(cl)
    columns = [[k * N_PE + pe_index(i, j) for i in range(R)] for k in range(2) for j in range(PE_COLS)]
    return finish("dw (weight H mcast)", clusters, passes, [(iplanes, orders_all)], wplanes, columns, E, dims)


def scen_fc(rng, dims=DIMS_H):
    """Fig. 9c: an FC layer; the iacts go to every PE (over H), the weights are
    unicast. Input = 6 channels × 6; PE row i takes input channels 2i, 2i+1
    (its ifmap from cluster 0's bank i, H multicast, mask = PE row i), column
    (k, j) computes output neurons 8(4k + j) .. +7 and sums the 3 rows. Every
    PE gets its own weights from its own cluster (weight mode unicast, one PE
    per packet)."""
    C0, M0, S = 2, 8, 6
    C, G = C0 * PE_ROWS, 2 * PE_COLS
    E = 1
    x = rand_iact(rng, (C, 1, S), 0.3, True)
    W = rand_weight(rng, (M0 * G, C, 1, S), 0.4)
    b = [rng.randint(-20000, 20000) for _ in range(M0 * G)]
    ref = fc(x, W, bias=b, layer="fc")
    iplanes = [({k: HMC for k in _clusters(dims)}, [(0, 0)], set(_clusters(dims)))] * PE_ROWS
    streams, orders = [[] for _ in range(3)], [[] for _ in range(3)]
    pk = []
    for i in range(PE_ROWS):
        xr = [x[c][0] for c in range(C0 * i, C0 * i + C0)]
        pk.append(pe_work(xr, [[[1] * S] * C0] * M0, M0, C0, S, False, False, True, f"fc row {i}")[0])
        streams[i] += frame(0xF << (PE_COLS * i), pk[i][0])
        orders[i].append(([k * N_PE + pe_index(i, j) for k in range(2) for j in range(PE_COLS)], 0, len(pk[i][0])))
    clusters, passes = [], [[None, None]]
    for k in range(2):
        cl = new_cluster(M0, PE_ROWS, C0, S, False, False, True, E)
        cl.update(bias_en=1, do_bias=1, psum_rd=1, imode=[HMC] * 3, wmode=[0, 0, 0])
        cl["listen"] = [p // PE_COLS for p in range(N_PE)]
        w_streams = [[] for _ in range(3)]
        outs = []
        for j in range(PE_COLS):
            g = 4 * k + j
            for i in range(PE_ROWS):
                Wr = [[W[g * M0 + m][c][0] for c in range(C0 * i, C0 * i + C0)] for m in range(M0)]
                xr = [x[c][0] for c in range(C0 * i, C0 * i + C0)]
                _, w, _ = pe_work(xr, Wr, M0, C0, S, False, False, True, f"fc c{k} PE({i},{j})")
                w_streams[i] += frame(1 << j, w)
            cl["bias"][j] = bias_entries(b[g * M0:(g + 1) * M0], M0, E)
            outs.append(out_entries([[ref[g * M0 + m]] for m in range(M0)], M0, E))
        cl["out"] = outs
        want = {pe_index(i, j): pk[i][0] for i in range(PE_ROWS) for j in range(PE_COLS)}
        check_local(streams, cl["listen"], want)
        passes[0][k] = (w_streams, streams if k == 0 else [[], [], []])
        clusters.append(cl)
    columns = [[k * N_PE + pe_index(i, j) for i in range(PE_ROWS)] for k in range(2) for j in range(PE_COLS)]
    wplanes = [({k: 0 for k in _clusters(dims)}, _clusters(dims), set(_clusters(dims)))] * PE_ROWS
    return finish("fc (iact H mcast, weight unicast)", clusters, passes, [(iplanes, orders)], wplanes,
                  columns, E, dims)


def scenarios_1x2(seed=1):
    rng = random.Random(seed)
    return [scen_8c(rng, DIMS_H, HMC, "8c (H)"), scen_8e(rng, DIMS_H, HMC, "8e (H)"), scen_dw(rng), scen_fc(rng)]


# -----------------------------------------------------------------------------
# Scenarios on 8×2 (simulation only)
# -----------------------------------------------------------------------------
DIMS_8 = (8, 2)
NC8 = DIMS_8[0] * DIMS_8[1]


def _k(r, c):
    return r * DIMS_8[1] + c


def _empty_passes(n_pass=1):
    return [[None] * NC8 for _ in range(n_pass)]


def scen_9c(rng):
    """Fig. 9c FC: the iact goes from (0,0) to every PE of the 16 clusters
    (broadcast, mask all PEs), the weights are unicast (each cluster its own,
    one PE per packet). All PEs get the same iact, so a column's 3 PEs hold 3
    weight parts and the column computes bias + (W0 + W1 + W2)·x: an FC whose
    weights are the sum (synthetic, like 8c; the reference is fc() with the
    summed weights)."""
    C0, M0, S = 2, 8, 6
    E = 1
    x = rand_iact(rng, (C0, 1, S), 0.3, True)
    planes = [({k: BCAST for k in _clusters(DIMS_8)}, [(0, 0)], set(_clusters(DIMS_8)))]
    pk = pe_work([x[c][0] for c in range(C0)], [[[1] * S] * C0] * M0, M0, C0, S, False, False, True, "9c iact")[0]
    stream = frame((1 << N_PE) - 1, pk[0])
    order = [(list(range(NC8 * N_PE)), 0, len(pk[0]))]
    clusters, passes = [], _empty_passes()
    for k in range(NC8):
        cl = new_cluster(M0, PE_ROWS, C0, S, False, False, True, E)
        cl.update(bias_en=1, do_bias=1, psum_rd=1, imode=[BCAST, UNI, UNI], listen=[0] * N_PE)
        w_streams = [[] for _ in range(3)]
        for j in range(PE_COLS):
            parts = [rand_weight(rng, (M0, C0, S), 0.4) for _ in range(PE_ROWS)]
            for i in range(PE_ROWS):
                _, w, _ = pe_work([x[c][0] for c in range(C0)], parts[i], M0, C0, S, False, False, True,
                                  f"9c c{k} PE({i},{j})")
                w_streams[i] += frame(1 << j, w)
            Wsum = [[[[sum(parts[i][m][c][s] for i in range(PE_ROWS)) for s in range(S)]]
                     for c in range(C0)] for m in range(M0)]
            b = [rng.randint(-20000, 20000) for _ in range(M0)]
            ref = fc(x, Wsum, bias=b, layer=f"9c c{k} col {j}")
            cl["bias"][j] = bias_entries(b, M0, E)
            cl["out"][j] = out_entries([[v] for v in ref], M0, E)
        check_local([stream, [], []], cl["listen"], {p: pk[0] for p in range(N_PE)})
        passes[0][k] = (w_streams, [stream if k == 0 else [], [], []])
        clusters.append(cl)
    columns = [[k * N_PE + pe_index(i, j) for i in range(PE_ROWS)] for k in range(NC8) for j in range(PE_COLS)]
    wplanes = [({k: 0 for k in _clusters(DIMS_8)}, _clusters(DIMS_8), set(_clusters(DIMS_8)))] * PE_ROWS
    return finish("9c FC", clusters, passes, [(planes, [order])], wplanes, columns, E, DIMS_8)


def scen_9a(rng):
    """Fig. 9a CONV: iact interleaved, weight grouped. Every cluster computes the
    same 4 output rows for its own 8 output channels, so all 16 clusters need
    the same ifmap rows: iact bank h % 3 of (0,0) sends row h in broadcast mode
    (over H to column 1, down both columns), mask = the RS diagonal i + j = h,
    the same in every cluster. Weights: each cluster from its own source to its
    own PEs (weight routers unicast, PE row i shares filter row i)."""
    C0, M0, R, S, H, Wd = 2, 8, 3, 3, 6, 6
    E = Wd - S + 1
    x = rand_iact(rng, (C0, H, Wd), 0.4, False)
    rows = {}
    for h in range(H):
        pk = pe_work([x[c][h] for c in range(C0)], [[[1] * S] * C0] * M0, M0, C0, S, False, False, False,
                     f"9a row {h}")[0]
        rows[h] = pk
    streams, orders = [[] for _ in range(3)], [[] for _ in range(3)]
    for e in range(E):
        for h in range(H):
            pes = [pe_index(i, h - i) for i in range(R) if 0 <= h - i < PE_COLS]
            streams[h % 3] += frame(sum(1 << p for p in pes), rows[h][e])
            orders[h % 3].append(([k * N_PE + p for k in range(NC8) for p in pes], e, len(rows[h][e])))
    planes = [({k: BCAST for k in _clusters(DIMS_8)}, [(0, 0)], set(_clusters(DIMS_8)))] * 3
    clusters, passes = [], _empty_passes()
    listen = [((i + j) % 3) for i in range(PE_ROWS) for j in range(PE_COLS)]
    want = {pe_index(i, j): [b for pk in rows[i + j] for b in pk] for i in range(R) for j in range(PE_COLS)}
    for k in range(NC8):
        Wk = rand_weight(rng, (M0, C0, R, S), 0.4)
        b = [rng.randint(-20000, 20000) for _ in range(M0)]
        cl = new_cluster(M0, R, C0, S, False, False, False, E)
        cl.update(bias_en=1, do_bias=1, psum_rd=1, imode=[BCAST] * 3, listen=listen)
        w_streams = []
        for i in range(R):
            _, w, _ = pe_work([x[c][i] for c in range(C0)], [[Wk[m][c][i] for c in range(C0)] for m in range(M0)],
                              M0, C0, S, False, False, False, f"9a c{k} row {i}")
            w_streams.append(frame(0b1111, w))
        ref = conv2d(x, Wk, 1, bias=b, layer=f"9a c{k}")
        cl["bias"] = [bias_entries(b, M0, E)] * 4
        cl["out"] = [out_entries([ref[m][j] for m in range(M0)], M0, E) for j in range(PE_COLS)]
        check_local(streams, listen, want)
        passes[0][k] = (w_streams, streams if k == 0 else [[], [], []])
        clusters.append(cl)
    columns = [[k * N_PE + pe_index(i, j) for i in range(R)] for k in range(NC8) for j in range(PE_COLS)]
    wplanes = [({k: 0 for k in _clusters(DIMS_8)}, _clusters(DIMS_8), set(_clusters(DIMS_8)))] * R
    return finish("9a CONV", clusters, passes, [(planes, orders)], wplanes, columns, E, DIMS_8)


def scen_chain11(rng):
    """A psum chain over 4 clusters: R = S = 11, U = 4, P = 1 (AlexNet CONV1,
    Table III: M0 = 12, C0 = 1, S = 11). 4 chains: mesh column c, rows 4h ..
    4h + 3; chain t = 2h + c computes output channels 12t .. 12t + 11 for 4
    output rows. In the chain's q-th cluster PE(i', j) takes filter row
    i = 3q + i' (the last cluster uses 2 PE rows: L = 3/3/3/2) and ifmap row
    i + 4j. Psum modes top to bottom 10 / 11 / 11 / 01 (B36). Rows used by
    PEs of different clusters at different positions are stored in each
    cluster's own GLB and sent unicast (U19)."""
    C0, M0, R, S, U = 1, 12, 11, 11, 4
    F = 4
    H = Wd = R + U * (F - 1)
    E = (Wd - S) // U + 1
    x = rand_iact(rng, (1, H, Wd), 0.4, False)
    planes = [({k: UNI for k in _clusters(DIMS_8)}, _clusters(DIMS_8), set(_clusters(DIMS_8)))]
    pmodes = {}
    clusters, passes = [None] * NC8, _empty_passes()
    orders_all, columns, chains = [], [], []
    for hh in range(2):
        for c in range(2):
            Wt = rand_weight(rng, (M0, 1, R, S), 0.5)
            b = [rng.randint(-20000, 20000) for _ in range(M0)]
            ref = conv2d(x, Wt, U, bias=b, layer=f"chain11 t{2 * hh + c}")
            chain_cols = [[] for _ in range(PE_COLS)]
            chains.append([(4 * hh + q, c) for q in range(4)])
            for q in range(4):
                r = 4 * hh + q
                k = _k(r, c)
                used = 3 if q < 3 else R - 9
                cl = new_cluster(M0, used, C0, S, True, False, False, E, U)
                cl["chain"] = [used] * PE_COLS
                pm = (0b10 if q == 0 else 0b11 if q < 3 else 0b01)
                cl["pmode"] = [pm] * 4
                pmodes[(r, c)] = pm
                if q == 0:
                    cl.update(bias_en=1, do_bias=1, psum_rd=1)
                    cl["bias"] = [bias_entries(b, M0, E)] * 4
                if q == 3:
                    cl["out"] = [out_entries([ref[m][j] for m in range(M0)], M0, E) for j in range(PE_COLS)]
                rows_, w_streams = {}, []
                listen = [0] * N_PE
                for ip in range(used):
                    i = 3 * q + ip
                    for j in range(PE_COLS):
                        h = i + U * j
                        pkts, w, _ = pe_work([x[0][h]], [[Wt[m][0][i]] for m in range(M0)], M0, C0, S, True,
                                             False, False, f"chain11 t{2 * hh + c} q{q} PE({ip},{j})", U)
                        rows_.setdefault(h, (pkts, []))[1].append(pe_index(ip, j))
                        listen[pe_index(ip, j)] = h % 3
                        chain_cols[j].append(k * N_PE + pe_index(ip, j))
                    w_streams.append(frame(0b1111, w))
                w_streams += [[]] * (3 - used)
                cl["listen"] = listen
                i_streams, orders = [[] for _ in range(3)], [[] for _ in range(3)]
                for e in range(E):
                    for h in sorted(rows_):
                        pkts, pes = rows_[h]
                        i_streams[h % 3] += frame(sum(1 << p_ for p_ in pes), pkts[e])
                        orders[h % 3].append(([k * N_PE + p_ for p_ in pes], e, len(pkts[e])))
                check_local(i_streams, listen,
                            {p_: [bb for pk in rows_[h][0] for bb in pk] for h in rows_ for p_ in rows_[h][1]})
                passes[0][k] = (w_streams, i_streams)
                orders_all += orders
                clusters[k] = cl
            columns += chain_cols
    check_psum_chain_any(pmodes, chains)
    return finish("chain over 4 clusters (R = S = 11, U = 4)", clusters, passes, [(planes, orders_all)], None,
                  columns, E, DIMS_8, psum_chains=chains)


def check_psum_chain_any(pmodes, chains):
    """mesh_walk on the psum planes for these chains (B11 (a), dead ends, loops)."""
    origins = [(*ch[0], GLB) for ch in chains] + [(r, c, PE) for ch in chains for r, c in ch]
    got = mesh_walk("psum", pmodes, origins, dims=DIMS_8)
    want = {k for ch in chains for k in ch}
    if set(got) != want or any(v != 1 for v in got.values()):
        raise MeshConfigError(f"psum chains reach bottom PEs {got}")
    check_no_comb_loop("psum", pmodes, dims=DIMS_8)


def scen_9b(rng):
    """Fig. 9b DW: weights broadcast, iacts unique per PE. One channel (channel
    multiplier 1, B14); cluster k computes output rows 4k .. 4k + 3, PE(i, j)
    filter row i, ifmap row 4k + i + j (iacts from its own GLB, unicast). The
    weight mesh has no vertical links (§III-C-2), so the broadcast is every
    row's column-0 cluster sending over H to both clusters of the row (B7)."""
    C0, M, R, S, Wd = 1, 1, 3, 3, 6
    H = 4 * NC8 + R - 1
    E = Wd - S + 1
    x = rand_iact(rng, (1, H, Wd), 0.3, False)
    W = rand_weight(rng, (1, R, S), 0.3)
    b = [rng.randint(-20000, 20000)]
    ref = conv2d_dw(x, W, 1, bias=b, layer="9b dw")[0]
    iplanes = [({k: UNI for k in _clusters(DIMS_8)}, _clusters(DIMS_8), set(_clusters(DIMS_8)))]
    wplanes = [({k: 1 for k in _clusters(DIMS_8)}, [(r, 0) for r in range(DIMS_8[0])], set(_clusters(DIMS_8)))] * R
    clusters, passes, orders_all = [], _empty_passes(), []
    for k in range(NC8):
        cl = new_cluster(M, R, C0, S, False, False, False, E)
        cl.update(bias_en=1, do_bias=1, psum_rd=1, wmode=[1, 1, 1])
        cl["listen"] = [((i + j) % 3) for i in range(PE_ROWS) for j in range(PE_COLS)]
        rows, w_streams = {}, []
        for i in range(PE_ROWS):
            for j in range(PE_COLS):
                h = i + j
                pkts, w, _ = pe_work([x[0][4 * k + h]], [[W[0][i]]], M, C0, S, False, False, False,
                                     f"9b c{k} PE({i},{j})")
                rows.setdefault(h, (pkts, []))[1].append(pe_index(i, j))
            w_streams.append(frame(0b1111, w) if k % 2 == 0 else [])
        i_streams, orders = [[] for _ in range(3)], [[] for _ in range(3)]
        for e in range(E):
            for h in sorted(rows):
                pkts, pes = rows[h]
                i_streams[h % 3] += frame(sum(1 << p_ for p_ in pes), pkts[e])
                orders[h % 3].append(([k * N_PE + p_ for p_ in pes], e, len(pkts[e])))
        check_local(i_streams, cl["listen"],
                    {p_: [bb for pk in rows[h][0] for bb in pk] for h in rows for p_ in rows[h][1]})
        cl["bias"] = [bias_entries(b, M, E)] * 4
        cl["out"] = [out_entries([ref[4 * k + j]], M, E) for j in range(PE_COLS)]
        passes[0][k] = (w_streams, i_streams)
        orders_all += orders
        clusters.append(cl)
    columns = [[k * N_PE + pe_index(i, j) for i in range(R)] for k in range(NC8) for j in range(PE_COLS)]
    return finish("9b DW", clusters, passes, [(iplanes, orders_all)], wplanes, columns, E, DIMS_8)


def scenarios_8x2(seed=2):
    rng = random.Random(seed)
    return [scen_9c(rng), scen_9a(rng), scen_chain11(rng), scen_9b(rng)]


# -----------------------------------------------------------------------------
# tb/mesh/mesh_conv_tb.v vectors (hex):
#   L <n clusters> <P>
#   per cluster:  K <bias_en> <do_bias> <psum_rd> <psum_wr> <psum entries> <used PE rows> <M>
#                   <iact_signed> <i_sparse> <w_sparse> <i_dcw> <w_dcw> <c0u> <c0s> <n_segment>
#                   <iact mode × 3> <weight mode × 3> <psum mode × 4> <listen × 12> <chain × 4>
#   per cluster:  4 lines bias stream per psum bank          <n> <entries>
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
                    "bias_en", "do_bias", "psum_rd", "psum_wr", "entries", "R", "M", "sgn", "isp", "wsp",
                    "idcw", "wdcw", "c0u", "c0s", "n_segment"))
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
        print(f"{s['name']}: {len(s['passes'])} pass(es), {n_out} output entries: checks PASS")
    try:
        check_psum_tile([769])
        raise SystemExit("FAIL")
    except Exception:
        pass

    # psum may not go horizontally
    check_psum_layout([[(0, 0), (1, 0)], [(3, 1), (4, 1), (5, 1)]])
    bad = 0
    for ch in ([(0, 0), (0, 1)], [(2, 1), (2, 0)], [(0, 0), (1, 1)], [(1, 0), (0, 0)]):
        try:
            check_psum_layout([ch])
        except MeshConfigError:
            bad += 1
    assert bad == 4
    print(f"psum chains: vertical accepted, horizontal / diagonal / upward rejected: PASS ({bad + 1}/{bad + 1})")

    sc_h = scenarios_1x2()
    for s in sc_h:
        n_out = sum(len(o) for c in s["clusters"] for o in c["out"])
        print(f"1x2 {s['name']}: {n_out} output entries: checks PASS")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    print("wrote", write_vectors(sc, out / "mesh_2x1_vectors.hex"))
    print("wrote", write_vectors(sc_h, out / "mesh_1x2_vectors.hex"))
    for tag, scs in (("2x1", scenarios()), ("1x2", scenarios_1x2())):      # one file per scenario
        for s in scs:
            short = s["name"].split(" ")[0].replace("+", "_")
            write_vectors([s], out / f"mesh_{tag}_{short}_vectors.hex")

    sc8 = scenarios_8x2()
    for s in sc8:
        n_out = sum(len(o) for c in s["clusters"] for o in c["out"])
        print(f"8x2 {s['name']}: {n_out} output entries: checks PASS")
    print("wrote", write_vectors(sc8, out / "mesh_8x2_vectors.hex"))
    for s in scenarios_8x2():
        short = s["name"].split(" ")[0]
        write_vectors([s], out / f"mesh_8x2_{short}_vectors.hex")

    def bad_bcast(s):                   # 9c: cluster (5, 1)'s plane-0 router left in unicast
        if s["name"].startswith("9c"):
            s["clusters"][5 * 2 + 1]["imode"][0] = UNI

    def bad_chain(s):                   # chain: the second cluster of chain 0 sends to its GLB, not south
        if s["name"].startswith("chain"):
            s["clusters"][1 * 2 + 0]["pmode"] = [0b01] * 4
    print("wrote", write_vectors([scenarios_8x2()[0]], out / "mesh_8x2_bad_bcast_vectors.hex", bad_bcast))
    print("wrote", write_vectors([scenarios_8x2()[2]], out / "mesh_8x2_bad_chain_vectors.hex", bad_chain))

    def bad_wmode(s):                   # dw: cluster 1's weight routers left in unicast
        if s["name"].startswith("dw"):
            s["clusters"][1]["wmode"] = [0, 0, 0]
    print("wrote", write_vectors(scenarios_1x2(), out / "mesh_1x2_bad_wmode_vectors.hex", bad_wmode))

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
