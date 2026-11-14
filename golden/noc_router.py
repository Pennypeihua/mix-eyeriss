# noc_router.py
# Python reference for the mesh routers: rtl/noc/noc_router.v and its wrappers
# noc_mesh_iact / noc_mesh_weight / noc_mesh_psum.
#
# From Eyeriss v2 §III-C, Fig. 11, Table II:
#   iact 4 src/dst, 24b; weight 2 src/dst, 24b; psum 3 src/dst, 40b; each port
#   has data / enable / ready; src enables per dst come from the routing mode;
#   dst enable = OR, dst data = mux by enable, src ready = AND of its dst
#   readys; circuit-switched, mode set statically per layer.
#
# Not in the paper, decided with the user (2026-11-07,
# docs/baseline-deviations.md):
#   ports   iact   0 local (src GLB, dst PE cluster), 1 N, 2 S, 3 H (E or W)
#           weight 0 local (src GLB, dst one PE row), 1 H
#           psum   0 GLB, 1 PE column (src top PE, dst bottom PE),
#                  2 vertical (src from north, dst to south)
#   modes   iact   2b: 0 unicast, 1 H multicast, 2 V multicast, 3 broadcast
#           weight 1b: 0 unicast, 1 H multicast (no vertical links, §III-C-2)
#           psum   2b {out_sel, in_sel}: in_sel 0 = bottom PE from GLB, 1 = from
#                  north; out_sel 0 = top PE to GLB, 1 = to south
#   routes  ROUTES below. In broadcast, data arriving vertically is not turned
#           horizontally, otherwise the other column gets it twice.
#   handshake  a transfer needs e && r in the same cycle. A multicast fires on
#           all its dsts together: dst enable = e && route && (all routed dsts
#           ready), so a stalled dst cannot make the others take a word twice.
#   comb    no registers; dst data = 0 when no src is enabled (AND-OR mux).
#   conflict  no arbitration: two srcs firing into one dst is illegal traffic,
#           the configuration has to prevent it; dst data is then their OR.
# Decided while implementing (forced by "no data may be lost"): a src with no
# route in the current mode has ready = 0, it is held rather than dropped.
#
# step()          : one cycle of the combinational router
# write_rtl_vectors(): vectors for tb/unit/noc_router_tb.v (format below)

import itertools
import random
from pathlib import Path

GLB, N, S, H = "GLB", "N", "S", "H"
PE = "PE"

KINDS = {
    "iact": dict(width=24, src=[GLB, N, S, H], dst=[PE, N, S, H], routes={
        0: {GLB: [PE]},                                                       # unicast
        1: {GLB: [PE, H], H: [PE]},                                           # H multicast
        2: {GLB: [PE, N, S], N: [PE, S], S: [PE, N]},                         # V multicast
        3: {GLB: [PE, N, S, H], N: [PE, S], S: [PE, N], H: [PE, N, S]},       # broadcast
    }),
    "weight": dict(width=24, src=[GLB, H], dst=[PE, H], routes={
        0: {GLB: [PE]},
        1: {GLB: [PE, H], H: [PE]},
    }),
    # port names: "GLB" / "PE" as src = top PE output; "N" src, "S" dst
    "psum": dict(width=40, src=[GLB, PE, N], dst=[GLB, PE, S], routes={
        0b00: {GLB: [PE], PE: [GLB]},
        0b01: {N: [PE], PE: [GLB]},
        0b10: {GLB: [PE], PE: [S]},
        0b11: {N: [PE], PE: [S]},
    }),
}


def route_masks(kind: str, mode: int):
    """Per src index: bitmask of the dst indices it is routed to."""
    k = KINDS[kind]
    table = k["routes"][mode]
    return [sum(1 << k["dst"].index(d) for d in table.get(s, [])) for s in k["src"]]


def step(kind: str, mode: int, src_en: int, dst_rdy: int, src_data):
    """One cycle. Returns (src_rdy, dst_en, dst_data list, conflict)."""
    k = KINDS[kind]
    n_dst = len(k["dst"])
    masks = route_masks(kind, mode)
    src_rdy = 0
    dst_en = [0] * n_dst
    dst_data = [0] * n_dst
    fires = [0] * n_dst
    for i, m in enumerate(masks):
        rdy = m != 0 and (dst_rdy & m) == m
        src_rdy |= int(rdy) << i
        if rdy and src_en >> i & 1:
            for j in range(n_dst):
                if m >> j & 1:
                    dst_en[j] = 1
                    dst_data[j] |= src_data[i]
                    fires[j] += 1
    return src_rdy, sum(e << j for j, e in enumerate(dst_en)), dst_data, any(f > 1 for f in fires)


def legal_src_sets(kind: str, mode: int):
    """Non-empty src subsets that can all be enabled: routed srcs have disjoint
    dst sets. Srcs with no route are always allowed (they just stay blocked)."""
    masks = route_masks(kind, mode)
    n = len(masks)
    for bits in range(1, 1 << n):
        seen, ok = 0, True
        for i in range(n):
            if bits >> i & 1:
                ok = ok and not (seen & masks[i])
                seen |= masks[i]
        if ok:
            yield bits


def stream_case(kind: str, mode: int, src_mask: int, n_words: int, rng):
    """Source words and what each dst must receive, in order."""
    k = KINDS[kind]
    masks = route_masks(kind, mode)
    src_words, n_sent = [], []
    dst_words = [[] for _ in k["dst"]]
    for i in range(len(k["src"])):
        words = [rng.getrandbits(k["width"]) for _ in range(n_words)] if src_mask >> i & 1 else []
        src_words.append(words)
        n_sent.append(len(words) if masks[i] else 0)
        if masks[i]:
            for j in range(len(k["dst"])):
                if masks[i] >> j & 1:
                    dst_words[j] += words
    return src_words, n_sent, dst_words


# -----------------------------------------------------------------------------
# Route checks over the whole 8×2 mesh (Table II). Routers are combinational, so
# everything one source reaches happens in the same cycle.
#
# mesh_walk() takes any configuration: one mode for all routers or a per-router
# dict {(row, col): mode}, and the sources sending in the same cycle. It raises
#   RouteConflictError  two srcs of one router send to the same dst (the router
#                       does not arbitrate). Use this on the Step 5 Fig. 8 table.
#   MeshLoopError       the walk comes back to a port it is still on
#   MeshDeadEndError    data reaches a router whose mode has no route for the
#                       port it came in on: that router holds it (ready = 0,
#                       B10) and the whole multicast stalls for ever
# dims = (rows, cols) of the mesh, default 8×2 (Table II). A dst that leads off
# the mesh is a boundary: its ready is tied to 1 (U5, decided 2026-11-14), the
# data just leaves.
# check_no_comb_loop(): the signal dependencies of noc_router.v as a graph:
#   src ready <- routed dst readys        e[i][j] <- src enable, src ready
#   dst enable <- e[i][j]                 neighbour's src enable <- dst enable
#   dst ready <- neighbour's src ready
# A cycle in this graph is a combinational loop. Modes = None takes the routes
# of ALL modes together, so it covers every per-router mode mix (mode is a
# runtime input, so synthesis sees all of them too). Data running both ways
# between two routers is not an error: each way has its own wires, and N->S and
# S->N in one table are two separate chains unless a table turns data back.
# PE and GLB ports end the graph: their ready is registered state
# (sync_fifo: in_ready = count < DEPTH), it does not depend on enable.
# -----------------------------------------------------------------------------
ROWS, COLS = 8, 2


class RouteConflictError(AssertionError):
    """Two srcs of one router drive the same dst in the same cycle."""


class MeshLoopError(AssertionError):
    """The routes form a loop, or carry data both ways between two routers."""


class MeshDeadEndError(AssertionError):
    """Data enters a router that has no route for it (held for ever, B10)."""


def _next_hop(row, col, dst, dims=(ROWS, COLS)):
    """(row, col, src port) the dst port leads to; None = PE, GLB or off the mesh."""
    rows, cols = dims
    if dst == N and row > 0:
        return row - 1, col, S              # enters the upper router from its south
    if dst == S and row < rows - 1:
        return row + 1, col, N
    if dst == H and cols == 2:
        return row, 1 - col, H
    return None


def mesh_walk(kind: str, modes, origins, routes=None, dims=(ROWS, COLS)):
    """Walk every source in origins = [(row, col) or (row, col, src port)], GLB
    if no port is given. routes overrides the kind's table (negative tests).
    Returns {cluster: times its PE dst fires}."""
    table = KINDS[kind]["routes"] if routes is None else routes
    driven, seen, on_path, got = {}, set(), set(), {}

    def hop(row, col, src, from_link=False):
        node = (row, col, src)
        if node in on_path:
            raise MeshLoopError(f"route loop through router {(row, col)} src {src}")
        if node in seen:
            raise RouteConflictError(f"router {(row, col)} src {src} reached twice")
        seen.add(node)
        on_path.add(node)
        mode = modes if isinstance(modes, int) else modes[(row, col)]
        if from_link and not table[mode].get(src):
            raise MeshDeadEndError(f"router {(row, col)} mode {mode} has no route for data from {src}")
        for dst in table[mode].get(src, []):
            other = driven.setdefault((row, col, dst), src)
            if other != src:
                raise RouteConflictError(f"router {(row, col)} dst {dst}: src {other} and src {src}")
            if dst == PE:
                got[(row, col)] = got.get((row, col), 0) + 1
            nxt = _next_hop(row, col, dst, dims)
            if nxt:
                hop(*nxt, from_link=True)
        on_path.discard(node)

    for o in origins:
        hop(*(o if len(o) == 3 else (*o, GLB)))
    return got


def check_no_comb_loop(kind: str, modes=None, routes=None, dims=(ROWS, COLS)):
    """Raises MeshLoopError if the ready / enable dependencies contain a cycle.
    modes: None = all modes together, int = one mode everywhere, dict = per router.
    Returns the number of dependency edges checked."""
    table = KINDS[kind]["routes"] if routes is None else routes
    deps = {}

    def dep(signal, on):
        deps.setdefault(signal, set()).add(on)

    for r, c in itertools.product(range(dims[0]), range(dims[1])):
        if modes is None:
            tables = list(table.values())
        else:
            tables = [table[modes if isinstance(modes, int) else modes[(r, c)]]]
        for routing in tables:
            for src, dsts in routing.items():
                for dst in dsts:
                    dep(("src_ready", r, c, src), ("dst_ready", r, c, dst))
                    dep(("e", r, c, src, dst), ("src_enable", r, c, src))
                    dep(("e", r, c, src, dst), ("src_ready", r, c, src))
                    dep(("dst_enable", r, c, dst), ("e", r, c, src, dst))
                    nxt = _next_hop(r, c, dst, dims)
                    if nxt:
                        dep(("dst_ready", r, c, dst), ("src_ready", *nxt))
                        dep(("src_enable", *nxt), ("dst_enable", r, c, dst))
    done, path = set(), []

    def visit(signal):
        if signal in path:
            raise MeshLoopError(f"{kind}: combinational loop {path[path.index(signal):] + [signal]}")
        if signal not in done:
            path.append(signal)
            for on in deps.get(signal, ()):
                visit(on)
            path.pop()
            done.add(signal)

    for signal in list(deps):
        visit(signal)
    return sum(len(v) for v in deps.values())


def mesh_delivery(kind: str, mode: int, origin):
    """One word from the GLB of cluster origin, all routers in the same mode."""
    return mesh_walk(kind, mode, [origin])


def expected_clusters(kind: str, mode: int, origin):
    row, col = origin
    if mode == 0:
        return {origin}
    if mode == 1:
        return {(row, 0), (row, 1)}
    if mode == 2:
        return {(r, col) for r in range(ROWS)}
    return {(r, c) for r in range(ROWS) for c in range(COLS)}


# -----------------------------------------------------------------------------
# RTL vectors for tb/unit/noc_router_tb.v (hex, whitespace separated):
#
# Open-loop, one cycle:
#   C <mode> <src_en> <dst_rdy> <src_data 0..N-1>
#     <exp src_rdy> <exp dst_en> <exp dst_data 0..N-1> <conflict>
# Closed-loop stream:
#   S <mode> <src_mask> <ready pct> <stall dst + 1, 0 = none> <stall cycles>
#     per src: <n_words> <n_sent> <words...>
#     per dst: <n_words> <words...>
# E (end of file)
# -----------------------------------------------------------------------------
def write_rtl_vectors(kind: str, out_dir, seed=0):
    k = KINDS[kind]
    n, width = len(k["src"]), k["width"]
    rng = random.Random(seed)
    path = Path(out_dir) / f"noc_{kind}_vectors.hex"
    n_c = n_conflict = n_s = 0
    with path.open("w") as f:
        # every mode × every src enable × every dst ready pattern
        for mode, src_en, dst_rdy in itertools.product(k["routes"], range(1 << n), range(1 << n)):
            data = [rng.getrandbits(width) for _ in range(n)]
            sr, de, dd, cf = step(kind, mode, src_en, dst_rdy, data)
            f.write(f"C {mode:x} {src_en:x} {dst_rdy:x} " + " ".join(f"{d:x}" for d in data)
                    + f" {sr:x} {de:x} " + " ".join(f"{d:x}" for d in dd) + f" {int(cf)}\n")
            n_c += 1
            n_conflict += cf
        # every mode × every legal src set × ready patterns, plus a long stall
        # on each dst in turn
        for mode in k["routes"]:
            for src_mask in legal_src_sets(kind, mode):
                stalls = [(100, 0, 0), (50, 0, 0), (15, 0, 0)]
                stalls += [(100, j + 1, 25) for j in range(n)] + [(60, j + 1, 25) for j in range(n)]
                for pct, stall_dst, stall_len in stalls:
                    words, sent, dst = stream_case(kind, mode, src_mask, 20, rng)
                    f.write(f"S {mode:x} {src_mask:x} {pct:x} {stall_dst:x} {stall_len:x}\n")
                    for w, c in zip(words, sent):
                        f.write(f"{len(w):x} {c:x} " + " ".join(f"{v:x}" for v in w) + "\n")
                    for w in dst:
                        f.write(f"{len(w):x} " + " ".join(f"{v:x}" for v in w) + "\n")
                    n_s += 1
        f.write("E\n")
    assert n_conflict > 0 or kind != "iact"
    return path, n_c, n_conflict, n_s


if __name__ == "__main__":
    # 1. Fig. 11: dst enable = OR, src ready = AND; multicast is all-or-nothing
    d = [0x111, 0x222, 0x333, 0x444]
    assert step("iact", 2, 0b0001, 0b1111, d) == (0b0111, 0b0111, [0x111, 0x111, 0x111, 0], False)
    assert step("iact", 2, 0b0001, 0b1101, d) == (0b0010, 0, [0, 0, 0, 0], False)   # dst N stalled
    assert step("iact", 3, 0b1000, 0b0111, d) == (0b1110, 0b0111, [0x444, 0x444, 0x444, 0], False)
    assert step("iact", 2, 0b0011, 0b1111, d)[3] is True                            # both into PE
    print("router step, hand cases: PASS (4/4)")

    # 2. a src without a route is held, not dropped
    assert step("iact", 0, 0b0010, 0b1111, d)[:2] == (0b0001, 0)
    assert step("psum", 0b01, 0b001, 0b111, [1, 2, 3])[:2] == (0b110, 0)
    print("unrouted src held: PASS (2/2)")

    # 3. psum: reading and writing the GLB side at once is legal (disjoint dsts)
    assert 0b011 in legal_src_sets("psum", 0b00)
    sr, de, dd, cf = step("psum", 0b00, 0b011, 0b111, [0xA, 0xB, 0xC])
    assert (de, dd, cf) == (0b011, [0xB, 0xA, 0], False)
    print("psum concurrent streams: PASS (1/1)")

    # 4. the route tables over the 8×2 mesh: each target PE exactly once
    n = 0
    for mode in KINDS["iact"]["routes"]:
        for origin in itertools.product(range(ROWS), range(COLS)):
            got = mesh_delivery("iact", mode, origin)
            assert set(got) == expected_clusters("iact", mode, origin), (mode, origin, got)
            assert all(v == 1 for v in got.values()), (mode, origin, got)
            n += 1
    for mode in KINDS["weight"]["routes"]:
        for origin in itertools.product(range(ROWS), range(COLS)):
            got = mesh_delivery("weight", mode, origin)
            assert set(got) == expected_clusters("weight", mode, origin), (mode, origin, got)
            assert all(v == 1 for v in got.values()), (mode, origin, got)
            n += 1
    print(f"mesh delivery, each PE once: PASS ({n}/{n})")

    # 5. rule (a): same-cycle conflicts. Two GLBs in one mode conflict exactly
    #    when the clusters they reach overlap (independent answer).
    clusters = list(itertools.product(range(ROWS), range(COLS)))
    n = 0
    for kind in ("iact", "weight"):
        for mode in KINDS[kind]["routes"]:
            for o1, o2 in itertools.combinations(clusters, 2):
                overlap = expected_clusters(kind, mode, o1) & expected_clusters(kind, mode, o2)
                try:
                    mesh_walk(kind, mode, [o1, o2])
                    assert not overlap, (kind, mode, o1, o2)
                except RouteConflictError:
                    assert overlap, (kind, mode, o1, o2)
                n += 1
    print(f"two GLBs, conflict iff the clusters overlap: PASS ({n}/{n})")

    # one router, every set of srcs: conflict exactly when legal_src_sets says so
    n = 0
    for kind, k in KINDS.items():
        for mode in k["routes"]:
            legal = set(legal_src_sets(kind, mode))
            for bits in range(1, 1 << len(k["src"])):
                srcs = [(3, 0, s) for i, s in enumerate(k["src"]) if bits >> i & 1]
                try:
                    mesh_walk(kind, mode, srcs)
                    assert bits in legal, (kind, mode, bits)
                except RouteConflictError:
                    assert bits not in legal, (kind, mode, bits)
                except MeshDeadEndError:              # uniform psum modes: the router below
                    assert kind == "psum"             # has in_sel = GLB, no conflict involved
                n += 1
    print(f"one router, conflict iff src set illegal: PASS ({n}/{n})")

    # all GLBs at once in unicast is legal (Fig. 8b); per-router modes work too
    assert len(mesh_walk("iact", 0, clusters)) == ROWS * COLS
    modes = {c: 1 if c[0] < 4 else 0 for c in clusters}          # H above, unicast below
    got = mesh_walk("iact", modes, [(0, 0), (1, 1), (4, 0), (4, 1)])
    assert set(got) == {(0, 0), (0, 1), (1, 0), (1, 1), (4, 0), (4, 1)}
    bad = 0
    for origins in ([(0, 0), (0, 1)], [(1, 0), (1, 1)]):
        try:
            mesh_walk("iact", modes, origins)
        except RouteConflictError:
            bad += 1
    assert bad == 2
    # V multicast always runs to the end of the column: next to H routers it
    # sends data into a router with no route for it
    try:
        mesh_walk("iact", {c: 1 if c[0] < 4 else 2 for c in clusters}, [(4, 0)])
        raise SystemExit("FAIL (dead end not flagged)")
    except MeshDeadEndError:
        pass
    print("mixed modes, full unicast, dead end: PASS (5/5)")

    # 6. rule (b): no loops. Every kind × mode × origin, then all modes together.
    n = dead = 0
    for kind, k in KINDS.items():
        for mode in k["routes"]:
            for c in clusters:
                for src in k["src"]:
                    try:
                        mesh_walk(kind, mode, [(*c, src)])
                    except MeshDeadEndError:          # e.g. psum PE -> S with in_sel = GLB below
                        dead += 1
                    n += 1
    print(f"every mode × origin × src, no loop: PASS ({n}/{n}; {dead} dead ends in uniform psum modes)")
    n = 0
    for kind, k in KINDS.items():
        n += check_no_comb_loop(kind)                            # all modes together
        for mode in k["routes"]:
            n += check_no_comb_loop(kind, mode)
    print(f"ready / enable dependency graphs, no loop: PASS ({n} edges)")

    # the checks do fire: tables that turn data back
    u_turn = {0: {GLB: [S], N: [N], S: [S]}}
    for fn, args, kw in ((check_no_comb_loop, ("iact",), dict(routes=u_turn)),
                         (check_no_comb_loop, ("weight",), dict(routes={0: {H: [H]}})),
                         (mesh_walk, ("iact", 0, [(2, 0, S)], u_turn), {})):
        try:
            fn(*args, **kw)
            raise SystemExit(f"FAIL (no MeshLoopError for {args})")
        except MeshLoopError:
            pass
    print("loop checks fire on bad tables: PASS (3/3)")

    # data both ways between two routers is legal: separate wires, no cycle
    both = {0: {GLB: [S], S: [PE]}, 1: {GLB: [N], N: [PE]}}
    per_row = {c: int(c[0] == 3) for c in clusters}
    assert set(mesh_walk("iact", per_row, [(2, 0), (3, 0)], both)) == {(2, 0), (3, 0)}
    check_no_comb_loop("iact", per_row, both)
    print("both ways between two routers, no error: PASS (2/2)")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    for kind in KINDS:
        p, n_c, n_cf, n_s = write_rtl_vectors(kind, out)
        print(f"wrote {n_c} cycles ({n_cf} illegal) + {n_s} streams -> {p}")
