# command.py
# Python reference for rtl/top/controller.v and rtl/top/eyeriss_top.v (Step 6):
# the layer command (docs/step6-command-fields.md, B42), its checks, and the
# off-chip streams the controller expects.
#
# Command: layer fields (52b) + per cluster fields (37b), shifted in bit 0
# first (scan chain, Eyeriss v1 JSSC 2017 §II-B; one command per layer,
# Eyeriss v2 §II). Field order and widths: LAYER_FIELDS / CLUSTER_FIELDS.
# T, P, W widths are provisional (B24). P is 9b since 2026-12-14 (B53, was 4b,
# layer 47b): FC7 / FC8 need ceil(4096 / 15) = 274 passes.
#
# Role of a cluster on its psum chain (B43): 0 standalone, 1 start, 2 middle,
# 3 end. Checks (Step 6 review, 2026-11-15):
#   - a role other than standalone needs P = 1 (B36)
#   - every mesh column, north to south: start -> middle ... -> end, no gap,
#     no second start, no middle / end outside a chain, no open chain
#   - W <= 384 (B23)
#   - tiles split along M (B46): M % T == 0, m0 = M / T <= 32
#   - the command fields the RTL derives from the role agree with the scenario
#     (psum mode, bias run, psum read, output entries), chain length == used rows
#
# Streams (B44): every iact bank gets, per tile and pass, one length beat
# {0, len} and then its stream; weights, bias and outputs as in Step 4 / 5,
# tile after tile. Every tile re-sends the iacts (B46 (a)).
#
# Records: every Step 4 cluster layer (as a 1×1 mesh), every Step 5 mesh
# scenario (T = 1), and T >= 2 layers on one cluster, split along M, each tile
# with its own bias.
# write_vectors(): tb/top/top_conv_tb.v

import random
from pathlib import Path

import cluster as C
import mesh as Mh
from glb import IACT, PSUM, LEN_W
from noc_local import deliver
from pe_load import KINDS

MODE_INT8 = 2
LAYER_FIELDS = [("isp", 1), ("wsp", 1), ("c0u", 5), ("c0s", 5), ("n_segment", 4),
                ("m0", 6), ("mode", 2), ("sgn", 1), ("P", 9), ("T", 8), ("W", 9), ("bias_en", 1)]
CLUSTER_FIELDS = [("listen", 2, 12), ("imode", 2, 3), ("wmode", 1, 3), ("chain", 2, 1), ("role", 2, 1)]
G_W = sum(w for _, w in LAYER_FIELDS)
C_W = sum(w * n for _, w, n in CLUSTER_FIELDS)
assert (G_W, C_W) == (52, 37)

ALONE, START, MID, END = range(4)
ROLE_NAMES = ("standalone", "start", "middle", "end")
PMODE_OF_ROLE = {ALONE: 0b00, START: 0b10, MID: 0b11, END: 0b01}
ROLE_OF_PMODE = {v: k for k, v in PMODE_OF_ROLE.items()}
M0_MAX = 32                                    # psum SPad 32 entries (Fig. 17)


class CommandError(ValueError):
    """A layer the command cannot express, or a scenario that disagrees with it."""


def _need(cond, msg):
    if not cond:
        raise CommandError(msg)


# -----------------------------------------------------------------------------
# records
# -----------------------------------------------------------------------------
def from_mesh(sc, dims):
    """A Step 5 mesh scenario (T = 1)."""
    cls = sc["clusters"]
    tile = dict(passes=sc["passes"], bias=[c["bias"] for c in cls], out=[c["out"] for c in cls])
    return dict(name=sc["name"], dims=dims, clusters=cls, tiles=[tile], M=cls[0]["M"])


def _cluster_dict(v):
    c = v["cfg"]
    return dict(isp=c["i_sparse"], idcw=c["i_dcw"], wsp=c["w_sparse"], wdcw=c["w_dcw"], c0u=c["c0u"],
                c0s=c["c0s"], n_segment=c["n_segment"], M=c["M"], sgn=c["iact_signed"], listen=c["listen"],
                chain=c["chain"], imode=[0] * 3, wmode=[0] * 3, pmode=[0] * 4, bias_en=c["bias_en"],
                do_bias=1, psum_rd=1, psum_wr=int(c["P"] > 1), entries=c["entries"], R=c["R"])


def _tile(v):
    return dict(passes=[[(p["w_streams"], p["i_streams"])] for p in v["passes"]], bias=[v["bias"]], out=[v["out"]])


def from_cluster(name, L):
    """A Step 4 cluster layer as a 1×1 mesh (T = 1)."""
    v = C.build(L)
    return dict(name=name, dims=(1, 1), clusters=[_cluster_dict(v)], tiles=[_tile(v)], M=L["M"])


def tiled(name, L, T):
    """One cluster layer split along M into T tiles (B46 (a)): tile t computes
    output channels t*M/T .. (t+1)*M/T - 1 with their weights and bias; the
    iacts are the same in every tile and are sent again."""
    M = L["M"]
    _need(M % T == 0, f"{name}: M = {M} is not a multiple of T = {T}")
    m0 = M // T
    _need(m0 <= M0_MAX, f"{name}: m0 = {m0} > {M0_MAX}")
    tiles, cl = [], None
    for t in range(T):
        ms = range(t * m0, (t + 1) * m0)
        Lt = dict(L, M=m0, W=[L["W"][m] for m in ms], bias=[L["bias"][m] for m in ms] if L["bias"] else None)
        v = C.build(Lt)
        c = _cluster_dict(v)
        _need(cl is None or all(c[k] == cl[k] for k in cl), f"{name}: tile {t} needs another config")
        cl = c
        tiles.append(_tile(v))
    # the tiles together are the whole layer: conv2d over all M
    U = L.get("U", 1)
    ref = Mh.conv2d(L["x"], L["W"], U, bias=L["bias"], layer=name)
    F = (L["Wd"] - L["S"]) // U + 1
    for t, tl in enumerate(tiles):
        for j in range(C.COLS):
            want = Mh.out_entries([ref[m][j] for m in range(t * m0, (t + 1) * m0)], m0, F)
            _need(tl["out"][0][j] == want, f"{name}: tile {t} column {j} is not the slice of the whole layer")
    return dict(name=name, dims=(1, 1), clusters=[cl], tiles=tiles, M=M)


# -----------------------------------------------------------------------------
# command
# -----------------------------------------------------------------------------
def role_of(c):
    pm = set(c["pmode"])
    _need(len(pm) == 1, f"psum modes differ inside a cluster: {c['pmode']}")
    pm = pm.pop()
    _need(pm in ROLE_OF_PMODE, f"psum mode {pm:02b}")
    return ROLE_OF_PMODE[pm]


def check_roles(roles, dims, P):
    """roles[k], cluster k = r*cols + c, r = 0 north."""
    rows, cols = dims
    for k, ro in enumerate(roles):
        _need(ro == ALONE or P == 1, f"cluster {k}: role {ROLE_NAMES[ro]} needs P = 1 (B36), P = {P}")
    for c in range(cols):
        inside = False
        for r in range(rows):
            ro = roles[r * cols + c]
            where = f"column {c}, row {r}"
            if not inside:
                _need(ro in (ALONE, START), f"{where}: {ROLE_NAMES[ro]} outside a chain")
                inside = ro == START
            else:
                _need(ro in (MID, END), f"{where}: {ROLE_NAMES[ro]} inside a chain (second start / gap)")
                inside = ro == MID
        _need(not inside, f"column {c}: chain without an end")


def weight_packets(beats, sparse, m0):
    """Number of weight packets in the beats a PE receives (pe_load format)."""
    k, n, pos = KINDS["weight"], 0, 0
    while pos < len(beats):
        hdr = beats[pos]
        pkt_n_segment, n_entry = hdr & ((1 << k["nsegment_w"]) - 1), (hdr >> k["nsegment_w"]) & ((1 << k["nentry_w"]) - 1)
        # sparse: header + address beats + one entry per beat; dense: ceil(m0 / 3) beats per column
        pos += 1 + (-(-pkt_n_segment // k["apb"]) + n_entry if sparse else pkt_n_segment * -(-m0 // 3))
        n += 1
    _need(pos == len(beats), "weight beats end inside a packet")
    return n


def check_weight_packets(rec):
    """Every pass, every used PE (row < chain length) gets exactly one weight
    packet, the others none (B45). Weight plane r feeds PE row r; a cluster also
    gets the other column's stream when both weight routers of the plane are in
    H multicast (noc_router weight routes: 1 = GLB -> PE + H, H -> PE)."""
    rows, cols = rec["dims"]
    cls = rec["clusters"]
    for t, tl in enumerate(rec["tiles"]):
        for q, pc in enumerate(tl["passes"]):
            for k, c in enumerate(cls):
                r_, c_ = divmod(k, cols)
                other = r_ * cols + (cols - 1 - c_) if cols == 2 else None
                for plane in range(3):
                    arriving = [pc[k][0][plane]]
                    if other is not None and c["wmode"][plane] == 1 and cls[other]["wmode"][plane] == 1:
                        arriving.append(pc[other][0][plane])
                    n = [0] * 4
                    for s in arriving:
                        for j, beats in enumerate(deliver([s], [0] * 4, 4)):
                            n[j] += weight_packets(beats, c["wsp"], c["M"])
                    want = [1 if plane < c["chain"][j] else 0 for j in range(4)]
                    _need(n == want, f"tile {t} pass {q} cluster {k} PE row {plane}: weight packets {n}, expected {want}")


def fields(rec):
    """Command field values of a record, after every check."""
    cls, tiles = rec["clusters"], rec["tiles"]
    T, P = len(tiles), len(tiles[0]["passes"])
    _need(all(len(t["passes"]) == P for t in tiles), "tiles with different pass counts")
    c0 = cls[0]
    for key in ("isp", "idcw", "wsp", "wdcw", "c0u", "c0s", "n_segment", "M", "sgn", "entries"):
        _need(all(c[key] == c0[key] for c in cls), f"{key} differs between clusters")
    # dense iacts: one iact per entry, so the entries per segment are C0U; the
    # PE takes both from c0u (no separate field, 2026-12-02)
    _need(c0["isp"] or c0["idcw"] == c0["c0u"], f"dense iact entries per segment {c0['idcw']} != c0u {c0['c0u']}")
    # dense weights: a column of m0 weights takes ceil(m0 / 2) entries (SIMD = 2,
    # §IV-B); the PE derives it from m0 (no separate field, 2026-12-02)
    _need(c0["wsp"] or c0["wdcw"] == -(-c0["M"] // 2), f"dense weight entries per column {c0['wdcw']} != ceil(m0 / 2)")
    W, m0 = c0["entries"], c0["M"]
    _need(1 <= W <= PSUM["depth"], f"W = {W} must be 1..{PSUM['depth']} (B23)")
    _need(rec["M"] % T == 0 and rec["M"] // T == m0, f"M = {rec['M']}, T = {T}, m0 = {m0}: M must be T * m0")
    _need(m0 <= M0_MAX, f"m0 = {m0} > {M0_MAX}")
    roles = [role_of(c) for c in cls]
    check_roles(roles, rec["dims"], P)
    check_weight_packets(rec)
    readers = [k for k, ro in enumerate(roles) if ro in (ALONE, START)]
    bias_en = {cls[k]["bias_en"] for k in readers}
    _need(len(bias_en) == 1, f"bias_en differs between the clusters that write a bias: {bias_en}")
    bias_en = bias_en.pop()
    for k, (c, ro) in enumerate(zip(cls, roles)):
        reads = ro in (ALONE, START)
        _need(c["do_bias"] == reads and c["psum_rd"] == reads, f"cluster {k}: bias run / psum read vs role")
        _need(c["psum_wr"] == (reads and P > 1), f"cluster {k}: psum write runs vs role and P")
        _need(len(set(c["chain"])) == 1 and c["chain"][0] == c["R"], f"cluster {k}: chain {c['chain']} vs R {c['R']}")
        for t, tl in enumerate(tiles):
            n_out = W if ro in (ALONE, END) else 0
            _need([len(o) for o in tl["out"][k]] == [n_out] * 4, f"cluster {k} tile {t}: outputs vs role")
            n_b = W if reads and bias_en else 0
            _need([len(b) for b in tl["bias"][k]] == [n_b] * 4, f"cluster {k} tile {t}: bias entries vs role")
            for q, pc in enumerate(tl["passes"]):
                for s in pc[k][1]:
                    _need(len(s) <= IACT["depth"] and len(s) < 1 << LEN_W, f"iact stream of {len(s)} entries")
    lay = dict(isp=c0["isp"], wsp=c0["wsp"], c0u=c0["c0u"], c0s=c0["c0s"],
               n_segment=c0["n_segment"], m0=m0, mode=MODE_INT8, sgn=c0["sgn"], P=P, T=T, W=W, bias_en=bias_en)
    per = [dict(listen=c["listen"], imode=c["imode"], wmode=c["wmode"], chain=[c["chain"][0]], role=[ro])
           for c, ro in zip(cls, roles)]
    return lay, per


def encode(lay, per):
    """Command bits as an int, bit 0 shifted in first."""
    v, pos = 0, 0
    for name, w in LAYER_FIELDS:
        _need(0 <= lay[name] < 1 << w, f"{name} = {lay[name]} does not fit {w}b")
        v |= lay[name] << pos
        pos += w
    for c in per:
        for name, w, n in CLUSTER_FIELDS:
            vals = c[name]
            _need(len(vals) == n, name)
            for x in vals:
                _need(0 <= x < 1 << w, f"{name} = {x} does not fit {w}b")
                v |= x << pos
                pos += w
    assert pos == G_W + len(per) * C_W
    return v, pos


def decode(v, n_cl):
    """Inverse of encode (self check)."""
    pos, lay, per = 0, {}, []
    for name, w in LAYER_FIELDS:
        lay[name] = v >> pos & ((1 << w) - 1)
        pos += w
    for _ in range(n_cl):
        c = {}
        for name, w, n in CLUSTER_FIELDS:
            c[name] = [v >> (pos + i * w) & ((1 << w) - 1) for i in range(n)]
            pos += w * n
        per.append(c)
    return lay, per


def streams(rec, len_beats=True):
    """Whole-layer off-chip streams per cluster: 10 input ports (0-2 iact, 3-5
    weight, 6-9 bias) and 4 output ports. The weight ports are lists of
    per-pass chunks (B45: the DMA sends one pass per controller request)."""
    n = len(rec["clusters"])
    ins = [[[] for _ in range(10)] for _ in range(n)]
    outs = [[[] for _ in range(4)] for _ in range(n)]
    for tl in rec["tiles"]:
        for k in range(n):
            for b in range(4):
                ins[k][6 + b] += tl["bias"][k][b]
                outs[k][b] += tl["out"][k][b]
        for pc in tl["passes"]:
            for k, (w_s, i_s) in enumerate(pc):
                for r in range(3):
                    ins[k][3 + r].append(list(w_s[r]))        # one chunk per pass
                    ins[k][r] += ([len(i_s[r])] if len_beats else []) + i_s[r]
    return ins, outs


# -----------------------------------------------------------------------------
# tb/top/top_conv_tb.v vectors (hex):
#   L <n clusters> <command bits> <T> <P> <reset before this layer: 1 / 0>
#   C <command, hex>
#   per cluster: 10 lines input stream (0-2 iact, 3-5 weight, 6-9 bias) <n> <beats>;
#                each weight line is followed by <n passes> <beats of each pass>
#                (the TB's DMA sends one pass per rising edge of weight_req)
#   per cluster: 4 lines expected output per psum bank <n> <entries>
#   E
# -----------------------------------------------------------------------------
def write_vectors(recs, path, tweak=None, reset_each=True):
    """reset_each = False: reset only before the first layer; every later
    layer is scanned in while the controller is idle after the previous one."""
    with Path(path).open("w") as f:
        for n_rec, rec in enumerate(recs):
            lay, per = fields(rec)
            if tweak:
                tweak(rec, lay, per)
            v, nb = encode(lay, per)
            assert decode(v, len(per)) == (lay, per)
            ins, outs = streams(rec)
            if tweak and "streams" in rec:
                rec["streams"](ins, outs)
            rs = int(reset_each or n_rec == 0)
            f.write(f"L {len(per):x} {nb:x} {lay['T']:x} {lay['P']:x} {rs:x}\nC {v:x}\n")
            for per_cl in ins:
                for i_p, s in enumerate(per_cl):
                    if 3 <= i_p < 6:                          # weight: chunks per pass
                        flat = [w for ch in s for w in ch]
                        f.write(f"{len(flat):x} " + " ".join(f"{w:x}" for w in flat) + "\n")
                        f.write(f"{len(s):x} " + " ".join(f"{len(ch):x}" for ch in s) + "\n")
                    else:
                        f.write(f"{len(s):x} " + " ".join(f"{w:x}" for w in s) + "\n")
            for per_cl in outs:
                for s in per_cl:
                    f.write(f"{len(s):x} " + " ".join(f"{w:x}" for w in s) + "\n")
        f.write("E\n")
    return Path(path)


# -----------------------------------------------------------------------------
# scenarios
# -----------------------------------------------------------------------------
def tiled_layers(seed=3):
    rng = random.Random(seed)
    # T = 2: sparse, P = 2 (C = 4, C0 = 2), M = 16 -> m0 = 8; T = 3: dense, R = 2, M = 24 -> m0 = 8
    a = C.layer(rng, 4, 16, 6, 6, 3, 3, 2, False, False, True, 0.5)
    b = C.layer(rng, 4, 24, 5, 6, 2, 3, 2, True, True, False, 0.3)
    return [tiled("T=2 sparse P=2", a, 2), tiled("T=3 dense R=2 P=2", b, 3)]


def records_1x1():
    names = ("cluster dense", "cluster sparse", "cluster R=2")
    return [from_cluster(n, L) for n, L in zip(names, C.step4_layers())] + tiled_layers()


def p16_record(seed=16):
    """One cluster, P = 16 (B53): sparse, C = 80, C0 = 5, M = 8, H = W = 6, R = S = 3, bias."""
    rng = random.Random(seed)
    L = C.layer(rng, 80, 8, 6, 6, 3, 3, 5, False, False, False, 0.5)
    return from_cluster("P=16 sparse C=80 C0=5", L)


def _fits_old_p(P):
    return P < 1 << 4                               # the 4b field before B53


def records(tag):
    if tag == "1x1":
        return records_1x1()
    fn, dims = {"2x1": (Mh.scenarios, (2, 1)), "1x2": (Mh.scenarios_1x2, (1, 2)),
                "8x2": (Mh.scenarios_8x2, (8, 2))}[tag]
    return [from_mesh(s, dims) for s in fn()]


def _expect_reject(fn, *args):
    try:
        fn(*args)
    except CommandError:
        return 1
    raise SystemExit(f"FAIL: {fn.__name__}{args} accepted")


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    total = 0
    for tag in ("1x1", "2x1", "1x2", "8x2"):
        recs = records(tag)
        for rec in recs:
            lay, per = fields(rec)
            v, nb = encode(lay, per)
            assert decode(v, len(per)) == (lay, per)
            print(f"{tag} {rec['name']}: T={lay['T']} P={lay['P']} W={lay['W']} m0={lay['m0']}, "
                  f"roles {''.join(str(c['role'][0]) for c in per)}, {nb} command bits: checks PASS")
            total += 1
        print("wrote", write_vectors(recs, out / f"top_{tag}_vectors.hex"))
        if tag in ("2x1", "1x2", "8x2"):                    # one file per scenario
            for rec in recs:
                short = rec["name"].split(" ")[0].replace("+", "_")
                write_vectors([rec], out / f"top_{tag}_{short}_vectors.hex")
    print(f"{total} records")

    # the checks reject bad commands
    n = 0
    n += _expect_reject(check_roles, [START, END], (2, 1), 2)              # chain with P = 2
    n += _expect_reject(check_roles, [MID, END], (2, 1), 1)                # no start
    n += _expect_reject(check_roles, [START, ALONE], (2, 1), 1)            # gap
    n += _expect_reject(check_roles, [START, START, END], (3, 1), 1)       # second start
    n += _expect_reject(check_roles, [START, MID], (2, 1), 1)              # no end
    n += _expect_reject(check_roles, [END, ALONE], (2, 1), 1)              # end alone
    n += _expect_reject(check_roles, [START, ALONE, ALONE, END], (2, 2), 1)  # chain across columns
    check_roles([START, ALONE, MID, ALONE, END, ALONE], (3, 2), 1)
    check_roles([ALONE, ALONE], (2, 1), 2)
    rng = random.Random(9)
    L = C.layer(rng, 4, 8, 6, 6, 3, 3, 2, True, True, False, 0.3)
    n += _expect_reject(tiled, "M % T", L, 3)                               # 8 not a multiple of 3
    L = C.layer(rng, 2, 66, 6, 6, 3, 3, 2, True, True, False, 0.3)
    n += _expect_reject(tiled, "m0 > 32", L, 2)                             # m0 = 33
    big = from_cluster("W", C.step4_layers()[0])
    big["clusters"][0] = dict(big["clusters"][0], entries=385)
    n += _expect_reject(fields, big)                                        # W = 385
    dup = from_cluster("dup", C.step4_layers()[0])                          # a weight packet sent twice
    w0 = dup["tiles"][0]["passes"][1][0][0]
    w0[0] += list(w0[0])
    n += _expect_reject(fields, dup)
    print(f"bad commands rejected (roles, P, M % T, m0, W, weight packets per PE): PASS ({n}/{n})")

    # mutation stimulus: top_conv_tb must FAIL on each
    def bad_T(rec, lay, per):           # T one too small: the second tile's outputs never come
        lay["T"] -= 1

    def bad_role(rec, lay, per):        # 8d chain: the end cluster set to middle, its outputs go south
        per[1]["role"] = [MID]

    def bad_len(rec, lay, per):         # pass 0 of tile 0: bank 0's length beat one short
        def f(ins, outs):
            assert ins[0][0][0] > 0
            ins[0][0][0] -= 1
        rec["streams"] = f
    def bad_bcast(rec, lay, per):      # 9c: cluster (5, 1)'s plane-0 iact router left in unicast
        per[5 * 2 + 1]["imode"][0] = Mh.UNI

    def bad_chain(rec, lay, per):      # R=11 chain: the second cluster of chain 0 set to end (sends to its GLB)
        assert per[1 * 2 + 0]["role"] == [MID]
        per[1 * 2 + 0]["role"] = [END]
    r8 = records("8x2")
    print("wrote", write_vectors([r8[0]], out / "top_8x2_bad_bcast_vectors.hex", bad_bcast))
    print("wrote", write_vectors([r8[2]], out / "top_8x2_bad_chain_vectors.hex", bad_chain))
    # layers back to back, no reset in between (scan while idle)
    r1 = records_1x1()
    print("wrote", write_vectors([r1[0], r1[3], r1[2], r1[4]], out / "top_1x1_noreset_vectors.hex", reset_each=False))
    print("wrote", write_vectors(records("2x1"), out / "top_2x1_noreset_vectors.hex", reset_each=False))
    # P >= 16 on one cluster (B53, P field 9b): C = 80 in passes of C0 = 5, so
    # P = 16 does not fit the old 4b field
    p16 = p16_record()
    lay, per = fields(p16)
    v, nb = encode(lay, per)
    assert lay["P"] == 16 and decode(v, 1)[0]["P"] == 16
    _need(not _fits_old_p(lay["P"]), "P = 16 must not fit 4b")
    print(f"1x1 {p16['name']}: P={lay['P']}, {nb} command bits: checks PASS")
    print("wrote", write_vectors([p16], out / "top_1x1_p16_vectors.hex"))

    def p_4b(rec, lay, per):            # P cut to the old 4b field: 16 -> 0, top_conv_tb must FAIL
        lay["P"] &= 0xF
    print("wrote", write_vectors([p16_record()], out / "top_1x1_p16_bad_P4_vectors.hex", p_4b))
    t2 = records_1x1()[3]
    print("wrote", write_vectors([t2], out / "top_1x1_bad_T_vectors.hex", bad_T))
    print("wrote", write_vectors([records("2x1")[1]], out / "top_2x1_bad_role_vectors.hex", bad_role))
    print("wrote", write_vectors([records_1x1()[3]], out / "top_1x1_bad_len_vectors.hex", bad_len))
