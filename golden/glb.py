# glb.py
# Python reference for the GLB cluster: rtl/glb/glb_mem.v, glb_agen.v, glb_bank.v,
# glb_cluster.v.
#
# From Eyeriss v2 §II, §III-C, Table II:
#   one GLB cluster = 3 iact banks of 1.5 kB + 4 psum banks of 1.875 kB; each
#   bank pairs with one router port, which reads / writes the bank or off-chip
#   I/O; iacts from off-chip are stored or passed straight to the router;
#   psums out of the PE cluster are stored, the final outputs skip the GLB;
#   weights are not stored, they pass through to the weight routers (§III-C-2).
#
# Not in the paper, decided with the user (2026-11-07,
# docs/baseline-deviations.md):
#   entry    iact 512×24b, psum 384×40b: one router port beat per entry
#   address {base, len, stride, repeat}: `repeat` passes of `len` consecutive
#           addresses, pass k starts at base + k*stride. len = 0 or repeat = 0:
#           no run. The field widths are parameters.
#   conflict  same-cycle read and write of one address is forbidden: config has
#           to prevent it. The RTL must not rely on what the read returns, so
#           glb_mem returns X in simulation; the TB asserts it does not happen.
#   bypass  one static bit per bank:
#           iact: off-chip in -> router, the bank does nothing
#           psum: router -> off-chip out (40b as is), the read side still works,
#                 so a last pass can read stored psums and send outputs off-chip
#   a beat with nowhere to go is held (ready = 0), never dropped.
#
# Pass counter (psum banks, B22 / B25 / U13, decided 2026-11-14). cfg passes = P
# >= 1 turns it on (P = 0: the static bypass bit above, kept for the unit
# phases). One output tile = P passes and P write runs into the bank:
#   write run 0      bias: from off-chip (bias_en = 1) or zeros made by the bank
#                    (bias_en = 0, nothing comes from off-chip)
#   write runs 1..P-1  router -> bank (psums of passes 0..P-2)
#   after run P-1    the last pass: router -> off-chip, nothing written
# The bank counts write runs. When all P are done the tile is "done": router
# beats go off-chip, and the next write start begins a new tile (bias again).
# The controller has to start the next tile only after the last pass has
# drained. Read run r of a tile must read what write run r wrote: simulation
# flags any read of an address that this tile's run r has not written yet.
#
# write_rtl_vectors(): vectors for tb/unit/glb_agen_tb.v, glb_mem_tb.v, glb_tb.v

import random
from pathlib import Path

IACT = dict(depth=512, width=24, name="iact")
PSUM = dict(depth=384, width=40, name="psum")
WEIGHT_WIDTH = 24
N_IACT, N_PSUM, N_WEIGHT = 3, 4, 3
ADDR_W, LEN_W, STRIDE_W, REPEAT_W = 9, 10, 9, 8     # default field widths, provisional (U9)
PSUMS_PER_ENTRY = 2                                   # 40b psum entry = two 20b psums
PASS_W = 9                                           # passes per tile field, provisional (B53: 4b -> 9b)
PSUM_LANE_W = 20


class GLBConfigError(ValueError):
    """Address generator fields out of range."""


def check_agen(depth, base, length, stride, repeat):
    """Fields fit their widths and every address is inside the bank."""
    for name, v, w in (("base", base, ADDR_W), ("len", length, LEN_W),
                       ("stride", stride, STRIDE_W), ("repeat", repeat, REPEAT_W)):
        if not 0 <= v < 1 << w:
            raise GLBConfigError(f"{name} = {v} does not fit {w}b")
    if length and repeat and base + (repeat - 1) * stride + length > depth:
        raise GLBConfigError(f"last address {base + (repeat - 1) * stride + length - 1} >= depth {depth}")


def check_psum_tile(psums_per_bank):
    """A tile's psums must fit the psum banks: psums cannot leave the GLB until
    the last pass (§II; a psum bank has no path to off-chip, B19).
    psums_per_bank: psums each psum bank holds between passes (<= 4 banks)."""
    if len(psums_per_bank) > N_PSUM:
        raise GLBConfigError(f"{len(psums_per_bank)} psum banks > {N_PSUM}")
    for i, n in enumerate(psums_per_bank):
        entries = -(-n // PSUMS_PER_ENTRY)
        if entries > PSUM["depth"]:
            raise GLBConfigError(f"psum bank {i}: {n} psums = {entries} entries > {PSUM['depth']}")


def bias_entries(bias, m0, n_pos):
    """Bias write stream in psum storage order (pe_psum output order): for each
    output position, ceil(m0/2) entries, entry k = {bias[2k+1], bias[2k]} (lane 0
    in [19:0]). For an odd m0 the unused lane is 0."""
    mask = (1 << PSUM_LANE_W) - 1
    b = list(bias) + [0] * (m0 % 2)
    pairs = [(b[2 * k] & mask) | ((b[2 * k + 1] & mask) << PSUM_LANE_W) for k in range(len(b) // 2)]
    return pairs * n_pos


def agen_addrs(base, length, stride, repeat):
    """Addresses of one run, in order."""
    return [base + k * stride + i for k in range(repeat) for i in range(length)]


class Bank:
    """One bank: memory contents carried between phases."""

    def __init__(self, kind, rng):
        self.kind, self.rng = kind, rng
        self.depth, self.width = kind["depth"], kind["width"]
        self.mem = {}
        # pass counter (P >= 1 only)
        self.done = True             # between tiles: the next write start is a bias run
        self.k = 0                   # write runs done in this tile
        self.tile = 0
        self.rd_run = 0
        self.tag = {}                # address -> (tile, write run) that wrote it

    def beats(self, n):
        return [self.rng.getrandbits(self.width) for _ in range(n)]

    def phase(self, wr=None, rd=None, n_in=None, bypass=0, pct=100, collide=False,
              passes=0, bias_en=1, bias=None, n_bias=0, stale=False, ipct=None):
        """wr, rd: (base, len, stride, repeat) or None = not started. n_in: beats
        offered on the in port (default: what the write run takes).
        passes >= 1: pass counter mode (psum), see the header; bias: the bias
        entries for a bias run, n_bias: bias beats offered otherwise (held).
        stale: this phase reads ahead of the bias run on purpose."""
        if passes:
            return self._counter_phase(wr, rd, n_in, pct, passes, bias_en, bias, n_bias, stale, ipct)
        wr_f = wr or (0, 0, 0, 0)
        rd_f = rd or (0, 0, 0, 0)
        check_agen(self.depth, *wr_f)
        check_agen(self.depth, *rd_f)
        wa = agen_addrs(*wr_f) if wr else []
        ra = agen_addrs(*rd_f) if rd else []
        n_in = len(wa) if n_in is None else n_in
        data = self.beats(n_in)
        rt, oc, n_sent = [], [], 0
        if bypass and self.kind is IACT:            # off-chip in -> router, bank idle
            rt, n_sent, wa, ra = data, n_in, [], []
        elif bypass:                                # router -> off-chip; reads still run
            oc, n_sent, wa = data, n_in, []
        else:
            n_sent = min(n_in, len(wa))
        assert collide or not (set(wa[:n_sent]) & set(ra)), "read and write overlap"
        missing = [a for a in ra if a not in self.mem and a not in wa]
        assert not missing, f"read of unwritten address {missing[0]}"
        before = dict(self.mem)
        if not bypass or self.kind is PSUM:
            for a, v in zip(wa, data):
                self.mem[a] = v
        if ra:
            src = self.mem if collide else before
            rt = [src[a] for a in ra]
        return _ph(bypass=bypass, wr=wr_f, rd=rd_f, wgo=int(wr is not None), rgo=int(rd is not None),
                   pct=pct, collide=int(collide), data=data, n_sent=n_sent, rt=rt, oc=oc)

    def frames(self, n):
        """n iact entries made of whole frames (routing beat {count, mask} +
        count >= 1 beats, B29): glb_bank checks the frame boundary in LEN_HDR
        mode. n = 1 cannot be framed."""
        assert n != 1
        out = []
        while len(out) < n:
            left = n - len(out)
            k = self.rng.randint(1, min(left - 1, 20))
            if left - 1 - k == 1:                         # never leave a single beat
                k += 1 if k < left - 1 else -1
            out.append(k << 12 | self.rng.getrandbits(12))
            out += self.beats(k)
        assert len(out) == n
        return out

    def len_phase(self, wr=None, rd=None, n=None, n_extra=0, pct=100):
        """LEN_HDR = 1 (iact, B44): wr = (base, stride, repeat) and n = the length
        the length beat carries; the stream is [n] + the entries. rd = (base,
        stride, repeat): the read uses the n of the last write run. Not both in
        one phase (the read takes the length when it starts). The cfg len fields
        get random values: the bank must ignore them."""
        assert self.kind is IACT and not (wr and rd)
        junk = self.rng.randint(0, 1023)
        wr_f, rd_f = (0, junk, 0, 0), (0, junk, 0, 0)
        data, n_sent, rt = [], 0, []
        if wr:
            base, stride, rep = wr
            check_agen(self.depth, base, n, stride, rep)
            wa = agen_addrs(base, n, stride, rep)
            entries = self.frames(len(wa))
            data = [n] + entries + self.beats(n_extra)
            n_sent = 1 + len(wa)
            for a_, v in zip(wa, entries):
                self.mem[a_] = v
            self.rec_len = n
            wr_f = (base, junk, stride, rep)
        elif n_extra:
            data = self.beats(n_extra)                  # no write started: held
        if rd:
            base, stride, rep = rd
            ra = agen_addrs(base, self.rec_len, stride, rep)
            assert all(a_ in self.mem for a_ in ra), "read of unwritten address"
            rt = [self.mem[a_] for a_ in ra]
            rd_f = (base, junk, stride, rep)
        return _ph(wr=wr_f, rd=rd_f, wgo=int(wr is not None), rgo=int(rd is not None), pct=pct,
                   data=data, n_sent=n_sent, rt=rt)

    def _counter_phase(self, wr, rd, n_in, pct, passes, bias_en, bias, n_bias, stale, ipct):
        assert self.kind is PSUM
        wr_f, rd_f = wr or (0, 0, 0, 0), rd or (0, 0, 0, 0)
        check_agen(self.depth, *wr_f)
        check_agen(self.depth, *rd_f)
        if not 1 <= passes < 1 << PASS_W:
            raise GLBConfigError(f"passes = {passes} does not fit {PASS_W}b")
        wa = agen_addrs(*wr_f) if wr else []
        ra = agen_addrs(*rd_f) if rd else []
        before = dict(self.mem)
        n_in = 0 if n_in is None else n_in
        data, bias_in = self.beats(n_in), []
        n_sent = n_btaken = 0
        oc, rt = [], []

        if wr:                                       # a write run starts
            bias_run = self.done
            if bias_run:
                self.done, self.k = False, 0
                self.tile += 1
                self.rd_run = 0
                entries = list(bias) if bias_en else [0] * len(wa)
                assert len(entries) == len(wa), "bias stream must cover the write run"
                bias_in, n_btaken = (entries, len(wa)) if bias_en else (self.beats(n_bias), 0)
            else:                                    # router run k: router beats go in
                assert n_in >= len(wa), "a router run must get all its beats"
                entries, n_sent = data, len(wa)
                bias_in = self.beats(n_bias)
            assert stale or not (set(wa) & set(ra)), "read and write overlap"
            for a, v in zip(wa, entries):
                self.mem[a] = v
                self.tag[a] = (self.tile, self.k)
            self.k += 1
            if self.k == passes:
                self.done = True
        else:
            bias_in = self.beats(n_bias)
            if self.done:                            # last pass: router -> off-chip
                oc, n_sent = data, n_in
        if ra:
            if not stale:
                bad = [a for a in ra if self.tag.get(a) != (self.tile, self.rd_run)]
                assert not bad, f"read run {self.rd_run} of address {bad[0]} before it is written"
                rt = [before[a] for a in ra]
            else:
                rt = [0] * len(ra)                   # not compared
            self.rd_run += 1
        return _ph(wr=wr_f, rd=rd_f, wgo=int(wr is not None), rgo=int(rd is not None), pct=pct,
                   data=data, n_sent=n_sent, rt=rt, oc=oc, passes=passes, bias_en=bias_en,
                   stale=int(stale), ipct=ipct, bias=bias_in, n_btaken=n_btaken)


def _ph(**kw):
    p = dict(bypass=0, wr=(0, 0, 0, 0), rd=(0, 0, 0, 0), wgo=0, rgo=0, pct=100, collide=0,
             data=[], n_sent=0, rt=[], oc=[], passes=0, bias_en=0, stale=0, ipct=None,
             bias=[], n_btaken=0)
    p.update(kw)
    if p["ipct"] is None:
        p["ipct"] = 100 if p["pct"] == 100 else 75
    return p


def weight_phase(rng, n, pct):
    data = [rng.getrandbits(WEIGHT_WIDTH) for _ in range(n)]
    return _ph(pct=pct, data=data, n_sent=n, rt=data)


IDLE = _ph()


def tile_flow(b, rng, passes, bias_en, n_tiles=2, m0=None, n_pos=None, base=None):
    """Phases of one layer in pass counter mode: per tile a bias run, then for
    each pass a read run (to the bottom PE) and the psums coming back (write
    run, or off-chip on the last pass). Tiles 0 and 1 use the same region, so a
    bias that is not rewritten shows. Router / bias beats are also offered when
    they must be held."""
    m0 = m0 or rng.randint(1, 32)
    n_pos = n_pos or rng.randint(1, 6)
    w = -(-m0 // 2) * n_pos
    out = []
    for t in range(n_tiles):
        start = base if base is not None else 0
        if t >= 2:
            start += w
        region = (start, w, 0, 1)
        pct = rng.choice([100, 50, 15])
        bias = [rng.randint(-(1 << 19), (1 << 19) - 1) for _ in range(m0)]
        # router beats offered during the bias run are held; with P = 1 the tile
        # is done right after it and they would legally go off-chip, so none then
        out.append(b.phase(wr=region, n_in=3 if passes > 1 else 0, passes=passes, bias_en=bias_en, pct=pct,
                           bias=bias_entries(bias, m0, n_pos) if bias_en else None, n_bias=3))
        for j in range(passes):
            out.append(b.phase(rd=region, passes=passes, bias_en=bias_en, pct=rng.choice([100, 50, 15]),
                               n_bias=2))
            last = j == passes - 1
            out.append(b.phase(wr=None if last else region, n_in=w, passes=passes, bias_en=bias_en,
                               pct=rng.choice([100, 50, 15]), n_bias=2))
    return out


def bank_scenario(kind, rng):
    """Directed phases, then random ones. Each covers one behaviour."""
    b = Bank(kind, rng)
    d = b.depth
    out = [
        b.phase(wr=(0, d, 0, 1)),                                   # fill every entry
        b.phase(rd=(0, d, 0, 1)),                                   # read every entry
        b.phase(wr=(d - 1, 1, 0, 1)),                               # last address
        b.phase(rd=(d - 1, 1, 0, 1), pct=50),
        b.phase(rd=(10, 7, 0, 3), pct=50),                          # stride 0: read a segment again
        b.phase(rd=(0, 5, 20, 4), pct=15),                          # stride > len: gaps
        b.phase(rd=(0, 8, 3, 3), pct=50),                           # stride < len: overlapping passes
        b.phase(wr=(100, 4, 8, 3), pct=50),                         # write with repeat
        b.phase(rd=(100, 4, 8, 3)),
        b.phase(wr=(200, 3, 0, 2)),                                 # write twice, the last one stays
        b.phase(rd=(200, 3, 0, 1)),
        b.phase(wr=(0, 0, 0, 1), rd=(0, 0, 0, 1), n_in=4),          # len 0: no run, beats held
        b.phase(wr=(0, 4, 0, 0), rd=(0, 4, 0, 0), n_in=4),          # repeat 0: no run, beats held
        b.phase(n_in=4),                                            # write not started: beats held
        b.phase(wr=(300, 5, 0, 1), n_in=8),                         # 5 taken, the other 3 held
        b.phase(wr=(300, 20, 0, 1), rd=(0, 20, 0, 1), pct=100),     # same cycle, other addresses
        b.phase(wr=(0, 20, 0, 1), rd=(300, 20, 0, 1), pct=50),
        b.phase(wr=(40, 10, 30, 3), rd=(310, 10, 0, 2), pct=15),
        b.phase(bypass=1, n_in=30, pct=100),                        # bypass
        b.phase(bypass=1, n_in=30, pct=50),
        b.phase(bypass=1, n_in=30, pct=15),
        b.phase(bypass=1, wr=(0, 10, 0, 1), n_in=10),               # bypass ignores the write run
        b.phase(rd=(0, 20, 0, 1)),                                  # bank contents survived
    ]
    if kind is PSUM:
        # last pass of a layer: read stored psums, send outputs off-chip
        out.append(b.phase(bypass=1, rd=(0, 20, 0, 1), n_in=20, pct=50))
    else:
        out.append(b.phase(bypass=1, rd=(0, 10, 0, 1), n_in=10, pct=50))  # read run ignored
    out.append(b.phase(wr=(50, 3, 0, 1), rd=(50, 3, 0, 1), collide=True))  # illegal: must be seen
    out.append(b.phase(rd=(50, 3, 0, 1)))                           # the written entries are there
    if kind is PSUM:
        out += counter_scenario(b, rng)
    for _ in range(25):
        length, rep = rng.randint(1, 12), rng.randint(1, 4)
        stride = rng.randint(0, 20)
        span = (rep - 1) * stride + length
        base = rng.randint(0, d // 2 - span)
        pct = rng.choice([100, 50, 15])
        wr = (base, length, stride, rep)
        out.append(b.phase(wr=wr, pct=pct))
        out.append(b.phase(rd=wr, pct=pct))
    return out


def len_hdr_scenario(rng):
    """iact bank with LEN_HDR = 1: the length beat sets the write length, the
    following read uses it."""
    b = Bank(IACT, rng)
    b.rec_len = 0
    d = b.depth
    out = [
        b.len_phase(wr=(0, 0, 1), n=d),                     # the whole bank
        b.len_phase(rd=(0, 0, 1)),
        b.len_phase(wr=(5, 0, 1), n=7, n_extra=3),          # 3 beats after the run are held
        b.len_phase(rd=(5, 0, 1), pct=50),
        b.len_phase(rd=(5, 0, 2), pct=15),                  # read again with repeat
        b.len_phase(wr=(0, 0, 1), n=0, n_extra=2),          # length 0: nothing written
        b.len_phase(rd=(0, 0, 1)),                          # and nothing read
        b.len_phase(n_extra=4),                             # no write start: beats held
        b.len_phase(wr=(100, 8, 3), n=4, pct=50),           # stride / repeat still from cfg
        b.len_phase(rd=(100, 8, 3), pct=50),
    ]
    for _ in range(25):
        n, rep, stride = rng.randint(2, 72), rng.randint(1, 2), rng.randint(0, 80)
        base = rng.randint(0, d - (rep - 1) * stride - n)
        pct = rng.choice([100, 50, 15])
        out.append(b.len_phase(wr=(base, stride, rep), n=n, pct=pct))
        out.append(b.len_phase(rd=(base, stride, rep), pct=pct))
    return out


def counter_scenario(b, rng):
    """Pass counter mode: P = 1, 2, >= 3, with and without bias, 2+ tiles
    each, a layer change (P changes), then a read that runs ahead of its bias run
    on purpose (must be flagged)."""
    out = []
    for passes, bias_en in ((1, 1), (2, 1), (3, 1), (5, 1), (1, 0), (2, 0), (4, 0)):
        out += tile_flow(b, rng, passes, bias_en, n_tiles=2 if passes != 3 else 3)
    out += tile_flow(b, rng, 2, 1, n_tiles=2, m0=32, n_pos=24, base=0)   # 384 entries: the whole bank
    # bias run with a slow off-chip source and a fast read of the same region
    region = (100, 40, 0, 1)
    out.append(b.phase(wr=region, rd=region, passes=2, bias_en=1, pct=100, ipct=10, stale=True,
                       bias=b.beats(40)))
    out.append(b.phase(wr=region, n_in=40, passes=2, bias_en=1, pct=100))   # finish the tile
    out.append(b.phase(n_in=4, passes=2, bias_en=1, pct=100))            # last pass, off-chip
    return out


def _write_phase(f, ch, p):
    f.write(f"{ch:x} {p['bypass']:x} " + " ".join(f"{v:x}" for v in p["wr"]) + " "
            + " ".join(f"{v:x}" for v in p["rd"])
            + f" {p['wgo']:x} {p['rgo']:x} {p['pct']:x} {p['collide']:x}"
            + f" {p['passes']:x} {p['bias_en']:x} {p['stale']:x} {p['ipct']:x}"
            + f" {len(p['data']):x} {p['n_sent']:x} {len(p['rt']):x} {len(p['oc']):x}"
            + f" {len(p['bias']):x} {p['n_btaken']:x}\n")
    for key in ("data", "rt", "oc", "bias"):
        if p[key]:
            f.write(" ".join(f"{v:x}" for v in p[key]) + "\n")


# -----------------------------------------------------------------------------
# tb/unit/glb_tb.v vectors (hex, whitespace separated):
#   P <n channels in this phase>
#   per channel: <ch> <bypass> <wr base len stride repeat> <rd base len stride repeat>
#                <wr go> <rd go> <ready pct> <collision expected>
#                <passes> <bias en> <stale read expected> <input enable pct>
#                <n in beats> <n taken> <n router beats> <n off-chip beats>
#                <n bias beats> <n bias taken>
#                <in beats> <router beats> <off-chip beats> <bias beats>
#   E
# Channels: bank TB 0. Cluster TB 0-2 iact, 3-6 psum, 7-9 weight.
# -----------------------------------------------------------------------------
def write_bank_vectors(kind, out_dir, seed, drop_start=False):
    """drop_start: also write a copy with one router write start missing and
    the expectations unchanged; glb_tb must FAIL on it."""
    rng = random.Random(seed)
    phases = bank_scenario(kind, rng)
    path = Path(out_dir) / f"glb_bank_{kind['name']}_vectors.hex"
    _dump(path, phases)
    if drop_start:
        bad = [dict(p) for p in phases]
        k = next(i for i, p in enumerate(bad) if p["passes"] >= 2 and p["wgo"] and p["n_sent"])
        bad[k]["wgo"] = 0
        _dump(Path(out_dir) / f"glb_bank_{kind['name']}_missing_start_vectors.hex", bad)
    return path, len(phases)


def _dump(path, phases):
    with path.open("w") as f:
        for p in phases:
            f.write("P 1\n")
            _write_phase(f, 0, p)
        f.write("E\n")


def write_cluster_vectors(out_dir, seed):
    rng = random.Random(seed)
    per_ch = [bank_scenario(IACT, rng) for _ in range(N_IACT)] + \
             [bank_scenario(PSUM, rng) for _ in range(N_PSUM)]
    n = max(len(s) for s in per_ch)
    for _ in range(N_WEIGHT):
        per_ch.append([weight_phase(rng, 20, rng.choice([100, 50, 15])) for _ in range(n)])
    path = Path(out_dir) / "glb_cluster_vectors.hex"
    with path.open("w") as f:
        # one channel at a time: nothing leaks into the others
        for ch in range(len(per_ch)):
            f.write("P 1\n")
            _write_phase(f, ch, weight_phase(rng, 8, 50) if ch >= N_IACT + N_PSUM else _solo(ch, rng))
        # all channels at once
        for k in range(n):
            f.write(f"P {len(per_ch)}\n")
            for ch, s in enumerate(per_ch):
                _write_phase(f, ch, s[k] if k < len(s) else IDLE)
        f.write("E\n")
    return path, n + len(per_ch)


def _solo(ch, rng):
    # a bypass needs no earlier state, so it can run before the scenario
    return Bank(IACT if ch < N_IACT else PSUM, rng).phase(bypass=1, n_in=8, pct=50)


def write_agen_vectors(out_dir, seed):
    """A <base> <len> <stride> <repeat> <advance pct> <n> <addresses>"""
    rng = random.Random(seed)
    path = Path(out_dir) / "glb_agen_vectors.hex"
    cases = [(0, 0, 0, 0), (0, 0, 3, 5), (7, 4, 0, 0), (0, 1, 0, 1), (511, 1, 0, 1), (0, 512, 0, 1),
             (10, 3, 0, 4), (0, 2, 100, 5), (0, 8, 3, 3), (1, 1, 1, 255), (0, 2, 2, 255)]
    for length in range(0, 5):
        for stride in range(0, 5):
            for rep in range(0, 5):
                cases.append((rng.randint(0, 100), length, stride, rep))
    while len(cases) < 400:
        length, rep, stride = rng.randint(1, 40), rng.randint(1, 20), rng.randint(0, 25)
        span = (rep - 1) * stride + length
        if span <= 512:
            cases.append((rng.randint(0, 512 - span), length, stride, rep))
    n = 0
    with path.open("w") as f:
        for c in cases:
            check_agen(512, *c)
            addrs = agen_addrs(*c)
            f.write("A " + " ".join(f"{v:x}" for v in c)
                    + f" {rng.choice([100, 50, 15]):x} {len(addrs):x} "
                    + " ".join(f"{a:x}" for a in addrs) + "\n")
            n += len(addrs)
        f.write("E\n")
    return path, len(cases), n


def write_mem_vectors(kind, out_dir, seed, n=5000):
    """M <re> <we> <raddr> <waddr> <wdata> <read expected next cycle> <data>
    Reads of unwritten or colliding addresses have no expected data. Exactly one
    colliding cycle per 200 must return X."""
    rng = random.Random(seed)
    d, w = kind["depth"], kind["width"]
    mem = {}
    path = Path(out_dir) / f"glb_mem_{kind['name']}_vectors.hex"
    with path.open("w") as f:
        for k in range(n):
            re, we = rng.random() < 0.7, rng.random() < 0.7
            ra = rng.randrange(d) if rng.random() < 0.3 or not mem else rng.choice(list(mem))
            wa = rng.randrange(d) if rng.random() < 0.8 else d - 1
            if k % 200 == 199:
                re, we, wa = True, True, ra                  # collision
            elif re and we and ra == wa:
                we = False
            v = rng.getrandbits(w)
            collide = re and we and ra == wa
            check = int(re and not collide and ra in mem)
            f.write(f"M {int(re)} {int(we)} {ra:x} {wa:x} {v:x} {int(collide)} {check} "
                    f"{mem.get(ra, 0) if check else 0:x}\n")
            if we:
                mem[wa] = v
        f.write("E\n")
    return path, n


if __name__ == "__main__":
    # 1. capacity: Table II, kB = 1024 B
    assert IACT["depth"] * IACT["width"] == 1.5 * 1024 * 8
    assert PSUM["depth"] * PSUM["width"] == 1.875 * 1024 * 8
    assert N_IACT * 1.5 + N_PSUM * 1.875 == 12
    print("capacity, 12 KB per cluster: PASS (3/3)")

    # 2. address generator
    assert agen_addrs(5, 3, 0, 2) == [5, 6, 7, 5, 6, 7]
    assert agen_addrs(0, 2, 10, 3) == [0, 1, 10, 11, 20, 21]
    assert agen_addrs(0, 3, 1, 2) == [0, 1, 2, 1, 2, 3]
    assert agen_addrs(9, 0, 1, 4) == [] and agen_addrs(9, 4, 1, 0) == []
    print("address generator, hand cases: PASS (4/4)")

    # 3. config range
    check_agen(384, 383, 1, 0, 1)
    check_agen(384, 0, 384, 0, 1)
    bad = 0
    for c in ((383, 2, 0, 1), (0, 200, 200, 2), (512, 1, 0, 1), (0, 1024, 0, 1), (0, 1, 0, 256)):
        try:
            check_agen(384, *c)
        except GLBConfigError:
            bad += 1
    assert bad == 5
    print("config range errors: PASS (7/7)")

    # 3b. a tile's psums fit the psum banks: 768 per bank (384 × 2), 4 banks
    check_psum_tile([768, 768, 768, 768])
    check_psum_tile([767, 1])
    bad = 0
    for tile in ([769], [768] * 5, [0, 0, 0, 1000]):
        try:
            check_psum_tile(tile)
        except GLBConfigError:
            bad += 1
    assert bad == 3
    print("psum tile fits the GLB: PASS (5/5)")

    # 4. the bank model: bypass and held beats
    rng = random.Random(0)
    b = Bank(IACT, rng)
    w = b.phase(wr=(0, 4, 0, 1))
    r = b.phase(rd=(0, 4, 0, 1))
    assert r["rt"] == w["data"]
    p = b.phase(bypass=1, n_in=3)
    assert p["rt"] == p["data"] and p["n_sent"] == 3 and not p["oc"]
    assert b.phase(rd=(0, 4, 0, 1))["rt"] == w["data"]              # bank untouched
    assert b.phase(n_in=3)["n_sent"] == 0
    b = Bank(PSUM, rng)
    w = b.phase(wr=(0, 4, 0, 1))
    p = b.phase(bypass=1, rd=(0, 4, 0, 1), n_in=2)
    assert p["oc"] == p["data"] and p["rt"] == w["data"]            # last pass
    print("bank model: PASS (6/6)")

    # 5. pass counter: bias stream order, P runs per tile, bias / zeros, held beats
    assert bias_entries([1, 2, 3], 3, 2) == [1 | 2 << 20, 3, 1 | 2 << 20, 3]
    assert bias_entries([-1, 0], 2, 1) == [0xFFFFF]
    b = Bank(PSUM, rng)
    region = (0, 4, 0, 1)
    for passes in (1, 2, 3):
        for tile in range(2):
            bias = b.beats(4)
            p = b.phase(wr=region, n_in=2, passes=passes, bias=bias, n_bias=0)
            assert p["n_btaken"] == 4 and p["n_sent"] == 0            # router held during bias
            prev = bias
            for j in range(passes):
                r = b.phase(rd=region, passes=passes)
                assert r["rt"] == prev
                last = j == passes - 1
                w = b.phase(wr=None if last else region, n_in=4, passes=passes, n_bias=2)
                assert w["n_btaken"] == 0 and w["n_sent"] == 4
                assert (w["oc"] == w["data"]) == last and bool(w["oc"]) == last
                prev = w["data"]
    p = b.phase(wr=region, passes=2, bias_en=0, n_bias=3)
    assert p["n_btaken"] == 0 and b.phase(rd=region, passes=2)["rt"] == [0] * 4
    try:
        b.phase(rd=region, passes=2)                               # pass 1 before its write run
        raise SystemExit("FAIL (read ahead not caught)")
    except AssertionError:
        pass
    print("pass counter: PASS (5/5)")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    print("wrote %s: %d runs, %d addresses" % write_agen_vectors(out, 1))
    for i, kind in enumerate((IACT, PSUM)):
        print("wrote %s: %d cycles" % write_mem_vectors(kind, out, 2 + i))
        print("wrote %s: %d phases" % write_bank_vectors(kind, out, 4 + i, drop_start=kind is PSUM))
    print("wrote %s: %d phases" % write_cluster_vectors(out, 6))
    ph = len_hdr_scenario(random.Random(7))
    _dump(out / "glb_bank_iact_len_vectors.hex", ph)
    print("wrote %s: %d phases" % (out / "glb_bank_iact_len_vectors.hex", len(ph)))
