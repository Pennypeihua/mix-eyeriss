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
#   word    iact 512×24b, psum 384×40b: one router port beat per word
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
#   a word with nowhere to go is held (ready = 0), never dropped.
#
# write_rtl_vectors(): vectors for tb/unit/glb_agen_tb.v, glb_mem_tb.v, glb_tb.v

import random
from pathlib import Path

IACT = dict(depth=512, width=24, name="iact")
PSUM = dict(depth=384, width=40, name="psum")
WEIGHT_WIDTH = 24
N_IACT, N_PSUM, N_WEIGHT = 3, 4, 3
ADDR_W, LEN_W, STRIDE_W, REPEAT_W = 9, 10, 9, 8     # default field widths, provisional (U9)
PSUMS_PER_WORD = 2                                   # 40b psum word = two 20b psums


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
        words = -(-n // PSUMS_PER_WORD)
        if words > PSUM["depth"]:
            raise GLBConfigError(f"psum bank {i}: {n} psums = {words} words > {PSUM['depth']}")


def agen_addrs(base, length, stride, repeat):
    """Addresses of one run, in order."""
    return [base + k * stride + i for k in range(repeat) for i in range(length)]


class Bank:
    """One bank: memory contents carried between phases."""

    def __init__(self, kind, rng):
        self.kind, self.rng = kind, rng
        self.depth, self.width = kind["depth"], kind["width"]
        self.mem = {}

    def words(self, n):
        return [self.rng.getrandbits(self.width) for _ in range(n)]

    def phase(self, wr=None, rd=None, n_in=None, bypass=0, pct=100, collide=False):
        """wr, rd: (base, len, stride, repeat) or None = not started. n_in: words
        offered on the in port (default: what the write run takes)."""
        wr_f = wr or (0, 0, 0, 0)
        rd_f = rd or (0, 0, 0, 0)
        check_agen(self.depth, *wr_f)
        check_agen(self.depth, *rd_f)
        wa = agen_addrs(*wr_f) if wr else []
        ra = agen_addrs(*rd_f) if rd else []
        n_in = len(wa) if n_in is None else n_in
        data = self.words(n_in)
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
        return dict(bypass=bypass, wr=wr_f, rd=rd_f, wgo=int(wr is not None), rgo=int(rd is not None),
                    pct=pct, collide=int(collide), data=data, n_sent=n_sent, rt=rt, oc=oc)


def weight_phase(rng, n, pct):
    data = [rng.getrandbits(WEIGHT_WIDTH) for _ in range(n)]
    return dict(bypass=0, wr=(0, 0, 0, 0), rd=(0, 0, 0, 0), wgo=0, rgo=0, pct=pct, collide=0,
                data=data, n_sent=n, rt=data, oc=[])


IDLE = dict(bypass=0, wr=(0, 0, 0, 0), rd=(0, 0, 0, 0), wgo=0, rgo=0, pct=100, collide=0,
            data=[], n_sent=0, rt=[], oc=[])


def bank_scenario(kind, rng):
    """Directed phases, then random ones. Each covers one behaviour."""
    b = Bank(kind, rng)
    d = b.depth
    out = [
        b.phase(wr=(0, d, 0, 1)),                                   # fill every word
        b.phase(rd=(0, d, 0, 1)),                                   # read every word
        b.phase(wr=(d - 1, 1, 0, 1)),                               # last address
        b.phase(rd=(d - 1, 1, 0, 1), pct=50),
        b.phase(rd=(10, 7, 0, 3), pct=50),                          # stride 0: read a segment again
        b.phase(rd=(0, 5, 20, 4), pct=15),                          # stride > len: gaps
        b.phase(rd=(0, 8, 3, 3), pct=50),                           # stride < len: overlapping passes
        b.phase(wr=(100, 4, 8, 3), pct=50),                         # write with repeat
        b.phase(rd=(100, 4, 8, 3)),
        b.phase(wr=(200, 3, 0, 2)),                                 # write twice, the last one stays
        b.phase(rd=(200, 3, 0, 1)),
        b.phase(wr=(0, 0, 0, 1), rd=(0, 0, 0, 1), n_in=4),          # len 0: no run, words held
        b.phase(wr=(0, 4, 0, 0), rd=(0, 4, 0, 0), n_in=4),          # repeat 0: no run, words held
        b.phase(n_in=4),                                            # write not started: words held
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
    out.append(b.phase(rd=(50, 3, 0, 1)))                           # the written words are there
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


def _write_phase(f, ch, p):
    f.write(f"{ch:x} {p['bypass']:x} " + " ".join(f"{v:x}" for v in p["wr"]) + " "
            + " ".join(f"{v:x}" for v in p["rd"])
            + f" {p['wgo']:x} {p['rgo']:x} {p['pct']:x} {p['collide']:x}"
            + f" {len(p['data']):x} {p['n_sent']:x} {len(p['rt']):x} {len(p['oc']):x}\n")
    for key in ("data", "rt", "oc"):
        if p[key]:
            f.write(" ".join(f"{v:x}" for v in p[key]) + "\n")


# -----------------------------------------------------------------------------
# tb/unit/glb_tb.v vectors (hex, whitespace separated):
#   P <n channels in this phase>
#   per channel: <ch> <bypass> <wr base len stride repeat> <rd base len stride repeat>
#                <wr go> <rd go> <ready pct> <collision expected>
#                <n in words> <n taken> <n router words> <n off-chip words>
#                <in words> <router words> <off-chip words>
#   E
# Channels: bank TB 0. Cluster TB 0-2 iact, 3-6 psum, 7-9 weight.
# -----------------------------------------------------------------------------
def write_bank_vectors(kind, out_dir, seed):
    rng = random.Random(seed)
    phases = bank_scenario(kind, rng)
    path = Path(out_dir) / f"glb_bank_{kind['name']}_vectors.hex"
    with path.open("w") as f:
        for p in phases:
            f.write("P 1\n")
            _write_phase(f, 0, p)
        f.write("E\n")
    return path, len(phases)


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

    # 4. the bank model: bypass and held words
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

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    print("wrote %s: %d runs, %d addresses" % write_agen_vectors(out, 1))
    for i, kind in enumerate((IACT, PSUM)):
        print("wrote %s: %d cycles" % write_mem_vectors(kind, out, 2 + i))
        print("wrote %s: %d phases" % write_bank_vectors(kind, out, 4 + i))
    print("wrote %s: %d phases" % write_cluster_vectors(out, 6))
