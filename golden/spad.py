# spad.py
# Python reference for the PE scratchpads (rtl/pe/spad_*.v).
#
# Sizes: Eyeriss v2 Fig. 17 + Table IV (baseline, INT8, SIMD = 2):
#   iact addr 9×4b, iact data 16×12b, weight addr 16×7b, weight data 96×24b,
#   psum 32×20b with 2 read + 2 write ports (§IV-B: two psums updated per cycle).
#   iact addr + weight addr have 2 read ports (this project's choice, not in the paper): the
#   decoder reads a column's start (addr[c]) and the next start (addr[c+1]) in
#   the same cycle, so jumping to a random weight column costs no bubble.
#
# Behaviour (this project's choice; the paper does not state read latency —
# one pipeline stage per SPad access in §IV-A suggests 1-cycle reads, and
# OpenEye's RAM_*_generic is also a 1-cycle registered read):
#   - synchronous read, 1-cycle latency: rdata after edge t = mem[raddr_t]
#   - read-first: a read and a write to the same address in the same cycle
#     returns the OLD value
#   - re = 0 -> rdata holds its previous value
#   - no reset on the array; contents are undefined until written
#   - each port is independent (1R1W: iact data, weight data;
#     2R1W: iact addr, weight addr; 2R2W: psum)
#   - two write ports to the same address in the same cycle is illegal
#     (control must never do it; vectors never contain it)

import random
from pathlib import Path

# name -> (depth, width, n_read, n_write)
SPADS = {
    "iact_addr":   (9,  4,  2, 1),
    "iact_data":   (16, 12, 1, 1),
    "weight_addr": (16, 7,  2, 1),
    "weight_data": (96, 24, 1, 1),
    "psum":        (32, 20, 2, 2),
}


class SpadModel:
    def __init__(self, depth, width, n_read, n_write):
        self.depth, self.width, self.nr, self.nw = depth, width, n_read, n_write
        self.mem = [None] * depth
        self.rdata = [None] * n_read           # None = not yet read (X in RTL)

    def step(self, we, waddr, wdata, re, raddr):
        """One clock edge. All args are per-port lists. Returns rdata after the edge."""
        for p in range(self.nr):
            if re[p]:
                v = self.mem[raddr[p]]
                assert v is not None, f"read of unwritten addr {raddr[p]}"
                self.rdata[p] = v              # read-first: before this cycle's writes
        written = set()
        for p in range(self.nw):
            if we[p]:
                assert waddr[p] not in written, "two writes to the same address"
                written.add(waddr[p])
                self.mem[waddr[p]] = wdata[p]
        return list(self.rdata)


def gen_ops(depth, width, nr, nw, rng, n_random=4000):
    """Returns list of (we, waddr, wdata, re, raddr), each a per-port list."""
    ops = []
    rnd = lambda: rng.getrandbits(width)
    W0, R0 = [0] * nw, [0] * nr
    idle = (W0, W0, W0, R0, R0)

    # 1. fill every address (spread over the write ports)
    for a in range(0, depth, nw):
        we = [1 if a + p < depth else 0 for p in range(nw)]
        wa = [min(a + p, depth - 1) for p in range(nw)]
        ops.append((we, wa, [rnd() for _ in range(nw)], R0, R0))

    # 2. read back every address on every port, with corner data patterns
    for p in range(nr):
        for a in range(depth):
            re = [0] * nr
            re[p] = 1
            ra = [0] * nr
            ra[p] = a
            ops.append((W0, W0, W0, re, ra))
    corners = [0, (1 << width) - 1, 1 << (width - 1), 0x555555 & ((1 << width) - 1),
               0xAAAAAA & ((1 << width) - 1)]
    for c in corners:
        ops.append(([1] + [0] * (nw - 1), W0, [c] * nw, R0, R0))
        ops.append((W0, W0, W0, [1] * nr, R0))

    # 3. read-during-write on the same address (read-first check), every port
    for _ in range(200):
        a = rng.randrange(depth)
        wp = rng.randrange(nw)
        we = [0] * nw
        we[wp] = 1
        wa = [a] * nw
        ops.append((we, wa, [rnd() for _ in range(nw)], [1] * nr, [a] * nr))
        ops.append((W0, W0, W0, [1] * nr, [a] * nr))   # now sees new value

    # 4. hold: re = 0 for a few cycles while writes happen
    for _ in range(50):
        ops.append(([1] * nw, rng.sample(range(depth), nw), [rnd() for _ in range(nw)],
                    R0, R0))

    # 5. random traffic; both write ports always on distinct addresses
    for _ in range(n_random):
        wa = rng.sample(range(depth), nw)
        we = [int(rng.random() < 0.5) for _ in range(nw)]
        re = [int(rng.random() < 0.7) for _ in range(nr)]
        ra = [rng.randrange(depth) for _ in range(nr)]
        ops.append((we, wa, [rnd() for _ in range(nw)], re, ra))

    ops.append(idle)
    return ops


def write_vectors(name, out_dir, seed=0):
    """
    One line per clock cycle, hex fields:
      we[0..nw-1] waddr[..] wdata[..] re[0..nr-1] raddr[..] valid[..] exp_rdata[..]
    valid = 0 until that port has been read once (RTL output is X before that).
    """
    depth, width, nr, nw = SPADS[name]
    rng = random.Random(seed)
    m = SpadModel(depth, width, nr, nw)
    path = Path(out_dir) / f"spad_{name}_vectors.hex"
    with path.open("w") as f:
        for we, wa, wd, re, ra in gen_ops(depth, width, nr, nw, rng):
            rd = m.step(we, wa, wd, re, ra)
            fields = we + wa + wd + re + ra + [int(x is not None) for x in rd] + \
                     [x if x is not None else 0 for x in rd]
            f.write(" ".join(f"{x:x}" for x in fields) + "\n")
    return path


if __name__ == "__main__":
    # self-test: read-first + hold + 2-port independence
    m = SpadModel(4, 8, 2, 2)
    m.step([1, 1], [0, 1], [0x11, 0x22], [0, 0], [0, 0])
    assert m.step([1, 0], [0, 0], [0x33, 0], [1, 1], [0, 1]) == [0x11, 0x22]  # old value
    assert m.step([0, 0], [0, 0], [0, 0], [1, 0], [0, 0]) == [0x33, 0x22]     # port 1 holds
    print("model self-test: PASS (3/3)")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    for name in SPADS:
        p = write_vectors(name, out)
        print(f"wrote {sum(1 for _ in p.open())} vectors -> {p}")
