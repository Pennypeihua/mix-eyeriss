# pe_load.py
# Python reference for rtl/pe/pe_load.v: the PE input ports (iact in /
# weight in) and how a load packet is written into the SPads.
#
# Eyeriss v2 (Table II, §III-C): iact and weight ports are 24b, enable/ready
# handshake; a 24b beat carries three 8b uncompressed iacts or two 12b
# compressed count-data pairs. Data stays compressed all the way to the PE
# (§IV). The PE has I/O FIFOs (Fig. 18b, depth not given).
#
# Packet format (this project's choice, 2026-10-14; the paper does not say how
# the address vector reaches the PE; to be revisited):
#   beat 0      header
#                 iact  : [3:0] pkt_n_segment, [8:4] pkt_n_entry, [9] reset (new row: empty
#                         the iact sliding-window buffer first)
#                 weight: [4:0] pkt_n_segment, [11:5] pkt_n_entry  (`n_entry` below)
#               pkt_n_entry counts data SPad entries: iact 12b (one word), weight
#               24b (two 12b words, §IV-B)
#   address     sparse only; iact 6 × 4b per beat, weight 3 × 7b per beat,
#               element 0 in the low bits
#   data        iact sparse : 2 × 12b pairs per beat (pair 0 in [11:0])
#               iact dense  : 3 × 8b values per beat (paper), PE writes
#                             {4'b0, value} (count fixed to 0, §IV-A)
#               weight sparse: one 24b SPad entry per beat (two count-data
#                             pairs, lane 0 in [11:0])
#               weight dense : 3 × 8b values per beat, value 0 in [7:0]
#                             (2026-12-03, replaces one entry per beat, B1).
#                             Each column of M0 weights starts on a new beat
#                             and takes ceil(M0 / 3) beats; unused fields of
#                             its last beat are 0 and ignored by the PE. The
#                             PE pairs two values into one entry {count = 0,
#                             row 2k+1, count = 0, row 2k} and, for odd M0,
#                             pads the column's last entry with 0 itself
#                             (§IV-B), so it needs cfg_m0.
# pkt_n_segment / pkt_n_entry from the header replace the per-window config of the CSC
# column reads in pe_control.
# Unused fields in the last address / data beat are 0.
# iact addresses in a packet are relative to the packet (first segment = 0).
#
# Window sliding (Eyeriss v2 §IV-A: the window slides by replacing the front
# C0U segment with a new one). The paper does not say where the new segment
# goes; this project's sliding-window buffer: no data is moved, a new segment
# overwrites a segment that has already been computed. Each segment has one
# entry address[i] of the address vector (Fig. 16) in the iact address SPad;
# i is called the address index here. head = address index of window segment
# 0, tail = where the next packet is written; both return to 0 after the last
# address index / word (iact addr SPad = 9 addresses, iact data SPad = 16
# words), so a segment's words may continue from word 15 to word 0.
#   A packet writes its segments at the tail (address index wr_idx, word wr_word);
#   its relative starts become data words (wr_word + rel) mod 16.
#   First window of a row: one packet with reset = 1 and all ceil(S/U)
#   segments; every later window: one packet with the one new segment.
#   drop (window computed) frees the oldest segment (address index head).
#   A header is taken only if live + pkt_n_segment <= n_segment (reset: pkt_n_segment <= n_segment),
#   so the buffer never holds more than one window -> same capacity rule as a
#   full reload (window <= 16 words, <= 9 segments).
#   Segment length = (next start - start) mod 16, the newest one ends at the
#   tail; a 16-word segment would read as 0 -> `full` flag per address index.
#   Dense: no addresses; segment k of the window starts at dense_base + k*C0U.

import random
from pathlib import Path

KINDS = {
    #          pkt_n_segment field, pkt_n_entry field, addr bits, addrs/beat
    "iact":   dict(nsegment_w=4, nentry_w=5, addr_w=4, apb=6),
    "weight": dict(nsegment_w=5, nentry_w=7, addr_w=7, apb=3),
}


def _pack(vals, width):
    out = 0
    for i, v in enumerate(vals):
        assert 0 <= v < 1 << width
        out |= v << (width * i)
    return out


def _dense_weight_columns(entries, n_col, m0):
    """Dense weight SPad entries -> per column the M0 values (pad lane dropped)."""
    per = -(-m0 // 2)
    assert len(entries) == n_col * per, (len(entries), n_col, m0)
    cols = []
    for c in range(n_col):
        vals = []
        for w in entries[c * per:(c + 1) * per]:
            assert w & 0xF00F00 == 0, "dense weight entries must have count 0"
            vals += [w & 0xFF, (w >> 12) & 0xFF]
        if m0 % 2:
            assert vals[-1] == 0, "odd M0: pad lane must be 0"
        cols.append(vals[:m0])
    return cols


def encode_packet(kind, starts, entries, n_entry, dense, reset=False, m0=None):
    """SPad image (csc_encode.*_spad_image or dense) -> list of 24b beats.
    Dense weights need m0 (values per column)."""
    k = KINDS[kind]
    pkt_n_segment = len(starts)
    assert pkt_n_segment < 1 << k["nsegment_w"] and n_entry < 1 << k["nentry_w"] and n_entry == len(entries)
    assert not reset or kind == "iact"
    beats = [pkt_n_segment | (n_entry << k["nsegment_w"]) | (int(reset) << (k["nsegment_w"] + k["nentry_w"]))]
    if not dense:
        for i in range(0, pkt_n_segment, k["apb"]):
            beats.append(_pack(starts[i:i + k["apb"]], k["addr_w"]))
    if kind == "iact" and not dense:
        for i in range(0, n_entry, 2):
            beats.append(_pack(entries[i:i + 2], 12))
    elif kind == "iact":
        assert all(w >> 8 == 0 for w in entries), "dense iact entries must have count 0"
        for i in range(0, n_entry, 3):
            beats.append(_pack(entries[i:i + 3], 8))
    elif not dense:
        beats.extend(entries)
    else:
        assert m0, "dense weight packet needs m0"
        for vals in _dense_weight_columns(entries, pkt_n_segment, m0):
            for i in range(0, m0, 3):
                beats.append(_pack(vals[i:i + 3], 8))
    assert all(0 <= b < 1 << 24 for b in beats)
    return beats


def decode_packet(kind, beats, dense, m0=None):
    """What the PE writes: (pkt_n_segment, n_entry, addr SPad entries, data SPad entries).
    Dense weights need m0 (values per column)."""
    k = KINDS[kind]
    hdr = beats[0] & ((1 << (k["nsegment_w"] + k["nentry_w"])) - 1)     # reset bit ignored here
    pkt_n_segment = hdr & ((1 << k["nsegment_w"]) - 1)
    n_entry = (hdr >> k["nsegment_w"]) & ((1 << k["nentry_w"]) - 1)
    pos = 1
    addrs = []
    if not dense:
        while len(addrs) < pkt_n_segment:
            b = beats[pos]; pos += 1
            for i in range(k["apb"]):
                if len(addrs) < pkt_n_segment:
                    addrs.append((b >> (k["addr_w"] * i)) & ((1 << k["addr_w"]) - 1))
    entries = []
    if kind == "weight" and dense:
        assert m0, "dense weight packet needs m0"
        for _ in range(pkt_n_segment):                          # each column starts on a new beat
            vals = []
            for _ in range(-(-m0 // 3)):
                b = beats[pos]; pos += 1
                vals += [(b >> (8 * i)) & 0xFF for i in range(3)]
            vals = vals[:m0] + [0] * (m0 % 2)                   # PE pads odd M0 (§IV-B)
            entries += [vals[i] | vals[i + 1] << 12 for i in range(0, len(vals), 2)]
        assert len(entries) == n_entry, (len(entries), n_entry)
    else:
        per, width = (2, 12) if kind == "iact" and not dense else (3, 8) if kind == "iact" else (1, 24)
        while len(entries) < n_entry:
            b = beats[pos]; pos += 1
            for i in range(per):
                if len(entries) < n_entry:
                    entries.append((b >> (width * i)) & ((1 << width) - 1))
    assert pos == len(beats), "packet longer than its header says"
    return pkt_n_segment, n_entry, addrs, entries


class IactSlidingWindow:
    """iact addr / data SPads as a sliding-window buffer (see the header comment)."""
    ADDR_DEPTH, WORDS = 9, 16

    def __init__(self):
        self.clear()

    def clear(self):
        self.addr = [0] * self.ADDR_DEPTH
        self.data = [0] * self.WORDS
        self.full = [False] * self.ADDR_DEPTH
        self.head = self.wr_idx = self.wr_word = self.live = self.dense_base = 0

    @property
    def newest(self):
        return (self.wr_idx - 1) % self.ADDR_DEPTH

    @property
    def tail(self):
        return self.wr_word

    def can_take(self, beats, n_segment):
        pkt_n_segment = beats[0] & 0xF
        reset = (beats[0] >> 9) & 1
        return (pkt_n_segment if reset else self.live + pkt_n_segment) <= n_segment

    def load(self, beats, dense, n_segment):
        assert self.can_take(beats, n_segment), "more segments than one window"
        if (beats[0] >> 9) & 1:
            self.clear()
        pkt_n_segment, n_entry, rel, entries = decode_packet("iact", beats, dense)
        for i in range(pkt_n_segment):
            idx = (self.wr_idx + i) % self.ADDR_DEPTH
            self.full[idx] = False
            if not dense:
                self.addr[idx] = (self.wr_word + rel[i]) % self.WORDS
        if not dense and pkt_n_segment and n_entry - rel[-1] == self.WORDS:
            self.full[(self.wr_idx + pkt_n_segment - 1) % self.ADDR_DEPTH] = True
        for i, w in enumerate(entries):
            self.data[(self.wr_word + i) % self.WORDS] = w
        self.wr_word = (self.wr_word + n_entry) % self.WORDS
        self.wr_idx = (self.wr_idx + pkt_n_segment) % self.ADDR_DEPTH
        self.live += pkt_n_segment
        assert self.live <= self.ADDR_DEPTH

    def drop(self, dense, dcw):
        assert self.live > 0
        self.head = (self.head + 1) % self.ADDR_DEPTH
        self.live -= 1
        if dense:
            self.dense_base = (self.dense_base + dcw) % self.WORDS

    def segment_range(self, k, dense, dcw):
        """(address index, first word, length) of window segment k."""
        idx = (self.head + k) % self.ADDR_DEPTH
        if dense:
            return idx, (self.dense_base + k * dcw) % self.WORDS, dcw
        start = self.addr[idx]
        end = self.addr[(idx + 1) % self.ADDR_DEPTH] if idx != self.newest else self.tail
        n = (end - start) % self.WORDS
        if n == 0 and self.full[idx]:
            n = self.WORDS
        return idx, start, n

    def segment_words(self, k, dense, dcw):
        _, start, n = self.segment_range(k, dense, dcw)
        return [self.data[(start + i) % self.WORDS] for i in range(n)]

    def live_words(self, dense, dcw):
        return sum(self.segment_range(k, dense, dcw)[2] for k in range(self.live))


def iact_row_packets(segments, n_segment, dense):
    """One 1D-conv row of iact segments -> per-window packets (sliding):
    window 0 gets segments 0 .. n_segment-1 (reset), window e gets segment e+n_segment-1."""
    from csc_encode import csc_encode_columns, iact_spad_image
    n_win = len(segments) - n_segment + 1
    pkts = []
    for f in range(n_win):
        segment_list = segments[:n_segment] if f == 0 else [segments[f + n_segment - 1]]
        starts, entries, n_entry = iact_spad_image(csc_encode_columns(segment_list, dense=dense))
        pkts.append(encode_packet("iact", starts if not dense else [0] * len(segment_list),
                                  entries, n_entry, dense, reset=(f == 0)))
    return pkts


# -----------------------------------------------------------------------------
# Unit vectors for tb/unit/pe_load_tb.v (weight port only; the iact port is
# a sliding-window buffer, see write_sw_load_vectors), hex:
#   C <dense> <n_beats> <pkt_n_segment> <n_entry> <n_addr> <m0>   (m0: dense weights, else 0)
#   <n_beats beats>  <n_addr expected addr entries>  <n_entry expected data entries>
# -----------------------------------------------------------------------------
def gen_cases(kind, rng, n_random=400):
    from csc_encode import csc_encode_columns, iact_spad_image, weight_spad_image
    build = iact_spad_image if kind == "iact" else weight_spad_image
    max_cols, max_rows = (9, 16) if kind == "iact" else (16, 32)
    cases = []
    for i in range(n_random):
        dense = i % 3 == 2
        pkt_n_segment = rng.randint(1, max_cols)
        lens = [rng.randint(1, max_rows)] * pkt_n_segment if dense else \
               [rng.randint(0, max_rows) for _ in range(pkt_n_segment)]
        sp = rng.choice([0.0, 0.3, 0.7, 1.0])
        cols = [[0 if rng.random() < sp else rng.choice([v for v in range(-128, 128) if v])
                 for _ in range(L)] for L in lens]
        try:
            starts, entries, n_entry = build(csc_encode_columns(cols, dense=dense))
        except AssertionError:
            continue
        m0 = lens[0] if kind == "weight" and dense else 0
        beats = encode_packet(kind, starts, entries, n_entry, dense, m0=m0 or None)
        if m0 and i % 2:
            # junk in the unused fields of each column's last beat: the PE must ignore it
            bpc, unused = -(-m0 // 3), -m0 % 3
            for c in range(pkt_n_segment):
                p = 1 + c * bpc + bpc - 1
                for f in range(3 - unused, 3):
                    beats[p] |= rng.getrandbits(8) << (8 * f)
        exp = decode_packet(kind, beats, dense, m0=m0 or None)
        assert exp == (len(starts), n_entry, [] if dense else starts, entries)
        cases.append((dense, beats, exp, m0))
    return cases


# -----------------------------------------------------------------------------
# Sliding-window loader vectors for tb/unit/pe_load_sw_tb.v (iact port), hex.
# One case = one sliding 1D-conv row:
#   S <dense> <dcw> <n_segment> <n_events>
#   events, each followed by the expected state:
#     P <n_beats> + beats          (packet)     |   X   (drop)
#     E <head> <newest> <tail> <live> <dense_base> <full mask>
#     A <n> + n lines <address index> <value>   live addr SPad entries (sparse)
#     D <n> + n lines <word> <value>   live data SPad entries
# Rows are chained, so every row after the first starts with a reset packet
# while the previous row's segments are still live.
# -----------------------------------------------------------------------------
def _sw_state_lines(sw, dense, dcw):
    lines = [f"E {sw.head:x} {sw.newest:x} {sw.tail:x} {sw.live:x} {sw.dense_base:x} "
             f"{sum(1 << i for i, f in enumerate(sw.full) if f):x}"]
    addrs, entries = [], []
    for k in range(sw.live):
        idx, start, n = sw.segment_range(k, dense, dcw)
        if not dense:
            addrs.append((idx, sw.addr[idx]))
        entries += [((start + i) % sw.WORDS, sw.data[(start + i) % sw.WORDS]) for i in range(n)]
    lines.append(f"A {len(addrs):x}")
    lines += [f"{a:x} {v:x}" for a, v in addrs]
    lines.append(f"D {len(entries):x}")
    lines += [f"{a:x} {v:x}" for a, v in entries]
    return lines


def write_sw_load_vectors(out_dir, seed=0, n_rows=150):
    rng = random.Random(seed)
    path = Path(out_dir) / "pe_load_sw_vectors.hex"
    sw = IactSlidingWindow()
    n_pk = n_cases = 0
    with path.open("w") as fh:
        # directed first: 16-word sparse segments (sw_full), full 16-word windows
        directed = [(16, 1, False, 0.0)] * 4 + [(8, 2, False, 0.0)] * 2
        while n_cases < n_rows:
            if directed:
                c0u, n_segment, dense, sp = directed.pop()
            else:
                c0u = rng.choice([1, 2, 3, 4, 6, 8, 16])
                n_segment = rng.randint(1, 9)
                dense = rng.random() < 0.25
                if dense and c0u * n_segment > 16:
                    n_segment = max(1, 16 // c0u)
                sp = rng.choice([0.0, 0.4, 0.8, 0.95])
            segment_list = [[0 if rng.random() < sp else rng.choice([v for v in range(-128, 128) if v])
                     for _ in range(c0u)] for _ in range(n_segment + rng.randint(0, 8))]
            try:
                pkts = iact_row_packets(segment_list, n_segment, dense)
                trial = IactSlidingWindow()
                for f, pk in enumerate(pkts):
                    if f:
                        trial.drop(dense, c0u)
                    trial.load(pk, dense, n_segment)
                    assert trial.live_words(dense, c0u) <= 16
            except AssertionError:
                continue
            ev = []
            for f, pk in enumerate(pkts):
                if f:
                    sw.drop(dense, c0u)
                    ev.append(["X"] + _sw_state_lines(sw, dense, c0u))
                sw.load(pk, dense, n_segment)
                ev.append([f"P {len(pk):x}"] + [f"{b:x}" for b in pk] + _sw_state_lines(sw, dense, c0u))
                n_pk += 1
            fh.write(f"S {int(dense)} {c0u:x} {n_segment:x} {len(ev):x}\n")
            for lines in ev:
                fh.write("\n".join(lines) + "\n")
            n_cases += 1
    return path, n_cases, n_pk


def write_rtl_vectors(out_dir, seed=0):
    paths = []
    for kind in ("weight",):
        rng = random.Random(seed)
        cases = gen_cases(kind, rng)
        path = Path(out_dir) / f"pe_load_{kind}_vectors.hex"
        n_beats = 0
        with path.open("w") as f:
            for dense, beats, (pkt_n_segment, n_entry, addrs, entries), m0 in cases:
                f.write(f"C {int(dense)} {len(beats):x} {pkt_n_segment:x} {n_entry:x} {len(addrs):x} {m0:x}\n")
                for v in beats + addrs + entries:
                    f.write(f"{v:x}\n")
                n_beats += len(beats)
        paths.append((path, len(cases), n_beats))
    return paths


if __name__ == "__main__":
    # the worked example: C0U = 4, segments [0,5,0,7] [3,0,0,0] [0,0,0,0]
    from csc_encode import csc_encode_columns, iact_spad_image
    segment_list = [[0, 5, 0, 7], [3, 0, 0, 0], [0, 0, 0, 0]]
    starts, entries, n_entry = iact_spad_image(csc_encode_columns(segment_list))
    assert encode_packet("iact", starts, entries, n_entry, False) == [0x033, 0x320, 0x107105, 0x000003]
    flat = [v for s in segment_list for v in s]
    starts, entries, n_entry = iact_spad_image(csc_encode_columns(segment_list, dense=True))
    beats = encode_packet("iact", starts, entries, n_entry, True)
    assert len(beats) == 5 and beats[1] == 0x000500 and beats[2] == 0x000307   # [0,5,0], [7,3,0]
    print("worked example: PASS (2/2)")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    for path, n, nb in write_rtl_vectors(out):
        print(f"round trip PASS, wrote {n} packets / {nb} beats -> {path}")
    path, n, npk = write_sw_load_vectors(out)
    print(f"wrote {n} sliding rows / {npk} iact packets -> {path}")
