# noc_local.py
# Python reference for rtl/cluster/noc_local.v: router cluster -> PE cluster.
#
# Eyeriss v2 §III-C: an all-to-all network inside the cluster; data from any
# iact router can reach any PE (§III-C-1), each weight router reaches one row
# of PEs (§III-C-2). How a word picks its PEs is not in the paper. Eyeriss v1
# (JSSC 2017 §V-B) multicasts with tags, and a word only leaves when all its
# destination PEs are ready -- the same rule as D2.
#
# This project's scheme (decided 2026-11-14, provisional like the packet format):
#   - every PE statically listens to one router (cfg listen)
#   - every packet is preceded by one routing beat
#       [11:0]  / [N_DST-1:0] : destination mask (12b iact, 4b weight)
#       [23:12]               : number of beats that follow (the packet)
#     filled in by the sender. The local NoC latches the mask, counts the beats
#     down, and expects the next routing beat right after. The routing beat is
#     not sent to any PE; the packet itself is not parsed (pe_load and its
#     header stay as they are).
#   - a packet beat leaves only when every PE in mask & listeners is ready;
#     those PEs take it in the same cycle.
#   Errors (golden and simulation): beat count 0, a mask bit on a PE that does
#   not listen to this router, an empty mask.
#
# deliver(): what every PE receives; write_rtl_vectors(): tb/unit/noc_local_tb.v

import random
from pathlib import Path

COUNT_SHIFT, COUNT_BITS = 12, 12


class LocalNocError(ValueError):
    """A routing beat the local NoC must not get."""


def routing_beat(mask: int, n_beats: int) -> int:
    if not 1 <= n_beats < 1 << COUNT_BITS:
        raise LocalNocError(f"beat count {n_beats} outside 1..{(1 << COUNT_BITS) - 1}")
    assert 0 <= mask < 1 << COUNT_SHIFT
    return (n_beats << COUNT_SHIFT) | mask


def frame(mask: int, packet):
    """routing beat + packet beats."""
    return [routing_beat(mask, len(packet))] + list(packet)


def listeners(listen, src):
    return sum(1 << d for d, s in enumerate(listen) if s == src)


def deliver(streams, listen, n_dst):
    """streams[src]: beats incl. routing beats. Returns per-dst beat lists, and
    checks every routing beat. Rule (a) of Step 4 holds by construction: a PE
    only ever receives from the router it listens to."""
    out = [[] for _ in range(n_dst)]
    for src, beats in enumerate(streams):
        lis = listeners(listen, src)
        k = 0
        while k < len(beats):
            mask, n = beats[k] & ((1 << n_dst) - 1), beats[k] >> COUNT_SHIFT
            if beats[k] & ((1 << COUNT_SHIFT) - 1) & ~((1 << n_dst) - 1):
                raise LocalNocError(f"src {src}: mask bits above {n_dst} PEs")
            if n == 0:
                raise LocalNocError(f"src {src}: routing beat with 0 beats")
            if mask == 0:
                raise LocalNocError(f"src {src}: empty mask")
            if mask & ~lis:                                  # rule (b)
                raise LocalNocError(f"src {src}: mask {mask:b} has PEs listening elsewhere ({lis:b})")
            if k + 1 + n > len(beats):
                raise LocalNocError(f"src {src}: packet shorter than its routing beat says")
            for d in range(n_dst):
                if mask >> d & 1:
                    out[d] += beats[k + 1:k + 1 + n]
            k += 1 + n
    return out


# -----------------------------------------------------------------------------
# Vectors for tb/unit/noc_local_tb.v (hex):
#   C <n_src> <n_dst> <ready pct> <error expected> <listen per dst ...>
#     per src: <n beats> <beats...>          (routing beats included)
#     per dst: <n beats> <beats...>          (what the PE must receive, in order)
#   E
# The error case sends a mask with a PE of another router; the simulation check
# must fire (its deliveries are not compared).
# -----------------------------------------------------------------------------
def random_case(rng, n_src, n_dst, n_pkts=6, max_len=20):
    listen = [rng.randrange(n_src) for _ in range(n_dst)]
    streams = []
    for s in range(n_src):
        lis = listeners(listen, s)
        beats = []
        if lis:
            for _ in range(n_pkts):
                mask = 0
                while not mask:
                    mask = rng.getrandbits(n_dst) & lis
                beats += frame(mask, [rng.getrandbits(24) for _ in range(rng.randint(1, max_len))])
        streams.append(beats)
    return listen, streams


def write_rtl_vectors(kind, out_dir, seed=0, n_cases=120):
    n_src, n_dst = (3, 12) if kind == "iact" else (1, 4)
    rng = random.Random(seed)
    path = Path(out_dir) / f"noc_local_{kind}_vectors.hex"
    n_beats = 0
    cases = []
    # directed: every PE on one router, one packet to all of them; one-beat packets
    cases.append(([0] * n_dst, [frame((1 << n_dst) - 1, [1, 2, 3]) + frame(1, [4])] + [[]] * (n_src - 1)))
    for _ in range(n_cases):
        cases.append(random_case(rng, n_src, n_dst))
    with path.open("w") as f:
        for i, (listen, streams) in enumerate(cases):
            pct = (100, 50, 20)[i % 3]
            want = deliver(streams, listen, n_dst)
            f.write(f"C {n_src:x} {n_dst:x} {pct:x} 0 " + " ".join(f"{s:x}" for s in listen) + "\n")
            for b in streams + want:
                f.write(f"{len(b):x} " + " ".join(f"{v:x}" for v in b) + "\n")
            n_beats += sum(len(w) for w in want)
        # illegal: PE 0 listens to src 0, the mask of src 1 includes it
        if n_src > 1:
            listen = [0] + [1] * (n_dst - 1)
            bad = [[], frame(0b11, [5, 6])] + [[]] * (n_src - 2)
            f.write(f"C {n_src:x} {n_dst:x} 64 1 " + " ".join(f"{s:x}" for s in listen) + "\n")
            for b in bad + [[] for _ in range(n_dst)]:
                f.write(f"{len(b):x} " + " ".join(f"{v:x}" for v in b) + "\n")
        f.write("E\n")
    return path, len(cases), n_beats


if __name__ == "__main__":
    assert routing_beat(0b101, 3) == 0x3005
    got = deliver([frame(0b110, [7, 8]) + frame(0b001, [9])], [0, 0, 0], 3)
    assert got == [[9], [7, 8], [7, 8]]
    n = 0
    for bad_stream, listen in (([routing_beat(0b01, 1), 1, 2], [0, 0]),   # 2 is read as a routing beat: count 0
                               ([routing_beat(0b10, 1), 1], [0, 1]),      # PE 1 listens to src 1
                               ([0b01, 1], [0, 0])):                      # count 0
        try:
            deliver([bad_stream, []], listen, 2)
            raise SystemExit(f"FAIL (accepted {bad_stream})")
        except LocalNocError:
            n += 1
    try:
        deliver([[routing_beat(0b01, 3), 1]], [0], 1)
        raise SystemExit("FAIL (short packet accepted)")
    except LocalNocError:
        n += 1
    print(f"routing beat, deliver, errors: PASS ({n + 2}/{n + 2})")

    out = Path(__file__).resolve().parent.parent / "build"
    out.mkdir(exist_ok=True)
    for kind in ("iact", "weight"):
        print("wrote %s: %d cases, %d delivered beats" % write_rtl_vectors(kind, out))
