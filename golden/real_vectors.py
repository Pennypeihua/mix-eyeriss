# real_vectors.py
# 用真實資料（AlexNet 整數 reference 的 npz）產生 tb/top/top_conv_tb.v 的測資：
# 一層 CONV 的一個子區塊，1 cluster（eyeriss_top 1×1）。
#
# 輸入：build/alexnet_reg/<序號>/<層>.npz（quant_stats.py pick 的輸出，格式同 build/alexnet_q）
#       iact（C×H×W，pad 前）、weight（M×C/G×R×S）、bias_q、stride、pad、groups
# 子區塊（參數，之後逐步放大）：
#   output 第 e0 .. e0+E−1 列（E = 4：cluster.py 的 mapping 一個 PE column 算一列 output，COLS = 4）
#   input channel c0 .. c1−1（每趟 C0 個，P = C / C0）、output channel m0 .. m1−1（T 個 tile，依 M 切，B46）
#   iact 先補 pad，取第 e0 .. e0+E+R−2 列、整個寬度
#   bias = bias_q[m0:m1]；iact unsigned（conv2–fc8 是 UINT8）、iact / weight 都用 CSC（sparse）
# 輸出：layer dict（同 cluster.layer() 的欄位）→ command.from_cluster（T = 1）或 command.tiled（T ≥ 2）
#       → command.write_vectors → build/<name>_vectors.hex
#
# 獨立檢查（independent_check）：numpy int64 直接從 npz 算這個子區塊（只加 c0..c1−1 的貢獻），
# 跟 hex 檔裡的期望輸出（每個 psum bank 的 entry 拆回 20b psum）逐一比對。
#
# Run:  cd golden && python real_vectors.py                       （預設：CONV3 第 513 列那張的子區塊）
#       python real_vectors.py --cin 0 5 --cout 0 32 --rows 0 4 --T 1

import argparse
import os
import sys

import numpy as np

import cluster as C
import command as Cmd
from conv import wrap
from pe_mapping import map_pe, WEIGHT_PAIRS_MAX, IACT_WINDOW_MAX
from glb import PSUM

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NPZ = os.path.join(ROOT, "build", "alexnet_reg", "00", "conv3.npz")
OUT = os.path.join(ROOT, "build", "top_conv3_sub_vectors.hex")
LANE = 20


def load(npz=NPZ):
    d = np.load(npz)
    return {k: d[k] for k in d.files}


def sub_layer(d, rows=(0, 4), cin=(0, 5), cout=(0, 32), C0=5, iact_signed=False):
    """npz → cluster.layer() 格式的 dict。rows = output 列 [e0, e1)，cin / cout = channel [a, b)。"""
    assert int(d["groups"]) == 1, "groups > 1 的層還沒支援（每組要分開算）"
    assert int(d["stride"]) == 1, "cluster.py 的 mapping 只做 stride 1"
    M_all, Cg, R, S = d["weight"].shape
    p = int(d["pad"])
    xpad = np.pad(d["iact"].astype(np.int64), ((0, 0), (p, p), (p, p)))
    e0, e1 = rows
    E = e1 - e0
    assert E == C.COLS, f"E = {E}：cluster.py 的 mapping 一次算 {C.COLS} 列 output（依 output 列切 tile 還沒支援，B46）"
    assert 0 <= e0 and e1 + R - 1 <= xpad.shape[1], (rows, xpad.shape)
    a, b = cin
    ma, mb = cout
    Cn = b - a
    assert Cn % C0 == 0, f"C = {Cn} 不是 C0 = {C0} 的倍數"
    x = xpad[a:b, e0:e1 + R - 1, :]                                # C × (E+R−1) × Wpad
    W = d["weight"][ma:mb, a:b].astype(np.int64)                    # M × C × R × S
    bias = d["bias_q"][ma:mb].astype(np.int64)
    lo, hi = (-128, 127) if iact_signed else (0, 255)
    assert x.min() >= lo and x.max() <= hi, "iact 超出 8b 範圍"
    return dict(C=Cn, M=mb - ma, H=x.shape[1], Wd=x.shape[2], R=R, S=S, C0=C0, P=Cn // C0,
                x=x.tolist(), W=W.tolist(), bias=bias.tolist(),
                iact_dense=False, wght_dense=False, iact_signed=iact_signed)


def records(name, L, T):
    return Cmd.from_cluster(name, L) if T == 1 else Cmd.tiled(name, L, T)


# ----------------------------------------------------------------------------
# 獨立檢查
# ----------------------------------------------------------------------------

def numpy_ref(d, rows, cin, cout):
    """int64，直接從 npz：out[m, e, f] = bias_q[m] + Σ_{c∈cin, r, s} W[m,c,r,s] · xpad[c, e+r, f+s]。"""
    p = int(d["pad"])
    xpad = np.pad(d["iact"].astype(np.int64), ((0, 0), (p, p), (p, p)))
    w = d["weight"].astype(np.int64)
    _, _, R, S = w.shape
    e0, e1 = rows
    a, b = cin
    ma, mb = cout
    Fo = xpad.shape[2] - S + 1
    out = np.repeat(d["bias_q"][ma:mb].astype(np.int64)[:, None, None], e1 - e0, 1).repeat(Fo, 2)
    for r in range(R):
        for s in range(S):
            xs = xpad[a:b, e0 + r:e1 + r, s:s + Fo]                 # C × E × F
            out += np.einsum("mc,cef->mef", w[ma:mb, a:b, r, s], xs)
    return out


def read_outputs(path):
    """hex 檔 → [layer][cluster][bank] 的 entry list（top_conv_tb.v 的格式）。"""
    with open(path) as f:
        lines = [ln.split() for ln in f if ln.strip()]
    i, layers = 0, []
    while lines[i][0] != "E":
        assert lines[i][0] == "L", lines[i][:2]
        n_cl = int(lines[i][1], 16)
        i += 2                                                      # L, C
        for _ in range(n_cl):
            for port in range(10):
                i += 2 if 3 <= port < 6 else 1                      # weight 多一行 chunk 長度
        outs = []
        for _ in range(n_cl):
            banks = []
            for _ in range(4):
                n = int(lines[i][0], 16)
                banks.append([int(v, 16) for v in lines[i][1:1 + n]])
                assert len(banks[-1]) == n
                i += 1
            outs.append(banks)
        layers.append(outs)
    return layers


def unpack(entries, m0, F):
    """一個 psum bank 的 entry（每個 output 位置 ceil(m0/2) 個，{lane1, lane0}）→ m0 × F 的 20b signed psum。"""
    k = -(-m0 // 2)
    assert len(entries) == k * F, (len(entries), k, F)
    v = np.zeros((2 * k, F), np.int64)
    for f in range(F):
        for j in range(k):
            e = entries[f * k + j]
            for lane in range(2):
                u = (e >> (LANE * lane)) & ((1 << LANE) - 1)
                v[2 * j + lane, f] = u - (1 << LANE) if u >> (LANE - 1) else u
    return v[:m0]


def independent_check(d, path, rows, cin, cout, T):
    ref = numpy_ref(d, rows, cin, cout)                             # M × E × F
    M, E, F = ref.shape
    m0 = M // T
    lay = read_outputs(path)
    assert len(lay) == 1 and len(lay[0]) == 1, "一層、一個 cluster"
    banks = lay[0][0]
    # T 個 tile 的輸出依序接在同一個 bank 裡（command.streams）
    got = np.zeros_like(ref)
    for j in range(E):                                              # bank j = output 第 j 列
        per = -(-m0 // 2) * F
        assert len(banks[j]) == per * T, (j, len(banks[j]), per, T)
        for t in range(T):
            got[t * m0:(t + 1) * m0, j] = unpack(banks[j][t * per:(t + 1) * per], m0, F)
    inside = bool(ref.min() >= -(1 << 19) and ref.max() < (1 << 19))
    want = ref if inside else np.vectorize(wrap)(ref)
    diff = int(np.sum(got != want))
    return dict(n=int(ref.size), mismatches=diff, psum_min=int(ref.min()), psum_max=int(ref.max()),
                within_20b=inside)


# ----------------------------------------------------------------------------
# SPad / GLB 用量
# ----------------------------------------------------------------------------

def usage(L, T):
    """每趟每顆用到的 PE 的壓縮 weight 數（≤ 192）、iact window entry 數（≤ 16）、psum bank entry 數（≤ 384）。"""
    M, C0, R, S, P = L["M"], L["C0"], L["R"], L["S"], L["P"]
    m0 = M // T
    pes = []
    for t in range(T):
        for q in range(P):
            cs = range(q * C0, (q + 1) * C0)
            for i in range(R):
                Wi = [[L["W"][m][c][i] for c in cs] for m in range(t * m0, (t + 1) * m0)]
                for j in range(C.COLS):
                    xr = [L["x"][c][i + j] for c in cs]
                    mp = map_pe(xr, Wi, m0, C0, S, 1, L["iact_signed"], L["iact_dense"], L["wght_dense"],
                                layer=f"tile{t} pass{q} PE({i},{j})")
                    pes.append(dict(tile=t, pass_=q, i=i, j=j, weight_pairs=mp.weight_pairs,
                                    iact_words_max=max(mp.iact_words)))
    F = L["Wd"] - S + 1
    psum_entries = -(-m0 // 2) * F                                  # 一個 tile 在一個 psum bank 的 entry 數
    return pes, psum_entries


def zero_stats(d, L, rows, cin):
    x = np.array(L["x"])
    w = np.array(L["W"])
    p = int(d["pad"])
    e0, e1 = rows
    a, b = cin
    R = L["R"]
    # pad 前的 iact 裡，子區塊用到的範圍（pad 的列 / 行不算）
    h0, h1 = max(e0 - p, 0), min(e1 + R - 1 - p, d["iact"].shape[1])
    raw = d["iact"][a:b, h0:h1, :]
    return dict(iact_zero_frac_with_pad=float(np.mean(x == 0)), iact_n_with_pad=int(x.size),
                iact_zero_frac_no_pad=float(np.mean(raw == 0)), iact_n_no_pad=int(raw.size),
                weight_zero_frac=float(np.mean(w == 0)), weight_n=int(w.size))


def main(argv=None):
    ap = argparse.ArgumentParser(description="real-data vectors for top_conv_tb (1×1)")
    ap.add_argument("--npz", default=NPZ)
    ap.add_argument("--rows", type=int, nargs=2, default=[0, 4], help="output 列 [e0, e1)")
    ap.add_argument("--cin", type=int, nargs=2, default=[0, 5], help="input channel [a, b)")
    ap.add_argument("--cout", type=int, nargs=2, default=[0, 32], help="output channel [a, b)")
    ap.add_argument("--C0", type=int, default=5)
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    rows, cin, cout = tuple(args.rows), tuple(args.cin), tuple(args.cout)

    d = load(args.npz)
    L = sub_layer(d, rows, cin, cout, args.C0)
    name = f"{os.path.basename(os.path.dirname(args.npz))}/{os.path.basename(args.npz)} " \
           f"rows {rows} cin {cin} cout {cout} T={args.T}"
    rec = records(name, L, args.T)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    Cmd.write_vectors([rec], args.out)
    print(f"{name}: C={L['C']} M={L['M']} H={L['H']} Wd={L['Wd']} R={L['R']} S={L['S']} "
          f"C0={L['C0']} P={L['P']} T={args.T}")
    print(f"wrote {os.path.relpath(args.out, ROOT)}")

    chk = independent_check(d, args.out, rows, cin, cout, args.T)
    print(f"independent numpy int64 check: {chk['n'] - chk['mismatches']}/{chk['n']} psums match "
          f"(range {chk['psum_min']}..{chk['psum_max']}, within 20b: {chk['within_20b']})")

    pes, psum_entries = usage(L, args.T)
    wp = [p["weight_pairs"] for p in pes]
    iw = [p["iact_words_max"] for p in pes]
    print(f"weight pairs per PE (<= {WEIGHT_PAIRS_MAX}): min {min(wp)} max {max(wp)}")
    for p in pes:
        print(f"  tile {p['tile']} pass {p['pass_']} PE({p['i']},{p['j']}): weight pairs {p['weight_pairs']:3d}, "
              f"iact window entries max {p['iact_words_max']:2d}")
    print(f"iact window (<= {IACT_WINDOW_MAX}): C0·S = {L['C0'] * L['S']}, entries as stored max {max(iw)}")
    print(f"psum bank entries (<= {PSUM['depth']}): {psum_entries} per tile per bank")
    z = zero_stats(d, L, rows, cin)
    print(f"iact zero fraction: {z['iact_zero_frac_with_pad']:.4f} of {z['iact_n_with_pad']} (with pad), "
          f"{z['iact_zero_frac_no_pad']:.4f} of {z['iact_n_no_pad']} (without pad)")
    print(f"weight zero fraction: {z['weight_zero_frac']:.4f} of {z['weight_n']}")
    if chk["mismatches"]:
        raise SystemExit("independent check FAILED")


if __name__ == "__main__":
    main(sys.argv[1:])
