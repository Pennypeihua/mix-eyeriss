# check_torch.py
# 用不是本專題寫的工具（PyTorch torch.nn.functional.conv2d）驗證 golden 的期望值（2026-12-14）。
#
# 只讀資料、不寫任何檔案。卷積完全由 PyTorch 算，不呼叫 golden/ 裡任何計算卷積的函式；
# golden/mapper.py 只在比對 B 被 import，因為它的 numpy_ref 就是被比對的對象。
#
# 輸入：build/alexnet_q/00、build/alexnet_reg/00..23、build/alexnet_reg_fc/00 的每層 npz
#       （iact、weight、bias_q、stride、pad、groups、psum）。
#   fc6 在 npz 裡已經是 6×6 conv（iact 256×6×6、weight 4096×256×6×6），fc7 / fc8 是 1×1 conv
#   （iact C×1×1、weight M×C×1×1），跟 quantize.py 的處理方式相同，這裡直接照 npz 的形狀算。
#
# 計算：整數轉 float64 → conv2d（stride / padding / groups 照 npz，bias = bias_q）→ 檢查每個值
#   小數部分是 0、|值| < 2^53 → 轉 int64。
#   （AlexNet 最大的一個 psum 是 fc6 的 9216 項，|iact| ≤ 255、|weight| ≤ 128，總和遠小於 2^53，
#    float64 的每個部分和都是精確整數，跟加總順序無關。）
#
# 比對 A：PyTorch 結果 vs npz 的 psum（Python 整數模型，不 wrap），逐個比。
# 比對 B：PyTorch 結果套 20b 二補數 wrap，第 513 列（alexnet_reg/00）的 CONV3 vs mapper.numpy_ref。
# fc8 overflow：第 835 列（alexnet_reg_fc/00）超出 20b 的 psum，不 wrap / wrap 後的值
#   vs build/alexnet_stats/summary.json 的 fc8_overflow 紀錄。
#
# 用法（需要能 import torch 的環境，例如 CPU-only venv）：
#   cd golden && <venv>/python check_torch.py
# 全部一致 exit 0，否則印出第一個不一致的位置並 exit 1。

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as tf

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
LAYERS = ["conv1", "conv2", "conv3", "conv4", "conv5", "fc6", "fc7", "fc8"]
SETS = ["alexnet_q", "alexnet_reg", "alexnet_reg_fc"]
ONLY_00 = {"alexnet_q", "alexnet_reg_fc"}           # 這兩組只檢查第 00 張
LIM20 = 1 << 19


def wrap20(v):
    """20b 二補數 wrap（本檔自己寫，不用 golden 的）。"""
    return ((v + LIM20) & ((1 << 20) - 1)) - LIM20


def image_rows(set_name):
    """index → stats.csv 的列號，取自各 set 的 manifest。"""
    with open(BUILD / set_name / "manifest.json", encoding="utf-8") as f:
        man = json.load(f)
    return {im["index"]: im["row"] for im in man["images"]}


def torch_psum(d):
    x = torch.from_numpy(d["iact"].astype(np.float64))[None]
    w = torch.from_numpy(d["weight"].astype(np.float64))
    b = torch.from_numpy(d["bias_q"].astype(np.float64))
    y = tf.conv2d(x, w, b, stride=int(d["stride"]), padding=int(d["pad"]), groups=int(d["groups"]))[0].numpy()
    if not np.all(np.isfinite(y)):
        raise SystemExit("PyTorch 結果有 inf / NaN")
    if not np.all(y == np.floor(y)):
        raise SystemExit("PyTorch 結果有非整數")
    if not np.all(np.abs(y) < 2.0 ** 53):
        raise SystemExit("PyTorch 結果 |值| ≥ 2^53")
    return y.astype(np.int64)


def first_diff(a, b):
    idx = tuple(int(i) for i in np.argwhere(a != b)[0])
    return idx, int(a[idx]), int(b[idx])


def main():
    torch.set_grad_enabled(False)
    print(f"torch {torch.__version__}  numpy {np.__version__}")
    rows = []
    first_bad = None
    results = {}                                    # (set, index, layer) → torch psum（只留比對 B / fc8 要用的）
    for s in SETS:
        rmap = image_rows(s)
        idxs = sorted(p.name for p in (BUILD / s).iterdir() if p.is_dir())
        if s in ONLY_00:
            idxs = ["00"]
        for ix in idxs:
            for layer in LAYERS:
                d = np.load(BUILD / s / ix / f"{layer}.npz")
                y = torch_psum(d)
                ref = d["psum"].astype(np.int64)
                if y.shape != ref.shape:
                    raise SystemExit(f"{s}/{ix}/{layer}: 形狀不同 torch {y.shape} vs npz {ref.shape}")
                bad = int(np.count_nonzero(y != ref))
                if bad and first_bad is None:
                    first_bad = (f"{s}/{ix}/{layer}",) + first_diff(y, ref)
                rows.append((s, ix, rmap[ix], layer, y.size, bad, int(np.abs(y).max())))
                if (s, ix, layer) in (("alexnet_reg", "00", "conv3"), ("alexnet_reg_fc", "00", "fc8")):
                    results[(s, ix, layer)] = y

    # ---- 表 ----
    print(f"\n比對 A：PyTorch vs npz psum（不 wrap）")
    print(f"{'set':<15}{'idx':>4}{'row':>6}  {'layer':<6}{'n':>8}{'mismatch':>10}{'max|psum|':>11}{'>20b':>6}")
    for s, ix, row, layer, n, bad, mx in rows:
        print(f"{s:<15}{ix:>4}{row:>6}  {layer:<6}{n:>8}{bad:>10}{mx:>11}{'  *' if mx >= LIM20 else '':>6}")
    tot_n = sum(r[4] for r in rows)
    tot_bad = sum(r[5] for r in rows)
    print(f"合計 {len(rows)} 層、{tot_n} 個 psum、不一致 {tot_bad}")
    ok = tot_bad == 0
    if first_bad:
        print(f"第一個不一致：{first_bad[0]} index {first_bad[1]}  torch {first_bad[2]}  npz {first_bad[3]}")

    # ---- 比對 B ----
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mapper                                   # 只用 numpy_ref / load_layers 當被比對的對象
    reg_dir = BUILD / "alexnet_reg" / "00"
    row_b = image_rows("alexnet_reg")["00"]
    Ls, _ = mapper.load_layers("conv3", image_dir=reg_dir)
    npref = np.concatenate([mapper.numpy_ref(L) for L in Ls], axis=0)
    yw = wrap20(results[("alexnet_reg", "00", "conv3")])
    bad_b = int(np.count_nonzero(yw != npref)) if yw.shape == npref.shape else -1
    print(f"\n比對 B：wrap20(PyTorch) vs mapper.numpy_ref，第 {row_b} 列 CONV3："
          f"{yw.size} 個，不一致 {bad_b}，wrap 改變的值 {int(np.count_nonzero(yw != results[('alexnet_reg', '00', 'conv3')]))} 個")
    if bad_b:
        ok = False
        if bad_b > 0:
            print("  第一個不一致：index %s  wrap20(torch) %d  numpy_ref %d" % first_diff(yw, npref))

    # ---- fc8 overflow ----
    row_fc = image_rows("alexnet_reg_fc")["00"]
    y8 = results[("alexnet_reg_fc", "00", "fc8")].reshape(-1)
    ovf = [(int(m), int(y8[m]), int(wrap20(y8[m]))) for m in np.flatnonzero((y8 < -LIM20) | (y8 >= LIM20))]
    with open(BUILD / "alexnet_stats" / "summary.json", encoding="utf-8") as f:
        summ = json.load(f)
    rec = [im for im in summ["fc8_overflow"]["images"] if im["row"] == row_fc]
    want = [(o["channel"], o["psum"], o["wrapped"]) for o in rec[0]["overflow"]] if rec else None
    print(f"\nfc8 overflow，第 {row_fc} 列：")
    for m, v, w in ovf:
        print(f"  PyTorch  channel {m}: 不 wrap {v}，wrap 後 {w}")
    for m, v, w in want or []:
        print(f"  summary  channel {m}: 不 wrap {v}，wrap 後 {w}")
    same = want is not None and sorted(ovf) == sorted(want)
    print(f"  {'一致' if same else '不一致'}")
    ok = ok and same

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
