# quant_stats.py
# AlexNet 整數 reference 的全量統計 + 依統計挑 RTL regression 的圖（實驗計畫 v0.3 P4）。
#
# scale 一律沿用 build/alexnet_q（manifest.json 的 sx，00/*.npz 的 sw / weight / bias_q），不重新校正；
# 開始時用 quantize.quant_weight / quant_bias 重算一次，跟 npz 不完全相同就停。
#
# 步驟（子命令）：
#   run     第 --start..--end 列（預設 513..50000）逐張跑整數 reference + FP32，只記統計。
#           以 1000 列為一段（513–1512、1513–2512、…、49513–50000），一段寫一個
#           build/alexnet_stats/seg/rows_<first>_<last>.csv，已存在的段落跳過；--end 截斷的段落寫成同格式但範圍較短的檔，
#           merge 不會用它。--workers N：N 個 process 各跑一段。
#   merge   把 --start..--end（要對齊段落邊界）的完整段落接成 build/alexnet_stats/stats.csv（一張圖一列，依列號排序）
#   summary build/alexnet_stats/summary.json，統計範圍 = stats.csv 的列（記在 rows）
#   pick    挑 regression 圖，用 quantize.int_reference 寫 build/alexnet_reg/<序號>/<層>.npz + manifest.json；
#           fc8 overflow 個數最多的 1 張另存 build/alexnet_reg_fc（--which conv / fc / both）
#
# Run:  cd golden && python quant_stats.py run --parquet-dir ../test/imagenet/data --end 612
#       python quant_stats.py run --parquet-dir ../test/imagenet/data --workers 8
#       python quant_stats.py merge --start 513 --end 5512
#       python quant_stats.py summary --parquet-dir ...
#       python quant_stats.py pick --parquet-dir ...

import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

import quantize as qz

ROOT = qz.ROOT
Q_DIR = qz.OUT_DIR                                            # build/alexnet_q
STATS_DIR = os.path.join(ROOT, "build", "alexnet_stats")
SEG_DIR = os.path.join(STATS_DIR, "seg")
STATS_CSV = os.path.join(STATS_DIR, "stats.csv")
SUMMARY_JSON = os.path.join(STATS_DIR, "summary.json")
REG_DIR = os.path.join(ROOT, "build", "alexnet_reg")
REG_FC_DIR = os.path.join(ROOT, "build", "alexnet_reg_fc")       # fc8 overflow case，之後測 FC 用

FIRST_ROW, LAST_ROW = qz.EVAL_ROWS[0], 50000                  # 513..50000：校正（1–512）以外全部
SEG = 1000
N_ROWS = LAST_ROW - FIRST_ROW + 1                             # 49,488
FP32_BATCH = 25
PICK_LAYERS = ["conv1", "conv2", "conv3", "conv4", "conv5"]
RANDOM_SEED, RANDOM_N = 0, 5

LAYER_FIELDS = ["psum_min", "psum_max", "psum_ovf", "iact_zero_frac", "iact_max", "iact_min", "iact_at_limit"]
FIELDS = (["row", "parquet", "row_in_file", "sha256", "wnid", "label",
           "int_top1", "int_top5", "fp32_top1", "fp32_top5"]
          + [f"{n}_{f}" for n in qz.CONV_NAMES for f in LAYER_FIELDS])


# ----------------------------------------------------------------------------
# scale（沿用 build/alexnet_q）
# ----------------------------------------------------------------------------

def load_scales(q_dir=Q_DIR, mat=qz.MAT_PATH):
    """回傳 (convs, q, meta, q_manifest)。q 的 sx 來自 manifest、sw / qw / bias_q 來自 00/*.npz，
    並用 quant_weight / quant_bias 重算比對，不同就 SystemExit。"""
    with open(os.path.join(q_dir, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    convs, meta = qz.load_model(mat)
    q = dict(sx={}, sw={}, qw={}, bias_q={})
    bad = []
    for n in qz.CONV_NAMES:
        d = np.load(os.path.join(q_dir, "00", n + ".npz"))
        sx = float(man["layers"][n]["sx"])
        if float(d["sx"]) != sx:
            bad.append(f"{n}: manifest sx {sx} != npz sx {float(d['sx'])}")
        qw, sw = qz.quant_weight(convs[n]["w"])
        bq = qz.quant_bias(convs[n]["b"], sx, d["sw"])
        for key, mine, theirs in (("weight", qw, d["weight"]), ("sw", sw, d["sw"]), ("bias_q", bq, d["bias_q"])):
            if mine.dtype != theirs.dtype or not np.array_equal(mine, theirs):
                bad.append(f"{n}: recomputed {key} differs from 00/{n}.npz")
        q["sx"][n], q["sw"][n], q["qw"][n], q["bias_q"][n] = sx, d["sw"], d["weight"], d["bias_q"]
    if bad:
        raise SystemExit("scale check FAILED:\n  " + "\n  ".join(bad))
    return convs, q, meta, man


# ----------------------------------------------------------------------------
# 一張圖
# ----------------------------------------------------------------------------

def iact_stats(x, name):
    lo, hi = qz.iact_range(name)
    x = x.astype(np.int64)
    at = int(np.sum((x == hi) | (x == lo))) if name == "conv1" else int(np.sum(x == hi))
    return dict(iact_zero_frac=float(np.mean(x == 0)), iact_max=int(x.max()), iact_min=int(x.min()),
                iact_at_limit=at)


def int_stats(convs, q, xpre):
    """quantize 的整數 reference 流程（quant_iact → int_conv → next_iact … → fc8 logits）。
    回傳 (每層統計, fc8 logits, fc8 psum)。"""
    out = {}
    x = qz.quant_iact(xpre, q["sx"]["conv1"], "conv1")
    for i, n in enumerate(qz.CONV_NAMES):
        d = convs[n]
        st = iact_stats(x, n)
        psum = qz.int_conv(x, q["qw"][n], q["bias_q"][n], d)
        st.update(psum_min=int(psum.min()), psum_max=int(psum.max()),
                  psum_ovf=int(np.sum((psum < qz.PSUM_MIN) | (psum > qz.PSUM_MAX))))
        out[n] = st
        if n == "fc8":
            logits = qz.dequant_psum(psum, q["sx"][n], q["sw"][n]).reshape(-1)
        else:
            nxt = qz.CONV_NAMES[i + 1]
            x = qz.next_iact(psum, q["sx"][n], q["sw"][n], d["post"], q["sx"][nxt], nxt)
    return out, logits, psum.reshape(-1)


def hits(logits, label):
    t5 = qz.topk(logits)
    return int(t5[0] == label), int(label in t5)


# ----------------------------------------------------------------------------
# run：段落
# ----------------------------------------------------------------------------

def segments(start, end):
    """[start, end] 跟 1000 列對齊的段落交集，回傳 (first, last) list。"""
    out = []
    s0 = FIRST_ROW
    while s0 <= LAST_ROW:
        s1 = min(s0 + SEG - 1, LAST_ROW)
        a, b = max(s0, start), min(s1, end)
        if a <= b:
            out.append((a, b))
        s0 += SEG
    return out


def seg_path(a, b):
    return os.path.join(SEG_DIR, f"rows_{a:06d}_{b:06d}.csv")


def run_segment(args):
    """一段：回傳 (first, last, 張數, 秒數)。寫到暫存檔再改名，中斷不會留下半個段落。"""
    (a, b), parquet_dir, worker = args
    convs, q, meta, _ = load_scales()
    files = qz.parquet_files(parquet_dir)
    path = seg_path(a, b)
    rows, buf = [], []
    t0 = time.time()

    def flush():
        x = np.stack([e[1] for e in buf])
        lg = qz.forward_fp32(convs, x)
        for (rec, _), l in zip(buf, lg):
            rec["fp32_top1"], rec["fp32_top5"] = hits(l, rec["label"])
            rows.append(rec)
        buf.clear()

    for gr, fn, in_file, byts, label, path_in in qz.iter_rows(files, a, b):
        wnid = qz.check_label(meta, label, path_in)
        xpre = qz.preprocess(byts, meta)
        st, logits, _ = int_stats(convs, q, xpre)
        rec = dict(row=gr, parquet=fn, row_in_file=in_file, sha256=hashlib.sha256(byts).hexdigest(),
                   wnid=wnid, label=int(label))
        rec["int_top1"], rec["int_top5"] = hits(logits, label)
        for n, s in st.items():
            for f in LAYER_FIELDS:
                rec[f"{n}_{f}"] = s[f]
        buf.append((rec, xpre))
        if len(buf) == FP32_BATCH:
            flush()
        done = len(rows) + len(buf)
        if worker is None and done % 50 == 0:
            el = time.time() - t0
            print(f"  rows {a}–{b}: {done}/{b - a + 1}  {el / done:.2f} s/img", flush=True)
    if buf:
        flush()
    assert [r["row"] for r in rows] == list(range(a, b + 1)), (a, b, len(rows))
    write_csv(path + ".tmp", rows)
    os.replace(path + ".tmp", path)
    return a, b, len(rows), time.time() - t0


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def cmd_run(args):
    os.makedirs(SEG_DIR, exist_ok=True)
    load_scales()                                            # 先檢查一次 scale
    print("scale check: sx (manifest) / sw / weight / bias_q (00/*.npz) == quant_weight / quant_bias: OK")
    todo = [s for s in segments(args.start, args.end) if not os.path.exists(seg_path(*s))]
    skipped = len(segments(args.start, args.end)) - len(todo)
    total = sum(b - a + 1 for a, b in todo)
    print(f"rows {args.start}–{args.end}: {len(todo)} segments to run ({total} images), {skipped} already done")
    if not todo:
        return
    t0, done = time.time(), 0

    def report(a, b, n, sec):
        nonlocal done
        done += n
        el = time.time() - t0
        eta = el / done * (total - done)
        print(f"segment {a}–{b}: {n} images, {sec / n:.2f} s/img in its process | "
              f"{done}/{total} done, wall {el / done:.3f} s/img, ETA {eta / 3600:.2f} h", flush=True)

    if args.workers <= 1:
        for s in todo:
            report(*run_segment((s, args.parquet_dir, None)))
    else:
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"                              # 每個 worker 單執行緒，靠 process 平行
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for r in pool.imap_unordered(run_segment, [(s, args.parquet_dir, i) for i, s in enumerate(todo)]):
                report(*r)
    print(f"total wall {time.time() - t0:.0f} s, {(time.time() - t0) / total:.3f} s/img")


# ----------------------------------------------------------------------------
# merge / summary
# ----------------------------------------------------------------------------

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_merge(args):
    """把 [--start, --end] 的段落接起來；範圍要對齊段落邊界（或到 50000），缺段就停。"""
    aligned = (FIRST_ROW <= args.start < args.end <= LAST_ROW and (args.start - FIRST_ROW) % SEG == 0
               and (args.end == LAST_ROW or (args.end - FIRST_ROW + 1) % SEG == 0))
    if not aligned:
        raise SystemExit(f"rows {args.start}–{args.end} 沒有對齊 {SEG} 列的段落邊界")
    segs = segments(args.start, args.end)
    missing = [s for s in segs if not os.path.exists(seg_path(*s))]
    if missing:
        raise SystemExit(f"{len(missing)} segments missing, e.g. {missing[:3]}")
    rows = []
    for s in segs:
        rows += read_csv(seg_path(*s))
    assert [int(r["row"]) for r in rows] == list(range(args.start, args.end + 1))
    with open(STATS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.relpath(STATS_CSV, ROOT)}: {len(rows)} rows")


def load_stats():
    rows = read_csv(STATS_CSV)
    cols = {}
    for k in FIELDS:
        v = [r[k] for r in rows]
        if k in ("parquet", "sha256", "wnid"):
            cols[k] = np.array(v)
        elif k.endswith("zero_frac"):
            cols[k] = np.array(v, np.float64)
        else:
            cols[k] = np.array(v, np.int64)
    return cols


def wrap20(v):
    """20b 二補數 wrap（同 conv.wrap，向量版）。"""
    v = np.asarray(v, np.int64)
    return ((v - qz.PSUM_MIN) & ((1 << 20) - 1)) + qz.PSUM_MIN


def fc8_overflow(c, parquet_dir):
    """fc8 psum 超出 20b 的圖：(1) 超出的值是不是該圖 fc8 logits 的 top-1；
    (2) fc8 psum 照 20b wrap 時的 top-1 / top-5（全部圖）。沒 overflow 的圖 wrap 後 psum 不變，
    top-k 沿用 stats.csv；有 overflow 的圖重跑整數 reference 取完整 fc8 psum。"""
    import conv
    convs, q, meta, _ = load_scales()
    files = qz.parquet_files(parquet_dir)
    sx, sw = q["sx"]["fc8"], q["sw"]["fc8"]
    idx = np.nonzero(c["fc8_psum_ovf"] > 0)[0]
    top1_w, top5_w = c["int_top1"].copy(), c["int_top5"].copy()
    images = []
    for i in idx:
        row = int(c["row"][i])
        byts = fetch_bytes(files, row)
        assert hashlib.sha256(byts).hexdigest() == c["sha256"][i], row
        _, logits, psum = int_stats(convs, q, qz.preprocess(byts, meta))
        label = int(c["label"][i])
        assert hits(logits, label) == (c["int_top1"][i], c["int_top5"][i]), row
        over = np.nonzero((psum < qz.PSUM_MIN) | (psum > qz.PSUM_MAX))[0]
        assert len(over) == c["fc8_psum_ovf"][i], row
        pw = wrap20(psum)
        assert all(int(pw[m]) == conv.wrap(int(psum[m])) for m in over)
        lw = sw * sx * pw.astype(np.float64)
        t5, t5w = qz.topk(logits), qz.topk(lw)
        top1_w[i], top5_w[i] = hits(lw, label)
        images.append(dict(
            row=row, wnid=str(c["wnid"][i]), label=label,
            overflow=[dict(channel=int(m), psum=int(psum[m]), wrapped=int(pw[m]),
                           is_logits_top1=bool(m == t5[0]), is_label=bool(m == label)) for m in over],
            top5=[int(v) for v in t5], top1_hit=int(t5[0] == label), top5_hit=int(label in t5),
            wrapped_top5=[int(v) for v in t5w], wrapped_top1_hit=int(t5w[0] == label),
            wrapped_top5_hit=int(label in t5w)))
    n = len(c["row"])
    return dict(
        limitation="fc8 的 psum 在部分圖超出 20b；scale 維持不變（實驗計畫 v0.3 P0-2），不改規格，列為限制",
        images=images,
        overflow_is_top1=sum(all(o["is_logits_top1"] for o in im["overflow"]) for im in images),
        accuracy=dict(n=n,
                      no_wrap=dict(top1=float(c["int_top1"].mean()), top5=float(c["int_top5"].mean())),
                      wrap_20b=dict(top1=float(top1_w.mean()), top5=float(top5_w.mean())),
                      note="wrap_20b：只有 fc8 的 psum 照 20b 二補數 wrap，前面各層都沒有 overflow"))


def cmd_summary(args):
    c = load_stats()
    _, _, _, man = load_scales()
    n = len(c["row"])
    layers = {}
    for L in qz.CONV_NAMES:
        lo, hi = int(c[f"{L}_psum_min"].min()), int(c[f"{L}_psum_max"].max())
        ovf = c[f"{L}_psum_ovf"]
        z = c[f"{L}_iact_zero_frac"]
        layers[L] = dict(
            psum_min=lo, psum_max=hi,
            psum_min_pct_of_20b=100.0 * lo / qz.PSUM_MIN,             # min ÷ (−524288)
            psum_max_pct_of_20b=100.0 * hi / qz.PSUM_MAX,             # max ÷ 524287
            overflow_images=int(np.sum(ovf > 0)), overflow_total=int(ovf.sum()),
            iact_zero_frac_min=float(z.min()), iact_zero_frac_mean=float(z.mean()), iact_zero_frac_max=float(z.max()),
            iact_at_limit_images=int(np.sum(c[f"{L}_iact_at_limit"] > 0)),
            iact_max=int(c[f"{L}_iact_max"].max()))
    acc = {k: float(c[k].mean()) for k in ("fp32_top1", "fp32_top5", "int_top1", "int_top5")}
    acc.update(n=n, top1_diff_int_minus_fp32=acc["int_top1"] - acc["fp32_top1"],
               top5_diff_int_minus_fp32=acc["int_top5"] - acc["fp32_top5"])
    rows = c["row"]
    assert len(np.unique(rows)) == n and np.array_equal(rows, np.arange(rows[0], rows[0] + n))
    summary = dict(
        spec="實驗計畫 v0.3 P4",
        rows=dict(first=int(rows[0]), last=int(rows[-1]), n=n,
                  note=f"統計範圍 = stats.csv 的列（第 {int(rows[0])}–{int(rows[-1])} 列，共 {n} 張），"
                       f"不是第 {FIRST_ROW}–{LAST_ROW} 列全部"),
        model=dict(path=man["model"]["path"], sha256=qz.sha256_file(qz.MAT_PATH)),
        git_commit=qz.git_commit(),
        scales_from=dict(sx="build/alexnet_q/manifest.json", sw_weight_bias_q="build/alexnet_q/00/*.npz",
                         alexnet_q_git_commit=man["git_commit"], alexnet_q_model_sha256=man["model"]["sha256"]),
        psum_20b=[qz.PSUM_MIN, qz.PSUM_MAX],
        layers=layers, accuracy=acc,
        fc8_overflow=fc8_overflow(c, args.parquet_dir))
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(f"{'layer':6} {'psum min':>9} {'%':>6} {'psum max':>9} {'%':>6} {'ovf img':>7} {'ovf n':>7} "
          f"{'zero min':>8} {'mean':>6} {'max':>6} {'@limit img':>10}")
    for L, d in layers.items():
        print(f"{L:6} {d['psum_min']:>9} {d['psum_min_pct_of_20b']:6.1f} {d['psum_max']:>9} "
              f"{d['psum_max_pct_of_20b']:6.1f} {d['overflow_images']:>7} {d['overflow_total']:>7} "
              f"{d['iact_zero_frac_min']:8.3f} {d['iact_zero_frac_mean']:6.3f} {d['iact_zero_frac_max']:6.3f} "
              f"{d['iact_at_limit_images']:>10}")
    print(f"accuracy ({n}): FP32 top-1 {acc['fp32_top1'] * 100:.2f}% top-5 {acc['fp32_top5'] * 100:.2f}% | "
          f"int top-1 {acc['int_top1'] * 100:.2f}% top-5 {acc['int_top5'] * 100:.2f}%")
    fo = summary["fc8_overflow"]
    for im in fo["images"]:
        o = im["overflow"]
        print(f"  fc8 overflow row {im['row']:5d} label {im['label']:3d}: "
              + ", ".join(f"ch {x['channel']} psum {x['psum']} -> {x['wrapped']}"
                          f"{' (logits top-1)' if x['is_logits_top1'] else ''}{' (= label)' if x['is_label'] else ''}"
                          for x in o)
              + f" | top-1 {im['top5'][0]} -> wrapped {im['wrapped_top5'][0]}"
              f", hit {im['top1_hit']}/{im['top5_hit']} -> {im['wrapped_top1_hit']}/{im['wrapped_top5_hit']}")
    a = fo["accuracy"]
    print(f"fc8 overflow value is logits top-1 in {fo['overflow_is_top1']}/{len(fo['images'])} images")
    print(f"int reference ({a['n']}): no wrap top-1 {a['no_wrap']['top1'] * 100:.2f}% top-5 "
          f"{a['no_wrap']['top5'] * 100:.2f}% | fc8 20b wrap top-1 {a['wrap_20b']['top1'] * 100:.2f}% "
          f"top-5 {a['wrap_20b']['top5'] * 100:.2f}%")
    print(f"wrote {os.path.relpath(SUMMARY_JSON, ROOT)}")


# ----------------------------------------------------------------------------
# pick
# ----------------------------------------------------------------------------

def argbest(v, largest=True):
    """最大（或最小）值的第一個 index（同值取列號最小的）。"""
    return int(np.argmax(v) if largest else np.argmin(v))


def layer_span(layers):
    """["conv1", "conv2", "conv3"] → "conv1–3"（連號時），否則用頓號接起來。"""
    k = [int(L[4:]) for L in layers]
    if len(k) > 1 and k == list(range(k[0], k[-1] + 1)):
        return f"conv{k[0]}–{k[-1]}"
    return "、".join(layers)


def choose(c):
    """回傳 {index: [原因, …]}，原因 = (說明, 統計欄位, 值)。"""
    reasons = {}

    def add(i, why, key):
        v = c[key][i]
        reasons.setdefault(i, []).append(dict(reason=why, field=key, value=v.item()))

    # (d) 沒有圖碰到上限、且 iact max 有多張同值的層：原因記為一般情況
    tie_layers = [L for L in PICK_LAYERS if c[f"{L}_iact_at_limit"].max() == 0
                  and np.sum(c[f"{L}_iact_max"] == c[f"{L}_iact_max"].max()) > 1]
    tie_text = layer_span(tie_layers)
    for L in PICK_LAYERS:
        absmax = np.maximum(-c[f"{L}_psum_min"], c[f"{L}_psum_max"])
        i = argbest(absmax)
        reasons.setdefault(i, []).append(dict(reason=f"{L} (a) max |psum|", field=f"{L}_psum_min/max",
                                              value=[int(c[f"{L}_psum_min"][i]), int(c[f"{L}_psum_max"][i])]))
        add(argbest(c[f"{L}_iact_zero_frac"]), f"{L} (b) max iact zero fraction", f"{L}_iact_zero_frac")
        add(argbest(c[f"{L}_iact_zero_frac"], False), f"{L} (c) min iact zero fraction", f"{L}_iact_zero_frac")
        if c[f"{L}_iact_at_limit"].max() > 0:
            add(argbest(c[f"{L}_iact_at_limit"]), f"{L} (d) most iact at limit", f"{L}_iact_at_limit")
        elif L in tie_layers:
            add(argbest(c[f"{L}_iact_max"]),
                f"{L} (d) 一般情況（{tie_text} 沒有圖碰到上限，同值時取列號最小）", f"{L}_iact_max")
        else:
            add(argbest(c[f"{L}_iact_max"]), f"{L} (d) no image at limit -> max iact", f"{L}_iact_max")
        if c[f"{L}_psum_ovf"].max() > 0:
            add(argbest(c[f"{L}_psum_ovf"]), f"{L} (e) overflow case: most psum outside 20b", f"{L}_psum_ovf")
    # (f) 從 stats.csv 實際跑完的列（依列號排序）抽，不重複；抽到已挑過的圖只合併原因，不重抽
    rng = np.random.default_rng(RANDOM_SEED)
    for i in sorted(rng.choice(len(c["row"]), RANDOM_N, replace=False).tolist()):
        reasons.setdefault(i, []).append(dict(reason=f"(f) random, seed {RANDOM_SEED}", field=None, value=None))
    return reasons


def fetch_bytes(files, row):
    for gr, _, _, byts, _, _ in qz.iter_rows(files, row, row):
        return byts
    raise KeyError(row)


def write_reg(out_dir, picks, c, convs, q, meta, man, files, extra):
    """picks = [(index into c, [原因…]), …]，依序存 <out_dir>/<序號>/<層>.npz + manifest.json。"""
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} 已存在，先移走再跑（不覆蓋）")
    os.makedirs(out_dir)
    images = []
    for idx, (i, why) in enumerate(picks):
        row = int(c["row"][i])
        byts = fetch_bytes(files, row)
        assert hashlib.sha256(byts).hexdigest() == c["sha256"][i], row
        ranges, logits = qz.int_reference(convs, meta, q, byts, os.path.join(out_dir, f"{idx:02d}"))
        for L, (lo, hi) in ranges.items():
            assert (lo, hi) == (c[f"{L}_psum_min"][i], c[f"{L}_psum_max"][i]), (row, L)
        st = {L: {f: c[f"{L}_{f}"][i].item() for f in LAYER_FIELDS} for L in qz.CONV_NAMES}
        images.append(dict(index=f"{idx:02d}", row=row, parquet=str(c["parquet"][i]),
                           row_in_file=int(c["row_in_file"][i]), sha256=str(c["sha256"][i]),
                           wnid=str(c["wnid"][i]), label=int(c["label"][i]),
                           reasons=why, reason_text=", ".join(w["reason"] for w in why),
                           int_top1=int(c["int_top1"][i]), int_top5=int(c["int_top5"][i]),
                           fp32_top1=int(c["fp32_top1"][i]), fp32_top5=int(c["fp32_top5"][i]),
                           stats=st))
        print(f"  {idx:02d} row {row:5d} {c['wnid'][i]}: {images[-1]['reason_text']}", flush=True)
    manifest = dict(model=man["model"], git_commit=qz.git_commit(),
                    scales_from=dict(sx="build/alexnet_q/manifest.json", sw_weight_bias_q="build/alexnet_q/00/*.npz",
                                     alexnet_q_git_commit=man["git_commit"]),
                    stats=os.path.relpath(STATS_CSV, ROOT).replace("\\", "/"),
                    layers={L: {k: man["layers"][L][k] for k in ("sx", "sx_log2", "sw_log2", "stride", "pad", "groups")}
                            for L in qz.CONV_NAMES},
                    **extra, images=images)
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print(f"wrote {len(images)} images to {os.path.relpath(out_dir, ROOT)}")


def cmd_pick(args):
    c = load_stats()
    convs, q, meta, man = load_scales()
    files = qz.parquet_files(args.parquet_dir)
    if args.which in ("conv", "both"):
        picks = sorted(choose(c).items(), key=lambda kv: c["row"][kv[0]])
        write_reg(REG_DIR, picks, c, convs, q, meta, man, files,
                  dict(spec="實驗計畫 v0.3 P4 (3)", pick_layers=PICK_LAYERS, random_seed=RANDOM_SEED))
    if args.which in ("fc", "both"):
        ovf = c["fc8_psum_ovf"]
        if ovf.max() == 0:
            print("no fc8 overflow: build/alexnet_reg_fc not written")
            return
        i = argbest(ovf)                                     # 個數最多，同值取列號最小
        why = [dict(reason="fc8 overflow case: most psum outside 20b (ties: lowest row)",
                    field="fc8_psum_ovf", value=int(ovf[i]))]
        write_reg(REG_FC_DIR, [(i, why)], c, convs, q, meta, man, files,
                  dict(spec="實驗計畫 v0.3 P4 (3)：fc8 overflow case，之後測 FC 用，不在 conv regression",
                       overflow_images=int(np.sum(ovf > 0)), max_overflow_count=int(ovf.max()),
                       tied_images=int(np.sum(ovf == ovf.max()))))


def main(argv=None):
    ap = argparse.ArgumentParser(description="AlexNet integer-reference statistics (P4)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--parquet-dir", required=True)
    r.add_argument("--start", type=int, default=FIRST_ROW)
    r.add_argument("--end", type=int, default=LAST_ROW)
    r.add_argument("--workers", type=int, default=1)
    m = sub.add_parser("merge")
    m.add_argument("--start", type=int, default=FIRST_ROW)
    m.add_argument("--end", type=int, default=LAST_ROW)
    sm = sub.add_parser("summary")
    sm.add_argument("--parquet-dir", required=True, help="fc8 overflow 的圖要重跑取完整 psum")
    p = sub.add_parser("pick")
    p.add_argument("--parquet-dir", required=True)
    p.add_argument("--which", choices=["conv", "fc", "both"], default="both")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        args.start, args.end = max(args.start, FIRST_ROW), min(args.end, LAST_ROW)
    {"run": cmd_run, "merge": cmd_merge, "summary": cmd_summary, "pick": cmd_pick}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
