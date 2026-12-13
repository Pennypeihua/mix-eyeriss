# quantize.py
# AlexNet（Eyeriss v2 §V 的 sparse AlexNet，ref [14]）的 INT8 量化 reference
# （實驗計畫 v0.3 P0-2 / P1）。
#
# 輸入：test/original/AlexNet_EnergyAwarePruning.mat（MatConvNet DagNN，讀檔沿用 alexnet_model.py）
#       Hugging Face ILSVRC/imagenet-1k validation parquet（--parquet-dir）
# 輸出：build/alexnet_q/<序號>/<層>.npz、build/alexnet_q/manifest.json
#
# 列號：parquet 檔名排序後串起來，第 1 列 = 第一個檔的第一列（1-based）。
#   第 1–512 列：iact scale 校正；第 513–1512 列：FP32 檢查；第 513 列起前 20 個不同類別：regression。
#
# 規格（實驗計畫 v0.3 P0-2）：
#   weight：signed INT8 −127..127，per output channel，scale = 2^ceil(log2(max|w| / 127))，全 0 的 channel scale = 1
#   iact  ：per layer，min-max（前 512 張的 FP32 activation）。conv1 signed −127..127、scale = 2^ceil(log2(max|x| / 127))；
#           conv2–fc8 UINT8 0..255、scale = 2^ceil(log2(max x / 255))
#   捨入 RNE（np.rint），超出範圍 saturate，zero-point 0
#   bias_q[m] = RNE(bias[m] / (sx · sw[m]))，saturate 到 signed 20b
#   每層：psum = Σ qx·qw + bias_q（int64，不 wrap）→ y = psum · sx · sw[m] → ReLU / LRN / pool（照 .mat）
#         → 用下一層的 scale 量化；fc8 的 logits = psum · sx · sw[m]
#
# MatConvNet 語意（照 .mat 的 layer 定義，不是實驗計畫寫的；見回報的未定義項目）：
#   LRN  y = x · (kappa + alpha · Σ_{N 個 channel} x²)^(−beta)，alpha 不除以 N，window 是 [k−⌊(N−1)/2⌋, k+⌈(N−1)/2⌉]
#   pool max，pad [t b l r] 的位置不參與取 max，輸出 = ⌊(H + t + b − pool) / stride⌋ + 1
#   fc6 = 6×6 conv；fc7 / fc8 的 weight 是 (M, C, 1, 1)，iact 是 C×1×1
#   DropOut 在 inference 是 identity；SoftMax 不影響排名，logits 直接取 top-k
#
# Run:  cd golden && python quantize.py --parquet-dir ../test/imagenet/data

import argparse
import glob
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

import alexnet_model as am

ROOT = am.ROOT
MAT_PATH = os.path.join(ROOT, "test", "original", "AlexNet_EnergyAwarePruning.mat")
OUT_DIR = os.path.join(ROOT, "build", "alexnet_q")

CALIB_ROWS = (1, 512)          # 1-based，含頭尾
EVAL_ROWS = (513, 1512)
REG_START, REG_COUNT = 513, 20

PSUM_MIN, PSUM_MAX = -(1 << 19), (1 << 19) - 1
W_Q = 127
CONV_NAMES = ["conv1", "conv2", "conv3", "conv4", "conv5", "fc6", "fc7", "fc8"]


# ----------------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------------

def load_model(path=MAT_PATH):
    """回傳 (convs, meta)。convs[name] = {w (M,C/G,R,S) float32, b, stride, pad, groups, post}；
    post = 這個 conv 之後、下一個 conv 之前的 op（relu / lrn / pool），照 .mat 的順序。"""
    mat = am.load_mat(path)
    layers = am.parse(mat)
    lrn_param = {l.name: [float(v) for v in np.atleast_1d(l.block.param)]
                 for l in np.atleast_1d(mat["layers"]) if l.type == "dagnn.LRN"}
    convs, cur = {}, None
    for d in layers:
        t = d["type"]
        if t == "dagnn.Conv":
            w, b = am.to_pytorch(d)
            st, pd = d["stride"], d["pad"]
            assert st[0] == st[1] and len(set(pd)) == 1, (d["name"], st, pd)   # 都是對稱的
            cur = dict(name=d["name"], w=w.astype(np.float32), b=np.asarray(b, np.float32),
                       stride=st[0], pad=pd[0], groups=d["groups"], post=[])
            convs[d["name"]] = cur
        elif t == "dagnn.ReLU":
            cur["post"].append(("relu",))
        elif t == "dagnn.LRN":
            cur["post"].append(("lrn", lrn_param[d["name"]]))
        elif t == "dagnn.Pooling":
            assert d["method"] == "max", d
            cur["post"].append(("pool", d["poolSize"], d["stride"], d["pad"]))
        elif t in ("dagnn.DropOut", "dagnn.SoftMax"):
            pass
        else:
            raise ValueError(f"unknown layer type {t}")
    assert list(convs) == CONV_NAMES, list(convs)
    n = mat["meta"].normalization
    meta = dict(imageSize=am._ints(n.imageSize)[:2], border=am._ints(n.border),
                interpolation=str(n.interpolation),
                averageImage=np.asarray(n.averageImage, np.float64),     # H × W × 3
                classes=[str(c) for c in np.atleast_1d(mat["meta"].classes.name)])
    return convs, meta


# ----------------------------------------------------------------------------
# 運算（batch：N × C × H × W）
# ----------------------------------------------------------------------------

def im2col(x, r, s, u, pad):
    """N×C×H×W → N × (C·R·S) × (E·F)；C 為最外層，順序同 weight.reshape(M, C·R·S)。"""
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(x, (r, s), axis=(2, 3))[:, :, ::u, ::u]
    n, c, e, f = win.shape[:4]
    cols = win.transpose(0, 1, 4, 5, 2, 3).reshape(n, c * r * s, e * f)
    return cols, e, f


def conv(x, w, stride, pad, groups):
    """x N×C×H×W、w M×(C/G)×R×S，dtype 跟著輸入（float32 或 int64）。各組分開算，output 依序接起來。"""
    n, c = x.shape[:2]
    m, cg, r, s = w.shape
    assert c == cg * groups and m % groups == 0
    mg = m // groups
    outs = []
    for g in range(groups):
        cols, e, f = im2col(x[:, g * cg:(g + 1) * cg], r, s, stride, pad)
        wg = w[g * mg:(g + 1) * mg].reshape(mg, cg * r * s)
        outs.append(np.matmul(wg, cols).reshape(n, mg, e, f))
    return np.concatenate(outs, axis=1)


def lrn(x, param):
    n, kappa, alpha, beta = param
    n = int(n)
    lo, hi = (n - 1) // 2, n - 1 - (n - 1) // 2
    sq = np.pad(x * x, ((0, 0), (lo, hi), (0, 0), (0, 0)))
    ssum = sum(sq[:, i:i + x.shape[1]] for i in range(n))
    return x * (kappa + alpha * ssum) ** (-beta)


def maxpool(x, size, stride, pad):
    t, b, l, r = pad
    x = np.pad(x, ((0, 0), (0, 0), (t, b), (l, r)), constant_values=-np.inf)
    win = np.lib.stride_tricks.sliding_window_view(x, tuple(size), axis=(2, 3))
    return win[:, :, ::stride[0], ::stride[1]].max(axis=(4, 5))


def apply_post(y, post):
    for op in post:
        if op[0] == "relu":
            y = np.maximum(y, 0)
        elif op[0] == "lrn":
            y = lrn(y, op[1])
        elif op[0] == "pool":
            y = maxpool(y, *op[1:])
    return y


def forward_fp32(convs, x, record=None):
    """FP32 推論，x N×3×227×227。record：dict，記每層輸入的 max|x| / max x。回傳 logits N×1000。"""
    for name in CONV_NAMES:
        d = convs[name]
        if record is not None:
            v = float(np.abs(x).max()) if name == "conv1" else float(x.max())
            record[name] = max(record.get(name, -np.inf), v)
        x = conv(x, d["w"], d["stride"], d["pad"], d["groups"]) + d["b"][None, :, None, None]
        x = apply_post(x, d["post"])
    return x.reshape(x.shape[0], -1)


# ----------------------------------------------------------------------------
# 量化
# ----------------------------------------------------------------------------

def pow2_scale(maxval, qmax):
    """2^ceil(log2(maxval / qmax))，整數指數算法避免 log2 的浮點誤差。"""
    r = maxval / qmax
    e = math.ceil(math.log2(r))
    while 2.0 ** e < r:
        e += 1
    while 2.0 ** (e - 1) >= r:
        e -= 1
    return 2.0 ** e


def quant_weight(w):
    """per output channel；回傳 (qw int8, sw float64 (M,))。"""
    m = w.shape[0]
    mx = np.abs(w.astype(np.float64)).reshape(m, -1).max(axis=1)
    sw = np.array([pow2_scale(v, W_Q) if v > 0 else 1.0 for v in mx])
    qw = np.clip(np.rint(w.astype(np.float64) / sw[:, None, None, None]), -W_Q, W_Q)
    return qw.astype(np.int8), sw


def iact_range(name):
    return (-127, 127) if name == "conv1" else (0, 255)


def quant_iact(x, sx, name):
    lo, hi = iact_range(name)
    q = np.clip(np.rint(np.asarray(x, np.float64) / sx), lo, hi)
    return q.astype(np.int8 if name == "conv1" else np.uint8)


def quant_bias(b, sx, sw):
    q = np.rint(np.asarray(b, np.float64) / (sx * sw))
    return np.clip(q, PSUM_MIN, PSUM_MAX).astype(np.int32)


def dequant_psum(psum, sx, sw):
    """y = psum · sx · sw[m]（float64），psum M×E×F。"""
    return psum.astype(np.float64) * sx * sw[:, None, None]


def next_iact(psum, sx, sw, post, sx_next, name_next):
    """上一層 psum → 下一層的整數 iact（P0-2 的流程，test_golden 也用它）。"""
    y = apply_post(dequant_psum(psum, sx, sw)[None], post)[0]
    if name_next in ("fc7", "fc8"):
        y = y.reshape(-1, 1, 1)
    return quant_iact(y, sx_next, name_next)


def int_conv(q_in, qw, bias_q, d):
    """psum = Σ qx·qw + bias_q，int64，不 wrap。q_in C×H×W。"""
    x = q_in.astype(np.int64)[None]
    return conv(x, qw.astype(np.int64), d["stride"], d["pad"], d["groups"])[0] \
        + bias_q.astype(np.int64)[:, None, None]


# ----------------------------------------------------------------------------
# 資料
# ----------------------------------------------------------------------------

def parquet_files(parquet_dir):
    fs = sorted(glob.glob(os.path.join(parquet_dir, "validation-*.parquet")))
    if not fs:
        raise SystemExit(f"{parquet_dir} 底下沒有 validation-*.parquet")
    return fs


def iter_rows(files, first, last):
    """依序 yield (列號 1-based, 檔名, 檔內列號 0-based, image bytes, label, path)，first..last 含頭尾。"""
    import pyarrow.parquet as pq
    row = 0
    for fn in files:
        pf = pq.ParquetFile(fn)
        n = pf.metadata.num_rows
        if row + n < first:
            row += n
            continue
        in_file = 0
        for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
            imgs = batch.column("image")
            labels = batch.column("label").to_pylist()
            byts = imgs.field("bytes").to_pylist()
            paths = imgs.field("path").to_pylist()
            for i in range(batch.num_rows):
                gr = row + in_file + 1
                if gr > last:
                    return
                if gr >= first:
                    yield gr, os.path.basename(fn), in_file, byts[i], labels[i], paths[i]
                in_file += 1
        row += n


def preprocess(img_bytes, meta):
    """短邊縮到 imageSize + border（256），bicubic，中央裁 227，減 averageImage → 3×227×227 float32（RGB，0–255 尺度）。"""
    from PIL import Image
    h, w = meta["imageSize"]
    side = h + meta["border"][0]
    assert meta["interpolation"] == "bicubic"
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    iw, ih = im.size
    sc = side / min(iw, ih)
    im = im.resize((max(w, int(round(iw * sc))), max(h, int(round(ih * sc)))), Image.BICUBIC)
    iw, ih = im.size
    left, top = (iw - w) // 2, (ih - h) // 2
    im = im.crop((left, top, left + w, top + h))
    x = np.asarray(im, np.float64) - meta["averageImage"]
    return np.ascontiguousarray(x.transpose(2, 0, 1)).astype(np.float32)


def check_label(meta, label, path):
    """HF label → .mat 的 WordNet ID；檔名裡的 synset 必須一致（類別順序檢查）。"""
    wnid = meta["classes"][label]
    assert path.rsplit("_", 1)[-1].split(".")[0] == wnid, (label, wnid, path)
    return wnid


def topk(logits, k=5):
    return np.argsort(-logits, axis=-1, kind="stable")[..., :k]


# ----------------------------------------------------------------------------
# 步驟
# ----------------------------------------------------------------------------

def fp32_pass(convs, meta, files, batch=32):
    """一次跑第 1–1512 列：前 512 列記 activation 最大值（校正），513–1512 列算 top-1 / top-5。"""
    record, n_eval, top1, top5 = {}, 0, 0, 0
    buf = []

    def flush():
        nonlocal n_eval, top1, top5
        x = np.stack([b[1] for b in buf])
        calib = buf[0][0] <= CALIB_ROWS[1]
        assert all((b[0] <= CALIB_ROWS[1]) == calib for b in buf)
        logits = forward_fp32(convs, x, record if calib else None)
        if not calib:
            t = topk(logits)
            lab = np.array([b[2] for b in buf])
            top1 += int((t[:, 0] == lab).sum())
            top5 += int((t == lab[:, None]).any(axis=1).sum())
            n_eval += len(buf)
        buf.clear()

    t0 = time.time()
    for gr, _, _, byts, label, path in iter_rows(files, CALIB_ROWS[0], EVAL_ROWS[1]):
        check_label(meta, label, path)
        buf.append((gr, preprocess(byts, meta), label))
        if len(buf) == batch or gr == CALIB_ROWS[1]:
            flush()
        if gr % 256 == 0:
            print(f"  fp32 row {gr} ({time.time() - t0:.0f} s)", flush=True)
    if buf:
        flush()
    assert n_eval == EVAL_ROWS[1] - EVAL_ROWS[0] + 1, n_eval
    return record, top1 / n_eval, top5 / n_eval


def pick_regression(meta, files):
    picked, seen = [], set()
    for gr, fn, in_file, byts, label, path in iter_rows(files, REG_START, 1 << 30):
        if label in seen:
            continue
        seen.add(label)
        picked.append(dict(row=gr, parquet=fn, row_in_file=in_file, path=path, label=int(label),
                           wnid=check_label(meta, label, path),
                           sha256=hashlib.sha256(byts).hexdigest(), _bytes=byts))
        if len(picked) == REG_COUNT:
            return picked
    raise SystemExit("not enough distinct classes")


def int_reference(convs, meta, q, img, out_dir):
    """一張圖的整數 reference，每層存一個 npz。回傳 (每層 (psum min, max), logits)。"""
    os.makedirs(out_dir, exist_ok=True)
    x = quant_iact(preprocess(img, meta), q["sx"]["conv1"], "conv1")
    ranges = {}
    for i, name in enumerate(CONV_NAMES):
        d = convs[name]
        sx, sw, qw, bq = q["sx"][name], q["sw"][name], q["qw"][name], q["bias_q"][name]
        psum = int_conv(x, qw, bq, d)
        ranges[name] = (int(psum.min()), int(psum.max()))
        np.savez(os.path.join(out_dir, name + ".npz"),
                 iact=x, weight=qw, bias_q=bq, sx=np.float64(sx), sw=sw, psum=psum,
                 stride=np.int64(d["stride"]), pad=np.int64(d["pad"]), groups=np.int64(d["groups"]))
        if name == "fc8":
            logits = dequant_psum(psum, sx, sw).reshape(-1)
        else:
            nxt = CONV_NAMES[i + 1]
            x = next_iact(psum, sx, sw, d["post"], q["sx"][nxt], nxt)
    return ranges, logits


def git_commit():
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "golden"],
                                        cwd=ROOT, text=True).strip()
        return h + ("-dirty(golden)" if dirty else "")
    except Exception as e:                                   # noqa: BLE001
        return f"unknown ({e})"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log2s(a):
    return [int(round(math.log2(v))) for v in np.atleast_1d(a)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet-dir", required=True)
    ap.add_argument("--mat", default=MAT_PATH)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--fp32-only", action="store_true", help="只做 (a) FP32 檢查")
    args = ap.parse_args(argv)

    convs, meta = load_model(args.mat)
    files = parquet_files(args.parquet_dir)

    # (a) FP32 檢查 + (b) iact 校正（同一趟）
    print(f"FP32: rows {CALIB_ROWS[0]}–{CALIB_ROWS[1]} calibration, rows {EVAL_ROWS[0]}–{EVAL_ROWS[1]} accuracy")
    record, top1, top5 = fp32_pass(convs, meta, files)
    print(f"FP32 rows {EVAL_ROWS[0]}–{EVAL_ROWS[1]}: top-1 {top1 * 100:.2f}%  top-5 {top5 * 100:.2f}%"
          f"  (Eyeriss v2 Table VI sparse AlexNet top-5 79.56%)")
    if args.fp32_only:
        return

    # (b) scale
    q = dict(sx={}, sw={}, qw={}, bias_q={})
    for name in CONV_NAMES:
        _, hi = iact_range(name)
        q["sx"][name] = pow2_scale(record[name], hi)
        q["qw"][name], q["sw"][name] = quant_weight(convs[name]["w"])
        q["bias_q"][name] = quant_bias(convs[name]["b"], q["sx"][name], q["sw"][name])
        assert np.all(q["qw"][name][convs[name]["w"] == 0] == 0), name     # 0 → 0（反方向不保證）

    # (c) regression 圖
    picked = pick_regression(meta, files)

    # (d) 整數 reference
    os.makedirs(args.out, exist_ok=True)
    psum_rng = {n: [None, None] for n in CONV_NAMES}
    over = []
    imgs_out, i_top1, i_top5 = [], 0, 0
    for idx, p in enumerate(picked):
        t0 = time.time()
        ranges, logits = int_reference(convs, meta, q, p.pop("_bytes"), os.path.join(args.out, f"{idx:02d}"))
        for n, (lo, hi) in ranges.items():
            r = psum_rng[n]
            r[0] = lo if r[0] is None else min(r[0], lo)
            r[1] = hi if r[1] is None else max(r[1], hi)
            if lo < PSUM_MIN or hi > PSUM_MAX:
                over.append(dict(image=idx, layer=n, min=lo, max=hi))
        t5 = [int(v) for v in topk(logits)]
        p.update(index=f"{idx:02d}", int_top5=t5, int_top1_ok=t5[0] == p["label"],
                 int_top5_ok=p["label"] in t5)
        i_top1 += p["int_top1_ok"]
        i_top5 += p["int_top5_ok"]
        imgs_out.append(p)
        print(f"  image {idx:02d} row {p['row']} {p['wnid']}: int top-1 {t5[0]} "
              f"{'ok' if p['int_top1_ok'] else '--'}, top-5 {'ok' if p['int_top5_ok'] else '--'}"
              f"  ({time.time() - t0:.1f} s)", flush=True)

    # (e) manifest
    manifest = dict(
        spec="實驗計畫 v0.3 P0-2",
        model=dict(path=os.path.relpath(args.mat, ROOT).replace("\\", "/"), sha256=sha256_file(args.mat)),
        git_commit=git_commit(),
        rows=dict(numbering="parquet 檔名排序後串接，1-based", calibration=list(CALIB_ROWS),
                  fp32_check=list(EVAL_ROWS), regression_start=REG_START),
        fp32_check=dict(top1=top1, top5=top5, n=EVAL_ROWS[1] - EVAL_ROWS[0] + 1),
        layers={n: dict(sx=q["sx"][n], sx_log2=log2s(q["sx"][n])[0], calib_max=record[n],
                        iact_range=list(iact_range(n)),
                        sw_log2=log2s(q["sw"][n]), sw_min=float(q["sw"][n].min()), sw_max=float(q["sw"][n].max()),
                        nnz_fp32=int(np.count_nonzero(convs[n]["w"])),
                        nnz_int8=int(np.count_nonzero(q["qw"][n])),
                        bias_q_saturated=int(np.sum((q["bias_q"][n] == PSUM_MIN) | (q["bias_q"][n] == PSUM_MAX))),
                        psum_min=psum_rng[n][0], psum_max=psum_rng[n][1],
                        stride=convs[n]["stride"], pad=convs[n]["pad"], groups=convs[n]["groups"])
                for n in CONV_NAMES},
        psum_20b_overflow=over,
        images=imgs_out,
        int_reference=dict(top1=i_top1 / len(picked), top5=i_top5 / len(picked), n=len(picked),
                           note="只是紀錄，不當通過條件"),
    )
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)

    print()
    print(f"{'layer':6} {'sx':>10} {'sw min':>10} {'sw max':>10} {'psum min':>10} {'psum max':>10}"
          f" {'nnz fp32':>9} {'nnz int8':>9} {'bias sat':>8}")
    for n in CONV_NAMES:
        L = manifest["layers"][n]
        print(f"{n:6} 2^{L['sx_log2']:<8} 2^{min(L['sw_log2']):<8} 2^{max(L['sw_log2']):<8} "
              f"{L['psum_min']:>10} {L['psum_max']:>10} {L['nnz_fp32']:>9} {L['nnz_int8']:>9}"
              f" {L['bias_q_saturated']:>8}")
    print(f"20b overflow: {over if over else 'none'}")
    print(f"integer reference ({len(picked)} images): top-1 {i_top1}/{len(picked)}  top-5 {i_top5}/{len(picked)}")
    print(f"wrote {os.path.relpath(args.out, ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
