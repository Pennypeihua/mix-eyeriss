#!/usr/bin/env python3
"""
eval_alexnet_mat.py -- read MatConvNet AlexNet models (.mat) and measure
ImageNet top-1 / top-5 accuracy. numpy + scipy + Pillow only (no PyTorch).

Two commands:

  1) Look inside the .mat files (layers, weight shapes, sparsity, meta):
       python eval_alexnet_mat.py inspect imagenet-caffe-alex.mat AlexNet_EnergyAwarePruning.mat

  2) Measure accuracy on ImageNet validation images:
       python eval_alexnet_mat.py eval imagenet-caffe-alex.mat --images DIR --labels FILE --limit 1000

     --images : folder with the validation JPEGs
     --labels : one of
                  * Kaggle LOC_val_solution.csv  (ImageId,PredictionString)
                  * a text file with lines "filename synset"  (e.g. ILSVRC2012_val_00000001.JPEG n01751748)
                  * devkit ILSVRC2012_validation_ground_truth.txt  (+ --devkit-meta data/meta.mat)
                omit --labels if DIR has one sub-folder per class named by synset (DIR/n01440764/*.JPEG)
     --limit N      : use only the first N images (sorted by name); default = all
     --per-class K  : use at most K images per class (e.g. 1 -> 1000 images, one per class)
     --preprocess   : center-crop (default) or resize  -- see preprocess()
     --out FILE.csv : per-image predictions (default: <model>_predictions.csv)

Notes
  * MatConvNet stores every layer (FC too) as 'conv'; filters are H x W x Cin/group x Cout.
  * Expected (from the papers): imagenet-caffe-alex top-5 ~ 80.4 %, pruned AlexNet ~ 79.6 %
    (Eyeriss v2 Table VI / Yang et al. CVPR 2017 Table 1). Small differences come from
    preprocessing (PIL vs MATLAB resize, crop). A result near 0 % means a class-order or
    layout bug, not a bad model.
"""

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np

SYNSET_RE = re.compile(r"^n\d{8}$")


# ----------------------------------------------------------------------------
# .mat loading (MATLAB v5/v7 via scipy; v7.3 via h5py)
# ----------------------------------------------------------------------------

def _un(x):
    """Unwrap MATLAB 1x1 containers (scipy returns everything as arrays)."""
    while isinstance(x, np.ndarray) and x.dtype == object and x.size == 1:
        x = x.reshape(-1)[0]
    return x


def get(obj, name, default=None):
    obj = _un(obj)
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def has(obj, name):
    obj = _un(obj)
    if isinstance(obj, dict):
        return name in obj
    return hasattr(obj, name) or name in getattr(obj, "_fieldnames", [])


def to_str(x):
    x = _un(x)
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return ""
        if x.dtype.kind in "US":
            return "".join(str(s) for s in x.ravel(order="F"))
        if x.dtype.kind in "ui":                       # h5py char data
            return "".join(chr(int(c)) for c in x.ravel(order="F"))
    if isinstance(x, bytes):
        return x.decode()
    return str(x)


def to_num(x):
    x = _un(x)
    if x is None:
        return np.zeros(0)
    return np.asarray(x, dtype=np.float64).ravel(order="F")


def cell_list(x):
    """MATLAB cell array -> python list (column-major order, like MATLAB)."""
    if isinstance(x, np.ndarray) and x.dtype == object:
        return [_un(e) for e in x.ravel(order="F")]
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _load_h5(path):
    import h5py  # only needed for MATLAB v7.3 files
    f = h5py.File(path, "r")

    def conv(obj):
        if isinstance(obj, h5py.Group):
            return {k: conv(obj[k]) for k in obj.keys() if not k.startswith("#")}
        mcls = obj.attrs.get("MATLAB_class", b"")
        mcls = mcls.decode() if isinstance(mcls, bytes) else str(mcls)
        if obj.attrs.get("MATLAB_empty", 0):
            return np.zeros(0)
        data = obj[()]
        if mcls == "cell" or obj.dtype == h5py.ref_dtype:
            arr = np.empty(data.shape, dtype=object)
            for idx in np.ndindex(data.shape):
                arr[idx] = conv(f[data[idx]])
            return arr.T
        if mcls == "char":
            return np.array(["".join(chr(int(c)) for c in np.asarray(data).T.ravel(order="F"))])
        return np.asarray(data).T                      # HDF5 stores MATLAB arrays transposed

    return {k: conv(f[k]) for k in f.keys() if not k.startswith("#")}, "MATLAB v7.3 (h5py)"


def load_mat(path):
    import scipy.io
    try:
        m = scipy.io.loadmat(path, squeeze_me=False, struct_as_record=False)
        top = {k: v for k, v in m.items() if not k.startswith("__")}
        fmt = "MATLAB v5/v7 (scipy)"
    except NotImplementedError:
        top, fmt = _load_h5(path)
    net = _un(top["net"]) if "net" in top else top
    return net, fmt, sorted(top.keys())


# ----------------------------------------------------------------------------
# network description
# ----------------------------------------------------------------------------

def _pair(v, n, default):
    v = list(to_num(v))
    if not v:
        v = [default]
    if n == 2:
        return (int(v[0]), int(v[0])) if len(v) == 1 else (int(v[0]), int(v[1]))
    if len(v) == 1:
        return tuple(int(v[0]) for _ in range(4))
    if len(v) == 2:                                    # [y x] -> [t b l r]
        return (int(v[0]), int(v[0]), int(v[1]), int(v[1]))
    return tuple(int(a) for a in v[:4])


def parse_layers(net):
    layers = []
    for L in cell_list(get(net, "layers")):
        typ = to_str(get(L, "type"))
        d = {"type": typ, "name": to_str(get(L, "name", typ)) or typ}
        if typ == "conv":
            w = get(L, "weights", None)
            wl = cell_list(w) if w is not None and np.size(w) > 0 else []
            if wl:
                filt = wl[0]
                bias = wl[1] if len(wl) > 1 else None
            else:
                filt, bias = get(L, "filters"), get(L, "biases", None)
            filt = np.asarray(_un(filt), dtype=np.float32)
            while filt.ndim < 4:
                filt = filt[..., None]
            d["filters"] = filt                                    # H x W x Cin/g x Cout
            b = to_num(bias).astype(np.float32)
            d["biases"] = b if b.size else np.zeros(filt.shape[3], np.float32)
            d["stride"] = _pair(get(L, "stride", 1), 2, 1)
            d["pad"] = _pair(get(L, "pad", 0), 4, 0)
            d["dilate"] = _pair(get(L, "dilate", 1), 2, 1)
        elif typ == "pool":
            d["pool"] = _pair(get(L, "pool"), 2, 1)
            d["stride"] = _pair(get(L, "stride", 1), 2, 1)
            d["pad"] = _pair(get(L, "pad", 0), 4, 0)
            d["method"] = to_str(get(L, "method", "max")) or "max"
        elif typ in ("lrn", "normalize"):
            p = to_num(get(L, "param"))                            # [N kappa alpha beta]
            d["type"] = "lrn"
            d["param"] = tuple(float(a) for a in p[:4])
        elif typ in ("relu", "dropout", "softmax", "softmaxloss"):
            pass
        else:
            raise SystemExit(f"layer type '{typ}' ({d['name']}) is not supported by this script")
        layers.append(d)
    return layers


def parse_meta(net):
    meta = get(net, "meta", None)
    src = meta if meta is not None else net                         # old files: fields at top level
    norm = get(src, "normalization", None)
    classes = get(src, "classes", None)
    info = {}
    if norm is not None:
        info["imageSize"] = [int(v) for v in to_num(get(norm, "imageSize"))]
        avg = get(norm, "averageImage", None)
        info["averageImage"] = None if avg is None or np.size(_un(avg)) == 0 \
            else np.asarray(_un(avg), dtype=np.float32)
        info["interpolation"] = to_str(get(norm, "interpolation", "bilinear")) or "bilinear"
        info["border"] = [int(v) for v in to_num(get(norm, "border", None))]
        info["cropSize"] = [float(v) for v in to_num(get(norm, "cropSize", None))]
        info["keepAspect"] = [float(v) for v in to_num(get(norm, "keepAspect", None))]
        info["other_fields"] = sorted(set(getattr(_un(norm), "_fieldnames", None) or
                                          (list(_un(norm).keys()) if isinstance(_un(norm), dict) else []))
                                      - {"imageSize", "averageImage", "interpolation", "border",
                                         "cropSize", "keepAspect"})
    if classes is not None:
        info["class_names"] = [to_str(c) for c in cell_list(get(classes, "name"))]
        desc = get(classes, "description", None)
        info["class_desc"] = [to_str(c) for c in cell_list(desc)] if desc is not None else []
    return info


# ----------------------------------------------------------------------------
# forward pass (numpy, one image at a time, layout C x H x W)
# ----------------------------------------------------------------------------

def _windows(x, kh, kw, sy, sx, dy=1, dx=1):
    """x: C x H x W -> C x Ho x Wo x kh x kw (views)."""
    span_h, span_w = (kh - 1) * dy + 1, (kw - 1) * dx + 1
    v = np.lib.stride_tricks.sliding_window_view(x, (span_h, span_w), axis=(1, 2))
    return v[:, ::sy, ::sx, ::dy, ::dx]


def conv_layer(x, d):
    f, b = d["filters"], d["biases"]
    kh, kw, cg, k = f.shape
    t, bo, l, r = d["pad"]
    x = np.pad(x, ((0, 0), (t, bo), (l, r)))
    c = x.shape[0]
    if c % cg:
        raise SystemExit(f"{d['name']}: input has {c} channels, filters expect groups of {cg}")
    g = c // cg
    kg = k // g
    sy, sx = d["stride"]
    dy, dx = d["dilate"]
    outs = []
    for gi in range(g):
        w = _windows(x[gi * cg:(gi + 1) * cg], kh, kw, sy, sx, dy, dx)   # cg x Ho x Wo x kh x kw
        _, ho, wo, _, _ = w.shape
        cols = w.transpose(1, 2, 0, 3, 4).reshape(ho * wo, cg * kh * kw)
        wk = f[:, :, :, gi * kg:(gi + 1) * kg].transpose(3, 2, 0, 1).reshape(kg, cg * kh * kw)
        outs.append((cols @ wk.T).T.reshape(kg, ho, wo))
    return np.concatenate(outs, 0) + b[:, None, None]


def pool_layer(x, d):
    ph, pw = d["pool"]
    t, bo, l, r = d["pad"]
    fill = -np.inf if d["method"] == "max" else 0.0
    x = np.pad(x, ((0, 0), (t, bo), (l, r)), constant_values=fill)
    w = _windows(x, ph, pw, *d["stride"])
    return w.max(axis=(3, 4)) if d["method"] == "max" else w.mean(axis=(3, 4))


def lrn_layer(x, d):
    """MatConvNet: y = x * (kappa + alpha * sum_{window of N channels} x^2) ^ -beta."""
    n, kappa, alpha, beta = d["param"]
    n = int(n)
    lo, hi = (n - 1) // 2, n - 1 - (n - 1) // 2
    sq = np.pad(x * x, ((lo, hi), (0, 0), (0, 0)))
    s = sum(sq[i:i + x.shape[0]] for i in range(n))
    return x * (kappa + alpha * s) ** (-beta)


def forward(layers, x):
    for d in layers:
        t = d["type"]
        if t == "conv":
            x = conv_layer(x, d)
        elif t == "relu":
            x = np.maximum(x, 0)
        elif t == "pool":
            x = pool_layer(x, d)
        elif t == "lrn":
            x = lrn_layer(x, d)
        # dropout / softmax: no effect on the ranking at test time
    return x.reshape(-1)


# ----------------------------------------------------------------------------
# images and labels
# ----------------------------------------------------------------------------

def preprocess(path, meta, mode):
    """Returns 3 x H x W float32, values 0..255 minus the average image.

    center-crop : resize the shorter side to S, take the central imageSize crop.
                  S = imageSize / cropSize if meta.cropSize is in (0,1], else
                  imageSize + border, else 256.
    resize      : resize the whole image to imageSize (MatConvNet demo style)."""
    from PIL import Image
    h, w = meta["imageSize"][0], meta["imageSize"][1]
    resample = {"bicubic": Image.BICUBIC, "nearest": Image.NEAREST}.get(
        meta.get("interpolation", "bilinear"), Image.BILINEAR)
    im = Image.open(path).convert("RGB")
    if mode == "resize":
        im = im.resize((w, h), resample)
    else:
        crop = meta.get("cropSize") or []
        border = meta.get("border") or []
        if crop and 0 < crop[0] <= 1:
            s = int(round(h / crop[0]))
        elif border:
            s = h + border[0]
        else:
            s = 256
        iw, ih = im.size
        scale = s / min(iw, ih)
        im = im.resize((max(w, int(round(iw * scale))), max(h, int(round(ih * scale)))), resample)
        iw, ih = im.size
        left, top = (iw - w) // 2, (ih - h) // 2
        im = im.crop((left, top, left + w, top + h))
    x = np.asarray(im, dtype=np.float32)                       # H x W x 3
    avg = meta.get("averageImage")
    if avg is not None:
        a = np.squeeze(avg)
        if a.ndim == 3 and a.shape[:2] == x.shape[:2]:
            x = x - a
        else:
            x = x - a.reshape(-1, 3).mean(0) if a.size % 3 == 0 else x
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def read_labels(images, labels, devkit_meta=None):
    images = Path(images)
    items = []
    if labels is None:
        for d in sorted(p for p in images.iterdir() if p.is_dir()):
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in (".jpeg", ".jpg", ".png"):
                    items.append((f, d.name))
        return items
    labels = Path(labels)
    with open(labels, newline="") as fh:
        first = fh.readline()
        fh.seek(0)
        if first.lower().startswith("imageid"):               # Kaggle LOC_val_solution.csv
            for row in csv.DictReader(fh):
                items.append((images / (row["ImageId"] + ".JPEG"), row["PredictionString"].split()[0]))
        elif re.fullmatch(r"\d+", first.strip()):              # devkit ILSVRC2012_validation_ground_truth.txt
            if not devkit_meta:
                raise SystemExit("this labels file holds ILSVRC2012_IDs; also pass --devkit-meta "
                                 "ILSVRC2012_devkit_t12/data/meta.mat")
            id2wnid = {}
            for s in cell_list(load_mat(devkit_meta)[0]["synsets"]):
                id2wnid[int(to_num(get(s, "ILSVRC2012_ID"))[0])] = to_str(get(s, "WNID"))
            for n, line in enumerate(fh, 1):
                if line.strip():
                    items.append((images / f"ILSVRC2012_val_{n:08d}.JPEG", id2wnid[int(line)]))
        else:
            for line in fh:
                parts = re.split(r"[,\s]+", line.strip())
                if len(parts) >= 2:
                    items.append((images / parts[0], parts[1]))
    items.sort(key=lambda t: t[0].name)
    return items


# ----------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------

def cmd_inspect(paths):
    summaries = []
    for p in paths:
        net, fmt, keys = load_mat(p)
        layers = parse_layers(net)
        meta = parse_meta(net)
        print(f"\n=== {p}\n  format: {fmt}\n  top-level variables: {keys}")
        print(f"  {'#':>2} {'name':<10} {'type':<8} {'filters HxWxCin/gxCout':<24} {'stride':<8} {'pad tblr':<14} {'zeros %':>8}")
        size = meta.get("imageSize", [0, 0, 3])
        hh, ww, ch = size[0], size[1], (size[2] if len(size) > 2 else 3)
        shapes = []
        for i, d in enumerate(layers):
            extra, zeros = "", ""
            if d["type"] == "conv":
                f = d["filters"]
                g = ch // f.shape[2] if f.shape[2] else 0
                extra = "x".join(map(str, f.shape)) + (f" (g={g})" if g > 1 else "")
                zeros = f"{100.0 * np.mean(f == 0):.1f}"
                kh, kw = f.shape[:2]
                t, b, l, r = d["pad"]
                hh = (hh + t + b - kh) // d["stride"][0] + 1
                ww = (ww + l + r - kw) // d["stride"][1] + 1
                ch = f.shape[3]
                shapes.append(f.shape)
            elif d["type"] == "pool":
                extra = f"pool {d['pool']} {d['method']}"
                t, b, l, r = d["pad"]
                hh = (hh + t + b - d["pool"][0]) // d["stride"][0] + 1
                ww = (ww + l + r - d["pool"][1]) // d["stride"][1] + 1
            elif d["type"] == "lrn":
                extra = f"param {d['param']}"
            st = str(d.get("stride", "")); pd = str(d.get("pad", ""))
            print(f"  {i:>2} {d['name']:<10} {d['type']:<8} {extra:<24} {st:<8} {pd:<14} {zeros:>8}   -> {ch}x{hh}x{ww}")
        nz = [np.mean(d["filters"] == 0) for d in layers if d["type"] == "conv"]
        tot = sum(d["filters"].size for d in layers if d["type"] == "conv")
        totz = sum(np.sum(d["filters"] == 0) for d in layers if d["type"] == "conv")
        print(f"  weights: {tot} total, {100.0 * totz / max(tot, 1):.1f} % zero")
        print("  meta.normalization:")
        for k in ("imageSize", "interpolation", "border", "cropSize", "keepAspect", "other_fields"):
            print(f"    {k}: {meta.get(k)}")
        a = meta.get("averageImage")
        if a is None:
            print("    averageImage: (none)")
        else:
            print(f"    averageImage: shape {a.shape}, per-channel mean {np.squeeze(a).reshape(-1, 3).mean(0) if a.size % 3 == 0 else a.ravel()[:6]}")
        names = meta.get("class_names", [])
        print(f"  classes: {len(names)}; first 5 {names[:5]}; last 5 {names[-5:]}")
        if meta.get("class_desc"):
            print(f"  descriptions: first 3 {meta['class_desc'][:3]}")
        summaries.append((p, shapes, names))
    if len(summaries) == 2:
        (p1, s1, n1), (p2, s2, n2) = summaries
        print("\n=== comparison")
        print(f"  same number of conv layers: {len(s1) == len(s2)}")
        print(f"  same filter shapes:         {s1 == s2}")
        print(f"  same class order:           {n1 == n2}")


def cmd_eval(args):
    net, fmt, _ = load_mat(args.model)
    layers = parse_layers(net)
    meta = parse_meta(net)
    names = meta.get("class_names", [])
    if len(names) != 1000 or not all(SYNSET_RE.match(n) for n in names):
        raise SystemExit("meta.classes.name is not a list of 1000 synset ids (nXXXXXXXX); "
                         "run 'inspect' and send me the output")
    index = {n: i for i, n in enumerate(names)}

    items = read_labels(args.images, args.labels, args.devkit_meta)
    if args.per_class:
        seen, keep = {}, []
        for f, s in items:
            if seen.get(s, 0) < args.per_class:
                keep.append((f, s)); seen[s] = seen.get(s, 0) + 1
        items = keep
    if args.limit:
        items = items[:args.limit]
    missing = [f for f, _ in items if not f.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} image files not found, e.g. {missing[0]}")
    unknown = {s for _, s in items if s not in index}
    if unknown:
        raise SystemExit(f"labels contain synsets not in the model's class list, e.g. {sorted(unknown)[:3]}")

    out = Path(args.out) if args.out else Path(Path(args.model).stem + "_predictions.csv")
    print(f"model {args.model} ({fmt}), {len(items)} images, preprocess={args.preprocess}")
    top1 = top5 = 0
    t0 = time.time()
    with open(out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image", "true_synset", "true_index", "top5_index", "top5_synset", "top1_ok", "top5_ok"])
        for n, (f, s) in enumerate(items, 1):
            y = forward(layers, preprocess(f, meta, args.preprocess))
            if y.size != 1000:
                raise SystemExit(f"network output has {y.size} values, expected 1000")
            pred = np.argsort(-y)[:5]
            t = index[s]
            ok1, ok5 = int(pred[0] == t), int(t in pred)
            top1 += ok1; top5 += ok5
            wr.writerow([f.name, s, t, " ".join(map(str, pred)), " ".join(names[i] for i in pred), ok1, ok5])
            if n % 50 == 0 or n == len(items):
                el = time.time() - t0
                print(f"  {n}/{len(items)}  top-1 {100.0 * top1 / n:.2f} %  top-5 {100.0 * top5 / n:.2f} %"
                      f"  ({el / n:.2f} s/img)", flush=True)
    print(f"\nRESULT {Path(args.model).name}: images={len(items)}  "
          f"top-1 = {100.0 * top1 / len(items):.2f} %  top-5 = {100.0 * top5 / len(items):.2f} %")
    print(f"per-image predictions: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("inspect")
    pi.add_argument("models", nargs="+")
    pe = sub.add_parser("eval")
    pe.add_argument("model")
    pe.add_argument("--images", required=True)
    pe.add_argument("--labels")
    pe.add_argument("--devkit-meta", help="devkit data/meta.mat, needed with ILSVRC2012_validation_ground_truth.txt")
    pe.add_argument("--limit", type=int, default=0)
    pe.add_argument("--per-class", type=int, default=0)
    pe.add_argument("--preprocess", choices=["center-crop", "resize"], default="center-crop")
    pe.add_argument("--out")
    args = ap.parse_args()
    if args.cmd == "inspect":
        cmd_inspect(args.models)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()