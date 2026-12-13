# alexnet_model.py
# 讀 Eyeriss v2 §V 用的 sparse AlexNet（ref [14] energy-aware pruning），
# 列出每層形狀與 sparsity，並把 conv / fc weight 轉成 PyTorch 順序存成 npz。
#
# 輸入：test/original/AlexNet_EnergyAwarePruning.mat（eyeriss.mit.edu/energy.html，
#       MatConvNet 1.0-beta20 DagNN 格式，欄位 layers / params / meta）
# 輸出：build/alexnet_pruned.npz，key = "<layer>_w" (M, C/G, R, S)、"<layer>_b" (M,)
#
# 只做讀檔與轉換：不量化、不跑推論。
# Run:  cd golden && python alexnet_model.py [path/to/model.mat]

import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MAT_PATH = os.path.join(ROOT, "test", "original", "AlexNet_EnergyAwarePruning.mat")
NPZ_PATH = os.path.join(ROOT, "build", "alexnet_pruned.npz")


def _ints(a):
    """MatConvNet 存成 uint8 / uint16 陣列；轉成 Python int list，避免 uint8 運算溢位。"""
    return [int(v) for v in np.atleast_1d(a)]


def load_mat(path=MAT_PATH):
    import scipy.io as sio
    return sio.loadmat(path, squeeze_me=True, struct_as_record=False)


def parse(mat):
    """依 layers 順序回傳每層的 dict。

    conv：filter 形狀 [H, W, Cin, Cout]（MatConvNet 順序）、stride、pad [top bottom left right]、
          groups = 上一個 conv / pool 輸出的 channel 數 ÷ filter 的 Cin、nnz / total、
          weight 原始 array（fc7 / fc8 在檔案裡是 2D (Cin, Cout)）、bias。
    pool：method、poolSize、stride、pad。
    其他（ReLU / LRN / DropOut / SoftMax）：只有 name / type。
    """
    params = {p.name: p.value for p in np.atleast_1d(mat["params"])}
    channels = _ints(mat["meta"].normalization.imageSize)[2]  # 輸入影像 channel 數
    layers = []
    for l in np.atleast_1d(mat["layers"]):
        b = l.block
        d = {"name": l.name, "type": l.type}
        if l.type == "dagnn.Conv":
            size = _ints(b.size)
            fname, bname = list(np.atleast_1d(l.params))
            w = params[fname]
            assert w.size == int(np.prod(size)), (l.name, w.shape, size)
            groups, rem = divmod(channels, size[2])
            assert rem == 0, (l.name, channels, size[2])
            d.update(size=size, stride=_ints(b.stride), pad=_ints(b.pad), groups=groups,
                     nnz=int(np.count_nonzero(w)), total=int(w.size),
                     weight=w, bias=params[bname])
            channels = size[3]
        elif l.type == "dagnn.Pooling":
            d.update(method=str(b.method), poolSize=_ints(b.poolSize),
                     stride=_ints(b.stride), pad=_ints(b.pad))
        layers.append(d)
    return layers


def to_pytorch(layer):
    """MatConvNet (H, W, Cin, Cout) → PyTorch (M, C/G, R, S)；2D (Cin, Cout) → (Cout, Cin, 1, 1)。"""
    w = layer["weight"]
    if w.ndim == 2:
        w = w.reshape(1, 1, *w.shape)
    H, W, C, M = layer["size"]
    w = w.reshape(H, W, C, M)
    return np.ascontiguousarray(w.transpose(3, 2, 0, 1)), np.asarray(layer["bias"]).reshape(M)


def normalization(mat):
    n = mat["meta"].normalization
    return {"imageSize": _ints(n.imageSize), "border": _ints(n.border),
            "interpolation": str(n.interpolation),
            "averageImage": tuple(np.shape(n.averageImage))}


def print_table(layers, norm):
    print(f"{'layer':7} {'type':15} {'filter HxWxCinxCout':20} {'stride':7} {'pad[t b l r]':13} "
          f"{'G':>2} {'nnz / total':>21} {'density':>8}")
    for d in layers:
        t = d["type"]
        if t == "dagnn.Conv":
            print(f"{d['name']:7} {t:15} {'x'.join(map(str, d['size'])):20} "
                  f"{'x'.join(map(str, d['stride'])):7} {str(d['pad']):13} {d['groups']:>2} "
                  f"{d['nnz']:>10}/{d['total']:<10} {d['nnz'] / d['total']:8.4f}")
        elif t == "dagnn.Pooling":
            print(f"{d['name']:7} {t:15} {d['method']} poolSize {'x'.join(map(str, d['poolSize']))}"
                  f"  stride {'x'.join(map(str, d['stride']))}  pad {d['pad']}")
        else:
            print(f"{d['name']:7} {t:15}")
    print()
    print("meta.normalization:")
    for k, v in norm.items():
        print(f"  {k:13} {v}")


def save_npz(layers, path=NPZ_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {}
    for d in layers:
        if d["type"] == "dagnn.Conv":
            out[d["name"] + "_w"], out[d["name"] + "_b"] = to_pytorch(d)
    np.savez(path, **out)
    return out


def main(argv):
    path = argv[1] if len(argv) > 1 else MAT_PATH
    mat = load_mat(path)
    layers = parse(mat)
    print_table(layers, normalization(mat))
    out = save_npz(layers)
    print()
    print(f"saved {os.path.relpath(NPZ_PATH, ROOT)}:")
    for k, v in out.items():
        print(f"  {k:8} {v.shape}")


if __name__ == "__main__":
    main(sys.argv)
