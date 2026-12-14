# test_golden.py
# unittest for the golden models the testbenches depend on:
# CSC (Eyeriss v2 Fig. 16, §IV-A/B), the conv reference (§II) and the PE
# mapping limits (§IV-A). Run:  cd golden && python -m unittest test_golden -v

import contextlib
import io
import random
import unittest

from conv import conv1d, conv2d, conv2d_dw, fc, iact_value, wrap, OVERFLOW_LOG
from csc_encode import (csc_encode, csc_encode_columns, weight_spad_image, iact_spad_image,
                        pack_word, padded_pairs, PAIR_BITS, SpadLimitError,
                        FIG16_MAT, FIG16_DATA, FIG16_COUNT, FIG16_ADDR)
from csc_decode import csc_decode, column_beats
from pe_mapping import map_pe, check_shape, weight_pairs, PEMappingError, TABLE3


class Fig16(unittest.TestCase):
    """Eyeriss v2 Fig. 16: 4 × 8 weight matrix, letters a..l = 1..12."""

    def test_vectors(self):
        enc = csc_encode(FIG16_MAT)
        self.assertEqual(enc.data, FIG16_DATA)                      # {a, b, ..., l}
        self.assertEqual(enc.count, [1, 0, 0, 0, 1, 2, 3, 1, 1, 0, 0, 0])
        self.assertEqual(enc.addr, [0, 2, 5, 6, 6, 7, 9, 9, 12])
        self.assertEqual((enc.count, enc.addr), (FIG16_COUNT, FIG16_ADDR))

    def test_column1_read(self):
        # §IV-A text: column 1 is address[1] = 2 (inclusive) .. address[2] = 5,
        # i.e. c, d, e; psum rows by accumulating counts: 0, 1, 3
        enc = csc_encode(FIG16_MAT)
        lo, hi = enc.col_range(1)
        self.assertEqual((lo, hi), (2, 5))
        self.assertEqual(enc.data[lo:hi], [3, 4, 5])
        rows, r = [], -1
        for k in range(lo, hi):
            r += enc.count[k] + 1
            rows.append(r)
        self.assertEqual(rows, [0, 1, 3])

    def test_empty_column_repeats_address(self):
        enc = csc_encode(FIG16_MAT)
        self.assertEqual(enc.addr[3], enc.addr[4])                   # column 3 all zero: 6, 6
        self.assertEqual(enc.data[enc.addr[4]], 7)                   # 6 is the location of g

    def test_round_trip(self):
        self.assertEqual(csc_decode(csc_encode(FIG16_MAT), 4), FIG16_MAT)

    def test_simd_pad(self):
        # §IV-B: odd columns (1: c d e, 2: f, 4: g, 7: j k l) get an all-zero pair
        starts, entries, n_entry = weight_spad_image(csc_encode(FIG16_MAT))
        self.assertEqual(starts, [0, 1, 3, 4, 4, 5, 6, 6])
        self.assertEqual(n_entry, 8)
        self.assertEqual(entries[2] >> PAIR_BITS, 0)                   # e + pad
        self.assertEqual(entries[2], pack_word(5, 1))
        self.assertEqual(padded_pairs(csc_encode(FIG16_MAT)), 16)    # 12 non-zeros + 4 pads
        gated = [lane[2] for c in range(8)
                 for _, lanes in column_beats(starts, entries, n_entry, 2, c) for lane in lanes]
        self.assertEqual(sum(gated), 4)


class CSC(unittest.TestCase):
    def test_count_is_4b_data_8b(self):
        self.assertEqual(pack_word(-1, 15), 0xFFF)
        with self.assertRaises(AssertionError):
            pack_word(0, 16)

    def test_count_overflow_placeholder(self):
        enc = csc_encode_columns([[0] * 19 + [5]])
        self.assertEqual((enc.data, enc.count), ([0, 5], [15, 3]))

    def test_iact_segments_encoded_separately(self):
        # two C0×U segments: each has its own start address, counts restart
        enc = csc_encode_columns([[0, 4, 0], [0, 0, 6]])
        self.assertEqual(enc.addr, [0, 1, 2])
        self.assertEqual(enc.count, [1, 2])
        starts, entries, n_entry = iact_spad_image(enc)
        self.assertEqual((starts, n_entry), ([0, 1], 2))

    def test_spad_overflow_raises(self):
        with self.assertRaises(SpadLimitError):
            iact_spad_image(csc_encode_columns([[1] * 17]))


class ConvReference(unittest.TestCase):
    def test_signed_unsigned_iact(self):
        # same 8b pattern 0xFF: -1 signed, 255 unsigned
        w = [[[3]]]
        self.assertEqual(conv1d([[iact_value(0xFF, True)]], w, 1), [[-3]])
        self.assertEqual(conv1d([[iact_value(0xFF, False)]], w, 1), [[765]])

    def test_20b_wrap_warns_with_position(self):
        OVERFLOW_LOG.clear()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            got = conv1d([[255] * 40], [[[127] * 40]], 1, layer="CONV1")
        self.assertEqual(got[0][0], wrap(255 * 127 * 40))
        self.assertEqual(wrap(1 << 19), -(1 << 19))
        # 255 * 127 = 32385 per MAC: 16 fit 2^19 - 1 = 524287, the 17th does not
        first = OVERFLOW_LOG[0]
        self.assertEqual((first["layer"], first["m"], first["f"], first["c"], first["s"]),
                         ("CONV1", 0, 0, 0, 16))
        self.assertIn("WARNING 20b overflow: layer CONV1", err.getvalue())
        OVERFLOW_LOG.clear()

    def test_conv2d_overflow_position(self):
        OVERFLOW_LOG.clear()
        with contextlib.redirect_stderr(io.StringIO()):
            conv2d([[[255] * 6 for _ in range(6)]], [[[[127] * 6 for _ in range(6)]]], 1, layer="L3")
        self.assertEqual({k: OVERFLOW_LOG[0][k] for k in ("layer", "e", "f", "r", "s")},
                         dict(layer="L3", e=0, f=0, r=2, s=4))       # MAC number 2*6 + 4 + 1 = 17
        OVERFLOW_LOG.clear()

    def test_bias_initial_psum(self):
        x = [[1, 2, 3]]
        W = [[[1, 1]], [[2, -1]]]
        self.assertEqual(conv1d(x, W, 1, bias=[10, -10]), [[13, 15], [-10, -9]])
        self.assertEqual(conv1d(x, W, 1, bias=[0, 0]), conv1d(x, W, 1))

    def test_bias_overflow_warns_with_position(self):
        OVERFLOW_LOG.clear()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            # bias 2^19 - 100 fits; + 127*127 at f = 1 does not
            conv1d([[0, 127]], [[[127]]], 1, layer="FC6", bias=[(1 << 19) - 100])
        o = OVERFLOW_LOG[0]
        self.assertEqual((o["layer"], o["term"], o["m"], o["f"], o["s"]), ("FC6", "mac", 0, 1, 0))
        self.assertIn("layer FC6 mac", err.getvalue())
        OVERFLOW_LOG.clear()
        with contextlib.redirect_stderr(io.StringIO()):
            conv1d([[0]], [[[0]]], 1, layer="L", bias=[-(1 << 19) - 1])   # the bias alone
        self.assertEqual(OVERFLOW_LOG[0]["term"], "bias")
        OVERFLOW_LOG.clear()

    def test_one_pe_window_cannot_overflow(self):
        # C0·S <= 16 MACs: 16 * 255 * 128 = 522240 <= 2^19 - 1
        OVERFLOW_LOG.clear()
        conv1d([[255] * 16], [[[-128] * 16]], 1)
        self.assertEqual(OVERFLOW_LOG, [])

    def test_depthwise_and_fc(self):
        x = [[[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]]
        self.assertEqual(conv2d_dw(x, [[[1, 1], [1, 1]], [[1, 0], [0, 1]]], 1),
                         [[[12, 16], [24, 28]], [[2, 0], [0, 2]]])
        W = [[[[1] * 3] * 3, [[2] * 3] * 3]]
        self.assertEqual(fc(x, W), [45 + 2 * 3])
        self.assertEqual(fc(x, W), [conv2d(x, W, 1)[0][0][0]])


class PEMapping(unittest.TestCase):
    def test_shape_limits(self):
        for bad in ((33, 1, 3, 1), (32, 17, 1, 1), (32, 2, 9, 1)):
            with self.assertRaises(PEMappingError):
                check_shape(*bad)
        check_shape(32, 16, 1, 1)
        check_shape(32, 1, 16, 2)

    def test_weight_limit_192(self):
        rng = random.Random(3)
        x = [[1] * 5 for _ in range(5)]
        dense = [[[rng.choice([-1, 1]) for _ in range(3)] for _ in range(5)] for _ in range(32)]
        self.assertEqual(weight_pairs(dense), 480)                   # Table III CONV3 nominal
        with self.assertRaises(PEMappingError):
            map_pe(x, dense, 32, 5, 3, 1, iact_signed=True)

    def test_iact_window_stored_words(self):
        # C0=3, S=5, U=4: C0·S = 15 fits, but ceil(5/4) = 2 segments of C0·U = 12
        x = [[1] * 9 for _ in range(3)]
        W = [[[1] * 5 for _ in range(3)] for _ in range(2)]
        check_shape(2, 3, 5, 4)
        with self.assertRaisesRegex(PEMappingError, "24 entries > data SPad depth 16"):
            map_pe(x, W, 2, 3, 5, 4, iact_signed=True, iact_dense=True)
        with self.assertRaisesRegex(PEMappingError, "24 entries"):           # all non-zero, sparse
            map_pe(x, W, 2, 3, 5, 4, iact_signed=True)
        # sparse iacts that store <= 16 entries fit: not truncated, all kept
        sp = [[1, 0, 0, 0, 1, 0, 0, 0, 1] for _ in range(3)]
        m = map_pe(sp, W, 2, 3, 5, 4, iact_signed=True)
        self.assertEqual(m.ref, conv1d(sp, W, 4))

    def test_expected_psum(self):
        rng = random.Random(4)
        x = [[rng.randint(0, 255) for _ in range(9)]]
        W = [[[rng.randint(-128, 127) for _ in range(3)]] for _ in range(4)]
        m = map_pe(x, W, 4, 1, 3, 2, iact_signed=False)
        self.assertEqual(m.ref, conv1d(x, W, 2))
        self.assertEqual(len(m.windows), 4)

    def test_table3_nominal(self):
        for name, (m0, c0, s, nominal, nnz, u) in TABLE3.items():
            self.assertEqual(m0 * c0 * s, nominal, name)
            check_shape(m0, c0, s, u)


class SparseAlexNet(unittest.TestCase):
    """Eyeriss v2 §V 的 sparse AlexNet（ref [14]）：每層形狀與非零 weight 數。
    對照值是使用者手動讀 .mat 的結果；.mat 不存在就 skip。"""

    # name: (MatConvNet filter H×W×Cin×Cout, stride, pad, G, nnz, total)；fc 只查形狀與 nnz
    EXPECT = {
        "conv1": ([11, 11, 3, 96],    4, 0, 1,    5928,    34848),
        "conv2": ([5, 5, 48, 256],    1, 2, 2,   24577,   307200),
        "conv3": ([3, 3, 256, 384],   1, 1, 1,   79628,   884736),
        "conv4": ([3, 3, 192, 384],   1, 1, 2,  126076,   663552),
        "conv5": ([3, 3, 192, 256],   1, 1, 2,  115016,   442368),
        "fc6":   ([6, 6, 256, 4096],  None, None, None, 2959501, 37748736),
        "fc7":   ([1, 1, 4096, 4096], None, None, None, 1536793, 16777216),
        "fc8":   ([1, 1, 4096, 1000], None, None, None,  887194,  4096000),
    }

    @classmethod
    def setUpClass(cls):
        import os
        import alexnet_model
        if not os.path.exists(alexnet_model.MAT_PATH):
            raise unittest.SkipTest(f"{alexnet_model.MAT_PATH} 不存在（41 MB，不進 git；"
                                    "從 eyeriss.mit.edu/energy.html 下載）")
        cls.am = alexnet_model
        cls.layers = {d["name"]: d for d in alexnet_model.parse(alexnet_model.load_mat())}

    def test_shapes_and_nnz(self):
        for name, (size, stride, pad, g, nnz, total) in self.EXPECT.items():
            with self.subTest(layer=name):
                d = self.layers[name]
                self.assertEqual(d["size"], size)
                self.assertEqual((d["nnz"], d["total"]), (nnz, total))
                if stride is not None:
                    self.assertEqual(d["stride"], [stride, stride])
                    self.assertEqual(d["pad"], [pad] * 4)
                    self.assertEqual(d["groups"], g)

    def test_fc_2d_in_file(self):
        self.assertEqual(self.layers["fc7"]["weight"].shape, (4096, 4096))
        self.assertEqual(self.layers["fc8"]["weight"].shape, (4096, 1000))

    def test_pytorch_order_keeps_nnz(self):
        import numpy as np
        for name, (size, _, _, _, nnz, _) in self.EXPECT.items():
            with self.subTest(layer=name):
                w, b = self.am.to_pytorch(self.layers[name])
                H, W, C, M = size
                self.assertEqual(w.shape, (M, C, H, W))
                self.assertEqual(b.shape, (M,))
                self.assertEqual(int(np.count_nonzero(w)), nnz)

    def test_pytorch_order_element(self):
        # 抽一個元素確認軸對應：w_pt[m, c, r, s] == w_mcn[r, s, c, m]
        d = self.layers["conv2"]
        w, _ = self.am.to_pytorch(d)
        self.assertEqual(w[200, 17, 3, 1], d["weight"][3, 1, 17, 200])


class AlexNetQuant(unittest.TestCase):
    """quantize.py 產生的 build/alexnet_q（實驗計畫 v0.3 P0-2）的自我檢查。
    資料或 .mat 不存在就 skip（先跑 cd golden && python quantize.py --parquet-dir ...）。"""

    @classmethod
    def setUpClass(cls):
        import json
        import os
        import quantize
        man = os.path.join(quantize.OUT_DIR, "manifest.json")
        if not os.path.exists(man):
            raise unittest.SkipTest(f"{man} 不存在（先跑 quantize.py --parquet-dir <imagenet validation parquet>）")
        if not os.path.exists(quantize.MAT_PATH):
            raise unittest.SkipTest(f"{quantize.MAT_PATH} 不存在")
        cls.q = quantize
        with open(man, encoding="utf-8") as f:
            cls.man = json.load(f)
        cls.convs, _ = quantize.load_model()
        cls.images = [im["index"] for im in cls.man["images"]]

    def npz(self, image, layer):
        import os
        import numpy as np
        return np.load(os.path.join(self.q.OUT_DIR, image, layer + ".npz"))

    @staticmethod
    def im2col_psum(x, w, bias, u, pad, groups):
        """獨立的 int64 im2col：逐 (r, s) 切片排成 (C·R·S) × (E·F)，跟 quantize.py 的 sliding_window_view 版不同。"""
        import numpy as np
        x = np.pad(x.astype(np.int64), ((0, 0), (pad, pad), (pad, pad)))
        C, H, W = x.shape
        M, CG, R, S = w.shape
        E, F = (H - R) // u + 1, (W - S) // u + 1
        MG = M // groups
        out = np.zeros((M, E * F), np.int64)
        for g in range(groups):
            xg = x[g * CG:(g + 1) * CG]
            cols = np.empty((CG, R, S, E * F), np.int64)
            for r in range(R):
                for s in range(S):
                    cols[:, r, s] = xg[:, r:r + u * (E - 1) + 1:u, s:s + u * (F - 1) + 1:u].reshape(CG, -1)
            wg = w[g * MG:(g + 1) * MG].astype(np.int64).reshape(MG, -1)
            out[g * MG:(g + 1) * MG] = wg @ cols.reshape(CG * R * S, -1)
        return (out + bias.astype(np.int64)[:, None]).reshape(M, E, F)

    def test_zero_weight_stays_zero(self):
        import numpy as np
        for name in self.q.CONV_NAMES:
            with self.subTest(layer=name):
                w = self.convs[name]["w"]
                qw = self.npz(self.images[0], name)["weight"]
                self.assertEqual(qw.shape, w.shape)
                self.assertTrue(np.all(qw[w == 0] == 0))

    def test_psum_independent_im2col(self):
        import numpy as np
        for img in self.images:
            for name in self.q.CONV_NAMES:
                with self.subTest(image=img, layer=name):
                    d = self.npz(img, name)
                    ref = self.im2col_psum(d["iact"], d["weight"], d["bias_q"],
                                           int(d["stride"]), int(d["pad"]), int(d["groups"]))
                    self.assertTrue(np.array_equal(ref, d["psum"]))

    def test_conv3_conv_py(self):
        """golden/conv.py 的 conv2d（輸入先補 pad=1、bias = bias_q），只做第 00 張。"""
        import numpy as np
        import conv
        d = self.npz(self.images[0], "conv3")
        if d["psum"].min() < -(1 << 19) or d["psum"].max() >= (1 << 19):
            self.skipTest("conv3 psum 超出 20b，conv.py 會 wrap")
        x = np.pad(d["iact"].astype(np.int64), ((0, 0), (1, 1), (1, 1))).tolist()
        n_log = len(conv.OVERFLOW_LOG)
        out = conv.conv2d(x, d["weight"].astype(np.int64).tolist(), int(d["stride"]),
                          layer="alexnet conv3", bias=d["bias_q"].astype(np.int64).tolist())
        self.assertEqual(len(conv.OVERFLOW_LOG), n_log)
        self.assertTrue(np.array_equal(np.array(out, np.int64), d["psum"]))

    def test_conv3_torch(self):
        import numpy as np
        try:
            import torch
            import torch.nn.functional as tf
        except Exception as e:                              # noqa: BLE001  torch 裝了但 DLL 載不起來也算沒有
            self.skipTest(f"PyTorch 無法 import：{type(e).__name__}: {e}")
        for img in self.images:
            with self.subTest(image=img):
                d = self.npz(img, "conv3")
                y = tf.conv2d(torch.from_numpy(d["iact"].astype(np.float64))[None],
                              torch.from_numpy(d["weight"].astype(np.float64)),
                              torch.from_numpy(d["bias_q"].astype(np.float64)),
                              stride=int(d["stride"]), padding=int(d["pad"]), groups=int(d["groups"]))[0]
                self.assertTrue(np.array_equal(y.numpy().astype(np.int64), d["psum"]))

    def test_next_iact_recomputed(self):
        import numpy as np
        names = self.q.CONV_NAMES
        for img in self.images:
            for prev, nxt in zip(names, names[1:]):
                with self.subTest(image=img, layer=nxt):
                    p, n = self.npz(img, prev), self.npz(img, nxt)
                    got = self.q.next_iact(p["psum"], float(p["sx"]), p["sw"], self.convs[prev]["post"],
                                           float(n["sx"]), nxt)
                    self.assertEqual(got.dtype, n["iact"].dtype)
                    self.assertTrue(np.array_equal(got, n["iact"]))

    def test_manifest_scales_match_npz(self):
        import numpy as np
        for name in self.q.CONV_NAMES:
            with self.subTest(layer=name):
                L, d = self.man["layers"][name], self.npz(self.images[0], name)
                self.assertEqual(float(d["sx"]), 2.0 ** L["sx_log2"])
                self.assertTrue(np.array_equal(d["sw"], 2.0 ** np.array(L["sw_log2"], np.float64)))


class AlexNetStats(unittest.TestCase):
    """quant_stats.py 的 build/alexnet_stats/stats.csv 與 build/alexnet_reg（實驗計畫 v0.3 P4）。
    資料不存在就 skip。"""

    @classmethod
    def setUpClass(cls):
        import os
        import quant_stats
        if not os.path.exists(quant_stats.STATS_CSV):
            raise unittest.SkipTest(f"{quant_stats.STATS_CSV} 不存在（先跑 quant_stats.py run / merge）")
        cls.qs = quant_stats
        cls.rows = {int(r["row"]): r for r in quant_stats.read_csv(quant_stats.STATS_CSV)}
        cls.n_lines = len(quant_stats.read_csv(quant_stats.STATS_CSV))

    EXPECTED_ROWS = 5000       # 2026-12-13：只跑第 513–5512 列（5 段）

    def test_row_count_and_range(self):
        self.assertEqual(self.n_lines, self.EXPECTED_ROWS)
        self.assertEqual(len(self.rows), self.n_lines)                 # 列號不重複
        self.assertFalse(any(r <= 512 for r in self.rows))             # 不含校正用的第 1–512 列

    def _check_dir(self, d, need_all):
        import json
        import os
        import numpy as np
        man_path = os.path.join(d, "manifest.json")
        if not os.path.exists(man_path):
            self.skipTest(f"{man_path} 不存在")
        with open(man_path, encoding="utf-8") as f:
            man = json.load(f)
        n_checked = 0
        for im in man["images"]:
            if im["row"] not in self.rows:
                self.assertFalse(need_all, f"row {im['row']} not in stats.csv")
                continue
            r = self.rows[im["row"]]
            self.assertEqual(r["sha256"], im["sha256"])
            for L in self.qs.qz.CONV_NAMES:
                with self.subTest(dir=os.path.basename(d), image=im["index"], layer=L):
                    p = np.load(os.path.join(d, im["index"], L + ".npz"))["psum"]
                    self.assertEqual((int(p.min()), int(p.max())),
                                     (int(r[f"{L}_psum_min"]), int(r[f"{L}_psum_max"])))
            n_checked += 1
        return n_checked

    def test_alexnet_q_matches_stats(self):
        n = self._check_dir(self.qs.Q_DIR, need_all=False)
        print(f"\n  build/alexnet_q: {n} images also in stats.csv", end=" ")

    def test_alexnet_reg_matches_stats(self):
        n = self._check_dir(self.qs.REG_DIR, need_all=True)
        self.assertGreater(n, 0)

    def test_alexnet_reg_fc_matches_stats(self):
        """fc8 overflow case（build/alexnet_reg_fc）：psum min / max 同 stats.csv，且 fc8 確實超出 20b。"""
        import os
        import numpy as np
        n = self._check_dir(self.qs.REG_FC_DIR, need_all=True)
        self.assertEqual(n, 1)
        p = np.load(os.path.join(self.qs.REG_FC_DIR, "00", "fc8.npz"))["psum"]
        self.assertGreater(int(np.sum((p < -(1 << 19)) | (p >= (1 << 19)))), 0)


class FoldRows(unittest.TestCase):
    """layer_split.fold_rows (B57): R > 3 folded into virtual channels of R = 3;
    the folded layer's conv2d equals the layer's, bias included."""

    def _layer(self, seed, C, M, R, S, U, E, F, pad):
        from layer_split import rand_layer
        rng = random.Random(seed)
        H, Wd = U * (E - 1) + R - 2 * pad, U * (F - 1) + S - 2 * pad
        L = rand_layer(rng, C, M, H, Wd, R, S, U, iact_signed=bool(seed % 2))
        if pad:                                             # conv padding, as mapper.load_layers
            Wp = Wd + 2 * pad
            L["x"] = [[[0] * Wp] * pad + [[0] * pad + row + [0] * pad for row in ch] + [[0] * Wp] * pad
                      for ch in L["x"]]
            L.update(H=H + 2 * pad, Wd=Wp)
        return L

    def _check(self, L, K):
        from layer_split import check_fold
        fl = check_fold(L)
        E = (L["H"] - L["R"]) // L["U"] + 1
        self.assertEqual((fl["n_fold"], fl["C"], fl["R"], fl["S"], fl["U"]), (K, L["C"] * K, 3, L["S"], L["U"]))
        self.assertEqual(fl["H"], L["U"] * (E - 1) + 3)
        self.assertEqual(fl["bias"], L["bias"])
        c, k = 1, K - 1                                     # virtual channel (c, k) = index c·K + k
        self.assertEqual(fl["x"][c * K + k][0], L["x"][c][3 * k])
        for r in range(3):
            want = L["W"][0][c][3 * k + r] if 3 * k + r < L["R"] else [0] * L["S"]
            self.assertEqual(fl["W"][0][c * K + k][r], want)

    def test_r11_u4_pad0(self):
        for seed in range(3):
            self._check(self._layer(seed, 2, 3, 11, 11, 4, 3, 2, 0), 4)     # K = 4, last group 2 real rows

    def test_r5_u1_pad2(self):
        for seed in range(3):
            self._check(self._layer(seed + 10, 3, 2, 5, 5, 1, 6, 4, 2), 2)  # K = 2, last group 2 real rows

    def test_r6_u2(self):
        self._check(self._layer(20, 2, 2, 6, 3, 2, 4, 3, 0), 2)              # R multiple of 3: no zero rows

    def test_wrong_fold_caught(self):
        from layer_split import fold_rows
        from conv import conv2d
        L = self._layer(30, 2, 2, 5, 5, 1, 4, 3, 0)
        fl = fold_rows(L)
        fl["W"][0][1][0], fl["W"][0][1][1] = fl["W"][0][1][1], fl["W"][0][1][0]   # rows of (c=0, k=1) swapped
        self.assertNotEqual(conv2d(fl["x"], fl["W"], 1, bias=fl["bias"]),
                            conv2d(L["x"], L["W"], 1, bias=L["bias"]))


class SplitCols(unittest.TestCase):
    """layer_split.split_cols (B58): output width cut into n chunks, each output
    from exactly one chunk, the chunks put back == conv2d of the layer."""

    def _layer(self, seed, C, M, R, S, U, E, F):
        from layer_split import rand_layer
        rng = random.Random(seed)
        return rand_layer(rng, C, M, U * (E - 1) + R, U * (F - 1) + S, R, S, U, iact_signed=bool(seed % 2))

    def test_sizes_55(self):
        from layer_split import split_cols
        L = self._layer(0, 1, 1, 3, 11, 4, 1, 55)                       # CONV1 width: Wd = 227
        self.assertEqual(L["Wd"], 227)
        ch = split_cols(L, 3)
        self.assertEqual([(c["f0"], c["n_real_f"], c["Wd"]) for c in ch], [(0, 19, 83), (19, 18, 79), (37, 18, 79)])
        self.assertEqual([(c["f0"], c["n_real_f"]) for c in split_cols(L, 2)], [(0, 28), (28, 27)])
        for c in ch:                                                     # input columns start at f0·U
            self.assertEqual(c["x"][0][0], L["x"][0][0][4 * c["f0"]:4 * c["f0"] + c["Wd"]])

    def test_u1(self):
        from layer_split import split_cols, check_cols
        for seed, n in ((1, 2), (2, 3), (3, 7)):
            L = self._layer(seed, 3, 4, 3, 3, 1, 4, 7)
            check_cols(L, split_cols(L, n))

    def test_u4(self):
        from layer_split import split_cols, check_cols
        for seed, n in ((4, 2), (5, 3)):
            L = self._layer(seed, 2, 3, 11, 11, 4, 2, 8)
            check_cols(L, split_cols(L, n))

    def test_n1_unchanged(self):
        from layer_split import split_cols
        L = self._layer(6, 2, 2, 3, 3, 1, 4, 5)
        (c,) = split_cols(L, 1)
        self.assertEqual((c["x"], c["W"], c["bias"], c["Wd"], c["f0"], c["n_real_f"]),
                         (L["x"], L["W"], L["bias"], L["Wd"], 0, 5))

    def test_wrong_split_caught(self):
        from layer_split import split_cols, check_cols
        L = self._layer(7, 2, 2, 3, 3, 1, 4, 7)
        for mut in ("twice", "bias2"):
            ch = split_cols(L, 3)
            if mut == "twice":
                ch[1]["f0"] -= 1                                         # a column twice, the last missing
            else:
                ch[2]["bias"] = [2 * b for b in ch[2]["bias"]]
            with self.assertRaises(AssertionError):
                check_cols(L, ch)


class ClusterStride(unittest.TestCase):
    """cluster.build with vertical stride U (B41 rule, PE(i, j) takes ifmap row
    i + U·j): the output entries equal conv2d with stride U, and only the rows
    some PE uses are sent (user decision 2026-12-14)."""

    def _run(self, seed, C, M, R, S, U, C0, F, iact_dense=False, wght_dense=False):
        import cluster as Cl
        rng = random.Random(seed)
        H, Wd = U * (Cl.COLS - 1) + R, U * (F - 1) + S
        L = Cl.layer(rng, C, M, H, Wd, R, S, C0, iact_dense, wght_dense, bool(seed % 2), 0.4, U=U)
        v = Cl.build(L)
        ref = conv2d(L["x"], L["W"], U, bias=L["bias"])
        self.assertEqual(len(ref[0]), Cl.COLS)
        self.assertEqual(len(ref[0][0]), F)
        for j in range(Cl.COLS):
            want = []
            for f in range(F):
                vals = [ref[m][j][f] for m in range(M)] + [0] * (M % 2)
                want += [(vals[2 * k] & Cl.PSUM_LANE) | ((vals[2 * k + 1] & Cl.PSUM_LANE) << 20)
                         for k in range(len(vals) // 2)]
            self.assertEqual(v["out"][j], want, f"column {j}")
        used = {i + U * j for i in range(R) for j in range(Cl.COLS)}
        for p in v["passes"]:
            sent = set()
            for r, order in enumerate(p["i_order"]):
                for pes, f, n in order:
                    rows = {(pe // Cl.COLS) + U * (pe % Cl.COLS) for pe in pes}
                    self.assertEqual(len(rows), 1)
                    h = rows.pop()
                    self.assertEqual(h % 3, r)                       # bank / router h % 3
                    sent.add(h)
            self.assertEqual(sent, used)
        cfg = v["cfg"]
        self.assertEqual((cfg["c0u"], cfg["n_segment"], cfg["F"]), (C0 * U, -(-S // U), F))
        self.assertEqual(cfg["listen"][:Cl.COLS * R],
                         [(i + U * j) % 3 for i in range(R) for j in range(Cl.COLS)])
        return v

    def test_u2(self):
        self._run(1, 4, 6, 3, 3, 2, 2, 4)                          # rows 0..8 all used
        self._run(2, 2, 4, 3, 5, 2, 1, 3, iact_dense=True)          # dense iacts: i_dcw = C0·U

    def test_u4(self):
        v = self._run(3, 2, 6, 3, 11, 4, 1, 3)                     # CONV1 shape after the fold
        rows = {h for p in v["passes"] for o in p["i_order"] for pes, _, _ in o
                for h in [pes[0] // 4 + 4 * (pes[0] % 4)]}
        self.assertTrue(rows.isdisjoint({3, 7, 11}))               # rows no PE uses are not sent
        self._run(4, 3, 4, 2, 5, 4, 1, 2, wght_dense=True)         # R = 2 < 3

    def test_u1_unchanged_listen(self):
        v = self._run(5, 4, 8, 3, 3, 1, 2, 4)
        self.assertEqual(v["cfg"]["c0u"], 2)


if __name__ == "__main__":
    unittest.main()
