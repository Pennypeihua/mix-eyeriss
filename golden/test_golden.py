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
        self.assertEqual((first["layer"], first["m"], first["e"], first["c"], first["s"]),
                         ("CONV1", 0, 0, 0, 16))
        self.assertIn("WARNING 20b overflow: layer CONV1", err.getvalue())
        OVERFLOW_LOG.clear()

    def test_conv2d_overflow_position(self):
        OVERFLOW_LOG.clear()
        with contextlib.redirect_stderr(io.StringIO()):
            conv2d([[[255] * 6 for _ in range(6)]], [[[[127] * 6 for _ in range(6)]]], 1, layer="L3")
        self.assertEqual({k: OVERFLOW_LOG[0][k] for k in ("layer", "f", "e", "r", "s")},
                         dict(layer="L3", f=0, e=0, r=2, s=4))       # MAC number 2*6 + 4 + 1 = 17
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
            # bias 2^19 - 100 fits; + 127*127 at e = 1 does not
            conv1d([[0, 127]], [[[127]]], 1, layer="FC6", bias=[(1 << 19) - 100])
        o = OVERFLOW_LOG[0]
        self.assertEqual((o["layer"], o["term"], o["m"], o["e"], o["s"]), ("FC6", "mac", 0, 1, 0))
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


if __name__ == "__main__":
    unittest.main()
