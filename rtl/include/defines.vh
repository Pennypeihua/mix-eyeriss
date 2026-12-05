// -----------------------------------------------------------------------------
// defines.vh : interface freeze between the MAC and PE control
// (docs/plan-v0.5.md §3.1)
//
//   SETTLED  : decided, depend on it freely
//   PENDING  : waiting for a decision; placeholder value, never hard-code it
//              in another module
//   PROPOSAL : not discussed yet; change only affects that interface
//
// Include with:  `include "defines.vh"   (iverilog: -I rtl/include)
// -----------------------------------------------------------------------------
`ifndef DEFINES_VH
`define DEFINES_VH

// SETTLED -- MAC mode encoding (mult_16x16_dnc, golden/mult_16x16_dnc.py)
`define MODE_INT2   2'd0
`define MODE_INT4   2'd1
`define MODE_INT8   2'd2
`define MODE_W16    2'd3        // 16-bit lane; FP16 mantissa uses this tap

// SETTLED for INT8 / PENDING (Q5) for INT4 / INT2 / FP16
// CSC data-SPad pair, Eyeriss v2 §IV-A: 4b count + 8b data = 12b
`define COUNT_W     4
`define DATA_W      8
`define PAIR_W      (`COUNT_W + `DATA_W)

// SETTLED -- SIMD width of the baseline PE (Eyeriss v2 §IV-B: 2 MACs,
// 24b weight data SPad entry). Wider SIMD for INT4 / INT2 is Q6 / Q8.
`define SIMD        2

// SETTLED (2026-10-13) -- one psum = 20b, Eyeriss v2 Fig. 17 (32 × 20b).
// INT accumulates in 20b two's complement (paper baseline); Q2-c: FP16
// accumulates in FP16 (16b), which fits the same 20b.
`define PSUM_W      20
`define PSUM_DEPTH  32

// SETTLED -- row index on the PE -> MAC interface = psum address. Max M0 = 32;
// 6b so a SIMD pad lane (row = previous row + 1 <= M0, always gated) does not
// wrap when the column's last non-zero is at row M0 - 1.
`define ROW_W       6

// SETTLED -- MAC operand container (mult_16x16_dnc): 1x FP16 / 2x INT8 /
// 4x INT4 / 8x INT2 per 16b operand
`define OPND_W      16

// SETTLED (2026-10-14) -- mac_top interface: a / b operand containers, product
// registered in stage 6, acc_out = acc_in + (add_sel ? addend : product) in
// stage 7, `SIMD lanes of `PSUM_W. Lane count for INT4 / INT2 is Q6 / Q8.
// PENDING -- FP16 vs INT16 select on the W16 tap (no pin yet).

// PROPOSAL -- PE stage 5 -> MAC handshake: mac_enable / mac_ready
// (enable = valid, naming as the Eyeriss v2 NoC routers, §III).

// PENDING (Q2-a / Q2-b) -- signed control: iact signed/unsigned is runtime
// configurable (Eyeriss v2 §II); weight assumed always signed. No pin yet.

// SETTLED (2026-11-07) -- iact router routing mode (Eyeriss v2 §III-C names the
// four modes; the encoding is this project's). Weight router: 1b, 0 unicast,
// 1 H multicast. Psum router: 2b {out_sel, in_sel}, see noc_mesh_psum.v.
`define NOC_UNICAST      2'd0
`define NOC_H_MULTICAST  2'd1
`define NOC_V_MULTICAST  2'd2
`define NOC_BROADCAST    2'd3

`endif
