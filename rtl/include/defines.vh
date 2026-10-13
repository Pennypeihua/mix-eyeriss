// -----------------------------------------------------------------------------
// defines.vh : project-wide constants shared by the PE and the MAC
//
// Include with:  `include "defines.vh"   (iverilog: -I rtl/include)
// -----------------------------------------------------------------------------
`ifndef DEFINES_VH
`define DEFINES_VH

// MAC mode encoding (mult_16x16_dnc, golden/mult_16x16_dnc.py)
`define MODE_INT2   2'd0
`define MODE_INT4   2'd1
`define MODE_INT8   2'd2
`define MODE_W16    2'd3        // 16-bit lane; FP16 mantissa uses this tap

// CSC data-SPad pair (Eyeriss v2 §IV-A: 4b count + 8b data = 12b)
`define COUNT_W     4
`define DATA_W      8
`define PAIR_W      (`COUNT_W + `DATA_W)

// SIMD width of the baseline PE (Eyeriss v2 §IV-B: 2 MACs, 24b weight word)
`define SIMD        2

// psum word: Eyeriss v2 Fig. 17 psum SPad is 32 × 20b. Q2 (decided):
// FP16 accumulates in FP16 = 16b, which fits the same 20b word.
`define PSUM_W      20
`define PSUM_DEPTH  32

// row index on the PE -> MAC interface. Max M0 = 32 (psum SPad depth); 6b so a
// SIMD pad lane (row = M0, always gated) does not wrap.
`define ROW_W       6

`endif
