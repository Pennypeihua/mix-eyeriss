`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// mac_top : precision-dependent arithmetic of PE stages 6-7
// (docs/module-spec.md; interface frozen 2026-10-14)
//
//   stage 6 : mul_en -> product of each operand lane is registered
//             a = iact container (16b), b = weight container (16b)
//   stage 7 : acc_out[l] = acc_in[l] + product[l]   (add_sel = 0, MAC)
//             acc_out[l] = acc_in[l] + addend[l]    (add_sel = 1, psum output:
//                                                    local + psum from below)
//   The same adder serves both; the PE never needs them in the same cycle.
//
// Not here: psum SPad addressing, forwarding, valid bits, output sequencing
// (pe_psum.v, precision-independent).
//
// Implemented: MODE_INT8, 2 lanes, lane l = bits [8l+7:8l]; iact lane signed
// or unsigned (Eyeriss v2 §II), weight lane always signed (Q2-b, settled
// 2026-11-16); 20b add (Eyeriss v2 §II, Fig. 17); two's complement is a
// project inference (Q2-a), the paper only states 20-bit accumulation.
// INT8 MULTIPLIER = PLACEHOLDER (behavioural *). To be replaced by
// mult_16x16_dnc once its signed version is done; INT4 / INT2
// wait for Q6 / Q8, FP16 (fp16_mult_top + FP16 add, Q2-c) after that.
//
// Reference: golden/mac_top.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module mac_top (
    input  wire                     clk,

    input  wire [1:0]               mode,          // `MODE_*; only `MODE_INT8 implemented
    input  wire                     iact_signed,

    // stage 6
    input  wire                     mul_en,
    input  wire [`OPND_W-1:0]       a,
    input  wire [`OPND_W-1:0]       b,

    // stage 7
    input  wire                     add_sel,
    input  wire [`SIMD*`PSUM_W-1:0] acc_in,
    input  wire [`SIMD*`PSUM_W-1:0] addend,
    output wire [`SIMD*`PSUM_W-1:0] acc_out
);

    localparam PW = `PSUM_W;

    genvar l;
    generate
        for (l = 0; l < `SIMD; l = l + 1) begin : g_lane
            // ---- stage 6: INT8 placeholder multiplier
            wire signed [8:0]  xs = iact_signed ? {a[8*l+7], a[8*l +: 8]} : {1'b0, a[8*l +: 8]};
            wire signed [7:0]  ws = b[8*l +: 8];
            wire signed [16:0] p  = xs * ws;
            reg  [PW-1:0]      prod;

            always @(posedge clk)
                if (mul_en) prod <= {{(PW-17){p[16]}}, p};

            // ---- stage 7
            wire [PW-1:0] rhs = add_sel ? addend[l*PW +: PW] : prod;
            assign acc_out[l*PW +: PW] = acc_in[l*PW +: PW] + rhs;
        end
    endgenerate

endmodule

`default_nettype wire
