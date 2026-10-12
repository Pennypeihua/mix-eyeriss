`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// mult_2x2 : 2-bit × 2-bit unsigned multiplier
//
// Fundamental building block for the reconfigurable INT8/FP16 MAC.
// Both the INT8 integer datapath and the FP16 mantissa multiplier are
// composed from arrays of this unit.
//
// 2b × 2b : max 3 × 3 = 9  →  4-bit output
// -----------------------------------------------------------------------------

(* use_dsp = "no" *)
module mult_2x2 (
    input  wire [1:0] a,
    input  wire [1:0] b,
    output wire [3:0] p
);
    assign p = a * b;
endmodule

`default_nettype wire