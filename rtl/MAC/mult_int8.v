`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// mult_int8 : 8-bit × 8-bit UNSIGNED multiplier
//
// Composed from 16 instances of mult_2x2.
//
// Decompose each operand into four 2-bit groups:
//     A = A3·2^6 + A2·2^4 + A1·2^2 + A0
//     B = B3·2^6 + B2·2^4 + B1·2^2 + B0
//
// 16 partial products pp[i][j] = A_i × B_j (each 4 bits),
// weighted by 2^(2(i+j)) and summed.
//
// Max result = 255 × 255 = 65025 → 16-bit output.
//
// Signed INT8 is NOT handled here; wrap externally for Day 7+.
// -----------------------------------------------------------------------------

(* use_dsp = "no" *)
module mult_int8 (
    input  wire [7:0]  a,
    input  wire [7:0]  b,
    output wire [15:0] p
);
    // -----------------------------------------------------------------
    // Split operands into 2-bit groups
    // -----------------------------------------------------------------
    wire [1:0] A [0:3];
    wire [1:0] B [0:3];

    assign A[0] = a[1:0];
    assign A[1] = a[3:2];
    assign A[2] = a[5:4];
    assign A[3] = a[7:6];

    assign B[0] = b[1:0];
    assign B[1] = b[3:2];
    assign B[2] = b[5:4];
    assign B[3] = b[7:6];

    // -----------------------------------------------------------------
    // 16 × mult_2x2 instances
    // -----------------------------------------------------------------
    wire [3:0] pp [0:3][0:3];

    genvar gi, gj;
    generate
        for (gi = 0; gi < 4; gi = gi + 1) begin : row
            for (gj = 0; gj < 4; gj = gj + 1) begin : col
                mult_2x2 u_mult (
                    .a (A[gi]),
                    .b (B[gj]),
                    .p (pp[gi][gj])
                );
            end
        end
    endgenerate

    // -----------------------------------------------------------------
    // Shift each pp[i][j] by 2*(i+j), then sum
    //   bit occupancy of pp[i][j] << (2*(i+j)) :
    //       low bit  = 2*(i+j)
    //       high bit = 2*(i+j) + 3   (pp is 4b)
    //   max high bit = 2*(3+3) + 3 = 15  →  fits in 16b
    // -----------------------------------------------------------------
    wire [15:0] s [0:3][0:3];
    generate
        for (gi = 0; gi < 4; gi = gi + 1) begin : sh_row
            for (gj = 0; gj < 4; gj = gj + 1) begin : sh_col
                assign s[gi][gj] = {12'b0, pp[gi][gj]} << (2 * (gi + gj));
            end
        end
    endgenerate

    // Flat sum. Vivado / iverilog will build an adder tree from this.
    assign p = s[0][0] + s[0][1] + s[0][2] + s[0][3]
             + s[1][0] + s[1][1] + s[1][2] + s[1][3]
             + s[2][0] + s[2][1] + s[2][2] + s[2][3]
             + s[3][0] + s[3][1] + s[3][2] + s[3][3];

endmodule

`default_nettype wire