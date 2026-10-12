`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// mult_16x16_dnc : 16-bit operand bus, Divide-and-Conquer multi-precision
//                  multiplier (unsigned, v1)
//
// "16x16" is the operand bus width, not an INT16-only multiplier.
// Principle from Devic et al., NEWCAS 2021 (Fig. 3), scaled from 32b to 16b.
//
// Fixed-wiring binary tree. Each level doubles one operand's width,
// A first then B. Every node is always computed (cross nodes included);
// mode only drives the output mux at the end.
//
//   Level  node       count  width  recurrence
//   L0     2b x 2b    8x8    4b     L0[i][j] = A[i] * B[j]          (mult_2x2)
//   L1     4b x 2b    4x8    6b     (L0[2p+1][j] << 2) + L0[2p][j]
//   L2     4b x 4b    4x4    8b     (L1[p][2q+1] << 2) + L1[p][2q]
//   L3     8b x 4b    2x4    12b    (L2[2r+1][q] << 4) + L2[2r][q]
//   L4     8b x 8b    2x2    16b    (L3[r][2s+1] << 4) + L3[r][2s]
//   L5     16b x 8b   1x2    24b    (L4[1][s] << 8) + L4[0][s]
//   L6     16b x 16b  1      32b    (L5[1] << 8) + L5[0]
//
// Output taps (32b, lane 0 in LSBs) = diagonal nodes of one level:
//   MODE_INT2 (2'b00) : {L0[7][7], ..., L0[0][0]}   8 x 4b   SIMD-8
//   MODE_INT4 (2'b01) : {L2[3][3], ..., L2[0][0]}   4 x 8b   SIMD-4
//   MODE_INT8 (2'b10) : {L4[1][1], L4[0][0]}        2 x 16b  SIMD-2
//   MODE_W16  (2'b11) : L6                          1 x 32b
//                       FP16 mantissa uses this tap with {4'b0, mant[11:0]}.
//
// Signed support (later) changes mult_2x2 + node widths (+1) + sign control
// per sub-lane; tree topology, shift amounts and taps stay the same.
// -----------------------------------------------------------------------------

(* use_dsp = "no" *)
module mult_16x16_dnc (
    input  wire  [15:0] a,
    input  wire  [15:0] b,
    input  wire  [1:0]  mode,
    output logic [31:0] p
);
    localparam logic [1:0] MODE_INT2 = 2'b00;
    localparam logic [1:0] MODE_INT4 = 2'b01;
    localparam logic [1:0] MODE_INT8 = 2'b10;
    localparam logic [1:0] MODE_W16  = 2'b11;

    // -----------------------------------------------------------------
    // Split operands into 8 x 2-bit sub-lanes
    // -----------------------------------------------------------------
    logic [1:0]  A  [8];
    logic [1:0]  B  [8];

    logic [3:0]  L0 [8][8];
    logic [5:0]  L1 [4][8];
    logic [7:0]  L2 [4][4];
    logic [11:0] L3 [2][4];
    logic [15:0] L4 [2][2];
    logic [23:0] L5 [2];
    logic [31:0] L6;

    genvar gi, gj;
    generate
        for (gi = 0; gi < 8; gi = gi + 1) begin : split
            assign A[gi] = a[2*gi +: 2];
            assign B[gi] = b[2*gi +: 2];
        end
    endgenerate

    // -----------------------------------------------------------------
    // L0 : 64 x mult_2x2
    // -----------------------------------------------------------------
    generate
        for (gi = 0; gi < 8; gi = gi + 1) begin : l0_row
            for (gj = 0; gj < 8; gj = gj + 1) begin : l0_col
                mult_2x2 u_mult (
                    .a (A[gi]),
                    .b (B[gj]),
                    .p (L0[gi][gj])
                );
            end
        end
    endgenerate

    // -----------------------------------------------------------------
    // L1 : widen A, 4b x 2b
    // -----------------------------------------------------------------
    generate
        for (gi = 0; gi < 4; gi = gi + 1) begin : l1_row
            for (gj = 0; gj < 8; gj = gj + 1) begin : l1_col
                assign L1[gi][gj] = {L0[2*gi+1][gj], 2'b00} + {2'b00, L0[2*gi][gj]};
            end
        end
    endgenerate

    // -----------------------------------------------------------------
    // L2 : widen B, 4b x 4b
    // -----------------------------------------------------------------
    generate
        for (gi = 0; gi < 4; gi = gi + 1) begin : l2_row
            for (gj = 0; gj < 4; gj = gj + 1) begin : l2_col
                assign L2[gi][gj] = {L1[gi][2*gj+1], 2'b00} + {2'b00, L1[gi][2*gj]};
            end
        end
    endgenerate

    // -----------------------------------------------------------------
    // L3 : widen A, 8b x 4b
    // -----------------------------------------------------------------
    generate
        for (gi = 0; gi < 2; gi = gi + 1) begin : l3_row
            for (gj = 0; gj < 4; gj = gj + 1) begin : l3_col
                assign L3[gi][gj] = {L2[2*gi+1][gj], 4'b0} + {4'b0, L2[2*gi][gj]};
            end
        end
    endgenerate

    // -----------------------------------------------------------------
    // L4 : widen B, 8b x 8b
    // -----------------------------------------------------------------
    generate
        for (gi = 0; gi < 2; gi = gi + 1) begin : l4_row
            for (gj = 0; gj < 2; gj = gj + 1) begin : l4_col
                assign L4[gi][gj] = {L3[gi][2*gj+1], 4'b0} + {4'b0, L3[gi][2*gj]};
            end
        end
    endgenerate

    // -----------------------------------------------------------------
    // L5 : widen A, 16b x 8b
    // -----------------------------------------------------------------
    generate
        for (gj = 0; gj < 2; gj = gj + 1) begin : l5_col
            assign L5[gj] = {L4[1][gj], 8'b0} + {8'b0, L4[0][gj]};
        end
    endgenerate

    // -----------------------------------------------------------------
    // L6 : widen B, 16b x 16b
    // -----------------------------------------------------------------
    assign L6 = {L5[1], 8'b0} + {8'b0, L5[0]};

    // -----------------------------------------------------------------
    // Output mux : the only place mode is used
    // -----------------------------------------------------------------
    always_comb begin
        case (mode)
            MODE_INT2: p = {L0[7][7], L0[6][6], L0[5][5], L0[4][4],
                            L0[3][3], L0[2][2], L0[1][1], L0[0][0]};
            MODE_INT4: p = {L2[3][3], L2[2][2], L2[1][1], L2[0][0]};
            MODE_INT8: p = {L4[1][1], L4[0][0]};
            default:   p = L6;      // MODE_W16
        endcase
    end

endmodule

`default_nettype wire
