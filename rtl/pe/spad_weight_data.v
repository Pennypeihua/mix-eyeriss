`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_weight_data : 96 × 24b, weight 2 × {count[3:0], data[7:0]} (SIMD = 2)
// Size: Eyeriss v2 Fig. 17 / Table IV. Behaviour: see spad_1r1w.v.
// -----------------------------------------------------------------------------

module spad_weight_data #(
    parameter DEPTH = 96,
    parameter WIDTH = 24,
    parameter AW    = $clog2(DEPTH)
) (
    input  wire             clk,
    input  wire             we,
    input  wire [AW-1:0]    waddr,
    input  wire [WIDTH-1:0] wdata,
    input  wire             re,
    input  wire [AW-1:0]    raddr,
    output wire [WIDTH-1:0] rdata
);
    spad_1r1w #(.DEPTH(DEPTH), .WIDTH(WIDTH)) u_spad (
        .clk(clk), .we(we), .waddr(waddr), .wdata(wdata),
        .re(re), .raddr(raddr), .rdata(rdata)
    );
endmodule

`default_nettype wire
