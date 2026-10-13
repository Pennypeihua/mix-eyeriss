`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_weight_addr : 16 × 7b, weight address vector (CSC column start addresses; the last
// column ends at the data SPad fill count, see golden/csc_encode.py)
// Size: Eyeriss v2 Fig. 17 / Table IV. 2R1W, behaviour: see spad_2r1w.v.
// -----------------------------------------------------------------------------

module spad_weight_addr #(
    parameter DEPTH = 16,
    parameter WIDTH = 7,
    parameter AW    = $clog2(DEPTH)
) (
    input  wire             clk,
    input  wire             we,
    input  wire [AW-1:0]    waddr,
    input  wire [WIDTH-1:0] wdata,
    input  wire             re0,
    input  wire [AW-1:0]    raddr0,
    output wire [WIDTH-1:0] rdata0,
    input  wire             re1,
    input  wire [AW-1:0]    raddr1,
    output wire [WIDTH-1:0] rdata1
);
    spad_2r1w #(.DEPTH(DEPTH), .WIDTH(WIDTH)) u_spad (
        .clk(clk), .we(we), .waddr(waddr), .wdata(wdata),
        .re0(re0), .raddr0(raddr0), .rdata0(rdata0),
        .re1(re1), .raddr1(raddr1), .rdata1(rdata1)
    );
endmodule

`default_nettype wire
