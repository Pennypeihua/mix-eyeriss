`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_weight_addr : 16 × 7b, weight address vector (CSC column start addresses)
// Size: Eyeriss v2 Fig. 17 / Table IV (registers).
//
// 2 read ports + 1 write port. The second read port is this project's choice
// (not in the paper): csc_decode reads a column's start addr[c] and the next
// start addr[c+1] in the same cycle, so a jump to any weight column costs no
// bubble. Cost: one extra 16:1 × 7b read mux on a register array.
//
// Behaviour otherwise identical to spad_1r1w.v: synchronous read, 1-cycle
// latency, read-first, re = 0 -> rdata holds, no reset on the array.
//
// Reference model: golden/spad.py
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
    output reg  [WIDTH-1:0] rdata0,
    input  wire             re1,
    input  wire [AW-1:0]    raddr1,
    output reg  [WIDTH-1:0] rdata1
);
    reg [WIDTH-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (re0) rdata0     <= mem[raddr0];
        if (re1) rdata1     <= mem[raddr1];
        if (we)  mem[waddr] <= wdata;
    end
endmodule

`default_nettype wire
