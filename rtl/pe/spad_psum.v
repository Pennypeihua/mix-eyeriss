`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_psum : 32 × 20b partial-sum scratchpad, 2 read + 2 write ports
//
// Size: Eyeriss v2 Fig. 17 / Table IV. Two R/W port pairs because SIMD = 2
// updates two psums per cycle (Eyeriss v2 §IV-B).
//
//   - synchronous read, 1-cycle latency, read-first, re = 0 -> rdata holds
//     (same as spad_1r1w.v)
//   - we0 && we1 to the same address in one cycle is illegal (the two SIMD
//     lanes always hit different output channels); if it happens, port 1 wins
//   - no reset on the array
//   - Fig. 17 marks this SPad as registers; two write ports cannot map to a
//     single FPGA LUTRAM/BRAM, so this is expected to synthesize to FFs.
//
// Reference model: golden/spad.py
// -----------------------------------------------------------------------------

module spad_psum #(
    parameter DEPTH = 32,
    parameter WIDTH = 20,
    parameter AW    = $clog2(DEPTH)
) (
    input  wire             clk,
    input  wire             we0,
    input  wire [AW-1:0]    waddr0,
    input  wire [WIDTH-1:0] wdata0,
    input  wire             we1,
    input  wire [AW-1:0]    waddr1,
    input  wire [WIDTH-1:0] wdata1,
    input  wire             re0,
    input  wire [AW-1:0]    raddr0,
    output reg  [WIDTH-1:0] rdata0,
    input  wire             re1,
    input  wire [AW-1:0]    raddr1,
    output reg  [WIDTH-1:0] rdata1
);
    reg [WIDTH-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (re0) rdata0       <= mem[raddr0];
        if (re1) rdata1       <= mem[raddr1];
        if (we0) mem[waddr0]  <= wdata0;
        if (we1) mem[waddr1]  <= wdata1;
    end
endmodule

`default_nettype wire
