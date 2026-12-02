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
    parameter DEPTH = 32,                   // psum entries = max output channels M0 (§IV-A)
    parameter WIDTH = 20,                   // psum width (Table IV: 20b fixed-point)
    parameter AW    = $clog2(DEPTH)         // address width
) (
    input  wire             clk,            // PE clock
    // ---- write port 0 (SIMD lane 0)
    input  wire             we0,            // write enable
    input  wire [AW-1:0]    waddr0,         // write address (output channel)
    input  wire [WIDTH-1:0] wdata0,         // write data (updated psum)
    // ---- write port 1 (SIMD lane 1)
    input  wire             we1,            // write enable
    input  wire [AW-1:0]    waddr1,         // write address (output channel)
    input  wire [WIDTH-1:0] wdata1,         // write data (updated psum)
    // ---- read port 0 (SIMD lane 0)
    input  wire             re0,            // read enable (0: rdata0 holds)
    input  wire [AW-1:0]    raddr0,         // read address
    output reg  [WIDTH-1:0] rdata0,         // read data, valid one cycle after re0
    // ---- read port 1 (SIMD lane 1)
    input  wire             re1,            // read enable (0: rdata1 holds)
    input  wire [AW-1:0]    raddr1,         // read address
    output reg  [WIDTH-1:0] rdata1          // read data, valid one cycle after re1
);
    // storage array (no reset)
    reg [WIDTH-1:0] mem [0:DEPTH-1];

    // two synchronous reads, two writes, read-first; write port 1 is last,
    // so it wins on a (illegal) same-address double write
    always @(posedge clk) begin
        if (re0) rdata0       <= mem[raddr0];
        if (re1) rdata1       <= mem[raddr1];
        if (we0) mem[waddr0]  <= wdata0;
        if (we1) mem[waddr1]  <= wdata1;
    end
endmodule

`default_nettype wire
