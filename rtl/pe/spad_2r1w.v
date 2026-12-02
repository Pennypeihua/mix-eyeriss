`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_2r1w : generic PE scratchpad, 2 read ports + 1 write port
//
// Used by the two CSC address SPads (spad_iact_addr, spad_weight_addr; thin
// wrappers that only fix DEPTH / WIDTH). The second read port is this
// project's choice (not in the paper): the CSC column reads in pe_control
// read a column's start addr[c] and the next start addr[c+1] in the same
// cycle, so a jump to any column costs no bubble. Both address SPads are
// registers in Eyeriss v2 Fig. 17, so the extra port is one more read mux.
//
// Behaviour otherwise identical to spad_1r1w.v: synchronous read, 1-cycle
// latency, read-first, re = 0 -> rdata holds, no reset on the array.
//
// Reference model: golden/spad.py
// -----------------------------------------------------------------------------

module spad_2r1w #(
    parameter DEPTH = 16,                   // number of entries
    parameter WIDTH = 7,                    // bits per entry
    parameter AW    = $clog2(DEPTH)         // address width
) (
    input  wire             clk,            // PE clock
    // ---- write port
    input  wire             we,             // write enable
    input  wire [AW-1:0]    waddr,          // write address
    input  wire [WIDTH-1:0] wdata,          // write data
    // ---- read port 0 (address[c])
    input  wire             re0,            // read enable (0: rdata0 holds)
    input  wire [AW-1:0]    raddr0,         // read address
    output reg  [WIDTH-1:0] rdata0,         // read data, valid one cycle after re0
    // ---- read port 1 (address[c+1])
    input  wire             re1,            // read enable (0: rdata1 holds)
    input  wire [AW-1:0]    raddr1,         // read address
    output reg  [WIDTH-1:0] rdata1          // read data, valid one cycle after re1
);
    // storage array (no reset)
    reg [WIDTH-1:0] mem [0:DEPTH-1];

    // two independent synchronous reads + one write, read-first
    always @(posedge clk) begin
        if (re0) rdata0     <= mem[raddr0];
        if (re1) rdata1     <= mem[raddr1];
        if (we)  mem[waddr] <= wdata;
    end
endmodule

`default_nettype wire
