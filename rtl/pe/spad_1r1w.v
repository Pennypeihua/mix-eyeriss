`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_1r1w : generic PE scratchpad, 1 read port + 1 write port
//
// Shared by spad_iact_data / spad_weight_data (thin wrappers that only fix
// DEPTH / WIDTH). The two address SPads use spad_2r1w.v.
//
//   - synchronous read, 1-cycle latency (one pipeline stage per SPad access,
//     Eyeriss v2 §IV-A; same as OpenEye RAM_*_generic)
//   - read-first: read + write to the same address in one cycle -> old data
//   - re = 0 -> rdata holds
//   - no reset on the array (contents undefined until written)
//
// Reference model: golden/spad.py
// -----------------------------------------------------------------------------

module spad_1r1w #(
    parameter DEPTH = 16,                   // number of entries
    parameter WIDTH = 12,                   // bits per entry
    parameter AW    = $clog2(DEPTH)         // address width
) (
    input  wire             clk,            // PE clock
    // ---- write port
    input  wire             we,             // write enable
    input  wire [AW-1:0]    waddr,          // write address
    input  wire [WIDTH-1:0] wdata,          // write data
    // ---- read port
    input  wire             re,             // read enable (0: rdata holds)
    input  wire [AW-1:0]    raddr,          // read address
    output reg  [WIDTH-1:0] rdata           // read data, valid one cycle after re
);
    // storage array (no reset)
    reg [WIDTH-1:0] mem [0:DEPTH-1];

    // read and write on the same edge: the read samples the old entry
    // (read-first) because both are non-blocking
    always @(posedge clk) begin
        if (re) rdata       <= mem[raddr];
        if (we) mem[waddr]  <= wdata;
    end
endmodule

`default_nettype wire
