`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_iact_addr : 9 × 4b, iact address vector: the start data word of each
// segment (CSC column, §IV-A), entry i = address[i] of the address vector
// (Fig. 16), one per segment of the sliding-window buffer (pe_load). The newest segment ends at the buffer tail (sw_tail), see
// golden/csc_encode.py.
// Size: Eyeriss v2 Fig. 17 / Table IV. 2R1W, behaviour: see spad_2r1w.v.
// -----------------------------------------------------------------------------

module spad_iact_addr #(
    parameter DEPTH = 9,                    // address vector entries
    parameter WIDTH = 4,                    // bits per entry
    parameter AW    = $clog2(DEPTH)         // address width
) (
    input  wire             clk,            // PE clock
    // ---- write port (from pe_load)
    input  wire             we,             // write enable
    input  wire [AW-1:0]    waddr,          // address index (segment)
    input  wire [WIDTH-1:0] wdata,          // start address of that column
    // ---- read port 0 (from pe_control): address[c]
    input  wire             re0,            // read enable
    input  wire [AW-1:0]    raddr0,         // column c
    output wire [WIDTH-1:0] rdata0,         // start of column c
    // ---- read port 1 (from pe_control): address[c+1]
    input  wire             re1,            // read enable
    input  wire [AW-1:0]    raddr1,         // column c + 1
    output wire [WIDTH-1:0] rdata1          // start of column c + 1 = end of column c
);
    // the storage itself: generic 2R1W SPad with this size
    spad_2r1w #(.DEPTH(DEPTH), .WIDTH(WIDTH)) u_spad (
        .clk(clk), .we(we), .waddr(waddr), .wdata(wdata),
        .re0(re0), .raddr0(raddr0), .rdata0(rdata0),
        .re1(re1), .raddr1(raddr1), .rdata1(rdata1)
    );
endmodule

`default_nettype wire
