`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_iact_data : 16 × 12b, iact count-data pairs {count[3:0], data[7:0]}
// (4b count + 8b data = 12b, §IV-A; the bit order is this project's)
// Size: Eyeriss v2 Fig. 17 / Table IV. Behaviour: see spad_1r1w.v.
// -----------------------------------------------------------------------------

module spad_iact_data #(
    parameter DEPTH = 16,                   // data words
    parameter WIDTH = 12,                   // bits per entry
    parameter AW    = $clog2(DEPTH)         // address width
) (
    input  wire             clk,            // PE clock
    // ---- write port (from pe_load)
    input  wire             we,             // write enable
    input  wire [AW-1:0]    waddr,          // word address
    input  wire [WIDTH-1:0] wdata,          // count-data pair(s)
    // ---- read port (from pe_control)
    input  wire             re,             // read enable
    input  wire [AW-1:0]    raddr,          // word address
    output wire [WIDTH-1:0] rdata           // count-data pair(s), one cycle after re
);
    // the storage itself: generic 1R1W SPad with this size
    spad_1r1w #(.DEPTH(DEPTH), .WIDTH(WIDTH)) u_spad (
        .clk(clk), .we(we), .waddr(waddr), .wdata(wdata),
        .re(re), .raddr(raddr), .rdata(rdata)
    );
endmodule

`default_nettype wire
