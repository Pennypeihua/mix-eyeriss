`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// sync_fifo : small synchronous FIFO, enable/ready on both sides
//
// Used as the PE input FIFO (Eyeriss v2 Fig. 18b lists PE I/O FIFOs; depth is
// not given -> DEPTH is a parameter, 2 for now = skid buffer).
// Output is combinational from the head entry (show-ahead).
// -----------------------------------------------------------------------------

module sync_fifo #(
    parameter WIDTH = 24,                   // bits per entry (PE port width, Table II)
    parameter DEPTH = 2                     // entries (not given in the paper)
) (
    input  wire             clk,            // PE clock
    input  wire             rst_n,          // synchronous reset, active low
    // ---- input side (from the NoC)
    input  wire             in_enable,      // in_data valid
    output wire             in_ready,       // FIFO not full; depends on count only
    input  wire [WIDTH-1:0] in_data,        // entry to store
    // ---- output side (to the loader)
    output wire             out_enable,     // FIFO not empty
    input  wire             out_ready,      // loader takes the head entry
    output wire [WIDTH-1:0] out_data        // head entry (show-ahead)
);
    // pointer width (1 bit also for DEPTH = 1)
    localparam AW = (DEPTH > 1) ? $clog2(DEPTH) : 1;

    // storage, read / write pointers, number of stored entries (0..DEPTH)
    reg [WIDTH-1:0] mem [0:DEPTH-1];
    reg [AW-1:0]    rptr, wptr;
    reg [AW:0]      count;

    // an entry moves only when both sides of a handshake are 1
    wire push = in_enable && in_ready;
    wire pop  = out_enable && out_ready;

    // in_ready does not look at out_ready (no combinational ready path through
    // the FIFO); with DEPTH = 2 a stream still moves one entry per cycle
    assign in_ready   = count < DEPTH;
    assign out_enable = count != 0;
    assign out_data   = mem[rptr];

    // pointers wrap at DEPTH - 1 (DEPTH need not be a power of two); push and
    // pop in the same cycle leave count unchanged
    always @(posedge clk) begin
        if (!rst_n) begin
            rptr  <= 0;
            wptr  <= 0;
            count <= 0;
        end else begin
            if (push) begin
                mem[wptr] <= in_data;
                wptr      <= (wptr == DEPTH - 1) ? 0 : wptr + 1'b1;
            end
            if (pop)
                rptr <= (rptr == DEPTH - 1) ? 0 : rptr + 1'b1;
            count <= count + push - pop;
        end
    end
endmodule

`default_nettype wire
