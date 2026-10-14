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
    parameter WIDTH = 24,
    parameter DEPTH = 2
) (
    input  wire             clk,
    input  wire             rst_n,
    input  wire             in_enable,
    output wire             in_ready,
    input  wire [WIDTH-1:0] in_data,
    output wire             out_enable,
    input  wire             out_ready,
    output wire [WIDTH-1:0] out_data
);
    localparam AW = (DEPTH > 1) ? $clog2(DEPTH) : 1;

    reg [WIDTH-1:0] mem [0:DEPTH-1];
    reg [AW-1:0]    rptr, wptr;
    reg [AW:0]      count;

    wire push = in_enable && in_ready;
    wire pop  = out_enable && out_ready;

    assign in_ready   = count < DEPTH;
    assign out_enable = count != 0;
    assign out_data   = mem[rptr];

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
