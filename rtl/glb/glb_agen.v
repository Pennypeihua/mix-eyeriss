`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// glb_agen : GLB address generator. One run = cfg_repeat passes of cfg_len
// consecutive addresses, pass k starts at cfg_base + k * cfg_stride.
// cfg_len = 0 or cfg_repeat = 0: start does nothing. start while active is
// ignored. cfg_* only need to be stable at start.
//
// active && advance moves to the next address; active drops after the last one.
//
// The field widths are parameters; the defaults (9 / 10 / 9 / 8) are
// provisional (docs/baseline-deviations.md U9). Fields are never truncated:
// golden check_agen rejects a config that does not fit.
//
// Reference: golden/glb.py (agen_addrs); range checks are golden check_agen.
// -----------------------------------------------------------------------------

module glb_agen #(
    parameter ADDR_W   = 9,
    parameter LEN_W    = 10,
    parameter STRIDE_W = 9,
    parameter REPEAT_W = 8
) (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                start,
    input  wire [ADDR_W-1:0]   cfg_base,
    input  wire [LEN_W-1:0]    cfg_len,
    input  wire [STRIDE_W-1:0] cfg_stride,
    input  wire [REPEAT_W-1:0] cfg_repeat,
    input  wire                advance,
    output reg                 active,
    output reg  [ADDR_W-1:0]   addr
);

    reg [ADDR_W-1:0]   pass_base;
    reg [LEN_W-1:0]    beats_left;     // after the current address
    reg [REPEAT_W-1:0] passes_left;    // after the current pass
    reg [LEN_W-1:0]    len;
    reg [STRIDE_W-1:0] stride;

    wire [ADDR_W-1:0]  next_base = pass_base + stride;

    always @(posedge clk) begin
        if (!rst_n) begin
            active <= 1'b0;
        end else if (!active) begin
            if (start && cfg_len != 0 && cfg_repeat != 0) begin
                active      <= 1'b1;
                addr        <= cfg_base;
                pass_base   <= cfg_base;
                beats_left  <= cfg_len - 1'b1;
                passes_left <= cfg_repeat - 1'b1;
                len         <= cfg_len;
                stride      <= cfg_stride;
            end
        end else if (advance) begin
            if (beats_left != 0) begin
                addr       <= addr + 1'b1;
                beats_left <= beats_left - 1'b1;
            end else if (passes_left != 0) begin
                addr        <= next_base;
                pass_base   <= next_base;
                beats_left  <= len - 1'b1;
                passes_left <= passes_left - 1'b1;
            end else begin
                active <= 1'b0;
            end
        end
    end

endmodule

`default_nettype wire
