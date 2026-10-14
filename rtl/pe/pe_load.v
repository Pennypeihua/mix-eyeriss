`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_load : one PE input port (iact in or weight in) -> address + data SPad
//
// Eyeriss v2 (Table II, §III-C): 24b port with enable/ready; a beat carries
// three 8b uncompressed iacts or two 12b compressed pairs. PE I/O FIFO
// (Fig. 18b) = sync_fifo, depth FIFO_DEPTH.
//
// Packet (this project's format, golden/pe_load.py; to be revisited):
//   header  : iact [3:0] n_cols, [8:4] fill ; weight [4:0] n_cols, [11:5] fill
//   address : sparse only; iact 6 × 4b, weight 3 × 7b per beat, low first
//   data    : iact sparse 2 × 12b, iact dense 3 × 8b (written as {4'b0, v}),
//             weight 1 × 24b per beat
// The SPads have one write port: one element is written per cycle, so a beat
// takes up to 6 cycles to unpack; the FIFO lets the next beat arrive meanwhile.
//
// en    : SPad writes allowed (the PE is not reading these SPads).
// loaded: the whole packet is in the SPads; n_cols / fill are valid.
// IACT=1: a new header is taken only after `clear` (packet consumed by a
//         window). IACT=0 (weight): a new header is taken whenever en; it
//         drops `loaded` until the new packet is complete.
//
// Reference: golden/pe_load.py
// -----------------------------------------------------------------------------

module pe_load #(
    parameter IACT       = 1,
    parameter FIFO_DEPTH = 2,
    // derived from IACT
    parameter NC_W    = IACT ? 4  : 5,
    parameter FILL_W  = IACT ? 5  : 7,
    parameter ADDR_W  = IACT ? 4  : 7,
    parameter ADDR_AW = 4,
    parameter APB     = IACT ? 6  : 3,      // addresses per beat
    parameter WORD_W  = IACT ? 12 : 24,
    parameter DATA_AW = IACT ? 4  : 7
) (
    input  wire                 clk,
    input  wire                 rst_n,

    input  wire                 sparse_en,
    input  wire                 en,
    input  wire                 clear,

    input  wire                 in_enable,
    output wire                 in_ready,
    input  wire [23:0]          in_data,

    output wire                 addr_we,
    output wire [ADDR_AW-1:0]   addr_waddr,
    output wire [ADDR_W-1:0]    addr_wdata,
    output wire                 data_we,
    output wire [DATA_AW-1:0]   data_waddr,
    output wire [WORD_W-1:0]    data_wdata,

    output reg  [NC_W-1:0]      n_cols,
    output reg  [FILL_W-1:0]    fill,
    output reg                  loaded
);

    // ---------------------------------------------------------- input FIFO
    wire        f_valid;
    wire [23:0] f_data;
    wire        f_pop;

    sync_fifo #(.WIDTH(24), .DEPTH(FIFO_DEPTH)) u_fifo (
        .clk(clk), .rst_n(rst_n),
        .in_enable(in_enable), .in_ready(in_ready), .in_data(in_data),
        .out_enable(f_valid), .out_ready(f_pop), .out_data(f_data));

    // ---------------------------------------------------------- unpacking
    localparam S_HDR = 2'd0, S_ADDR = 2'd1, S_DATA = 2'd2;
    reg [1:0]        state;
    reg              cur_valid;
    reg [23:0]       cur;
    reg [2:0]        idx;                    // element index inside cur
    reg [NC_W-1:0]   a_cnt;
    reg [FILL_W-1:0] d_cnt;

    wire dense_unpack = IACT && !sparse_en;  // 3 × 8b per beat
    wire [2:0] data_per_beat = IACT ? (sparse_en ? 3'd2 : 3'd3) : 3'd1;

    wire hdr_ok   = state == S_HDR && cur_valid && en && (!IACT || !loaded);
    wire do_addr  = state == S_ADDR && cur_valid && en;
    wire do_data  = state == S_DATA && cur_valid && en;

    wire [NC_W-1:0]   h_ncols = cur[NC_W-1:0];
    wire [FILL_W-1:0] h_fill  = cur[NC_W +: FILL_W];

    wire addr_last = a_cnt == n_cols - 1'b1;
    wire data_last = d_cnt == fill - 1'b1;

    // the current beat is used up this cycle
    wire beat_done = hdr_ok ||
                     (do_addr && (idx == APB - 1 || addr_last)) ||
                     (do_data && (idx == data_per_beat - 1 || data_last));

    assign f_pop = f_valid && (!cur_valid || beat_done);

    assign addr_we    = do_addr;
    assign addr_waddr = a_cnt[ADDR_AW-1:0];
    assign addr_wdata = cur[idx*ADDR_W +: ADDR_W];

    assign data_we    = do_data;
    assign data_waddr = d_cnt[DATA_AW-1:0];
    assign data_wdata = dense_unpack ? {{(WORD_W-8){1'b0}}, cur[idx*8 +: 8]}
                      : IACT         ? cur[idx*12 +: WORD_W]
                      :                cur[WORD_W-1:0];

    always @(posedge clk) begin
        if (!rst_n) begin
            state     <= S_HDR;
            cur_valid <= 1'b0;
            loaded    <= 1'b0;
        end else begin
            // beat register
            if (f_pop) begin
                cur       <= f_data;
                cur_valid <= 1'b1;
                idx       <= 3'd0;
            end else if (beat_done) begin
                cur_valid <= 1'b0;
            end else if (do_addr || do_data) begin
                idx <= idx + 1'b1;
            end

            if (clear) loaded <= 1'b0;

            case (state)
                S_HDR: if (hdr_ok) begin
                    n_cols <= h_ncols;
                    fill   <= h_fill;
                    a_cnt  <= 0;
                    d_cnt  <= 0;
                    loaded <= 1'b0;
                    if (sparse_en && h_ncols != 0) state <= S_ADDR;
                    else if (h_fill != 0)          state <= S_DATA;
                    else                           loaded <= 1'b1;
                end
                S_ADDR: if (do_addr) begin
                    a_cnt <= a_cnt + 1'b1;
                    if (addr_last) begin
                        if (fill != 0) state <= S_DATA;
                        else begin
                            state  <= S_HDR;
                            loaded <= 1'b1;
                        end
                    end
                end
                S_DATA: if (do_data) begin
                    d_cnt <= d_cnt + 1'b1;
                    if (data_last) begin
                        state  <= S_HDR;
                        loaded <= 1'b1;
                    end
                end
                default: state <= S_HDR;
            endcase
        end
    end

endmodule

`default_nettype wire
