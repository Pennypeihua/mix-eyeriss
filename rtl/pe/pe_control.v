`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_control : Eyeriss v2 sparse PE control, pipeline stages 1-5 (one window)
//
// Eyeriss v2 §IV-A: 7 stages; iact is read before weight so that a weight is
// only read for a non-zero iact.
//   stages 1-2 : iact csc_decode   (iact addr SPad -> iact data SPad)
//   stages 3-5 : weight csc_decode (weight addr SPad -> weight data SPad -> out)
//   stages 6-7 : MAC + psum read/update -- NOT in this module (mac_* port)
//
// Window position -> weight column (golden/pe_control.py):
//   iact at row r of segment k -> window position p = k*C0U + r -> weight
//   column p. Positions p >= C0S (tail of the last segment) and zero iacts
//   (dense zeros, count-overflow placeholders) fetch no weights.
// The iact value rides to the MAC stage as the weight decoder's sideband.
// Window sliding (segment replacement) is not handled yet: one window =
// iact segments 0 .. cfg_n_seg-1.
//
// win_enable / win_ready starts a window; win_done pulses once after the last
// MAC beat of the window has been accepted (mac_enable && mac_ready).
// Config must be stable from win start to win_done.
//
// SPad sizes: Eyeriss v2 Fig. 17 / Table IV. Reference: golden/pe_control.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_control (
    input  wire                        clk,
    input  wire                        rst_n,

    // config: iact (9×4b addr, 16×12b data) and weight (16×7b addr, 96×24b data)
    input  wire                        iact_sparse_en,
    input  wire [3:0]                  cfg_i_n_cols,          // segments stored
    input  wire [4:0]                  cfg_i_fill,            // iact data words written
    input  wire [4:0]                  cfg_i_dense_col_words, // dense: C0U
    input  wire                        wght_sparse_en,
    input  wire [4:0]                  cfg_w_n_cols,          // weight columns (C0S)
    input  wire [6:0]                  cfg_w_fill,            // weight data words written
    input  wire [6:0]                  cfg_w_dense_col_words, // dense: ceil(M0 / 2)
    input  wire [4:0]                  cfg_c0u,               // iacts per segment
    input  wire [4:0]                  cfg_c0s,               // iacts per window
    input  wire [3:0]                  cfg_n_seg,             // ceil(C0S / C0U)

    // window start / done
    input  wire                        win_enable,
    output wire                        win_ready,
    output reg                         win_done,

    // iact SPads (read ports)
    output wire                        i_addr_re0,
    output wire [3:0]                  i_addr_raddr0,
    input  wire [3:0]                  i_addr_rdata0,
    output wire                        i_addr_re1,
    output wire [3:0]                  i_addr_raddr1,
    input  wire [3:0]                  i_addr_rdata1,
    output wire                        i_data_re,
    output wire [3:0]                  i_data_raddr,
    input  wire [`PAIR_W-1:0]          i_data_rdata,

    // weight SPads (read ports)
    output wire                        w_addr_re0,
    output wire [3:0]                  w_addr_raddr0,
    input  wire [6:0]                  w_addr_rdata0,
    output wire                        w_addr_re1,
    output wire [3:0]                  w_addr_raddr1,
    input  wire [6:0]                  w_addr_rdata1,
    output wire                        w_data_re,
    output wire [6:0]                  w_data_raddr,
    input  wire [`SIMD*`PAIR_W-1:0]    w_data_rdata,

    // stage 5 -> MAC stage (one beat per weight data word, SIMD lanes)
    output wire                        mac_enable,
    input  wire                        mac_ready,
    output wire [`DATA_W-1:0]          mac_iact,
    output wire [`SIMD*`ROW_W-1:0]     mac_row,     // psum address per lane
    output wire [`SIMD*`DATA_W-1:0]    mac_wght,
    output wire [`SIMD-1:0]            mac_gated
);

    // ---------------------------------------------------------- window FSM
    reg        running;
    reg  [3:0] seg;                     // next iact segment to request
    wire       i_idle, w_idle;

    assign win_ready = !running;
    wire win_fire = win_enable && win_ready;

    wire        i_req_ready;
    wire        i_req_enable = running && (seg < cfg_n_seg);
    wire        i_req_fire   = i_req_enable && i_req_ready;

    always @(posedge clk) begin
        if (!rst_n) begin
            running  <= 1'b0;
            win_done <= 1'b0;
        end else begin
            win_done <= 1'b0;
            if (win_fire) begin
                running <= 1'b1;
                seg     <= 4'd0;
            end else if (running) begin
                if (i_req_fire)
                    seg <= seg + 1'b1;
                if (!i_req_enable && i_idle && w_idle) begin
                    running  <= 1'b0;
                    win_done <= 1'b1;
                end
            end
        end
    end

    // ---------------------------------------------------- stages 1-2: iact
    wire                 i_out_enable, i_out_ready, i_out_last;
    wire [3:0]           i_out_col;
    wire [0:0]           i_out_side;
    wire [`ROW_W-1:0]    i_out_row;
    wire [`DATA_W-1:0]   i_out_data;
    wire [0:0]           i_out_gated;

    csc_decode #(
        .LANES(1), .COUNT_W(`COUNT_W), .DATA_W(`DATA_W),
        .ADDR_DEPTH(9), .ADDR_W(4), .DATA_DEPTH(16), .ROW_W(`ROW_W), .SIDE_W(1)
    ) u_iact (
        .clk(clk), .rst_n(rst_n),
        .sparse_en(iact_sparse_en), .cfg_n_cols(cfg_i_n_cols), .cfg_fill(cfg_i_fill),
        .cfg_dense_col_words(cfg_i_dense_col_words),
        .req_enable(i_req_enable), .req_ready(i_req_ready), .req_col(seg), .req_side(1'b0),
        .addr_re0(i_addr_re0), .addr_raddr0(i_addr_raddr0), .addr_rdata0(i_addr_rdata0),
        .addr_re1(i_addr_re1), .addr_raddr1(i_addr_raddr1), .addr_rdata1(i_addr_rdata1),
        .data_re(i_data_re), .data_raddr(i_data_raddr), .data_rdata(i_data_rdata),
        .out_enable(i_out_enable), .out_ready(i_out_ready), .out_col(i_out_col),
        .out_side(i_out_side), .out_last(i_out_last), .out_row(i_out_row),
        .out_data(i_out_data), .out_gated(i_out_gated), .idle(i_idle)
    );

    // ------------------------------------- iact -> weight column (stage 2/3)
    wire [8:0] win_pos  = i_out_col * cfg_c0u + i_out_row;     // k*C0U + r
    wire       need_w   = (i_out_data != 0) && (win_pos < cfg_c0s);

    wire       w_req_ready;
    wire       w_req_enable = i_out_enable && need_w;
    assign     i_out_ready  = need_w ? w_req_ready : 1'b1;      // drop: consume at once

    // ---------------------------------------------------- stages 3-5: weight
    wire                        w_out_last;
    wire [3:0]                  w_out_col;

    csc_decode #(
        .LANES(`SIMD), .COUNT_W(`COUNT_W), .DATA_W(`DATA_W),
        .ADDR_DEPTH(16), .ADDR_W(7), .DATA_DEPTH(96), .ROW_W(`ROW_W), .SIDE_W(`DATA_W)
    ) u_wght (
        .clk(clk), .rst_n(rst_n),
        .sparse_en(wght_sparse_en), .cfg_n_cols(cfg_w_n_cols), .cfg_fill(cfg_w_fill),
        .cfg_dense_col_words(cfg_w_dense_col_words),
        .req_enable(w_req_enable), .req_ready(w_req_ready), .req_col(win_pos[3:0]),
        .req_side(i_out_data),
        .addr_re0(w_addr_re0), .addr_raddr0(w_addr_raddr0), .addr_rdata0(w_addr_rdata0),
        .addr_re1(w_addr_re1), .addr_raddr1(w_addr_raddr1), .addr_rdata1(w_addr_rdata1),
        .data_re(w_data_re), .data_raddr(w_data_raddr), .data_rdata(w_data_rdata),
        .out_enable(mac_enable), .out_ready(mac_ready), .out_col(w_out_col),
        .out_side(mac_iact), .out_last(w_out_last), .out_row(mac_row),
        .out_data(mac_wght), .out_gated(mac_gated), .idle(w_idle)
    );

endmodule

`default_nettype wire
