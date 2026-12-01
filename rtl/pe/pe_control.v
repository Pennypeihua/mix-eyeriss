`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_control : Eyeriss v2 sparse PE control, pipeline stages 1-5 (one window)
//
// Eyeriss v2 §IV-A: 7 stages -- two fetch non-zero iacts, three read the
// corresponding weights, two do the MAC and write the psum back / out; iact is
// read before weight so that a weight is only read for a non-zero iact.
// One clock per stage (2026-10-14):
//   1 iact addr SPad read                  (iact csc_decode, stage A)
//   2 iact data SPad read                  (iact csc_decode, stage B)
//   3 window position from the iact; weight addr SPad read (weight csc_decode A)
//   4 weight data SPad read                (weight csc_decode B)
//   5 psum address = accumulated counts (§IV-A: "the corresponding addresses
//     of the psums to update can be calculated by accumulating the counts"),
//     registered in s5_* below
//   6-7 MAC + psum read/update -- pe_psum / mac_top (mac_* port)
// Which work sits in which of the three weight stages is not spelled out in
// the paper; this split is this project's reading of §IV-A.
//
// Window position -> weight column (golden/pe_control.py):
//   iact at row r of segment k -> window position p = k*C0U + r -> weight
//   column p. Positions p >= C0S (tail of the last segment) and zero iacts
//   (dense zeros, count-overflow placeholders) fetch no weights.
// The iact value rides to the MAC stage as the weight decoder's sideband.
// Window sliding (§IV-A, 2026-10-14): the iact SPads are rings kept by
// pe_load (golden/pe_load.py IactRing). Segment k of the window is in slot
// (i_head + k) mod 9; k rides through the iact decoder as its sideband and
// gives the window position. i_newest / i_tail / i_full / i_dbase describe
// the ring for csc_decode (RING = 1).
//
// win_enable / win_ready starts a window; win_done pulses once when every
// segment has been requested and stages 1-5 are empty. That is at least two
// cycles after the last MAC beat is accepted (mac_enable && mac_ready), later
// if iacts that fetch no weights are still being read; a window with no MAC
// beat at all (every iact zero) also ends with win_done.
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
    input  wire [4:0]                  cfg_i_dense_col_words, // dense: C0U
    // iact ring state (pe_load)
    input  wire [3:0]                  i_head,                // slot of window segment 0
    input  wire [3:0]                  i_newest,              // newest live slot
    input  wire [3:0]                  i_tail,                // end word of the newest slot
    input  wire [8:0]                  i_full,                // slot holds 16 words
    input  wire [3:0]                  i_dbase,               // dense: first word of segment 0
    input  wire                        wght_sparse_en,
    input  wire [4:0]                  cfg_w_n_cols,          // columns of the weight packet (header, not config)
    input  wire [6:0]                  cfg_w_fill,            // data words of the weight packet (header, not config)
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
    reg        s5_valid;                // stage-5 register holds a beat
    reg  [3:0] seg;                     // next iact segment to request
    wire       i_idle, w_idle;

    assign win_ready = !running;
    wire win_fire = win_enable && win_ready;

    wire        i_req_ready;
    wire        i_req_enable = running && (seg < cfg_n_seg);
    wire [4:0]  slot_sum     = i_head + seg;                      // <= 8 + 8
    wire [3:0]  i_slot       = slot_sum >= 9 ? 4'(slot_sum - 9) : slot_sum[3:0];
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
                if (!i_req_enable && i_idle && w_idle && !s5_valid) begin
                    running  <= 1'b0;
                    win_done <= 1'b1;
                end
            end
        end
    end

    // ---------------------------------------------------- stages 1-2: iact
    wire                 i_out_enable, i_out_ready;
    wire [3:0]           i_out_side;            // k: segment index in the window
    wire [`ROW_W-1:0]    i_out_row;
    wire [`DATA_W-1:0]   i_out_data;

    csc_decode #(
        .LANES(1), .COUNT_W(`COUNT_W), .DATA_W(`DATA_W),
        .ADDR_DEPTH(9), .ADDR_W(4), .DATA_DEPTH(16), .ROW_W(`ROW_W), .SIDE_W(4), .RING(1)
    ) u_iact (
        .clk(clk), .rst_n(rst_n),
        .sparse_en(iact_sparse_en), .cfg_n_cols(4'd0), .cfg_fill(5'd0),
        .cfg_dense_col_words(cfg_i_dense_col_words),
        .ring_newest(i_newest), .ring_tail(i_tail), .ring_full(i_full), .ring_dbase(i_dbase),
        .req_enable(i_req_enable), .req_ready(i_req_ready), .req_col(i_slot), .req_rel(seg),
        .req_side(seg),
        .addr_re0(i_addr_re0), .addr_raddr0(i_addr_raddr0), .addr_rdata0(i_addr_rdata0),
        .addr_re1(i_addr_re1), .addr_raddr1(i_addr_raddr1), .addr_rdata1(i_addr_rdata1),
        .data_re(i_data_re), .data_raddr(i_data_raddr), .data_rdata(i_data_rdata),
        .out_enable(i_out_enable), .out_ready(i_out_ready), .out_col(),
        .out_side(i_out_side), .out_last(), .out_row(i_out_row),
        .out_data(i_out_data), .out_gated(), .idle(i_idle)
    );

    // ------------------------------------- iact -> weight column (stage 2/3)
    wire [8:0] win_pos  = i_out_side * cfg_c0u + i_out_row;    // k*C0U + r
    wire       need_w   = (i_out_data != 0) && (win_pos < cfg_c0s);

    wire       w_req_ready;
    wire       w_req_enable = i_out_enable && need_w;
    assign     i_out_ready  = need_w ? w_req_ready : 1'b1;      // drop: consume at once

    // ---------------------------------------------------- stages 3-5: weight
    wire                        w_out_enable, w_out_ready;
    wire [`DATA_W-1:0]          w_out_iact;
    wire [`SIMD*`ROW_W-1:0]     w_out_row;
    wire [`SIMD*`DATA_W-1:0]    w_out_wght;
    wire [`SIMD-1:0]            w_out_gated;

    csc_decode #(
        .LANES(`SIMD), .COUNT_W(`COUNT_W), .DATA_W(`DATA_W),
        .ADDR_DEPTH(16), .ADDR_W(7), .DATA_DEPTH(96), .ROW_W(`ROW_W), .SIDE_W(`DATA_W)
    ) u_wght (
        .clk(clk), .rst_n(rst_n),
        .sparse_en(wght_sparse_en), .cfg_n_cols(cfg_w_n_cols), .cfg_fill(cfg_w_fill),
        .cfg_dense_col_words(cfg_w_dense_col_words),
        .ring_newest(4'd0), .ring_tail(7'd0), .ring_full(16'd0), .ring_dbase(7'd0),
        .req_enable(w_req_enable), .req_ready(w_req_ready), .req_col(win_pos[3:0]),
        .req_rel(4'd0),
        .req_side(i_out_data),
        .addr_re0(w_addr_re0), .addr_raddr0(w_addr_raddr0), .addr_rdata0(w_addr_rdata0),
        .addr_re1(w_addr_re1), .addr_raddr1(w_addr_raddr1), .addr_rdata1(w_addr_rdata1),
        .data_re(w_data_re), .data_raddr(w_data_raddr), .data_rdata(w_data_rdata),
        .out_enable(w_out_enable), .out_ready(w_out_ready), .out_col(),
        .out_side(w_out_iact), .out_last(), .out_row(w_out_row),
        .out_data(w_out_wght), .out_gated(w_out_gated), .idle(w_idle)
    );

    // ---------------------------------------------------- stage 5 register
    // psum addresses (out_row, accumulated counts) are formed while the weight
    // data leaves the SPad; this register closes stage 5.
    reg [`DATA_W-1:0]         s5_iact;
    reg [`SIMD*`ROW_W-1:0]    s5_row;
    reg [`SIMD*`DATA_W-1:0]   s5_wght;
    reg [`SIMD-1:0]           s5_gated;

    assign w_out_ready = !s5_valid || mac_ready;

    always @(posedge clk) begin
        if (!rst_n)
            s5_valid <= 1'b0;
        else if (w_out_enable && w_out_ready)
            s5_valid <= 1'b1;
        else if (mac_ready)
            s5_valid <= 1'b0;

        if (w_out_enable && w_out_ready) begin
            s5_iact  <= w_out_iact;
            s5_row   <= w_out_row;
            s5_wght  <= w_out_wght;
            s5_gated <= w_out_gated;
        end
    end

    assign mac_enable = s5_valid;
    assign mac_iact   = s5_iact;
    assign mac_row    = s5_row;
    assign mac_wght   = s5_wght;
    assign mac_gated  = s5_gated;

endmodule

`default_nettype wire
