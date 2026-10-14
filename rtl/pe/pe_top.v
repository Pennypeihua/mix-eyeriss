`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_top : one Eyeriss v2 sparse PE (Fig. 17)
//
//   5 SPads (sizes Fig. 17 / Table IV)
//   pe_control : stages 1-5 (iact decode -> weight decode)
//   pe_psum    : stages 6-7 (psum read / forwarding / write-back, arithmetic
//                in mac_top) and the psum output (local + psum from the PE
//                below, §III-C-3)
//
// One window per win_enable / win_ready handshake:
//   RUN   pe_control streams MAC beats into pe_psum
//   DRAIN wait until stage 6/7 are empty
//   OUT   M0 psums leave through psum_out, two per transfer
//   win_done pulses after the last psum transfer.
//
// Window sliding v1 = full reload: the iact SPads are rewritten (load ports)
// before every window; the weight SPads keep their contents. The load ports
// are plain SPad write ports for now (PE input interface not designed yet).
// Config must be stable from win start to win_done.
//
// Reference: golden/pe_control.py (write_pe_top_vectors), golden/conv.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_top (
    input  wire                        clk,
    input  wire                        rst_n,

    // config
    input  wire                        iact_sparse_en,
    input  wire [3:0]                  cfg_i_n_cols,
    input  wire [4:0]                  cfg_i_fill,
    input  wire [4:0]                  cfg_i_dense_col_words,
    input  wire                        wght_sparse_en,
    input  wire [4:0]                  cfg_w_n_cols,
    input  wire [6:0]                  cfg_w_fill,
    input  wire [6:0]                  cfg_w_dense_col_words,
    input  wire [4:0]                  cfg_c0u,
    input  wire [4:0]                  cfg_c0s,
    input  wire [3:0]                  cfg_n_seg,
    input  wire [5:0]                  cfg_m0,
    input  wire [1:0]                  cfg_mode,       // `MODE_*, only INT8 implemented
    input  wire                        iact_signed,

    // SPad load ports
    input  wire                        ia_we,
    input  wire [3:0]                  ia_waddr,
    input  wire [3:0]                  ia_wdata,
    input  wire                        id_we,
    input  wire [3:0]                  id_waddr,
    input  wire [`PAIR_W-1:0]          id_wdata,
    input  wire                        wa_we,
    input  wire [3:0]                  wa_waddr,
    input  wire [6:0]                  wa_wdata,
    input  wire                        wd_we,
    input  wire [6:0]                  wd_waddr,
    input  wire [`SIMD*`PAIR_W-1:0]    wd_wdata,

    // window
    input  wire                        win_enable,
    output wire                        win_ready,
    output reg                         win_done,

    // psums from the PE below / to the PE above (two per transfer)
    input  wire                        psum_in_enable,
    output wire                        psum_in_ready,
    input  wire [`SIMD*`PSUM_W-1:0]    psum_in_data,
    output wire                        psum_out_enable,
    input  wire                        psum_out_ready,
    output wire [`SIMD*`PSUM_W-1:0]    psum_out_data,
    output wire                        psum_out_last
);

    // ---------------------------------------------------------------- SPads
    wire        i_addr_re0, i_addr_re1, i_data_re, w_addr_re0, w_addr_re1, w_data_re;
    wire [3:0]  i_addr_raddr0, i_addr_raddr1, i_data_raddr, w_addr_raddr0, w_addr_raddr1;
    wire [6:0]  w_data_raddr;
    wire [3:0]  i_addr_rdata0, i_addr_rdata1;
    wire [`PAIR_W-1:0]       i_data_rdata;
    wire [6:0]  w_addr_rdata0, w_addr_rdata1;
    wire [`SIMD*`PAIR_W-1:0] w_data_rdata;

    spad_iact_addr   u_ia (.clk(clk), .we(ia_we), .waddr(ia_waddr), .wdata(ia_wdata),
                           .re0(i_addr_re0), .raddr0(i_addr_raddr0), .rdata0(i_addr_rdata0),
                           .re1(i_addr_re1), .raddr1(i_addr_raddr1), .rdata1(i_addr_rdata1));
    spad_iact_data   u_id (.clk(clk), .we(id_we), .waddr(id_waddr), .wdata(id_wdata),
                           .re(i_data_re), .raddr(i_data_raddr), .rdata(i_data_rdata));
    spad_weight_addr u_wa (.clk(clk), .we(wa_we), .waddr(wa_waddr), .wdata(wa_wdata),
                           .re0(w_addr_re0), .raddr0(w_addr_raddr0), .rdata0(w_addr_rdata0),
                           .re1(w_addr_re1), .raddr1(w_addr_raddr1), .rdata1(w_addr_rdata1));
    spad_weight_data u_wd (.clk(clk), .we(wd_we), .waddr(wd_waddr), .wdata(wd_wdata),
                           .re(w_data_re), .raddr(w_data_raddr), .rdata(w_data_rdata));

    wire              ps_re0, ps_re1, ps_we0, ps_we1;
    wire [4:0]        ps_raddr0, ps_raddr1, ps_waddr0, ps_waddr1;
    wire [`PSUM_W-1:0] ps_rdata0, ps_rdata1, ps_wdata0, ps_wdata1;

    spad_psum u_ps (.clk(clk),
                    .we0(ps_we0), .waddr0(ps_waddr0), .wdata0(ps_wdata0),
                    .we1(ps_we1), .waddr1(ps_waddr1), .wdata1(ps_wdata1),
                    .re0(ps_re0), .raddr0(ps_raddr0), .rdata0(ps_rdata0),
                    .re1(ps_re1), .raddr1(ps_raddr1), .rdata1(ps_rdata1));

    // ----------------------------------------------------------- window FSM
    localparam S_IDLE = 2'd0, S_RUN = 2'd1, S_DRAIN = 2'd2, S_OUT = 2'd3;
    reg  [1:0] state;

    wire pc_win_ready, pc_win_done, ps_busy, ps_out_done;
    wire win_fire = win_enable && win_ready;

    assign win_ready = (state == S_IDLE) && pc_win_ready;

    always @(posedge clk) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            win_done <= 1'b0;
        end else begin
            win_done <= 1'b0;
            case (state)
                S_IDLE:  if (win_fire)    state <= S_RUN;
                S_RUN:   if (pc_win_done) state <= S_DRAIN;
                S_DRAIN: if (!ps_busy)    state <= S_OUT;
                S_OUT:   if (ps_out_done) begin
                             state    <= S_IDLE;
                             win_done <= 1'b1;
                         end
            endcase
        end
    end

    wire out_start = (state == S_DRAIN) && !ps_busy;

    // ------------------------------------------------------- stages 1 - 5
    wire                       mac_enable;
    wire [`DATA_W-1:0]         mac_iact;
    wire [`SIMD*`ROW_W-1:0]    mac_row;
    wire [`SIMD*`DATA_W-1:0]   mac_wght;
    wire [`SIMD-1:0]           mac_gated;

    pe_control u_ctrl (
        .clk(clk), .rst_n(rst_n),
        .iact_sparse_en(iact_sparse_en), .cfg_i_n_cols(cfg_i_n_cols), .cfg_i_fill(cfg_i_fill),
        .cfg_i_dense_col_words(cfg_i_dense_col_words),
        .wght_sparse_en(wght_sparse_en), .cfg_w_n_cols(cfg_w_n_cols), .cfg_w_fill(cfg_w_fill),
        .cfg_w_dense_col_words(cfg_w_dense_col_words),
        .cfg_c0u(cfg_c0u), .cfg_c0s(cfg_c0s), .cfg_n_seg(cfg_n_seg),
        .win_enable(win_fire), .win_ready(pc_win_ready), .win_done(pc_win_done),
        .i_addr_re0(i_addr_re0), .i_addr_raddr0(i_addr_raddr0), .i_addr_rdata0(i_addr_rdata0),
        .i_addr_re1(i_addr_re1), .i_addr_raddr1(i_addr_raddr1), .i_addr_rdata1(i_addr_rdata1),
        .i_data_re(i_data_re), .i_data_raddr(i_data_raddr), .i_data_rdata(i_data_rdata),
        .w_addr_re0(w_addr_re0), .w_addr_raddr0(w_addr_raddr0), .w_addr_rdata0(w_addr_rdata0),
        .w_addr_re1(w_addr_re1), .w_addr_raddr1(w_addr_raddr1), .w_addr_rdata1(w_addr_rdata1),
        .w_data_re(w_data_re), .w_data_raddr(w_data_raddr), .w_data_rdata(w_data_rdata),
        .mac_enable(mac_enable), .mac_ready(1'b1), .mac_iact(mac_iact),
        .mac_row(mac_row), .mac_wght(mac_wght), .mac_gated(mac_gated)
    );

    // ------------------------------------------------------- stages 6 - 7
    pe_psum u_psum (
        .clk(clk), .rst_n(rst_n),
        .cfg_m0(cfg_m0), .cfg_mode(cfg_mode), .iact_signed(iact_signed),
        .win_clear(win_fire),
        .in_valid(mac_enable), .in_iact(mac_iact), .in_row(mac_row),
        .in_wght(mac_wght), .in_gated(mac_gated), .busy(ps_busy),
        .ps_re0(ps_re0), .ps_raddr0(ps_raddr0), .ps_rdata0(ps_rdata0),
        .ps_re1(ps_re1), .ps_raddr1(ps_raddr1), .ps_rdata1(ps_rdata1),
        .ps_we0(ps_we0), .ps_waddr0(ps_waddr0), .ps_wdata0(ps_wdata0),
        .ps_we1(ps_we1), .ps_waddr1(ps_waddr1), .ps_wdata1(ps_wdata1),
        .out_start(out_start), .out_done(ps_out_done),
        .psum_in_enable(psum_in_enable), .psum_in_ready(psum_in_ready),
        .psum_in_data(psum_in_data),
        .psum_out_enable(psum_out_enable), .psum_out_ready(psum_out_ready),
        .psum_out_data(psum_out_data), .psum_out_last(psum_out_last)
    );

endmodule

`default_nettype wire
