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
// Inputs (pe_load, golden/pe_load.py): iact in / weight in, 24b enable/ready
// (Eyeriss v2 Table II), 2-entry FIFO each, one load packet = header
// {n_cols, n_words} + address beats + data beats. n_cols / n_words come from
// the header, not from config.
// Window sliding (Eyeriss v2 §IV-A, 2026-10-14): the iact SPads are a
// sliding-window buffer (pe_load, sw_*): a new segment overwrites a segment
// already computed, head / tail pointers, no data moved. The first window of
// a row arrives as one packet with all its segments (reset), every later
// window as one packet with one new segment.
// A window starts when the buffer holds cfg_n_seg segments, an iact packet has
// arrived since the previous window started (each window brings its own: the
// reset packet or its new segment -- so segments left over from the previous
// row never start a window), and the weights are loaded; when its computation
// is done (pc_win_done) the oldest segment is dropped, so the next segment can
// load while the psums go out. Weights stay
// until the next weight packet. Packets are written into the SPads only while
// the SPads are not read: in IDLE (not in the cycle a window starts) and while
// the psums are being sent out (OUT) -> the next window's iacts load during OUT.
// Per-layer config must be stable from win start to win_done.
// Weight status (Step 6, B45): wght_new = a weight packet has been committed
// since this PE last started a window, so it is the packet of the coming pass
// and not the one the PE already computed with. wght_done = wght_new && loaded.
// Status only: when weights arrive is up to the controller (it asks off-chip
// for one pass at a time and gates the GLB weight wires), the datapath does not
// change. Simulation only: sim_w_overwrite flags a weight packet committed
// while the previous one has not been used by any window yet (more than one
// packet per pass, e.g. off-chip sent more than the controller asked for).
//
// Reference: golden/pe_control.py (write_pe_top_vectors), golden/conv.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_top (
    input  wire                        clk,                    // PE clock
    input  wire                        rst_n,                  // synchronous reset, active low

    // ---- per-layer config (stable from window start to win_done)
    input  wire                        iact_sparse_en,         // 1: iacts in CSC, 0: dense
    input  wire [4:0]                  cfg_i_dense_col_words,  // iact dense: words per segment (C0U)
    input  wire                        wght_sparse_en,         // 1: weights in CSC, 0: dense
    input  wire [6:0]                  cfg_w_dense_col_words,  // weight dense: words per weight column
    input  wire [4:0]                  cfg_c0u,                // C0 x U: iacts per segment
    input  wire [4:0]                  cfg_c0s,                // C0 x S: iacts per window
    input  wire [3:0]                  cfg_n_seg,              // segments per window, ceil(S/U)
    input  wire [5:0]                  cfg_m0,                 // M0: output channels = psums (1 .. 32)
    input  wire [1:0]                  cfg_mode,               // `MODE_*, only INT8 implemented
    input  wire                        iact_signed,            // iacts signed (weights always signed)

    // ---- input ports (24b, Eyeriss v2 Table II)
    input  wire                        iact_in_enable,         // iact beat valid
    output wire                        iact_in_ready,          // iact FIFO can take a beat
    input  wire [23:0]                 iact_in_data,           // iact packet beat
    input  wire                        wght_in_enable,         // weight beat valid
    output wire                        wght_in_ready,          // weight FIFO can take a beat
    input  wire [23:0]                 wght_in_data,           // weight packet beat

    // ---- window
    input  wire                        win_enable,             // controller: start a window when ready
    output wire                        win_ready,              // a window can start (iacts + weights in)
    output reg                         win_done,               // pulse after the window's last psum transfer

    // ---- psums from the PE below / to the PE above (two per transfer, §III-C-3)
    input  wire                        psum_in_enable,         // psum_in_data valid
    output wire                        psum_in_ready,          // psum_in_data taken this cycle
    input  wire [`SIMD*`PSUM_W-1:0]    psum_in_data,           // two psums from the PE below
    output wire                        psum_out_enable,        // psum_out_data valid
    input  wire                        psum_out_ready,         // receiver takes psum_out_data
    output wire [`SIMD*`PSUM_W-1:0]    psum_out_data,          // two psums: local + psum_in
    output wire                        psum_out_last,          // last transfer of the window

    // ---- weight status for the controller (B45)
    output wire                        wght_done               // the next pass's weights are loaded
);

    // ---------------------------------------------------------------- SPads
    // the five SPads of Fig. 17; written by pe_load, read by pe_control
    // (iact / weight) and pe_psum (psum)
    wire        i_addr_we, i_data_we, w_addr_we, w_data_we;
    wire [3:0]  i_addr_waddr, i_data_waddr, w_addr_waddr;
    wire [6:0]  w_data_waddr;
    wire [3:0]  i_addr_wdata;
    wire [`PAIR_W-1:0]       i_data_wdata;
    wire [6:0]  w_addr_wdata;
    wire [`SIMD*`PAIR_W-1:0] w_data_wdata;

    wire        i_addr_re0, i_addr_re1, i_data_re, w_addr_re0, w_addr_re1, w_data_re;
    wire [3:0]  i_addr_raddr0, i_addr_raddr1, i_data_raddr, w_addr_raddr0, w_addr_raddr1;
    wire [6:0]  w_data_raddr;
    wire [3:0]  i_addr_rdata0, i_addr_rdata1;
    wire [`PAIR_W-1:0]       i_data_rdata;
    wire [6:0]  w_addr_rdata0, w_addr_rdata1;
    wire [`SIMD*`PAIR_W-1:0] w_data_rdata;

    spad_iact_addr   u_ia (.clk(clk), .we(i_addr_we), .waddr(i_addr_waddr), .wdata(i_addr_wdata),
                           .re0(i_addr_re0), .raddr0(i_addr_raddr0), .rdata0(i_addr_rdata0),
                           .re1(i_addr_re1), .raddr1(i_addr_raddr1), .rdata1(i_addr_rdata1));
    spad_iact_data   u_id (.clk(clk), .we(i_data_we), .waddr(i_data_waddr), .wdata(i_data_wdata),
                           .re(i_data_re), .raddr(i_data_raddr), .rdata(i_data_rdata));
    spad_weight_addr u_wa (.clk(clk), .we(w_addr_we), .waddr(w_addr_waddr), .wdata(w_addr_wdata),
                           .re0(w_addr_re0), .raddr0(w_addr_raddr0), .rdata0(w_addr_rdata0),
                           .re1(w_addr_re1), .raddr1(w_addr_raddr1), .rdata1(w_addr_rdata1));
    spad_weight_data u_wd (.clk(clk), .we(w_data_we), .waddr(w_data_waddr), .wdata(w_data_wdata),
                           .re(w_data_re), .raddr(w_data_raddr), .rdata(w_data_rdata));

    // psum SPad, read and written only by pe_psum
    wire              ps_re0, ps_re1, ps_we0, ps_we1;
    wire [4:0]        ps_raddr0, ps_raddr1, ps_waddr0, ps_waddr1;
    wire [`PSUM_W-1:0] ps_rdata0, ps_rdata1, ps_wdata0, ps_wdata1;

    spad_psum u_ps (.clk(clk),
                    .we0(ps_we0), .waddr0(ps_waddr0), .wdata0(ps_wdata0),
                    .we1(ps_we1), .waddr1(ps_waddr1), .wdata1(ps_wdata1),
                    .re0(ps_re0), .raddr0(ps_raddr0), .rdata0(ps_rdata0),
                    .re1(ps_re1), .raddr1(ps_raddr1), .rdata1(ps_rdata1));

    // ----------------------------------------------------------- window FSM
    // IDLE -> RUN (stages 1-5) -> DRAIN (stages 6-7 empty) -> OUT (psums out)
    localparam S_IDLE = 2'd0, S_RUN = 2'd1, S_DRAIN = 2'd2, S_OUT = 2'd3;
    reg  [1:0] state;

    wire pc_win_ready, pc_win_done, ps_busy, ps_out_done;
    wire w_loaded, w_load_idle, i_pkt_done, w_pkt_done;  // w_load_idle: read by the cluster / mesh TB stats
    reg  i_fresh;                       // iact packet committed since the last window start
    wire [3:0] sw_head, sw_newest, sw_tail, sw_live, sw_dense_base;
    wire [8:0] sw_full;
    wire win_fire = win_enable && win_ready;

    // a window can start: idle, pe_control idle, a new iact packet, a full
    // window of segments in the buffer, weights loaded
    assign win_ready = (state == S_IDLE) && pc_win_ready && i_fresh &&
                       (sw_live >= cfg_n_seg) && w_loaded;

    // weight status: a weight packet arrived after the last window start
    reg w_new;                          // weight packet committed since the last window start
    always @(posedge clk) begin
        if (!rst_n)          w_new <= 1'b0;
        else if (w_pkt_done) w_new <= 1'b1;
        else if (win_fire)   w_new <= 1'b0;
    end
    assign wght_done = w_new && w_loaded;
`ifndef SYNTHESIS
    // simulation only: a second weight packet before any window used the first
    wire sim_w_overwrite = rst_n === 1'b1 && w_pkt_done && w_new;
`endif

    // iact status: an iact packet arrived after the last window start
    always @(posedge clk) begin
        if (!rst_n)          i_fresh <= 1'b0;
        else if (win_fire)   i_fresh <= 1'b0;
        else if (i_pkt_done) i_fresh <= 1'b1;
    end

    // SPad writes from the input ports only while no SPad is being read.
    // Not in the cycle a window starts: a packet commit (i_pkt_done) there
    // would coincide with win_fire, which has priority in i_fresh above, so the
    // packet would not count as fresh for the next window.
    wire load_en = (state == S_OUT) || (state == S_IDLE && !win_fire);

    // ---------------------------------------------------------- input ports
    // weight packet header, used by pe_control's weight CSC column read
    wire [4:0] w_n_cols;
    wire [6:0] w_n_words;

    // iact in: sliding-window buffer; the oldest segment is dropped when a
    // window's computation is done
    pe_load #(.IACT(1), .FIFO_DEPTH(2)) u_iact_in (
        .clk(clk), .rst_n(rst_n),
        .sparse_en(iact_sparse_en), .en(load_en), .clear(1'b0),
        .drop(pc_win_done), .cfg_n_seg(cfg_n_seg), .cfg_dense_seg_words(cfg_i_dense_col_words),
        .in_enable(iact_in_enable), .in_ready(iact_in_ready), .in_data(iact_in_data),
        .addr_we(i_addr_we), .addr_waddr(i_addr_waddr), .addr_wdata(i_addr_wdata),
        .data_we(i_data_we), .data_waddr(i_data_waddr), .data_wdata(i_data_wdata),
        .n_cols(), .n_words(), .loaded(), .load_idle(), .pkt_done(i_pkt_done),   // iact: n_cols / n_words not used (sw_* state instead)
        .sw_head(sw_head), .sw_newest(sw_newest), .sw_tail(sw_tail),
        .sw_live(sw_live), .sw_dense_base(sw_dense_base), .sw_full(sw_full));

    // weight in: one packet holds all weights of a pass; stays until the next
    pe_load #(.IACT(0), .FIFO_DEPTH(2)) u_wght_in (
        .clk(clk), .rst_n(rst_n),
        .sparse_en(wght_sparse_en), .en(load_en), .clear(1'b0),
        .drop(1'b0), .cfg_n_seg(4'd0), .cfg_dense_seg_words(5'd0),
        .in_enable(wght_in_enable), .in_ready(wght_in_ready), .in_data(wght_in_data),
        .addr_we(w_addr_we), .addr_waddr(w_addr_waddr), .addr_wdata(w_addr_wdata),
        .data_we(w_data_we), .data_waddr(w_data_waddr), .data_wdata(w_data_wdata),
        .n_cols(w_n_cols), .n_words(w_n_words), .loaded(w_loaded), .load_idle(w_load_idle), .pkt_done(w_pkt_done),
        .sw_head(), .sw_newest(), .sw_tail(), .sw_live(), .sw_dense_base(), .sw_full());   // weights: no sliding window

    // window state transitions; win_done pulses when the psums are out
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

    // start the psum output once stages 6-7 are empty
    wire out_start = (state == S_DRAIN) && !ps_busy;

    // ------------------------------------------------------- stages 1 - 5
    // pe_control: iact / weight CSC column reads -> MAC beats (stage 5 register)
    wire                       mac_enable;
    wire [`DATA_W-1:0]         mac_iact;
    wire [`SIMD*`ROW_W-1:0]    mac_row;
    wire [`SIMD*`DATA_W-1:0]   mac_wght;
    wire [`SIMD-1:0]           mac_gated;

    pe_control u_ctrl (
        .clk(clk), .rst_n(rst_n),
        .iact_sparse_en(iact_sparse_en),
        .sw_head(sw_head), .sw_newest(sw_newest), .sw_tail(sw_tail), .sw_full(sw_full), .sw_dense_base(sw_dense_base),
        .cfg_i_dense_col_words(cfg_i_dense_col_words),
        .wght_sparse_en(wght_sparse_en), .wpkt_n_cols(w_n_cols), .wpkt_n_words(w_n_words),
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
    // pe_psum: psum read / MAC / write-back, then the psum output phase;
    // win_clear marks every psum row unwritten at window start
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
