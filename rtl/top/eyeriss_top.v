`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// eyeriss_top : controller + mesh_top (Step 6). The layer command comes in by
// scan chain, the off-chip streams come from outside (scope A):
//   iact   per bank, per pass: one length beat (B44), then the routing beats
//          and packets that go to the router
//   weight per weight router: one pass's packets after each rising edge of
//          weight_req, nothing more (B45; the GLB weight wires are closed
//          while weight_req is low)
//   bias   per psum bank: W entries per tile on the standalone / start clusters
//          when bias_en = 1
//   psum   out per psum bank: W entries per tile on the standalone / end clusters
// Cluster k = r*COLS + c, r = 0 the north row; per-cluster buses at [k*w +: w].
//
// Reference: golden/command.py
// -----------------------------------------------------------------------------

module eyeriss_top #(
    parameter ROWS      = 1,
    parameter COLS      = 1,
    parameter RAM_STYLE = "block",
    parameter NC        = ROWS * COLS,
    parameter CMD_W     = 52 + NC * 37          // scan length: layer 52b (P 9b, B53) + 37b per cluster
) (
    input  wire                 clk,
    input  wire                 rst_n,

    input  wire                 scan_en,
    input  wire                 scan_in,
    output wire                 scan_out,
    input  wire                 start,
    output wire                 done,
    output wire                 weight_req,     // to the DMA: send the next pass's weights

    input  wire [NC*3-1:0]      oc_iact_enable,
    output wire [NC*3-1:0]      oc_iact_ready,
    input  wire [NC*72-1:0]     oc_iact_data,
    input  wire [NC*3-1:0]      oc_weight_enable,
    output wire [NC*3-1:0]      oc_weight_ready,
    input  wire [NC*72-1:0]     oc_weight_data,
    input  wire [NC*4-1:0]      oc_bias_enable,
    output wire [NC*4-1:0]      oc_bias_ready,
    input  wire [NC*160-1:0]    oc_bias_data,
    output wire [NC*4-1:0]      oc_psum_enable,
    input  wire [NC*4-1:0]      oc_psum_ready,
    output wire [NC*160-1:0]    oc_psum_data
);

    // agen config width; P field width of the command and the pass counters (B53)
    localparam CFG_W = 36, PASS_W = 9;

    wire [NC*3*CFG_W-1:0] iw, ir;
    wire [NC*4*CFG_W-1:0] pw, pr;
    wire [NC*3-1:0]  iws, irs, iwb, irb;
    wire [NC*4-1:0]  pws, prs, pwb, prb, pbe;
    wire [NC*4*PASS_W-1:0] pp;
    wire [NC*6-1:0]  imode;
    wire [NC*3-1:0]  wmode;
    wire [NC*8-1:0]  pmode, chain;
    wire [NC*24-1:0] listen, m_mode;
    wire [NC*12-1:0] isp, wsp, sgn;
    wire [NC*60-1:0] c0u, c0s;
    wire [NC*48-1:0] n_segment;
    wire [NC*72-1:0] m0;
    wire [NC-1:0]    w_done;

    controller #(.NC(NC), .CFG_W(CFG_W), .PASS_W(PASS_W)) u_ctrl (
        .clk(clk), .rst_n(rst_n), .scan_en(scan_en), .scan_in(scan_in), .scan_out(scan_out),
        .start(start), .done(done),
        .iact_wr_busy(iwb), .psum_wr_busy(pwb), .psum_rd_busy(prb), .w_done(w_done),
        .oc_psum_fire(oc_psum_enable & oc_psum_ready),
        .cfg_iact_wr(iw), .cfg_iact_wr_start(iws), .cfg_iact_rd(ir), .cfg_iact_rd_start(irs),
        .cfg_psum_wr(pw), .cfg_psum_wr_start(pws), .cfg_psum_rd(pr), .cfg_psum_rd_start(prs),
        .cfg_psum_passes(pp), .cfg_psum_bias_en(pbe),
        .cfg_iact_mode(imode), .cfg_weight_mode(wmode), .cfg_psum_mode(pmode),
        .cfg_iact_listen(listen), .cfg_chain_len(chain),
        .cfg_pe_iact_sparse(isp), .cfg_pe_wght_sparse(wsp),
        .cfg_pe_c0u(c0u), .cfg_pe_c0s(c0s), .cfg_pe_n_segment(n_segment), .cfg_pe_m0(m0), .cfg_pe_mode(m_mode),
        .cfg_pe_iact_signed(sgn), .weight_req(weight_req));

    mesh_top #(.ROWS(ROWS), .COLS(COLS), .RAM_STYLE(RAM_STYLE), .CFG_W(CFG_W), .PASS_W(PASS_W),
               .LEN_HDR(1), .WGT_REQ(1)) u_mesh (
        .clk(clk), .rst_n(rst_n),
        .cfg_iact_bypass({NC*3{1'b0}}), .cfg_iact_wr(iw), .cfg_iact_wr_start(iws),
        .cfg_iact_rd(ir), .cfg_iact_rd_start(irs), .iact_wr_busy(iwb), .iact_rd_busy(irb),
        .cfg_psum_bypass({NC*4{1'b0}}), .cfg_psum_wr(pw), .cfg_psum_wr_start(pws),
        .cfg_psum_rd(pr), .cfg_psum_rd_start(prs), .cfg_psum_passes(pp), .cfg_psum_bias_en(pbe),
        .psum_wr_busy(pwb), .psum_rd_busy(prb),
        .oc_iact_enable(oc_iact_enable), .oc_iact_ready(oc_iact_ready), .oc_iact_data(oc_iact_data),
        .oc_weight_enable(oc_weight_enable), .oc_weight_ready(oc_weight_ready), .oc_weight_data(oc_weight_data),
        .oc_bias_enable(oc_bias_enable), .oc_bias_ready(oc_bias_ready), .oc_bias_data(oc_bias_data),
        .oc_psum_enable(oc_psum_enable), .oc_psum_ready(oc_psum_ready), .oc_psum_data(oc_psum_data),
        .cfg_iact_mode(imode), .cfg_weight_mode(wmode), .cfg_psum_mode(pmode),
        .cfg_iact_listen(listen), .cfg_chain_len(chain),
        .cfg_pe_iact_sparse(isp), .cfg_pe_wght_sparse(wsp),
        .cfg_pe_c0u(c0u), .cfg_pe_c0s(c0s), .cfg_pe_n_segment(n_segment), .cfg_pe_m0(m0), .cfg_pe_mode(m_mode),
        .cfg_pe_iact_signed(sgn), .weight_req({NC{weight_req}}), .w_done(w_done));

endmodule

`default_nettype wire
