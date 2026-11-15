`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// cluster_top : one Eyeriss v2 cluster (Table II): GLB cluster + router cluster
// (3 iact, 3 weight, 4 psum routers) + 3×4 PEs + the local networks.
//
//   iact   GLB iact bank r -> iact router r (src 0 -> dst 0) -> noc_local
//          (3 routers -> 12 PEs, every PE listens to one router, packets framed
//          by routing beats, golden/noc_local.py)
//   weight GLB weight wire k -> weight router k -> noc_local of PE row k (4 PEs)
//   psum   GLB psum bank j -> psum router j (src 0 -> dst 1) -> bottom PE of
//          column j -> ... -> PE row L-1 (cfg_chain_len, 1..3) -> psum router j
//          (src 1 -> dst 0) -> GLB psum bank j
//   PE(i, j): i = row (0 = bottom), j = column, index p = i*4 + j.
//
// The router mesh ports (iact N / S / H, weight H, psum N in / S out) are
// brought out for the 8×2 mesh; a single cluster leaves them idle.
// Per-PE config is static per layer (Eyeriss v2 §II: the layer command holds
// each PE's workload). PE rows above the chain length get no psum input.
// win_enable of every PE is tied to 1: a PE runs a window whenever it can.
// Weight status (Step 6, B45): w_done = AND of wght_done over the used PEs,
// PE(i, j) used when i < chain length of column j. weight_req opens the GLB
// weight wires when WGT_REQ = 1.
//
// Reference: golden/cluster.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module cluster_top #(
    parameter RAM_STYLE = "block",
    parameter CFG_W     = 36,
    parameter PASS_W    = 4,
    parameter LEN_HDR   = 0,            // iact banks take a length beat (B44)
    parameter WGT_REQ   = 0             // GLB weight wires open only on weight_req (B45)
) (
    input  wire                 clk,
    input  wire                 rst_n,

    // GLB config (see glb_cluster.v)
    input  wire [2:0]           cfg_iact_bypass,
    input  wire [3*CFG_W-1:0]   cfg_iact_wr,
    input  wire [2:0]           cfg_iact_wr_start,
    input  wire [3*CFG_W-1:0]   cfg_iact_rd,
    input  wire [2:0]           cfg_iact_rd_start,
    output wire [2:0]           iact_wr_busy,
    output wire [2:0]           iact_rd_busy,
    input  wire [3:0]           cfg_psum_bypass,
    input  wire [4*CFG_W-1:0]   cfg_psum_wr,
    input  wire [3:0]           cfg_psum_wr_start,
    input  wire [4*CFG_W-1:0]   cfg_psum_rd,
    input  wire [3:0]           cfg_psum_rd_start,
    input  wire [4*PASS_W-1:0]  cfg_psum_passes,
    input  wire [3:0]           cfg_psum_bias_en,
    output wire [3:0]           psum_wr_busy,
    output wire [3:0]           psum_rd_busy,

    // off-chip
    input  wire [2:0]           oc_iact_enable,
    output wire [2:0]           oc_iact_ready,
    input  wire [71:0]          oc_iact_data,
    input  wire [2:0]           oc_weight_enable,
    output wire [2:0]           oc_weight_ready,
    input  wire [71:0]          oc_weight_data,
    input  wire [3:0]           oc_bias_enable,
    output wire [3:0]           oc_bias_ready,
    input  wire [159:0]         oc_bias_data,
    output wire [3:0]           oc_psum_enable,
    input  wire [3:0]           oc_psum_ready,
    output wire [159:0]         oc_psum_data,

    // router modes
    input  wire [5:0]           cfg_iact_mode,      // 2b per iact router
    input  wire [2:0]           cfg_weight_mode,
    input  wire [7:0]           cfg_psum_mode,      // 2b per psum router

    // mesh ports: iact router r port N / S / H at index r*3 + 0 / 1 / 2
    input  wire [8:0]           mesh_iact_in_enable,
    output wire [8:0]           mesh_iact_in_ready,
    input  wire [9*24-1:0]      mesh_iact_in_data,
    output wire [8:0]           mesh_iact_out_enable,
    input  wire [8:0]           mesh_iact_out_ready,
    output wire [9*24-1:0]      mesh_iact_out_data,
    input  wire [2:0]           mesh_weight_in_enable,
    output wire [2:0]           mesh_weight_in_ready,
    input  wire [71:0]          mesh_weight_in_data,
    output wire [2:0]           mesh_weight_out_enable,
    input  wire [2:0]           mesh_weight_out_ready,
    output wire [71:0]          mesh_weight_out_data,
    input  wire [3:0]           mesh_psum_in_enable,     // from the north
    output wire [3:0]           mesh_psum_in_ready,
    input  wire [159:0]         mesh_psum_in_data,
    output wire [3:0]           mesh_psum_out_enable,    // to the south
    input  wire [3:0]           mesh_psum_out_ready,
    output wire [159:0]         mesh_psum_out_data,

    // local networks
    input  wire [12*2-1:0]      cfg_iact_listen,    // per PE: iact router 0..2
    input  wire [4*2-1:0]       cfg_chain_len,      // per column: 1..3 PE rows

    // per-PE config, PE p at [p*w +: w]
    input  wire [11:0]          cfg_pe_iact_sparse,
    input  wire [12*5-1:0]      cfg_pe_i_dcw,
    input  wire [11:0]          cfg_pe_wght_sparse,
    input  wire [12*7-1:0]      cfg_pe_w_dcw,
    input  wire [12*5-1:0]      cfg_pe_c0u,
    input  wire [12*5-1:0]      cfg_pe_c0s,
    input  wire [12*4-1:0]      cfg_pe_n_seg,
    input  wire [12*6-1:0]      cfg_pe_m0,
    input  wire [12*2-1:0]      cfg_pe_mode,
    input  wire [11:0]          cfg_pe_iact_signed,

    // weight status for the controller (B45)
    input  wire                 weight_req,
    output wire                 w_done
);

    localparam PW = `SIMD * `PSUM_W;            // 40b psum port

    // ------------------------------------------------------------------ GLB
    wire [2:0]   g_iact_en, g_iact_rdy, g_wght_en, g_wght_rdy;
    wire [71:0]  g_iact_data, g_wght_data;
    wire [3:0]   g_pin_en, g_pin_rdy, g_pout_en, g_pout_rdy;
    wire [159:0] g_pin_data, g_pout_data;

    glb_cluster #(.RAM_STYLE(RAM_STYLE), .PASS_W(PASS_W), .LEN_HDR(LEN_HDR), .WGT_REQ(WGT_REQ)) u_glb (
        .weight_req(weight_req),
        .clk(clk), .rst_n(rst_n),
        .cfg_iact_bypass(cfg_iact_bypass), .cfg_iact_wr(cfg_iact_wr), .cfg_iact_wr_start(cfg_iact_wr_start),
        .cfg_iact_rd(cfg_iact_rd), .cfg_iact_rd_start(cfg_iact_rd_start),
        .iact_wr_busy(iact_wr_busy), .iact_rd_busy(iact_rd_busy),
        .oc_iact_enable(oc_iact_enable), .oc_iact_ready(oc_iact_ready), .oc_iact_data(oc_iact_data),
        .rt_iact_enable(g_iact_en), .rt_iact_ready(g_iact_rdy), .rt_iact_data(g_iact_data),
        .cfg_psum_bypass(cfg_psum_bypass), .cfg_psum_wr(cfg_psum_wr), .cfg_psum_wr_start(cfg_psum_wr_start),
        .cfg_psum_rd(cfg_psum_rd), .cfg_psum_rd_start(cfg_psum_rd_start),
        .psum_wr_busy(psum_wr_busy), .psum_rd_busy(psum_rd_busy),
        .rt_psum_in_enable(g_pin_en), .rt_psum_in_ready(g_pin_rdy), .rt_psum_in_data(g_pin_data),
        .rt_psum_out_enable(g_pout_en), .rt_psum_out_ready(g_pout_rdy), .rt_psum_out_data(g_pout_data),
        .oc_psum_enable(oc_psum_enable), .oc_psum_ready(oc_psum_ready), .oc_psum_data(oc_psum_data),
        .cfg_psum_passes(cfg_psum_passes), .cfg_psum_bias_en(cfg_psum_bias_en),
        .oc_psum_in_enable(oc_bias_enable), .oc_psum_in_ready(oc_bias_ready), .oc_psum_in_data(oc_bias_data),
        .oc_weight_enable(oc_weight_enable), .oc_weight_ready(oc_weight_ready), .oc_weight_data(oc_weight_data),
        .rt_weight_enable(g_wght_en), .rt_weight_ready(g_wght_rdy), .rt_weight_data(g_wght_data));

    // ------------------------------------------------------------- routers
    wire [2:0]   ri_en, ri_rdy;            // iact router dst 0 -> noc_local
    wire [71:0]  ri_data;
    wire [2:0]   rw_en, rw_rdy;            // weight router dst 0 -> PE row
    wire [71:0]  rw_data;
    wire [3:0]   rp_bot_en, rp_bot_rdy;    // psum router dst 1 -> bottom PE
    wire [159:0] rp_bot_data;
    wire [3:0]   rp_top_en, rp_top_rdy;    // top PE -> psum router src 1
    wire [159:0] rp_top_data;

    genvar r, i, j;
    generate
        for (r = 0; r < 3; r = r + 1) begin : g_iact_rt
            wire [3:0]  s_en, s_rdy, d_en, d_rdy;
            wire [95:0] s_data, d_data;
            assign s_en   = {mesh_iact_in_enable[r*3 +: 3], g_iact_en[r]};
            assign s_data = {mesh_iact_in_data[r*72 +: 72], g_iact_data[r*24 +: 24]};
            assign {mesh_iact_in_ready[r*3 +: 3], g_iact_rdy[r]} = s_rdy;
            assign d_rdy  = {mesh_iact_out_ready[r*3 +: 3], ri_rdy[r]};
            assign {mesh_iact_out_enable[r*3 +: 3], ri_en[r]} = d_en;
            assign mesh_iact_out_data[r*72 +: 72] = d_data[95:24];
            assign ri_data[r*24 +: 24] = d_data[23:0];
            noc_mesh_iact u_rt (.mode(cfg_iact_mode[r*2 +: 2]),
                .src_enable(s_en), .src_ready(s_rdy), .src_data(s_data),
                .dst_enable(d_en), .dst_ready(d_rdy), .dst_data(d_data));
        end

        for (r = 0; r < 3; r = r + 1) begin : g_wght_rt
            wire [1:0]  s_rdy, d_en;
            wire [47:0] d_data;
            assign {mesh_weight_in_ready[r], g_wght_rdy[r]} = s_rdy;
            assign {mesh_weight_out_enable[r], rw_en[r]} = d_en;
            assign mesh_weight_out_data[r*24 +: 24] = d_data[47:24];
            assign rw_data[r*24 +: 24] = d_data[23:0];
            noc_mesh_weight u_rt (.mode(cfg_weight_mode[r]),
                .src_enable({mesh_weight_in_enable[r], g_wght_en[r]}), .src_ready(s_rdy),
                .src_data({mesh_weight_in_data[r*24 +: 24], g_wght_data[r*24 +: 24]}),
                .dst_enable(d_en), .dst_ready({mesh_weight_out_ready[r], rw_rdy[r]}), .dst_data(d_data));
        end

        // psum ports: 0 GLB, 1 PE column (src top PE, dst bottom PE), 2 vertical
        for (r = 0; r < 4; r = r + 1) begin : g_psum_rt
            wire [2:0]   s_rdy, d_en;
            wire [119:0] d_data;
            assign {mesh_psum_in_ready[r], rp_top_rdy[r], g_pout_rdy[r]} = s_rdy;
            assign {mesh_psum_out_enable[r], rp_bot_en[r], g_pin_en[r]} = d_en;
            assign mesh_psum_out_data[r*PW +: PW] = d_data[80 +: PW];
            assign rp_bot_data[r*PW +: PW] = d_data[40 +: PW];
            assign g_pin_data[r*PW +: PW]  = d_data[0 +: PW];
            noc_mesh_psum u_rt (.mode(cfg_psum_mode[r*2 +: 2]),
                .src_enable({mesh_psum_in_enable[r], rp_top_en[r], g_pout_en[r]}), .src_ready(s_rdy),
                .src_data({mesh_psum_in_data[r*PW +: PW], rp_top_data[r*PW +: PW], g_pout_data[r*PW +: PW]}),
                .dst_enable(d_en), .dst_ready({mesh_psum_out_ready[r], rp_bot_rdy[r], g_pin_rdy[r]}),
                .dst_data(d_data));
        end
    endgenerate

    // --------------------------------------------------------- local networks
    wire [11:0]    pe_i_en, pe_i_rdy, pe_w_en, pe_w_rdy;
    wire [12*24-1:0] pe_i_data, pe_w_data;

    noc_local #(.N_SRC(3), .N_DST(12), .SEL_W(2)) u_local_iact (
        .clk(clk), .rst_n(rst_n), .cfg_listen(cfg_iact_listen),
        .src_enable(ri_en), .src_ready(ri_rdy), .src_data(ri_data),
        .dst_enable(pe_i_en), .dst_ready(pe_i_rdy), .dst_data(pe_i_data));

    generate
        for (r = 0; r < 3; r = r + 1) begin : g_local_wght
            noc_local #(.N_SRC(1), .N_DST(4), .SEL_W(1)) u_local (
                .clk(clk), .rst_n(rst_n), .cfg_listen(4'b0000),
                .src_enable(rw_en[r]), .src_ready(rw_rdy[r]), .src_data(rw_data[r*24 +: 24]),
                .dst_enable(pe_w_en[r*4 +: 4]), .dst_ready(pe_w_rdy[r*4 +: 4]),
                .dst_data(pe_w_data[r*96 +: 96]));
        end
    endgenerate

    // ------------------------------------------------------------------ PEs
    wire [11:0]      p_in_en, p_in_rdy, p_out_en, p_out_rdy;
    wire [12*PW-1:0] p_in_data, p_out_data;
    wire [11:0]      pe_wdone, pe_used;
    assign w_done = &(pe_wdone | ~pe_used);

    generate
        for (i = 0; i < 3; i = i + 1) begin : g_row
            for (j = 0; j < 4; j = j + 1) begin : g_col
                localparam p = i * 4 + j;
                pe_top u_pe (
                    .clk(clk), .rst_n(rst_n),
                    .iact_sparse_en(cfg_pe_iact_sparse[p]), .cfg_i_dense_col_words(cfg_pe_i_dcw[p*5 +: 5]),
                    .wght_sparse_en(cfg_pe_wght_sparse[p]), .cfg_w_dense_col_words(cfg_pe_w_dcw[p*7 +: 7]),
                    .cfg_c0u(cfg_pe_c0u[p*5 +: 5]), .cfg_c0s(cfg_pe_c0s[p*5 +: 5]),
                    .cfg_n_seg(cfg_pe_n_seg[p*4 +: 4]), .cfg_m0(cfg_pe_m0[p*6 +: 6]),
                    .cfg_mode(cfg_pe_mode[p*2 +: 2]), .iact_signed(cfg_pe_iact_signed[p]),
                    .iact_in_enable(pe_i_en[p]), .iact_in_ready(pe_i_rdy[p]), .iact_in_data(pe_i_data[p*24 +: 24]),
                    .wght_in_enable(pe_w_en[p]), .wght_in_ready(pe_w_rdy[p]), .wght_in_data(pe_w_data[p*24 +: 24]),
                    .win_enable(1'b1), .win_ready(), .win_done(),
                    .psum_in_enable(p_in_en[p]), .psum_in_ready(p_in_rdy[p]), .psum_in_data(p_in_data[p*PW +: PW]),
                    .psum_out_enable(p_out_en[p]), .psum_out_ready(p_out_rdy[p]),
                    .psum_out_data(p_out_data[p*PW +: PW]), .psum_out_last(),
                    .wght_done(pe_wdone[p]));

                wire [1:0] len = cfg_chain_len[j*2 +: 2];
                assign pe_used[p] = len > i;
                // psum in: bottom PE from the router, the others from the PE below
                // while they are inside the chain
                if (i == 0) begin : g_bot
                    assign p_in_en[p] = rp_bot_en[j];
                    assign p_in_data[p*PW +: PW] = rp_bot_data[j*PW +: PW];
                    assign rp_bot_rdy[j] = p_in_rdy[p];
                end else begin : g_mid
                    assign p_in_en[p] = len > i && p_out_en[p-4];
                    assign p_in_data[p*PW +: PW] = p_out_data[(p-4)*PW +: PW];
                end
                // psum out: the top of the chain goes to the router, the others up
                if (i < 2) begin : g_up
                    assign p_out_rdy[p] = len == i + 1 ? rp_top_rdy[j] : len > i + 1 ? p_in_rdy[p+4] : 1'b0;
                end else begin : g_top
                    assign p_out_rdy[p] = len == 3 ? rp_top_rdy[j] : 1'b0;
                end
            end
        end
        for (j = 0; j < 4; j = j + 1) begin : g_chain
            wire [1:0] len = cfg_chain_len[j*2 +: 2];
            wire [3:0] top = (len == 1) ? j : (len == 2) ? 4 + j : 8 + j;
            assign rp_top_en[j] = p_out_en[top];
            assign rp_top_data[j*PW +: PW] = p_out_data[top*PW +: PW];
        end
    endgenerate

endmodule

`default_nettype wire
