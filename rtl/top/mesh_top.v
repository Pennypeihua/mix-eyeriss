`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// mesh_top : ROWS × COLS clusters on the hierarchical mesh (Eyeriss v2 §III,
// Fig. 8, Fig. 10, 12, 13; Table II: 8 × 2). Cluster k = r*COLS + c, r = 0 is
// the north row.
//
// Mesh links between neighbours (each router plane is its own mesh):
//   iact   plane p (= GLB bank p) : N <-> S of the cluster above / below,
//                                   H <-> H of the other column (COLS = 2)
//   weight plane p                : H <-> H only (§III-C-2: no vertical links)
//   psum   plane p (= PE column p): S out -> N in of the cluster below only
// Boundary (U5, decided 2026-11-14): a dst port with no neighbour has ready
// tied to 1, so data sent there leaves; a src port with no neighbour gets no
// data. golden/mesh.py rejects configs that would rely on either.
//
// Every non-mesh port of cluster_top is brought out per cluster, cluster k at
// [k*w +: w]. The TB is the controller (B32), or rtl/top/eyeriss_top.v (Step 6).
// weight_req / w_done: weight request and status per cluster (B45). LEN_HDR:
// iact banks take a length beat (B44), WGT_REQ: the GLB weight wires open only
// on weight_req (B45);
// both 0 for the Step 5 TB.
//
// Reference: golden/mesh.py
// -----------------------------------------------------------------------------

module mesh_top #(
    parameter ROWS      = 2,
    parameter COLS      = 1,
    parameter RAM_STYLE = "block",
    parameter CFG_W     = 36,
    parameter PASS_W    = 4,
    parameter LEN_HDR   = 0,
    parameter WGT_REQ   = 0,
    parameter NC        = ROWS * COLS
) (
    input  wire                     clk,
    input  wire                     rst_n,

    // GLB config, per cluster
    input  wire [NC*3-1:0]          cfg_iact_bypass,
    input  wire [NC*3*CFG_W-1:0]    cfg_iact_wr,
    input  wire [NC*3-1:0]          cfg_iact_wr_start,
    input  wire [NC*3*CFG_W-1:0]    cfg_iact_rd,
    input  wire [NC*3-1:0]          cfg_iact_rd_start,
    output wire [NC*3-1:0]          iact_wr_busy,
    output wire [NC*3-1:0]          iact_rd_busy,
    input  wire [NC*4-1:0]          cfg_psum_bypass,
    input  wire [NC*4*CFG_W-1:0]    cfg_psum_wr,
    input  wire [NC*4-1:0]          cfg_psum_wr_start,
    input  wire [NC*4*CFG_W-1:0]    cfg_psum_rd,
    input  wire [NC*4-1:0]          cfg_psum_rd_start,
    input  wire [NC*4*PASS_W-1:0]   cfg_psum_passes,
    input  wire [NC*4-1:0]          cfg_psum_bias_en,
    output wire [NC*4-1:0]          psum_wr_busy,
    output wire [NC*4-1:0]          psum_rd_busy,

    // off-chip, per cluster
    input  wire [NC*3-1:0]          oc_iact_enable,
    output wire [NC*3-1:0]          oc_iact_ready,
    input  wire [NC*72-1:0]         oc_iact_data,
    input  wire [NC*3-1:0]          oc_weight_enable,
    output wire [NC*3-1:0]          oc_weight_ready,
    input  wire [NC*72-1:0]         oc_weight_data,
    input  wire [NC*4-1:0]          oc_bias_enable,
    output wire [NC*4-1:0]          oc_bias_ready,
    input  wire [NC*160-1:0]        oc_bias_data,
    output wire [NC*4-1:0]          oc_psum_enable,
    input  wire [NC*4-1:0]          oc_psum_ready,
    output wire [NC*160-1:0]        oc_psum_data,

    // router modes, local networks, PEs: per cluster (see cluster_top.v)
    input  wire [NC*6-1:0]          cfg_iact_mode,
    input  wire [NC*3-1:0]          cfg_weight_mode,
    input  wire [NC*8-1:0]          cfg_psum_mode,
    input  wire [NC*24-1:0]         cfg_iact_listen,
    input  wire [NC*8-1:0]          cfg_chain_len,
    input  wire [NC*12-1:0]         cfg_pe_iact_sparse,
    input  wire [NC*60-1:0]         cfg_pe_i_dcw,
    input  wire [NC*12-1:0]         cfg_pe_wght_sparse,
    input  wire [NC*84-1:0]         cfg_pe_w_dcw,
    input  wire [NC*60-1:0]         cfg_pe_c0u,
    input  wire [NC*60-1:0]         cfg_pe_c0s,
    input  wire [NC*48-1:0]         cfg_pe_n_seg,
    input  wire [NC*72-1:0]         cfg_pe_m0,
    input  wire [NC*24-1:0]         cfg_pe_mode,
    input  wire [NC*12-1:0]         cfg_pe_iact_signed,
    input  wire [NC-1:0]            weight_req,
    output wire [NC-1:0]            w_done
);

    // mesh ports of every cluster: iact port index p*3 + {0 N, 1 S, 2 H}
    wire [NC*9-1:0]    mi_in_en, mi_in_rdy, mi_out_en, mi_out_rdy;
    wire [NC*9*24-1:0] mi_in_d, mi_out_d;
    wire [NC*3-1:0]    mw_in_en, mw_in_rdy, mw_out_en, mw_out_rdy;
    wire [NC*72-1:0]   mw_in_d, mw_out_d;
    wire [NC*4-1:0]    mp_in_en, mp_in_rdy, mp_out_en, mp_out_rdy;
    wire [NC*160-1:0]  mp_in_d, mp_out_d;

    genvar r, c, p;
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : g_r
            for (c = 0; c < COLS; c = c + 1) begin : g_c
                localparam k  = r * COLS + c;
                localparam up = (r - 1) * COLS + c, dn = (r + 1) * COLS + c, ot = r * COLS + (COLS - 1 - c);

                cluster_top #(.RAM_STYLE(RAM_STYLE), .CFG_W(CFG_W), .PASS_W(PASS_W), .LEN_HDR(LEN_HDR),
                              .WGT_REQ(WGT_REQ)) u_cl (
                    .clk(clk), .rst_n(rst_n),
                    .cfg_iact_bypass(cfg_iact_bypass[k*3 +: 3]), .cfg_iact_wr(cfg_iact_wr[k*3*CFG_W +: 3*CFG_W]),
                    .cfg_iact_wr_start(cfg_iact_wr_start[k*3 +: 3]), .cfg_iact_rd(cfg_iact_rd[k*3*CFG_W +: 3*CFG_W]),
                    .cfg_iact_rd_start(cfg_iact_rd_start[k*3 +: 3]),
                    .iact_wr_busy(iact_wr_busy[k*3 +: 3]), .iact_rd_busy(iact_rd_busy[k*3 +: 3]),
                    .cfg_psum_bypass(cfg_psum_bypass[k*4 +: 4]), .cfg_psum_wr(cfg_psum_wr[k*4*CFG_W +: 4*CFG_W]),
                    .cfg_psum_wr_start(cfg_psum_wr_start[k*4 +: 4]), .cfg_psum_rd(cfg_psum_rd[k*4*CFG_W +: 4*CFG_W]),
                    .cfg_psum_rd_start(cfg_psum_rd_start[k*4 +: 4]),
                    .cfg_psum_passes(cfg_psum_passes[k*4*PASS_W +: 4*PASS_W]), .cfg_psum_bias_en(cfg_psum_bias_en[k*4 +: 4]),
                    .psum_wr_busy(psum_wr_busy[k*4 +: 4]), .psum_rd_busy(psum_rd_busy[k*4 +: 4]),
                    .oc_iact_enable(oc_iact_enable[k*3 +: 3]), .oc_iact_ready(oc_iact_ready[k*3 +: 3]),
                    .oc_iact_data(oc_iact_data[k*72 +: 72]),
                    .oc_weight_enable(oc_weight_enable[k*3 +: 3]), .oc_weight_ready(oc_weight_ready[k*3 +: 3]),
                    .oc_weight_data(oc_weight_data[k*72 +: 72]),
                    .oc_bias_enable(oc_bias_enable[k*4 +: 4]), .oc_bias_ready(oc_bias_ready[k*4 +: 4]),
                    .oc_bias_data(oc_bias_data[k*160 +: 160]),
                    .oc_psum_enable(oc_psum_enable[k*4 +: 4]), .oc_psum_ready(oc_psum_ready[k*4 +: 4]),
                    .oc_psum_data(oc_psum_data[k*160 +: 160]),
                    .cfg_iact_mode(cfg_iact_mode[k*6 +: 6]), .cfg_weight_mode(cfg_weight_mode[k*3 +: 3]),
                    .cfg_psum_mode(cfg_psum_mode[k*8 +: 8]),
                    .mesh_iact_in_enable(mi_in_en[k*9 +: 9]), .mesh_iact_in_ready(mi_in_rdy[k*9 +: 9]),
                    .mesh_iact_in_data(mi_in_d[k*216 +: 216]),
                    .mesh_iact_out_enable(mi_out_en[k*9 +: 9]), .mesh_iact_out_ready(mi_out_rdy[k*9 +: 9]),
                    .mesh_iact_out_data(mi_out_d[k*216 +: 216]),
                    .mesh_weight_in_enable(mw_in_en[k*3 +: 3]), .mesh_weight_in_ready(mw_in_rdy[k*3 +: 3]),
                    .mesh_weight_in_data(mw_in_d[k*72 +: 72]),
                    .mesh_weight_out_enable(mw_out_en[k*3 +: 3]), .mesh_weight_out_ready(mw_out_rdy[k*3 +: 3]),
                    .mesh_weight_out_data(mw_out_d[k*72 +: 72]),
                    .mesh_psum_in_enable(mp_in_en[k*4 +: 4]), .mesh_psum_in_ready(mp_in_rdy[k*4 +: 4]),
                    .mesh_psum_in_data(mp_in_d[k*160 +: 160]),
                    .mesh_psum_out_enable(mp_out_en[k*4 +: 4]), .mesh_psum_out_ready(mp_out_rdy[k*4 +: 4]),
                    .mesh_psum_out_data(mp_out_d[k*160 +: 160]),
                    .cfg_iact_listen(cfg_iact_listen[k*24 +: 24]), .cfg_chain_len(cfg_chain_len[k*8 +: 8]),
                    .cfg_pe_iact_sparse(cfg_pe_iact_sparse[k*12 +: 12]), .cfg_pe_i_dcw(cfg_pe_i_dcw[k*60 +: 60]),
                    .cfg_pe_wght_sparse(cfg_pe_wght_sparse[k*12 +: 12]), .cfg_pe_w_dcw(cfg_pe_w_dcw[k*84 +: 84]),
                    .cfg_pe_c0u(cfg_pe_c0u[k*60 +: 60]), .cfg_pe_c0s(cfg_pe_c0s[k*60 +: 60]),
                    .cfg_pe_n_seg(cfg_pe_n_seg[k*48 +: 48]), .cfg_pe_m0(cfg_pe_m0[k*72 +: 72]),
                    .cfg_pe_mode(cfg_pe_mode[k*24 +: 24]), .cfg_pe_iact_signed(cfg_pe_iact_signed[k*12 +: 12]),
                    .weight_req(weight_req[k]), .w_done(w_done[k]));

                for (p = 0; p < 3; p = p + 1) begin : g_iact
                    localparam iN = k*9 + p*3, iS = k*9 + p*3 + 1, iH = k*9 + p*3 + 2;
                    // N: from / to the S port of the cluster above
                    if (r > 0) begin : g_n
                        assign mi_in_en[iN] = mi_out_en[up*9 + p*3 + 1];
                        assign mi_in_d[iN*24 +: 24] = mi_out_d[(up*9 + p*3 + 1)*24 +: 24];
                        assign mi_out_rdy[iN] = mi_in_rdy[up*9 + p*3 + 1];
                    end else begin : g_n_edge
                        assign mi_in_en[iN] = 1'b0;
                        assign mi_in_d[iN*24 +: 24] = 24'd0;
                        assign mi_out_rdy[iN] = 1'b1;
                    end
                    // S: from / to the N port of the cluster below
                    if (r < ROWS - 1) begin : g_s
                        assign mi_in_en[iS] = mi_out_en[dn*9 + p*3];
                        assign mi_in_d[iS*24 +: 24] = mi_out_d[(dn*9 + p*3)*24 +: 24];
                        assign mi_out_rdy[iS] = mi_in_rdy[dn*9 + p*3];
                    end else begin : g_s_edge
                        assign mi_in_en[iS] = 1'b0;
                        assign mi_in_d[iS*24 +: 24] = 24'd0;
                        assign mi_out_rdy[iS] = 1'b1;
                    end
                    // H: from / to the H port of the other column
                    if (COLS == 2) begin : g_h
                        assign mi_in_en[iH] = mi_out_en[ot*9 + p*3 + 2];
                        assign mi_in_d[iH*24 +: 24] = mi_out_d[(ot*9 + p*3 + 2)*24 +: 24];
                        assign mi_out_rdy[iH] = mi_in_rdy[ot*9 + p*3 + 2];
                    end else begin : g_h_edge
                        assign mi_in_en[iH] = 1'b0;
                        assign mi_in_d[iH*24 +: 24] = 24'd0;
                        assign mi_out_rdy[iH] = 1'b1;
                    end
                end

                for (p = 0; p < 3; p = p + 1) begin : g_wght
                    if (COLS == 2) begin : g_h
                        assign mw_in_en[k*3 + p] = mw_out_en[ot*3 + p];
                        assign mw_in_d[(k*3 + p)*24 +: 24] = mw_out_d[(ot*3 + p)*24 +: 24];
                        assign mw_out_rdy[k*3 + p] = mw_in_rdy[ot*3 + p];
                    end else begin : g_h_edge
                        assign mw_in_en[k*3 + p] = 1'b0;
                        assign mw_in_d[(k*3 + p)*24 +: 24] = 24'd0;
                        assign mw_out_rdy[k*3 + p] = 1'b1;
                    end
                end

                for (p = 0; p < 4; p = p + 1) begin : g_psum
                    // N in: from the S out of the cluster above
                    if (r > 0) begin : g_n
                        assign mp_in_en[k*4 + p] = mp_out_en[up*4 + p];
                        assign mp_in_d[(k*4 + p)*40 +: 40] = mp_out_d[(up*4 + p)*40 +: 40];
                    end else begin : g_n_edge
                        assign mp_in_en[k*4 + p] = 1'b0;
                        assign mp_in_d[(k*4 + p)*40 +: 40] = 40'd0;
                    end
                    // S out: to the N in of the cluster below
                    if (r < ROWS - 1) begin : g_s
                        assign mp_out_rdy[k*4 + p] = mp_in_rdy[dn*4 + p];
                    end else begin : g_s_edge
                        assign mp_out_rdy[k*4 + p] = 1'b1;
                    end
                end
            end
        end
    endgenerate

endmodule

`default_nettype wire
