`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// glb_cluster : one GLB cluster, Eyeriss v2 Table II, 12 KB:
//   iact 3 × 1.5 kB   = 512 × 24b : off-chip -> bank -> iact router, or bypass
//   psum 4 × 1.875 kB = 384 × 40b : psum router -> bank -> psum router; bypass
//                                   sends router -> off-chip, 40b as is.
//                                   Pass counter (cfg_psum_passes >= 1): each
//                                   tile starts with a bias run, off-chip ->
//                                   bank (or zeros), see glb_bank.v
//   weight: not stored (§II). 3 wires from off-chip to the weight routers (§III-C-2).
//           WGT_REQ = 1 (Step 6 controller, B45): the wires only pass while
//           weight_req is high (the controller asks off-chip for one pass at a
//           time), like the iact / bias inputs that only take beats during a
//           write run (B19). WGT_REQ = 0: always open.
//           Simulation only: sim_wgt_overrun flags off-chip weight beats
//           offered while weight_req is low (the DMA sent more than asked).
//
// All buses are flat, bank i at [i*W +: W]. cfg_* are static ports for now (the
// 2134-bit layer command of §II is not published). See glb_bank.v.
// One cfg = {repeat, stride, len, base}.
//
// Reference: golden/glb.py
// -----------------------------------------------------------------------------

module glb_cluster #(
    parameter ADDR_W    = 9,
    parameter LEN_W     = 10,
    parameter STRIDE_W  = 9,
    parameter REPEAT_W  = 8,
    parameter RAM_STYLE = "block",
    parameter PASS_W    = 9,          // psum pass counter width, P <= 511 (B53)
    parameter LEN_HDR   = 0,          // iact banks: length beat in front of every write run (B44)
    parameter WGT_REQ   = 0,          // weight wires gated by weight_req (B45)
    parameter CFG_W     = ADDR_W + LEN_W + STRIDE_W + REPEAT_W
) (
    input  wire               clk,
    input  wire               rst_n,

    // iact banks
    input  wire [2:0]         cfg_iact_bypass,
    input  wire [3*CFG_W-1:0] cfg_iact_wr,
    input  wire [2:0]         cfg_iact_wr_start,
    input  wire [3*CFG_W-1:0] cfg_iact_rd,
    input  wire [2:0]         cfg_iact_rd_start,
    output wire [2:0]         iact_wr_busy,
    output wire [2:0]         iact_rd_busy,
    input  wire [2:0]         oc_iact_enable,
    output wire [2:0]         oc_iact_ready,
    input  wire [71:0]        oc_iact_data,
    output wire [2:0]         rt_iact_enable,
    input  wire [2:0]         rt_iact_ready,
    output wire [71:0]        rt_iact_data,

    // psum banks
    input  wire [3:0]         cfg_psum_bypass,
    input  wire [4*CFG_W-1:0] cfg_psum_wr,
    input  wire [3:0]         cfg_psum_wr_start,
    input  wire [4*CFG_W-1:0] cfg_psum_rd,
    input  wire [3:0]         cfg_psum_rd_start,
    output wire [3:0]         psum_wr_busy,
    output wire [3:0]         psum_rd_busy,
    input  wire [3:0]         rt_psum_in_enable,
    output wire [3:0]         rt_psum_in_ready,
    input  wire [159:0]       rt_psum_in_data,
    output wire [3:0]         rt_psum_out_enable,
    input  wire [3:0]         rt_psum_out_ready,
    output wire [159:0]       rt_psum_out_data,
    output wire [3:0]         oc_psum_enable,
    input  wire [3:0]         oc_psum_ready,
    output wire [159:0]       oc_psum_data,
    input  wire [4*PASS_W-1:0] cfg_psum_passes,     // P per psum bank, PASS_W bits each
    input  wire [3:0]         cfg_psum_bias_en,
    input  wire [3:0]         oc_psum_in_enable,     // bias, off-chip -> psum bank
    output wire [3:0]         oc_psum_in_ready,
    input  wire [159:0]       oc_psum_in_data,

    // weight pass-through
    input  wire               weight_req,     // WGT_REQ: weight wires open
    input  wire [2:0]         oc_weight_enable,
    output wire [2:0]         oc_weight_ready,
    input  wire [71:0]        oc_weight_data,
    output wire [2:0]         rt_weight_enable,
    input  wire [2:0]         rt_weight_ready,
    output wire [71:0]        rt_weight_data
);

    genvar i;
    generate
        for (i = 0; i < 3; i = i + 1) begin : g_iact
            glb_bank #(.DEPTH(512), .WIDTH(24), .BYPASS_TO_RT(1), .ADDR_W(ADDR_W), .LEN_W(LEN_W),
                       .STRIDE_W(STRIDE_W), .REPEAT_W(REPEAT_W), .RAM_STYLE(RAM_STYLE),
                       .PASS_W(PASS_W), .LEN_HDR(LEN_HDR)) u_bank (
                .clk(clk), .rst_n(rst_n), .cfg_bypass(cfg_iact_bypass[i]),
                .cfg_wr(cfg_iact_wr[i*CFG_W +: CFG_W]), .cfg_wr_start(cfg_iact_wr_start[i]),
                .cfg_rd(cfg_iact_rd[i*CFG_W +: CFG_W]), .cfg_rd_start(cfg_iact_rd_start[i]),
                .wr_busy(iact_wr_busy[i]), .rd_busy(iact_rd_busy[i]),
                .in_enable(oc_iact_enable[i]), .in_ready(oc_iact_ready[i]),
                .in_data(oc_iact_data[i*24 +: 24]),
                .rt_enable(rt_iact_enable[i]), .rt_ready(rt_iact_ready[i]),
                .rt_data(rt_iact_data[i*24 +: 24]),
                .oc_enable(), .oc_ready(1'b0), .oc_data(),
                .cfg_passes({PASS_W{1'b0}}), .cfg_bias_en(1'b0),
                .bi_enable(1'b0), .bi_ready(), .bi_data(24'd0));
        end
        for (i = 0; i < 4; i = i + 1) begin : g_psum
            glb_bank #(.DEPTH(384), .WIDTH(40), .BYPASS_TO_RT(0), .ADDR_W(ADDR_W), .LEN_W(LEN_W),
                       .STRIDE_W(STRIDE_W), .REPEAT_W(REPEAT_W), .RAM_STYLE(RAM_STYLE),
                       .PASS_W(PASS_W)) u_bank (
                .clk(clk), .rst_n(rst_n), .cfg_bypass(cfg_psum_bypass[i]),
                .cfg_wr(cfg_psum_wr[i*CFG_W +: CFG_W]), .cfg_wr_start(cfg_psum_wr_start[i]),
                .cfg_rd(cfg_psum_rd[i*CFG_W +: CFG_W]), .cfg_rd_start(cfg_psum_rd_start[i]),
                .wr_busy(psum_wr_busy[i]), .rd_busy(psum_rd_busy[i]),
                .in_enable(rt_psum_in_enable[i]), .in_ready(rt_psum_in_ready[i]),
                .in_data(rt_psum_in_data[i*40 +: 40]),
                .rt_enable(rt_psum_out_enable[i]), .rt_ready(rt_psum_out_ready[i]),
                .rt_data(rt_psum_out_data[i*40 +: 40]),
                .oc_enable(oc_psum_enable[i]), .oc_ready(oc_psum_ready[i]),
                .oc_data(oc_psum_data[i*40 +: 40]),
                .cfg_passes(cfg_psum_passes[i*PASS_W +: PASS_W]), .cfg_bias_en(cfg_psum_bias_en[i]),
                .bi_enable(oc_psum_in_enable[i]), .bi_ready(oc_psum_in_ready[i]),
                .bi_data(oc_psum_in_data[i*40 +: 40]));
        end
    endgenerate

    wire w_open = WGT_REQ == 0 || weight_req;
    assign rt_weight_enable = oc_weight_enable & {3{w_open}};
    assign oc_weight_ready  = rt_weight_ready & {3{w_open}};
`ifndef SYNTHESIS
    wire sim_wgt_overrun = WGT_REQ != 0 && rst_n === 1'b1 && !w_open && |oc_weight_enable;
`endif
    assign rt_weight_data   = oc_weight_data;

endmodule

`default_nettype wire
