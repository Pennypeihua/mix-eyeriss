`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// controller : top-level controller of the mesh (Step 6, 2026-11-15).
//
// Command (docs/step6-command-fields.md, B42): one per layer, loaded by a scan
// chain (Eyeriss v1 JSSC 2017 §II-B) and static during the layer (Eyeriss v2
// §II). scan_en shifts scan_in into bit CMD_W-1 of the shift register cmd_sh
// and every bit down by one, so after CMD_W shifts the first bit in is bit 0.
// The command is shifted in while the controller is idle (after reset or after
// done, i.e. between two layers; Eyeriss v1 reloads its scan chain for every
// layer, JSSC 2017 §II-B). start copies cmd_sh into cmd, which drives every
// config (shift + update, B42): while shifting, the half-shifted bits never
// reach the datapath (a listen field reading 3 would select no router). cmd is
// reset to 0; cmd_sh has no reset.
// Simulation only: sim_cmd_error flags scan_en while a layer runs, and a start
// while cmd_sh still holds X (never fully shifted in).
//
//   bit 0..58   layer (G_W = 59):
//     [0] iact_sparse  [5:1] i_dcw  [6] wght_sparse  [13:7] w_dcw  [18:14] c0u
//     [23:19] c0s  [27:24] n_seg  [33:28] m0  [35:34] mode  [36] iact_signed
//     [40:37] P  [48:41] T  [57:49] W  [58] bias_en
//   cluster k at G_W + k*C_W (C_W = 37):
//     [23:0] listen (2b per PE)  [29:24] iact mode (2b per plane)
//     [32:30] weight mode (1b per plane)  [34:33] chain length  [36:35] role
//   role (B43, encoding provisional): 0 standalone, 1 chain start, 2 chain middle, 3 chain end
//     role        psum mode  bias run  reads psum  outputs per psum bank
//     standalone  00         yes       yes         W
//     start       10         yes       yes         0
//     middle      11         no        no          0
//     end         01         no        no          W
//
// Fixed run order (B42), every cluster at once:
//   for each of the T tiles (split along M, B46):
//     BIAS  psum write run 0 on the standalone / start clusters (bias or 0)
//     for each of the P passes:
//       WGT   weight_req high (B45): off-chip sends this pass's weights, the
//             GLB weight wires are open; until every cluster's used PEs hold a
//             new weight packet (pe_top wght_done)
//       IACT  iact write runs on every bank (the length beat from off-chip
//             sets the length, B44), wait until all are done
//       RUN   iact read runs on every bank, psum read runs on the clusters that
//             read psum, psum write runs too unless it is the last pass; wait
//             until the psum runs are done, or (last pass) until every psum
//             read is done and every output bank has sent W words off-chip
//   then done = 1 until the next start.
// Off-chip streams come from outside (Step 6 scope A); the controller only
// watches the output handshakes to count words.
//
// Reference: golden/command.py
// -----------------------------------------------------------------------------

module controller #(
    parameter NC     = 1,
    parameter CFG_W  = 36,
    parameter PASS_W = 4,
    parameter T_W    = 8,
    parameter W_W    = 9,
    parameter G_W    = 59,
    parameter C_W    = 37,
    parameter CMD_W  = G_W + NC * C_W
) (
    input  wire                     clk,
    input  wire                     rst_n,

    // scan chain
    input  wire                     scan_en,
    input  wire                     scan_in,
    output wire                     scan_out,

    input  wire                     start,
    output wire                     done,

    // mesh status
    input  wire [NC*3-1:0]          iact_wr_busy,
    input  wire [NC*4-1:0]          psum_wr_busy,
    input  wire [NC*4-1:0]          psum_rd_busy,
    input  wire [NC-1:0]            w_done,
    input  wire [NC*4-1:0]          oc_psum_fire,     // off-chip output handshakes

    // mesh control
    output wire [NC*3*CFG_W-1:0]    cfg_iact_wr,
    output wire [NC*3-1:0]          cfg_iact_wr_start,
    output wire [NC*3*CFG_W-1:0]    cfg_iact_rd,
    output wire [NC*3-1:0]          cfg_iact_rd_start,
    output wire [NC*4*CFG_W-1:0]    cfg_psum_wr,
    output wire [NC*4-1:0]          cfg_psum_wr_start,
    output wire [NC*4*CFG_W-1:0]    cfg_psum_rd,
    output wire [NC*4-1:0]          cfg_psum_rd_start,
    output wire [NC*4*PASS_W-1:0]   cfg_psum_passes,
    output wire [NC*4-1:0]          cfg_psum_bias_en,
    output wire [NC*6-1:0]          cfg_iact_mode,
    output wire [NC*3-1:0]          cfg_weight_mode,
    output wire [NC*8-1:0]          cfg_psum_mode,
    output wire [NC*24-1:0]         cfg_iact_listen,
    output wire [NC*8-1:0]          cfg_chain_len,
    output wire [NC*12-1:0]         cfg_pe_iact_sparse,
    output wire [NC*60-1:0]         cfg_pe_i_dcw,
    output wire [NC*12-1:0]         cfg_pe_wght_sparse,
    output wire [NC*84-1:0]         cfg_pe_w_dcw,
    output wire [NC*60-1:0]         cfg_pe_c0u,
    output wire [NC*60-1:0]         cfg_pe_c0s,
    output wire [NC*48-1:0]         cfg_pe_n_seg,
    output wire [NC*72-1:0]         cfg_pe_m0,
    output wire [NC*24-1:0]         cfg_pe_mode,
    output wire [NC*12-1:0]         cfg_pe_iact_signed,
    output wire                     weight_req
);

    // ---------------------------------------------------------- scan chain
    reg [CMD_W-1:0] cmd_sh, cmd;
    always @(posedge clk) if (scan_en) cmd_sh <= {scan_in, cmd_sh[CMD_W-1:1]};
    assign scan_out = cmd_sh[0];
    always @(posedge clk) begin
        if (!rst_n)                                    cmd <= {CMD_W{1'b0}};
        else if (start && (state == S_IDLE || state == S_DONE)) cmd <= cmd_sh;
    end

    wire              g_isp  = cmd[0];
    wire [4:0]        g_idcw = cmd[5:1];
    wire              g_wsp  = cmd[6];
    wire [6:0]        g_wdcw = cmd[13:7];
    wire [4:0]        g_c0u  = cmd[18:14];
    wire [4:0]        g_c0s  = cmd[23:19];
    wire [3:0]        g_nseg = cmd[27:24];
    wire [5:0]        g_m0   = cmd[33:28];
    wire [1:0]        g_mode = cmd[35:34];
    wire              g_sgn  = cmd[36];
    wire [PASS_W-1:0] g_P    = cmd[37 +: PASS_W];
    wire [T_W-1:0]    g_T    = cmd[41 +: T_W];
    wire [W_W-1:0]    g_W    = cmd[49 +: W_W];
    wire              g_bias = cmd[58];

    localparam R_ALONE = 2'd0, R_START = 2'd1, R_MID = 2'd2, R_END = 2'd3;

    // ---------------------------------------------------------- FSM
    localparam S_IDLE = 4'd0, S_BIAS = 4'd1, S_BIAS_W = 4'd2, S_WGT = 4'd3, S_WGT_W = 4'd4,
               S_IACT = 4'd5, S_IACT_W = 4'd6, S_RUN = 4'd7, S_RUN_W = 4'd8, S_DONE = 4'd9;
    reg [3:0]        state;
    reg [T_W-1:0]    tile;
    reg [PASS_W-1:0] pass;
    wire last = pass == g_P - 1'b1;

    wire [NC-1:0]   reads;                  // standalone / start: bias run, psum read runs
    wire [NC*4-1:0] outs_done;
    wire            all_out = &outs_done;

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            tile  <= 0;
            pass  <= 0;
        end else case (state)
            S_IDLE, S_DONE: if (start) begin
                tile  <= 0;
                state <= S_BIAS;
            end
            S_BIAS:   begin pass <= 0; state <= S_BIAS_W; end
            S_BIAS_W: if (psum_wr_busy == 0) state <= S_WGT;
            S_WGT:    state <= S_WGT_W;
            S_WGT_W:  if (&w_done) state <= S_IACT;
            S_IACT:   state <= S_IACT_W;
            S_IACT_W: if (iact_wr_busy == 0) state <= S_RUN;
            S_RUN:    state <= S_RUN_W;
            S_RUN_W:
                if (!last) begin
                    if (psum_wr_busy == 0 && psum_rd_busy == 0) begin
                        pass  <= pass + 1'b1;
                        state <= S_WGT;
                    end
                end else if (psum_rd_busy == 0 && all_out) begin
                    if (tile == g_T - 1'b1) state <= S_DONE;
                    else begin
                        tile  <= tile + 1'b1;
                        state <= S_BIAS;
                    end
                end
            default: state <= S_IDLE;
        endcase
    end
    assign done = state == S_DONE;
    assign weight_req = state == S_WGT_W;

    // output words per psum bank in this tile
    reg [W_W-1:0] out_cnt [0:NC*4-1];

    // ---------------------------------------------------------- per cluster
    localparam [CFG_W-1:0] IACT_CFG = {8'd1, 9'd0, 10'd0, 9'd0};     // {repeat, stride, len, base}
    wire [CFG_W-1:0] psum_cfg = {8'd1, 9'd0, 10'(g_W), 9'd0};

    genvar k, b, p;
    generate
        for (k = 0; k < NC; k = k + 1) begin : g_cl
            wire [C_W-1:0] c = cmd[G_W + k*C_W +: C_W];
            wire [1:0] role  = c[36:35];
            wire [1:0] pmode = role == R_ALONE ? 2'b00 : role == R_START ? 2'b10 :
                               role == R_MID   ? 2'b11 : 2'b01;
            wire       outs  = role == R_ALONE || role == R_END;
            assign reads[k] = role == R_ALONE || role == R_START;

            assign cfg_iact_listen[k*24 +: 24] = c[23:0];
            assign cfg_iact_mode[k*6 +: 6]     = c[29:24];
            assign cfg_weight_mode[k*3 +: 3]   = c[32:30];
            assign cfg_chain_len[k*8 +: 8]     = {4{c[34:33]}};
            assign cfg_psum_mode[k*8 +: 8]     = {4{pmode}};

            for (b = 0; b < 3; b = b + 1) begin : g_ib
                assign cfg_iact_wr[(k*3 + b)*CFG_W +: CFG_W] = IACT_CFG;
                assign cfg_iact_rd[(k*3 + b)*CFG_W +: CFG_W] = IACT_CFG;
                assign cfg_iact_wr_start[k*3 + b] = state == S_IACT;
                assign cfg_iact_rd_start[k*3 + b] = state == S_RUN;
            end
            for (b = 0; b < 4; b = b + 1) begin : g_pb
                localparam n = k*4 + b;
                assign cfg_psum_wr[n*CFG_W +: CFG_W] = psum_cfg;
                assign cfg_psum_rd[n*CFG_W +: CFG_W] = psum_cfg;
                assign cfg_psum_passes[n*PASS_W +: PASS_W] = g_P;
                assign cfg_psum_bias_en[n] = g_bias;
                assign cfg_psum_wr_start[n] = reads[k] && (state == S_BIAS || state == S_RUN && !last);
                assign cfg_psum_rd_start[n] = reads[k] && state == S_RUN;
                assign outs_done[n] = out_cnt[n] == (outs ? g_W : {W_W{1'b0}});
                always @(posedge clk) begin
                    if (!rst_n || state == S_BIAS) out_cnt[n] <= 0;
                    else if (oc_psum_fire[n])      out_cnt[n] <= out_cnt[n] + 1'b1;
                end
            end
            for (p = 0; p < 12; p = p + 1) begin : g_pe
                assign cfg_pe_iact_sparse[k*12 + p]     = g_isp;
                assign cfg_pe_i_dcw[(k*12 + p)*5 +: 5]  = g_idcw;
                assign cfg_pe_wght_sparse[k*12 + p]     = g_wsp;
                assign cfg_pe_w_dcw[(k*12 + p)*7 +: 7]  = g_wdcw;
                assign cfg_pe_c0u[(k*12 + p)*5 +: 5]    = g_c0u;
                assign cfg_pe_c0s[(k*12 + p)*5 +: 5]    = g_c0s;
                assign cfg_pe_n_seg[(k*12 + p)*4 +: 4]  = g_nseg;
                assign cfg_pe_m0[(k*12 + p)*6 +: 6]     = g_m0;
                assign cfg_pe_mode[(k*12 + p)*2 +: 2]   = g_mode;
                assign cfg_pe_iact_signed[k*12 + p]     = g_sgn;
            end
        end
    endgenerate

`ifndef SYNTHESIS
    // simulation only: scan while a layer runs / start with an unloaded command
    wire idle = state == S_IDLE || state == S_DONE;
    wire sim_cmd_error = rst_n === 1'b1 && (scan_en === 1'b1 && !idle || start === 1'b1 && idle && ^cmd_sh === 1'bx);

    // simulation only: an output bank sends more than its count in a tile
    reg sim_extra_out;
    integer n;
    always @(*) begin
        sim_extra_out = 1'b0;
        for (n = 0; n < NC*4; n = n + 1)
            if (oc_psum_fire[n] && outs_done[n]) sim_extra_out = 1'b1;
    end
`endif

endmodule

`default_nettype wire
