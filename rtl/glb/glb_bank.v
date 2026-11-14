`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// glb_bank : one GLB bank and the router port it pairs with (Eyeriss v2 §II,
// §III-C): one memory, a write and a read address generator, static bypass.
//
//   in_*  stream into the bank     iact: from off-chip     psum: from the router
//   rt_*  stream to the router
//   oc_*  stream to off-chip       psum only
//
// cfg_bypass (static, set while the bank is idle), BYPASS_TO_RT selects the kind:
//   iact (1): in -> rt combinationally, both runs ignored, the bank does nothing
//   psum (0): in -> oc combinationally (40b as is, no 20b -> 8b conversion yet),
//             the write run is ignored, the read run still works
//
// Words are held, not dropped: in_ready = 0 while no write run is active.
// rt_* keeps data and enable stable while rt_ready = 0.
//
// Pass counter (psum, cfg_passes = P >= 1; B22 / B25 / U13, 2026-11-14). One
// output tile = P write runs: run 0 writes the bias (bi_* from off-chip, or
// zeros when cfg_bias_en = 0), runs 1..P-1 write router psums. After run P-1
// the tile is done: router words go to oc_* (the last pass) and the next write
// start begins a new tile with a bias run. cfg_bypass is ignored for psum
// while P >= 1; P = 0 keeps the static bypass above. bi_ready = 1 only during a
// bias run with cfg_bias_en = 1. The controller starts the next tile only after
// the last pass has drained.
// Simulation only: sim_stale flags a read of an address that write run r of
// this tile has not written yet, r = the read run's index in the tile.
//
// Reference: golden/glb.py
// -----------------------------------------------------------------------------

module glb_bank #(
    parameter DEPTH        = 512,
    parameter WIDTH        = 24,
    parameter BYPASS_TO_RT = 1,
    parameter ADDR_W       = 9,
    parameter LEN_W        = 10,
    parameter STRIDE_W     = 9,
    parameter REPEAT_W     = 8,
    parameter RAM_STYLE    = "block",
    parameter PASS_W       = 4,          // provisional, like the agen widths (B24)
    parameter CFG_W        = ADDR_W + LEN_W + STRIDE_W + REPEAT_W
) (
    input  wire             clk,
    input  wire             rst_n,

    input  wire             cfg_bypass,
    input  wire [PASS_W-1:0] cfg_passes,     // psum: passes per tile, 0 = counter off
    input  wire             cfg_bias_en,     // psum: bias run takes bi_*, else writes 0
    input  wire [CFG_W-1:0] cfg_wr,          // {repeat, stride, len, base}
    input  wire             cfg_wr_start,
    input  wire [CFG_W-1:0] cfg_rd,
    input  wire             cfg_rd_start,
    output wire             wr_busy,
    output wire             rd_busy,

    input  wire             in_enable,
    output wire             in_ready,
    input  wire [WIDTH-1:0] in_data,

    output wire             rt_enable,
    input  wire             rt_ready,
    output wire [WIDTH-1:0] rt_data,

    output wire             oc_enable,
    input  wire             oc_ready,
    output wire [WIDTH-1:0] oc_data,

    input  wire             bi_enable,       // psum: bias from off-chip
    output wire             bi_ready,
    input  wire [WIDTH-1:0] bi_data
);

    wire              wr_active, rd_active;
    wire [ADDR_W-1:0] waddr, raddr;
    wire [WIDTH-1:0]  rdata;
    reg               rd_valid;

    // pass counter
    wire              counter = BYPASS_TO_RT == 0 && cfg_passes != 0;
    reg               tile_done;             // all P write runs of the tile are done
    reg  [PASS_W-1:0] run_k;                 // index of the current / next write run
    reg               run_bias;              // the active write run is the bias run
    reg               wr_active_d;

    wire bypass_rt = cfg_bypass && BYPASS_TO_RT != 0;
    wire wr_block  = !counter && cfg_bypass;

    wire src_bias = counter && run_bias;
    wire w_valid  = src_bias ? (cfg_bias_en ? bi_enable : 1'b1) : in_enable;
    wire we = w_valid && wr_active && !wr_block;
    wire re = rd_active && (!rd_valid || rt_ready);
    wire [WIDTH-1:0] wdata = !src_bias ? in_data : cfg_bias_en ? bi_data : {WIDTH{1'b0}};

    wire [LEN_W-1:0]    wr_len = cfg_wr[ADDR_W +: LEN_W];
    wire [REPEAT_W-1:0] wr_rep = cfg_wr[ADDR_W+LEN_W+STRIDE_W +: REPEAT_W];
    wire wr_go = cfg_wr_start && !wr_block && !wr_active && wr_len != 0 && wr_rep != 0;
    // tile done = the last pass: router -> off-chip, until the next tile's bias run starts
    wire bypass_oc = counter ? tile_done && !wr_active && !wr_go : cfg_bypass && BYPASS_TO_RT == 0;

    glb_agen #(.ADDR_W(ADDR_W), .LEN_W(LEN_W), .STRIDE_W(STRIDE_W), .REPEAT_W(REPEAT_W)) u_wr_agen (
        .clk(clk), .rst_n(rst_n), .start(cfg_wr_start && !wr_block),
        .cfg_base(cfg_wr[ADDR_W-1:0]), .cfg_len(cfg_wr[ADDR_W +: LEN_W]),
        .cfg_stride(cfg_wr[ADDR_W+LEN_W +: STRIDE_W]),
        .cfg_repeat(cfg_wr[ADDR_W+LEN_W+STRIDE_W +: REPEAT_W]),
        .advance(we), .active(wr_active), .addr(waddr));

    glb_agen #(.ADDR_W(ADDR_W), .LEN_W(LEN_W), .STRIDE_W(STRIDE_W), .REPEAT_W(REPEAT_W)) u_rd_agen (
        .clk(clk), .rst_n(rst_n), .start(cfg_rd_start && !bypass_rt),
        .cfg_base(cfg_rd[ADDR_W-1:0]), .cfg_len(cfg_rd[ADDR_W +: LEN_W]),
        .cfg_stride(cfg_rd[ADDR_W+LEN_W +: STRIDE_W]),
        .cfg_repeat(cfg_rd[ADDR_W+LEN_W+STRIDE_W +: REPEAT_W]),
        .advance(re), .active(rd_active), .addr(raddr));

    glb_mem #(.DEPTH(DEPTH), .WIDTH(WIDTH), .ADDR_W(ADDR_W), .RAM_STYLE(RAM_STYLE)) u_mem (
        .clk(clk), .re(re), .raddr(raddr), .rdata(rdata),
        .we(we), .waddr(waddr), .wdata(wdata));

    always @(posedge clk) begin
        if (!rst_n)        rd_valid <= 1'b0;
        else if (re)       rd_valid <= 1'b1;
        else if (rt_ready) rd_valid <= 1'b0;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            tile_done   <= 1'b1;
            run_k       <= 0;
            run_bias    <= 1'b0;
            wr_active_d <= 1'b0;
        end else begin
            wr_active_d <= wr_active;
            if (counter && wr_go) begin
                run_bias <= tile_done;
                if (tile_done) begin
                    tile_done <= 1'b0;
                    run_k     <= 0;
                end
            end
            if (counter && wr_active_d && !wr_active) begin     // a write run ended
                run_k <= run_k + 1'b1;
                if (run_k + 1'b1 == cfg_passes) tile_done <= 1'b1;
            end
        end
    end

    assign wr_busy = wr_active;
    assign rd_busy = rd_active || rd_valid;

    assign in_ready  = bypass_rt ? rt_ready : bypass_oc ? oc_ready : wr_active && !src_bias;
    assign bi_ready  = wr_active && src_bias && cfg_bias_en;
    assign rt_enable = bypass_rt ? in_enable : rd_valid;
    assign rt_data   = bypass_rt ? in_data : rdata;
    assign oc_enable = bypass_oc && in_enable;
    assign oc_data   = in_data;

`ifndef SYNTHESIS
    // read run r of a tile must read what write run r of the tile wrote
    integer sim_tile [0:DEPTH-1];
    integer sim_run  [0:DEPTH-1];
    integer sim_tile_no = 0, sim_rd_runs = 0, sim_rd_run = 0;
    wire    rd_go = cfg_rd_start && !bypass_rt && !rd_active &&
                    cfg_rd[ADDR_W +: LEN_W] != 0 && cfg_rd[ADDR_W+LEN_W+STRIDE_W +: REPEAT_W] != 0;
    wire    sim_stale = counter && re &&
                        (sim_tile[raddr] != sim_tile_no || sim_run[raddr] != sim_rd_run);
    initial for (int a = 0; a < DEPTH; a = a + 1) sim_tile[a] = -1;
    always @(posedge clk) begin
        if (counter && wr_go && tile_done) begin
            sim_tile_no = sim_tile_no + 1;
            sim_rd_runs = 0;
        end
        if (counter && rd_go) begin
            sim_rd_run  = sim_rd_runs;
            sim_rd_runs = sim_rd_runs + 1;
        end
        if (we) begin
            sim_tile[waddr] <= sim_tile_no;
            sim_run[waddr]  <= run_k;
        end
    end
`endif

endmodule

`default_nettype wire
