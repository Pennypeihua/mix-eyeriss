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
    parameter CFG_W        = ADDR_W + LEN_W + STRIDE_W + REPEAT_W
) (
    input  wire             clk,
    input  wire             rst_n,

    input  wire             cfg_bypass,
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
    output wire [WIDTH-1:0] oc_data
);

    wire bypass_rt = cfg_bypass && BYPASS_TO_RT != 0;
    wire bypass_oc = cfg_bypass && BYPASS_TO_RT == 0;

    wire              wr_active, rd_active;
    wire [ADDR_W-1:0] waddr, raddr;
    wire [WIDTH-1:0]  rdata;
    reg               rd_valid;

    wire we = in_enable && wr_active && !cfg_bypass;
    wire re = rd_active && (!rd_valid || rt_ready);

    glb_agen #(.ADDR_W(ADDR_W), .LEN_W(LEN_W), .STRIDE_W(STRIDE_W), .REPEAT_W(REPEAT_W)) u_wr_agen (
        .clk(clk), .rst_n(rst_n), .start(cfg_wr_start && !cfg_bypass),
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
        .we(we), .waddr(waddr), .wdata(in_data));

    always @(posedge clk) begin
        if (!rst_n)        rd_valid <= 1'b0;
        else if (re)       rd_valid <= 1'b1;
        else if (rt_ready) rd_valid <= 1'b0;
    end

    assign wr_busy = wr_active;
    assign rd_busy = rd_active || rd_valid;

    assign in_ready  = bypass_rt ? rt_ready : bypass_oc ? oc_ready : wr_active;
    assign rt_enable = bypass_rt ? in_enable : rd_valid;
    assign rt_data   = bypass_rt ? in_data : rdata;
    assign oc_enable = bypass_oc && in_enable;
    assign oc_data   = in_data;

endmodule

`default_nettype wire
