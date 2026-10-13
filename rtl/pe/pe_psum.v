`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_psum : Eyeriss v2 PE pipeline stages 6-7 + psum output phase
//
//   stage 6 : MAC beat accepted -> read psum[row] for each ungated lane,
//             multiply iact * weight
//   stage 7 : psum SPad data (1-cycle read) + product -> write back
//   output  : after the window, stream the M0 psums out two per transfer,
//             each = local psum + the psum coming from the PE below
//
// Eyeriss v2: §II (20b psum, iact signed/unsigned, weight signed), §IV-A /
// Fig. 17 (last two stages), §IV-B (gated lane, 2 psum ports), §III-C-3 (psums
// accumulate vertically across PEs). When the incoming psum is added is not
// in the paper; here it is added on the way out (as OpenEye's PE.v does), so
// every PE of a column can compute its window at the same time.
//
// Hazard: a beat reads psum[r] one cycle before the previous beat's write of
// psum[r] lands (read-first SPad) -> the previous cycle's writes are
// forwarded, same lane and cross lane.
// New window: win_clear resets a valid bit per row; a row not yet written in
// this window reads as 0, so the SPad itself is never cleared.
//
// MULTIPLIER = PLACEHOLDER (x * w) until mac_top / mult_16x16_dnc is ready.
//
// Reference: golden/pe_psum.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_psum (
    input  wire                         clk,
    input  wire                         rst_n,

    input  wire [5:0]                   cfg_m0,        // 1 .. 32
    input  wire                         iact_signed,   // weight is always signed

    input  wire                         win_clear,     // pulse: new window

    // MAC beats from stage 5 (always accepted)
    input  wire                         in_valid,
    input  wire [`DATA_W-1:0]           in_iact,
    input  wire [`SIMD*`ROW_W-1:0]      in_row,
    input  wire [`SIMD*`DATA_W-1:0]     in_wght,
    input  wire [`SIMD-1:0]             in_gated,
    output wire                         busy,          // beats still in stage 6/7

    // psum SPad (2R2W)
    output wire                         ps_re0,
    output wire [4:0]                   ps_raddr0,
    input  wire [`PSUM_W-1:0]           ps_rdata0,
    output wire                         ps_re1,
    output wire [4:0]                   ps_raddr1,
    input  wire [`PSUM_W-1:0]           ps_rdata1,
    output wire                         ps_we0,
    output wire [4:0]                   ps_waddr0,
    output wire [`PSUM_W-1:0]           ps_wdata0,
    output wire                         ps_we1,
    output wire [4:0]                   ps_waddr1,
    output wire [`PSUM_W-1:0]           ps_wdata1,

    // output phase
    input  wire                         out_start,     // pulse, only when !busy
    output reg                          out_done,      // pulse after the last transfer
    input  wire                         psum_in_enable,
    output wire                         psum_in_ready,
    input  wire [`SIMD*`PSUM_W-1:0]     psum_in_data,
    output wire                         psum_out_enable,
    input  wire                         psum_out_ready,
    output wire [`SIMD*`PSUM_W-1:0]     psum_out_data,
    output wire                         psum_out_last
);

    localparam L = `SIMD, PW = `PSUM_W, RW = `ROW_W;

    reg [`PSUM_DEPTH-1:0] row_valid;            // written in this window

    // ------------------------------------------------------- stage 6
    wire [PW-1:0] prod [0:L-1];
    wire          rd_c [0:L-1];                 // compute-phase read enable
    genvar l;
    generate
        for (l = 0; l < L; l = l + 1) begin : g_mul
            wire signed [8:0]  xs = iact_signed ? {in_iact[7], in_iact} : {1'b0, in_iact};
            wire signed [7:0]  ws = in_wght[l*`DATA_W +: `DATA_W];
            wire signed [16:0] p  = xs * ws;                       // PLACEHOLDER multiplier
            assign prod[l] = {{(PW-17){p[16]}}, p};
            assign rd_c[l] = in_valid && !in_gated[l];
        end
    endgenerate

    // ------------------------------------------------------- stage 7
    reg            s7_valid;
    reg [4:0]      s7_row  [0:L-1];
    reg            s7_live [0:L-1];             // lane updates a psum
    reg [PW-1:0]   s7_prod [0:L-1];

    // writes of the previous cycle (forwarding source)
    reg            fw_valid [0:L-1];
    reg [4:0]      fw_row   [0:L-1];
    reg [PW-1:0]   fw_data  [0:L-1];

    wire [PW-1:0]  ps_rdata [0:L-1];
    assign ps_rdata[0] = ps_rdata0;
    assign ps_rdata[1] = ps_rdata1;

    wire [PW-1:0]  old_val [0:L-1];
    wire [PW-1:0]  new_val [0:L-1];
    generate
        for (l = 0; l < L; l = l + 1) begin : g_upd
            wire hit0 = fw_valid[0] && fw_row[0] == s7_row[l];
            wire hit1 = fw_valid[1] && fw_row[1] == s7_row[l];
            assign old_val[l] = hit0 ? fw_data[0] :
                                hit1 ? fw_data[1] :
                                row_valid[s7_row[l]] ? ps_rdata[l] : {PW{1'b0}};
            assign new_val[l] = old_val[l] + s7_prod[l];
        end
    endgenerate

    integer i;
    always @(posedge clk) begin
        if (!rst_n) begin
            s7_valid <= 1'b0;
            for (i = 0; i < L; i = i + 1) fw_valid[i] <= 1'b0;
            row_valid <= {`PSUM_DEPTH{1'b0}};
        end else begin
            s7_valid <= in_valid;
            for (i = 0; i < L; i = i + 1) begin
                s7_row[i]  <= in_row[i*RW +: 5];
                s7_live[i] <= in_valid && !in_gated[i];
                s7_prod[i] <= prod[i];
                fw_valid[i] <= s7_valid && s7_live[i];
                fw_row[i]   <= s7_row[i];
                fw_data[i]  <= new_val[i];
            end
            if (win_clear)
                row_valid <= {`PSUM_DEPTH{1'b0}};
            else
                for (i = 0; i < L; i = i + 1)
                    if (s7_valid && s7_live[i]) row_valid[s7_row[i]] <= 1'b1;
        end
    end

    assign busy = in_valid || s7_valid;

    assign ps_we0    = s7_valid && s7_live[0];
    assign ps_waddr0 = s7_row[0];
    assign ps_wdata0 = new_val[0];
    assign ps_we1    = s7_valid && s7_live[1];
    assign ps_waddr1 = s7_row[1];
    assign ps_wdata1 = new_val[1];

    // ------------------------------------------------------- output phase
    reg        out_active;
    reg [4:0]  out_pair;                // next pair to read (rows 2k, 2k+1)
    reg        o_valid, o_last;
    reg [4:0]  o_row0;

    wire [5:0] n_pairs  = (cfg_m0 + 1'b1) >> 1;
    wire       out_fire = o_valid && psum_in_enable && psum_out_ready;
    wire       out_rd   = out_active && ({1'b0, out_pair} < n_pairs) && (!o_valid || out_fire);

    always @(posedge clk) begin
        if (!rst_n) begin
            out_active <= 1'b0;
            o_valid    <= 1'b0;
            out_done   <= 1'b0;
        end else begin
            out_done <= 1'b0;
            if (out_start) begin
                out_active <= 1'b1;
                out_pair   <= 5'd0;
            end else if (out_rd) begin
                out_pair <= out_pair + 1'b1;
            end

            if (out_rd) begin
                o_valid <= 1'b1;
                o_last  <= ({1'b0, out_pair} + 1'b1) == n_pairs;
                o_row0  <= {out_pair[3:0], 1'b0};
            end else if (out_fire) begin
                o_valid <= 1'b0;
            end

            if (out_fire && o_last) begin
                out_active <= 1'b0;
                out_done   <= 1'b1;
            end
        end
    end

    // SPad output holds the pair while waiting for the handshake
    wire [PW-1:0] loc0 = row_valid[o_row0]          ? ps_rdata0 : {PW{1'b0}};
    wire [PW-1:0] loc1 = row_valid[o_row0 | 5'd1]   ? ps_rdata1 : {PW{1'b0}};

    assign psum_out_enable = o_valid && psum_in_enable;
    assign psum_in_ready   = o_valid && psum_out_ready;
    assign psum_out_data   = {loc1 + psum_in_data[PW +: PW], loc0 + psum_in_data[0 +: PW]};
    assign psum_out_last   = o_last;

    // ------------------------------------------------------- SPad read ports
    assign ps_re0    = out_active ? out_rd : rd_c[0];
    assign ps_raddr0 = out_active ? {out_pair[3:0], 1'b0} : in_row[0 +: 5];
    assign ps_re1    = out_active ? out_rd : rd_c[1];
    assign ps_raddr1 = out_active ? {out_pair[3:0], 1'b1} : in_row[RW +: 5];

endmodule

`default_nettype wire
