`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_psum : Eyeriss v2 PE pipeline stages 6-7 + psum output phase
//
//   stage 6 : MAC beat accepted -> read psum[row] for each ungated lane;
//             mac_top registers iact * weight
//   stage 7 : psum SPad data (1-cycle read) -> mac_top adds the product ->
//             write back
//   output  : after the window, stream the M0 psums out two per transfer,
//             each = local psum + the psum coming from the PE below (also
//             added by mac_top, add_sel = 1)
//   odd M0  : the last transfer's second psum is row M0, which is never
//             written (row_valid = 0, reads 0), plus the upper half of
//             psum_in. The 40b word is passed on whole; golden/cluster.py
//             expects 0 in that lane.
//
// Split with mac_top (docs/module-spec.md, 2026-10-14): this module is the
// precision-independent part (addresses, forwarding, valid bits, sequencing);
// all arithmetic is in mac_top.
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
// SIMD-2 operand packing for mac_top: a = {iact, iact}, b = {w1, w0}.
//
// Simulation only (decided 2026-11-11): cfg_m0 > 32 (psum SPad 32 × 20b,
// Eyeriss v2 §IV-A) at win_clear or out_start raises sim_limit_error and stops
// the run. Compile with -DSPAD_LIMIT_TEST to keep running and read the flag.
//
// Reference: golden/pe_psum.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_psum (
    input  wire                         clk,
    input  wire                         rst_n,

    input  wire [5:0]                   cfg_m0,        // 1 .. 32
    input  wire [1:0]                   cfg_mode,      // `MODE_*, to mac_top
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
    wire          cmp_rd_en [0:L-1];                 // compute-phase read enable
    genvar l;
    generate
        for (l = 0; l < L; l = l + 1) begin : g_rd
            assign cmp_rd_en[l] = in_valid && !in_gated[l];
        end
    endgenerate

    // ------------------------------------------------------- stage 7
    reg            s7_valid;
    reg [4:0]      s7_row  [0:L-1];
    reg            s7_upd [0:L-1];             // lane updates a psum

    // writes of the previous cycle (forwarding source)
    reg            prev_wr_valid [0:L-1];
    reg [4:0]      prev_wr_row   [0:L-1];
    reg [PW-1:0]   prev_wr_data  [0:L-1];

    wire [PW-1:0]  ps_rdata [0:L-1];
    assign ps_rdata[0] = ps_rdata0;
    assign ps_rdata[1] = ps_rdata1;

    wire [PW-1:0]  old_val [0:L-1];
    wire [PW-1:0]  new_val [0:L-1];
    generate
        for (l = 0; l < L; l = l + 1) begin : g_upd
            wire prev_wr_hit0 = prev_wr_valid[0] && prev_wr_row[0] == s7_row[l];
            wire prev_wr_hit1 = prev_wr_valid[1] && prev_wr_row[1] == s7_row[l];
            assign old_val[l] = prev_wr_hit0 ? prev_wr_data[0] :
                                prev_wr_hit1 ? prev_wr_data[1] :
                                row_valid[s7_row[l]] ? ps_rdata[l] : {PW{1'b0}};
            // new_val[l] = old_val[l] + product: computed by mac_top (below)
        end
    endgenerate

    integer i;
    always @(posedge clk) begin
        if (!rst_n) begin
            s7_valid <= 1'b0;
            for (i = 0; i < L; i = i + 1) prev_wr_valid[i] <= 1'b0;
            row_valid <= {`PSUM_DEPTH{1'b0}};
        end else begin
            s7_valid <= in_valid;
            for (i = 0; i < L; i = i + 1) begin
                s7_row[i]  <= in_row[i*RW +: 5];
                s7_upd[i] <= in_valid && !in_gated[i];
                prev_wr_valid[i] <= s7_valid && s7_upd[i];
                prev_wr_row[i]   <= s7_row[i];
                prev_wr_data[i]  <= new_val[i];
            end
            if (win_clear)
                row_valid <= {`PSUM_DEPTH{1'b0}};
            else
                for (i = 0; i < L; i = i + 1)
                    if (s7_valid && s7_upd[i]) row_valid[s7_row[i]] <= 1'b1;
        end
    end

    assign busy = in_valid || s7_valid;

    assign ps_we0    = s7_valid && s7_upd[0];
    assign ps_waddr0 = s7_row[0];
    assign ps_wdata0 = new_val[0];
    assign ps_we1    = s7_valid && s7_upd[1];
    assign ps_waddr1 = s7_row[1];
    assign ps_wdata1 = new_val[1];

    // ------------------------------------------------------- output phase
    reg        out_active;
    reg [4:0]  out_pair;                // next pair to read (rows 2k, 2k+1)
    reg        o_valid, o_last;
    reg [4:0]  out_row_even;

    wire [5:0] n_pairs  = (cfg_m0 + 1'b1) >> 1;
    wire       out_fire = o_valid && psum_in_enable && psum_out_ready;
    wire       out_rd_en   = out_active && ({1'b0, out_pair} < n_pairs) && (!o_valid || out_fire);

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
            end else if (out_rd_en) begin
                out_pair <= out_pair + 1'b1;
            end

            if (out_rd_en) begin
                o_valid <= 1'b1;
                o_last  <= ({1'b0, out_pair} + 1'b1) == n_pairs;
                out_row_even  <= {out_pair[3:0], 1'b0};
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
    wire [PW-1:0] local_ps0 = row_valid[out_row_even]          ? ps_rdata0 : {PW{1'b0}};
    wire [PW-1:0] local_ps1 = row_valid[out_row_even | 5'd1]   ? ps_rdata1 : {PW{1'b0}};

    // ------------------------------------------------------- mac_top
    // compute phase: acc_out = old psum (after forwarding) + product
    // output phase : acc_out = local psum + psum from the PE below
    wire [L*PW-1:0] acc_out;

    mac_top u_mac (
        .clk(clk),
        .mode(cfg_mode), .iact_signed(iact_signed),
        .mul_en(in_valid),
        .a({in_iact, in_iact}),                         // SIMD-2: same iact, two weights
        .b(in_wght),
        .add_sel(out_active),
        .acc_in(out_active ? {local_ps1, local_ps0} : {old_val[1], old_val[0]}),
        .addend(psum_in_data),
        .acc_out(acc_out)
    );

    assign new_val[0] = acc_out[0 +: PW];
    assign new_val[1] = acc_out[PW +: PW];

    assign psum_out_enable = o_valid && psum_in_enable;
    assign psum_in_ready   = o_valid && psum_out_ready;
    assign psum_out_data   = acc_out;
    assign psum_out_last   = o_last;

    // ------------------------------------------------------- SPad read ports
    assign ps_re0    = out_active ? out_rd_en : cmp_rd_en[0];
    assign ps_raddr0 = out_active ? {out_pair[3:0], 1'b0} : in_row[0 +: 5];
    assign ps_re1    = out_active ? out_rd_en : cmp_rd_en[1];
    assign ps_raddr1 = out_active ? {out_pair[3:0], 1'b1} : in_row[RW +: 5];

`ifndef SYNTHESIS
    reg sim_limit_error = 1'b0;
    always @(posedge clk) begin
        if (!rst_n)
            sim_limit_error <= 1'b0;
        else if ((win_clear || out_start) && cfg_m0 > 32) begin
            sim_limit_error <= 1'b1;
            $display("ERROR t=%0t pe_psum: psum SPad: M0 = %0d > 32", $time, cfg_m0);
`ifndef SPAD_LIMIT_TEST
            $fatal(1, "pe_psum: SPad limit");
`endif
        end
    end
`endif

endmodule

`default_nettype wire
