`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_top_simd_pad_tb : SIMD pad lane (Eyeriss v2 §IV-B). Every weight column
// has an odd number of non-zeros, so its last 24b entry ends in the all-zero
// pad pair. The pad must not touch the psum SPad: every window's psum_out
// must equal conv1d (golden/conv.py) + psum_in, and a monitor checks that a
// MAC beat with lane 1 gated neither reads (stage 6) nor writes (stage 7)
// psum port 1. Directed rows put the pad on row M0 = 32 (outside the 5b psum
// address) and on psum rows that other columns accumulate into.
// The pad-beat count must match the golden trailer (T line).
// Baseline: only the psum port is gated; the lane-1 multiplier is not
// (docs/baseline-deviations.md).
//
// Driven like tb/pe/pe_top_conv1d_tb.v (same vector format plus the T line):
// Two processes per row, as the NoC would drive the PE:
//   A  iact in / weight in: the weight packet, then the iact packet of every
//      window back to back (random gaps); the PE's ready throttles them, so
//      the next window's iacts load while the current psums go out.
//   B  window control: win_enable, psum_in with random gaps, psum_out with
//      random back-pressure, win_done.
//
// Vector file format: see golden/pe_control.py (write_simd_pad_vectors).
// Generate first:  python golden/pe_control.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_top_simd_pad_tb;

    localparam PSUM_W = `PSUM_W, LANES = `SIMD;
    localparam MAX_E = 16, MAX_B = 128;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    // per-layer config
    logic       iact_sparse_en, wght_sparse_en, iact_signed;
    logic [4:0] cfg_c0u, cfg_c0s;
    logic [3:0] cfg_n_segment;
    logic [5:0] cfg_m0;
    logic [1:0] cfg_mode = `MODE_INT8;

    logic        iact_in_enable, iact_in_ready, wght_in_enable, wght_in_ready;
    logic [23:0] iact_in_data, wght_in_data;

    logic win_enable, win_ready, win_done;
    logic                    psum_in_enable, psum_in_ready;
    logic [LANES*PSUM_W-1:0] psum_in_data;
    logic                    psum_out_enable, psum_out_ready, psum_out_last;
    logic [LANES*PSUM_W-1:0] psum_out_data;

    wire wght_done;                        // Step 6 weight status, unused here
    pe_top dut (.*);

    // ------------------------------------------------- pad-lane port monitor
    // stage 6: beat with lane 1 gated -> no read on psum port 1 this cycle;
    // stage 7 (next cycle): no write on psum port 1
    integer n_pad_seen = 0, n_pad_rd = 0, n_pad_wr = 0;
    logic   pad_s7 = 1'b0;
    wire    pad_s6 = dut.u_psum.in_valid && dut.u_psum.in_gated[1];

    always @(posedge clk) begin
        if (!rst_n) pad_s7 <= 1'b0;
        else begin
            pad_s7 <= pad_s6;
            if (pad_s6) begin
                n_pad_seen <= n_pad_seen + 1;
                if (dut.u_ps.re1) n_pad_rd <= n_pad_rd + 1;
            end
            if (pad_s7 && dut.u_ps.we1) n_pad_wr <= n_pad_wr + 1;
        end
    end

    // ---------------------------------------------------------------- vectors
    string  vec_file;
    integer fd, r, k, e;
    logic [7:0] tag;
    integer n_rows, n_win, n_err, n_checked, n_ibeats_total, n_wbeats_total;
    integer c_c0, c_u, c_s, c_m0, c_E, c_signed, c_wsp, c_wdcw, c_c0u, c_c0s, c_n_segment, n_wb;
    integer w_isp, w_idcw;
    integer n_out;
    integer e_pad = -1;

    logic [23:0]       q_wbeat [MAX_B];
    logic [23:0]       q_ibeat [MAX_E][32];
    integer            q_nib   [MAX_E];
    logic [PSUM_W-1:0] q_in    [MAX_E][16][2];
    logic [PSUM_W-1:0] e_out   [MAX_E][16][2];
    logic              e_last  [MAX_E][16];

    task automatic read_row();
        logic [31:0] v0, v1, v2;
        integer j;
        for (k = 0; k < n_wb; k = k + 1) begin r = $fscanf(fd, " %h", v0); q_wbeat[k] = v0[23:0]; end
        for (j = 0; j < c_E; j = j + 1) begin
            r = $fscanf(fd, " %c %h %h %h", tag, w_isp, w_idcw, q_nib[j]);
            for (k = 0; k < q_nib[j]; k = k + 1) begin r = $fscanf(fd, " %h", v0); q_ibeat[j][k] = v0[23:0]; end
            for (k = 0; k < n_out; k = k + 1) begin
                r = $fscanf(fd, " %c %h %h", tag, v0, v1);
                q_in[j][k][0] = v0[PSUM_W-1:0]; q_in[j][k][1] = v1[PSUM_W-1:0];
            end
            for (k = 0; k < n_out; k = k + 1) begin
                r = $fscanf(fd, " %c %h %h %h", tag, v0, v1, v2);
                e_out[j][k][0] = v0[PSUM_W-1:0]; e_out[j][k][1] = v1[PSUM_W-1:0]; e_last[j][k] = v2[0];
            end
        end
    endtask

    integer wd, wd_limit;
    logic   timed_out;

    task automatic tick();
        @(posedge clk);
        wd = wd + 1;
        if (wd > wd_limit && !timed_out) begin
            timed_out = 1;
            n_err = n_err + 1;
            $display("  row %0d: TIMEOUT", n_rows);
        end
    endtask

    // ------------------------------------------------------------- process A
    task automatic send(input logic is_iact, input logic [23:0] beat);
        while ($urandom % 3 == 0 && !timed_out) begin tick(); #1; end
        if (is_iact) begin iact_in_enable = 1; iact_in_data = beat; end
        else         begin wght_in_enable = 1; wght_in_data = beat; end
        @(negedge clk);
        while (!(is_iact ? iact_in_ready : wght_in_ready) && !timed_out) begin
            tick(); @(negedge clk);
        end
        tick(); #1;
        iact_in_enable = 0; wght_in_enable = 0;
    endtask

    task automatic feed_row();
        integer j, b;
        for (b = 0; b < n_wb; b = b + 1) send(1'b0, q_wbeat[b]);
        for (j = 0; j < c_E; j = j + 1)
            for (b = 0; b < q_nib[j]; b = b + 1) send(1'b1, q_ibeat[j][b]);
    endtask

    // ------------------------------------------------------------- process B
    integer got, sent, n_done;

    task automatic feed_psum_in(input integer j);
        sent = 0;
        while (sent < n_out && !timed_out) begin
            psum_in_enable = ($urandom % 3 != 0);
            psum_in_data   = {q_in[j][sent][1], q_in[j][sent][0]};
            @(negedge clk);
            #2;
            if (psum_in_enable && psum_in_ready) sent = sent + 1;
            @(posedge clk); #1;
        end
        psum_in_enable = 0;
    endtask

    task automatic collect_out(input integer j);
        got = 0; n_done = 0;
        while ((got < n_out || n_done == 0) && !timed_out) begin
            @(negedge clk);
            psum_out_ready = ($urandom % 4 != 0);
            #1;
            if (win_done) n_done = n_done + 1;
            if (psum_out_enable && psum_out_ready) begin
                n_checked = n_checked + 1;
                if (got >= n_out ||
                    psum_out_data[0 +: PSUM_W]      !== e_out[j][got][0] ||
                    psum_out_data[PSUM_W +: PSUM_W] !== e_out[j][got][1] ||
                    psum_out_last                   !== e_last[j][got]) begin
                    n_err = n_err + 1;
                    if (n_err <= 10)
                        $display("  row %0d window %0d out %0d: got %h %h last=%b exp %h %h last=%b",
                                 n_rows, j, got, psum_out_data[0 +: PSUM_W],
                                 psum_out_data[PSUM_W +: PSUM_W], psum_out_last,
                                 e_out[j][got][0], e_out[j][got][1], e_last[j][got]);
                end
                got = got + 1;
            end
            tick();
        end
        #1 psum_out_ready = 1;
        if (!timed_out && n_done != 1) begin
            n_err = n_err + 1;
            $display("  row %0d window %0d: win_done seen %0d times", n_rows, j, n_done);
        end
    endtask

    task automatic run_windows();
        integer j;
        for (j = 0; j < c_E && !timed_out; j = j + 1) begin
            win_enable = 1;
            @(negedge clk);
            while (!win_ready && !timed_out) begin tick(); @(negedge clk); end
            @(posedge clk); #1;
            win_enable = 0;
            fork
                feed_psum_in(j);
                collect_out(j);
            join
            n_win = n_win + 1;
        end
    endtask

    // ------------------------------------------------------------------ main
    initial begin
        n_rows = 0; n_win = 0; n_err = 0; n_checked = 0;
        n_ibeats_total = 0; n_wbeats_total = 0;
        iact_in_enable = 0; wght_in_enable = 0; iact_in_data = 0; wght_in_data = 0;
        win_enable = 0; psum_in_enable = 0; psum_in_data = 0; psum_out_ready = 1;
        {iact_sparse_en, wght_sparse_en, iact_signed} = 3'b111;
        {cfg_c0u, cfg_c0s, cfg_n_segment, cfg_m0} = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = "build/pe_top_simd_pad_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/pe_control.py)", vec_file);
            $finish;
        end

        repeat (3) @(posedge clk);
        #1 rst_n = 1;

        while (!$feof(fd)) begin
            r = $fscanf(fd, " %c %h %h %h %h %h %h %h %h %h %h %h %h", tag,
                        c_c0, c_u, c_s, c_m0, c_E, c_signed, c_wsp, c_wdcw,
                        c_c0u, c_c0s, c_n_segment, n_wb);
            if (r == 13 && tag == "R") begin
                n_out = (c_m0 + 1) / 2;
                read_row();
                // per-layer config (all windows of a row share it)
                wght_sparse_en = c_wsp;
                // dense weights: entries per column come from cfg_m0 (vector field w_dcw must be ceil(m0 / 2))
                if (!c_wsp && c_wdcw != (c_m0 + 1) / 2) begin
                    $display("ERROR row %0d: dense w_dcw %0d != ceil(m0 / 2), m0 %0d", n_rows, c_wdcw, c_m0);
                    n_err = n_err + 1;
                end
                iact_sparse_en = w_isp;
                // dense iacts: entries per segment come from cfg_c0u (vector field i_dcw must match)
                if (!w_isp && w_idcw != c_c0u) begin
                    $display("ERROR row %0d: dense i_dcw %0d != c0u %0d", n_rows, w_idcw, c_c0u);
                    n_err = n_err + 1;
                end
                cfg_c0u = c_c0u; cfg_c0s = c_c0s; cfg_n_segment = c_n_segment;
                cfg_m0 = c_m0; iact_signed = c_signed;

                wd = 0; timed_out = 0;
                wd_limit = 400 * c_E * (c_m0 + 16) + 2000;
                fork
                    feed_row();
                    run_windows();
                join
                if (timed_out) begin
                    win_enable = 0; rst_n = 0;
                    repeat (2) @(posedge clk);
                    #1 rst_n = 1;
                end
                for (k = 0; k < c_E; k = k + 1) n_ibeats_total = n_ibeats_total + q_nib[k];
                n_wbeats_total = n_wbeats_total + n_wb;
                n_rows = n_rows + 1;
            end else if (r >= 2 && tag == "T") begin
                e_pad = c_c0;
            end
        end
        $fclose(fd);
        @(posedge clk); #1;

        $display("  pe_top SIMD pad: %0d rows, %0d windows, %0d psum transfers, %0d pad beats (golden %0d)",
                 n_rows, n_win, n_checked, n_pad_seen, e_pad);
        if (n_pad_seen != e_pad) begin
            n_err = n_err + 1;
            $display("  pad beats: got %0d exp %0d", n_pad_seen, e_pad);
        end
        if (n_pad_rd != 0 || n_pad_wr != 0) begin
            n_err = n_err + n_pad_rd + n_pad_wr;
            $display("  pad lane used psum port 1: %0d reads, %0d writes", n_pad_rd, n_pad_wr);
        end
        if (n_rows == 0)
            $display("FAIL (no vectors read)");
        else if (n_err == 0)
            $display("PASS (%0d/%0d)", n_checked, n_checked);
        else
            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
