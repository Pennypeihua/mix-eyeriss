`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_psum_tb : pe_psum (stages 6-7 + psum output) + the real psum SPad,
// checked against golden/pe_psum.py
//
// Per case: win_clear, MAC beats (with idle gaps, rows often repeating in
// back-to-back beats -> forwarding), wait for !busy, out_start, then stream
// the psums out with random psum_in valid gaps and random psum_out_ready.
//
// Vector file format: see golden/pe_psum.py (write_rtl_vectors).
// Generate first:  python golden/pe_psum.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_psum_tb;

    localparam ROW_W = `ROW_W, DATA_W = `DATA_W, LANES = `SIMD, PSUM_W = `PSUM_W;
    localparam MAX_Q = 256;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    logic [5:0]               cfg_m0;
    logic [1:0]               cfg_mode;
    logic                     iact_signed;
    logic                     win_clear;
    logic                     in_valid;
    logic [DATA_W-1:0]        in_iact;
    logic [LANES*ROW_W-1:0]   in_row;
    logic [LANES*DATA_W-1:0]  in_wght;
    logic [LANES-1:0]         in_gated;
    logic                     busy;
    logic                     out_start, out_done;
    logic                     psum_in_enable, psum_in_ready;
    logic [LANES*PSUM_W-1:0]  psum_in_data;
    logic                     psum_out_enable, psum_out_ready, psum_out_last;
    logic [LANES*PSUM_W-1:0]  psum_out_data;

    logic                     ps_re0, ps_re1, ps_we0, ps_we1;
    logic [4:0]               ps_raddr0, ps_raddr1, ps_waddr0, ps_waddr1;
    logic [PSUM_W-1:0]        ps_rdata0, ps_rdata1, ps_wdata0, ps_wdata1;

    spad_psum u_psum (
        .clk(clk),
        .we0(ps_we0), .waddr0(ps_waddr0), .wdata0(ps_wdata0),
        .we1(ps_we1), .waddr1(ps_waddr1), .wdata1(ps_wdata1),
        .re0(ps_re0), .raddr0(ps_raddr0), .rdata0(ps_rdata0),
        .re1(ps_re1), .raddr1(ps_raddr1), .rdata1(ps_rdata1));

    pe_psum dut (.*);

    // ---------------------------------------------------------------- vectors
    string  vec_file;
    integer fd, r, k, i;
    logic [7:0] tag;
    integer c_m0, c_signed, n_beats, n_out;
    integer n_cases, n_checked, n_err;

    integer            q_gap  [MAX_Q];
    logic [DATA_W-1:0] q_x    [MAX_Q];
    logic [ROW_W-1:0]  q_row  [MAX_Q][LANES];
    logic [DATA_W-1:0] q_w    [MAX_Q][LANES];
    logic              q_g    [MAX_Q][LANES];
    logic [PSUM_W-1:0] q_in   [16][LANES];
    logic [PSUM_W-1:0] e_out  [16][LANES];
    logic              e_last [16];

    task automatic read_case();
        logic [31:0] v0, v1, v2;
        for (k = 0; k < n_beats; k = k + 1) begin
            r = $fscanf(fd, " %h %h", v0, v1);
            q_gap[k] = v0; q_x[k] = v1[7:0];
            for (i = 0; i < LANES; i = i + 1) begin
                r = $fscanf(fd, " %h %h %h", v0, v1, v2);
                q_row[k][i] = v0[ROW_W-1:0]; q_w[k][i] = v1[7:0]; q_g[k][i] = v2[0];
            end
        end
        for (k = 0; k < n_out; k = k + 1) begin
            r = $fscanf(fd, " %c %h %h", tag, v0, v1);
            q_in[k][0] = v0[PSUM_W-1:0]; q_in[k][1] = v1[PSUM_W-1:0];
        end
        for (k = 0; k < n_out; k = k + 1) begin
            r = $fscanf(fd, " %c %h %h %h", tag, v0, v1, v2);
            e_out[k][0] = v0[PSUM_W-1:0]; e_out[k][1] = v1[PSUM_W-1:0]; e_last[k] = v2[0];
        end
    endtask

    task automatic drive_beats();
        integer l;
        for (k = 0; k < n_beats; k = k + 1) begin
            repeat (q_gap[k]) begin @(posedge clk); #1; end
            in_valid = 1; in_iact = q_x[k];
            for (l = 0; l < LANES; l = l + 1) begin
                in_row[l*ROW_W +: ROW_W]    = q_row[k][l];
                in_wght[l*DATA_W +: DATA_W] = q_w[k][l];
                in_gated[l]                 = q_g[k][l];
            end
            @(posedge clk); #1;
            in_valid = 0;
        end
    endtask

    integer got, sent, wd;
    logic   done_seen;

    task automatic feed_psum_in();
        sent = 0;
        while (sent < n_out && wd < 2000) begin
            psum_in_enable = ($urandom % 3 != 0);
            psum_in_data   = {q_in[sent][1], q_in[sent][0]};
            @(negedge clk);
            #2;     // after the collector has set psum_out_ready for this cycle
            if (psum_in_enable && psum_in_ready) sent = sent + 1;
            @(posedge clk); #1;
        end
        psum_in_enable = 0;
    endtask

    task automatic collect_out();
        got = 0; done_seen = 0; wd = 0;
        while ((got < n_out || !done_seen) && wd < 2000) begin
            @(negedge clk);
            psum_out_ready = ($urandom % 4 != 0);
            #1;
            if (out_done) done_seen = 1;
            if (psum_out_enable && psum_out_ready) begin
                n_checked = n_checked + 1;
                if (got >= n_out ||
                    psum_out_data[0 +: PSUM_W]      !== e_out[got][0] ||
                    psum_out_data[PSUM_W +: PSUM_W] !== e_out[got][1] ||
                    psum_out_last                   !== e_last[got]) begin
                    n_err = n_err + 1;
                    if (n_err <= 10)
                        $display("  case %0d out %0d: got %h %h last=%b exp %h %h last=%b",
                                 n_cases, got, psum_out_data[0 +: PSUM_W], psum_out_data[PSUM_W +: PSUM_W],
                                 psum_out_last, e_out[got][0], e_out[got][1], e_last[got]);
                end
                got = got + 1;
            end
            @(posedge clk);
            wd = wd + 1;
        end
        if (wd >= 2000) begin
            n_err = n_err + 1;
            $display("  case %0d: TIMEOUT (%0d/%0d outputs, done=%b)", n_cases, got, n_out, done_seen);
        end
        #1 psum_out_ready = 1;
    endtask

    initial begin
        n_cases = 0; n_checked = 0; n_err = 0;
        win_clear = 0; in_valid = 0; in_iact = 0; in_row = 0; in_wght = 0; in_gated = 0;
        out_start = 0; psum_in_enable = 0; psum_in_data = 0; psum_out_ready = 1;
        cfg_m0 = 1; iact_signed = 1; cfg_mode = `MODE_INT8;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = "build/pe_psum_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/pe_psum.py)", vec_file);
            $finish;
        end

        repeat (3) @(posedge clk);
        #1 rst_n = 1;

        while (!$feof(fd)) begin
            r = $fscanf(fd, " %c %h %h %h", tag, c_m0, c_signed, n_beats);
            if (r == 4 && tag == "C") begin
                n_out = (c_m0 + 1) / 2;
                read_case();
                cfg_m0 = c_m0; iact_signed = c_signed;
                win_clear = 1; @(posedge clk); #1; win_clear = 0;
                drive_beats();
                while (busy) begin @(posedge clk); #1; end
                out_start = 1; @(posedge clk); #1; out_start = 0;
                fork
                    feed_psum_in();
                    collect_out();
                join
                repeat (3) begin
                    @(negedge clk);
                    if (psum_out_enable || out_done) begin
                        n_err = n_err + 1;
                        $display("  case %0d: activity after out_done", n_cases);
                    end
                end
                @(posedge clk); #1;
                n_cases = n_cases + 1;
            end
        end
        $fclose(fd);

        $display("  pe_psum: %0d cases, %0d psum transfers checked", n_cases, n_checked);
        if (n_cases == 0)
            $display("FAIL (no vectors read)");
        else if (n_err == 0)
            $display("PASS (%0d/%0d)", n_checked, n_checked);
        else
            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
