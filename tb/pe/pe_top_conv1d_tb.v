`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_top_conv1d_tb : the whole PE (5 SPads + stages 1-7 + psum output) runs a
// 1D convolution row; every window's psum_out must equal
// conv1d (golden/conv.py) + the psum coming from the PE below.
//
// Window sliding v1 = full reload: weight SPads written once per row, iact
// SPads rewritten before every window. psum_in arrives with random gaps,
// psum_out_ready is random.
//
// Vector file format: see golden/pe_control.py (write_pe_top_vectors).
// Generate first:  python golden/pe_control.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_top_conv1d_tb;

    localparam PSUM_W = `PSUM_W, LANES = `SIMD;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    // config
    logic       iact_sparse_en, wght_sparse_en, iact_signed;
    logic [3:0] cfg_i_n_cols;
    logic [4:0] cfg_i_fill, cfg_i_dense_col_words;
    logic [4:0] cfg_w_n_cols;
    logic [6:0] cfg_w_fill, cfg_w_dense_col_words;
    logic [4:0] cfg_c0u, cfg_c0s;
    logic [3:0] cfg_n_seg;
    logic [5:0] cfg_m0;
    logic [1:0] cfg_mode = `MODE_INT8;

    // SPad load ports
    logic        ia_we, id_we, wa_we, wd_we;
    logic [3:0]  ia_waddr, id_waddr, wa_waddr;
    logic [6:0]  wd_waddr;
    logic [3:0]  ia_wdata;
    logic [11:0] id_wdata;
    logic [6:0]  wa_wdata;
    logic [23:0] wd_wdata;

    logic win_enable, win_ready, win_done;
    logic                    psum_in_enable, psum_in_ready;
    logic [LANES*PSUM_W-1:0] psum_in_data;
    logic                    psum_out_enable, psum_out_ready, psum_out_last;
    logic [LANES*PSUM_W-1:0] psum_out_data;

    pe_top dut (.*);

    // ---------------------------------------------------------------- vectors
    string  vec_file;
    integer fd, r, k;
    logic [7:0] tag;
    integer n_rows, n_win, n_err, n_checked;
    integer c_c0, c_u, c_s, c_m0, c_E, c_signed, c_wsp, c_wnc, c_wfill, c_wdcw;
    integer c_c0u, c_c0s, c_nseg, n_wa, n_wd;
    integer w_isp, w_inc, w_ifill, w_idcw, n_ia, n_id, n_out;
    integer cyc_total;

    logic [3:0]        q_ia [16];
    logic [11:0]       q_id [16];
    logic [PSUM_W-1:0] q_in   [16][2];
    logic [PSUM_W-1:0] e_out  [16][2];
    logic              e_last [16];

    task automatic load_weights();
        logic [31:0] v;
        logic [6:0]  wa [16];
        logic [23:0] wd [96];
        for (k = 0; k < n_wa; k = k + 1) begin r = $fscanf(fd, "%h", v); wa[k] = v[6:0]; end
        for (k = 0; k < n_wd; k = k + 1) begin r = $fscanf(fd, "%h", v); wd[k] = v[23:0]; end
        for (k = 0; k < n_wa || k < n_wd; k = k + 1) begin
            wa_we = k < n_wa; wa_waddr = k[3:0]; wa_wdata = wa[k % 16];
            wd_we = k < n_wd; wd_waddr = k[6:0]; wd_wdata = wd[k];
            @(posedge clk); #1;
        end
        {wa_we, wd_we} = 0;
    endtask

    task automatic read_window();
        logic [31:0] v0, v1, v2;
        for (k = 0; k < n_ia; k = k + 1) begin r = $fscanf(fd, "%h", v0); q_ia[k] = v0[3:0]; end
        for (k = 0; k < n_id; k = k + 1) begin r = $fscanf(fd, "%h", v0); q_id[k] = v0[11:0]; end
        for (k = 0; k < n_out; k = k + 1) begin
            r = $fscanf(fd, " %c %h %h", tag, v0, v1);
            q_in[k][0] = v0[PSUM_W-1:0]; q_in[k][1] = v1[PSUM_W-1:0];
        end
        for (k = 0; k < n_out; k = k + 1) begin
            r = $fscanf(fd, " %c %h %h %h", tag, v0, v1, v2);
            e_out[k][0] = v0[PSUM_W-1:0]; e_out[k][1] = v1[PSUM_W-1:0]; e_last[k] = v2[0];
        end
    endtask

    task automatic load_iacts();
        for (k = 0; k < n_ia || k < n_id; k = k + 1) begin
            ia_we = k < n_ia; ia_waddr = k[3:0]; ia_wdata = q_ia[k % 16];
            id_we = k < n_id; id_waddr = k[3:0]; id_wdata = q_id[k % 16];
            @(posedge clk); #1;
        end
        {ia_we, id_we} = 0;
    endtask

    integer got, sent, wd, wd_limit, n_done;

    task automatic feed_psum_in();
        sent = 0;
        while (sent < n_out && wd < wd_limit) begin
            psum_in_enable = ($urandom % 3 != 0);
            psum_in_data   = {q_in[sent][1], q_in[sent][0]};
            @(negedge clk);
            #2;
            if (psum_in_enable && psum_in_ready) sent = sent + 1;
            @(posedge clk); #1;
        end
        psum_in_enable = 0;
    endtask

    task automatic collect_out();
        got = 0; n_done = 0;
        while ((got < n_out || n_done == 0) && wd < wd_limit) begin
            @(negedge clk);
            psum_out_ready = ($urandom % 4 != 0);
            #1;
            if (win_done) n_done = n_done + 1;
            if (psum_out_enable && psum_out_ready) begin
                n_checked = n_checked + 1;
                if (got >= n_out ||
                    psum_out_data[0 +: PSUM_W]      !== e_out[got][0] ||
                    psum_out_data[PSUM_W +: PSUM_W] !== e_out[got][1] ||
                    psum_out_last                   !== e_last[got]) begin
                    n_err = n_err + 1;
                    if (n_err <= 10)
                        $display("  row %0d window %0d out %0d: got %h %h last=%b exp %h %h last=%b",
                                 n_rows, n_win, got, psum_out_data[0 +: PSUM_W],
                                 psum_out_data[PSUM_W +: PSUM_W], psum_out_last,
                                 e_out[got][0], e_out[got][1], e_last[got]);
                end
                got = got + 1;
            end
            @(posedge clk);
            wd = wd + 1;
            cyc_total = cyc_total + 1;
        end
        #1 psum_out_ready = 1;
    endtask

    task automatic run_window();
        wd = 0;
        wd_limit = 64 * (16 + n_id) * (c_m0 + 2) + 200;
        win_enable = 1;
        @(negedge clk);
        while (!win_ready && wd < wd_limit) begin @(posedge clk); @(negedge clk); wd = wd + 1; end
        @(posedge clk); #1;
        win_enable = 0;
        fork
            feed_psum_in();
            collect_out();
        join
        if (wd >= wd_limit) begin
            n_err = n_err + 1;
            $display("  row %0d window %0d: TIMEOUT (%0d/%0d outputs, done=%0d)",
                     n_rows, n_win, got, n_out, n_done);
            rst_n = 0; repeat (2) @(posedge clk); #1 rst_n = 1;
        end else if (n_done != 1) begin
            n_err = n_err + 1;
            $display("  row %0d window %0d: win_done seen %0d times", n_rows, n_win, n_done);
        end
    endtask

    initial begin
        n_rows = 0; n_win = 0; n_err = 0; n_checked = 0; cyc_total = 0;
        {ia_we, id_we, wa_we, wd_we} = 0;
        {ia_waddr, id_waddr, wa_waddr, wd_waddr, ia_wdata, id_wdata, wa_wdata, wd_wdata} = 0;
        win_enable = 0; psum_in_enable = 0; psum_in_data = 0; psum_out_ready = 1;
        {iact_sparse_en, wght_sparse_en, iact_signed} = 3'b111;
        {cfg_i_n_cols, cfg_i_fill, cfg_i_dense_col_words, cfg_w_n_cols, cfg_w_fill,
         cfg_w_dense_col_words, cfg_c0u, cfg_c0s, cfg_n_seg, cfg_m0} = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = "build/pe_top_conv1d_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/pe_control.py)", vec_file);
            $finish;
        end

        repeat (3) @(posedge clk);
        #1 rst_n = 1;

        while (!$feof(fd)) begin
            r = $fscanf(fd, " %c %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h", tag,
                        c_c0, c_u, c_s, c_m0, c_E, c_signed, c_wsp, c_wnc, c_wfill, c_wdcw,
                        c_c0u, c_c0s, c_nseg, n_wa, n_wd);
            if (r == 16 && tag == "R") begin
                load_weights();
                wght_sparse_en = c_wsp; cfg_w_n_cols = c_wnc; cfg_w_fill = c_wfill;
                cfg_w_dense_col_words = c_wdcw;
                cfg_c0u = c_c0u; cfg_c0s = c_c0s; cfg_n_seg = c_nseg;
                cfg_m0 = c_m0; iact_signed = c_signed;
                n_out = (c_m0 + 1) / 2;

                for (int e = 0; e < c_E; e = e + 1) begin
                    r = $fscanf(fd, " %c %h %h %h %h %h %h", tag, w_isp, w_inc, w_ifill,
                                w_idcw, n_ia, n_id);
                    read_window();
                    load_iacts();
                    iact_sparse_en = w_isp; cfg_i_n_cols = w_inc; cfg_i_fill = w_ifill;
                    cfg_i_dense_col_words = w_idcw;
                    run_window();
                    n_win = n_win + 1;
                end
                n_rows = n_rows + 1;
            end
        end
        $fclose(fd);

        $display("  pe_top 1D conv: %0d rows, %0d windows, %0d psum transfers checked",
                 n_rows, n_win, n_checked);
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
