`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_conv1d_tb : one PE runs a full 1D convolution row (RS dataflow) through
// pipeline stages 1-5, checked against golden/pe_control.py + golden/conv.py
//
// Window sliding v1 = full reload (like OpenEye): the weight SPads are written
// once per row, the iact SPads are rewritten before every window.
//
// Stages 6-7 (MAC + psum update) are not built yet, so this testbench models
// them behaviourally: every accepted MAC beat adds iact * weight into a 20b
// two's-complement psum per row (iact signed or unsigned per row, weight
// signed). At win_done the M0 psums must equal conv1d's output column.
//
// Also reports load vs compute cycles (the cost of full reload).
//
// Vector file format: see golden/pe_control.py (write_conv1d_vectors).
// Generate first:  python golden/pe_control.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_conv1d_tb;

    localparam ROW_W = `ROW_W, DATA_W = `DATA_W, LANES = `SIMD, PSUM_W = `PSUM_W;
    localparam MAX_Q = 4096;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    // config
    logic       iact_sparse_en, wght_sparse_en;
    // a full-reload image = a sliding-window buffer with head 0 (pe_control's sw_* inputs)
    logic [3:0] sw_head = 4'd0, sw_newest, sw_tail, sw_dense_base = 4'd0;
    logic [8:0] sw_full;
    logic [4:0] wpkt_n_segment;
    logic [6:0] wpkt_n_entry;
    logic [5:0] cfg_m0;
    logic [4:0] cfg_c0u, cfg_c0s;
    logic [3:0] cfg_n_segment;

    logic win_enable, win_ready, win_done;

    // SPad ports
    logic        ia_we, id_we, wa_we, wd_we;
    logic [3:0]  ia_waddr, id_waddr, wa_waddr;
    logic [6:0]  wd_waddr;
    logic [3:0]  ia_wdata;
    logic [11:0] id_wdata;
    logic [6:0]  wa_wdata;
    logic [23:0] wd_wdata;

    logic        i_addr_re0, i_addr_re1, i_data_re, w_addr_re0, w_addr_re1, w_data_re;
    logic [3:0]  i_addr_raddr0, i_addr_raddr1, i_data_raddr, w_addr_raddr0, w_addr_raddr1;
    logic [6:0]  w_data_raddr;
    logic [3:0]  i_addr_rdata0, i_addr_rdata1;
    logic [11:0] i_data_rdata;
    logic [6:0]  w_addr_rdata0, w_addr_rdata1;
    logic [23:0] w_data_rdata;

    // MAC side
    logic                    mac_enable, mac_ready;
    logic [DATA_W-1:0]       mac_iact;
    logic [LANES*ROW_W-1:0]  mac_row;
    logic [LANES*DATA_W-1:0] mac_wght;
    logic [LANES-1:0]        mac_gated;

    spad_iact_addr   u_ia (.clk(clk), .we(ia_we), .waddr(ia_waddr), .wdata(ia_wdata),
                           .re0(i_addr_re0), .raddr0(i_addr_raddr0), .rdata0(i_addr_rdata0),
                           .re1(i_addr_re1), .raddr1(i_addr_raddr1), .rdata1(i_addr_rdata1));
    spad_iact_data   u_id (.clk(clk), .we(id_we), .waddr(id_waddr), .wdata(id_wdata),
                           .re(i_data_re), .raddr(i_data_raddr), .rdata(i_data_rdata));
    spad_weight_addr u_wa (.clk(clk), .we(wa_we), .waddr(wa_waddr), .wdata(wa_wdata),
                           .re0(w_addr_re0), .raddr0(w_addr_raddr0), .rdata0(w_addr_rdata0),
                           .re1(w_addr_re1), .raddr1(w_addr_raddr1), .rdata1(w_addr_rdata1));
    spad_weight_data u_wd (.clk(clk), .we(wd_we), .waddr(wd_waddr), .wdata(wd_wdata),
                           .re(w_data_re), .raddr(w_data_raddr), .rdata(w_data_rdata));

    pe_control dut (.*);

    // ---------------------------------------------------------------- vectors
    string  vec_file;
    integer fd, r, k, i;
    logic [7:0] tag;
    integer n_rows, n_win, n_ops_total, n_err, n_psum_checked;
    integer c_c0, c_u, c_s, c_m0, c_E, c_signed, c_wsp, c_wnc, c_w_n_entry, c_wdcw;
    integer c_c0u, c_c0s, c_n_segment, n_wa, n_wd;
    integer w_isp, w_inc, w_i_n_entry, w_idcw, n_ia, n_id, n_ops;
    integer load_cycles, compute_cycles;

    logic [3:0]  q_ia [16];
    logic [11:0] q_id [16];
    logic [DATA_W-1:0] e_iact  [MAX_Q];
    logic [ROW_W-1:0]  e_row   [MAX_Q][LANES];
    logic [DATA_W-1:0] e_wght  [MAX_Q][LANES];
    logic              e_gated [MAX_Q][LANES];
    logic [PSUM_W-1:0] e_psum  [32];
    logic [PSUM_W-1:0] psum    [32];

    task automatic load_weights();
        logic [31:0] v;
        logic [6:0]  wa [16];
        logic [23:0] wd [96];
        for (k = 0; k < n_wa; k = k + 1) begin r = $fscanf(fd, "%h", v); wa[k] = v[6:0]; end
        for (k = 0; k < n_wd; k = k + 1) begin r = $fscanf(fd, "%h", v); wd[k] = v[23:0]; end
        for (k = 0; k < 96; k = k + 1) begin
            wa_we = k < n_wa; wa_waddr = k[3:0]; wa_wdata = wa[k % 16];
            wd_we = k < n_wd; wd_waddr = k[6:0]; wd_wdata = wd[k];
            if (k < n_wa || k < n_wd) begin
                @(posedge clk); #1;
                load_cycles = load_cycles + 1;
            end
        end
        {wa_we, wd_we} = 0;
    endtask

    task automatic read_window();
        logic [31:0] v0, v1, v2;
        for (k = 0; k < n_ia; k = k + 1) begin r = $fscanf(fd, "%h", v0); q_ia[k] = v0[3:0]; end
        for (k = 0; k < n_id; k = k + 1) begin r = $fscanf(fd, "%h", v0); q_id[k] = v0[11:0]; end
        for (k = 0; k < n_ops; k = k + 1) begin
            r = $fscanf(fd, "%h", v0);
            e_iact[k] = v0[DATA_W-1:0];
            for (i = 0; i < LANES; i = i + 1) begin
                r = $fscanf(fd, " %h %h %h", v0, v1, v2);
                e_row[k][i]   = v0[ROW_W-1:0];
                e_wght[k][i]  = v1[DATA_W-1:0];
                e_gated[k][i] = v2[0];
            end
        end
        r = $fscanf(fd, " %c", tag);
        for (k = 0; k < c_m0; k = k + 1) begin r = $fscanf(fd, " %h", v0); e_psum[k] = v0[PSUM_W-1:0]; end
    endtask

    // full reload: iact addr + data SPads written in parallel, one entry per cycle
    task automatic load_iacts();
        for (k = 0; k < n_ia || k < n_id; k = k + 1) begin
            ia_we = k < n_ia; ia_waddr = k[3:0]; ia_wdata = q_ia[k % 16];
            id_we = k < n_id; id_waddr = k[3:0]; id_wdata = q_id[k % 16];
            @(posedge clk); #1;
            load_cycles = load_cycles + 1;
        end
        {ia_we, id_we} = 0;
    endtask

    // behavioural stages 6-7: psum[row] += iact * weight (20b wrap)
    task automatic mac_model();
        integer l;
        logic signed [9:0]  xv;
        logic signed [7:0]  wv;
        for (l = 0; l < LANES; l = l + 1)
            if (!mac_gated[l]) begin
                xv = c_signed ? {{2{mac_iact[7]}}, mac_iact} : {2'b00, mac_iact};
                wv = mac_wght[l*DATA_W +: DATA_W];
                if (mac_row[l*ROW_W +: ROW_W] >= c_m0) begin
                    n_err = n_err + 1;
                    $display("  row %0d win: ungated lane %0d row %0d >= M0 %0d", n_rows, l,
                             mac_row[l*ROW_W +: ROW_W], c_m0);
                end else
                    psum[mac_row[l*ROW_W +: ROW_W]] = psum[mac_row[l*ROW_W +: ROW_W]] + PSUM_W'(xv * wv);
            end
    endtask

    integer got, wd_cycles, wd_limit, n_done;
    logic   timed_out;
    integer mode;

    task automatic run_window();
        integer l;
        got = 0; n_done = 0; wd_cycles = 0; timed_out = 0;
        wd_limit = 16 * (n_ops + 16 * c_n_segment) + 64;
        for (k = 0; k < 32; k = k + 1) psum[k] = 0;

        win_enable = 1;
        @(negedge clk);
        while (!win_ready && !timed_out) begin
            @(posedge clk); @(negedge clk);
            wd_cycles = wd_cycles + 1;
            if (wd_cycles > wd_limit) timed_out = 1;
        end
        @(posedge clk); #1;
        win_enable = 0;
        compute_cycles = compute_cycles + 1;

        while ((got < n_ops || n_done == 0) && !timed_out) begin
            @(negedge clk);
            mac_ready = (mode == 1) ? ($urandom % 4 != 0) : 1'b1;
            #1;
            if (win_done) n_done = n_done + 1;
            if (mac_enable && mac_ready) begin
                if (got >= n_ops) begin
                    n_err = n_err + 1;
                    $display("  row %0d window %0d: extra MAC beat", n_rows, n_win);
                end else begin
                    if (mac_iact !== e_iact[got]) n_err = n_err + 1;
                    for (l = 0; l < LANES; l = l + 1)
                        if (mac_row[l*ROW_W +: ROW_W]    !== e_row[got][l]  ||
                            mac_wght[l*DATA_W +: DATA_W] !== e_wght[got][l] ||
                            mac_gated[l]                 !== e_gated[got][l]) begin
                            n_err = n_err + 1;
                            if (n_err <= 10)
                                $display("  row %0d window %0d beat %0d lane %0d mismatch",
                                         n_rows, n_win, got, l);
                        end
                    mac_model();
                end
                got = got + 1;
            end
            @(posedge clk);
            compute_cycles = compute_cycles + 1;
            wd_cycles = wd_cycles + 1;
            if (wd_cycles > wd_limit) timed_out = 1;
        end
        if (timed_out) begin
            n_err = n_err + 1;
            $display("  row %0d window %0d: TIMEOUT (%0d/%0d beats)", n_rows, n_win, got, n_ops);
            win_enable = 0; rst_n = 0;
            repeat (2) @(posedge clk);
            #1 rst_n = 1;
        end
        #1 mac_ready = 1;

        // psum check against conv1d
        for (k = 0; k < c_m0; k = k + 1) begin
            n_psum_checked = n_psum_checked + 1;
            if (psum[k] !== e_psum[k]) begin
                n_err = n_err + 1;
                if (n_err <= 10)
                    $display("  row %0d window %0d psum[%0d]: got %h exp %h", n_rows, n_win, k,
                             psum[k], e_psum[k]);
            end
        end
    endtask

    // ------------------------------------------------------------------ main
    initial begin
        n_rows = 0; n_win = 0; n_ops_total = 0; n_err = 0; n_psum_checked = 0;
        load_cycles = 0; compute_cycles = 0;
        {ia_we, id_we, wa_we, wd_we} = 0;
        win_enable = 0; mac_ready = 1;
        {iact_sparse_en, wght_sparse_en} = 2'b11;
        {sw_newest, sw_tail, sw_full, wpkt_n_segment, wpkt_n_entry,
         cfg_m0, cfg_c0u, cfg_c0s, cfg_n_segment} = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = "build/pe_conv1d_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/pe_control.py)", vec_file);
            $finish;
        end

        repeat (3) @(posedge clk);
        #1 rst_n = 1;

        while (!$feof(fd)) begin
            r = $fscanf(fd, " %c %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h", tag,
                        c_c0, c_u, c_s, c_m0, c_E, c_signed, c_wsp, c_wnc, c_w_n_entry, c_wdcw,
                        c_c0u, c_c0s, c_n_segment, n_wa, n_wd);
            if (r == 16 && tag == "R") begin
                // weights: once per row
                load_weights();
                wght_sparse_en = c_wsp; wpkt_n_segment = c_wnc; wpkt_n_entry = c_w_n_entry;
                cfg_m0 = c_m0;
                // dense weights: entries per column come from cfg_m0 (vector field w_dcw must be ceil(m0 / 2))
                if (!c_wsp && c_wdcw != (c_m0 + 1) / 2) begin
                    $display("ERROR row %0d: dense w_dcw %0d != ceil(m0 / 2), m0 %0d", n_rows, c_wdcw, c_m0);
                    n_err = n_err + 1;
                end
                cfg_c0u = c_c0u; cfg_c0s = c_c0s; cfg_n_segment = c_n_segment;

                for (int e = 0; e < c_E; e = e + 1) begin
                    r = $fscanf(fd, " %c %h %h %h %h %h %h %h", tag, w_isp, w_inc, w_i_n_entry,
                                w_idcw, n_ia, n_id, n_ops);
                    read_window();
                    load_iacts();                           // full reload (v1)
                    iact_sparse_en = w_isp;
                    sw_newest = w_inc - 1; sw_tail = w_i_n_entry % 16;
                    sw_full = 0;
                    if (w_isp && w_inc > 0 && w_i_n_entry - q_ia[w_inc - 1] == 16) sw_full[w_inc - 1] = 1'b1;
                    // dense iacts: entries per segment come from cfg_c0u (vector field i_dcw must match)
                    if (!w_isp && w_idcw != c_c0u) begin
                        $display("ERROR window %0d: dense i_dcw %0d != c0u %0d", n_win, w_idcw, c_c0u);
                        n_err = n_err + 1;
                    end
                    mode = n_win % 2;
                    run_window();
                    n_win = n_win + 1;
                    n_ops_total = n_ops_total + n_ops;
                end
                n_rows = n_rows + 1;
            end
        end
        $fclose(fd);

        $display("  pe_conv1d (stages 1-5 + behavioural MAC): %0d rows, %0d windows, %0d MAC beats, %0d psums",
                 n_rows, n_win, n_ops_total, n_psum_checked);
        $display("  cycles: load %0d, compute %0d (full iact reload per window)",
                 load_cycles, compute_cycles);
        if (n_rows == 0)
            $display("FAIL (no vectors read)");
        else if (n_err == 0)
            $display("PASS (%0d/%0d)", n_psum_checked, n_psum_checked);
        else
            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
