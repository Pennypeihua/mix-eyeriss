`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_control_tb : pe_control (stages 1-5) + the four real CSC SPads, checked
// against golden/pe_control.py
//
// Per case: load the SPads through their write ports, start one window,
// collect the MAC-side beats in order, then wait for win_done.
// Back-pressure pattern rotates per case: 0 = mac_ready always 1,
// 1 = mac_ready random 75 %.
// Each case also sets the iact sliding-window state (head / newest / tail / full /
// dbase): full-reload windows start at address index 0, the sliding-row cases use the
// buffer as golden/pe_load.py IactSlidingWindow leaves it (head != 0, wrapping ranges,
// full segments, dense dbase != 0).
//
// Vector file format: see golden/pe_control.py (write_rtl_vectors).
// Generate first:  python golden/pe_control.py
// Override path:   vvp build/pe_control_tb +vec=<file>
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_control_tb;

    localparam ROW_W = `ROW_W, DATA_W = `DATA_W, PAIR_W = `PAIR_W, LANES = `SIMD;
    localparam MAX_Q = 4096;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    // config
    logic       iact_sparse_en, wght_sparse_en;
    // iact sliding-window state (pe_control's sw_* inputs), set per case from the vectors
    logic [3:0] sw_head, sw_newest, sw_tail, sw_dense_base;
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
    integer n_cases, n_ops_total, n_err, mode;
    logic [7:0] tag;
    integer c_isp, c_inc, c_i_n_entry, c_idcw, c_wsp, c_wnc, c_w_n_entry, c_wdcw, c_c0u, c_c0s, c_n_segment, c_m0;
    integer n_ia, n_id, n_wa, n_wd, n_ops;
    integer c_head, c_newest, c_tail, c_full, c_dbase;

    logic [3:0]  q_ia [16];
    logic [11:0] q_id [16];
    logic [6:0]  q_wa [16];
    logic [23:0] q_wd [96];
    logic [DATA_W-1:0] e_iact  [MAX_Q];
    logic [ROW_W-1:0]  e_row   [MAX_Q][LANES];
    logic [DATA_W-1:0] e_wght  [MAX_Q][LANES];
    logic              e_gated [MAX_Q][LANES];

    task automatic read_case();
        logic [31:0] v0, v1, v2;
        for (k = 0; k < n_ia; k = k + 1) r = $fscanf(fd, "%h", q_ia[k]);
        for (k = 0; k < n_id; k = k + 1) r = $fscanf(fd, "%h", q_id[k]);
        for (k = 0; k < n_wa; k = k + 1) r = $fscanf(fd, "%h", q_wa[k]);
        for (k = 0; k < n_wd; k = k + 1) r = $fscanf(fd, "%h", q_wd[k]);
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
    endtask

    task automatic load_spads();
        for (k = 0; k < 96; k = k + 1) begin
            ia_we = k < n_ia; ia_waddr = k[3:0]; ia_wdata = q_ia[k % 16];
            id_we = k < n_id; id_waddr = k[3:0]; id_wdata = q_id[k % 16];
            wa_we = k < n_wa; wa_waddr = k[3:0]; wa_wdata = q_wa[k % 16];
            wd_we = k < n_wd; wd_waddr = k[6:0]; wd_wdata = q_wd[k];
            @(posedge clk); #1;
        end
        {ia_we, id_we, wa_we, wd_we} = 0;
    endtask

    // --------------------------------------------------------------- monitor
    integer got, wd_cycles, wd_limit, n_done, cyc_start, cyc_end;
    logic   timed_out;

    task automatic run_window();
        integer l;
        got = 0; n_done = 0; wd_cycles = 0; timed_out = 0;
        wd_limit = 16 * (n_ops + 16 * c_n_segment) + 64;

        // start (win_ready sampled at negedge)
        win_enable = 1;
        @(negedge clk);
        while (!win_ready && !timed_out) begin
            @(posedge clk); @(negedge clk);
            wd_cycles = wd_cycles + 1;
            if (wd_cycles > wd_limit) begin
                timed_out = 1;
                n_err = n_err + 1;
                $display("  case %0d: TIMEOUT waiting for win_ready", n_cases);
            end
        end
        @(posedge clk); #1;
        win_enable = 0;
        cyc_start = $time;

        while ((got < n_ops || n_done == 0) && !timed_out) begin
            @(negedge clk);
            mac_ready = (mode == 1) ? ($urandom % 4 != 0) : 1'b1;
            #1;
            if (win_done) begin
                n_done = n_done + 1;
                cyc_end = $time;
                if (got != n_ops) begin
                    n_err = n_err + 1;
                    $display("  case %0d: win_done after %0d/%0d beats", n_cases, got, n_ops);
                end
            end
            if (mac_enable && mac_ready) begin
                if (got >= n_ops) begin
                    n_err = n_err + 1;
                    $display("  case %0d: extra MAC beat", n_cases);
                end else begin
                    if (mac_iact !== e_iact[got]) begin
                        n_err = n_err + 1;
                        if (n_err <= 10)
                            $display("  case %0d beat %0d: iact got %h exp %h",
                                     n_cases, got, mac_iact, e_iact[got]);
                    end
                    for (l = 0; l < LANES; l = l + 1)
                        if (mac_row[l*ROW_W +: ROW_W]    !== e_row[got][l]  ||
                            mac_wght[l*DATA_W +: DATA_W] !== e_wght[got][l] ||
                            mac_gated[l]                 !== e_gated[got][l]) begin
                            n_err = n_err + 1;
                            if (n_err <= 10)
                                $display("  case %0d beat %0d lane %0d: row/w/gated got %0d/%h/%b exp %0d/%h/%b",
                                         n_cases, got, l, mac_row[l*ROW_W +: ROW_W],
                                         mac_wght[l*DATA_W +: DATA_W], mac_gated[l],
                                         e_row[got][l], e_wght[got][l], e_gated[got][l]);
                        end
                end
                got = got + 1;
            end
            @(posedge clk);
            wd_cycles = wd_cycles + 1;
            if (wd_cycles > wd_limit) begin
                timed_out = 1;
                n_err = n_err + 1;
                $display("  case %0d: TIMEOUT (%0d/%0d beats, done=%0d)", n_cases, got, n_ops, n_done);
            end
        end
        // a hung window: reset the DUT so the remaining cases still run
        if (timed_out) begin
            win_enable = 0;
            rst_n = 0;
            repeat (2) @(posedge clk);
            #1 rst_n = 1;
        end
        // win_done must be a single pulse and nothing may follow it
        else repeat (4) begin
            @(negedge clk);
            if (win_done || mac_enable) begin
                n_err = n_err + 1;
                $display("  case %0d: activity after win_done", n_cases);
            end
        end
        #1 mac_ready = 1;
    endtask

    // ------------------------------------------------------------------ main
    integer total_cycles, total_full_ops;

    initial begin
        n_cases = 0; n_ops_total = 0; n_err = 0; total_cycles = 0; total_full_ops = 0;
        {ia_we, id_we, wa_we, wd_we} = 0;
        win_enable = 0; mac_ready = 1;
        {iact_sparse_en, wght_sparse_en} = 2'b11;
        {sw_head, sw_newest, sw_tail, sw_dense_base, sw_full, wpkt_n_segment, wpkt_n_entry,
         cfg_m0, cfg_c0u, cfg_c0s, cfg_n_segment} = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = "build/pe_control_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/pe_control.py)", vec_file);
            $finish;
        end

        repeat (3) @(posedge clk);
        #1 rst_n = 1;

        while (!$feof(fd)) begin
            r = $fscanf(fd, " %c %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h", tag,
                        c_isp, c_inc, c_i_n_entry, c_idcw, c_wsp, c_wnc, c_w_n_entry, c_wdcw,
                        c_c0u, c_c0s, c_n_segment, n_ia, n_id, n_wa, n_wd, n_ops,
                        c_head, c_newest, c_tail, c_full, c_dbase, c_m0);
            if (r == 23 && tag == "C") begin
                read_case();
                load_spads();
                iact_sparse_en = c_isp;
                sw_head = c_head; sw_newest = c_newest; sw_tail = c_tail;
                sw_full = c_full; sw_dense_base = c_dbase;
                // dense iacts: entries per segment come from cfg_c0u (vector field i_dcw must match)
                if (!c_isp && c_idcw != c_c0u) begin
                    $display("ERROR case %0d: dense i_dcw %0d != c0u %0d", n_cases, c_idcw, c_c0u);
                    n_err = n_err + 1;
                end
                wght_sparse_en = c_wsp; wpkt_n_segment = c_wnc; wpkt_n_entry = c_w_n_entry;
                cfg_m0 = c_m0;
                // dense weights: entries per column come from cfg_m0 (vector field w_dcw must be ceil(m0 / 2))
                if (!c_wsp && c_wdcw != (c_m0 + 1) / 2) begin
                    $display("ERROR case %0d: dense w_dcw %0d != ceil(m0 / 2), m0 %0d", n_cases, c_wdcw, c_m0);
                    n_err = n_err + 1;
                end
                cfg_c0u = c_c0u; cfg_c0s = c_c0s; cfg_n_segment = c_n_segment;
                mode = n_cases % 2;
                run_window();
                if (mode == 0 && !timed_out) begin
                    total_cycles   = total_cycles + (cyc_end - cyc_start) / 10;
                    total_full_ops = total_full_ops + n_ops;
                end
                n_cases = n_cases + 1;
                n_ops_total = n_ops_total + n_ops;
            end
        end
        $fclose(fd);

        $display("  pe_control stages 1-5: %0d windows, %0d MAC beats", n_cases, n_ops_total);
        $display("  full-speed windows: %0d MAC beats in %0d cycles", total_full_ops, total_cycles);
        if (n_cases == 0)
            $display("FAIL (no vectors read)");
        else if (n_err == 0)
            $display("PASS (%0d/%0d)", n_ops_total, n_ops_total);
        else
            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
