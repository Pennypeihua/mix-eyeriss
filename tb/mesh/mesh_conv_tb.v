`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// mesh_conv_tb : mesh_top (2×1 by default) against golden/mesh.py. The TB is
// the controller (B32), for every cluster at once:
//   bias      psum write run 0 on the clusters that read a bias
//   per pass  weights in (wait until the used PEs loaded them), iacts into the
//             iact banks, then psum read runs (+ write runs unless the last
//             pass) and iact read runs together; wait until the psums are back
//             in the banks, or (last pass) every output has come out off-chip
// Checks: every cluster's off-chip outputs equal the golden entries in order;
// no noc_local sim_error; no GLB read ahead of its write run, or same-cycle
// read / write of one address. Random gaps on the off-chip side.
// STATS (U16): mean cycles per used PE while the iacts of a pass are read and
// computed -- compute (RUN + DRAIN), output (OUT), iact wait, other. They read
// every PE's state each cycle; +no_stats turns them off to save simulation time.
// The first error prints FAIL and ends the run.
// Generate first:  python golden/mesh.py
// -----------------------------------------------------------------------------

`include "defines.vh"

`ifndef ROWS
  `define ROWS 2
`endif
`ifndef COLS
  `define COLS 1
`endif

module mesh_conv_tb;

    localparam NC = `ROWS * `COLS, CFG_W = 36, MAX = 512;
    localparam PASS_W = 9;                  // P field width (B53)
    localparam NI = 10;                     // per cluster: 0-2 iact, 3-5 weight, 6-9 bias

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    logic [NC*3*CFG_W-1:0] cfg_iact_wr = '0, cfg_iact_rd = '0;
    logic [NC*4*CFG_W-1:0] cfg_psum_wr = '0, cfg_psum_rd = '0;
    logic [NC*3-1:0]  iact_wr_start = '0, iact_rd_start = '0;
    logic [NC*4-1:0]  psum_wr_start = '0, psum_rd_start = '0, bias_en = '0;
    logic [NC*4*PASS_W-1:0] passes = '0;
    wire  [NC*3-1:0]  iact_wr_busy, iact_rd_busy;
    wire  [NC*4-1:0]  psum_wr_busy, psum_rd_busy;

    logic [NC*NI-1:0] in_en = '0;
    wire  [NC*NI-1:0] in_rdy;
    logic [39:0]      in_beat [0:NC*NI-1];
    wire  [NC*72-1:0]  oc_iact_data, oc_weight_data;
    wire  [NC*160-1:0] oc_bias_data, oc_psum_data;
    wire  [NC*4-1:0]   oc_psum_en;
    logic [NC*4-1:0]   oc_psum_rdy = '0;
    wire  [NC*3-1:0]   i_rdy, w_rdy;
    wire  [NC*4-1:0]   b_rdy;

    logic [NC*6-1:0]   iact_mode = '0;
    logic [NC*3-1:0]   wght_mode = '0;
    logic [NC*8-1:0]   psum_mode = '0;
    logic [NC*24-1:0]  listen = '0;
    logic [NC*8-1:0]   chain = '0;
    logic [NC*12-1:0]  pe_isp = '0, pe_wsp = '0, pe_sgn = '0;
    logic [NC*60-1:0]  pe_c0u = '0, pe_c0s = '0;
    logic [NC*48-1:0]  pe_n_segment = '0;
    logic [NC*72-1:0]  pe_m0 = '0;
    logic [NC*24-1:0]  pe_mode = '0;

    genvar g, gk;
    generate
        for (gk = 0; gk < NC; gk = gk + 1) begin : g_k
            for (g = 0; g < 3; g = g + 1) begin : g_in3
                assign oc_iact_data[gk*72 + g*24 +: 24]   = in_beat[gk*NI + g][23:0];
                assign oc_weight_data[gk*72 + g*24 +: 24] = in_beat[gk*NI + 3 + g][23:0];
                assign in_rdy[gk*NI + g]     = i_rdy[gk*3 + g];
                assign in_rdy[gk*NI + 3 + g] = w_rdy[gk*3 + g];
            end
            for (g = 0; g < 4; g = g + 1) begin : g_in4
                assign oc_bias_data[gk*160 + g*40 +: 40] = in_beat[gk*NI + 6 + g];
                assign in_rdy[gk*NI + 6 + g] = b_rdy[gk*4 + g];
            end
        end
    endgenerate

    wire [NC*3-1:0] i_en, w_en;
    wire [NC*4-1:0] b_en;
    generate
        for (gk = 0; gk < NC; gk = gk + 1) begin : g_en
            assign i_en[gk*3 +: 3] = in_en[gk*NI +: 3];
            assign w_en[gk*3 +: 3] = in_en[gk*NI + 3 +: 3];
            assign b_en[gk*4 +: 4] = in_en[gk*NI + 6 +: 4];
        end
    endgenerate

    mesh_top #(.ROWS(`ROWS), .COLS(`COLS)) dut (
        .clk(clk), .rst_n(rst_n),
        .cfg_iact_bypass({NC*3{1'b0}}), .cfg_iact_wr(cfg_iact_wr), .cfg_iact_wr_start(iact_wr_start),
        .cfg_iact_rd(cfg_iact_rd), .cfg_iact_rd_start(iact_rd_start),
        .iact_wr_busy(iact_wr_busy), .iact_rd_busy(iact_rd_busy),
        .cfg_psum_bypass({NC*4{1'b0}}), .cfg_psum_wr(cfg_psum_wr), .cfg_psum_wr_start(psum_wr_start),
        .cfg_psum_rd(cfg_psum_rd), .cfg_psum_rd_start(psum_rd_start),
        .cfg_psum_passes(passes), .cfg_psum_bias_en(bias_en),
        .psum_wr_busy(psum_wr_busy), .psum_rd_busy(psum_rd_busy),
        .oc_iact_enable(i_en), .oc_iact_ready(i_rdy), .oc_iact_data(oc_iact_data),
        .oc_weight_enable(w_en), .oc_weight_ready(w_rdy), .oc_weight_data(oc_weight_data),
        .oc_bias_enable(b_en), .oc_bias_ready(b_rdy), .oc_bias_data(oc_bias_data),
        .oc_psum_enable(oc_psum_en), .oc_psum_ready(oc_psum_rdy), .oc_psum_data(oc_psum_data),
        .cfg_iact_mode(iact_mode), .cfg_weight_mode(wght_mode), .cfg_psum_mode(psum_mode),
        .cfg_iact_listen(listen), .cfg_chain_len(chain),
        .cfg_pe_iact_sparse(pe_isp), .cfg_pe_wght_sparse(pe_wsp),
        .cfg_pe_c0u(pe_c0u), .cfg_pe_c0s(pe_c0s), .cfg_pe_n_segment(pe_n_segment),
        .cfg_pe_m0(pe_m0), .cfg_pe_mode(pe_mode), .cfg_pe_iact_signed(pe_sgn));

    // ------------------------------------------------------------- monitors
    wire [NC*12-1:0] w_loaded;
    wire [NC*4-1:0]  stale, p_col;
    wire [NC*3-1:0]  i_col;
    wire [NC-1:0]    l_err;
    generate
        for (gk = 0; gk < NC; gk = gk + 1) begin : g_mon
            for (g = 0; g < 12; g = g + 1) begin : g_wl
                assign w_loaded[gk*12 + g] = dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_row[g/4].g_col[g%4].u_pe.w_loaded &&
                                             dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_row[g/4].g_col[g%4].u_pe.w_load_idle;
            end
            for (g = 0; g < 4; g = g + 1) begin : g_ps
                assign stale[gk*4 + g] = dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_psum[g].u_bank.sim_stale;
                assign p_col[gk*4 + g] = dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_psum[g].u_bank.u_mem.re &&
                                         dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_psum[g].u_bank.u_mem.we &&
                                         dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_psum[g].u_bank.u_mem.raddr ==
                                         dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_psum[g].u_bank.u_mem.waddr;
            end
            for (g = 0; g < 3; g = g + 1) begin : g_is
                assign i_col[gk*3 + g] = dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_iact[g].u_bank.u_mem.re &&
                                         dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_iact[g].u_bank.u_mem.we &&
                                         dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_iact[g].u_bank.u_mem.raddr ==
                                         dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_iact[g].u_bank.u_mem.waddr;
            end
            assign l_err[gk] = dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_local_iact.sim_error === 1'b1 ||
                               dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_local_wght[0].u_local.sim_error === 1'b1 ||
                               dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_local_wght[1].u_local.sim_error === 1'b1 ||
                               dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_local_wght[2].u_local.sim_error === 1'b1;
        end
    endgenerate

    // ------------------------------------------------------------- U16 stats
    logic   measure = 1'b0, no_stats = 1'b0;
    integer st_c [0:NC*12-1], st_o [0:NC*12-1], st_w [0:NC*12-1], st_x [0:NC*12-1], st_cycles = 0;
    integer st_w0 [0:NC*12-1];            // iact wait before the PE's first window of the pass (start-up)
    logic [NC*12-1:0] st_started = '0;
    generate
        for (gk = 0; gk < NC; gk = gk + 1) begin : g_st
            for (g = 0; g < 12; g = g + 1) begin : g_pe
                always @(posedge clk) if (measure && !no_stats) begin
                    case (dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_row[g/4].g_col[g%4].u_pe.state)
                        2'd1, 2'd2: begin st_c[gk*12 + g] = st_c[gk*12 + g] + 1; st_started[gk*12 + g] = 1'b1; end
                        2'd3:       st_o[gk*12 + g] = st_o[gk*12 + g] + 1;
                        default:
                            if (!(dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_row[g/4].g_col[g%4].u_pe.i_fresh &&
                                  dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_row[g/4].g_col[g%4].u_pe.sw_live >=
                                  dut.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_row[g/4].g_col[g%4].u_pe.cfg_n_segment))
                            begin
                                st_w[gk*12 + g] = st_w[gk*12 + g] + 1;
                                if (!st_started[gk*12 + g]) st_w0[gk*12 + g] = st_w0[gk*12 + g] + 1;
                            end else
                                st_x[gk*12 + g] = st_x[gk*12 + g] + 1;
                    endcase
                end
            end
        end
    endgenerate
    always @(posedge clk) if (measure && !no_stats) st_cycles = st_cycles + 1;

    task automatic stats_clear();
        for (int p = 0; p < NC*12; p = p + 1) begin st_c[p] = 0; st_o[p] = 0; st_w[p] = 0; st_x[p] = 0; st_w0[p] = 0; end
        st_cycles = 0;
    endtask

    task automatic stats_print();
        integer k, p, c = 0, o = 0, w = 0, x = 0, n = 0, w0 = 0;
        if (!no_stats) begin
        for (k = 0; k < NC; k = k + 1)
            for (p = 0; p < 4 * used_rows[k]; p = p + 1) begin
                c = c + st_c[k*12 + p];  o = o + st_o[k*12 + p];  w = w + st_w[k*12 + p];  x = x + st_x[k*12 + p];
                w0 = w0 + st_w0[k*12 + p];
                n = n + 1;
            end
        if (n == 0) n = 1;
        $display("STATS layer %0d: %0d measured cycles, %0d used PEs, mean compute %0d, output %0d, iact wait %0d (%0d before the first window), other %0d",
                 n_layers, st_cycles, n, c / n, o / n, w / n, w0 / n, x / n);
        end
    endtask

    // ------------------------------------------------------------- streams
    string  vec_file;
    integer fd, r, n_checked = 0, n_layers = 0, n_out = 0, n_cycles = 0;
    logic [7:0] tag;

    logic [39:0] i_mem [0:NC*NI-1][0:MAX-1];
    integer i_n [0:NC*NI-1], i_ptr [0:NC*NI-1];
    logic [NC*NI-1:0] i_fire;
    logic [39:0] o_mem [0:NC*4-1][0:MAX-1];
    integer o_n [0:NC*4-1], o_ptr [0:NC*4-1];
    integer used_rows [0:NC-1], do_bias [0:NC-1], psum_rd [0:NC-1], psum_wr [0:NC-1];
    integer in_pct = 75, out_pct = 60;
    integer timeout_cycles = 20000;      // per wait; +timeout=N (8×2: a layer takes ~500 cycles)

    task automatic fail(input string msg);
        $display("ERROR t=%0t layer %0d: %s", $time, n_layers, msg);
        $display("FAIL (1 errors)");
        $finish;
    endtask

    task automatic read_stream(input integer s);
        integer k;
        logic [39:0] v;
        r = $fscanf(fd, " %h", i_n[s]);
        for (k = 0; k < i_n[s]; k = k + 1) begin r = $fscanf(fd, " %h", v); i_mem[s][k] = v; end
        i_ptr[s] = 0;
    endtask

    function automatic [CFG_W-1:0] agen(input integer base, input integer len);
        agen = {8'd1, 9'd0, 10'(len), 9'(base)};                  // {repeat, stride, len, base}
    endfunction

    function automatic logic pes_loaded();
        pes_loaded = 1'b1;
        for (int k = 0; k < NC; k = k + 1)
            for (int p = 0; p < 4 * used_rows[k]; p = p + 1)
                if (!w_loaded[k*12 + p]) pes_loaded = 1'b0;
    endfunction

    // conditions: 1 psum write runs done   2 used PEs loaded their weights
    //             3 iact write runs done   4 psum runs done   5 outputs out, reads done
    task automatic run(input integer kinds, input integer cond);   // kinds: bit 0 iact, 1 weight, 2 bias
        integer s, cyc, idle;
        logic done, act;
        cyc = 0;
        idle = 0;
        i_fire = '0;
        while (idle < 3) begin
            @(negedge clk);
            iact_wr_start = '0;  iact_rd_start = '0;  psum_wr_start = '0;  psum_rd_start = '0;
            for (s = 0; s < NC*NI; s = s + 1) begin
                act = (s % NI < 3) ? kinds[0] : (s % NI < 6) ? kinds[1] : kinds[2];
                if (i_fire[s]) begin i_ptr[s] = i_ptr[s] + 1; in_en[s] = 1'b0; end
                if (!act || i_ptr[s] >= i_n[s])
                    in_en[s] = 1'b0;
                else if (!in_en[s])
                    in_en[s] = $urandom_range(99) < in_pct;
                in_beat[s] = in_en[s] ? i_mem[s][i_ptr[s]] : {$urandom, $urandom};
            end
            for (s = 0; s < NC*4; s = s + 1)
                if (!oc_psum_rdy[s] || oc_psum_en[s]) oc_psum_rdy[s] = $urandom_range(99) < out_pct;
            #1;
            n_checked = n_checked + 1;
            i_fire = in_en & in_rdy;
            for (s = 0; s < NC*4; s = s + 1)
                if (oc_psum_en[s] && oc_psum_rdy[s]) begin
                    if (o_ptr[s] >= o_n[s])
                        fail($sformatf("cluster %0d bank %0d: extra output %h", s / 4, s % 4, oc_psum_data[s*40 +: 40]));
                    else if (oc_psum_data[s*40 +: 40] !== o_mem[s][o_ptr[s]])
                        fail($sformatf("cluster %0d bank %0d output %0d: got %h exp %h", s / 4, s % 4, o_ptr[s],
                                       oc_psum_data[s*40 +: 40], o_mem[s][o_ptr[s]]));
                    o_ptr[s] = o_ptr[s] + 1;
                    n_out = n_out + 1;
                end
            if (|stale) fail($sformatf("psum read ahead of its write run (%b)", stale));
            if (|p_col || |i_col) fail("GLB read and write of one address in the same cycle");
            @(posedge clk);
            #1;
            if (|l_err) fail($sformatf("noc_local sim_error (clusters %b)", l_err));
            cyc = cyc + 1;
            n_cycles = n_cycles + 1;
            if (cyc > timeout_cycles) fail($sformatf("timeout waiting for condition %0d", cond));
            done = 1'b1;
            for (s = 0; s < NC*NI; s = s + 1) begin
                act = (s % NI < 3) ? kinds[0] : (s % NI < 6) ? kinds[1] : kinds[2];
                if (act && i_ptr[s] + i_fire[s] < i_n[s]) done = 1'b0;
            end
            case (cond)
                1: if (psum_wr_busy != 0) done = 1'b0;
                2: if (!pes_loaded()) done = 1'b0;
                3: if (iact_wr_busy != 0) done = 1'b0;
                4: if (psum_wr_busy != 0 || psum_rd_busy != 0) done = 1'b0;
                5: begin
                       if (psum_rd_busy != 0) done = 1'b0;
                       for (s = 0; s < NC*4; s = s + 1) if (o_ptr[s] < o_n[s]) done = 1'b0;
                   end
            endcase
            idle = done ? idle + 1 : 0;
        end
        @(negedge clk);
        for (s = 0; s < NC*NI; s = s + 1) if (i_fire[s]) begin i_ptr[s] = i_ptr[s] + 1; in_en[s] = 1'b0; end
        in_en = '0;
    endtask

    task automatic read_cluster(input integer k);
        integer be, db, prd, pwr, entries, R, M, sgn, isp, wsp, idcw, wdcw, c0u, c0s, n_segment, v, p, s;
        r = $fscanf(fd, " %c", tag);
        if (tag != "K") fail("bad vector file (K)");
        r = $fscanf(fd, " %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h", be, db, prd, pwr, entries, R, M,
                    sgn, isp, wsp, idcw, wdcw, c0u, c0s, n_segment);
        for (p = 0; p < 3; p = p + 1) begin r = $fscanf(fd, " %h", v); iact_mode[k*6 + p*2 +: 2] = v[1:0]; end
        for (p = 0; p < 3; p = p + 1) begin r = $fscanf(fd, " %h", v); wght_mode[k*3 + p] = v[0]; end
        for (p = 0; p < 4; p = p + 1) begin r = $fscanf(fd, " %h", v); psum_mode[k*8 + p*2 +: 2] = v[1:0]; end
        for (p = 0; p < 12; p = p + 1) begin r = $fscanf(fd, " %h", v); listen[k*24 + p*2 +: 2] = v[1:0]; end
        for (p = 0; p < 4; p = p + 1)  begin r = $fscanf(fd, " %h", v); chain[k*8 + p*2 +: 2] = v[1:0]; end
        used_rows[k] = R;  do_bias[k] = db;  psum_rd[k] = prd;  psum_wr[k] = pwr;
        // dense iacts: entries per segment come from cfg_c0u (vector field i_dcw must match)
        if (!isp[0] && idcw != c0u) fail($sformatf("cluster %0d: dense i_dcw %0d != c0u %0d", k, idcw, c0u));
        // dense weights: entries per column come from cfg_m0 (vector field w_dcw must be ceil(M / 2))
        if (!wsp[0] && wdcw != (M + 1) / 2) fail($sformatf("cluster %0d: dense w_dcw %0d != ceil(M / 2), M %0d", k, wdcw, M));
        for (p = 0; p < 12; p = p + 1) begin
            pe_isp[k*12 + p] = isp[0];  pe_wsp[k*12 + p] = wsp[0];  pe_sgn[k*12 + p] = sgn[0];
            pe_c0u[k*60 + p*5 +: 5] = c0u[4:0];    pe_c0s[k*60 + p*5 +: 5] = c0s[4:0];
            pe_n_segment[k*48 + p*4 +: 4] = n_segment[3:0];  pe_m0[k*72 + p*6 +: 6] = M[5:0];
            pe_mode[k*24 + p*2 +: 2] = `MODE_INT8;
        end
        for (s = 0; s < 4; s = s + 1) begin
            bias_en[k*4 + s] = be[0];
            cfg_psum_wr[(k*4 + s)*CFG_W +: CFG_W] = agen(0, entries);
            cfg_psum_rd[(k*4 + s)*CFG_W +: CFG_W] = agen(0, entries);
        end
    endtask

    task automatic run_layer();
        integer ncl, P, k, s, q, j;
        logic [39:0] w40;
        r = $fscanf(fd, " %h %h", ncl, P);
        if (ncl != NC) fail("cluster count of the vectors does not match the mesh");
        for (k = 0; k < NC; k = k + 1) read_cluster(k);
        for (k = 0; k < NC; k = k + 1) for (s = 0; s < 4; s = s + 1) passes[(k*4 + s)*PASS_W +: PASS_W] = P[PASS_W-1:0];
        @(negedge clk);  rst_n = 1'b0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;
        for (s = 0; s < NC*NI; s = s + 1) begin i_n[s] = 0; i_ptr[s] = 0; end
        for (s = 0; s < NC*4; s = s + 1) o_ptr[s] = 0;
        stats_clear();

        for (k = 0; k < NC; k = k + 1) for (s = 0; s < 4; s = s + 1) read_stream(k*NI + 6 + s);
        @(negedge clk);
        for (k = 0; k < NC; k = k + 1) if (do_bias[k]) psum_wr_start[k*4 +: 4] = 4'hf;
        run(3'b100, 1);

        for (q = 0; q < P; q = q + 1) begin
            r = $fscanf(fd, " %c", tag);
            if (tag != "Q") fail("bad vector file (Q)");
            for (k = 0; k < NC; k = k + 1)
                for (s = 0; s < 6; s = s + 1) read_stream(k*NI + (s < 3 ? 3 + s : s - 3));
            if (q == P - 1)
                for (s = 0; s < NC*4; s = s + 1) begin
                    r = $fscanf(fd, " %h", o_n[s]);
                    for (j = 0; j < o_n[s]; j = j + 1) begin r = $fscanf(fd, " %h", w40); o_mem[s][j] = w40; end
                end
            run(3'b010, 2);                                          // weights
            for (k = 0; k < NC; k = k + 1)
                for (s = 0; s < 3; s = s + 1) begin
                    cfg_iact_wr[(k*3 + s)*CFG_W +: CFG_W] = agen(0, i_n[k*NI + s]);
                    cfg_iact_rd[(k*3 + s)*CFG_W +: CFG_W] = agen(0, i_n[k*NI + s]);
                end
            @(negedge clk);
            iact_wr_start = {NC*3{1'b1}};
            run(3'b001, 3);                                          // iacts into the banks
            @(negedge clk);
            for (k = 0; k < NC; k = k + 1) begin
                if (psum_rd[k]) psum_rd_start[k*4 +: 4] = 4'hf;
                if (psum_wr[k] && q != P - 1) psum_wr_start[k*4 +: 4] = 4'hf;
            end
            iact_rd_start = {NC*3{1'b1}};
            st_started = '0;
            measure = 1'b1;
            run(3'b000, q == P - 1 ? 5 : 4);
            measure = 1'b0;
        end
        stats_print();
        n_checked = n_checked + 1;
        for (s = 0; s < NC*4; s = s + 1)
            if (o_ptr[s] != o_n[s]) fail($sformatf("cluster %0d bank %0d: %0d outputs, expected %0d", s / 4, s % 4, o_ptr[s], o_n[s]));
        n_layers = n_layers + 1;
    endtask

    initial begin
        for (int s = 0; s < NC*NI; s = s + 1) in_beat[s] = '0;
        if (!$value$plusargs("vec=%s", vec_file)) vec_file = "build/mesh_2x1_vectors.hex";
        if ($value$plusargs("in_pct=%d", in_pct)) ;
        if ($value$plusargs("out_pct=%d", out_pct)) ;
        no_stats = $test$plusargs("no_stats");
        if ($value$plusargs("timeout=%d", timeout_cycles)) ;
        fd = $fopen(vec_file, "r");
        if (fd == 0) fail("cannot open vectors");
        r = $fscanf(fd, " %c", tag);
        while (r == 1 && tag == "L") begin
            run_layer();
            r = $fscanf(fd, " %c", tag);
        end
        if (n_layers == 0) fail("no vectors run");
        $display("%0d layers, %0d output entries, %0d cycles", n_layers, n_out, n_cycles);
        $display("PASS (%0d/%0d)", n_checked, n_checked);
        $finish;
    end

endmodule

`default_nettype wire
