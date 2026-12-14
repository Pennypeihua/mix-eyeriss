`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// top_conv_tb : eyeriss_top (controller + mesh_top, Step 6) against
// golden/command.py. -DROWS / -DCOLS set the mesh (default 1×1).
//
// Per layer: <reset> = 1 on the vector line: reset first. Then shift the
// command in by the scan chain (bit 0 first) while the controller is idle --
// after reset, or after the previous layer's done when <reset> = 0 -- check the
// shift register, pulse start, check that start copied it to the command. From
// then on the TB is only the off-chip side, with random gaps: the iact and bias
// ports offer their whole-layer stream (the GLB takes beats only during its
// write runs); the weight ports are a DMA model (B45) that sends one pass's
// weights per rising edge of weight_req and nothing more; every output port
// takes beats with random ready. The controller decides when anything moves.
// Checks: every output port sends exactly the golden entries in order; when done
// rises every input beat has been taken and every output has come; no
// noc_local sim_error, no GLB read ahead of its write run (sim_stale), no
// same-cycle read / write of one address, no bad length beat (sim_len_error),
// no output beyond the count (controller sim_extra_out), no scan while a layer
// runs and no start with an unloaded command (controller sim_cmd_error), no
// weight beat offered while weight_req is low (glb_cluster sim_wgt_overrun), no
// PE taking a second weight packet before a window used the first (pe_top
// sim_w_overwrite).
// +vec=, +in_pct=, +out_pct=, +timeout= (cycles per layer).
// Mutations of the TB itself (must FAIL): +bad_scan_busy raises scan_en for one
// cycle while layer 0 runs; +bad_no_scan starts layer 0 without scanning;
// +bad_dma_overrun lets the DMA send two passes on the first request.
// The first error prints FAIL and ends the run.
// Generate first:  python golden/command.py
// -----------------------------------------------------------------------------

`ifndef ROWS
  `define ROWS 1
`endif
`ifndef COLS
  `define COLS 1
`endif
// Stream and pass limits of the TB arrays (testbench only, 2026-12-14): the
// defaults fit the Step 4-6 vectors; a real layer (golden/mapper.py) compiles
// with larger ones, e.g. -DMAX_BEATS=32768 -DMAX_PASSES=1024.
`ifndef MAX_BEATS
  `define MAX_BEATS 1024
`endif
`ifndef MAX_PASSES
  `define MAX_PASSES 64
`endif

module top_conv_tb;

    localparam NC = `ROWS * `COLS, NI = 10, MAX = `MAX_BEATS, CMD_W = 52 + NC * 37;   // scan length: layer 52b (P 9b, B53)

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    logic scan_en = 1'b0, scan_in = 1'b0, start = 1'b0;
    wire  scan_out, done, weight_req;

    logic [NC*NI-1:0] in_en = '0;
    wire  [NC*NI-1:0] in_rdy;
    logic [39:0]      in_beat [0:NC*NI-1];
    wire  [NC*72-1:0]  oc_iact_data, oc_weight_data;
    wire  [NC*160-1:0] oc_bias_data, oc_psum_data;
    wire  [NC*4-1:0]   oc_psum_en;
    logic [NC*4-1:0]   oc_psum_rdy = '0;
    wire  [NC*3-1:0]   i_rdy, w_rdy, i_en, w_en;
    wire  [NC*4-1:0]   b_rdy, b_en;

    genvar g, gk;
    generate
        for (gk = 0; gk < NC; gk = gk + 1) begin : g_k
            for (g = 0; g < 3; g = g + 1) begin : g_in3
                assign oc_iact_data[gk*72 + g*24 +: 24]   = in_beat[gk*NI + g][23:0];
                assign oc_weight_data[gk*72 + g*24 +: 24] = in_beat[gk*NI + 3 + g][23:0];
                assign in_rdy[gk*NI + g]     = i_rdy[gk*3 + g];
                assign in_rdy[gk*NI + 3 + g] = w_rdy[gk*3 + g];
                assign i_en[gk*3 + g] = in_en[gk*NI + g];
                assign w_en[gk*3 + g] = in_en[gk*NI + 3 + g];
            end
            for (g = 0; g < 4; g = g + 1) begin : g_in4
                assign oc_bias_data[gk*160 + g*40 +: 40] = in_beat[gk*NI + 6 + g];
                assign in_rdy[gk*NI + 6 + g] = b_rdy[gk*4 + g];
                assign b_en[gk*4 + g] = in_en[gk*NI + 6 + g];
            end
        end
    endgenerate

    eyeriss_top #(.ROWS(`ROWS), .COLS(`COLS)) dut (
        .clk(clk), .rst_n(rst_n), .scan_en(scan_en), .scan_in(scan_in), .scan_out(scan_out),
        .start(start), .done(done), .weight_req(weight_req),
        .oc_iact_enable(i_en), .oc_iact_ready(i_rdy), .oc_iact_data(oc_iact_data),
        .oc_weight_enable(w_en), .oc_weight_ready(w_rdy), .oc_weight_data(oc_weight_data),
        .oc_bias_enable(b_en), .oc_bias_ready(b_rdy), .oc_bias_data(oc_bias_data),
        .oc_psum_enable(oc_psum_en), .oc_psum_ready(oc_psum_rdy), .oc_psum_data(oc_psum_data));

    // ------------------------------------------------------------- monitors
    wire [NC*4-1:0] stale, p_col;
    wire [NC*3-1:0] i_col, len_err;
    wire [NC-1:0]   l_err;
    generate
        for (gk = 0; gk < NC; gk = gk + 1) begin : g_mon
            for (g = 0; g < 4; g = g + 1) begin : g_ps
                assign stale[gk*4 + g] = dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_psum[g].u_bank.sim_stale;
                assign p_col[gk*4 + g] = dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_psum[g].u_bank.u_mem.re &&
                                         dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_psum[g].u_bank.u_mem.we &&
                                         dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_psum[g].u_bank.u_mem.raddr ==
                                         dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_psum[g].u_bank.u_mem.waddr;
            end
            for (g = 0; g < 3; g = g + 1) begin : g_is
                assign i_col[gk*3 + g] = dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_iact[g].u_bank.u_mem.re &&
                                         dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_iact[g].u_bank.u_mem.we &&
                                         dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_iact[g].u_bank.u_mem.raddr ==
                                         dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_iact[g].u_bank.u_mem.waddr;
                assign len_err[gk*3 + g] = dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.g_iact[g].u_bank.sim_len_error;
            end
            assign l_err[gk] = dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_local_iact.sim_error === 1'b1 ||
                               dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_local_wght[0].u_local.sim_error === 1'b1 ||
                               dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_local_wght[1].u_local.sim_error === 1'b1 ||
                               dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_local_wght[2].u_local.sim_error === 1'b1;
        end
    endgenerate

    // ------------------------------------------------------------- streams
    string  vec_file;
    integer fd, r, n_checked = 0, n_layers = 0, n_out = 0, n_cycles = 0;
    logic [7:0] tag;
    logic [CMD_W-1:0] cmd;

    logic [39:0] i_mem [0:NC*NI-1][0:MAX-1];
    integer i_n [0:NC*NI-1], i_ptr [0:NC*NI-1];
    logic [NC*NI-1:0] i_fire;
    logic [39:0] o_mem [0:NC*4-1][0:MAX-1];
    integer o_n [0:NC*4-1], o_ptr [0:NC*4-1];
    integer in_pct = 75, out_pct = 60, timeout_cycles = 100000;
    logic   bad_scan_busy = 1'b0, bad_no_scan = 1'b0, bad_dma_overrun = 1'b0;
    // DMA model for the weight ports: per-pass chunk sizes, beats it may send
    integer w_ck [0:NC*NI-1][0:`MAX_PASSES-1], w_nck [0:NC*NI-1], w_lim [0:NC*NI-1], w_pass;
    logic   req_d;
    wire [NC-1:0] w_over;
    wire [NC*12-1:0] w_ovw;
    generate
        for (gk = 0; gk < NC; gk = gk + 1) begin : g_wo
            assign w_over[gk] = dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.u_glb.sim_wgt_overrun === 1'b1;
            for (g = 0; g < 12; g = g + 1) begin : g_wov
                assign w_ovw[gk*12 + g] = dut.u_mesh.g_r[gk / `COLS].g_c[gk % `COLS].u_cl.g_row[g/4].g_col[g%4].u_pe.sim_w_overwrite === 1'b1;
            end
        end
    endgenerate

    task automatic dma_grant(input integer n_pass);     // let every weight port send n_pass more passes
        integer s, q;
        for (s = 0; s < NC*NI; s = s + 1)
            if (s % NI >= 3 && s % NI < 6)
                for (q = w_pass; q < w_pass + n_pass && q < w_nck[s]; q = q + 1) w_lim[s] = w_lim[s] + w_ck[s][q];
        w_pass = w_pass + n_pass;
    endtask

    task automatic fail(input string msg);
        $display("ERROR t=%0t layer %0d: %s", $time, n_layers, msg);
        $display("FAIL (1 errors)");
        $finish;
    endtask

    integer rl_n;                       // read_list result (vvp: no array element as a task output)
    task automatic read_list(input integer s, input logic is_out);
        integer k, n;
        logic [39:0] v;
        r = $fscanf(fd, " %h", n);
        rl_n = n;
        if (n > MAX) fail("stream longer than MAX");
        for (k = 0; k < n; k = k + 1) begin
            r = $fscanf(fd, " %h", v);
            if (is_out) o_mem[s][k] = v; else i_mem[s][k] = v;
        end
    endtask

    task automatic run_layer();
        integer ncl, nb, T, P, rs, s, k, cyc;
        integer nck, ck;
        logic all_in;
        r = $fscanf(fd, " %h %h %h %h %h", ncl, nb, T, P, rs);
        if (ncl != NC || nb != CMD_W) fail($sformatf("vectors for %0d clusters / %0d bits, mesh has %0d / %0d", ncl, nb, NC, CMD_W));
        r = $fscanf(fd, " %c", tag);
        if (tag != "C") fail("bad vector file (C)");
        r = $fscanf(fd, " %h", cmd);
        for (s = 0; s < NC*NI; s = s + 1) begin
            read_list(s, 1'b0); i_n[s] = rl_n; i_ptr[s] = 0;
            w_lim[s] = (s % NI >= 3 && s % NI < 6) ? 0 : i_n[s];
            if (s % NI >= 3 && s % NI < 6) begin            // per-pass chunk sizes
                r = $fscanf(fd, " %h", nck);
                if (nck > `MAX_PASSES) fail($sformatf("%0d passes, more than MAX_PASSES = %0d", nck, `MAX_PASSES));
                w_nck[s] = nck;
                for (k = 0; k < nck; k = k + 1) begin r = $fscanf(fd, " %h", ck); w_ck[s][k] = ck; end
            end
        end
        w_pass = 0;
        req_d = 1'b0;
        for (s = 0; s < NC*4; s = s + 1)  begin read_list(s, 1'b1); o_n[s] = rl_n; o_ptr[s] = 0; end

        @(negedge clk);
        if (rs) begin
            rst_n = 1'b0;
            repeat (2) @(negedge clk);
            rst_n = 1'b1;
            @(negedge clk);
        end
        if (!(bad_no_scan && n_layers == 0)) begin
            for (k = 0; k < CMD_W; k = k + 1) begin
                scan_en = 1'b1;
                scan_in = cmd[k];
                #1;
                if (dut.u_ctrl.sim_cmd_error === 1'b1) fail("scan while the controller runs");
                @(negedge clk);
            end
            scan_en = 1'b0;
            n_checked = n_checked + 1;
            if (dut.u_ctrl.cmd_sh !== cmd) fail("scan register differs from the scanned command");
        end
        @(negedge clk);
        start = 1'b1;
        #1;
        if (dut.u_ctrl.sim_cmd_error === 1'b1) fail("start with an unloaded command (X)");
        @(negedge clk);
        start = 1'b0;
        if (!bad_no_scan && dut.u_ctrl.cmd !== cmd) fail("start did not copy the scanned command");

        cyc = 0;
        i_fire = '0;
        while (!done) begin
            for (s = 0; s < NC*NI; s = s + 1) begin
                if (i_fire[s]) begin i_ptr[s] = i_ptr[s] + 1; in_en[s] = 1'b0; end
                if (i_ptr[s] >= w_lim[s])                    // weight: only what was asked for
                    in_en[s] = 1'b0;
                else if (!in_en[s])
                    in_en[s] = $urandom_range(99) < in_pct;
                in_beat[s] = in_en[s] ? i_mem[s][i_ptr[s]] : {$urandom, $urandom};
            end
            for (s = 0; s < NC*4; s = s + 1)
                if (!oc_psum_rdy[s] || oc_psum_en[s]) oc_psum_rdy[s] = $urandom_range(99) < out_pct;
            if (weight_req && !req_d) dma_grant(bad_dma_overrun && w_pass == 0 ? 2 : 1);   // DMA: a new request
            req_d = weight_req;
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
            if (|len_err) fail($sformatf("bad iact length beat (%b)", len_err));
            if (|w_over) fail($sformatf("DMA offers weights beyond the request (clusters %b)", w_over));
            if (|w_ovw) fail("a PE took a second weight packet before using the first (DMA sent more than asked)");
            if (dut.u_ctrl.sim_extra_out) fail("output beyond the count of its bank");
            scan_en = bad_scan_busy && n_layers == 0 && cyc == 50;
            #0;
            if (dut.u_ctrl.sim_cmd_error === 1'b1) fail("scan_en while the controller runs");
            @(posedge clk);
            #1;
            if (|l_err) fail($sformatf("noc_local sim_error (clusters %b)", l_err));
            cyc = cyc + 1;
            n_cycles = n_cycles + 1;
            if (cyc > timeout_cycles) fail($sformatf("timeout: done not reached, controller state %0d tile %0d pass %0d",
                                                     dut.u_ctrl.state, dut.u_ctrl.tile, dut.u_ctrl.pass));
            @(negedge clk);
        end
        for (s = 0; s < NC*NI; s = s + 1) if (i_fire[s]) begin i_ptr[s] = i_ptr[s] + 1; in_en[s] = 1'b0; end
        in_en = '0;
        n_checked = n_checked + 1;
        for (s = 0; s < NC*4; s = s + 1)
            if (o_ptr[s] != o_n[s]) fail($sformatf("done with cluster %0d bank %0d at %0d outputs, expected %0d", s / 4, s % 4, o_ptr[s], o_n[s]));
        for (s = 0; s < NC*NI; s = s + 1)
            if (i_ptr[s] != i_n[s]) fail($sformatf("done with cluster %0d input %0d at %0d of %0d beats", s / NI, s % NI, i_ptr[s], i_n[s]));
        $display("layer %0d: T=%0d P=%0d, %0d cycles", n_layers, T, P, cyc);
        n_layers = n_layers + 1;
    endtask

    initial begin
        for (int s = 0; s < NC*NI; s = s + 1) in_beat[s] = '0;
        if (!$value$plusargs("vec=%s", vec_file)) vec_file = "build/top_1x1_vectors.hex";
        if ($value$plusargs("in_pct=%d", in_pct)) ;
        if ($value$plusargs("out_pct=%d", out_pct)) ;
        if ($value$plusargs("timeout=%d", timeout_cycles)) ;
        bad_scan_busy = $test$plusargs("bad_scan_busy");
        bad_no_scan = $test$plusargs("bad_no_scan");
        bad_dma_overrun = $test$plusargs("bad_dma_overrun");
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
