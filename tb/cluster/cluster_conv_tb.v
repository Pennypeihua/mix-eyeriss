`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// cluster_conv_tb : one cluster_top runs whole CONV layers (golden/cluster.py).
// The TB is the controller (Step 4 decision 6): static config, GLB start
// pulses, and the off-chip side (iact, weight and bias streams in, psums out).
//
// Per layer:  reset, config
//   bias      psum write run 0 on all 4 banks, bias streams in
//   per pass  weights in (wait until the used PEs have loaded them)
//             iacts into the iact banks (write runs), then
//             psum read runs (+ write runs unless the last pass) and iact read
//             runs together; wait until the psums are back in the banks, or
//             (last pass) until every output word has come out off-chip
// Checks: off-chip outputs equal conv2d + bias in order; no noc_local
// sim_error; no GLB read ahead of its write run (sim_stale) or same-cycle
// read / write of one address. Random ready on the off-chip outputs, random
// gaps on the inputs. The first error prints FAIL and ends the run.
// Generate first:  python golden/cluster.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module cluster_conv_tb;

    localparam CFG_W = 36, MAX = 512, TIMEOUT = 20000;   // a whole layer takes ~500 cycles

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    // ------------------------------------------------------------- DUT ports
    logic [3*CFG_W-1:0] cfg_iact_wr = '0, cfg_iact_rd = '0;
    logic [4*CFG_W-1:0] cfg_psum_wr = '0, cfg_psum_rd = '0;
    logic [2:0]  iact_wr_start = '0, iact_rd_start = '0;
    logic [3:0]  psum_wr_start = '0, psum_rd_start = '0, bias_en = '0;
    logic [15:0] passes = '0;
    wire  [2:0]  iact_wr_busy, iact_rd_busy;
    wire  [3:0]  psum_wr_busy, psum_rd_busy;

    // in streams: 0-2 iact, 3-5 weight, 6-9 bias
    localparam NI = 10;
    logic [NI-1:0] in_en = '0;
    wire  [NI-1:0] in_rdy;
    logic [39:0]   in_word [0:NI-1];
    wire  [71:0]   oc_iact_data, oc_weight_data;
    wire  [159:0]  oc_bias_data, oc_psum_data;
    wire  [3:0]    oc_psum_en;
    logic [3:0]    oc_psum_rdy = '0;

    logic [23:0]  listen = '0;
    logic [7:0]   chain = '0;
    logic [11:0]  pe_isp = '0, pe_wsp = '0, pe_sgn = '0;
    logic [59:0]  pe_idcw = '0, pe_c0u = '0, pe_c0s = '0;
    logic [83:0]  pe_wdcw = '0;
    logic [47:0]  pe_nseg = '0;
    logic [71:0]  pe_m0 = '0;
    logic [23:0]  pe_mode = '0;

    genvar g;
    generate
        for (g = 0; g < 3; g = g + 1) begin : g_in3
            assign oc_iact_data[g*24 +: 24]   = in_word[g][23:0];
            assign oc_weight_data[g*24 +: 24] = in_word[3+g][23:0];
        end
        for (g = 0; g < 4; g = g + 1) begin : g_in4
            assign oc_bias_data[g*40 +: 40] = in_word[6+g];
        end
    endgenerate

    cluster_top dut (
        .clk(clk), .rst_n(rst_n),
        .cfg_iact_bypass(3'b0), .cfg_iact_wr(cfg_iact_wr), .cfg_iact_wr_start(iact_wr_start),
        .cfg_iact_rd(cfg_iact_rd), .cfg_iact_rd_start(iact_rd_start),
        .iact_wr_busy(iact_wr_busy), .iact_rd_busy(iact_rd_busy),
        .cfg_psum_bypass(4'b0), .cfg_psum_wr(cfg_psum_wr), .cfg_psum_wr_start(psum_wr_start),
        .cfg_psum_rd(cfg_psum_rd), .cfg_psum_rd_start(psum_rd_start),
        .cfg_psum_passes(passes), .cfg_psum_bias_en(bias_en),
        .psum_wr_busy(psum_wr_busy), .psum_rd_busy(psum_rd_busy),
        .oc_iact_enable(in_en[2:0]), .oc_iact_ready(in_rdy[2:0]), .oc_iact_data(oc_iact_data),
        .oc_weight_enable(in_en[5:3]), .oc_weight_ready(in_rdy[5:3]), .oc_weight_data(oc_weight_data),
        .oc_bias_enable(in_en[9:6]), .oc_bias_ready(in_rdy[9:6]), .oc_bias_data(oc_bias_data),
        .oc_psum_enable(oc_psum_en), .oc_psum_ready(oc_psum_rdy), .oc_psum_data(oc_psum_data),
        .cfg_iact_mode(6'd0), .cfg_weight_mode(3'd0), .cfg_psum_mode(8'd0),
        .mesh_iact_in_enable(9'd0), .mesh_iact_in_ready(), .mesh_iact_in_data({9*24{1'b0}}),
        .mesh_iact_out_enable(), .mesh_iact_out_ready(9'h1ff), .mesh_iact_out_data(),
        .mesh_weight_in_enable(3'd0), .mesh_weight_in_ready(), .mesh_weight_in_data(72'd0),
        .mesh_weight_out_enable(), .mesh_weight_out_ready(3'h7), .mesh_weight_out_data(),
        .mesh_psum_in_enable(4'd0), .mesh_psum_in_ready(), .mesh_psum_in_data(160'd0),
        .mesh_psum_out_enable(), .mesh_psum_out_ready(4'hf), .mesh_psum_out_data(),
        .cfg_iact_listen(listen), .cfg_chain_len(chain),
        .cfg_pe_iact_sparse(pe_isp), .cfg_pe_i_dcw(pe_idcw), .cfg_pe_wght_sparse(pe_wsp),
        .cfg_pe_w_dcw(pe_wdcw), .cfg_pe_c0u(pe_c0u), .cfg_pe_c0s(pe_c0s), .cfg_pe_n_seg(pe_nseg),
        .cfg_pe_m0(pe_m0), .cfg_pe_mode(pe_mode), .cfg_pe_iact_signed(pe_sgn));

    // ------------------------------------------------------------- monitors
    wire [11:0] w_loaded;
    wire [3:0]  stale, p_col;
    wire [2:0]  i_col;
    generate
        for (g = 0; g < 12; g = g + 1) begin : g_wl
            assign w_loaded[g] = dut.g_row[g/4].g_col[g%4].u_pe.w_loaded &&
                                 dut.g_row[g/4].g_col[g%4].u_pe.w_idle_ld;
        end
        for (g = 0; g < 4; g = g + 1) begin : g_ps
            assign stale[g] = dut.u_glb.g_psum[g].u_bank.sim_stale;
            assign p_col[g] = dut.u_glb.g_psum[g].u_bank.u_mem.re && dut.u_glb.g_psum[g].u_bank.u_mem.we &&
                              dut.u_glb.g_psum[g].u_bank.u_mem.raddr == dut.u_glb.g_psum[g].u_bank.u_mem.waddr;
        end
        for (g = 0; g < 3; g = g + 1) begin : g_is
            assign i_col[g] = dut.u_glb.g_iact[g].u_bank.u_mem.re && dut.u_glb.g_iact[g].u_bank.u_mem.we &&
                              dut.u_glb.g_iact[g].u_bank.u_mem.raddr == dut.u_glb.g_iact[g].u_bank.u_mem.waddr;
        end
    endgenerate
    wire local_err = dut.u_local_iact.sim_error === 1'b1 || dut.g_local_wght[0].u_local.sim_error === 1'b1 ||
                     dut.g_local_wght[1].u_local.sim_error === 1'b1 || dut.g_local_wght[2].u_local.sim_error === 1'b1;

    // ------------------------------------------------------------- streams
    string  vec_file;
    integer fd, r, n_checked = 0, n_layers = 0, n_out = 0, n_cycles = 0;
    logic [7:0] tag;

    logic [39:0] i_mem [0:NI-1][0:MAX-1];
    integer i_n [0:NI-1], i_ptr [0:NI-1];
    logic [NI-1:0] i_fire;
    logic [39:0] o_mem [0:3][0:MAX-1];
    integer o_n [0:3], o_ptr [0:3];
    integer in_pct = 75, out_pct = 60;
    integer used_rows;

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
        integer p;
        pes_loaded = 1'b1;
        for (p = 0; p < 4 * used_rows; p = p + 1) if (!w_loaded[p]) pes_loaded = 1'b0;
    endfunction

    // run cycles until the streams in `active` are consumed and `cond` holds:
    //   1 psum write runs done   2 used PEs loaded their weights
    //   3 iact write runs done   4 psum runs done   5 every output out, reads done
    task automatic run(input logic [NI-1:0] active, input integer cond);
        integer s, cyc, idle;
        logic done;
        cyc = 0;
        idle = 0;
        i_fire = '0;
        while (idle < 3) begin
            @(negedge clk);
            iact_wr_start = '0;  iact_rd_start = '0;  psum_wr_start = '0;  psum_rd_start = '0;
            for (s = 0; s < NI; s = s + 1) begin
                if (i_fire[s]) begin i_ptr[s] = i_ptr[s] + 1; in_en[s] = 1'b0; end
                if (!active[s] || i_ptr[s] >= i_n[s])
                    in_en[s] = 1'b0;
                else if (!in_en[s])
                    in_en[s] = $urandom_range(99) < in_pct;
                in_word[s] = in_en[s] ? i_mem[s][i_ptr[s]] : {$urandom, $urandom};
            end
            for (s = 0; s < 4; s = s + 1)
                if (!oc_psum_rdy[s] || oc_psum_en[s]) oc_psum_rdy[s] = $urandom_range(99) < out_pct;
            #1;
            n_checked = n_checked + 1;
            i_fire = in_en & in_rdy;
            for (s = 0; s < 4; s = s + 1)
                if (oc_psum_en[s] && oc_psum_rdy[s]) begin
                    if (o_ptr[s] >= o_n[s])
                        fail($sformatf("bank %0d: extra output %h", s, oc_psum_data[s*40 +: 40]));
                    else if (oc_psum_data[s*40 +: 40] !== o_mem[s][o_ptr[s]])
                        fail($sformatf("bank %0d output %0d: got %h exp %h", s, o_ptr[s], oc_psum_data[s*40 +: 40], o_mem[s][o_ptr[s]]));
                    o_ptr[s] = o_ptr[s] + 1;
                    n_out = n_out + 1;
                end
            if (|stale) fail($sformatf("psum read ahead of its write run (banks %b)", stale));
            if (|p_col || |i_col) fail("GLB read and write of one address in the same cycle");
            @(posedge clk);
            #1;
            if (local_err) fail("noc_local sim_error");
            cyc = cyc + 1;
            n_cycles = n_cycles + 1;
            if (cyc > TIMEOUT) fail($sformatf("timeout waiting for condition %0d", cond));
            done = 1'b1;
            for (s = 0; s < NI; s = s + 1) if (active[s] && i_ptr[s] + i_fire[s] < i_n[s]) done = 1'b0;
            case (cond)
                1: if (psum_wr_busy != 0) done = 1'b0;
                2: if (!pes_loaded()) done = 1'b0;
                3: if (iact_wr_busy != 0) done = 1'b0;
                4: if (psum_wr_busy != 0 || psum_rd_busy != 0) done = 1'b0;
                5: begin
                       if (psum_rd_busy != 0) done = 1'b0;
                       for (s = 0; s < 4; s = s + 1) if (o_ptr[s] < o_n[s]) done = 1'b0;
                   end
            endcase
            idle = done ? idle + 1 : 0;
        end
        @(negedge clk);
        for (s = 0; s < NI; s = s + 1) if (i_fire[s]) begin i_ptr[s] = i_ptr[s] + 1; in_en[s] = 1'b0; end
        in_en = '0;
    endtask

    task automatic run_layer();
        integer P, be, R, E, M, sgn, isp, wsp, idcw, wdcw, c0u, c0s, nseg, words, v, p, s, q, k;
        logic [39:0] w40;      // output words are 40b: not through a 32b integer
        r = $fscanf(fd, " %h %h %h %h %h %h %h %h %h %h %h %h %h %h", P, be, R, E, M, sgn, isp, wsp,
                    idcw, wdcw, c0u, c0s, nseg, words);
        for (p = 0; p < 12; p = p + 1) begin r = $fscanf(fd, " %h", v); listen[p*2 +: 2] = v[1:0]; end
        for (s = 0; s < 4; s = s + 1)  begin r = $fscanf(fd, " %h", v); chain[s*2 +: 2] = v[1:0]; end
        used_rows = R;
        for (p = 0; p < 12; p = p + 1) begin
            pe_isp[p] = isp[0];  pe_wsp[p] = wsp[0];  pe_sgn[p] = sgn[0];
            pe_idcw[p*5 +: 5] = idcw[4:0];  pe_wdcw[p*7 +: 7] = wdcw[6:0];
            pe_c0u[p*5 +: 5] = c0u[4:0];    pe_c0s[p*5 +: 5] = c0s[4:0];
            pe_nseg[p*4 +: 4] = nseg[3:0];  pe_m0[p*6 +: 6] = M[5:0];  pe_mode[p*2 +: 2] = `MODE_INT8;
        end
        for (s = 0; s < 4; s = s + 1) begin
            passes[s*4 +: 4] = P[3:0];
            bias_en[s] = be[0];
            cfg_psum_wr[s*CFG_W +: CFG_W] = agen(0, words);
            cfg_psum_rd[s*CFG_W +: CFG_W] = agen(0, words);
        end
        // reset with the new config in place
        @(negedge clk);  rst_n = 1'b0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;
        for (s = 0; s < NI; s = s + 1) begin i_n[s] = 0; i_ptr[s] = 0; end
        for (s = 0; s < 4; s = s + 1) o_ptr[s] = 0;

        // bias run (write run 0 of the tile; zeros when bias_en = 0)
        for (s = 0; s < 4; s = s + 1) read_stream(6 + s);
        @(negedge clk);
        psum_wr_start = 4'hf;
        run(10'h3c0, 1);

        for (q = 0; q < P; q = q + 1) begin
            r = $fscanf(fd, " %c", tag);
            if (tag != "Q") fail("bad vector file (Q)");
            for (s = 0; s < 6; s = s + 1) read_stream(s < 3 ? 3 + s : s - 3);
            if (q == P - 1) begin          // expected outputs follow the last pass
                for (s = 0; s < 4; s = s + 1) begin
                    r = $fscanf(fd, " %h", o_n[s]);
                    for (k = 0; k < o_n[s]; k = k + 1) begin r = $fscanf(fd, " %h", w40); o_mem[s][k] = w40; end
                end
            end
            run(10'h038, 2);                                         // weights
            for (s = 0; s < 3; s = s + 1) begin
                cfg_iact_wr[s*CFG_W +: CFG_W] = agen(0, i_n[s]);
                cfg_iact_rd[s*CFG_W +: CFG_W] = agen(0, i_n[s]);
            end
            @(negedge clk);
            iact_wr_start = 3'h7;
            run(10'h007, 3);                                         // iacts into the banks
            @(negedge clk);
            psum_rd_start = 4'hf;
            psum_wr_start = (q == P - 1) ? 4'h0 : 4'hf;
            iact_rd_start = 3'h7;
            run(10'h000, q == P - 1 ? 5 : 4);
        end
        n_checked = n_checked + 1;
        for (s = 0; s < 4; s = s + 1)
            if (o_ptr[s] != o_n[s]) fail($sformatf("bank %0d: %0d outputs, expected %0d", s, o_ptr[s], o_n[s]));
        n_layers = n_layers + 1;
    endtask

    initial begin
        for (int s = 0; s < NI; s = s + 1) in_word[s] = '0;
        if (!$value$plusargs("vec=%s", vec_file)) vec_file = "build/cluster_conv_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) fail("cannot open vectors");
        r = $fscanf(fd, " %c", tag);
        while (r == 1 && tag == "L") begin
            run_layer();
            r = $fscanf(fd, " %c", tag);
        end
        if (n_layers == 0) fail("no vectors run");
        $display("%0d layers, %0d output words, %0d cycles", n_layers, n_out, n_cycles);
        $display("PASS (%0d/%0d)", n_checked, n_checked);
        $finish;
    end

endmodule

`default_nettype wire
