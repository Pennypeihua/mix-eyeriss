`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// glb_tb : glb_bank (-DBANK_IACT, -DBANK_PSUM) or glb_cluster (-DCLUSTER) against
// golden/glb.py. -DRAM_LUT: ram_style = distributed (same behaviour expected).
//
// Every phase runs the channels listed in it with random ready: each stream out
// must equal the golden beat list in order (nothing lost, nothing twice), the in
// port must take exactly the beats golden says and hold the rest, rt_* must stay
// stable while not ready.
//
// Assertion: no bank may read and write one address in the same cycle. Phases
// marked "collision expected" must trip it (their read data is X and is not
// compared), so the assertion is known to fire.
//
// Pass counter (psum banks, passes >= 1): the bias stream (off-chip -> bank)
// is checked like the in stream. Assertion: read run r of a tile must only read
// addresses that write run r of the same tile has written (glb_bank sim_stale).
// The same-cycle check above cannot see a read that runs ahead of a slow write,
// so this one is separate; phases marked "stale read expected" must trip it.
//
// -DLEN_HDR (with -DBANK_IACT): the iact bank takes a length beat in front of
// every write run and reads with that length (B44); no bad length beat allowed.
// Channels: bank TB 0. Cluster TB 0-2 iact, 3-6 psum, 7-9 weight.
// The first error prints FAIL and ends the run.
// Generate first:  python golden/glb.py
// -----------------------------------------------------------------------------

`ifdef RAM_LUT
  `define STYLE "distributed"
`else
  `define STYLE "block"
`endif
`ifdef BANK_IACT
  `define N_CH 1
  `ifdef LEN_HDR
    `define VEC "build/glb_bank_iact_len_vectors.hex"
    `define LEN_HDR_V 1
  `else
    `define VEC "build/glb_bank_iact_vectors.hex"
  `endif
`elsif BANK_PSUM
  `define N_CH 1
  `define VEC "build/glb_bank_psum_vectors.hex"
`elsif CLUSTER
  `define N_CH 10
  `define VEC "build/glb_cluster_vectors.hex"
`endif
`ifndef LEN_HDR_V
  `define LEN_HDR_V 0
`endif

module glb_tb;

    localparam N = `N_CH, W = 40, CFG_W = 36, MAX_BEATS = 2048, TIMEOUT = 200000;
    localparam PASS_W = 9;                  // P field width (B53)

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    logic [N-1:0] bypass = '0, wr_start = '0, rd_start = '0;
    logic [CFG_W-1:0] cfg_wr [0:N-1], cfg_rd [0:N-1];
    wire  [N-1:0] wr_busy, rd_busy;

    logic [N-1:0] in_enable = '0, rt_ready = '0, oc_ready = '0;
    wire  [N-1:0] in_ready, rt_enable, oc_enable;
    logic [W-1:0] in_data [0:N-1];
    wire  [W-1:0] rt_data [0:N-1], oc_data [0:N-1];
    wire  [N-1:0] collision, mem_re, mem_we, stale;

    // pass counter config and the bias stream (psum banks only)
    logic [PASS_W-1:0] passes [0:N-1];
    logic [N-1:0] bias_en = '0, bi_enable = '0;
    wire  [N-1:0] bi_ready;
    logic [W-1:0] bi_data [0:N-1];

`ifdef CLUSTER
    wire [71:0]  iact_in, iact_rt, weight_in, weight_rt;
    wire [159:0] psum_in, psum_rt, psum_oc;
    wire [3*CFG_W-1:0] iw, ir;
    wire [4*CFG_W-1:0] pw, pr;
    wire [159:0] psum_bias;
    wire [4*PASS_W-1:0] psum_passes;

    glb_cluster #(.RAM_STYLE(`STYLE)) dut (
        .clk(clk), .rst_n(rst_n),
        .cfg_iact_bypass(bypass[2:0]), .cfg_iact_wr(iw), .cfg_iact_wr_start(wr_start[2:0]),
        .cfg_iact_rd(ir), .cfg_iact_rd_start(rd_start[2:0]),
        .iact_wr_busy(wr_busy[2:0]), .iact_rd_busy(rd_busy[2:0]),
        .oc_iact_enable(in_enable[2:0]), .oc_iact_ready(in_ready[2:0]), .oc_iact_data(iact_in),
        .rt_iact_enable(rt_enable[2:0]), .rt_iact_ready(rt_ready[2:0]), .rt_iact_data(iact_rt),
        .cfg_psum_bypass(bypass[6:3]), .cfg_psum_wr(pw), .cfg_psum_wr_start(wr_start[6:3]),
        .cfg_psum_rd(pr), .cfg_psum_rd_start(rd_start[6:3]),
        .psum_wr_busy(wr_busy[6:3]), .psum_rd_busy(rd_busy[6:3]),
        .rt_psum_in_enable(in_enable[6:3]), .rt_psum_in_ready(in_ready[6:3]), .rt_psum_in_data(psum_in),
        .rt_psum_out_enable(rt_enable[6:3]), .rt_psum_out_ready(rt_ready[6:3]), .rt_psum_out_data(psum_rt),
        .oc_psum_enable(oc_enable[6:3]), .oc_psum_ready(oc_ready[6:3]), .oc_psum_data(psum_oc),
        .cfg_psum_passes(psum_passes), .cfg_psum_bias_en(bias_en[6:3]),
        .oc_psum_in_enable(bi_enable[6:3]), .oc_psum_in_ready(bi_ready[6:3]), .oc_psum_in_data(psum_bias),
        .oc_weight_enable(in_enable[9:7]), .oc_weight_ready(in_ready[9:7]), .oc_weight_data(weight_in),
        .rt_weight_enable(rt_enable[9:7]), .rt_weight_ready(rt_ready[9:7]), .rt_weight_data(weight_rt));

    genvar g;
    generate
        for (g = 0; g < 3; g = g + 1) begin : g_i
            assign iact_in[g*24 +: 24] = in_data[g][23:0];
            assign iw[g*CFG_W +: CFG_W] = cfg_wr[g];
            assign ir[g*CFG_W +: CFG_W] = cfg_rd[g];
            assign rt_data[g] = {16'b0, iact_rt[g*24 +: 24]};
            assign oc_data[g] = '0;
            assign oc_enable[g] = 1'b0;
            assign collision[g] = dut.g_iact[g].u_bank.u_mem.re && dut.g_iact[g].u_bank.u_mem.we &&
                                  dut.g_iact[g].u_bank.u_mem.raddr == dut.g_iact[g].u_bank.u_mem.waddr;
            assign mem_re[g] = dut.g_iact[g].u_bank.u_mem.re;
            assign mem_we[g] = dut.g_iact[g].u_bank.u_mem.we;
            assign mem_re[g+7] = 1'b0;
            assign mem_we[g+7] = 1'b0;
            assign weight_in[g*24 +: 24] = in_data[g+7][23:0];
            assign rt_data[g+7] = {16'b0, weight_rt[g*24 +: 24]};
            assign oc_data[g+7] = '0;
            assign oc_enable[g+7] = 1'b0;
            assign collision[g+7] = 1'b0;
            assign stale[g] = 1'b0;
            assign stale[g+7] = 1'b0;
            assign bi_ready[g] = 1'b0;
            assign bi_ready[g+7] = 1'b0;
            assign wr_busy[g+7] = 1'b0;
            assign rd_busy[g+7] = 1'b0;
        end
        for (g = 0; g < 4; g = g + 1) begin : g_p
            assign psum_in[g*40 +: 40] = in_data[g+3];
            assign pw[g*CFG_W +: CFG_W] = cfg_wr[g+3];
            assign pr[g*CFG_W +: CFG_W] = cfg_rd[g+3];
            assign rt_data[g+3] = psum_rt[g*40 +: 40];
            assign oc_data[g+3] = psum_oc[g*40 +: 40];
            assign mem_re[g+3] = dut.g_psum[g].u_bank.u_mem.re;
            assign mem_we[g+3] = dut.g_psum[g].u_bank.u_mem.we;
            assign collision[g+3] = dut.g_psum[g].u_bank.u_mem.re && dut.g_psum[g].u_bank.u_mem.we &&
                                    dut.g_psum[g].u_bank.u_mem.raddr == dut.g_psum[g].u_bank.u_mem.waddr;
            assign stale[g+3] = dut.g_psum[g].u_bank.sim_stale;
            assign psum_bias[g*40 +: 40] = bi_data[g+3];
            assign psum_passes[g*PASS_W +: PASS_W] = passes[g+3];
        end
    endgenerate
`else
  `ifdef BANK_IACT
    localparam BW = 24, BD = 512, TO_RT = 1;
  `else
    localparam BW = 40, BD = 384, TO_RT = 0;
  `endif
    wire [BW-1:0] rt_b, oc_b;
    wire [W-1:0]  in_0 = in_data[0];
    wire [BW-1:0] in_b = in_0[BW-1:0];
    wire [W-1:0]  bi_0 = bi_data[0];
    wire [BW-1:0] bi_b = bi_0[BW-1:0];
    glb_bank #(.DEPTH(BD), .WIDTH(BW), .BYPASS_TO_RT(TO_RT), .RAM_STYLE(`STYLE), .LEN_HDR(`LEN_HDR_V)) dut (
        .clk(clk), .rst_n(rst_n), .cfg_bypass(bypass[0]),
        .cfg_passes(passes[0]), .cfg_bias_en(bias_en[0]),
        .bi_enable(bi_enable[0]), .bi_ready(bi_ready[0]), .bi_data(bi_b),
        .cfg_wr(cfg_wr[0]), .cfg_wr_start(wr_start[0]), .cfg_rd(cfg_rd[0]), .cfg_rd_start(rd_start[0]),
        .wr_busy(wr_busy[0]), .rd_busy(rd_busy[0]),
        .in_enable(in_enable[0]), .in_ready(in_ready[0]), .in_data(in_b),
        .rt_enable(rt_enable[0]), .rt_ready(rt_ready[0]), .rt_data(rt_b),
        .oc_enable(oc_enable[0]), .oc_ready(oc_ready[0]), .oc_data(oc_b));
    // "| 0": a direct assign of a same-width bus to an array element crashes vvp 12
    assign rt_data[0] = W'(rt_b) | {W{1'b0}};
    assign oc_data[0] = W'(oc_b) | {W{1'b0}};
    assign mem_re[0] = dut.u_mem.re;
    assign mem_we[0] = dut.u_mem.we;
    assign collision[0] = dut.u_mem.re && dut.u_mem.we && dut.u_mem.raddr == dut.u_mem.waddr;
    assign stale[0] = dut.sim_stale;
`endif

    // ---------------------------------------------------------------- vectors
    string  vec_file;
    integer fd, r, n_checked = 0, n_phases = 0, n_beats = 0, n_collisions = 0;
    logic [7:0] tag;

    logic [W-1:0] i_mem [0:N-1][0:MAX_BEATS-1];
    logic [W-1:0] r_mem [0:N-1][0:MAX_BEATS-1];
    logic [W-1:0] o_mem [0:N-1][0:MAX_BEATS-1];
    logic [W-1:0] b_mem [0:N-1][0:MAX_BEATS-1];
    integer n_in [0:N-1], n_sent [0:N-1], n_rt [0:N-1], n_oc [0:N-1];
    integer i_ptr [0:N-1], r_ptr [0:N-1], o_ptr [0:N-1];
    integer n_bias [0:N-1], n_btaken [0:N-1], b_ptr [0:N-1];
    integer pct [0:N-1], ipct [0:N-1], expect_col [0:N-1], seen_col [0:N-1];
    integer expect_stale [0:N-1], seen_stale [0:N-1];
    integer n_stale = 0;
    logic [N-1:0] wgo, rgo;

    task automatic fail(input string msg);
        $display("ERROR t=%0t %s", $time, msg);
        $display("FAIL (1 errors)");
        $finish;
    endtask

    task automatic read_channel();
        integer c, by, wb, wl, ws, wr, rb, rl, rs, rr, go_w, go_r, p, xc, k, np, be, xs, ip;
        logic [W-1:0] v;
        r = $fscanf(fd, " %h %h %h %h %h %h %h %h %h %h %h %h %h %h", c, by, wb, wl, ws, wr, rb, rl, rs, rr,
                    go_w, go_r, p, xc);
        r = $fscanf(fd, " %h %h %h %h", np, be, xs, ip);
        passes[c] = np[PASS_W-1:0];
        bias_en[c] = be[0];
        expect_stale[c] = xs;
        ipct[c] = ip;
        bypass[c] = by[0];
        cfg_wr[c] = {wr[7:0], ws[8:0], wl[9:0], wb[8:0]};
        cfg_rd[c] = {rr[7:0], rs[8:0], rl[9:0], rb[8:0]};
        wgo[c] = go_w[0];
        rgo[c] = go_r[0];
        pct[c] = p;
        expect_col[c] = xc;
        r = $fscanf(fd, " %h %h %h %h %h %h", n_in[c], n_sent[c], n_rt[c], n_oc[c], n_bias[c], n_btaken[c]);
        for (k = 0; k < n_in[c]; k = k + 1) begin r = $fscanf(fd, " %h", v); i_mem[c][k] = v; end
        for (k = 0; k < n_rt[c]; k = k + 1) begin r = $fscanf(fd, " %h", v); r_mem[c][k] = v; end
        for (k = 0; k < n_oc[c]; k = k + 1) begin r = $fscanf(fd, " %h", v); o_mem[c][k] = v; end
        for (k = 0; k < n_bias[c]; k = k + 1) begin r = $fscanf(fd, " %h", v); b_mem[c][k] = v; end
    endtask

    function automatic logic is_iact(input integer c);
`ifdef CLUSTER
        is_iact = c < 3;
`elsif BANK_IACT
        is_iact = 1'b1;
`else
        is_iact = 1'b0;
`endif
    endfunction

    function automatic logic [W-1:0] junk();
        junk = {$urandom, $urandom};
    endfunction

    task automatic run_phase();
        integer n_ch, c, k, cyc, idle;
        logic done;
        logic [N-1:0] prev_stall = '0;
        logic [W-1:0] prev_rt [0:N-1];
        r = $fscanf(fd, " %h", n_ch);
        wgo = '0;  rgo = '0;
        for (c = 0; c < N; c = c + 1) begin
            n_in[c] = 0;  n_sent[c] = 0;  n_rt[c] = 0;  n_oc[c] = 0;  n_bias[c] = 0;  n_btaken[c] = 0;
            i_ptr[c] = 0;  r_ptr[c] = 0;  o_ptr[c] = 0;  b_ptr[c] = 0;
            pct[c] = 100;  ipct[c] = 100;  expect_col[c] = 0;  seen_col[c] = 0;
            expect_stale[c] = 0;  seen_stale[c] = 0;
        end
        @(negedge clk);
        for (k = 0; k < n_ch; k = k + 1) read_channel();
        @(negedge clk);
        wr_start = wgo;
        rd_start = rgo;
        cyc = 0;
        idle = 0;
        while (idle < 5 && cyc < TIMEOUT) begin
            // cycle cyc: drive at negedge (start is high in cycle 0), sample at posedge
            for (c = 0; c < N; c = c + 1) begin
                if (i_ptr[c] >= n_in[c])
                    in_enable[c] = 1'b0;
                else if (!in_enable[c])
                    in_enable[c] = ipct[c] == 100 || $urandom_range(99) < ipct[c];
                in_data[c] = in_enable[c] ? i_mem[c][i_ptr[c]] : junk();
                if (b_ptr[c] >= n_bias[c])
                    bi_enable[c] = 1'b0;
                else if (!bi_enable[c])
                    bi_enable[c] = ipct[c] == 100 || $urandom_range(99) < ipct[c];
                bi_data[c] = bi_enable[c] ? b_mem[c][b_ptr[c]] : junk();
                rt_ready[c] = pct[c] == 100 || $urandom_range(99) < pct[c];
                oc_ready[c] = pct[c] == 100 || $urandom_range(99) < pct[c];
            end
            #1;
            n_checked = n_checked + 1;
            for (c = 0; c < N; c = c + 1) begin
`ifdef LEN_HDR
                if (dut.sim_len_error === 1'b1) fail($sformatf("phase %0d: bad length beat", n_phases));
`endif
                if (stale[c] === 1'b1) begin
                    if (!expect_stale[c]) fail($sformatf("phase %0d ch %0d: read ahead of the write run that feeds it", n_phases, c));
                    seen_stale[c] = seen_stale[c] + 1;
                    n_stale = n_stale + 1;
                end
                if (collision[c] === 1'b1) begin
                    if (!expect_col[c] && !expect_stale[c]) fail($sformatf("phase %0d ch %0d: read and write of one address", n_phases, c));
                    seen_col[c] = seen_col[c] + 1;
                    n_collisions = n_collisions + 1;
                end
                // bypass: iact bank idle, psum bank not written
                if (bypass[c] && mem_we[c] === 1'b1) fail($sformatf("phase %0d ch %0d: write in bypass", n_phases, c));
                if (bypass[c] && is_iact(c) && mem_re[c] === 1'b1) fail($sformatf("phase %0d ch %0d: read in iact bypass", n_phases, c));
                if (prev_stall[c]) begin
                    if (rt_enable[c] !== 1'b1) fail($sformatf("phase %0d ch %0d: rt enable dropped while stalled", n_phases, c));
                    if (!expect_col[c] && !expect_stale[c] && rt_data[c] !== prev_rt[c])
                        fail($sformatf("phase %0d ch %0d: rt data changed while stalled", n_phases, c));
                end
            end
            @(posedge clk);
            for (c = 0; c < N; c = c + 1) begin
                prev_stall[c] = rt_enable[c] && !rt_ready[c] && !bypass[c];
                prev_rt[c] = rt_data[c];
                if (rt_enable[c] && rt_ready[c]) begin
                    if (r_ptr[c] >= n_rt[c])
                        fail($sformatf("phase %0d ch %0d: extra router beat %h", n_phases, c, rt_data[c]));
                    else if (!expect_col[c] && !expect_stale[c] && rt_data[c] !== r_mem[c][r_ptr[c]])
                        fail($sformatf("phase %0d ch %0d router beat %0d: got %h exp %h", n_phases, c, r_ptr[c], rt_data[c], r_mem[c][r_ptr[c]]));
                    r_ptr[c] = r_ptr[c] + 1;
                    n_beats = n_beats + 1;
                end
                if (oc_enable[c] && oc_ready[c]) begin
                    if (o_ptr[c] >= n_oc[c])
                        fail($sformatf("phase %0d ch %0d: extra off-chip beat %h", n_phases, c, oc_data[c]));
                    else if (oc_data[c] !== o_mem[c][o_ptr[c]])
                        fail($sformatf("phase %0d ch %0d off-chip beat %0d: got %h exp %h", n_phases, c, o_ptr[c], oc_data[c], o_mem[c][o_ptr[c]]));
                    o_ptr[c] = o_ptr[c] + 1;
                    n_beats = n_beats + 1;
                end
                if (in_enable[c] && in_ready[c]) begin
                    i_ptr[c] = i_ptr[c] + 1;
                    in_enable[c] = 1'b0;
                end
                if (bi_enable[c] && bi_ready[c] === 1'b1) begin
                    if (b_ptr[c] >= n_btaken[c])
                        fail($sformatf("phase %0d ch %0d: bias beat taken that must be held", n_phases, c));
                    b_ptr[c] = b_ptr[c] + 1;
                    bi_enable[c] = 1'b0;
                end
            end
            @(negedge clk);
            wr_start = '0;
            rd_start = '0;
            cyc = cyc + 1;
            done = 1'b1;
            for (c = 0; c < N; c = c + 1)
                if (i_ptr[c] < n_sent[c] || r_ptr[c] < n_rt[c] || o_ptr[c] < n_oc[c] || b_ptr[c] < n_btaken[c] ||
                    wr_busy[c] === 1'b1)
                    done = 1'b0;
            idle = done ? idle + 1 : 0;
        end
        if (cyc >= TIMEOUT) fail($sformatf("phase %0d: timeout", n_phases));
        in_enable = '0;
        bi_enable = '0;
        for (c = 0; c < N; c = c + 1) begin
            n_checked = n_checked + 1;
            if (b_ptr[c] != n_btaken[c]) fail($sformatf("phase %0d ch %0d: bias port took %0d exp %0d", n_phases, c, b_ptr[c], n_btaken[c]));
            if (expect_stale[c] && seen_stale[c] == 0) fail($sformatf("phase %0d ch %0d: expected stale read did not happen", n_phases, c));
            if (i_ptr[c] != n_sent[c]) fail($sformatf("phase %0d ch %0d: in port took %0d exp %0d", n_phases, c, i_ptr[c], n_sent[c]));
            if (r_ptr[c] != n_rt[c])   fail($sformatf("phase %0d ch %0d: router got %0d exp %0d", n_phases, c, r_ptr[c], n_rt[c]));
            if (o_ptr[c] != n_oc[c])   fail($sformatf("phase %0d ch %0d: off-chip got %0d exp %0d", n_phases, c, o_ptr[c], n_oc[c]));
            if (expect_col[c] && seen_col[c] == 0) fail($sformatf("phase %0d ch %0d: expected collision did not happen", n_phases, c));
        end
        for (c = 0; c < N; c = c + 1)
            if (wr_busy[c] === 1'b1 || rd_busy[c] === 1'b1) fail($sformatf("phase %0d ch %0d: run still active", n_phases, c));
        bypass = '0;            // the next phase changes it with the bank idle, no reset
        n_phases = n_phases + 1;
    endtask

    initial begin
        for (int c = 0; c < N; c = c + 1) begin
            cfg_wr[c] = '0;  cfg_rd[c] = '0;  in_data[c] = '0;  bi_data[c] = '0;  passes[c] = '0;
        end
        if (!$value$plusargs("vec=%s", vec_file)) vec_file = `VEC;
        fd = $fopen(vec_file, "r");
        if (fd == 0) fail("cannot open vectors");
        repeat (3) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;
        r = $fscanf(fd, " %c", tag);
        while (r == 1 && tag != "E") begin
            run_phase();
            r = $fscanf(fd, " %c", tag);
        end
        if (n_phases == 0) fail("no vectors run");
        $display("%0d phases, %0d beats out, %0d collision cycles, %0d stale reads (all expected)",
                 n_phases, n_beats, n_collisions, n_stale);
        $display("PASS (%0d/%0d)", n_checked, n_checked);
        $finish;
    end

endmodule

`default_nettype wire
