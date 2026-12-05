`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// noc_router_tb : noc_mesh_iact / noc_mesh_weight / noc_mesh_psum against
// golden/noc_router.py. Pick one with -DIACT, -DWEIGHT or -DPSUM.
//
// C lines (open loop): every mode × src enable × dst ready; all outputs must
// equal the golden cycle, and the conflict monitor must agree with its flag
// (the illegal cycles show that the monitor does fire).
//
// S lines (closed loop): sources driven by the router's ready, random dst
// readys plus a long stall on one dst. Every dst must receive exactly the
// golden beat list in order (nothing lost, nothing twice); routed srcs must
// send everything, srcs without a route must send nothing; legal traffic must
// never trip the conflict monitor; dst enable without ready is an error (a
// multicast fires on all its dsts together).
//
// The first error prints FAIL and ends the run.
//
// Vector file format: see golden/noc_router.py (write_rtl_vectors).
// Generate first:  python golden/noc_router.py
// -----------------------------------------------------------------------------

`ifdef IACT
  `define DUT noc_mesh_iact
  `define KIND "iact"
  `define N_PORTS 4
  `define WIDTH 24
  `define M_W 2
`elsif WEIGHT
  `define DUT noc_mesh_weight
  `define KIND "weight"
  `define N_PORTS 2
  `define WIDTH 24
  `define M_W 1
`elsif PSUM
  `define DUT noc_mesh_psum
  `define KIND "psum"
  `define N_PORTS 3
  `define WIDTH 40
  `define M_W 2
`endif

module noc_router_tb;

    localparam N = `N_PORTS, W = `WIDTH, M_W = `M_W;
    localparam MAX_BEATS = 256, TIMEOUT = 2000000;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic [M_W-1:0] mode;
    logic [N-1:0]   src_enable, src_ready, dst_enable, dst_ready;
    logic [N*W-1:0] src_data, dst_data;

    `DUT dut (.mode(mode),
              .src_enable(src_enable), .src_ready(src_ready), .src_data(src_data),
              .dst_enable(dst_enable), .dst_ready(dst_ready), .dst_data(dst_data));

    // conflict monitor: two srcs firing into one dst in the same cycle
    function automatic logic conflict();
        integer i, j, cnt;
        conflict = 1'b0;
        for (j = 0; j < N; j = j + 1) begin
            cnt = 0;
            for (i = 0; i < N; i = i + 1)
                if (dut.u_router.enable[i*N + j] === 1'b1) cnt = cnt + 1;
            if (cnt > 1) conflict = 1'b1;
        end
    endfunction

    // ---------------------------------------------------------------- vectors
    string  vec_file;
    integer fd, r, n_checked = 0, n_err = 0;
    integer n_cyc = 0, n_illegal = 0, n_streams = 0, n_stream_beats = 0;
    logic [7:0] tag;

    // the first error ends the run
    task automatic fail(input string msg);
        n_err = n_err + 1;
        $display("ERROR t=%0t %s", $time, msg);
        $display("FAIL (%0d errors)", n_err);
        $finish;
    endtask

    function automatic logic [W-1:0] junk();
        junk = {$urandom, $urandom};
    endfunction

    // ------------------------------------------------- C: one open-loop cycle
    task automatic run_cycle();
        integer m, se, dr, i, cf, e_sr, e_de;
        logic [W-1:0] v;
        logic [N*W-1:0] e_dd;
        r = $fscanf(fd, " %h %h %h", m, se, dr);
        for (i = 0; i < N; i = i + 1) begin
            r = $fscanf(fd, " %h", v);
            src_data[i*W +: W] = v;
        end
        r = $fscanf(fd, " %h %h", e_sr, e_de);
        for (i = 0; i < N; i = i + 1) begin
            r = $fscanf(fd, " %h", v);
            e_dd[i*W +: W] = v;
        end
        r = $fscanf(fd, " %h", cf);
        mode = m[M_W-1:0];  src_enable = se[N-1:0];  dst_ready = dr[N-1:0];
        #1;
        n_checked = n_checked + 1;
        n_cyc = n_cyc + 1;
        if (cf) n_illegal = n_illegal + 1;
        if (src_ready !== e_sr[N-1:0] || dst_enable !== e_de[N-1:0] || dst_data !== e_dd ||
            conflict() !== cf[0])
            fail($sformatf("cycle m=%0d en=%b rdy=%b: src_rdy %b/%b dst_en %b/%b data %h/%h cf %b/%0d",
                           m, se[N-1:0], dr[N-1:0], src_ready, e_sr[N-1:0], dst_enable,
                           e_de[N-1:0], dst_data, e_dd, conflict(), cf));
    endtask

    // ---------------------------------------------- S: one closed-loop stream
    logic [W-1:0] s_mem [0:N-1][0:MAX_BEATS-1];
    logic [W-1:0] d_mem [0:N-1][0:MAX_BEATS-1];
    integer s_n [0:N-1], s_sent_exp [0:N-1], d_n [0:N-1];
    integer s_ptr [0:N-1], d_ptr [0:N-1];

    task automatic run_stream();
        integer m, src_mask, pct, stall_dst, stall_len, i, j, cyc, idle;
        logic   done;
        logic [W-1:0] got;
        r = $fscanf(fd, " %h %h %h %h %h", m, src_mask, pct, stall_dst, stall_len);
        for (i = 0; i < N; i = i + 1) begin
            r = $fscanf(fd, " %h %h", s_n[i], s_sent_exp[i]);
            for (j = 0; j < s_n[i]; j = j + 1) begin r = $fscanf(fd, " %h", got); s_mem[i][j] = got; end
            s_ptr[i] = 0;
        end
        for (i = 0; i < N; i = i + 1) begin
            r = $fscanf(fd, " %h", d_n[i]);
            for (j = 0; j < d_n[i]; j = j + 1) begin r = $fscanf(fd, " %h", got); d_mem[i][j] = got; end
            d_ptr[i] = 0;
        end
        mode = m[M_W-1:0];
        src_enable = '0;
        cyc = 0;
        idle = 0;
        while (idle < 5 && cyc < TIMEOUT) begin
            // drive: a src that is enabled and not yet accepted stays enabled;
            // data is junk while not enabled, so a mux that ignores enable shows
            @(negedge clk);
            for (i = 0; i < N; i = i + 1) begin
                if (s_ptr[i] >= s_n[i])
                    src_enable[i] = 1'b0;
                else if (!src_enable[i])
                    src_enable[i] = pct == 100 || $urandom_range(99) < 75;
                src_data[i*W +: W] = src_enable[i] ? s_mem[i][s_ptr[i]] : junk();
                dst_ready[i] = pct == 100 || $urandom_range(99) < pct;
            end
            if (stall_dst != 0 && cyc >= 3 && cyc < 3 + stall_len)
                dst_ready[stall_dst - 1] = 1'b0;
            #1;
            n_checked = n_checked + 1;
            if (conflict()) fail($sformatf("conflict on legal traffic, mode %0d mask %b", m, src_mask[N-1:0]));
            for (j = 0; j < N; j = j + 1) begin
                got = dst_data[j*W +: W];
                if (dst_enable[j] && !dst_ready[j]) fail($sformatf("dst %0d enabled while not ready", j));
                if (!dst_enable[j] && got !== '0)   fail($sformatf("dst %0d data != 0 while idle", j));
            end
            @(posedge clk);
            for (j = 0; j < N; j = j + 1)
                if (dst_enable[j] && dst_ready[j]) begin
                    got = dst_data[j*W +: W];
                    if (d_ptr[j] >= d_n[j])
                        fail($sformatf("mode %0d mask %b dst %0d: extra beat %h (repeated?)", m, src_mask[N-1:0], j, got));
                    else if (got !== d_mem[j][d_ptr[j]])
                        fail($sformatf("mode %0d mask %b dst %0d beat %0d: got %h exp %h", m, src_mask[N-1:0], j, d_ptr[j], got, d_mem[j][d_ptr[j]]));
                    d_ptr[j] = d_ptr[j] + 1;
                    n_stream_beats = n_stream_beats + 1;
                end
            for (i = 0; i < N; i = i + 1)
                if (src_enable[i] && src_ready[i]) begin
                    s_ptr[i] = s_ptr[i] + 1;
                    src_enable[i] = 1'b0;
                end
            cyc = cyc + 1;
            done = 1'b1;
            for (i = 0; i < N; i = i + 1)
                if (s_ptr[i] < s_sent_exp[i] || d_ptr[i] < d_n[i]) done = 1'b0;
            idle = done ? idle + 1 : 0;
        end
        for (i = 0; i < N; i = i + 1) begin
            n_checked = n_checked + 2;
            if (s_ptr[i] !== s_sent_exp[i])
                fail($sformatf("mode %0d mask %b src %0d: sent %0d exp %0d", m, src_mask[N-1:0], i, s_ptr[i], s_sent_exp[i]));
            if (d_ptr[i] !== d_n[i])
                fail($sformatf("mode %0d mask %b dst %0d: received %0d exp %0d", m, src_mask[N-1:0], i, d_ptr[i], d_n[i]));
        end
        n_streams = n_streams + 1;
    endtask

    initial begin
        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = {"build/noc_", `KIND, "_vectors.hex"};
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s)", vec_file);
            $finish;
        end
        src_enable = '0;  dst_ready = '0;  src_data = '0;  mode = '0;
        r = $fscanf(fd, " %c", tag);
        while (r == 1 && tag != "E") begin
            if (tag == "C") run_cycle();
            else if (tag == "S") run_stream();
            else fail($sformatf("bad tag %c", tag));
            r = $fscanf(fd, " %c", tag);
        end
        $display("%s: %0d cycles (%0d illegal), %0d streams, %0d beats received",
                 `KIND, n_cyc, n_illegal, n_streams, n_stream_beats);
        if (n_cyc + n_streams == 0) fail("no vectors run");
        if (n_err == 0) $display("PASS (%0d/%0d)", n_checked, n_checked);
        else            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
