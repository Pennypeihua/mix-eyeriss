`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// noc_local_tb : noc_local against golden/noc_local.py.
//   -DIACT   : 3 routers -> 12 PEs, 12b mask, random listen per case
//   -DWEIGHT : 1 router -> 4 PEs (one PE row), 4b mask
// Every PE must receive exactly the golden beats in order (routing beats never
// reach a PE, nothing lost, nothing twice), with random PE ready. A beat to
// several PEs must reach all of them in the same cycle. The case marked
// "error expected" must raise the simulation check sim_error.
// The first error prints FAIL and ends the run.
// Generate first:  python golden/noc_local.py
// -----------------------------------------------------------------------------

`ifdef IACT
  `define N_SRC 3
  `define N_DST 12
  `define SEL_W 2
  `define KIND "iact"
`elsif WEIGHT
  `define N_SRC 1
  `define N_DST 4
  `define SEL_W 1
  `define KIND "weight"
`endif

module noc_local_tb;

    localparam NS = `N_SRC, ND = `N_DST, SW = `SEL_W, W = 24, MAX = 1024, TIMEOUT = 100000;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    logic [ND*SW-1:0] cfg_listen = '0;
    logic [NS-1:0]    src_enable = '0;
    wire  [NS-1:0]    src_ready;
    logic [NS*W-1:0]  src_data = '0;
    wire  [ND-1:0]    dst_enable;
    logic [ND-1:0]    dst_ready = '0;
    wire  [ND*W-1:0]  dst_data;

    noc_local #(.N_SRC(NS), .N_DST(ND), .SEL_W(SW)) dut (.*);

    string  vec_file;
    integer fd, r, n_checked = 0, n_cases = 0, n_beats = 0;
    logic [7:0] tag;

    logic [W-1:0] s_mem [0:NS-1][0:MAX-1];
    logic [W-1:0] d_mem [0:ND-1][0:MAX-1];
    integer s_n [0:NS-1], d_n [0:ND-1], s_ptr [0:NS-1], d_ptr [0:ND-1];
    logic [NS-1:0] s_fire;
    logic [ND-1:0] d_fire;

    task automatic fail(input string msg);
        $display("ERROR t=%0t %s", $time, msg);
        $display("FAIL (1 errors)");
        $finish;
    endtask

    task automatic run_case();
        integer ns, nd, pct, xerr, s, d, k, cyc, idle, l;
        logic [W-1:0] v;
        logic done;
        r = $fscanf(fd, " %h %h %h %h", ns, nd, pct, xerr);
        for (d = 0; d < ND; d = d + 1) begin r = $fscanf(fd, " %h", l); cfg_listen[d*SW +: SW] = l[SW-1:0]; end
        for (s = 0; s < NS; s = s + 1) begin
            r = $fscanf(fd, " %h", s_n[s]);
            for (k = 0; k < s_n[s]; k = k + 1) begin r = $fscanf(fd, " %h", v); s_mem[s][k] = v; end
            s_ptr[s] = 0;
        end
        for (d = 0; d < ND; d = d + 1) begin
            r = $fscanf(fd, " %h", d_n[d]);
            for (k = 0; k < d_n[d]; k = k + 1) begin r = $fscanf(fd, " %h", v); d_mem[d][k] = v; end
            d_ptr[d] = 0;
        end
        // reset between cases: the local NoC starts each case expecting a routing beat
        @(negedge clk);
        rst_n = 1'b0;
        @(negedge clk);
        rst_n = 1'b1;
        cyc = 0;
        idle = 0;
        s_fire = '0;
        d_fire = '0;
        dst_ready = '0;
        while (idle < 5 && cyc < TIMEOUT) begin
            // inputs only change at negedge; what fired is decided before the posedge
            @(negedge clk);
            for (s = 0; s < NS; s = s + 1)
                if (s_fire[s]) begin
                    s_ptr[s] = s_ptr[s] + 1;
                    src_enable[s] = 1'b0;
                end
            for (s = 0; s < NS; s = s + 1) begin
                if (s_ptr[s] >= s_n[s])
                    src_enable[s] = 1'b0;
                else if (!src_enable[s])
                    src_enable[s] = pct == 100 || $urandom_range(99) < 75;
                src_data[s*W +: W] = src_enable[s] ? s_mem[s][s_ptr[s]] : {$urandom};
            end
            // a PE that is ready stays ready until it takes a beat (like its input FIFO)
            for (d = 0; d < ND; d = d + 1)
                if (!dst_ready[d] || d_fire[d])
                    dst_ready[d] = pct == 100 || $urandom_range(99) < pct;
            #1;
            n_checked = n_checked + 1;
            s_fire = src_enable & src_ready;
            d_fire = dst_enable & dst_ready;
            for (d = 0; d < ND; d = d + 1) begin
                if (dst_enable[d] && !dst_ready[d] && !xerr) fail($sformatf("case %0d PE %0d enabled while not ready", n_cases, d));
                if (dst_enable[d] && dst_ready[d] && !xerr) begin
                    if (d_ptr[d] >= d_n[d])
                        fail($sformatf("case %0d PE %0d: extra beat %h", n_cases, d, dst_data[d*W +: W]));
                    else if (dst_data[d*W +: W] !== d_mem[d][d_ptr[d]])
                        fail($sformatf("case %0d PE %0d beat %0d: got %h exp %h", n_cases, d, d_ptr[d], dst_data[d*W +: W], d_mem[d][d_ptr[d]]));
                    d_ptr[d] = d_ptr[d] + 1;
                    n_beats = n_beats + 1;
                end
            end
            @(posedge clk);
            #1;
            if (dut.sim_error === 1'b1 && !xerr) fail($sformatf("case %0d: sim_error on a legal stream", n_cases));
            cyc = cyc + 1;
            done = 1'b1;
            for (s = 0; s < NS; s = s + 1) if (s_ptr[s] + s_fire[s] < s_n[s]) done = 1'b0;
            for (d = 0; d < ND; d = d + 1) if (d_ptr[d] < d_n[d]) done = 1'b0;
            if (xerr && dut.sim_error === 1'b1) done = 1'b1;
            idle = done ? idle + 1 : 0;
        end
        if (cyc >= TIMEOUT) fail($sformatf("case %0d: timeout", n_cases));
        @(negedge clk);
        src_enable = '0;
        n_checked = n_checked + 1;
        if (xerr && dut.sim_error !== 1'b1) fail($sformatf("case %0d: expected sim_error did not happen", n_cases));
        n_cases = n_cases + 1;
    endtask

    initial begin
        if (!$value$plusargs("vec=%s", vec_file)) vec_file = {"build/noc_local_", `KIND, "_vectors.hex"};
        fd = $fopen(vec_file, "r");
        if (fd == 0) fail("cannot open vectors");
        repeat (2) @(posedge clk);
        r = $fscanf(fd, " %c", tag);
        while (r == 1 && tag != "E") begin
            run_case();
            r = $fscanf(fd, " %c", tag);
        end
        if (n_cases == 0) fail("no vectors run");
        $display("%s: %0d cases, %0d beats delivered", `KIND, n_cases, n_beats);
        $display("PASS (%0d/%0d)", n_checked, n_checked);
        $finish;
    end

endmodule

`default_nettype wire
