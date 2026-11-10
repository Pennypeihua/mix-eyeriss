`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// glb_agen_tb : glb_agen against golden/glb.py (agen_addrs).
// Every address of every run in order, with random advance; a start while
// active must not disturb the run; no address after the last one.
// The first error prints FAIL and ends the run.
// Generate first:  python golden/glb.py
// -----------------------------------------------------------------------------

module glb_agen_tb;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    logic        start = 1'b0, advance = 1'b0;
    logic [8:0]  cfg_base = '0, cfg_stride = '0;
    logic [9:0]  cfg_len = '0;
    logic [7:0]  cfg_repeat = '0;
    wire         active;
    wire  [8:0]  addr;

    glb_agen dut (.*);

    string  vec_file;
    integer fd, r, n_checked = 0, n_runs = 0;
    logic [7:0] tag;

    task automatic fail(input string msg);
        $display("ERROR t=%0t %s", $time, msg);
        $display("FAIL (1 errors)");
        $finish;
    endtask

    task automatic run_case();
        integer base, len, stride, rep, pct, n, k, want;
        logic   moved;
        r = $fscanf(fd, " %h %h %h %h %h %h", base, len, stride, rep, pct, n);
        @(negedge clk);
        cfg_base = base[8:0];  cfg_len = len[9:0];  cfg_stride = stride[8:0];  cfg_repeat = rep[7:0];
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        for (k = 0; k < n; k = k + 1) begin
            r = $fscanf(fd, " %h", want);
            // wait until this cycle advances; addr must hold meanwhile
            moved = 1'b0;
            while (!moved) begin
                n_checked = n_checked + 1;
                if (active !== 1'b1) fail($sformatf("run %0d: not active at beat %0d/%0d", n_runs, k, n));
                if (addr !== want[8:0]) fail($sformatf("run %0d beat %0d: addr %0d exp %0d", n_runs, k, addr, want));
                advance = pct == 100 || $urandom_range(99) < pct;
                // a start during the run is ignored, with other fields on the inputs
                start = k % 7 == 3;
                cfg_base = start ? 9'h155 : base[8:0];
                @(negedge clk);
                moved = advance;
            end
            advance = 1'b0;
            start = 1'b0;
        end
        repeat (2) begin
            n_checked = n_checked + 1;
            if (active !== 1'b0) fail($sformatf("run %0d: still active after %0d beats", n_runs, n));
            @(negedge clk);
        end
        n_runs = n_runs + 1;
    endtask

    initial begin
        if (!$value$plusargs("vec=%s", vec_file)) vec_file = "build/glb_agen_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) fail("cannot open vectors");
        repeat (3) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;
        r = $fscanf(fd, " %c", tag);
        while (r == 1 && tag != "E") begin
            run_case();
            r = $fscanf(fd, " %c", tag);
        end
        if (n_runs == 0) fail("no vectors run");
        $display("%0d runs", n_runs);
        $display("PASS (%0d/%0d)", n_checked, n_checked);
        $finish;
    end

endmodule

`default_nettype wire
