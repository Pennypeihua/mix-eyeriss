`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_psum_tb : checks the 2R2W psum scratchpad against golden/spad.py
//
// Vector file (one line per clock, hex):
//   <we0> <we1> <waddr0> <waddr1> <wdata0> <wdata1> <re0> <re1>
//   <raddr0> <raddr1> <valid0> <valid1> <exp_rdata0> <exp_rdata1>
// Generate first:  python golden/spad.py
// Override path:   vvp build/spad_psum_tb +vec=<file>
// -----------------------------------------------------------------------------

module spad_psum_tb;

    localparam DEPTH = 32, WIDTH = 20;
    localparam AW = $clog2(DEPTH);

    logic             clk = 1'b0;
    logic             we0, we1, re0, re1;
    logic [AW-1:0]    waddr0, waddr1, raddr0, raddr1;
    logic [WIDTH-1:0] wdata0, wdata1, rdata0, rdata1;
    logic             valid0, valid1;
    logic [WIDTH-1:0] exp0, exp1;

    spad_psum dut (.*);

    always #5 clk = ~clk;

    string  vec_file;
    integer fd, r, n_total, n_checked, n_err;

    task automatic check(input integer port, input logic [WIDTH-1:0] got,
                         input logic [WIDTH-1:0] exp);
        n_checked = n_checked + 1;
        if (got !== exp) begin
            n_err = n_err + 1;
            if (n_err <= 10)
                $display("  mismatch cycle %0d port %0d: got=%h exp=%h", n_total, port, got, exp);
        end
    endtask

    initial begin
        n_total = 0; n_checked = 0; n_err = 0;
        {we0, we1, re0, re1} = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = "build/spad_psum_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/spad.py)", vec_file);
            $finish;
        end

        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                        we0, we1, waddr0, waddr1, wdata0, wdata1, re0, re1,
                        raddr0, raddr1, valid0, valid1, exp0, exp1);
            if (r == 14) begin
                @(posedge clk);
                #1;
                n_total = n_total + 1;
                if (valid0) check(0, rdata0, exp0);
                if (valid1) check(1, rdata1, exp1);
                @(negedge clk);
            end
        end
        $fclose(fd);

        $display("  spad_psum (%0dx%0db, 2R2W): %0d cycles, %0d reads checked",
                 DEPTH, WIDTH, n_total, n_checked);
        if (n_checked == 0)
            $display("FAIL (no vectors checked)");
        else if (n_err == 0)
            $display("PASS (%0d/%0d)", n_checked, n_checked);
        else
            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
