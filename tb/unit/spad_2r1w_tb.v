`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_2r1w_tb : checks the two 2R1W CSC address scratchpads against
// golden/spad.py
//
// Pick the DUT at compile time with one of:
//   -DSPAD_IACT_ADDR  -DSPAD_WEIGHT_ADDR
//
// Vector file (one line per clock, hex):
//   <we> <waddr> <wdata> <re0> <re1> <raddr0> <raddr1>
//   <valid0> <valid1> <exp_rdata0> <exp_rdata1>
// Generate first:  python golden/spad.py
// Override path:   vvp build/<name>_tb +vec=<file>
// -----------------------------------------------------------------------------

module spad_2r1w_tb;

`ifdef SPAD_IACT_ADDR
    localparam DEPTH = 9,  WIDTH = 4;
    localparam string NAME = "iact_addr";
`elsif SPAD_WEIGHT_ADDR
    localparam DEPTH = 16, WIDTH = 7;
    localparam string NAME = "weight_addr";
`else
    initial begin
        $display("FAIL (no DUT selected: compile with -DSPAD_<NAME>)");
        $finish;
    end
    localparam DEPTH = 2, WIDTH = 1;
    localparam string NAME = "none";
`endif
    localparam AW = $clog2(DEPTH);

    logic             clk = 1'b0;
    logic             we, re0, re1;
    logic [AW-1:0]    waddr, raddr0, raddr1;
    logic [WIDTH-1:0] wdata, rdata0, rdata1;
    logic             valid0, valid1;
    logic [WIDTH-1:0] exp0, exp1;

`ifdef SPAD_IACT_ADDR
    spad_iact_addr   dut (.*);
`elsif SPAD_WEIGHT_ADDR
    spad_weight_addr dut (.*);
`endif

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
        {we, re0, re1} = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = {"build/spad_", NAME, "_vectors.hex"};
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/spad.py)", vec_file);
            $finish;
        end

        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h\n",
                        we, waddr, wdata, re0, re1, raddr0, raddr1,
                        valid0, valid1, exp0, exp1);
            if (r == 11) begin
                @(posedge clk);
                #1;
                n_total = n_total + 1;
                if (valid0) check(0, rdata0, exp0);
                if (valid1) check(1, rdata1, exp1);
                @(negedge clk);
            end
        end
        $fclose(fd);

        $display("  spad_%s (%0dx%0db, 2R1W): %0d cycles, %0d reads checked",
                 NAME, DEPTH, WIDTH, n_total, n_checked);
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
