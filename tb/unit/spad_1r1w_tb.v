`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_1r1w_tb : checks the four 1R1W PE scratchpads against golden/spad.py
//
// Pick the DUT at compile time with one of:
//   -DSPAD_IACT_ADDR  -DSPAD_IACT_DATA  -DSPAD_WEIGHT_ADDR  -DSPAD_WEIGHT_DATA
//
// Vector file (one line per clock, hex):
//   <we> <waddr> <wdata> <re> <raddr> <valid> <exp_rdata>
// Generate first:  python golden/spad.py
// Override path:   vvp build/<name>_tb +vec=<file>
// -----------------------------------------------------------------------------

module spad_1r1w_tb;

`ifdef SPAD_IACT_ADDR
    localparam DEPTH = 9,  WIDTH = 4;
    localparam string NAME = "iact_addr";
`elsif SPAD_IACT_DATA
    localparam DEPTH = 16, WIDTH = 12;
    localparam string NAME = "iact_data";
`elsif SPAD_WEIGHT_ADDR
    localparam DEPTH = 16, WIDTH = 7;
    localparam string NAME = "weight_addr";
`elsif SPAD_WEIGHT_DATA
    localparam DEPTH = 96, WIDTH = 24;
    localparam string NAME = "weight_data";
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
    logic             we, re;
    logic [AW-1:0]    waddr, raddr;
    logic [WIDTH-1:0] wdata, rdata, exp_rdata;
    logic             valid;

`ifdef SPAD_IACT_ADDR
    spad_iact_addr   dut (.*);
`elsif SPAD_IACT_DATA
    spad_iact_data   dut (.*);
`elsif SPAD_WEIGHT_ADDR
    spad_weight_addr dut (.*);
`elsif SPAD_WEIGHT_DATA
    spad_weight_data dut (.*);
`endif

    always #5 clk = ~clk;

    string  vec_file;
    integer fd, r, n_total, n_checked, n_err;

    initial begin
        n_total = 0; n_checked = 0; n_err = 0;
        we = 0; re = 0; waddr = 0; raddr = 0; wdata = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = {"build/spad_", NAME, "_vectors.hex"};
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/spad.py)", vec_file);
            $finish;
        end

        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h %h %h %h %h %h\n",
                        we, waddr, wdata, re, raddr, valid, exp_rdata);
            if (r == 7) begin
                @(posedge clk);         // inputs were set while clk was low
                #1;
                n_total = n_total + 1;
                if (valid) begin
                    n_checked = n_checked + 1;
                    if (rdata !== exp_rdata) begin
                        n_err = n_err + 1;
                        if (n_err <= 10)
                            $display("  mismatch cycle %0d: we=%b wa=%0d re=%b ra=%0d got=%h exp=%h",
                                     n_total, we, waddr, re, raddr, rdata, exp_rdata);
                    end
                end
                @(negedge clk);
            end
        end
        $fclose(fd);

        $display("  spad_%s (%0dx%0db): %0d cycles, %0d reads checked",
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
