`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// glb_mem_tb : glb_mem against golden/glb.py, one size per -DIACT / -DPSUM,
// -DRAM_LUT for ram_style = distributed (same behaviour expected).
// Read data 1 cycle later, held while re = 0; a same-cycle read and write of one
// address must return X in simulation, so nothing can rely on it.
// The first error prints FAIL and ends the run.
// Generate first:  python golden/glb.py
// -----------------------------------------------------------------------------

`ifdef IACT
  `define DEPTH 512
  `define WIDTH 24
  `define KIND "iact"
`elsif PSUM
  `define DEPTH 384
  `define WIDTH 40
  `define KIND "psum"
`endif
`ifdef RAM_LUT
  `define STYLE "distributed"
`else
  `define STYLE "block"
`endif

module glb_mem_tb;

    localparam W = `WIDTH;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic         re = 1'b0, we = 1'b0;
    logic [8:0]   raddr = '0, waddr = '0;
    logic [W-1:0] wdata = '0;
    wire  [W-1:0] rdata;

    glb_mem #(.DEPTH(`DEPTH), .WIDTH(W), .ADDR_W(9), .RAM_STYLE(`STYLE)) dut (.*);

    string  vec_file;
    integer fd, r, n_checked = 0, n_cycles = 0, n_collide = 0;
    logic [7:0] tag;

    task automatic fail(input string msg);
        $display("ERROR t=%0t %s", $time, msg);
        $display("FAIL (1 errors)");
        $finish;
    endtask

    logic [W-1:0] last_read;
    logic         have_read = 1'b0;

    task automatic run_line();
        integer ire, iwe, collide, check;
        logic [8:0]   ra, wa;
        logic [W-1:0] v, want;
        r = $fscanf(fd, " %h %h %h %h %h %h %h %h", ire, iwe, ra, wa, v, collide, check, want);
        @(negedge clk);
        re = ire[0];  we = iwe[0];  raddr = ra;  waddr = wa;  wdata = v;
        @(negedge clk);
        re = 1'b0;  we = 1'b0;
        n_cycles = n_cycles + 1;
        if (collide) begin
            n_collide = n_collide + 1;
            n_checked = n_checked + 1;
            if (!$isunknown(rdata)) fail($sformatf("collision at %0d returned %h, expected X", ra, rdata));
            have_read = 1'b0;
        end else if (check) begin
            n_checked = n_checked + 1;
            if (rdata !== want) fail($sformatf("read %0d: got %h exp %h", ra, rdata, want));
            last_read = rdata;
            have_read = 1'b1;
        end else if (ire == 0 && have_read) begin      // re = 0: rdata holds
            n_checked = n_checked + 1;
            if (rdata !== last_read) fail($sformatf("rdata changed without re: %h -> %h", last_read, rdata));
        end else if (ire != 0) begin
            have_read = 1'b0;                          // read of an unwritten entry
        end
    endtask

    initial begin
        if (!$value$plusargs("vec=%s", vec_file)) vec_file = {"build/glb_mem_", `KIND, "_vectors.hex"};
        fd = $fopen(vec_file, "r");
        if (fd == 0) fail("cannot open vectors");
        r = $fscanf(fd, " %c", tag);
        while (r == 1 && tag != "E") begin
            run_line();
            r = $fscanf(fd, " %c", tag);
        end
        if (n_cycles == 0 || n_collide == 0) fail("no vectors or no collisions run");
        $display("%s %s: %0d cycles, %0d collisions", `KIND, `STYLE, n_cycles, n_collide);
        $display("PASS (%0d/%0d)", n_checked, n_checked);
        $finish;
    end

endmodule

`default_nettype wire
