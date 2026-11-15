`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// top_board_selftest_tb : the eyeriss_top 1x1 self-test must
//   1. PASS with no gaps
//   2. PASS with gaps and back-pressure
//   3. FAIL with fault injection (the checker really compares)
// Prints the cycles of every layer: the numbers to expect on the board.
// Reference: rtl/board/top_board_rom.v, generated from build/top_1x1_vectors.hex.
// -----------------------------------------------------------------------------

module top_board_selftest_tb;

    reg clk = 1'b0, rst_n = 1'b0, gap_en = 1'b0, fault_en = 1'b0;
    always #10 clk = ~clk;     // 50 MHz, as on the board

    wire        busy, pass, fail;
    wire [13:0] n_checked;
    wire [31:0] cycles;
    wire [2:0]  layer;
    integer     n_err = 0;

    top_board_selftest dut (.*);

    // cycles of each layer, from S_START to S_CHECK
    integer t0;
    always @(posedge clk)
        if (rst_n) begin
            if (dut.st == dut.S_START) t0 = cycles;
            if (dut.st == dut.S_CHECK) $display("    layer %0d: %0d cycles", layer, cycles - t0);
        end

    task run(input g, input f, input want_pass, input [8*16-1:0] name);
        integer t;
        begin
            rst_n = 0; gap_en = g; fault_en = f;
            repeat (20) @(posedge clk);
            #1 rst_n = 1;
            $display("  %0s:", name);
            t = 0;
            while (busy && t < 20000000) begin @(posedge clk); t = t + 1; end
            repeat (4) @(posedge clk);
            #1;
            $display("  %0s: pass=%b fail=%b checked=%0d cycles=%0d layer=%0d", name, pass, fail,
                     n_checked, cycles, layer);
            if (want_pass ? !(pass === 1'b1 && fail === 1'b0 && n_checked == 512)
                          : !(pass === 1'b0 && fail === 1'b1))
                n_err = n_err + 1;
        end
    endtask

    initial begin
        run(1'b0, 1'b0, 1'b1, "no gaps");
        run(1'b1, 1'b0, 1'b1, "gaps");
        run(1'b0, 1'b1, 1'b0, "fault injection");
        if (n_err == 0) $display("PASS (3/3)");
        else            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
