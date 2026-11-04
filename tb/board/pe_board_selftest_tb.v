`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_board_selftest_tb : the self-test must
//   1. PASS with no gaps
//   2. PASS with gaps and back-pressure
//   3. FAIL with fault injection (the checker really compares)
// Reference: rtl/board/pe_board_rom.v, generated from the golden vectors.
// -----------------------------------------------------------------------------

module pe_board_selftest_tb;

    reg clk = 1'b0, rst_n = 1'b0, gap_en = 1'b0, fault_en = 1'b0;
    always #10 clk = ~clk;     // 50 MHz, as on the board

    wire        busy, pass, fail;
    wire [13:0] n_checked;
    wire [31:0] cycles;
    integer     n_err = 0;

    pe_board_selftest dut (.*);

    task run(input g, input f, input want_pass, input [8*16-1:0] name);
        integer t;
        begin
            rst_n = 0; gap_en = g; fault_en = f;
            repeat (20) @(posedge clk);
            #1 rst_n = 1;
            t = 0;
            while (busy && t < 20000000) begin @(posedge clk); t = t + 1; end
            repeat (4) @(posedge clk);
            #1;
            $display("  %0s: pass=%b fail=%b checked=%0d cycles=%0d", name, pass, fail, n_checked, cycles);
            if (want_pass ? !(pass === 1'b1 && fail === 1'b0) : !(pass === 1'b0 && fail === 1'b1))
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
