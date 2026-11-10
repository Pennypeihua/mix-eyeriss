`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_load_overflow_tb : the simulation-only iact word check in pe_load.
// An iact SPad holds 16 words (Eyeriss v2 Fig. 17): the flag must stay low at
// exactly 16 words and rise above 16, counting what is already in the ring.
//
// Compile with -DPE_LOAD_OVERFLOW_TEST so pe_load keeps running after the error.
// Packet format: golden/pe_load.py (header, address beats, data beats).
// -----------------------------------------------------------------------------

module pe_load_overflow_tb;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    logic        sparse_en = 1'b1, drop = 1'b0;
    logic [3:0]  cfg_n_seg = 4'd9;
    logic [4:0]  cfg_dcw = 5'd0;
    logic        in_enable = 1'b0;
    wire         in_ready;
    logic [23:0] in_data = '0;

    pe_load #(.IACT(1)) dut (
        .clk(clk), .rst_n(rst_n), .sparse_en(sparse_en), .en(1'b1), .clear(1'b0), .drop(drop),
        .cfg_n_seg(cfg_n_seg), .cfg_dcw(cfg_dcw),
        .in_enable(in_enable), .in_ready(in_ready), .in_data(in_data),
        .addr_we(), .addr_waddr(), .addr_wdata(), .data_we(), .data_waddr(), .data_wdata(),
        .n_cols(), .fill(), .loaded(), .ld_idle(), .pkt_done(),
        .ring_head(), .ring_newest(), .ring_tail(), .ring_live(), .ring_dbase(), .ring_full());

    integer n_checked = 0, n_err = 0;

    task automatic beat(input logic [23:0] v);
        @(negedge clk);
        in_enable = 1'b1;
        in_data   = v;
        @(posedge clk);
        while (!in_ready) @(posedge clk);
        @(negedge clk);
        in_enable = 1'b0;
    endtask

    task automatic wait_idle();
        repeat (2) @(posedge clk);
        while (!dut.ld_idle) @(posedge clk);
        @(posedge clk);
    endtask

    // one segment, all words non-zero
    task automatic sparse_packet(input integer fill, input logic rst_ring);
        integer k;
        beat({14'b0, rst_ring, 5'(fill), 4'd1});            // n_cols = 1
        beat(24'd0);                                        // relative start 0
        for (k = 0; k < fill; k = k + 2) beat({12'h001, 12'h001});
        wait_idle();
    endtask

    task automatic dense_packet(input integer n_cols, input integer fill, input logic rst_ring);
        integer k;
        beat({14'b0, rst_ring, 5'(fill), 4'(n_cols)});
        for (k = 0; k < fill; k = k + 3) beat({8'd1, 8'd1, 8'd1});
        wait_idle();
    endtask

    task automatic restart();
        @(negedge clk);
        rst_n = 1'b0;
        repeat (2) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;
    endtask

    task automatic drop_one();
        @(negedge clk);
        drop = 1'b1;
        @(negedge clk);
        drop = 1'b0;
    endtask

    task automatic expect_flag(input string name, input logic want);
        n_checked = n_checked + 1;
        if (dut.sim_word_overflow !== want) begin
            n_err = n_err + 1;
            $display("ERROR %s: flag %b, expected %b", name, dut.sim_word_overflow, want);
        end
    endtask

    initial begin
        restart();
        sparse_en = 1'b1;
        sparse_packet(16, 1'b1);
        expect_flag("one packet, 16 words", 1'b0);

        restart();
        sparse_packet(17, 1'b1);
        expect_flag("one packet, 17 words", 1'b1);

        restart();
        sparse_packet(10, 1'b1);
        sparse_packet(6, 1'b0);
        expect_flag("10 + 6 words", 1'b0);
        sparse_packet(2, 1'b0);
        expect_flag("10 + 6 + 2 words", 1'b1);

        restart();
        sparse_packet(10, 1'b1);
        sparse_packet(7, 1'b0);
        expect_flag("10 + 7 words", 1'b1);

        restart();
        sparse_packet(10, 1'b1);
        sparse_packet(6, 1'b0);
        drop_one();
        sparse_packet(10, 1'b0);
        expect_flag("10 + 6, drop 10, + 10 words", 1'b0);

        restart();
        sparse_packet(8, 1'b1);
        sparse_packet(8, 1'b0);
        sparse_packet(16, 1'b1);
        expect_flag("16 words, reset, 16 words", 1'b0);

        restart();
        sparse_en = 1'b0;
        cfg_dcw   = 5'd12;
        dense_packet(1, 12, 1'b1);
        expect_flag("dense, 12 words", 1'b0);
        dense_packet(1, 12, 1'b0);
        expect_flag("dense, 12 + 12 words (C0=3, S=5, U=4)", 1'b1);

        restart();
        dense_packet(1, 12, 1'b1);
        drop_one();
        dense_packet(1, 12, 1'b0);
        expect_flag("dense, 12, drop 12, + 12 words", 1'b0);

        if (n_err == 0) $display("PASS (%0d/%0d)", n_checked, n_checked);
        else            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
