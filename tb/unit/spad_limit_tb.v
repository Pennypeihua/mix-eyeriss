`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// spad_limit_tb : the simulation-only SPad limit checks (Eyeriss v2 §IV-A,
// Fig. 17): iact addr 9, iact data 16, weight addr 16, weight data 96, psum 32.
// For each one: exactly at the limit raises nothing, one over raises the flag.
// The iact data check also counts what is already in the sliding-window buffer.
//
// Compile with -DSPAD_LIMIT_TEST so the modules keep running after the error.
// Packet format: golden/pe_load.py (header, address beats, data beats).
// -----------------------------------------------------------------------------

module spad_limit_tb;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    // ------------------------------------------------------------ iact port
    logic        sparse_en = 1'b1, drop = 1'b0;
    logic [3:0]  cfg_n_segment = 4'd9;
    logic [4:0]  cfg_c0u = 5'd0;
    logic        i_enable = 1'b0;
    wire         i_ready;
    logic [23:0] i_data = '0;

    pe_load #(.IACT(1)) u_iact (
        .clk(clk), .rst_n(rst_n), .sparse_en(sparse_en), .en(1'b1), .clear(1'b0), .drop(drop),
        .cfg_n_segment(cfg_n_segment), .cfg_c0u(cfg_c0u), .cfg_m0(6'd0),
        .in_enable(i_enable), .in_ready(i_ready), .in_data(i_data),
        .addr_we(), .addr_waddr(), .addr_wdata(), .data_we(), .data_waddr(), .data_wdata(),
        .pkt_n_segment(), .pkt_n_entry(), .loaded(), .load_idle(), .pkt_done(),
        .sw_head(), .sw_newest(), .sw_tail(), .sw_live(), .sw_dense_base(), .sw_full());

    // ------------------------------------------------------------ weight port
    logic        w_sparse = 1'b1;
    logic [5:0]  w_m0 = 6'd1;            // dense weights: values per column
    logic        w_enable = 1'b0;
    wire         w_ready;
    logic [23:0] w_data = '0;

    pe_load #(.IACT(0)) u_wght (
        .clk(clk), .rst_n(rst_n), .sparse_en(w_sparse), .en(1'b1), .clear(1'b0), .drop(1'b0),
        .cfg_n_segment(4'd0), .cfg_c0u(5'd0), .cfg_m0(w_m0),
        .in_enable(w_enable), .in_ready(w_ready), .in_data(w_data),
        .addr_we(), .addr_waddr(), .addr_wdata(), .data_we(), .data_waddr(), .data_wdata(),
        .pkt_n_segment(), .pkt_n_entry(), .loaded(), .load_idle(), .pkt_done(),
        .sw_head(), .sw_newest(), .sw_tail(), .sw_live(), .sw_dense_base(), .sw_full());

    // ------------------------------------------------------------ psum
    logic [5:0]  cfg_m0 = 6'd1;
    logic        win_clear = 1'b0, out_start = 1'b0;

    pe_psum u_psum (
        .clk(clk), .rst_n(rst_n), .cfg_m0(cfg_m0), .cfg_mode(`MODE_INT8), .iact_signed(1'b1),
        .win_clear(win_clear),
        .in_valid(1'b0), .in_iact(8'd0), .in_row(12'd0), .in_wght(16'd0), .in_gated(2'd0), .busy(),
        .ps_re0(), .ps_raddr0(), .ps_rdata0(20'd0), .ps_re1(), .ps_raddr1(), .ps_rdata1(20'd0),
        .ps_we0(), .ps_waddr0(), .ps_wdata0(), .ps_we1(), .ps_waddr1(), .ps_wdata1(),
        .out_start(out_start), .out_done(),
        .psum_in_enable(1'b0), .psum_in_ready(), .psum_in_data(40'd0),
        .psum_out_enable(), .psum_out_ready(1'b1), .psum_out_data(), .psum_out_last());

    integer n_checked = 0, n_err = 0;

    // ------------------------------------------------------------ helpers
    task automatic send(input logic iact, input logic [23:0] v);
        @(negedge clk);
        if (iact) begin i_enable = 1'b1; i_data = v; end
        else      begin w_enable = 1'b1; w_data = v; end
        @(posedge clk);
        while (!(iact ? i_ready : w_ready)) @(posedge clk);
        @(negedge clk);
        i_enable = 1'b0;
        w_enable = 1'b0;
    endtask

    task automatic wait_idle(input logic iact);
        repeat (2) @(posedge clk);
        while (!(iact ? u_iact.load_idle : u_wght.load_idle)) @(posedge clk);
        @(posedge clk);
    endtask

    // sparse iact: pkt_n_segment segments, words spread over them, all non-zero
    task automatic iact_sparse(input integer pkt_n_segment, input integer pkt_n_entry, input logic hdr_reset);
        integer k, rel;
        logic [23:0] b;
        send(1'b1, {14'b0, hdr_reset, 5'(pkt_n_entry), 4'(pkt_n_segment)});
        for (k = 0; k < pkt_n_segment; k = k + 6) begin             // 6 relative starts per beat
            b = '0;
            for (int j = 0; j < 6; j = j + 1)
                if (k + j < pkt_n_segment) b[j*4 +: 4] = 4'((k + j) * pkt_n_entry / pkt_n_segment);
            send(1'b1, b);
        end
        for (k = 0; k < pkt_n_entry; k = k + 2) send(1'b1, {12'h001, 12'h001});
        wait_idle(1'b1);
    endtask

    task automatic iact_dense(input integer pkt_n_segment, input integer pkt_n_entry, input logic hdr_reset);
        integer k;
        send(1'b1, {14'b0, hdr_reset, 5'(pkt_n_entry), 4'(pkt_n_segment)});
        for (k = 0; k < pkt_n_entry; k = k + 3) send(1'b1, {8'd1, 8'd1, 8'd1});
        wait_idle(1'b1);
    endtask

    // sparse weight: pkt_n_segment columns, starts 0, 1, 2 ... (in entries)
    task automatic weight_packet(input integer pkt_n_segment, input integer pkt_n_entry);
        integer k;
        logic [23:0] b;
        send(1'b0, {12'b0, 7'(pkt_n_entry), 5'(pkt_n_segment)});
        if (w_sparse)
            for (k = 0; k < pkt_n_segment; k = k + 3) begin          // 3 starts per beat
                b = '0;
                for (int j = 0; j < 3; j = j + 1)
                    if (k + j < pkt_n_segment) b[j*7 +: 7] = 7'((k + j) < pkt_n_entry ? k + j : pkt_n_entry);
                send(1'b0, b);
            end
        for (k = 0; k < pkt_n_entry; k = k + 1) send(1'b0, {12'h101, 12'h101});
        wait_idle(1'b0);
    endtask

    // dense weight: n_col columns of m0 values, 3 values per beat, each column
    // on new beats; pkt_n_entry = n_col * ceil(m0 / 2)
    task automatic weight_dense_packet(input integer n_col, input integer m0);
        integer c, k;
        w_m0 = 6'(m0);
        send(1'b0, {12'b0, 7'(n_col * ((m0 + 1) / 2)), 5'(n_col)});
        for (c = 0; c < n_col; c = c + 1)
            for (k = 0; k < (m0 + 2) / 3; k = k + 1) send(1'b0, 24'h010101);
        wait_idle(1'b0);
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

    task automatic pulse_psum(input integer m0);
        @(negedge clk);
        cfg_m0 = 6'(m0);
        win_clear = 1'b1;
        @(negedge clk);
        win_clear = 1'b0;
        out_start = 1'b1;
        @(negedge clk);
        out_start = 1'b0;
        repeat (40) @(negedge clk);                          // let the output phase finish
    endtask

    task automatic expect_flag(input string name, input logic got, input logic want);
        n_checked = n_checked + 1;
        if (got !== want) begin
            n_err = n_err + 1;
            $display("ERROR %s: flag %b, expected %b", name, got, want);
        end
    endtask

    initial begin
        // -------------------------------------------------- iact addr: 9 segments
        restart();
        iact_sparse(9, 9, 1'b1);
        expect_flag("iact addr, 9 segments", u_iact.sim_limit_error, 1'b0);
        restart();
        cfg_n_segment = 4'd10;                                    // let the header through
        iact_sparse(10, 10, 1'b1);
        expect_flag("iact addr, 10 segments", u_iact.sim_limit_error, 1'b1);
        cfg_n_segment = 4'd9;

        // -------------------------------------------------- iact data: 16 words
        restart();
        iact_sparse(1, 16, 1'b1);
        expect_flag("iact data, one packet, 16 words", u_iact.sim_limit_error, 1'b0);
        restart();
        iact_sparse(1, 17, 1'b1);
        expect_flag("iact data, one packet, 17 words", u_iact.sim_limit_error, 1'b1);
        restart();
        iact_sparse(1, 10, 1'b1);
        iact_sparse(1, 6, 1'b0);
        expect_flag("iact data, 10 + 6 words", u_iact.sim_limit_error, 1'b0);
        iact_sparse(1, 1, 1'b0);
        expect_flag("iact data, 10 + 6 + 1 words", u_iact.sim_limit_error, 1'b1);
        restart();
        iact_sparse(1, 10, 1'b1);
        iact_sparse(1, 6, 1'b0);
        drop_one();
        iact_sparse(1, 10, 1'b0);
        expect_flag("iact data, 10 + 6, drop 10, + 10 words", u_iact.sim_limit_error, 1'b0);
        restart();
        iact_sparse(1, 8, 1'b1);
        iact_sparse(1, 8, 1'b0);
        iact_sparse(1, 16, 1'b1);
        expect_flag("iact data, 16 words, reset, 16 words", u_iact.sim_limit_error, 1'b0);
        restart();
        sparse_en = 1'b0;
        cfg_c0u   = 5'd12;
        iact_dense(1, 12, 1'b1);
        expect_flag("iact data, dense 12 words", u_iact.sim_limit_error, 1'b0);
        iact_dense(1, 12, 1'b0);
        expect_flag("iact data, dense 12 + 12 words (C0=3, S=5, U=4)", u_iact.sim_limit_error, 1'b1);
        restart();
        iact_dense(1, 12, 1'b1);
        drop_one();
        iact_dense(1, 12, 1'b0);
        expect_flag("iact data, dense 12, drop 12, + 12 words", u_iact.sim_limit_error, 1'b0);
        sparse_en = 1'b1;

        // -------------------------------------------------- weight addr: 16 columns
        restart();
        weight_packet(16, 16);
        expect_flag("weight addr, 16 columns", u_wght.sim_limit_error, 1'b0);
        restart();
        weight_packet(17, 17);
        expect_flag("weight addr, 17 columns", u_wght.sim_limit_error, 1'b1);

        // -------------------------------------------------- weight data: 96 entries
        restart();
        weight_packet(1, 96);
        expect_flag("weight data, 96 entries", u_wght.sim_limit_error, 1'b0);
        restart();
        weight_packet(1, 97);
        expect_flag("weight data, 97 entries", u_wght.sim_limit_error, 1'b1);
        restart();
        w_sparse = 1'b0;
        weight_dense_packet(16, 12);
        expect_flag("weight data, dense, 16 columns x M0 12 = 96 entries", u_wght.sim_limit_error, 1'b0);
        restart();
        weight_dense_packet(16, 13);
        expect_flag("weight data, dense, 16 columns x M0 13 = 112 entries", u_wght.sim_limit_error, 1'b1);
        w_sparse = 1'b1;

        // -------------------------------------------------- psum: M0 = 32
        restart();
        pulse_psum(32);
        expect_flag("psum, M0 = 32", u_psum.sim_limit_error, 1'b0);
        restart();
        pulse_psum(33);
        expect_flag("psum, M0 = 33", u_psum.sim_limit_error, 1'b1);

        if (n_err == 0) $display("PASS (%0d/%0d)", n_checked, n_checked);
        else            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
