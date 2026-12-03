`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_load_sw_tb : the iact input port loader as a sliding-window buffer,
// checked against golden/pe_load.py (IactSlidingWindow, write_sw_load_vectors)
//
// Per event of a sliding row:
//   P  packet: beats with random gaps; `en` randomly dropped (PE computing)
//   X  drop: the oldest segment is freed
// After each event the sw_* outputs (head / newest / tail / live / dense_base /
// full) and every live SPad entry must match.
// Half of the drops are "late": the next packet is already being sent, and the
// loader must not take its header (no SPad write) until the drop arrives.
//
// Generate first:  python golden/pe_load.py
// -----------------------------------------------------------------------------

module pe_load_sw_tb;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    logic        sparse_en, en, clear, drop;
    logic [3:0]  cfg_n_segment;
    logic [4:0]  cfg_c0u;
    logic [5:0]  cfg_m0 = 6'd0;          // weight only
    logic        in_enable, in_ready;
    logic [23:0] in_data;
    logic        addr_we, data_we;
    logic [3:0]  addr_waddr, data_waddr;
    logic [3:0]  addr_wdata;
    logic [11:0] data_wdata;
    logic [3:0]  pkt_n_segment;
    logic [4:0]  pkt_n_entry;
    logic        loaded, load_idle, pkt_done;
    logic [3:0]  sw_head, sw_newest, sw_tail, sw_live, sw_dense_base;
    logic [8:0]  sw_full;

    pe_load #(.IACT(1), .FIFO_DEPTH(2)) dut (.*);

    logic [3:0]  m_addr [9];
    logic [11:0] m_data [16];
    integer n_writes;
    always @(posedge clk) begin
        if (addr_we) begin m_addr[addr_waddr] <= addr_wdata; n_writes <= n_writes + 1; end
        if (data_we) begin m_data[data_waddr] <= data_wdata; n_writes <= n_writes + 1; end
    end

    always @(posedge clk) en <= ($urandom % 5 != 0);
    integer n_en_viol = 0;
    always @(negedge clk)
        if (rst_n && !en && (addr_we || data_we)) n_en_viol = n_en_viol + 1;

    string  vec_file;
    integer fd, r, k, ev;
    logic [7:0] tag;
    integer c_dense, c_dcw, c_n_segment, c_nev;
    integer n_rows, n_events, n_err;

    // ------------------------------------------------------------- helpers
    logic [23:0] q_beat [64];
    integer      q_nb;

    task automatic read_packet();
        logic [31:0] v;
        r = $fscanf(fd, " %h", q_nb);
        for (k = 0; k < q_nb; k = k + 1) begin r = $fscanf(fd, " %h", v); q_beat[k] = v[23:0]; end
    endtask

    task automatic send_packet();
        integer j;
        for (j = 0; j < q_nb; j = j + 1) begin
            while ($urandom % 3 == 0) begin @(posedge clk); #1; end
            in_enable = 1; in_data = q_beat[j];
            @(negedge clk);
            while (!in_ready) begin @(posedge clk); @(negedge clk); end
            @(posedge clk); #1;
            in_enable = 0;
        end
    endtask

    task automatic wait_idle();
        integer w;
        w = 0;
        @(posedge clk); #1;
        while (!load_idle && w < 3000) begin @(posedge clk); #1; w = w + 1; end
        if (w >= 3000) begin n_err = n_err + 1; $display("  row %0d event %0d: TIMEOUT", n_rows, ev); end
    endtask

    task automatic pulse_drop();
        @(posedge clk); #1; drop = 1;
        @(posedge clk); #1; drop = 0;
    endtask

    // read "E ..." + "A n ..." + "D n ..." and compare
    task automatic check_state();
        logic [31:0] h, nw, t, lv, db, fm, n, a, v;
        r = $fscanf(fd, " %c %h %h %h %h %h %h", tag, h, nw, t, lv, db, fm);
        if (sw_head !== h[3:0] || sw_newest !== nw[3:0] || sw_tail !== t[3:0] ||
            sw_live !== lv[3:0] || (!c_dense && sw_full !== fm[8:0]) || (c_dense && sw_dense_base !== db[3:0])) begin
            n_err = n_err + 1;
            if (n_err <= 10)
                $display("  row %0d event %0d: head/newest/tail/live/dbase/full got %0d/%0d/%0d/%0d/%0d/%h exp %0d/%0d/%0d/%0d/%0d/%h",
                         n_rows, ev, sw_head, sw_newest, sw_tail, sw_live, sw_dense_base, sw_full,
                         h, nw, t, lv, db, fm);
        end
        r = $fscanf(fd, " %c %h", tag, n);
        for (k = 0; k < n; k = k + 1) begin
            r = $fscanf(fd, " %h %h", a, v);
            if (m_addr[a] !== v[3:0]) begin
                n_err = n_err + 1;
                if (n_err <= 10) $display("  row %0d event %0d addr[%0d]: got %h exp %h", n_rows, ev, a, m_addr[a], v);
            end
        end
        r = $fscanf(fd, " %c %h", tag, n);
        for (k = 0; k < n; k = k + 1) begin
            r = $fscanf(fd, " %h %h", a, v);
            if (m_data[a] !== v[11:0]) begin
                n_err = n_err + 1;
                if (n_err <= 10) $display("  row %0d event %0d data[%0d]: got %h exp %h", n_rows, ev, a, m_data[a], v);
            end
        end
    endtask

    // late drop: the next packet is sent first; no SPad write may happen
    // before the drop
    integer n_late, n_early_viol;
    task automatic late_drop_then_packet();
        integer w_before, delay;
        delay = 5 + $urandom % 20;
        w_before = n_writes;
        fork
            send_packet();
            begin
                repeat (delay) @(posedge clk);
                #1;
                if (n_writes != w_before) begin
                    n_early_viol = n_early_viol + 1;
                    $display("  row %0d event %0d: header taken before the drop", n_rows, ev);
                end
                drop = 1; @(posedge clk); #1; drop = 0;
            end
        join
        wait_idle();
    endtask

    initial begin
        n_rows = 0; n_events = 0; n_err = 0; n_writes = 0; n_late = 0; n_early_viol = 0;
        in_enable = 0; in_data = 0; clear = 0; drop = 0; sparse_en = 1; en = 1;
        cfg_n_segment = 1; cfg_c0u = 1;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = "build/pe_load_sw_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/pe_load.py)", vec_file);
            $finish;
        end
        repeat (3) @(posedge clk);
        #1 rst_n = 1;

        while (!$feof(fd)) begin
            r = $fscanf(fd, " %c %h %h %h %h", tag, c_dense, c_dcw, c_n_segment, c_nev);
            if (r == 5 && tag == "S") begin
                wait_idle();
                sparse_en = !c_dense; cfg_c0u = c_dcw; cfg_n_segment = c_n_segment;
                ev = 0;
                while (ev < c_nev) begin
                    r = $fscanf(fd, " %c", tag);
                    if (tag == "P") begin
                        read_packet();
                        send_packet();
                        wait_idle();
                        check_state();
                        ev = ev + 1;
                    end else if (tag == "X") begin
                        if ($urandom % 2 && ev + 1 < c_nev) begin
                            // skip the X state, run drop late against the next packet
                            check_state_skip();
                            r = $fscanf(fd, " %c", tag);       // the following P
                            read_packet();
                            late_drop_then_packet();
                            check_state();
                            n_late = n_late + 1;
                            ev = ev + 2;
                        end else begin
                            pulse_drop();
                            check_state();
                            ev = ev + 1;
                        end
                    end
                end
                n_rows = n_rows + 1;
                n_events = n_events + c_nev;
            end
        end
        $fclose(fd);

        if (n_en_viol != 0) begin n_err = n_err + n_en_viol; $display("  %0d SPad writes while en = 0", n_en_viol); end
        n_err = n_err + n_early_viol;
        $display("  pe_load sliding window (iact): %0d rows, %0d events, %0d late drops", n_rows, n_events, n_late);
        if (n_rows == 0)
            $display("FAIL (no vectors read)");
        else if (n_err == 0)
            $display("PASS (%0d/%0d)", n_events, n_events);
        else
            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

    // consume an expected-state block without checking it
    task automatic check_state_skip();
        logic [31:0] h, nw, t, lv, db, fm, n, a, v;
        r = $fscanf(fd, " %c %h %h %h %h %h %h", tag, h, nw, t, lv, db, fm);
        r = $fscanf(fd, " %c %h", tag, n);
        for (k = 0; k < n; k = k + 1) r = $fscanf(fd, " %h %h", a, v);
        r = $fscanf(fd, " %c %h", tag, n);
        for (k = 0; k < n; k = k + 1) r = $fscanf(fd, " %h %h", a, v);
    endtask

endmodule

`default_nettype wire
