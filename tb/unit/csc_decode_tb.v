`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// csc_decode_tb : csc_decode + the real address / data SPads, checked against
// golden/csc_decode.py (column_beats)
//
// Pick the configuration at compile time:
//   -DIACT    LANES = 1, spad_iact_addr (9×4b)    + spad_iact_data (16×12b)
//   -DWEIGHT  LANES = 2, spad_weight_addr (16×7b) + spad_weight_data (96×24b)
//
// Per test case: load the SPads through their write ports, then drive the
// column requests and collect output beats. Stall pattern rotates per case:
//   0 = full speed (requests back-to-back, out_ready = 1) -> also checks that
//       cycles <= words + empty_columns + 2 (no bubbles between columns)
//   1 = random gaps between requests
//   2 = random gaps + random out_ready back-pressure
//
// Vector file format: see golden/csc_decode.py (write_rtl_vectors).
// Generate first:  python golden/csc_decode.py
// Override path:   vvp build/csc_decode_<kind>_tb +vec=<file>
// -----------------------------------------------------------------------------

module csc_decode_tb;

`ifdef IACT
    localparam LANES = 1, ADDR_DEPTH = 9,  ADDR_W = 4, DATA_DEPTH = 16;
    localparam string KIND = "iact";
`elsif WEIGHT
    localparam LANES = 2, ADDR_DEPTH = 16, ADDR_W = 7, DATA_DEPTH = 96;
    localparam string KIND = "weight";
`else
    initial begin
        $display("FAIL (no configuration selected: compile with -DIACT or -DWEIGHT)");
        $finish;
    end
    localparam LANES = 1, ADDR_DEPTH = 9,  ADDR_W = 4, DATA_DEPTH = 16;
    localparam string KIND = "none";
`endif
    localparam COUNT_W = 4, DATA_W = 8, PAIR_W = COUNT_W + DATA_W;
    localparam ROW_W   = 6, SIDE_W = 12;
    localparam ADDR_AW = $clog2(ADDR_DEPTH);
    localparam DATA_AW = $clog2(DATA_DEPTH);
    localparam PW      = $clog2(DATA_DEPTH + 1);
    localparam CW      = $clog2(ADDR_DEPTH + 1);
    localparam MAX_Q   = 4096;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    // config
    logic          sparse_en;
    logic [CW-1:0] cfg_n_cols;
    logic [PW-1:0] cfg_fill, cfg_dense_col_words;

    // request / output
    logic                     req_enable, req_ready;
    logic [ADDR_AW-1:0]       req_col;
    logic [SIDE_W-1:0]        req_side;
    logic                     out_enable, out_ready, out_last;
    logic [ADDR_AW-1:0]       out_col;
    logic [SIDE_W-1:0]        out_side;
    logic [LANES*ROW_W-1:0]   out_row;
    logic [LANES*DATA_W-1:0]  out_data;
    logic [LANES-1:0]         out_gated;
    logic                     idle;
    logic [ADDR_AW-1:0]       req_rel = '0, ring_newest = '0;
    logic [DATA_AW-1:0]       ring_tail = '0, ring_dbase = '0;
    logic [ADDR_DEPTH-1:0]    ring_full = '0;

    // SPad ports
    logic                       a_we, d_we;
    logic [ADDR_AW-1:0]         a_waddr;
    logic [ADDR_W-1:0]          a_wdata;
    logic [DATA_AW-1:0]         d_waddr;
    logic [LANES*PAIR_W-1:0]    d_wdata;
    logic                       addr_re0, addr_re1, data_re;
    logic [ADDR_AW-1:0]         addr_raddr0, addr_raddr1;
    logic [ADDR_W-1:0]          addr_rdata0, addr_rdata1;
    logic [DATA_AW-1:0]         data_raddr;
    logic [LANES*PAIR_W-1:0]    data_rdata;

`ifdef WEIGHT
    spad_weight_addr u_addr (
`else
    spad_iact_addr   u_addr (
`endif
        .clk(clk), .we(a_we), .waddr(a_waddr), .wdata(a_wdata),
        .re0(addr_re0), .raddr0(addr_raddr0), .rdata0(addr_rdata0),
        .re1(addr_re1), .raddr1(addr_raddr1), .rdata1(addr_rdata1));

`ifdef WEIGHT
    spad_weight_data u_data (
`else
    spad_iact_data   u_data (
`endif
        .clk(clk), .we(d_we), .waddr(d_waddr), .wdata(d_wdata),
        .re(data_re), .raddr(data_raddr), .rdata(data_rdata));

    csc_decode #(
        .LANES(LANES), .COUNT_W(COUNT_W), .DATA_W(DATA_W),
        .ADDR_DEPTH(ADDR_DEPTH), .ADDR_W(ADDR_W), .DATA_DEPTH(DATA_DEPTH),
        .ROW_W(ROW_W), .SIDE_W(SIDE_W)
    ) dut (.*);

    // ---------------------------------------------------------------- vectors
    string  vec_file;
    integer fd, r, i, k;
    integer n_cases, n_beats, n_err, n_bubble_fail, mode;
    logic [7:0] tag;
    integer c_sparse, c_ncols, c_fill, c_dcw, c_naddr, c_ndata, c_nreq, c_nbeat;

    logic [ADDR_W-1:0]        q_addr  [MAX_Q];
    logic [LANES*PAIR_W-1:0]  q_data  [MAX_Q];
    logic [ADDR_AW-1:0]       q_rcol  [MAX_Q];
    logic [SIDE_W-1:0]        q_rside [MAX_Q];
    logic [ADDR_AW-1:0]       e_col   [MAX_Q];
    logic [SIDE_W-1:0]        e_side  [MAX_Q];
    logic                     e_last  [MAX_Q];
    logic [ROW_W-1:0]         e_row   [MAX_Q][LANES];
    logic [DATA_W-1:0]        e_data  [MAX_Q][LANES];
    logic                     e_gated [MAX_Q][LANES];

    // count empty columns among the requests (for the bubble bound)
    function automatic integer count_empty();
        integer j, n, lo, hi;
        n = 0;
        for (j = 0; j < c_nreq; j = j + 1) begin
            if (c_sparse) begin
                lo = q_addr[q_rcol[j]];
                hi = (q_rcol[j] + 1 < c_ncols) ? q_addr[q_rcol[j] + 1] : c_fill;
            end else begin
                lo = 0;
                hi = c_dcw;
            end
            if (lo == hi) n = n + 1;
        end
        return n;
    endfunction

    task automatic read_case();
        logic [31:0] v0, v1, v2;
        for (k = 0; k < c_naddr; k = k + 1) r = $fscanf(fd, "%h\n", q_addr[k]);
        for (k = 0; k < c_ndata; k = k + 1) r = $fscanf(fd, "%h\n", q_data[k]);
        for (k = 0; k < c_nreq;  k = k + 1) r = $fscanf(fd, "%h %h\n", q_rcol[k], q_rside[k]);
        for (k = 0; k < c_nbeat; k = k + 1) begin
            r = $fscanf(fd, "%h %h %h", e_col[k], e_side[k], e_last[k]);
            for (i = 0; i < LANES; i = i + 1) begin
                r = $fscanf(fd, " %h %h %h", v0, v1, v2);
                e_row[k][i]   = v0[ROW_W-1:0];
                e_data[k][i]  = v1[DATA_W-1:0];
                e_gated[k][i] = v2[0];
            end
        end
    endtask

    task automatic load_spads();
        for (k = 0; k < c_naddr; k = k + 1) begin
            a_we = 1; a_waddr = k; a_wdata = q_addr[k];
            @(posedge clk); #1;
        end
        a_we = 0;
        for (k = 0; k < c_ndata; k = k + 1) begin
            d_we = 1; d_waddr = k; d_wdata = q_data[k];
            @(posedge clk); #1;
        end
        d_we = 0;
    endtask

    // ------------------------------------------------------- driver / monitor
    integer t_first, t_last, got;
    integer wd_cycles, wd_limit;
    logic   timed_out;

    // watchdog: a hung handshake ends the case as a failure instead of
    // hanging the simulation
    task automatic wd_tick();
        wd_cycles = wd_cycles + 1;
        if (wd_cycles > wd_limit && !timed_out) begin
            timed_out = 1;
            n_err = n_err + 1;
            $display("  case %0d: TIMEOUT after %0d cycles (%0d/%0d beats received)",
                     n_cases, wd_cycles, got, c_nbeat);
        end
    endtask

    // Inputs change 1 ns after posedge; handshakes are sampled at negedge
    // (signals settled) and take effect at the following posedge.
    task automatic drive_requests();
        integer j;
        logic   fired;
        for (j = 0; j < c_nreq && !timed_out; j = j + 1) begin
            if (mode != 0)
                while ($urandom % 3 == 0) begin
                    @(posedge clk); #1;
                end
            req_enable = 1; req_col = q_rcol[j]; req_side = q_rside[j];
            do begin
                @(negedge clk);
                fired = req_ready;
                if (fired && j == 0) t_first = $time;
                @(posedge clk); #1;
                wd_tick();
            end while (!fired && !timed_out);
            req_enable = 0;
        end
    endtask

    task automatic collect_beats();
        integer l;
        got = 0;
        while (got < c_nbeat && !timed_out) begin
            @(negedge clk);
            out_ready = (mode == 2) ? ($urandom % 4 != 0) : 1'b1;
            #1;
            if (out_enable && out_ready) begin
                if (out_col !== e_col[got] || out_side !== e_side[got] || out_last !== e_last[got]) begin
                    n_err = n_err + 1;
                    if (n_err <= 10)
                        $display("  case %0d beat %0d: col/side/last got %0d/%h/%b exp %0d/%h/%b",
                                 n_cases, got, out_col, out_side, out_last,
                                 e_col[got], e_side[got], e_last[got]);
                end
                for (l = 0; l < LANES; l = l + 1)
                    if (out_row[l*ROW_W +: ROW_W]    !== e_row[got][l]  ||
                        out_data[l*DATA_W +: DATA_W] !== e_data[got][l] ||
                        out_gated[l]                 !== e_gated[got][l]) begin
                        n_err = n_err + 1;
                        if (n_err <= 10)
                            $display("  case %0d beat %0d lane %0d: row/data/gated got %0d/%h/%b exp %0d/%h/%b",
                                     n_cases, got, l, out_row[l*ROW_W +: ROW_W],
                                     out_data[l*DATA_W +: DATA_W], out_gated[l],
                                     e_row[got][l], e_data[got][l], e_gated[got][l]);
                    end
                got = got + 1;
                t_last = $time;
            end
            @(posedge clk);
            wd_tick();
        end
        #1 out_ready = 1;
    endtask

    // ------------------------------------------------------------------ main
    integer n_empty, cycles;

    initial begin
        n_cases = 0; n_beats = 0; n_err = 0; n_bubble_fail = 0;
        a_we = 0; d_we = 0; a_waddr = 0; d_waddr = 0; a_wdata = 0; d_wdata = 0;
        req_enable = 0; req_col = 0; req_side = 0; out_ready = 1;
        sparse_en = 1; cfg_n_cols = 0; cfg_fill = 0; cfg_dense_col_words = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = {"build/csc_decode_", KIND, "_vectors.hex"};
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/csc_decode.py)", vec_file);
            $finish;
        end

        repeat (3) @(posedge clk);
        #1 rst_n = 1;

        while (!$feof(fd)) begin
            r = $fscanf(fd, " %c %h %h %h %h %h %h %h %h\n", tag, c_sparse, c_ncols, c_fill,
                        c_dcw, c_naddr, c_ndata, c_nreq, c_nbeat);
            if (r == 9 && tag == "C") begin
            read_case();
            load_spads();
            sparse_en = c_sparse; cfg_n_cols = c_ncols; cfg_fill = c_fill;
            cfg_dense_col_words = c_dcw;
            mode = n_cases % 3;
            t_first = 0; t_last = 0;
            wd_cycles = 0; timed_out = 0; got = 0;
            wd_limit = 8 * (c_nbeat + c_nreq) + 64;

            fork
                drive_requests();
                collect_beats();
            join
            // let the decoder drain trailing empty-column requests
            repeat (3) @(posedge clk);
            #1;
            if (out_enable) begin
                n_err = n_err + 1;
                $display("  case %0d: extra output beat after all expected beats", n_cases);
            end
            if (!idle && !timed_out) begin
                n_err = n_err + 1;
                $display("  case %0d: decoder not idle after all requests were served", n_cases);
            end

            if (mode == 0 && c_nbeat > 0) begin
                n_empty = count_empty();
                cycles  = (t_last - t_first) / 10;
                if (cycles > c_nbeat + n_empty + 2) begin
                    n_bubble_fail = n_bubble_fail + 1;
                    if (n_bubble_fail <= 5)
                        $display("  case %0d: %0d cycles for %0d beats + %0d empty columns (bubbles)",
                                 n_cases, cycles, c_nbeat, n_empty);
                end
            end
            n_cases = n_cases + 1;
            n_beats = n_beats + c_nbeat;
            end
        end
        $fclose(fd);

        $display("  csc_decode %s (LANES=%0d): %0d cases, %0d beats, %0d bubble-bound failures",
                 KIND, LANES, n_cases, n_beats, n_bubble_fail);
        if (n_cases == 0)
            $display("FAIL (no vectors read)");
        else if (n_err == 0 && n_bubble_fail == 0)
            $display("PASS (%0d/%0d)", n_beats, n_beats);
        else
            $display("FAIL (%0d errors)", n_err + n_bubble_fail);
        $finish;
    end

endmodule

`default_nettype wire
