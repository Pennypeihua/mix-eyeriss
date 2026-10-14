`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// csc_decode_ring_tb : csc_decode in RING mode (iact, LANES = 1) + the real
// iact SPads, checked against golden/csc_decode.py (column_beats_ring)
//
// Each case is the iact ring state at the start of one window of a sliding
// row (golden/pe_load.py IactRing): both SPads are written in full, the ring
// inputs (newest slot, tail word, full flags, dense base) are set, then the
// window's segment requests are issued (slot + relative index k).
// Stall pattern rotates per case: full speed / request gaps / + back-pressure.
//
// Generate first:  python golden/csc_decode.py
// -----------------------------------------------------------------------------

module csc_decode_ring_tb;

    localparam LANES = 1, ADDR_DEPTH = 9, ADDR_W = 4, DATA_DEPTH = 16;
    localparam COUNT_W = 4, DATA_W = 8, PAIR_W = 12, ROW_W = 6, SIDE_W = 4;
    localparam ADDR_AW = 4, DATA_AW = 4, PW = 5, CW = 4;
    localparam MAX_Q = 512;

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

    logic          sparse_en;
    logic [CW-1:0] cfg_n_cols;
    logic [PW-1:0] cfg_fill, cfg_dense_col_words;
    logic [ADDR_AW-1:0]    ring_newest;
    logic [DATA_AW-1:0]    ring_tail, ring_dbase;
    logic [ADDR_DEPTH-1:0] ring_full;

    logic                    req_enable, req_ready;
    logic [ADDR_AW-1:0]      req_col, req_rel;
    logic [SIDE_W-1:0]       req_side;
    logic                    out_enable, out_ready, out_last, idle;
    logic [ADDR_AW-1:0]      out_col;
    logic [SIDE_W-1:0]       out_side;
    logic [ROW_W-1:0]        out_row;
    logic [DATA_W-1:0]       out_data;
    logic [0:0]              out_gated;

    logic                a_we, d_we;
    logic [ADDR_AW-1:0]  a_waddr;
    logic [ADDR_W-1:0]   a_wdata;
    logic [DATA_AW-1:0]  d_waddr;
    logic [PAIR_W-1:0]   d_wdata;
    logic                addr_re0, addr_re1, data_re;
    logic [ADDR_AW-1:0]  addr_raddr0, addr_raddr1;
    logic [ADDR_W-1:0]   addr_rdata0, addr_rdata1;
    logic [DATA_AW-1:0]  data_raddr;
    logic [PAIR_W-1:0]   data_rdata;

    spad_iact_addr u_addr (.clk(clk), .we(a_we), .waddr(a_waddr), .wdata(a_wdata),
        .re0(addr_re0), .raddr0(addr_raddr0), .rdata0(addr_rdata0),
        .re1(addr_re1), .raddr1(addr_raddr1), .rdata1(addr_rdata1));
    spad_iact_data u_data (.clk(clk), .we(d_we), .waddr(d_waddr), .wdata(d_wdata),
        .re(data_re), .raddr(data_raddr), .rdata(data_rdata));

    csc_decode #(
        .LANES(LANES), .COUNT_W(COUNT_W), .DATA_W(DATA_W),
        .ADDR_DEPTH(ADDR_DEPTH), .ADDR_W(ADDR_W), .DATA_DEPTH(DATA_DEPTH),
        .ROW_W(ROW_W), .SIDE_W(SIDE_W), .RING(1)
    ) dut (.*);

    // ---------------------------------------------------------------- vectors
    string  vec_file;
    integer fd, r, k;
    logic [7:0] tag;
    integer c_dense, c_dcw, c_head, c_newest, c_tail, c_full, c_dbase, c_nreq, c_nbeat;
    integer n_cases, n_beats, n_err, mode;

    logic [ADDR_W-1:0]  q_addr [9];
    logic [PAIR_W-1:0]  q_data [16];
    logic [ADDR_AW-1:0] q_slot [MAX_Q], q_rel [MAX_Q];
    logic [SIDE_W-1:0]  q_side [MAX_Q];
    logic [ADDR_AW-1:0] e_slot [MAX_Q];
    logic [SIDE_W-1:0]  e_side [MAX_Q];
    logic               e_last [MAX_Q], e_gated [MAX_Q];
    logic [ROW_W-1:0]   e_row  [MAX_Q];
    logic [DATA_W-1:0]  e_data [MAX_Q];

    task automatic read_case();
        logic [31:0] v0, v1, v2, v3, v4, v5;
        for (k = 0; k < 9;  k = k + 1) begin r = $fscanf(fd, " %h", v0); q_addr[k] = v0[ADDR_W-1:0]; end
        for (k = 0; k < 16; k = k + 1) begin r = $fscanf(fd, " %h", v0); q_data[k] = v0[PAIR_W-1:0]; end
        for (k = 0; k < c_nreq; k = k + 1) begin
            r = $fscanf(fd, " %h %h %h", v0, v1, v2);
            q_slot[k] = v0; q_rel[k] = v1; q_side[k] = v2;
        end
        for (k = 0; k < c_nbeat; k = k + 1) begin
            r = $fscanf(fd, " %h %h %h %h %h %h", v0, v1, v2, v3, v4, v5);
            e_slot[k] = v0; e_side[k] = v1; e_last[k] = v2[0]; e_row[k] = v3; e_data[k] = v4; e_gated[k] = v5[0];
        end
    endtask

    task automatic load_spads();
        for (k = 0; k < 16; k = k + 1) begin
            a_we = k < 9; a_waddr = k; a_wdata = q_addr[k % 9];
            d_we = 1;     d_waddr = k; d_wdata = q_data[k];
            @(posedge clk); #1;
        end
        {a_we, d_we} = 0;
    endtask

    integer got, wd;

    task automatic drive_requests();
        integer j;
        logic   fired;
        for (j = 0; j < c_nreq && wd < 4000; j = j + 1) begin
            if (mode != 0)
                while ($urandom % 3 == 0) begin @(posedge clk); #1; end
            req_enable = 1; req_col = q_slot[j]; req_rel = q_rel[j]; req_side = q_side[j];
            do begin
                @(negedge clk);
                fired = req_ready;
                @(posedge clk); #1;
            end while (!fired && wd < 4000);
            req_enable = 0;
        end
    endtask

    task automatic collect_beats();
        got = 0; wd = 0;
        while (got < c_nbeat && wd < 4000) begin
            @(negedge clk);
            out_ready = (mode == 2) ? ($urandom % 4 != 0) : 1'b1;
            #1;
            if (out_enable && out_ready) begin
                if (out_col !== e_slot[got] || out_side !== e_side[got] || out_last !== e_last[got] ||
                    out_row !== e_row[got] || out_data !== e_data[got] || out_gated[0] !== e_gated[got]) begin
                    n_err = n_err + 1;
                    if (n_err <= 10)
                        $display("  case %0d beat %0d: slot/side/last/row/data/gated got %0d/%h/%b/%0d/%h/%b exp %0d/%h/%b/%0d/%h/%b",
                                 n_cases, got, out_col, out_side, out_last, out_row, out_data, out_gated[0],
                                 e_slot[got], e_side[got], e_last[got], e_row[got], e_data[got], e_gated[got]);
                end
                got = got + 1;
            end
            @(posedge clk);
            wd = wd + 1;
        end
        if (wd >= 4000) begin
            n_err = n_err + 1;
            $display("  case %0d: TIMEOUT (%0d/%0d beats)", n_cases, got, c_nbeat);
        end
        #1 out_ready = 1;
    endtask

    initial begin
        n_cases = 0; n_beats = 0; n_err = 0;
        {a_we, d_we} = 0; a_waddr = 0; a_wdata = 0; d_waddr = 0; d_wdata = 0;
        req_enable = 0; req_col = 0; req_rel = 0; req_side = 0; out_ready = 1;
        sparse_en = 1; cfg_n_cols = 0; cfg_fill = 0; cfg_dense_col_words = 0;
        ring_newest = 0; ring_tail = 0; ring_dbase = 0; ring_full = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = "build/csc_decode_ring_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/csc_decode.py)", vec_file);
            $finish;
        end
        repeat (3) @(posedge clk);
        #1 rst_n = 1;

        while (!$feof(fd)) begin
            r = $fscanf(fd, " %c %h %h %h %h %h %h %h %h %h", tag, c_dense, c_dcw, c_head, c_newest,
                        c_tail, c_full, c_dbase, c_nreq, c_nbeat);
            if (r == 10 && tag == "R") begin
                read_case();
                load_spads();
                sparse_en = !c_dense; cfg_dense_col_words = c_dcw;
                ring_newest = c_newest; ring_tail = c_tail; ring_full = c_full; ring_dbase = c_dbase;
                mode = n_cases % 3;
                fork
                    drive_requests();
                    collect_beats();
                join
                repeat (3) @(posedge clk);
                #1;
                if (out_enable || !idle) begin
                    n_err = n_err + 1;
                    $display("  case %0d: extra beat or not idle afterwards", n_cases);
                end
                n_cases = n_cases + 1;
                n_beats = n_beats + c_nbeat;
            end
        end
        $fclose(fd);

        $display("  csc_decode ring (iact): %0d windows, %0d beats", n_cases, n_beats);
        if (n_cases == 0)
            $display("FAIL (no vectors read)");
        else if (n_err == 0)
            $display("PASS (%0d/%0d)", n_beats, n_beats);
        else
            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
