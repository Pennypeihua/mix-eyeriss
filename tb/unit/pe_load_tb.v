`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_load_tb : the PE input port loader (2-entry FIFO + packet unpacking)
// checked against golden/pe_load.py
//
// Weight port only (the iact port is a sliding-window buffer: tb/unit/pe_load_sw_tb.v).
// Compile with -DWEIGHT.
//
// Per packet: beats arrive with random gaps, the write enable `en` is
// randomly dropped (the PE is computing), every SPad write is captured into a
// model array; when `loaded` rises the arrays, pkt_n_segment and pkt_n_entry must match.
// iact: the next header is only taken after `clear` (packet consumed).
//
// Vector file format: see golden/pe_load.py. Generate: python golden/pe_load.py
// -----------------------------------------------------------------------------

module pe_load_tb;

`ifdef WEIGHT
    localparam IACT = 0, NSEGMENT_W = 5, NENTRY_W = 7, ADDR_W = 7, ADDR_AW = 4, ENTRY_W = 24, DATA_AW = 7;
    localparam string KIND = "weight";
`else
    localparam IACT = 1, NSEGMENT_W = 4, NENTRY_W = 5, ADDR_W = 4, ADDR_AW = 4, ENTRY_W = 12, DATA_AW = 4;
    localparam string KIND = "iact";
`endif

    logic clk = 1'b0, rst_n = 1'b0;
    always #5 clk = ~clk;

`ifndef WEIGHT
    // The iact port became a sliding-window buffer in ec3b85d (tested by pe_load_sw_tb); golden
    // no longer writes iact vectors for this TB, and an old file would hang the
    // run (every case times out). Refuse instead of running.
    initial begin
        $display("ERROR: pe_load_tb is weight only, compile with -DWEIGHT (iact: pe_load_sw_tb)");
        $display("FAIL (1 errors)");
        $finish;
    end
`endif

    logic                sparse_en, en, clear;
    logic                in_enable, in_ready;
    logic [23:0]         in_data;
    logic                addr_we, data_we;
    logic [ADDR_AW-1:0]  addr_waddr;
    logic [ADDR_W-1:0]   addr_wdata;
    logic [DATA_AW-1:0]  data_waddr;
    logic [ENTRY_W-1:0]   data_wdata;
    logic [NSEGMENT_W-1:0]     pkt_n_segment;
    logic [NENTRY_W-1:0]   pkt_n_entry;
    logic                loaded, load_idle, pkt_done;
    logic                drop = 1'b0;
    logic [3:0]          cfg_n_segment = 4'd1;
    logic [4:0]          cfg_c0u = 5'd1;
    logic [5:0]          cfg_m0 = 6'd1;          // dense weights: values per column (from the vector)
    logic [3:0]          sw_head, sw_newest, sw_tail, sw_live, sw_dense_base;
    logic [8:0]          sw_full;

    pe_load #(.IACT(IACT), .FIFO_DEPTH(2)) dut (.*);

    // SPad models
    logic [ADDR_W-1:0] m_addr [16];
    logic [ENTRY_W-1:0] m_data [96];
    integer n_aw, n_dw;
    always @(posedge clk) begin
        if (addr_we) begin m_addr[addr_waddr] <= addr_wdata; n_aw <= n_aw + 1; end
        if (data_we) begin m_data[data_waddr] <= data_wdata; n_dw <= n_dw + 1; end
    end

    // random write-enable windows (the PE "computing")
    always @(posedge clk) en <= ($urandom % 5 != 0);

    // protocol: no SPad write while en = 0 (the PE may be reading the SPad)
    integer n_en_viol = 0;
    always @(negedge clk)
        if (rst_n && !en && (addr_we || data_we)) n_en_viol = n_en_viol + 1;

    string  vec_file;
    integer fd, r, k;
    logic [7:0] tag;
    integer c_dense, c_nbeats, c_n_segment, c_n_entry, c_naddr, c_m0;
    integer n_cases, n_err, wd;
    logic [23:0]       q_beat [128];
    logic [ADDR_W-1:0] e_addr [16];
    logic [ENTRY_W-1:0] e_data [96];

    task automatic send_beats();
        integer j;
        for (j = 0; j < c_nbeats; j = j + 1) begin
            while ($urandom % 3 == 0) begin @(posedge clk); #1; end
            in_enable = 1; in_data = q_beat[j];
            @(negedge clk);
            while (!in_ready) begin @(posedge clk); @(negedge clk); end
            @(posedge clk); #1;
            in_enable = 0;
        end
    endtask

    initial begin
        n_cases = 0; n_err = 0; n_aw = 0; n_dw = 0;
        in_enable = 0; in_data = 0; clear = 0; sparse_en = 1; en = 1;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = {"build/pe_load_", KIND, "_vectors.hex"};
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/pe_load.py)", vec_file);
            $finish;
        end
        repeat (3) @(posedge clk);
        #1 rst_n = 1;

        while (!$feof(fd)) begin
            r = $fscanf(fd, " %c %h %h %h %h %h %h", tag, c_dense, c_nbeats, c_n_segment, c_n_entry, c_naddr, c_m0);
            if (r == 7 && tag == "C") begin
                for (k = 0; k < c_nbeats; k = k + 1) r = $fscanf(fd, " %h", q_beat[k]);
                for (k = 0; k < c_naddr;  k = k + 1) r = $fscanf(fd, " %h", e_addr[k]);
                for (k = 0; k < c_n_entry;   k = k + 1) r = $fscanf(fd, " %h", e_data[k]);

                // previous packet consumed (iact); sparse/dense is per-layer config
                @(posedge clk); #1;
                clear = 1; @(posedge clk); #1; clear = 0;
                sparse_en = !c_dense;
                cfg_m0    = c_dense ? c_m0 : 6'd1;
                n_aw = 0; n_dw = 0;

                send_beats();
                wd = 0;
                while (!loaded && wd < 2000) begin @(posedge clk); #1; wd = wd + 1; end

                if (!loaded) begin
                    n_err = n_err + 1;
                    $display("  case %0d: TIMEOUT, loaded never rose", n_cases);
                end else begin
                    if (pkt_n_segment !== c_n_segment[NSEGMENT_W-1:0] || pkt_n_entry !== c_n_entry[NENTRY_W-1:0]) begin
                        n_err = n_err + 1;
                        $display("  case %0d: pkt_n_segment/pkt_n_entry got %0d/%0d exp %0d/%0d",
                                 n_cases, pkt_n_segment, pkt_n_entry, c_n_segment, c_n_entry);
                    end
                    if (n_aw != c_naddr || n_dw != c_n_entry) begin
                        n_err = n_err + 1;
                        $display("  case %0d: %0d addr / %0d data writes, exp %0d / %0d",
                                 n_cases, n_aw, n_dw, c_naddr, c_n_entry);
                    end
                    for (k = 0; k < c_naddr; k = k + 1)
                        if (m_addr[k] !== e_addr[k]) begin
                            n_err = n_err + 1;
                            if (n_err <= 10) $display("  case %0d addr[%0d]: got %h exp %h",
                                                      n_cases, k, m_addr[k], e_addr[k]);
                        end
                    for (k = 0; k < c_n_entry; k = k + 1)
                        if (m_data[k] !== e_data[k]) begin
                            n_err = n_err + 1;
                            if (n_err <= 10) $display("  case %0d data[%0d]: got %h exp %h",
                                                      n_cases, k, m_data[k], e_data[k]);
                        end
                end
                n_cases = n_cases + 1;
            end
        end
        $fclose(fd);

        if (n_en_viol != 0) begin
            n_err = n_err + n_en_viol;
            $display("  %0d SPad writes while en = 0", n_en_viol);
        end
        $display("  pe_load %s: %0d packets", KIND, n_cases);
        if (n_cases == 0)
            $display("FAIL (no vectors read)");
        else if (n_err == 0)
            $display("PASS (%0d/%0d)", n_cases, n_cases);
        else
            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
