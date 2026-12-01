`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_load : one PE input port (iact in or weight in) -> address + data SPad
//
// Eyeriss v2 (Table II, §III-C): 24b port with enable/ready; a beat carries
// three 8b uncompressed iacts or two 12b compressed pairs. PE I/O FIFO
// (Fig. 18b) = sync_fifo, depth FIFO_DEPTH.
//
// Packet (this project's format, golden/pe_load.py; to be revisited):
//   header  : iact [3:0] n_cols, [8:4] fill, [9] reset ;
//             weight [4:0] n_cols, [11:5] fill
//   address : sparse only; iact 6 × 4b, weight 3 × 7b per beat, low first;
//             iact addresses are relative to the packet
//   data    : iact sparse 2 × 12b, iact dense 3 × 8b (written as {4'b0, v}),
//             weight 1 × 24b per beat; dense: both count fields written as 0
//             (count fixed to 0, §IV-A). No 3 × 8b weight beat (§III-C gives
//             it for iacts only; decided 2026-10-27).
// The SPads have one write port: one element is written per cycle, so a beat
// takes up to 6 cycles to unpack; the FIFO lets the next beat arrive meanwhile.
// en: SPad writes allowed (the PE is not reading these SPads).
//
// IACT = 1 -- window sliding (Eyeriss v2 §IV-A: the front C0U segment is
// replaced when the window slides). Both iact SPads are rings
// (golden/pe_load.py IactRing): a packet appends its segments at the ring tail
// (slot wr_slot, word wr_word), its relative starts become (wr_word + rel)
// mod 16; `drop` frees the oldest segment; reset = 1 empties the ring first
// (new row). A header is taken only if live + n_cols <= cfg_n_seg (reset:
// n_cols <= cfg_n_seg), so the ring never holds more than one window.
// ring_full marks a slot whose segment has 16 words (length would read 0).
// Only the packet's last segment is checked: a 16-word segment needs
// C0U >= 16, and C0S <= 16 then forces U >= S, so n_seg = 1 and the packet
// holds that one segment (golden/pe_mapping.py limits).
// The ring state changes when a packet is complete (commit), except: a
// reset header empties the ring when it is accepted, and ring_full[slot] is
// cleared as the slot's address is written (that slot is not live). Both
// happen only while en = 1, i.e. the PE is not reading the iact SPads.
//
// Simulation only (not in hardware, decided 2026-11-07 / 11-11): a header that
// would overfill a SPad (Eyeriss v2 §IV-A, Fig. 17) raises sim_limit_error and
// stops the run. In hardware it would overwrite the oldest entries.
//   iact addr   9 : segments in the ring after the packet
//   iact data  16 : words in the ring after the packet
//   weight addr 16 : columns of a sparse packet
//   weight data 96 : words of a packet
// Compile with -DSPAD_LIMIT_TEST to keep running and read the flag.
//
// IACT = 0 -- weight: a new header is taken whenever en; `loaded` drops until
// the new packet is complete. drop / cfg_n_seg / cfg_dcw / ring_* unused.
//
// Reference: golden/pe_load.py
// -----------------------------------------------------------------------------

module pe_load #(
    parameter IACT       = 1,
    parameter FIFO_DEPTH = 2,
    // derived from IACT
    parameter NC_W    = IACT ? 4  : 5,
    parameter FILL_W  = IACT ? 5  : 7,
    parameter ADDR_W  = IACT ? 4  : 7,
    parameter ADDR_AW = 4,
    parameter APB     = IACT ? 6  : 3,      // addresses per beat
    parameter WORD_W  = IACT ? 12 : 24,
    parameter DATA_AW = IACT ? 4  : 7
) (
    input  wire                 clk,
    input  wire                 rst_n,

    input  wire                 sparse_en,
    input  wire                 en,
    input  wire                 clear,          // loaded <= 0; tied 0 in pe_top, pulsed by pe_load_tb
    input  wire                 drop,           // iact: oldest segment no longer needed
    input  wire [3:0]           cfg_n_seg,      // iact: segments per window
    input  wire [4:0]           cfg_dcw,        // iact dense: words per segment (C0U)

    input  wire                 in_enable,
    output wire                 in_ready,
    input  wire [23:0]          in_data,

    output wire                 addr_we,
    output wire [ADDR_AW-1:0]   addr_waddr,
    output wire [ADDR_W-1:0]    addr_wdata,
    output wire                 data_we,
    output wire [DATA_AW-1:0]   data_waddr,
    output wire [WORD_W-1:0]    data_wdata,

    output reg  [NC_W-1:0]      n_cols,
    output reg  [FILL_W-1:0]    fill,
    output reg                  loaded,
    output wire                 ld_idle,        // no packet in progress, FIFO empty
    output wire                 pkt_done,       // pulse: a packet has just been committed

    // iact ring state (IACT = 1)
    output reg  [3:0]           ring_head,
    output wire [3:0]           ring_newest,
    output wire [3:0]           ring_tail,
    output reg  [3:0]           ring_live,
    output reg  [3:0]           ring_dbase,
    output reg  [8:0]           ring_full
);

    localparam SLOTS = 9;

    // ---------------------------------------------------------- input FIFO
    wire        f_valid;
    wire [23:0] f_data;
    wire        f_pop;

    sync_fifo #(.WIDTH(24), .DEPTH(FIFO_DEPTH)) u_fifo (
        .clk(clk), .rst_n(rst_n),
        .in_enable(in_enable), .in_ready(in_ready), .in_data(in_data),
        .out_enable(f_valid), .out_ready(f_pop), .out_data(f_data));

    // ---------------------------------------------------------- unpacking
    localparam S_HDR = 2'd0, S_ADDR = 2'd1, S_DATA = 2'd2;
    reg [1:0]        state;
    reg              cur_valid;
    reg [23:0]       cur;
    reg [2:0]        idx;                    // element index inside cur
    reg [NC_W-1:0]   a_cnt;
    reg [FILL_W-1:0] d_cnt;

    // iact ring registers
    reg [3:0]        wr_slot, wr_word;       // ring tail (committed)
    reg [3:0]        base_slot, base_word;   // ring tail when this packet started
    reg [3:0]        a_slot;                 // slot of the next address write
    reg [ADDR_W-1:0] rel_last;               // relative start of the last segment

    wire dense_unpack = IACT && !sparse_en;  // 3 × 8b per beat
    wire [2:0] data_per_beat = IACT ? (sparse_en ? 3'd2 : 3'd3) : 3'd1;

    wire [NC_W-1:0]   h_ncols = cur[NC_W-1:0];
    wire [FILL_W-1:0] h_fill  = cur[NC_W +: FILL_W];
    wire              h_reset = IACT && cur[NC_W + FILL_W];

    // iact: never hold more segments than one window
    wire [4:0] live_after = (h_reset ? 5'd0 : {1'b0, ring_live}) + h_ncols;
    wire       room       = !IACT || live_after <= cfg_n_seg;

    wire hdr_ok   = state == S_HDR && cur_valid && en && room;
    wire do_addr  = state == S_ADDR && cur_valid && en;
    wire do_data  = state == S_DATA && cur_valid && en;

    wire addr_last = a_cnt == n_cols - 1'b1;
    wire data_last = d_cnt == fill - 1'b1;

    // the current beat is used up this cycle
    wire beat_done = hdr_ok ||
                     (do_addr && (idx == APB - 1 || addr_last)) ||
                     (do_data && (idx == data_per_beat - 1 || data_last));

    assign f_pop   = f_valid && (!cur_valid || beat_done);
    assign ld_idle = state == S_HDR && !cur_valid && !f_valid;

    wire [ADDR_W-1:0] rel = cur[idx*ADDR_W +: ADDR_W];

    assign addr_we    = do_addr;
    assign addr_waddr = IACT ? a_slot : a_cnt[ADDR_AW-1:0];
    assign addr_wdata = IACT ? ADDR_W'(base_word + rel) : rel;    // 4b add wraps mod 16

    assign data_we    = do_data;
    assign data_waddr = IACT ? DATA_AW'(base_word + d_cnt[3:0]) : d_cnt[DATA_AW-1:0];
    assign data_wdata = dense_unpack ? {{(WORD_W-8){1'b0}}, cur[idx*8 +: 8]}
                      : IACT         ? cur[idx*12 +: WORD_W]
                      : sparse_en    ? cur[WORD_W-1:0]
                      :                WORD_W'({4'b0, cur[19:12], 4'b0, cur[7:0]});  // dense weight: count = 0

    // ---------------------------------------------------------- packet end
    wire hdr_only = hdr_ok && !(sparse_en && h_ncols != 0) && h_fill == 0;
    wire end_addr = do_addr && addr_last && fill == 0;
    wire end_data = do_data && data_last;
    wire commit   = hdr_only || end_addr || end_data;
    assign pkt_done = commit;

    // values of the packet being committed (header-only: straight from cur)
    wire [3:0]        c_base_slot = hdr_only ? (h_reset ? 4'd0 : wr_slot) : base_slot;
    wire [3:0]        c_base_word = hdr_only ? (h_reset ? 4'd0 : wr_word) : base_word;
    wire [NC_W-1:0]   c_ncols     = hdr_only ? h_ncols : n_cols;
    wire [FILL_W-1:0] c_fill      = hdr_only ? h_fill  : fill;

    wire [4:0] slot_sum   = c_base_slot + c_ncols;                    // <= 8 + 9
    wire [3:0] new_wr     = slot_sum >= SLOTS ? 4'(slot_sum - SLOTS) : slot_sum[3:0];
    wire [4:0] last_sum   = slot_sum - 1'b1;
    wire [3:0] last_slot  = last_sum >= SLOTS ? 4'(last_sum - SLOTS) : last_sum[3:0];
    wire       last_full  = sparse_en && c_ncols != 0 && (c_fill - rel_last) == 5'd16;

    assign ring_newest = (wr_slot == 0) ? 4'd8 : wr_slot - 1'b1;
    assign ring_tail   = wr_word;

    always @(posedge clk) begin
        if (!rst_n) begin
            state     <= S_HDR;
            cur_valid <= 1'b0;
            loaded    <= 1'b0;
            wr_slot   <= 0;  wr_word   <= 0;
            ring_head <= 0;  ring_live <= 0;  ring_dbase <= 0;  ring_full <= 0;
        end else begin
            // beat register
            if (f_pop) begin
                cur       <= f_data;
                cur_valid <= 1'b1;
                idx       <= 3'd0;
            end else if (beat_done) begin
                cur_valid <= 1'b0;
            end else if (do_addr || do_data) begin
                idx <= idx + 1'b1;
            end

            if (clear) loaded <= 1'b0;

            case (state)
                S_HDR: if (hdr_ok) begin
                    n_cols    <= h_ncols;
                    fill      <= h_fill;
                    a_cnt     <= 0;
                    d_cnt     <= 0;
                    loaded    <= 1'b0;
                    base_slot <= h_reset ? 4'd0 : wr_slot;
                    base_word <= h_reset ? 4'd0 : wr_word;
                    a_slot    <= h_reset ? 4'd0 : wr_slot;
                    rel_last  <= 0;
                    if (sparse_en && h_ncols != 0) state <= S_ADDR;
                    else if (h_fill != 0)          state <= S_DATA;
                    else                           loaded <= 1'b1;
                end
                S_ADDR: if (do_addr) begin
                    a_cnt    <= a_cnt + 1'b1;
                    a_slot   <= (a_slot == SLOTS - 1) ? 4'd0 : a_slot + 1'b1;
                    rel_last <= rel;
                    if (addr_last) begin
                        if (fill != 0) state <= S_DATA;
                        else begin
                            state  <= S_HDR;
                            loaded <= 1'b1;
                        end
                    end
                end
                S_DATA: if (do_data) begin
                    d_cnt <= d_cnt + 1'b1;
                    if (data_last) begin
                        state  <= S_HDR;
                        loaded <= 1'b1;
                    end
                end
                default: state <= S_HDR;
            endcase

            // ---------------------------------------------- iact ring state
            if (IACT) begin
                if (hdr_ok && h_reset) begin
                    wr_slot   <= 0;  wr_word   <= 0;
                    ring_head <= 0;  ring_live <= 0;  ring_dbase <= 0;  ring_full <= 0;
                end else if (drop) begin
                    ring_head  <= (ring_head == SLOTS - 1) ? 4'd0 : ring_head + 1'b1;
                    ring_live  <= ring_live - 1'b1;
                    if (!sparse_en) ring_dbase <= ring_dbase + cfg_dcw[3:0];
                end
                if (do_addr)
                    ring_full[a_slot] <= 1'b0;
                if (commit) begin
                    wr_slot   <= new_wr;
                    wr_word   <= c_base_word + c_fill[3:0];
                    ring_live <= (hdr_ok && h_reset ? 4'd0 : ring_live) + c_ncols - (drop ? 1'b1 : 1'b0);
                    if (last_full) ring_full[last_slot] <= 1'b1;
                end
            end
        end
    end

`ifndef SYNTHESIS
    // ---------------------------------------------------------- SPad limits
    reg        sim_limit_error = 1'b0;
    reg  [4:0] sim_len [0:SLOTS-1];     // words in each ring slot
    integer    sim_total = 0;           // words in the ring
    wire [4:0] sim_drop_len = sparse_en ? sim_len[ring_head] : cfg_dcw;
    integer    sim_before, sim_next;

    always @(posedge clk) begin
        if (!rst_n) begin
            sim_limit_error <= 1'b0;
            sim_total       <= 0;
        end else if (!IACT) begin
            if (hdr_ok && sparse_en && h_ncols > 16)
                sim_limit(1'b1, $sformatf("weight addr SPad: %0d columns > 16", h_ncols));
            if (hdr_ok && h_fill > 96)
                sim_limit(1'b1, $sformatf("weight data SPad: %0d words > 96", h_fill));
        end else begin
            sim_before = (hdr_ok && h_reset) ? 0 : sim_total - (drop ? sim_drop_len : 0);
            if (hdr_ok && live_after > SLOTS)
                sim_limit(1'b1, $sformatf("iact addr SPad: %0d segments > %0d", live_after, SLOTS));
            if (hdr_ok && sim_before + h_fill > 16)
                sim_limit(1'b1, $sformatf("iact data SPad: %0d words in the ring + %0d in this packet > 16",
                                          sim_before, h_fill));
            if (do_addr && a_cnt != 0)
                sim_len[(a_slot == 0) ? SLOTS - 1 : a_slot - 1] <= rel - rel_last;
            if (commit && sparse_en && c_ncols != 0)
                sim_len[last_slot] <= c_fill - rel_last;
            sim_next = sim_before + (commit ? c_fill : 0);
            sim_total <= sim_next;
        end
    end

    task sim_limit(input bit hit, input string msg);
        if (hit) begin
            sim_limit_error <= 1'b1;
            $display("ERROR t=%0t pe_load: %s", $time, msg);
`ifndef SPAD_LIMIT_TEST
            $fatal(1, "pe_load: SPad limit");
`endif
        end
    endtask
`endif

endmodule

`default_nettype wire
