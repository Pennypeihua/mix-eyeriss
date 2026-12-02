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
//   header  : iact [3:0] n_cols, [8:4] n_words, [9] reset ;
//             weight [4:0] n_cols, [11:5] n_words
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
// replaced when the window slides). The paper does not say where the new
// segment goes in the SPads; this project's sliding-window buffer
// (golden/pe_load.py IactSlidingWindow, sw_*): no data is moved, a new segment
// overwrites a segment that has already been computed. Two pointers:
//   head (sw_head)          : address SPad slot of window segment 0
//   tail (tail_slot / tail_word) : where the next packet's first address /
//                             first data word is written
// Both return to 0 after the last slot (8) / word (15), so a segment's words
// can continue from word 15 to word 0. A packet writes its segments at the
// tail, its relative starts become (tail_word + addr_rel) mod 16; `drop` moves the
// head past the oldest segment (window computed); reset = 1 empties the
// buffer first (new row). A header is taken only if live + n_cols <= cfg_n_seg
// (reset: n_cols <= cfg_n_seg), so the buffer never holds more than one window.
// sw_full marks a slot whose segment has 16 words (length would read 0).
// Only the packet's last segment is checked: a 16-word segment needs
// C0U >= 16, and C0S <= 16 then forces U >= S, so n_seg = 1 and the packet
// holds that one segment (golden/pe_mapping.py limits).
// The buffer state changes when a packet is complete (commit), except: a
// reset header empties the buffer when it is accepted, and sw_full[slot] is
// cleared as the slot's address is written (that slot is not live). Both
// happen only while en = 1, i.e. the PE is not reading the iact SPads.
//
// Simulation only (not in hardware, decided 2026-11-07 / 11-11): a header that
// would overfill a SPad (Eyeriss v2 §IV-A, Fig. 17) raises sim_limit_error and
// stops the run. In hardware it would overwrite the oldest entries.
//   iact addr   9 : segments in the buffer after the packet
//   iact data  16 : words in the buffer after the packet
//   weight addr 16 : columns of a sparse packet
//   weight data 96 : words of a packet
// Compile with -DSPAD_LIMIT_TEST to keep running and read the flag.
//
// IACT = 0 -- weight: a new header is taken whenever en; `loaded` drops until
// the new packet is complete. drop / cfg_n_seg / cfg_dense_seg_words / sw_* unused.
//
// Reference: golden/pe_load.py
// -----------------------------------------------------------------------------

module pe_load #(
    parameter IACT       = 1,
    parameter FIFO_DEPTH = 2,
    // derived from IACT
    parameter NC_W    = IACT ? 4  : 5,
    parameter NWORDS_W  = IACT ? 5  : 7,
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
    input  wire [4:0]           cfg_dense_seg_words,        // iact dense: words per segment (C0U)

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
    output reg  [NWORDS_W-1:0]    n_words,
    output reg                  loaded,
    output wire                 load_idle,        // no packet in progress, FIFO empty
    output wire                 pkt_done,       // pulse: a packet has just been committed

    // iact sliding-window buffer state (IACT = 1)
    output reg  [3:0]           sw_head,
    output wire [3:0]           sw_newest,
    output wire [3:0]           sw_tail,
    output reg  [3:0]           sw_live,
    output reg  [3:0]           sw_dense_base,
    output reg  [8:0]           sw_full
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
    reg              beat_valid;
    reg [23:0]       beat;
    reg [2:0]        elem_idx;                    // element index inside beat
    reg [NC_W-1:0]   addr_cnt;
    reg [NWORDS_W-1:0] data_cnt;

    // iact sliding-window buffer registers
    reg [3:0]        tail_slot, tail_word;       // tail (committed packets)
    reg [3:0]        pkt_start_slot, pkt_start_word;   // tail when this packet started
    reg [3:0]        addr_wr_slot;                 // slot of the next address write
    reg [ADDR_W-1:0] last_addr_rel;               // relative start of the last segment

    wire dense_unpack = IACT && !sparse_en;  // 3 × 8b per beat
    wire [2:0] data_per_beat = IACT ? (sparse_en ? 3'd2 : 3'd3) : 3'd1;

    wire [NC_W-1:0]   h_ncols = beat[NC_W-1:0];
    wire [NWORDS_W-1:0] h_n_words  = beat[NC_W +: NWORDS_W];
    wire              h_reset = IACT && beat[NC_W + NWORDS_W];

    // iact: never hold more segments than one window
    wire [4:0] live_after = (h_reset ? 5'd0 : {1'b0, sw_live}) + h_ncols;
    wire       sw_has_room       = !IACT || live_after <= cfg_n_seg;

    wire hdr_ok   = state == S_HDR && beat_valid && en && sw_has_room;
    wire do_addr  = state == S_ADDR && beat_valid && en;
    wire do_data  = state == S_DATA && beat_valid && en;

    wire addr_last = addr_cnt == n_cols - 1'b1;
    wire data_last = data_cnt == n_words - 1'b1;

    // the current beat is used up this cycle
    wire beat_done = hdr_ok ||
                     (do_addr && (elem_idx == APB - 1 || addr_last)) ||
                     (do_data && (elem_idx == data_per_beat - 1 || data_last));

    assign f_pop   = f_valid && (!beat_valid || beat_done);
    assign load_idle = state == S_HDR && !beat_valid && !f_valid;

    wire [ADDR_W-1:0] addr_rel = beat[elem_idx*ADDR_W +: ADDR_W];

    assign addr_we    = do_addr;
    assign addr_waddr = IACT ? addr_wr_slot : addr_cnt[ADDR_AW-1:0];
    assign addr_wdata = IACT ? ADDR_W'(pkt_start_word + addr_rel) : addr_rel;    // 4b add wraps mod 16

    assign data_we    = do_data;
    assign data_waddr = IACT ? DATA_AW'(pkt_start_word + data_cnt[3:0]) : data_cnt[DATA_AW-1:0];
    assign data_wdata = dense_unpack ? {{(WORD_W-8){1'b0}}, beat[elem_idx*8 +: 8]}
                      : IACT         ? beat[elem_idx*12 +: WORD_W]
                      : sparse_en    ? beat[WORD_W-1:0]
                      :                WORD_W'({4'b0, beat[19:12], 4'b0, beat[7:0]});  // dense weight: count = 0

    // ---------------------------------------------------------- packet end
    wire empty_pkt = hdr_ok && !(sparse_en && h_ncols != 0) && h_n_words == 0;
    wire end_addr = do_addr && addr_last && n_words == 0;
    wire end_data = do_data && data_last;
    wire commit   = empty_pkt || end_addr || end_data;
    assign pkt_done = commit;

    // values of the packet being committed (header-only: straight from beat)
    wire [3:0]        commit_start_slot = empty_pkt ? (h_reset ? 4'd0 : tail_slot) : pkt_start_slot;
    wire [3:0]        commit_start_word = empty_pkt ? (h_reset ? 4'd0 : tail_word) : pkt_start_word;
    wire [NC_W-1:0]   commit_n_cols     = empty_pkt ? h_ncols : n_cols;
    wire [NWORDS_W-1:0] commit_n_words      = empty_pkt ? h_n_words  : n_words;

    wire [4:0] tail_slot_sum   = commit_start_slot + commit_n_cols;                    // <= 8 + 9
    wire [3:0] new_tail_slot     = tail_slot_sum >= SLOTS ? 4'(tail_slot_sum - SLOTS) : tail_slot_sum[3:0];
    wire [4:0] last_sum   = tail_slot_sum - 1'b1;
    wire [3:0] last_slot  = last_sum >= SLOTS ? 4'(last_sum - SLOTS) : last_sum[3:0];
    wire       last_seg_full  = sparse_en && commit_n_cols != 0 && (commit_n_words - last_addr_rel) == 5'd16;

    assign sw_newest = (tail_slot == 0) ? 4'd8 : tail_slot - 1'b1;
    assign sw_tail   = tail_word;

    always @(posedge clk) begin
        if (!rst_n) begin
            state     <= S_HDR;
            beat_valid <= 1'b0;
            loaded    <= 1'b0;
            tail_slot   <= 0;  tail_word   <= 0;
            sw_head <= 0;  sw_live <= 0;  sw_dense_base <= 0;  sw_full <= 0;
        end else begin
            // beat register
            if (f_pop) begin
                beat       <= f_data;
                beat_valid <= 1'b1;
                elem_idx       <= 3'd0;
            end else if (beat_done) begin
                beat_valid <= 1'b0;
            end else if (do_addr || do_data) begin
                elem_idx <= elem_idx + 1'b1;
            end

            if (clear) loaded <= 1'b0;

            case (state)
                S_HDR: if (hdr_ok) begin
                    n_cols    <= h_ncols;
                    n_words      <= h_n_words;
                    addr_cnt     <= 0;
                    data_cnt     <= 0;
                    loaded    <= 1'b0;
                    pkt_start_slot <= h_reset ? 4'd0 : tail_slot;
                    pkt_start_word <= h_reset ? 4'd0 : tail_word;
                    addr_wr_slot    <= h_reset ? 4'd0 : tail_slot;
                    last_addr_rel  <= 0;
                    if (sparse_en && h_ncols != 0) state <= S_ADDR;
                    else if (h_n_words != 0)          state <= S_DATA;
                    else                           loaded <= 1'b1;
                end
                S_ADDR: if (do_addr) begin
                    addr_cnt    <= addr_cnt + 1'b1;
                    addr_wr_slot   <= (addr_wr_slot == SLOTS - 1) ? 4'd0 : addr_wr_slot + 1'b1;
                    last_addr_rel <= addr_rel;
                    if (addr_last) begin
                        if (n_words != 0) state <= S_DATA;
                        else begin
                            state  <= S_HDR;
                            loaded <= 1'b1;
                        end
                    end
                end
                S_DATA: if (do_data) begin
                    data_cnt <= data_cnt + 1'b1;
                    if (data_last) begin
                        state  <= S_HDR;
                        loaded <= 1'b1;
                    end
                end
                default: state <= S_HDR;
            endcase

            // ---------------------------------------------- iact sliding-window buffer state
            if (IACT) begin
                if (hdr_ok && h_reset) begin
                    tail_slot   <= 0;  tail_word   <= 0;
                    sw_head <= 0;  sw_live <= 0;  sw_dense_base <= 0;  sw_full <= 0;
                end else if (drop) begin
                    sw_head  <= (sw_head == SLOTS - 1) ? 4'd0 : sw_head + 1'b1;
                    sw_live  <= sw_live - 1'b1;
                    if (!sparse_en) sw_dense_base <= sw_dense_base + cfg_dense_seg_words[3:0];
                end
                if (do_addr)
                    sw_full[addr_wr_slot] <= 1'b0;
                if (commit) begin
                    tail_slot   <= new_tail_slot;
                    tail_word   <= commit_start_word + commit_n_words[3:0];
                    sw_live <= (hdr_ok && h_reset ? 4'd0 : sw_live) + commit_n_cols - (drop ? 1'b1 : 1'b0);
                    if (last_seg_full) sw_full[last_slot] <= 1'b1;
                end
            end
        end
    end

`ifndef SYNTHESIS
    // ---------------------------------------------------------- SPad limits
    reg        sim_limit_error = 1'b0;
    reg  [4:0] sim_len [0:SLOTS-1];     // words in each slot
    integer    sim_total = 0;           // words in the buffer
    wire [4:0] sim_drop_len = sparse_en ? sim_len[sw_head] : cfg_dense_seg_words;
    integer    sim_before, sim_next;

    always @(posedge clk) begin
        if (!rst_n) begin
            sim_limit_error <= 1'b0;
            sim_total       <= 0;
        end else if (!IACT) begin
            if (hdr_ok && sparse_en && h_ncols > 16)
                sim_limit(1'b1, $sformatf("weight addr SPad: %0d columns > 16", h_ncols));
            if (hdr_ok && h_n_words > 96)
                sim_limit(1'b1, $sformatf("weight data SPad: %0d words > 96", h_n_words));
        end else begin
            sim_before = (hdr_ok && h_reset) ? 0 : sim_total - (drop ? sim_drop_len : 0);
            if (hdr_ok && live_after > SLOTS)
                sim_limit(1'b1, $sformatf("iact addr SPad: %0d segments > %0d", live_after, SLOTS));
            if (hdr_ok && sim_before + h_n_words > 16)
                sim_limit(1'b1, $sformatf("iact data SPad: %0d words in the buffer + %0d in this packet > 16",
                                          sim_before, h_n_words));
            if (do_addr && addr_cnt != 0)
                sim_len[(addr_wr_slot == 0) ? SLOTS - 1 : addr_wr_slot - 1] <= addr_rel - last_addr_rel;
            if (commit && sparse_en && commit_n_cols != 0)
                sim_len[last_slot] <= commit_n_words - last_addr_rel;
            sim_next = sim_before + (commit ? commit_n_words : 0);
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
