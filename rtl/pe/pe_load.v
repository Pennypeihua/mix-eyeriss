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
//   header  : iact [3:0] pkt_n_segment, [8:4] pkt_n_entry, [9] reset ;
//             weight [4:0] pkt_n_segment, [11:5] pkt_n_entry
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
//   head (sw_head)               : address index of window segment 0
//   tail (tail_idx / tail_word)  : where the next packet's first address /
//                                  first data word is written
// The address index i is the i of address[i] in the address vector (Fig. 16),
// one per segment. Both return to 0 after the last address index (8) /
// word (15), so a segment's words can continue from word 15 to word 0.
// A packet writes its segments at the tail, its relative starts become
// (tail_word + addr_rel) mod 16; `drop` moves the head past the oldest
// segment (window computed); reset = 1 empties the buffer first (new row).
// A header is taken only if live + pkt_n_segment <= cfg_n_segment (reset:
// pkt_n_segment <= cfg_n_segment), so the buffer never holds more than one window.
// sw_full marks an address index whose segment has 16 words (length would
// read 0).
// Only the packet's last segment is checked: a 16-word segment needs
// C0U >= 16, and C0S <= 16 then forces U >= S, so n_segment = 1 and the packet
// holds that one segment (golden/pe_mapping.py limits).
// The buffer state changes when a packet is complete (commit), except: a
// reset header empties the buffer when it is accepted, and sw_full[i] is
// cleared as address[i] is written (that segment is not live). Both
// happen only while en = 1, i.e. the PE is not reading the iact SPads.
//
// Simulation only (not in hardware, decided 2026-11-07 / 11-11): a header that
// would overfill a SPad (Eyeriss v2 §IV-A, Fig. 17) raises sim_limit_error and
// stops the run. In hardware it would overwrite the oldest entries.
//   iact addr   9 : segments in the buffer after the packet
//   iact data  16 : words in the buffer after the packet
//   weight addr 16 : columns of a sparse packet
//   weight data 96 : entries of a packet
// Compile with -DSPAD_LIMIT_TEST to keep running and read the flag.
//
// IACT = 0 -- weight: a new header is taken whenever en; `loaded` drops until
// the new packet is complete. drop / cfg_n_segment / cfg_c0u / sw_* unused.
// Dense weights (2026-12-03, B1): 3 × 8b values per beat, value 0 in [7:0];
// each column of M0 values starts on a new beat. Two values make one entry
// {4'b0, row 2k+1, 4'b0, row 2k}; a value that cannot be paired inside its
// beat is held for the next beat (wd_hold); for odd M0 the column's last
// value is written with a zero pad lane (§IV-B). One entry per cycle at most.
// Unused fields of a column's last beat are ignored.
//
// Reference: golden/pe_load.py
// -----------------------------------------------------------------------------

module pe_load #(
    parameter IACT       = 1,               // 1: iact port (sliding window), 0: weight port
    parameter FIFO_DEPTH = 2,               // input FIFO entries
    // derived from IACT
    parameter NSEGMENT_W = IACT ? 4  : 5,   // header pkt_n_segment width
    parameter NENTRY_W   = IACT ? 5  : 7,   // header pkt_n_entry width (max 16 / 96)
    parameter ADDR_W     = IACT ? 4  : 7,   // address SPad entry width
    parameter ADDR_AW    = 4,               // address SPad address width (9 / 16 entries)
    parameter APB        = IACT ? 6  : 3,   // addresses per beat
    parameter ENTRY_W    = IACT ? 12 : 24,  // data SPad entry width (iact: 1 word, weight: 2 words)
    parameter DATA_AW    = IACT ? 4  : 7    // data SPad address width (16 / 96 entries)
) (
    input  wire                 clk,                    // PE clock
    input  wire                 rst_n,                  // synchronous reset, active low

    // ---- control
    input  wire                 sparse_en,              // 1: CSC packets, 0: dense packets
    input  wire                 en,                     // SPad writes allowed (PE not reading)
    input  wire                 clear,                  // loaded <= 0; tied 0 in pe_top, pulsed by pe_load_tb
    input  wire                 drop,                   // iact: window computed, free the oldest segment
    input  wire [3:0]           cfg_n_segment,          // iact: segments per window, ceil(S/U)
    input  wire [4:0]           cfg_c0u,                // iact: C0 x U; dense: words per segment (<= 16)
    input  wire [5:0]           cfg_m0,                 // weight dense: M0, values per column

    // ---- input port (Table II: 24b, enable/ready)
    input  wire                 in_enable,              // in_data valid
    output wire                 in_ready,               // FIFO can take a beat
    input  wire [23:0]          in_data,                // one beat of a packet

    // ---- address SPad write port
    output wire                 addr_we,                // write enable
    output wire [ADDR_AW-1:0]   addr_waddr,             // iact: address index, weight: column
    output wire [ADDR_W-1:0]    addr_wdata,             // first data SPad entry of the segment
    // ---- data SPad write port
    output wire                 data_we,                // write enable
    output wire [DATA_AW-1:0]   data_waddr,             // entry address
    output wire [ENTRY_W-1:0]    data_wdata,            // count-data pair(s)

    // ---- last packet header (weight: used by pe_control's CSC column read)
    output reg  [NSEGMENT_W-1:0] pkt_n_segment,         // segments in the packet (weight: one per column, §IV-A)
    output reg  [NENTRY_W-1:0]  pkt_n_entry,            // data SPad entries in the packet
    output reg                  loaded,                 // the last packet is complete
    output wire                 load_idle,              // no packet in progress, FIFO empty
    output wire                 pkt_done,               // pulse: a packet has just been committed

    // ---- iact sliding-window buffer state (IACT = 1; to pe_control)
    output reg  [3:0]           sw_head,                // address index of window segment 0
    output wire [3:0]           sw_newest,              // address index of the newest segment
    output wire [3:0]           sw_tail,                // data word after the newest segment
    output reg  [3:0]           sw_live,                // segments stored
    output reg  [3:0]           sw_dense_base,          // dense: first word of window segment 0
    output reg  [8:0]           sw_full                 // per address index: segment holds 16 words
);

    // iact address SPad entries = address indices of the sliding-window
    // buffer (9 x 4b, Fig. 17)
    localparam ADDR_DEPTH = 9;

    // ---------------------------------------------------------- input FIFO
    // PE I/O FIFO (Fig. 18b): beats wait here while the previous beat is
    // being written into the SPads one element per cycle
    wire        f_valid;
    wire [23:0] f_data;
    wire        f_pop;

    sync_fifo #(.WIDTH(24), .DEPTH(FIFO_DEPTH)) u_fifo (
        .clk(clk), .rst_n(rst_n),
        .in_enable(in_enable), .in_ready(in_ready), .in_data(in_data),
        .out_enable(f_valid), .out_ready(f_pop), .out_data(f_data));

    // ---------------------------------------------------------- unpacking
    // packet state: header -> address beats (sparse only) -> data beats
    localparam S_HDR = 2'd0, S_ADDR = 2'd1, S_DATA = 2'd2;
    reg [1:0]            state;
    reg                  beat_valid;                // beat holds a beat from the FIFO
    reg [23:0]           beat;                      // the beat being unpacked
    reg [2:0]            elem_idx;                  // element index inside beat
    reg [NSEGMENT_W-1:0] addr_cnt;                  // addresses written in this packet
    reg [NENTRY_W-1:0]   data_cnt;                  // data entries written in this packet

    // iact sliding-window buffer registers
    reg [3:0]        tail_idx, tail_word;           // tail (committed packets); unchanged
                                                    // from header to commit, so it is also
                                                    // where the packet being written starts
    reg [3:0]        addr_wr_idx;                   // address index of the next address write
    reg [ADDR_W-1:0] last_addr_rel;                 // relative start of the last segment

    // elements per data beat: iact sparse 2 x 12b, iact dense 3 x 8b, weight
    // sparse 1 x 24b (weight dense: see wd_* below)
    wire dense_unpack        = IACT && !sparse_en; // 3 × 8b per beat
    wire [2:0] data_per_beat = IACT ? (sparse_en ? 3'd2 : 3'd3) : 3'd1;

    // weight dense registers: held value, row of the next value in its column
    reg        wd_hold_valid;
    reg [7:0]  wd_hold;
    reg [5:0]  wd_row;

    // header fields of the current beat
    wire [NSEGMENT_W-1:0] h_n_segment = beat[NSEGMENT_W-1:0];
    wire [NENTRY_W-1:0]   h_n_entry   = beat[NSEGMENT_W +: NENTRY_W];
    wire                  h_reset     = IACT && beat[NSEGMENT_W + NENTRY_W];

    // iact: never hold more segments than one window
    wire [4:0] live_after  = (h_reset ? 5'd0 : {1'b0, sw_live}) + h_n_segment;
    wire       sw_has_room = !IACT || live_after <= cfg_n_segment;

    // one header / address / data element is handled this cycle
    wire hdr_ok  = state == S_HDR && beat_valid && en && sw_has_room;
    wire do_addr = state == S_ADDR && beat_valid && en;
    wire do_data = state == S_DATA && beat_valid && en;

    // last address / last data entry of the packet
    wire addr_last = addr_cnt == pkt_n_segment - 1'b1;
    wire data_last = data_cnt == pkt_n_entry - 1'b1;

    // ---------------------------------------------------------- weight dense pairing
    // this cycle: a held value pairs with v0; else v0 is the column's last
    // value (odd M0: pad lane 0); else v0, v1 pair inside the beat, and if
    // that leaves only v2 in the beat (and v2 is not the column's last value)
    // v2 is held in the same cycle; else v0 is the beat's last element and is
    // held (no write; happens only when a column starts at element 2, never)
    wire        wd       = !IACT && !sparse_en;
    wire [31:0] beat_ext = {8'b0, beat};
    wire [7:0]  wd_v0    = beat_ext[elem_idx*8 +: 8];
    wire [7:0]  wd_v1    = beat_ext[(elem_idx + 1'b1)*8 +: 8];
    wire [7:0]  wd_v2    = beat_ext[(elem_idx + 2'd2)*8 +: 8];
    wire        wd_col_last = wd_row == cfg_m0 - 1'b1;           // v0 is the column's last value
    wire        wd_pair2    = !wd_hold_valid && !wd_col_last && elem_idx != 3'd2;
    wire        wd_take3    = wd_pair2 && elem_idx == 3'd0 && ({1'b0, wd_row} + 7'd3) < {1'b0, cfg_m0};
    wire        wd_write    = wd_hold_valid || wd_col_last || elem_idx != 3'd2;
    wire [2:0]  wd_used     = wd_take3 ? 3'd3 : wd_pair2 ? 3'd2 : 3'd1;   // values used this cycle
    wire [5:0]  wd_row_next = wd_row + wd_used;
    wire        wd_col_end  = wd_row_next == cfg_m0;              // column used up this cycle
    wire [2:0]  wd_elem_next = elem_idx + wd_used;
    wire [23:0] wd_entry    = wd_hold_valid ? {4'b0, wd_v0, 4'b0, wd_hold}
                            : wd_col_last   ? {12'b0, 4'b0, wd_v0}
                            :                 {4'b0, wd_v1, 4'b0, wd_v0};

    // a data SPad entry is written this cycle
    wire data_wr = do_data && (!wd || wd_write);

    // the current beat is used up this cycle
    wire beat_done = hdr_ok ||
                     (do_addr && (elem_idx == APB - 1 || addr_last)) ||
                     (do_data && !wd && (elem_idx == data_per_beat - 1 || data_last)) ||
                     (do_data && wd && (wd_col_end || wd_elem_next == 3'd3 || (wd_write && data_last)));

    // take the next beat when the register is empty or used up this cycle
    assign f_pop     = f_valid && (!beat_valid || beat_done);
    assign load_idle = state == S_HDR && !beat_valid && !f_valid;

    // ---------------------------------------------------------- SPad writes
    // address element of this cycle (relative to the packet for iacts)
    wire [ADDR_W-1:0] addr_rel = beat[elem_idx*ADDR_W +: ADDR_W];

    // address SPad: iact = address index, absolute word = tail + relative start;
    // weight = column index, address as sent
    assign addr_we    = do_addr;
    assign addr_waddr = IACT ? addr_wr_idx : addr_cnt[ADDR_AW-1:0];
    assign addr_wdata = IACT ? ADDR_W'(tail_word + addr_rel) : addr_rel;    // 4b add wraps mod 16

    // data SPad: iact words continue from the tail (4b add wraps mod 16);
    // dense values get count = 0 (§IV-A)
    assign data_we    = data_wr;
    assign data_waddr = IACT ? DATA_AW'(tail_word + data_cnt[3:0]) : data_cnt[DATA_AW-1:0];
    assign data_wdata = dense_unpack ? {{(ENTRY_W-8){1'b0}}, beat[elem_idx*8 +: 8]}
                      : IACT         ? beat[elem_idx*12 +: ENTRY_W]
                      : sparse_en    ? beat[ENTRY_W-1:0]
                      :                ENTRY_W'(wd_entry);                               // dense weight: count = 0

    // ---------------------------------------------------------- packet end
    // a packet completes with its header (no addresses / data), its last
    // address (no data) or its last data entry
    wire empty_pkt = hdr_ok && !(sparse_en && h_n_segment != 0) && h_n_entry == 0;
    wire end_addr  = do_addr && addr_last && pkt_n_entry == 0;
    wire end_data  = data_wr && data_last;
    wire commit    = empty_pkt || end_addr || end_data;
    assign pkt_done = commit;

    // values of the packet being committed (header-only: straight from beat;
    // a reset header clears the tail in the same cycle, so the start is 0)
    wire [3:0]            commit_start_idx  = (empty_pkt && h_reset) ? 4'd0 : tail_idx;
    wire [3:0]            commit_start_word = (empty_pkt && h_reset) ? 4'd0 : tail_word;
    wire [NSEGMENT_W-1:0] commit_n_segment  = empty_pkt ? h_n_segment : pkt_n_segment;
    wire [NENTRY_W-1:0]   commit_n_entry    = empty_pkt ? h_n_entry : pkt_n_entry;

    // new tail address index and that of the packet's last segment (mod 9); the
    // last segment is full when it holds 16 words
    wire [4:0] tail_idx_sum      = commit_start_idx + commit_n_segment;                // <= 8 + 9
    wire [3:0] new_tail_idx      = tail_idx_sum >= ADDR_DEPTH ? 4'(tail_idx_sum - ADDR_DEPTH) : tail_idx_sum[3:0];
    wire [4:0] last_sum          = tail_idx_sum - 1'b1;
    wire [3:0] last_idx          = last_sum >= ADDR_DEPTH ? 4'(last_sum - ADDR_DEPTH) : last_sum[3:0];
    wire       last_segment_full = sparse_en && commit_n_segment != 0 && (commit_n_entry - last_addr_rel) == 5'd16;

    // newest segment = address index before the tail; it ends at the tail word
    assign sw_newest = (tail_idx == 0) ? 4'd8 : tail_idx - 1'b1;
    assign sw_tail   = tail_word;

    always @(posedge clk) begin
        if (!rst_n) begin
            state      <= S_HDR;
            beat_valid <= 1'b0;
            loaded     <= 1'b0;
            tail_idx   <= 0;  tail_word <= 0;
            sw_head    <= 0;  sw_live <= 0;  sw_dense_base <= 0;  sw_full <= 0;
            wd_hold_valid <= 1'b0;
        end else begin
            // ---------------------------------------------- beat register
            // load the next beat, or step to the next element of this beat
            if (f_pop) begin
                beat       <= f_data;
                beat_valid <= 1'b1;
                elem_idx   <= 3'd0;
            end else if (beat_done) begin
                beat_valid <= 1'b0;
            end else if (do_data && wd) begin
                elem_idx <= wd_elem_next;
            end else if (do_addr || do_data) begin
                elem_idx <= elem_idx + 1'b1;
            end

            // ---------------------------------------------- weight dense pairing state
            if (hdr_ok) begin
                wd_hold_valid <= 1'b0;
                wd_row        <= 6'd0;
            end else if (do_data && wd) begin
                wd_hold_valid <= !wd_write || wd_take3;
                if (wd_take3)       wd_hold <= wd_v2;
                else if (!wd_write) wd_hold <= wd_v0;
                wd_row        <= wd_col_end ? 6'd0 : wd_row_next;
            end

            if (clear) loaded <= 1'b0;

            // ---------------------------------------------- packet state
            case (state)
                // header: keep pkt_n_segment / pkt_n_entry, start at the tail (reset: at 0)
                S_HDR: if (hdr_ok) begin
                    pkt_n_segment  <= h_n_segment;
                    pkt_n_entry    <= h_n_entry;
                    addr_cnt       <= 0;
                    data_cnt       <= 0;
                    loaded         <= 1'b0;
                    addr_wr_idx    <= h_reset ? 4'd0 : tail_idx;
                    last_addr_rel  <= 0;
                    if (sparse_en && h_n_segment != 0) state <= S_ADDR;
                    else if (h_n_entry != 0)       state <= S_DATA;
                    else                           loaded <= 1'b1;
                end
                // address beats: one address per cycle, next address index (mod 9)
                S_ADDR: if (do_addr) begin
                    addr_cnt      <= addr_cnt + 1'b1;
                    addr_wr_idx   <= (addr_wr_idx == ADDR_DEPTH - 1) ? 4'd0 : addr_wr_idx + 1'b1;
                    last_addr_rel <= addr_rel;
                    if (addr_last) begin
                        if (pkt_n_entry != 0) state <= S_DATA;
                        else begin
                            state  <= S_HDR;
                            loaded <= 1'b1;
                        end
                    end
                end
                // data beats: one data entry per cycle
                S_DATA: if (data_wr) begin
                    data_cnt <= data_cnt + 1'b1;
                    if (data_last) begin
                        state  <= S_HDR;
                        loaded <= 1'b1;
                    end
                end
                default: state <= S_HDR;
            endcase

            // ---------------------------------------------- iact sliding-window buffer state
            // reset header: empty the buffer; drop: move the head past the
            // oldest segment; commit: move the tail past the new packet
            if (IACT) begin
                if (hdr_ok && h_reset) begin
                    tail_idx <= 0;  tail_word <= 0;
                    sw_head  <= 0;  sw_live <= 0;  sw_dense_base <= 0;  sw_full <= 0;
                end else if (drop) begin
                    sw_head <= (sw_head == ADDR_DEPTH - 1) ? 4'd0 : sw_head + 1'b1;
                    sw_live <= sw_live - 1'b1;
                    if (!sparse_en) sw_dense_base <= sw_dense_base + cfg_c0u[3:0];
                end
                if (do_addr)
                    sw_full[addr_wr_idx] <= 1'b0;
                if (commit) begin
                    tail_idx  <= new_tail_idx;
                    tail_word <= commit_start_word + commit_n_entry[3:0];
                    sw_live   <= (hdr_ok && h_reset ? 4'd0 : sw_live) + commit_n_segment - (drop ? 1'b1 : 1'b0);
                    if (last_segment_full) sw_full[last_idx] <= 1'b1;
                end
            end
        end
    end

`ifndef SYNTHESIS
    // ---------------------------------------------------------- SPad limits
    // simulation only: check each header against the SPad sizes (Fig. 17)
    reg        sim_limit_error = 1'b0;
    reg  [4:0] sim_len [0:ADDR_DEPTH-1];     // words of each segment
    integer    sim_total = 0;           // words in the buffer
    wire [4:0] sim_drop_len = sparse_en ? sim_len[sw_head] : cfg_c0u;
    integer    sim_before, sim_next;

    // weight: columns / entries of one packet; iact: segments / words in the
    // buffer after the packet (minus a segment dropped in the same cycle)
    always @(posedge clk) begin
        if (!rst_n) begin
            sim_limit_error <= 1'b0;
            sim_total       <= 0;
        end else if (!IACT) begin
            if (hdr_ok && sparse_en && h_n_segment > 16)
                sim_limit(1'b1, $sformatf("weight addr SPad: %0d columns > 16", h_n_segment));
            if (hdr_ok && h_n_entry > 96)
                sim_limit(1'b1, $sformatf("weight data SPad: %0d entries > 96", h_n_entry));
        end else begin
            sim_before = (hdr_ok && h_reset) ? 0 : sim_total - (drop ? sim_drop_len : 0);
            if (hdr_ok && live_after > ADDR_DEPTH)
                sim_limit(1'b1, $sformatf("iact addr SPad: %0d segments > %0d", live_after, ADDR_DEPTH));
            if (hdr_ok && sim_before + h_n_entry > 16)
                sim_limit(1'b1, $sformatf("iact data SPad: %0d words in the buffer + %0d in this packet > 16",
                                          sim_before, h_n_entry));
            if (do_addr && addr_cnt != 0)
                sim_len[(addr_wr_idx == 0) ? ADDR_DEPTH - 1 : addr_wr_idx - 1] <= addr_rel - last_addr_rel;
            if (commit && sparse_en && commit_n_segment != 0)
                sim_len[last_idx] <= commit_n_entry - last_addr_rel;
            sim_next = sim_before + (commit ? commit_n_entry : 0);
            sim_total <= sim_next;
        end
    end

    // report a limit hit; stop unless SPAD_LIMIT_TEST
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
