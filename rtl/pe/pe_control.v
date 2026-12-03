`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_control : Eyeriss v2 sparse PE control, pipeline stages 1-5 (one window)
//
// Eyeriss v2 §IV-A, Fig. 17: the sparse PE has seven pipeline stages and five
// SPads. The first two stages fetch non-zero iacts, the next three read the
// corresponding weights, the last two do the MAC and write the psum back / out.
// The iact is read before the weight, so a weight is only read for a non-zero
// iact. In the CSC format the address must be read before the count-data pair.
//
// One clock per stage (2026-10-14). Stages 1-5 are in this module:
//   1  iact address SPad read  (iact CSC column read, sub-stage A)
//   2  iact data SPad read     (iact CSC column read, sub-stages B / O)
//   3  window position of the iact; weight address SPad read
//                              (weight CSC column read, sub-stage A)
//   4  weight data SPad read   (weight CSC column read, sub-stages B / O)
//   5  psum address = accumulated counts (§IV-A: "the corresponding addresses
//      of the psums to update can be calculated by accumulating the counts"),
//      registered in s5_*
//   6-7 MAC and psum read / update: pe_psum + mac_top (mac_* port)
// Which work sits in which of the three weight stages is not spelled out in the
// paper; this split is this project's reading of §IV-A.
//
// CSC column read (iact and weight sections below, formerly csc_decode.v):
// one request reads one column (one iact segment / one weight column) and
// returns one data SPad entry per cycle (iact: one 12b word, weight: two
// 12b words = two count-data pairs, §IV-B).
//   A  request accepted; the address SPad reads address[c] and address[c+1]
//      (the column's first entry and the next column's first entry, §IV-A,
//      Fig. 16) on its two read ports (the second port is this project's)
//   B  address SPad output = start / end; one data SPad read per cycle
//   O  data SPad output = one count-data pair per lane (held while the next
//      stage is not ready)
//   Back-to-back columns have no bubble; an empty column costs one cycle in B.
// The address SPads store column start addresses only; the last column ends
// at the packet's pkt_n_entry (weight) or the buffer tail sw_tail (iact)
// (golden/csc_encode.py). Dense mode (§IV-A end):
// the address SPads are not read and the count is fixed to 0.
// Row of a pair = previous row + count + 1 (the column starts at row -1):
// count = number of leading zeros before the non-zero value (§IV-A).
//
// Window position -> weight column (golden/pe_control.py):
//   iact at row r of segment k -> window position p = k*C0U + r -> weight
//   column p. Positions p >= C0S (tail of the last segment) and zero iacts
//   (dense zeros, count-overflow placeholders) fetch no weights.
// Window sliding (§IV-A, 2026-10-14): the iact SPads are a sliding-window
// buffer kept by pe_load (golden/pe_load.py IactSlidingWindow): a new segment
// overwrites a segment already computed, no data is moved. Each segment has
// one entry address[i] of the address vector (Fig. 16); i is called the
// address index. The address index / word pointers return to 0 after
// address index 8 / word 15. Segment k of the window has address index
// (sw_head + k) mod 9.
//
// win_enable / win_ready starts a window; win_done pulses once when every
// segment has been requested and stages 1-5 are empty. That is at least two
// cycles after the last MAC beat is accepted (mac_enable && mac_ready), later
// if iacts that fetch no weights are still being read; a window with no MAC
// beat at all (every iact zero) also ends with win_done.
// Config and sliding-window state must be stable from win start to win_done.
//
// SPad sizes: Eyeriss v2 Fig. 17 / Table IV.
// Reference: golden/pe_control.py, golden/csc_decode.py (column_beats).
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_control (
    input  wire                        clk,                    // PE clock
    input  wire                        rst_n,                  // synchronous reset, active low

    // ---- per-layer config (stable from win start to win_done)
    input  wire                        iact_sparse_en,         // 1: iacts in CSC format, 0: dense (§IV-A end)
    input  wire                        wght_sparse_en,         // 1: weights in CSC format, 0: dense
    input  wire [5:0]                  cfg_m0,                 // M0: output channels (dense weights: ceil(M0 / 2) entries per column)
    input  wire [4:0]                  cfg_c0u,                // iacts per segment (C0 x U); dense: also words per segment
    input  wire [4:0]                  cfg_c0s,                // iacts per window (C0 x S)
    input  wire [3:0]                  cfg_n_segment,          // segments per window, ceil(C0S / C0U)

    // ---- iact sliding-window buffer state (from the iact pe_load)
    input  wire [3:0]                  sw_head,                 // address index of window segment 0
    input  wire [3:0]                  sw_newest,               // address index of the newest segment (ends at sw_tail)
    input  wire [3:0]                  sw_tail,                 // iact data SPad word after the newest segment
    input  wire [8:0]                  sw_full,                 // per address index: segment holds 16 words
    input  wire [3:0]                  sw_dense_base,           // dense iacts: first word of window segment 0

    // ---- weight packet header (from the weight pe_load; not config)
    input  wire [4:0]                  wpkt_n_segment,         // segments (weight columns) in the weight packet
    input  wire [6:0]                  wpkt_n_entry,           // data SPad entries in the weight packet (end of the last column)

    // ---- window handshake
    input  wire                        win_enable,             // start a window
    output wire                        win_ready,              // no window running
    output reg                         win_done,               // pulse: window finished in stages 1-5

    // ---- iact address SPad, 9 x 4b (read ports)
    output wire                        i_addr_re0,             // read enable, port 0 (address[c])
    output wire [3:0]                  i_addr_raddr0,          // address index c
    input  wire [3:0]                  i_addr_rdata0,          // first data word of segment c
    output wire                        i_addr_re1,             // read enable, port 1 (address[c+1])
    output wire [3:0]                  i_addr_raddr1,          // address index c + 1 (mod 9)
    input  wire [3:0]                  i_addr_rdata1,          // first data word of the next segment
    // ---- iact data SPad, 16 x 12b (read port)
    output wire                        i_data_re,              // read enable
    output wire [3:0]                  i_data_raddr,           // word address
    input  wire [`PAIR_W-1:0]          i_data_rdata,           // {count[3:0], data[7:0]}

    // ---- weight address SPad, 16 x 7b (read ports)
    output wire                        w_addr_re0,             // read enable, port 0 (address[p])
    output wire [3:0]                  w_addr_raddr0,          // weight column p
    input  wire [6:0]                  w_addr_rdata0,          // first data entry of column p
    output wire                        w_addr_re1,             // read enable, port 1 (address[p+1])
    output wire [3:0]                  w_addr_raddr1,          // weight column p + 1
    input  wire [6:0]                  w_addr_rdata1,          // first data entry of column p + 1
    // ---- weight data SPad, 96 x 24b (read port)
    output wire                        w_data_re,              // read enable
    output wire [6:0]                  w_data_raddr,           // entry address
    input  wire [`SIMD*`PAIR_W-1:0]    w_data_rdata,           // two count-data pairs (SIMD lanes 1, 0)

    // ---- stage 5 -> MAC stage (one beat per weight data entry, two SIMD lanes)
    output wire                        mac_enable,             // beat valid
    input  wire                        mac_ready,              // MAC stage takes the beat
    output wire [`DATA_W-1:0]          mac_iact,               // non-zero iact (same for both lanes)
    output wire [`SIMD*`ROW_W-1:0]     mac_row,                // psum address per lane
    output wire [`SIMD*`DATA_W-1:0]    mac_wght,               // weight per lane
    output wire [`SIMD-1:0]            mac_gated               // lane holds the all-zero pad pair (§IV-B)
);

    // =========================================================================
    // Window control: start a window, request its segments k = 0 .. n_segment-1 in
    // order, finish when all are requested and stages 1-5 are empty.
    // =========================================================================
    reg        win_busy;                // a window is in progress
    reg        s5_valid;                // stage-5 register holds a beat
    reg  [3:0] next_segment;            // next iact segment to request (k)
    wire       i_idle, w_idle;          // iact / weight column reads empty

    assign win_ready = !win_busy;
    wire win_fire = win_enable && win_ready;

    // segment k of the window has address index (sw_head + k) mod 9
    wire        i_req_ready;
    wire        i_req_enable    = win_busy && (next_segment < cfg_n_segment);
    wire [4:0]  segment_idx_sum = sw_head + next_segment;                   // <= 8 + 8
    wire [3:0]  segment_idx     = segment_idx_sum >= 9 ? 4'(segment_idx_sum - 9) : segment_idx_sum[3:0];
    wire        i_req_fire      = i_req_enable && i_req_ready;

    always @(posedge clk) begin
        if (!rst_n) begin
            win_busy <= 1'b0;
            win_done <= 1'b0;
        end else begin
            win_done <= 1'b0;
            if (win_fire) begin
                win_busy     <= 1'b1;
                next_segment <= 4'd0;
            end else if (win_busy) begin
                if (i_req_fire)
                    next_segment <= next_segment + 1'b1;
                if (!i_req_enable && i_idle && w_idle && !s5_valid) begin
                    win_busy <= 1'b0;
                    win_done <= 1'b1;
                end
            end
        end
    end

    // =========================================================================
    // Stages 1-2: iact CSC column read (one segment per request, one lane,
    // iact SPads are a sliding-window buffer). The segment index k travels with the request and
    // comes out with every iact (i_out_segment).
    // =========================================================================

    // ---- outputs of this section (declared first: used before their logic)
    wire              i_out_enable, i_out_ready;   // iact valid / taken by stage 3
    wire [`ROW_W-1:0] i_out_row;                   // row r of the iact inside its segment

    // ---- sub-stage A, request side: is there an address[c+1] (else the
    // segment ends at the buffer tail sw_tail), next address index, dense start word
    wire       i_req_has_next    = segment_idx != sw_newest;
    wire [3:0] i_next_idx        = (segment_idx == 4'd8) ? 4'd0 : segment_idx + 1'b1;
    wire [4:0] i_req_dense_start = 5'((sw_dense_base + next_segment * cfg_c0u) % 16);

    // ---- sub-stage A, address SPad reads (sparse only)
    wire i_a_take;                      // sub-stage B takes A this cycle
    reg  i_a_valid;
    assign i_req_ready   = !i_a_valid || i_a_take;
    assign i_addr_re0    = i_req_fire && iact_sparse_en;
    assign i_addr_raddr0 = segment_idx;
    assign i_addr_re1    = i_req_fire && iact_sparse_en && i_req_has_next;
    assign i_addr_raddr1 = i_next_idx;

    // ---- sub-stage A registers (request kept while the address SPad reads)
    reg [3:0] i_a_segment;              // k of the requested segment
    reg       i_a_has_next;             // address[c+1] exists
    reg       i_a_full;                 // segment holds 16 words
    reg [4:0] i_a_dense_start;          // dense start word

    always @(posedge clk) begin
        if (!rst_n)
            i_a_valid <= 1'b0;
        else if (i_req_fire)
            i_a_valid <= 1'b1;
        else if (i_a_take)
            i_a_valid <= 1'b0;

        if (i_req_fire) begin
            i_a_segment     <= next_segment;
            i_a_has_next    <= i_req_has_next;
            i_a_full        <= sw_full[segment_idx];
            i_a_dense_start <= i_req_dense_start;
        end
    end

    // ---- segment range from the address SPad outputs (held until A is
    // taken). The words may continue from 15 to 0: length = (end - start)
    // mod 16; a full segment (sw_full) with length 0 holds 16 words.
    wire [4:0] i_a_start = iact_sparse_en ? 5'(i_addr_rdata0) : i_a_dense_start;
    wire [4:0] i_a_end   = iact_sparse_en ? (i_a_has_next ? 5'(i_addr_rdata1) : 5'(sw_tail))
                                          : i_a_dense_start + cfg_c0u;
    wire [4:0] i_a_diff  = 5'((i_a_end - i_a_start) % 16);
    wire [4:0] i_a_words = !iact_sparse_en             ? cfg_c0u
                         : (i_a_full && i_a_diff == 0) ? 5'd16
                         : i_a_diff;

    // ---- sub-stage B: one iact data SPad read per cycle. The first word of
    // a segment is read straight from A (no bubble between segments).
    reg       i_b_active;               // a segment is being read
    reg [4:0] i_b_ptr, i_b_left;        // next word, words left
    reg       i_b_first;                // next word is the segment's first
    reg [3:0] i_b_segment;
    reg       i_o_valid;

    assign i_a_take = i_a_valid && !i_b_active;

    wire [4:0] i_cur_ptr     = i_b_active ? i_b_ptr   : i_a_start;
    wire [4:0] i_cur_left    = i_b_active ? i_b_left  : i_a_words;
    wire       i_cur_first   = i_b_active ? i_b_first : 1'b1;
    wire [3:0] i_cur_segment = i_b_active ? i_b_segment   : i_a_segment;
    wire       i_cur_pending = i_b_active || (i_a_valid && i_a_words != 0);
    wire       i_cur_last    = i_cur_left == 1;
    wire [4:0] i_next_ptr    = (i_cur_ptr == 15) ? 5'd0 : i_cur_ptr + 1'b1; // word 15 -> word 0

    wire i_data_rd_fire = i_cur_pending && (!i_o_valid || i_out_ready);

    assign i_data_re    = i_data_rd_fire;
    assign i_data_raddr = i_cur_ptr[3:0];

    always @(posedge clk) begin
        if (!rst_n)
            i_b_active <= 1'b0;
        else
            i_b_active <= i_cur_pending && !(i_data_rd_fire && i_cur_last);

        if (i_cur_pending) begin
            i_b_ptr     <= i_data_rd_fire ? i_next_ptr : i_cur_ptr;
            i_b_left    <= i_data_rd_fire ? i_cur_left - 1'b1 : i_cur_left;
            i_b_first   <= i_data_rd_fire ? 1'b0 : i_cur_first;
            i_b_segment <= i_cur_segment;
        end
    end

    // ---- sub-stage O: iact data SPad output = one count-data pair (the
    // SPad holds it while i_out_ready = 0); its row inside the segment
    reg              i_o_first;
    reg [3:0]        i_o_segment;
    reg [`ROW_W-1:0] i_prev_row;        // row of the previous pair of this segment

    wire i_out_fire = i_o_valid && i_out_ready;

    always @(posedge clk) begin
        if (!rst_n)
            i_o_valid <= 1'b0;
        else if (i_data_rd_fire)
            i_o_valid <= 1'b1;
        else if (i_out_ready)
            i_o_valid <= 1'b0;

        if (i_data_rd_fire) begin
            i_o_first   <= i_cur_first;
            i_o_segment <= i_cur_segment;
        end
        if (i_out_fire)
            i_prev_row <= i_out_row;
    end

    wire [`COUNT_W-1:0] i_cnt = i_data_rdata[`DATA_W +: `COUNT_W];
    assign              i_out_row  = (i_o_first ? {`ROW_W{1'b0}} : i_prev_row + 1'b1) + i_cnt;
    wire [`DATA_W-1:0]  i_out_data    = i_data_rdata[`DATA_W-1:0];
    wire [3:0]          i_out_segment = i_o_segment;                     // k: segment index in the window

    assign i_out_enable = i_o_valid;
    assign i_idle       = !i_a_valid && !i_b_active && !i_o_valid;

    // =========================================================================
    // Stage 2/3: iact -> weight column. A non-zero iact at window position
    // p < C0S requests weight column p; any other iact is dropped at once.
    // =========================================================================
    wire [8:0] win_pos         = i_out_segment * cfg_c0u + i_out_row; // p = k*C0U + r
    wire       iact_needs_wght = (i_out_data != 0) && (win_pos < cfg_c0s);

    wire       w_req_ready;
    wire       w_req_enable = i_out_enable && iact_needs_wght;
    assign     i_out_ready  = iact_needs_wght ? w_req_ready : 1'b1;      // drop: consume at once

    // =========================================================================
    // Stages 3-4: weight CSC column read (one weight column per non-zero iact,
    // two SIMD lanes per entry, §IV-B). The iact value travels with the request
    // and comes out with every weight entry (w_out_iact).
    // =========================================================================
    wire [3:0] w_req_col  = win_pos[3:0];                       // p < C0S <= 16
    wire       w_req_fire = w_req_enable && w_req_ready;

    // ---- outputs of this section (declared first: used before their logic)
    wire                     w_out_enable, w_out_ready;  // weight entry valid / taken by stage 5
    wire [`SIMD*`ROW_W-1:0]  w_out_row;                  // psum address per lane
    wire [`SIMD*`DATA_W-1:0] w_out_wght;                 // weight per lane
    wire [`SIMD-1:0]         w_out_gated;                // lane is the SIMD pad pair

    // ---- sub-stage A, request side: is there an address[p+1] (else the
    // column ends at the weight packet's pkt_n_entry), next column, dense start entry
    wire       w_req_has_next = ({1'b0, w_req_col} + 1'b1) < wpkt_n_segment;
    wire [3:0] w_next_col     = w_req_col + 1'b1;
    // dense weights: a column of M0 weights takes ceil(M0 / 2) entries (SIMD = 2, §IV-B)
    wire [6:0] w_dense_col_entries = 7'((cfg_m0 + 1'b1) >> 1);
    wire [6:0] w_req_dense_start   = w_req_col * w_dense_col_entries;

    // ---- sub-stage A, address SPad reads (sparse only)
    wire w_a_take;                      // sub-stage B takes A this cycle
    reg  w_a_valid;
    assign w_req_ready   = !w_a_valid || w_a_take;
    assign w_addr_re0    = w_req_fire && wght_sparse_en;
    assign w_addr_raddr0 = w_req_col;
    assign w_addr_re1    = w_req_fire && wght_sparse_en && w_req_has_next;
    assign w_addr_raddr1 = w_next_col;

    // ---- sub-stage A registers (request kept while the address SPad reads)
    reg [`DATA_W-1:0] w_a_iact;         // iact that requested this column
    reg               w_a_has_next;     // address[p+1] exists
    reg [6:0]         w_a_dense_start;  // dense start entry

    always @(posedge clk) begin
        if (!rst_n)
            w_a_valid <= 1'b0;
        else if (w_req_fire)
            w_a_valid <= 1'b1;
        else if (w_a_take)
            w_a_valid <= 1'b0;

        if (w_req_fire) begin
            w_a_iact        <= i_out_data;
            w_a_has_next    <= w_req_has_next;
            w_a_dense_start <= w_req_dense_start;
        end
    end

    // ---- column range from the address SPad outputs (held until A is taken)
    wire [6:0] w_a_start = wght_sparse_en ? w_addr_rdata0 : w_a_dense_start;
    wire [6:0] w_a_end   = wght_sparse_en ? (w_a_has_next ? w_addr_rdata1 : wpkt_n_entry)
                                          : w_a_dense_start + w_dense_col_entries;
    wire [6:0] w_a_entries = !wght_sparse_en ? w_dense_col_entries : w_a_end - w_a_start;

    // ---- sub-stage B: one weight data SPad read per cycle. The first entry of
    // a column is read straight from A (no bubble between columns).
    reg               w_b_active;        // a column is being read
    reg [6:0]         w_b_ptr, w_b_left; // next entry, entries left
    reg               w_b_first;         // next entry is the column's first
    reg [`DATA_W-1:0] w_b_iact;
    reg               w_o_valid;

    assign w_a_take = w_a_valid && !w_b_active;

    wire [6:0]         w_cur_ptr     = w_b_active ? w_b_ptr   : w_a_start;
    wire [6:0]         w_cur_left    = w_b_active ? w_b_left  : w_a_entries;
    wire               w_cur_first   = w_b_active ? w_b_first : 1'b1;
    wire [`DATA_W-1:0] w_cur_iact    = w_b_active ? w_b_iact  : w_a_iact;
    wire               w_cur_pending = w_b_active || (w_a_valid && w_a_entries != 0);
    wire               w_cur_last    = w_cur_left == 1;
    wire [6:0]         w_next_ptr    = w_cur_ptr + 1'b1;   // no wrap: a weight packet starts at entry 0, <= 96 entries

    wire w_data_rd_fire = w_cur_pending && (!w_o_valid || w_out_ready);

    assign w_data_re    = w_data_rd_fire;
    assign w_data_raddr = w_cur_ptr;

    always @(posedge clk) begin
        if (!rst_n)
            w_b_active <= 1'b0;
        else
            w_b_active <= w_cur_pending && !(w_data_rd_fire && w_cur_last);

        if (w_cur_pending) begin
            w_b_ptr   <= w_data_rd_fire ? w_next_ptr : w_cur_ptr;
            w_b_left  <= w_data_rd_fire ? w_cur_left - 1'b1 : w_cur_left;
            w_b_first <= w_data_rd_fire ? 1'b0 : w_cur_first;
            w_b_iact  <= w_cur_iact;
        end
    end

    // ---- sub-stage O: weight data SPad output = two count-data pairs (the
    // SPad holds them while w_out_ready = 0)
    reg               w_o_first;
    reg [`DATA_W-1:0] w_o_iact;
    reg [`ROW_W-1:0]  w_prev_row;       // row of lane 1 of the previous entry of this column

    wire w_out_fire = w_o_valid && w_out_ready;

    always @(posedge clk) begin
        if (!rst_n)
            w_o_valid <= 1'b0;
        else if (w_data_rd_fire)
            w_o_valid <= 1'b1;
        else if (w_out_ready)
            w_o_valid <= 1'b0;

        if (w_data_rd_fire) begin
            w_o_first <= w_cur_first;
            w_o_iact  <= w_cur_iact;
        end
        if (w_out_fire)
            w_prev_row <= w_out_row[(`SIMD-1)*`ROW_W +: `ROW_W];
    end

    // ---- stage 5 psum addresses: row = previous row + count + 1, lane 1
    // continues from lane 0. An all-zero count-data pair is the SIMD pad of a
    // column with an odd number of non-zero weights (§IV-B) and is gated.
    wire [`DATA_W-1:0]       w_out_iact = w_o_iact;
    wire [`ROW_W-1:0]        w_lane_row_base [0:`SIMD];

    assign w_lane_row_base[0] = w_o_first ? {`ROW_W{1'b0}} : w_prev_row + 1'b1;

    genvar l;
    generate
        for (l = 0; l < `SIMD; l = l + 1) begin : g_lane
            wire [`COUNT_W-1:0] cnt = w_data_rdata[l*`PAIR_W + `DATA_W +: `COUNT_W];
            wire [`DATA_W-1:0]  dat = w_data_rdata[l*`PAIR_W +: `DATA_W];
            wire [`ROW_W-1:0]   row = w_lane_row_base[l] + cnt;

            assign w_lane_row_base[l+1]                 = row + 1'b1;
            assign w_out_row[l*`ROW_W +: `ROW_W]    = row;
            assign w_out_wght[l*`DATA_W +: `DATA_W] = dat;
            assign w_out_gated[l]                   = (cnt == 0) && (dat == 0);
        end
    endgenerate

    assign w_out_enable = w_o_valid;
    assign w_idle       = !w_a_valid && !w_b_active && !w_o_valid;

    // =========================================================================
    // Stage 5 register: closes stage 5 (the psum addresses above are formed
    // while the weight entry leaves the SPad) and feeds the MAC stage.
    // =========================================================================
    reg [`DATA_W-1:0]         s5_iact;
    reg [`SIMD*`ROW_W-1:0]    s5_row;
    reg [`SIMD*`DATA_W-1:0]   s5_wght;
    reg [`SIMD-1:0]           s5_gated;

    assign w_out_ready = !s5_valid || mac_ready;

    always @(posedge clk) begin
        if (!rst_n)
            s5_valid <= 1'b0;
        else if (w_out_enable && w_out_ready)
            s5_valid <= 1'b1;
        else if (mac_ready)
            s5_valid <= 1'b0;

        if (w_out_enable && w_out_ready) begin
            s5_iact  <= w_out_iact;
            s5_row   <= w_out_row;
            s5_wght  <= w_out_wght;
            s5_gated <= w_out_gated;
        end
    end

    assign mac_enable = s5_valid;
    assign mac_iact   = s5_iact;
    assign mac_row    = s5_row;
    assign mac_wght   = s5_wght;
    assign mac_gated  = s5_gated;

endmodule

`default_nettype wire
