`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// csc_decode : reads one CSC column per request and streams its data words
//
// Shared by iact (LANES = 1) and weight (LANES = 2, SIMD) paths.
// Format: golden/csc_encode.py. Reference model: golden/csc_decode.py
// (column_beats). Eyeriss v2 §IV-A: the address must be read before the
// data-count pair; §IV-B: an all-zero count-data pair is gated.
//
// Request  : req_enable / req_ready, req_col, req_side (opaque sideband, e.g.
//            the iact value travelling with a weight-column request; it is
//            returned unchanged on every output beat of that column).
//            req_ready = 1 also means the previous column has been taken by
//            the data stage -> no separate "column done" signal.
// Output   : out_enable / out_ready, one beat per data-SPad word:
//            out_row / out_data / out_gated per lane, out_last on the column's
//            final word, out_col / out_side of the request.
//            An empty column produces no beat at all.
//
// Pipeline (all SPads are 1-cycle synchronous read with hold on re = 0):
//   A  request accepted -> read addr[c] and addr[c+1] on the two addr ports
//   B  addr SPad output = start / end; issue one data-SPad read per cycle
//   O  data SPad output = the output beat (held while out_ready = 0)
//   Back-to-back columns have no bubble; an empty column costs one cycle in B.
//
// Column range (sparse_en = 1): [addr[c], addr[c+1]), last column ends at
// cfg_fill (golden/csc_encode.py: SPad images store start addresses only).
// Dense (sparse_en = 0, Eyeriss v2 §IV-A end): address SPads not read;
// column c = [c * cfg_dense_col_words, (c+1) * cfg_dense_col_words).
//
// RING = 1 (iact, window sliding; golden/pe_load.py IactRing): both SPads are
// rings. req_col is the physical slot, req_rel the segment index k inside the
// window. Sparse: column = [addr[c], addr[(c+1) mod ADDR_DEPTH]) mod
// DATA_DEPTH, the newest slot ends at ring_tail, a slot flagged in ring_full
// holds DATA_DEPTH words. Dense: start = ring_dbase + k * cfg_dense_col_words.
// cfg_n_cols / cfg_fill are unused. DATA_DEPTH must be a power of two.
// Internally the data stage counts the words left (not pointer == end), so a
// range may wrap around the end of the data SPad.
//
// Config (sparse_en, cfg_*, ring_*) must be stable while requests are in flight.
// req_col must be < cfg_n_cols (sparse) / fit the data SPad (dense).
// -----------------------------------------------------------------------------

module csc_decode #(
    parameter LANES      = 1,
    parameter COUNT_W    = 4,
    parameter DATA_W     = 8,
    parameter ADDR_DEPTH = 9,                       // address SPad entries
    parameter ADDR_W     = 4,                       // address SPad word width
    parameter DATA_DEPTH = 16,                      // data SPad words
    parameter ROW_W      = 6,
    parameter SIDE_W     = 12,
    parameter RING       = 0,
    // derived
    parameter PAIR_W     = COUNT_W + DATA_W,
    parameter ADDR_AW    = $clog2(ADDR_DEPTH),
    parameter DATA_AW    = $clog2(DATA_DEPTH),
    parameter PW         = $clog2(DATA_DEPTH + 1),  // word pointer, 0 .. DATA_DEPTH
    parameter CW         = $clog2(ADDR_DEPTH + 1)   // column count, 0 .. ADDR_DEPTH
) (
    input  wire                      clk,
    input  wire                      rst_n,

    // config
    input  wire                      sparse_en,
    input  wire [CW-1:0]             cfg_n_cols,
    input  wire [PW-1:0]             cfg_fill,
    input  wire [PW-1:0]             cfg_dense_col_words,

    // ring state (RING = 1 only; tie to 0 otherwise)
    input  wire [ADDR_AW-1:0]        ring_newest,
    input  wire [DATA_AW-1:0]        ring_tail,
    input  wire [ADDR_DEPTH-1:0]     ring_full,
    input  wire [DATA_AW-1:0]        ring_dbase,

    // column request
    input  wire                      req_enable,
    output wire                      req_ready,
    input  wire [ADDR_AW-1:0]        req_col,
    input  wire [ADDR_AW-1:0]        req_rel,      // RING: segment index in the window
    input  wire [SIDE_W-1:0]         req_side,

    // address SPad (2R1W, read ports only)
    output wire                      addr_re0,
    output wire [ADDR_AW-1:0]        addr_raddr0,
    input  wire [ADDR_W-1:0]         addr_rdata0,
    output wire                      addr_re1,
    output wire [ADDR_AW-1:0]        addr_raddr1,
    input  wire [ADDR_W-1:0]         addr_rdata1,

    // data SPad (read port only)
    output wire                      data_re,
    output wire [DATA_AW-1:0]        data_raddr,
    input  wire [LANES*PAIR_W-1:0]   data_rdata,

    // output beats
    output wire                      out_enable,
    input  wire                      out_ready,
    output wire [ADDR_AW-1:0]        out_col,
    output wire [SIDE_W-1:0]         out_side,
    output wire                      out_last,
    output wire [LANES*ROW_W-1:0]    out_row,
    output wire [LANES*DATA_W-1:0]   out_data,
    output wire [LANES-1:0]          out_gated,

    // nothing accepted and not yet emitted (all three stages empty)
    output wire                      idle
);

    // ------------------------------------------------------------ stage A
    reg                 a_valid;
    reg [ADDR_AW-1:0]   a_col;
    reg [SIDE_W-1:0]    a_side;
    reg                 a_has_next;     // addr[c+1] exists (else end = fill / tail)
    reg                 a_full;         // RING: slot holds DATA_DEPTH words
    reg [PW-1:0]        a_dstart;       // dense start

    wire a_take;                        // stage B takes A this cycle
    wire req_fire = req_enable && req_ready;
    wire req_has_next = RING ? (req_col != ring_newest)
                             : ({1'b0, req_col} + 1'b1) < cfg_n_cols;
    wire [ADDR_AW-1:0] next_col = (RING && req_col == ADDR_DEPTH - 1) ? {ADDR_AW{1'b0}}
                                                                     : req_col + 1'b1;
    wire [PW-1:0] req_dstart = RING ? PW'((ring_dbase + req_rel * cfg_dense_col_words) % DATA_DEPTH)
                                    : req_col * cfg_dense_col_words;

    assign req_ready   = !a_valid || a_take;
    assign addr_re0    = req_fire && sparse_en;
    assign addr_raddr0 = req_col;
    assign addr_re1    = req_fire && sparse_en && req_has_next;
    assign addr_raddr1 = next_col;

    always @(posedge clk) begin
        if (!rst_n)
            a_valid <= 1'b0;
        else if (req_fire)
            a_valid <= 1'b1;
        else if (a_take)
            a_valid <= 1'b0;

        if (req_fire) begin
            a_col      <= req_col;
            a_side     <= req_side;
            a_has_next <= req_has_next;
            a_full     <= RING && ring_full[req_col];
            a_dstart   <= req_dstart;
        end
    end

    // addr SPad outputs hold A's start / end until A is taken
    wire [PW-1:0] a_start = sparse_en ? PW'(addr_rdata0) : a_dstart;
    wire [PW-1:0] a_end   = sparse_en ? (a_has_next ? PW'(addr_rdata1)
                                                    : (RING ? PW'(ring_tail) : cfg_fill))
                                      : a_dstart + cfg_dense_col_words;
    // number of words in the column
    wire [PW-1:0] a_span  = RING ? PW'((a_end - a_start) % DATA_DEPTH) : a_end - a_start;
    wire [PW-1:0] a_len   = !sparse_en ? cfg_dense_col_words
                          : (RING && a_full && a_span == 0) ? PW'(DATA_DEPTH)
                          : a_span;

    // ------------------------------------------------------------ stage B
    reg                 b_active;
    reg [PW-1:0]        b_ptr, b_len;
    reg                 b_first;
    reg [ADDR_AW-1:0]   b_col;
    reg [SIDE_W-1:0]    b_side;

    reg                 o_valid;

    assign a_take = a_valid && !b_active;

    wire [PW-1:0]       cur_ptr   = b_active ? b_ptr   : a_start;
    wire [PW-1:0]       cur_len   = b_active ? b_len   : a_len;    // words left
    wire                cur_first = b_active ? b_first : 1'b1;
    wire [ADDR_AW-1:0]  cur_col   = b_active ? b_col   : a_col;
    wire [SIDE_W-1:0]   cur_side  = b_active ? b_side  : a_side;
    wire                cur_has   = b_active || (a_valid && a_len != 0);
    wire                cur_last  = cur_len == 1;
    wire [PW-1:0]       next_ptr  = (cur_ptr == DATA_DEPTH - 1) ? {PW{1'b0}} : cur_ptr + 1'b1;

    wire issue = cur_has && (!o_valid || out_ready);

    assign data_re    = issue;
    assign data_raddr = cur_ptr[DATA_AW-1:0];

    always @(posedge clk) begin
        if (!rst_n)
            b_active <= 1'b0;
        else
            b_active <= cur_has && !(issue && cur_last);

        if (cur_has) begin
            b_ptr   <= issue ? next_ptr : cur_ptr;
            b_len   <= issue ? cur_len - 1'b1 : cur_len;
            b_first <= issue ? 1'b0 : cur_first;
            b_col   <= cur_col;
            b_side  <= cur_side;
        end
    end

    // ------------------------------------------------------------ stage O
    reg                 o_first, o_last;
    reg [ADDR_AW-1:0]   o_col;
    reg [SIDE_W-1:0]    o_side;
    reg [ROW_W-1:0]     row_last;       // row of the last lane of the previous beat

    wire out_fire = o_valid && out_ready;

    always @(posedge clk) begin
        if (!rst_n)
            o_valid <= 1'b0;
        else if (issue)
            o_valid <= 1'b1;
        else if (out_ready)
            o_valid <= 1'b0;

        if (issue) begin
            o_first <= cur_first;
            o_last  <= cur_last;
            o_col   <= cur_col;
            o_side  <= cur_side;
        end
        if (out_fire)
            row_last <= out_row[(LANES-1)*ROW_W +: ROW_W];
    end

    // row = previous row + count + 1 (column starts at row -1)
    wire [ROW_W-1:0] lane_base [0:LANES];
    assign lane_base[0] = o_first ? {ROW_W{1'b0}} : row_last + 1'b1;

    genvar l;
    generate
        for (l = 0; l < LANES; l = l + 1) begin : g_lane
            wire [COUNT_W-1:0] cnt = data_rdata[l*PAIR_W + DATA_W +: COUNT_W];
            wire [DATA_W-1:0]  dat = data_rdata[l*PAIR_W +: DATA_W];
            wire [ROW_W-1:0]   row = lane_base[l] + cnt;

            assign lane_base[l+1]                = row + 1'b1;
            assign out_row[l*ROW_W +: ROW_W]     = row;
            assign out_data[l*DATA_W +: DATA_W]  = dat;
            assign out_gated[l]                  = (cnt == 0) && (dat == 0);
        end
    endgenerate

    assign out_enable = o_valid;
    assign out_col    = o_col;
    assign out_side   = o_side;
    assign out_last   = o_last;
    assign idle       = !a_valid && !b_active && !o_valid;

endmodule

`default_nettype wire
