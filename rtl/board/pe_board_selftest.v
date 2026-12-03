`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// pe_board_selftest : on-chip version of tb/pe/pe_top_conv1d_tb.v.
//
// Replays the golden vectors (pe_board_rom) through pe_top's ports and compares
// every psum_out transfer. Same two processes per row as the testbench:
//   A  weight packet, then the iact packet of every window
//   B  win_enable, psum_in and psum_out of every window
//
// pass : all rows finished, n_checked == n_check, no error
// fail : a mismatch, a protocol error, or no handshake for WD_LIMIT cycles
// gap_en   : LFSR gaps on the inputs and back-pressure on psum_out
// fault_en : flips bit 0 of the expected psum, to prove that the checker works
// -----------------------------------------------------------------------------

`include "defines.vh"

module pe_board_selftest #(
    parameter WD_LIMIT = 21'd1048576
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        gap_en,
    input  wire        fault_en,
    output wire        busy,
    output reg         pass,
    output reg         fail,
    output reg  [13:0] n_checked,
    output reg  [31:0] cycles
);

    // ------------------------------------------------------------------- ROM
    wire [8:0]  n_rows;
    wire [13:0] n_check;
    wire [39:0] row_data, pin_data;
    wire [25:0] beat_data;
    wire [40:0] pout_data;
    reg  [7:0]  row_ptr;
    reg  [13:0] beat_ptr;
    reg  [12:0] pin_ptr, pout_ptr;
    wire        row_next, beat_fire, pin_fire, pout_fire;

    // Address = next pointer, so *_data always belongs to the current pointer.
    pe_board_rom u_rom (
        .clk(clk),
        .row_addr (!rst_n ? 8'd0  : row_ptr  + row_next),  .row_data (row_data),
        .beat_addr(!rst_n ? 14'd0 : beat_ptr + beat_fire), .beat_data(beat_data),
        .pin_addr (!rst_n ? 13'd0 : pin_ptr  + pin_fire),  .pin_data (pin_data),
        .pout_addr(!rst_n ? 13'd0 : pout_ptr + pout_fire), .pout_data(pout_data),
        .n_rows(n_rows), .n_check(n_check)
    );

    // ------------------------------------------------------------ gap source
    reg [15:0] lfsr;
    always @(posedge clk) begin
        if (!rst_n) lfsr <= 16'hACE1;
        else        lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};
    end
    wire gate_a = !gap_en || (lfsr[1:0] != 2'd0);
    wire gate_i = !gap_en || (lfsr[5:4] != 2'd0);
    wire gate_o = !gap_en || (lfsr[9:8] != 2'd0);

    // ---------------------------------------------------- per-row config
    reg        wght_sparse_en, iact_sparse_en, iact_signed;
    reg  [6:0] rom_w_dcw;              // ROM field kept (golden/pe_board_rom.py); pe_top uses cfg_m0
    reg  [4:0] rom_i_dcw;              // ROM field kept (golden/pe_board_rom.py); pe_top uses cfg_c0u
    reg  [4:0] cfg_c0u, cfg_c0s, cfg_e;
    reg  [3:0] cfg_n_segment;
    reg  [5:0] cfg_m0;
    wire [4:0] n_out = ({1'b0, cfg_m0} + 7'd1) >> 1;

    localparam ST_LOAD = 3'd0, ST_START = 3'd1, ST_RUN = 3'd2, ST_DONE = 3'd3, ST_HALT = 3'd4;
    reg [2:0] st;
    reg       a_active, b_done;
    wire      a_idle = !a_active;
    wire      row_finished = (st == ST_RUN) && a_idle && b_done;
    wire      timed_out;
    wire      any_error;

    assign row_next = row_finished && ({1'b0, row_ptr} + 9'd1 != n_rows);
    assign busy     = (st != ST_DONE) && (st != ST_HALT);

    always @(posedge clk) begin
        if (!rst_n) row_ptr <= 8'd0;
        else if (row_next) row_ptr <= row_ptr + 8'd1;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            st <= ST_LOAD;
            {wght_sparse_en, rom_w_dcw, iact_sparse_en, rom_i_dcw,
             cfg_c0u, cfg_c0s, cfg_n_segment, cfg_m0, iact_signed, cfg_e} <= 40'd0;
        end else case (st)
            ST_LOAD: begin
                {wght_sparse_en, rom_w_dcw, iact_sparse_en, rom_i_dcw,
                 cfg_c0u, cfg_c0s, cfg_n_segment, cfg_m0, iact_signed, cfg_e} <= row_data;
                st <= ST_START;
            end
            ST_START: st <= ST_RUN;
            ST_RUN: begin
                if (timed_out)         st <= ST_HALT;
                else if (row_finished) st <= row_next ? ST_LOAD : ST_DONE;
            end
            default: ;
        endcase
    end
    wire start = (st == ST_START);

    // ------------------------------------------------------------- process A
    wire        a_last   = beat_data[25];
    wire        a_iact   = beat_data[24];
    reg         a_hold;
    wire        a_enable = a_active && (a_hold || gate_a);
    wire        iact_in_ready, wght_in_ready;
    assign beat_fire = a_enable && (a_iact ? iact_in_ready : wght_in_ready);

    always @(posedge clk) begin
        if (!rst_n) begin
            a_active <= 1'b0;
            a_hold   <= 1'b0;
            beat_ptr <= 14'd0;
        end else begin
            a_hold <= a_enable && !beat_fire;
            if (start) a_active <= 1'b1;
            else if (beat_fire && a_last) a_active <= 1'b0;
            if (beat_fire) beat_ptr <= beat_ptr + 14'd1;
        end
    end

    // ------------------------------------------------------------- process B
    localparam B_IDLE = 2'd0, B_WIN = 2'd1, B_XFER = 2'd2;
    reg  [1:0] b_st;
    reg  [4:0] win_left, in_cnt, out_cnt;
    reg        done_seen, i_hold;
    wire       win_ready, win_done, psum_in_ready, psum_out_enable, psum_out_last;
    wire [`SIMD*`PSUM_W-1:0] psum_out_data;

    wire win_enable     = (b_st == B_WIN);
    wire in_pending     = (b_st == B_XFER) && (in_cnt != n_out);
    wire psum_in_enable = in_pending && (i_hold || gate_i);
    wire psum_out_ready = (b_st == B_XFER) ? gate_o : 1'b1;
    assign pin_fire     = psum_in_enable && psum_in_ready;
    assign pout_fire    = psum_out_enable && psum_out_ready;
    wire win_fire       = win_enable && win_ready;
    wire out_expected   = (b_st == B_XFER) && (out_cnt != n_out);
    wire win_finished   = (b_st == B_XFER) && (in_cnt == n_out) && (out_cnt == n_out) &&
                          (done_seen || win_done);

    always @(posedge clk) begin
        if (!rst_n) begin
            b_st <= B_IDLE;
            b_done <= 1'b0;
            win_left <= 5'd0; in_cnt <= 5'd0; out_cnt <= 5'd0;
            done_seen <= 1'b0; i_hold <= 1'b0;
            pin_ptr <= 13'd0; pout_ptr <= 13'd0;
        end else begin
            i_hold <= psum_in_enable && !pin_fire;
            if (pin_fire)  begin pin_ptr  <= pin_ptr  + 13'd1; in_cnt  <= in_cnt  + 5'd1; end
            if (pout_fire) begin pout_ptr <= pout_ptr + 13'd1; out_cnt <= out_cnt + 5'd1; end
            if (win_done) done_seen <= 1'b1;
            if (start) b_done <= 1'b0;
            case (b_st)
                B_IDLE: if (start) begin win_left <= cfg_e; b_st <= B_WIN; end
                B_WIN: if (win_fire) begin
                    in_cnt <= 5'd0; out_cnt <= 5'd0; done_seen <= 1'b0;
                    b_st <= B_XFER;
                end
                B_XFER: if (win_finished) begin
                    win_left <= win_left - 5'd1;
                    if (win_left == 5'd1) begin b_done <= 1'b1; b_st <= B_IDLE; end
                    else b_st <= B_WIN;
                end
                default: b_st <= B_IDLE;
            endcase
        end
    end

    // --------------------------------------------------------------- checker
    wire [40:0] got      = {psum_out_last, psum_out_data};
    wire [40:0] expected = pout_data ^ {40'd0, fault_en};
    wire bad_data = pout_fire && (got != expected);
    wire bad_out  = pout_fire && !out_expected;
    wire bad_done = win_done && ((b_st != B_XFER) || done_seen);
    assign any_error = bad_data || bad_out || bad_done;

    reg [20:0] wd;
    assign timed_out = (wd == WD_LIMIT);
    wire progress = beat_fire || pin_fire || pout_fire || win_fire || win_done || row_finished;

    always @(posedge clk) begin
        if (!rst_n) begin
            pass <= 1'b0; fail <= 1'b0;
            n_checked <= 14'd0; cycles <= 32'd0; wd <= 21'd0;
        end else begin
            if (busy) cycles <= cycles + 32'd1;
            if (pout_fire) n_checked <= n_checked + 14'd1;
            wd <= (progress || !busy) ? 21'd0 : wd + 21'd1;
            if (any_error || timed_out) fail <= 1'b1;
            if (st == ST_DONE) begin
                if (!fail && !any_error && n_checked == n_check) pass <= 1'b1;
                else                                             fail <= 1'b1;
            end
        end
    end

    // ----------------------------------------------------------------- DUT
    pe_top u_pe (
        .clk(clk), .rst_n(rst_n),
        .iact_sparse_en(iact_sparse_en),
        .wght_sparse_en(wght_sparse_en),
        .cfg_c0u(cfg_c0u), .cfg_c0s(cfg_c0s), .cfg_n_segment(cfg_n_segment), .cfg_m0(cfg_m0),
        .cfg_mode(`MODE_INT8), .iact_signed(iact_signed),
        .iact_in_enable(a_enable && a_iact),  .iact_in_ready(iact_in_ready),
        .iact_in_data(beat_data[23:0]),
        .wght_in_enable(a_enable && !a_iact), .wght_in_ready(wght_in_ready),
        .wght_in_data(beat_data[23:0]),
        .win_enable(win_enable), .win_ready(win_ready), .win_done(win_done),
        .psum_in_enable(psum_in_enable), .psum_in_ready(psum_in_ready),
        .psum_in_data(pin_data),
        .psum_out_enable(psum_out_enable), .psum_out_ready(psum_out_ready),
        .psum_out_data(psum_out_data), .psum_out_last(psum_out_last)
    );

endmodule

`default_nettype wire
