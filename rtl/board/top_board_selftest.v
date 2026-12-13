`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// top_board_selftest : on-chip version of tb/top/top_conv_tb.v for eyeriss_top
// 1x1 (controller + one cluster).
//
// Replays the golden vectors (top_board_rom) layer by layer:
//   reset (when the layer asks for it) -> scan the command in, bit 0 first ->
//   one idle cycle -> start pulse -> off-chip side until done
// Off-chip side, as in the TB: the iact and bias ports offer their whole-layer
// stream; the weight ports are a DMA model (B45) that adds one pass's beats per
// rising edge of weight_req; every psum bank's output is compared in order.
// At done every input beat must have been taken and every output must have come.
//
// pass : all layers finished, n_checked == all outputs, no error
// fail : an output differs, an output beyond the layer's count, a count short
//        at done, or no progress for WD_LIMIT cycles
// gap_en   : LFSR gaps on the inputs and back-pressure on the outputs
// fault_en : flips bit 0 of the expected output, to prove that the checker works
// The TB's simulation-only monitors (sim_*) have no hardware here.
// -----------------------------------------------------------------------------

module top_board_selftest #(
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
    output reg  [31:0] cycles,
    output reg  [2:0]  layer
);

    localparam NI = 10, NO = 4, NW = 3, AW = 9, CW = 6, CMD_W = 89;   // 1x1 command: layer 52b (P 9b, B53) + 1 cluster 37b

    // ------------------------------------------------------------------- ROM
    wire [2:0]          n_layers_m1;
    wire                lay_rs;
    wire [CMD_W-1:0]    lay_cmd;
    wire [NI*(AW+1)-1:0] in_end;
    wire [NW*CW-1:0]    ck_end;
    wire [NO*(AW+1)-1:0] out_end;
    wire [NI*AW-1:0]    in_addr;
    wire [NI*40-1:0]    in_data;
    reg  [NW*CW-1:0]    ck_ptr;
    wire [NW*AW-1:0]    ck_size;
    wire [NO*AW-1:0]    out_addr;
    wire [NO*40-1:0]    out_data;

    top_board_rom u_rom (
        .clk(clk), .lay(layer), .n_layers_m1(n_layers_m1), .rs(lay_rs), .cmd(lay_cmd),
        .in_end(in_end), .ck_end(ck_end), .out_end(out_end),
        .in_addr(in_addr), .in_data(in_data), .ck_addr(ck_ptr), .ck_size(ck_size),
        .out_addr(out_addr), .out_data(out_data)
    );

    // ------------------------------------------------------------ gap source
    reg [31:0] lfsr;
    always @(posedge clk) begin
        if (!rst_n) lfsr <= 32'hACE1_2468;
        else        lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
    end
    // about 75 % on each port; ports use different bit pairs
    wire [NI+NO-1:0] gate;
    genvar g;
    generate
        for (g = 0; g < NI + NO; g = g + 1) begin : g_gate
            assign gate[g] = !gap_en || (lfsr[(2*g) % 31 +: 2] != 2'd0);
        end
    endgenerate

    // ------------------------------------------------------------- layer FSM
    localparam S_LOAD = 3'd0, S_RST = 3'd1, S_SCAN = 3'd2, S_GAP = 3'd3,
               S_START = 3'd4, S_RUN = 3'd5, S_CHECK = 3'd6, S_END = 3'd7;
    reg  [2:0]       st;
    reg  [6:0]       cnt;
    reg  [CMD_W-1:0] cmd_sr;
    reg              halted;
    wire             done, weight_req, scan_out;
    wire             run = (st == S_RUN);
    wire             dut_rst_n = rst_n && (st != S_RST);
    wire             scan_en = (st == S_SCAN);
    wire             scan_in = cmd_sr[0];
    wire             start = (st == S_START);

    assign busy = (st != S_END) && !halted;

    // --------------------------------------------------- input streams
    reg  [(AW+1)-1:0] in_ptr [0:NI-1];
    reg  [(AW+1)-1:0] in_lim [0:NI-1];      // weight: beats granted so far
    reg  [NI-1:0]     hold;
    wire [NI-1:0]     in_en, in_rdy, in_fire;
    reg               req_d;
    wire              req_rise = weight_req && !req_d;

    generate
        for (g = 0; g < NI; g = g + 1) begin : g_in
            wire [AW:0] lim = (g >= 3 && g < 6) ? in_lim[g] : in_end[g*(AW+1) +: AW+1];
            assign in_en[g]   = run && !done && in_ptr[g] < lim && (hold[g] || gate[g]);
            assign in_fire[g] = in_en[g] && in_rdy[g];
            assign in_addr[g*AW +: AW] = !rst_n ? {AW{1'b0}} : in_ptr[g][AW-1:0] + in_fire[g];
        end
    endgenerate

    integer k;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (k = 0; k < NI; k = k + 1) begin in_ptr[k] <= 0; in_lim[k] <= 0; end
            hold   <= 0;
            ck_ptr <= 0;
            req_d  <= 1'b0;
        end else begin
            hold <= in_en & ~in_fire;
            for (k = 0; k < NI; k = k + 1)
                if (in_fire[k]) in_ptr[k] <= in_ptr[k] + 1'b1;
            req_d <= run ? weight_req : 1'b0;
            if (st == S_LOAD)
                for (k = 3; k < 6; k = k + 1) in_lim[k] <= in_ptr[k];
            else if (run && req_rise)                   // DMA: one more pass
                for (k = 0; k < NW; k = k + 1)
                    if (ck_ptr[k*CW +: CW] < ck_end[k*CW +: CW]) begin
                        in_lim[k+3] <= in_lim[k+3] + ck_size[k*AW +: AW];
                        ck_ptr[k*CW +: CW] <= ck_ptr[k*CW +: CW] + 1'b1;
                    end
        end
    end

    // --------------------------------------------------- output streams
    reg  [(AW+1)-1:0] out_ptr [0:NO-1];
    wire [NO-1:0]     o_en, o_rdy, o_fire, o_bad, o_extra;
    wire [NO*40-1:0]  o_data;

    generate
        for (g = 0; g < NO; g = g + 1) begin : g_out
            assign o_rdy[g]  = gate[NI + g];
            assign o_fire[g] = o_en[g] && o_rdy[g];
            assign out_addr[g*AW +: AW] = !rst_n ? {AW{1'b0}} : out_ptr[g][AW-1:0] + o_fire[g];
            assign o_extra[g] = o_fire[g] && out_ptr[g] >= out_end[g*(AW+1) +: AW+1];
            assign o_bad[g]   = o_fire[g] &&
                                o_data[g*40 +: 40] != (out_data[g*40 +: 40] ^ {39'd0, fault_en});
        end
    endgenerate

    always @(posedge clk) begin
        if (!rst_n)
            for (k = 0; k < NO; k = k + 1) out_ptr[k] <= 0;
        else
            for (k = 0; k < NO; k = k + 1)
                if (o_fire[k]) out_ptr[k] <= out_ptr[k] + 1'b1;
    end

    // -------------------------------------------------- counts at done
    reg counts_ok;
    always @(*) begin
        counts_ok = 1'b1;
        for (k = 0; k < NI; k = k + 1)
            if (in_ptr[k] != in_end[k*(AW+1) +: AW+1]) counts_ok = 1'b0;
        for (k = 0; k < NO; k = k + 1)
            if (out_ptr[k] != out_end[k*(AW+1) +: AW+1]) counts_ok = 1'b0;
    end

    // ---------------------------------------------------------- watchdog
    reg  [20:0] wd;
    wire        timed_out = (wd == WD_LIMIT);
    wire        progress  = |in_fire || |o_fire || req_rise || done || !run;
    wire        any_error = |o_bad || |o_extra || timed_out ||
                            (st == S_CHECK && !counts_ok);

    always @(posedge clk) begin
        if (!rst_n) begin
            st <= S_LOAD; cnt <= 0; cmd_sr <= 0; layer <= 0; halted <= 1'b0;
            pass <= 1'b0; fail <= 1'b0; n_checked <= 0; cycles <= 0; wd <= 0;
        end else begin
            if (busy) cycles <= cycles + 1'b1;
            n_checked <= n_checked + o_fire[0] + o_fire[1] + o_fire[2] + o_fire[3];
            wd <= progress ? 21'd0 : wd + 1'b1;
            if (any_error) begin fail <= 1'b1; halted <= 1'b1; end
            if (!halted && !any_error) case (st)
                S_LOAD:  begin
                             cmd_sr <= lay_cmd;
                             cnt    <= 0;
                             st     <= lay_rs ? S_RST : S_SCAN;
                         end
                S_RST:   begin
                             cnt <= cnt + 1'b1;
                             if (cnt == 7'd3) begin cnt <= 0; st <= S_SCAN; end
                         end
                S_SCAN:  begin
                             cmd_sr <= cmd_sr >> 1;
                             cnt    <= cnt + 1'b1;
                             if (cnt == CMD_W - 1) st <= S_GAP;
                         end
                S_GAP:   st <= S_START;
                S_START: st <= S_RUN;
                S_RUN:   if (done) st <= S_CHECK;
                S_CHECK: if (layer == n_layers_m1) begin
                             st <= S_END;
                             pass <= !fail;
                         end else begin
                             layer <= layer + 1'b1;
                             st    <= S_LOAD;
                         end
                default: ;
            endcase
        end
    end

    // ----------------------------------------------------------------- DUT
    eyeriss_top #(.ROWS(1), .COLS(1)) u_top (
        .clk(clk), .rst_n(dut_rst_n),
        .scan_en(scan_en), .scan_in(scan_in), .scan_out(scan_out),
        .start(start), .done(done), .weight_req(weight_req),
        .oc_iact_enable(in_en[2:0]),   .oc_iact_ready(in_rdy[2:0]),
        .oc_iact_data({in_data[2*40 +: 24], in_data[1*40 +: 24], in_data[0 +: 24]}),
        .oc_weight_enable(in_en[5:3]), .oc_weight_ready(in_rdy[5:3]),
        .oc_weight_data({in_data[5*40 +: 24], in_data[4*40 +: 24], in_data[3*40 +: 24]}),
        .oc_bias_enable(in_en[9:6]),   .oc_bias_ready(in_rdy[9:6]),
        .oc_bias_data(in_data[6*40 +: 160]),
        .oc_psum_enable(o_en), .oc_psum_ready(o_rdy), .oc_psum_data(o_data)
    );

endmodule

`default_nettype wire
