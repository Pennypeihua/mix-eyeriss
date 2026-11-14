`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// noc_local : router cluster -> PE cluster (Eyeriss v2 §III-C: all-to-all
// inside a cluster). Purely combinational datapath, one small FSM per router.
//
// Every PE listens to one router (cfg_listen, static per layer). Each packet
// from a router is preceded by one routing beat (this project's format,
// golden/noc_local.py, provisional):
//   [N_DST-1:0] destination mask      [23:12] beats that follow
// The routing beat is consumed here, never sent to a PE. The packet beats go to
// every PE in mask & listeners, all in the same cycle, and only when all of
// them are ready (Eyeriss v1 JSSC 2017 §V-B multicast; same rule as D2).
// The packet itself is not parsed.
//
// Simulation only: sim_error rises on a routing beat with count 0, an empty
// mask, or a mask bit on a PE that listens to another router (golden rejects
// all three).
//
// Reference: golden/noc_local.py
// -----------------------------------------------------------------------------

module noc_local #(
    parameter N_SRC = 3,
    parameter N_DST = 12,
    parameter SEL_W = 2,                 // bits of one cfg_listen entry
    parameter WIDTH = 24,
    parameter CNT_W = 12
) (
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire [N_DST*SEL_W-1:0] cfg_listen,

    input  wire [N_SRC-1:0]       src_enable,
    output wire [N_SRC-1:0]       src_ready,
    input  wire [N_SRC*WIDTH-1:0] src_data,

    output wire [N_DST-1:0]       dst_enable,
    input  wire [N_DST-1:0]       dst_ready,
    output wire [N_DST*WIDTH-1:0] dst_data
);

    reg  [N_SRC-1:0]       in_pkt;           // a packet is being forwarded
    reg  [N_DST-1:0]       mask [0:N_SRC-1];
    reg  [CNT_W-1:0]       left [0:N_SRC-1]; // packet beats still to come
    wire [N_DST-1:0]       eff  [0:N_SRC-1]; // mask & listeners
    wire [N_SRC-1:0]       go;               // packet beat leaves this cycle

    genvar s, d;
    generate
        for (s = 0; s < N_SRC; s = s + 1) begin : g_src
            wire [N_DST-1:0] lis;
            for (d = 0; d < N_DST; d = d + 1) begin : g_lis
                assign lis[d] = cfg_listen[d*SEL_W +: SEL_W] == s;
            end
            assign eff[s] = mask[s] & lis;
            wire all_ready = |eff[s] && &(dst_ready | ~eff[s]);
            assign src_ready[s] = !in_pkt[s] || all_ready;
            assign go[s] = in_pkt[s] && src_enable[s] && all_ready;

            wire [WIDTH-1:0] beat  = src_data[s*WIDTH +: WIDTH];
            wire [CNT_W-1:0] count = beat[12 +: CNT_W];
            always @(posedge clk) begin
                if (!rst_n) begin
                    in_pkt[s] <= 1'b0;
                end else if (!in_pkt[s]) begin
                    if (src_enable[s]) begin             // routing beat: latch it
                        mask[s]   <= beat[N_DST-1:0];
                        left[s]   <= count;
                        in_pkt[s] <= count != 0;
                    end
                end else if (go[s]) begin
                    left[s] <= left[s] - 1'b1;
                    if (left[s] == 1) in_pkt[s] <= 1'b0;
                end
            end
        end

        for (d = 0; d < N_DST; d = d + 1) begin : g_dst
            wire [SEL_W-1:0] sel = cfg_listen[d*SEL_W +: SEL_W];
            assign dst_enable[d] = go[sel] && eff[sel][d];
            assign dst_data[d*WIDTH +: WIDTH] = src_data[sel*WIDTH +: WIDTH];
        end
    endgenerate

`ifndef SYNTHESIS
    reg sim_error = 1'b0;
    integer k;
    always @(posedge clk) begin
        if (!rst_n) sim_error <= 1'b0;
        else
            for (k = 0; k < N_SRC; k = k + 1)
                if (!in_pkt[k] && src_enable[k]) begin
                    if (src_data[k*WIDTH + 12 +: CNT_W] == 0 || src_data[k*WIDTH +: N_DST] == 0 ||
                        (src_data[k*WIDTH +: N_DST] & ~g_src_lis(k)) != 0) begin
                        sim_error <= 1'b1;
                        $display("ERROR t=%0t noc_local: bad routing beat %h from router %0d",
                                 $time, src_data[k*WIDTH +: WIDTH], k);
                    end
                end
    end

    function automatic [N_DST-1:0] g_src_lis(input integer src);
        integer j;
        for (j = 0; j < N_DST; j = j + 1) g_src_lis[j] = cfg_listen[j*SEL_W +: SEL_W] == src;
    endfunction
`endif

endmodule

`default_nettype wire
