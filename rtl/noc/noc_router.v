`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// noc_router : circuit-switched mesh router, Eyeriss v2 §III-C / Fig. 11.
// Purely combinational (§III-C: "mainly consists of muxes").
//
//   src i routed to dst j : ROUTE[mode*N_SRC*N_DST + i*N_DST + j]
//   src ready             : AND of the readys of its routed dsts
//   e[i][j]               : src enable && routed && src ready
//   dst enable            : OR of e[*][j]
//   dst data              : AND-OR mux by e[*][j]; 0 when no src is enabled
//
// A transfer needs enable && ready in the same cycle. e[i][j] also carries the
// src ready, so a multicast fires on all its dsts together: a stalled dst
// cannot make the others take a word twice (Fig. 11 leaves this out;
// docs/baseline-deviations.md D2).
// A src with no route in this mode has ready = 0: it is held, not dropped.
// No arbitration: two srcs firing into one dst is illegal, the configuration
// has to prevent it (dst data is then their OR).
//
// Reference: golden/noc_router.py
// -----------------------------------------------------------------------------

module noc_router #(
    parameter N_SRC  = 4,
    parameter N_DST  = 4,
    parameter WIDTH  = 24,
    parameter MODE_W = 2,
    // 每個 Mode 使用 N_SRC*N_DST-bit Routing Mask
    parameter [(1<<MODE_W)*N_SRC*N_DST-1:0] ROUTE = 0
) (
    input  wire [MODE_W-1:0]      mode,

    input  wire [N_SRC-1:0]       src_enable,
    output wire [N_SRC-1:0]       src_ready,
    input  wire [N_SRC*WIDTH-1:0] src_data,

    output wire [N_DST-1:0]       dst_enable,
    input  wire [N_DST-1:0]       dst_ready,
    output wire [N_DST*WIDTH-1:0] dst_data
);
    // | mode 3 16-bit mask | mode 2 16-bit mask | mode 1 16-bit mask | mode 0 16-bit mask |
    wire [N_SRC*N_DST-1:0]        route = ROUTE >> (mode * N_SRC * N_DST);
    // Source i → Destination j, enable[i*N_DST+j]
    wire [N_SRC*N_DST-1:0]        enable;

    genvar i, j;
    generate
        // source
        for (i = 0; i < N_SRC; i = i + 1) begin : g_src
            // r 目前 Source 要把資料送到哪些 Destination
            wire [N_DST-1:0] r = route[i*N_DST +: N_DST];
            // src_ready 至少一條存在 ^ 所有被選中的 Destination 都 Ready
            assign src_ready[i] = |r && &(dst_ready | ~r);
            // src_enable[i] && src_ready[i]
            assign enable[i*N_DST +: N_DST] = (src_enable[i] && src_ready[i]) ? r : {N_DST{1'b0}};
        end
        // Destination
        for (j = 0; j < N_DST; j = j + 1) begin : g_dst
            // 哪些 Source 要送到目前的 Destination
            wire [N_SRC-1:0] sel;
            wire [WIDTH-1:0] masked [0:N_SRC];
            assign masked[0] = {WIDTH{1'b0}};
            for (i = 0; i < N_SRC; i = i + 1) begin : g_mux
                assign sel[i] = enable[i*N_DST + j];
                assign masked[i+1] = masked[i] | (sel[i] ? src_data[i*WIDTH +: WIDTH] : {WIDTH{1'b0}});
            end
            assign dst_enable[j] = |sel;
            assign dst_data[j*WIDTH +: WIDTH] = masked[N_SRC];
        end
    endgenerate

endmodule

`default_nettype wire
