`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// noc_mesh_iact : iact router, Eyeriss v2 Table II (4 src/dst, 24b/port),
// §III-C-1, Fig. 10-11.
//
// Ports (this project's numbering, golden/noc_router.py):
//   src 0 GLB bank, dst 0 PE cluster ; 1 N ; 2 S ; 3 H (E or W, §III-C-1)
// Mode: `NOC_UNICAST / `NOC_H_MULTICAST / `NOC_V_MULTICAST / `NOC_BROADCAST
//
//   mode         GLB ->       N ->    S ->    H ->
//   unicast      PE           -       -       -
//   H multicast  PE H         -       -       PE
//   V multicast  PE N S       PE S    PE N    -
//   broadcast    PE N S H     PE S    PE N    PE N S
//
// In broadcast, data arriving vertically is not turned horizontally, otherwise
// the other column would get it twice.
// -----------------------------------------------------------------------------

module noc_mesh_iact (
    input  wire [1:0]  mode,
    input  wire [3:0]  src_enable,
    output wire [3:0]  src_ready,
    input  wire [95:0] src_data,
    output wire [3:0]  dst_enable,
    input  wire [3:0]  dst_ready,
    output wire [95:0] dst_data
);
    // {src3_Horizontal, src2_South, src1_North, src0_GLB}
    // per src: dst {H S N PE}
    localparam [15:0] R_UNICAST = {4'b0000, 4'b0000, 4'b0000, 4'b0001};   // {H, S, N, GLB}
    localparam [15:0] R_H_MCAST = {4'b0001, 4'b0000, 4'b0000, 4'b1001};
    localparam [15:0] R_V_MCAST = {4'b0000, 4'b0011, 4'b0101, 4'b0111};
    localparam [15:0] R_BCAST   = {4'b0111, 4'b0011, 4'b0101, 4'b1111};

    noc_router #(.N_SRC(4), .N_DST(4), .WIDTH(24), .MODE_W(2), .ROUTE({R_BCAST, R_V_MCAST, R_H_MCAST, R_UNICAST})) u_router (
        .mode(mode),
        .src_enable(src_enable), .src_ready(src_ready), .src_data(src_data),
        .dst_enable(dst_enable), .dst_ready(dst_ready), .dst_data(dst_data));

endmodule

`default_nettype wire
