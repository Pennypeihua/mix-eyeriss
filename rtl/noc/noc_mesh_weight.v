`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// noc_mesh_weight : weight router, Eyeriss v2 Table II (2 src/dst, 24b/port),
// §III-C-2, Fig. 12. No vertical links in the weight mesh.
//
// Ports (this project's numbering, golden/noc_router.py):
//   src 0 GLB cluster (off-chip weights), dst 0 one PE row ; 1 H (E or W)
// Mode (1b): 0 unicast, 1 H multicast
//
//   mode         GLB ->   H ->
//   unicast      PE       -
//   H multicast  PE H     PE
// "Weight broadcast" (Fig. 9b) = every row of clusters doing H multicast.
// -----------------------------------------------------------------------------

module noc_mesh_weight (
    input  wire        mode,
    input  wire [1:0]  src_enable,
    output wire [1:0]  src_ready,
    input  wire [47:0] src_data,
    output wire [1:0]  dst_enable,
    input  wire [1:0]  dst_ready,
    output wire [47:0] dst_data
);

    // per src: dst mask {H, PE}
    localparam [3:0] R_UNICAST = {2'b00, 2'b01};                          // {H, GLB}
    localparam [3:0] R_H_MCAST = {2'b01, 2'b11};

    noc_router #(.N_SRC(2), .N_DST(2), .WIDTH(24), .MODE_W(1),
                 .ROUTE({R_H_MCAST, R_UNICAST})) u_router (
        .mode(mode),
        .src_enable(src_enable), .src_ready(src_ready), .src_data(src_data),
        .dst_enable(dst_enable), .dst_ready(dst_ready), .dst_data(dst_data));

endmodule

`default_nettype wire
