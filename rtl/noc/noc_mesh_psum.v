`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// noc_mesh_psum : psum router, Eyeriss v2 Table II (3 src/dst, 40b/port = two
// 20b psums), §III-C-3, Fig. 13. No horizontal links in the psum mesh.
//
// Ports (this project's numbering, golden/noc_router.py):
//   port 0 GLB psum bank
//   port 1 PE column : src = top PE of the column, dst = bottom PE
//   port 2 vertical  : src = from the cluster to the north, dst = to the south
// Mode (2b, not the 4 mesh modes) = {out_sel, in_sel}:
//   in_sel  0 bottom PE from GLB, 1 bottom PE from north
//   out_sel 0 top PE to GLB,      1 top PE to south
// The two directions never share a dst, so both can run at once.
// -----------------------------------------------------------------------------

module noc_mesh_psum (
    input  wire [1:0]   mode,
    input  wire [2:0]   src_enable,
    output wire [2:0]   src_ready,
    input  wire [119:0] src_data,
    output wire [2:0]   dst_enable,
    input  wire [2:0]   dst_ready,
    output wire [119:0] dst_data
);

    // per src: dst mask {S, PE, GLB}
    localparam [8:0] R_00 = {3'b000, 3'b001, 3'b010};                     // {N, top PE, GLB}
    localparam [8:0] R_01 = {3'b010, 3'b001, 3'b000};
    localparam [8:0] R_10 = {3'b000, 3'b100, 3'b010};
    localparam [8:0] R_11 = {3'b010, 3'b100, 3'b000};

    noc_router #(.N_SRC(3), .N_DST(3), .WIDTH(40), .MODE_W(2),
                 .ROUTE({R_11, R_10, R_01, R_00})) u_router (
        .mode(mode),
        .src_enable(src_enable), .src_ready(src_ready), .src_data(src_data),
        .dst_enable(dst_enable), .dst_ready(dst_ready), .dst_data(dst_data));

endmodule

`default_nettype wire
