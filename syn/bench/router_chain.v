`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// router_chain : synthesis bench for U6, not part of the design.
// N iact routers (noc_mesh_iact) in one line, router i's S <-> router i+1's N,
// the way a column of the mesh links them, so the ready / enable path of a
// broadcast from router 0 runs through all N routers (8×2 mesh: 16 routers).
// Every input comes from a register and every output goes into one, so the
// timing report gives the register-to-register path through the routers.
// Modes are registers too (static config in the real design): synthesis keeps
// the mode muxes; the longest path is the broadcast one.
// -----------------------------------------------------------------------------

module router_chain #(
    parameter N = 16
) (
    input  wire          clk,
    input  wire [2*N-1:0] mode_in,
    input  wire          src_en_in,
    input  wire [23:0]   src_data_in,
    input  wire [N-1:0]  pe_ready_in,      // dst 0 (PE side) of every router
    output reg           src_ready_q,      // GLB src of router 0
    output reg  [N-1:0]  pe_enable_q,
    output reg  [23:0]   last_data_q
);

    reg [2*N-1:0] mode_q;
    reg           src_en_q;
    reg [23:0]    src_data_q;
    reg [N-1:0]   pe_ready_q;
    always @(posedge clk) begin
        mode_q     <= mode_in;
        src_en_q   <= src_en_in;
        src_data_q <= src_data_in;
        pe_ready_q <= pe_ready_in;
    end

    // link wires: down[i] = router i S out -> router i+1 N in; up[i] the other way
    wire [N:0]    dn_en, dn_rdy, up_en, up_rdy;
    wire [24*(N+1)-1:0] dn_d, up_d;
    wire [N-1:0]  pe_en;
    wire [24*N-1:0] pe_d;
    wire [N-1:0]  glb_rdy;

    assign up_en[N] = 1'b0;   assign up_d[24*N +: 24] = 24'd0;    // below the last router
    assign dn_rdy[N] = 1'b1;                                     // U5: off the mesh
    assign dn_en[0] = 1'b0;   assign dn_d[0 +: 24] = 24'd0;       // above router 0
    assign up_rdy[0] = 1'b1;

    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : g_rt
            wire [3:0]  s_en, s_rdy, d_en, d_rdy;
            wire [95:0] s_d, d_d;
            // src: 0 GLB, 1 N (from above), 2 S (from below), 3 H (none)
            assign s_en = {1'b0, up_en[i+1], dn_en[i], i == 0 ? src_en_q : 1'b0};
            assign s_d  = {24'd0, up_d[24*(i+1) +: 24], dn_d[24*i +: 24], i == 0 ? src_data_q : 24'd0};
            assign glb_rdy[i] = s_rdy[0];
            assign dn_rdy[i]  = s_rdy[1];       // router i takes from above
            assign up_rdy[i+1] = s_rdy[2];      // router i takes from below
            // dst: 0 PE, 1 N (to above), 2 S (to below), 3 H (off the mesh)
            assign d_rdy = {1'b1, dn_rdy[i+1], up_rdy[i], pe_ready_q[i]};
            assign pe_en[i] = d_en[0];
            assign pe_d[24*i +: 24] = d_d[0 +: 24];
            assign up_en[i] = d_en[1];
            assign up_d[24*i +: 24] = d_d[24 +: 24];
            assign dn_en[i+1] = d_en[2];
            assign dn_d[24*(i+1) +: 24] = d_d[48 +: 24];
            noc_mesh_iact u_rt (.mode(mode_q[2*i +: 2]), .src_enable(s_en), .src_ready(s_rdy), .src_data(s_d),
                                .dst_enable(d_en), .dst_ready(d_rdy), .dst_data(d_d));
        end
    endgenerate

    always @(posedge clk) begin
        src_ready_q <= glb_rdy[0];
        pe_enable_q <= pe_en;
        last_data_q <= pe_d[24*(N-1) +: 24];
    end

endmodule

`default_nettype wire
