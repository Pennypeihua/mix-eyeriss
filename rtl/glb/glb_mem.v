`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// glb_mem : one GLB SRAM bank, one read and one write port on one clock.
// Synchronous read, 1 cycle; rdata holds while re = 0.
// RAM_STYLE = "block" or "distributed": the same RTL, only the attribute differs.
//
// Same-cycle read and write of one address is forbidden (config has to prevent
// it), and nothing may rely on what that read returns: the write mode of the
// inferred BRAM is not settled. In simulation the read returns X.
//
// Reference: golden/glb.py
// -----------------------------------------------------------------------------

module glb_mem #(
    parameter DEPTH     = 512,
    parameter WIDTH     = 24,
    parameter ADDR_W    = 9,
    parameter RAM_STYLE = "block"
) (
    input  wire              clk,
    input  wire              re,
    input  wire [ADDR_W-1:0] raddr,
    output reg  [WIDTH-1:0]  rdata,
    input  wire              we,
    input  wire [ADDR_W-1:0] waddr,
    input  wire [WIDTH-1:0]  wdata
);

    generate
        if (RAM_STYLE == "distributed") begin : g_dist
            (* ram_style = "distributed" *) reg [WIDTH-1:0] mem [0:DEPTH-1];
            always @(posedge clk) begin
                if (we) mem[waddr] <= wdata;
                if (re) rdata <= mem[raddr];
            end
        end else begin : g_block
            (* ram_style = "block" *) reg [WIDTH-1:0] mem [0:DEPTH-1];
            always @(posedge clk) begin
                if (we) mem[waddr] <= wdata;
                if (re) rdata <= mem[raddr];
            end
        end
    endgenerate

`ifndef SYNTHESIS
    // runs after the assignment above in the same time step: last one wins
    always @(posedge clk) begin
        #0;
        if (re && we && raddr == waddr) rdata <= {WIDTH{1'bx}};
        if ((re && raddr >= DEPTH) || (we && waddr >= DEPTH))
            $fatal(1, "glb_mem: address outside the %0d-entry bank", DEPTH);
    end
`endif

endmodule

`default_nettype wire
