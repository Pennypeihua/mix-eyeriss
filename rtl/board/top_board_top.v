`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// top_board_top : PYNQ-Z2 top level for the eyeriss_top 1x1 self-test (PL only).
// Same ports, clocking and LEDs as pe_board_top.v, so the same pin file
// (syn/constraints/pe_board_pynqz2.xdc) applies.
//
//   sysclk 125 MHz (H16) -> MMCM -> clk_pe 50 MHz
//   btn    BTN0 = restart the self-test (clk_pe keeps running for the ILA)
//   sw[0]  1 = gaps and back-pressure on the off-chip ports
//   sw[1]  1 = fault injection, the self-test must end in FAIL
//   led[0] heartbeat (about 1.5 Hz, clk_pe is running)
//   led[1] MMCM locked
//   led[2] PASS
//   led[3] FAIL
//
// mark_debug also keeps lock_ok, btn_sync and rst_n for the ILA: the PE board
// test once restarted without BTN0 (CLAUDE.md, open item); these show which.
// 50 MHz is a bring-up clock, not a target frequency.
// -----------------------------------------------------------------------------

module top_board_top (
    input  wire       sysclk,
    input  wire       btn,
    input  wire [1:0] sw,
    output wire [3:0] led
);

    // -------------------------------------------------------------- clocking
    wire clk_fb, clk_mmcm, clk_pe, locked;

    MMCME2_BASE #(
        .CLKIN1_PERIOD(8.000),      // 125 MHz
        .DIVCLK_DIVIDE(1),
        .CLKFBOUT_MULT_F(8.000),    // VCO = 1000 MHz
        .CLKOUT0_DIVIDE_F(20.000)   // 50 MHz
    ) u_mmcm (
        .CLKIN1(sysclk), .CLKFBIN(clk_fb), .CLKFBOUT(clk_fb),
        .CLKOUT0(clk_mmcm), .LOCKED(locked), .PWRDWN(1'b0), .RST(1'b0),
        .CLKFBOUTB(), .CLKOUT0B(), .CLKOUT1(), .CLKOUT1B(), .CLKOUT2(), .CLKOUT2B(),
        .CLKOUT3(), .CLKOUT3B(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6()
    );
    BUFG u_bufg (.I(clk_mmcm), .O(clk_pe));

    // ---------------------------------------------- synchronizers and reset
    (* ASYNC_REG = "TRUE" *) reg [1:0] btn_s = 2'b00, sw0_s = 2'b00, sw1_s = 2'b00, lock_s = 2'b00;
    reg [15:0] rst_sr = 16'd0;

    always @(posedge clk_pe) begin
        btn_s  <= {btn_s[0],  btn};
        sw0_s  <= {sw0_s[0],  sw[0]};
        sw1_s  <= {sw1_s[0],  sw[1]};
        lock_s <= {lock_s[0], locked};
        if (btn_s[1] || !lock_s[1]) rst_sr <= 16'd0;
        else                        rst_sr <= {rst_sr[14:0], 1'b1};
    end

    // mark_debug: keeps these nets for the ILA (otherwise unused and removed).
    (* mark_debug = "true" *) wire        rst_n    = rst_sr[15];
    (* mark_debug = "true" *) wire        btn_sync = btn_s[1];
    (* mark_debug = "true" *) wire        lock_ok  = lock_s[1];

    // ------------------------------------------------------------- self-test
    (* mark_debug = "true" *) wire        busy, pass, fail;
    (* mark_debug = "true" *) wire [13:0] n_checked;
    (* mark_debug = "true" *) wire [31:0] cycles;
    (* mark_debug = "true" *) wire [2:0]  layer;

    top_board_selftest u_selftest (
        .clk(clk_pe), .rst_n(rst_n),
        .gap_en(sw0_s[1]), .fault_en(sw1_s[1]),
        .busy(busy), .pass(pass), .fail(fail),
        .n_checked(n_checked), .cycles(cycles), .layer(layer)
    );

    // ------------------------------------------------------------------ LEDs
    reg [24:0] beat = 25'd0;
    always @(posedge clk_pe) beat <= beat + 25'd1;

    assign led = {fail, pass, locked, beat[24]};

endmodule

`default_nettype wire
