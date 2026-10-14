`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// mac_top_tb : checks the mac_top interface (stage 6 product register, stage 7
// add) against golden/mac_top.py. MODE_INT8 only (the implemented mode).
//
// Pipelined like the PE: in cycle i the stage-6 inputs of vector i and the
// stage-7 inputs of vector i-1 are applied together; acc_out of vector i-1 is
// checked in that cycle. An add-only vector ('A') does not load the product
// register (mul_en = 0).
//
// Vector file format: see golden/mac_top.py. Generate: python golden/mac_top.py
// -----------------------------------------------------------------------------

`include "defines.vh"

module mac_top_tb;

    localparam PW = `PSUM_W;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic [1:0]       mode;
    logic             iact_signed;
    logic             mul_en, add_sel;
    logic [15:0]      a, b;
    logic [2*PW-1:0]  acc_in, addend, acc_out;

    mac_top dut (.*);

    string  vec_file;
    integer fd, r, n_total, n_err, n_mac, n_add;
    logic [7:0]  tag;
    logic [31:0] f0, f1, f2, f3, f4, f5, f6;

    // vector i-1, waiting for its stage-7 check
    logic          p_valid, p_is_add;
    logic [PW-1:0] p_acc0, p_acc1, p_add0, p_add1, p_exp0, p_exp1;

    task automatic step(input logic have, input logic is_add, input logic sgn,
                        input logic [15:0] va, input logic [15:0] vb);
        @(posedge clk); #1;
        // stage 6 of vector i
        mul_en      = have && !is_add;
        iact_signed = sgn;
        a = va; b = vb;
        // stage 7 of vector i-1
        add_sel = p_is_add;
        acc_in  = {p_acc1, p_acc0};
        addend  = {p_add1, p_add0};
        #1;
        if (p_valid) begin
            n_total = n_total + 1;
            if (acc_out !== {p_exp1, p_exp0}) begin
                n_err = n_err + 1;
                if (n_err <= 10)
                    $display("  vector %0d (%s): got %h %h exp %h %h", n_total, p_is_add ? "add" : "mac",
                             acc_out[PW +: PW], acc_out[0 +: PW], p_exp1, p_exp0);
            end
        end
    endtask

    initial begin
        n_total = 0; n_err = 0; n_mac = 0; n_add = 0;
        mode = `MODE_INT8; iact_signed = 1; mul_en = 0; add_sel = 0;
        a = 0; b = 0; acc_in = 0; addend = 0;
        p_valid = 0; p_is_add = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = "build/mac_top_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/mac_top.py)", vec_file);
            $finish;
        end

        while (!$feof(fd)) begin
            r = $fscanf(fd, " %c", tag);
            if (r != 1) tag = "-";
            if (tag == "M") begin
                r = $fscanf(fd, " %h %h %h %h %h %h %h", f0, f1, f2, f3, f4, f5, f6);
                step(1'b1, 1'b0, f0[0], f1[15:0], f2[15:0]);
                p_valid = 1; p_is_add = 0;
                p_acc0 = f3[PW-1:0]; p_acc1 = f4[PW-1:0]; p_exp0 = f5[PW-1:0]; p_exp1 = f6[PW-1:0];
                n_mac = n_mac + 1;
            end else if (tag == "A") begin
                r = $fscanf(fd, " %h %h %h %h %h %h", f0, f1, f2, f3, f4, f5);
                step(1'b1, 1'b1, 1'b0, 16'h0, 16'h0);
                p_valid = 1; p_is_add = 1;
                p_acc0 = f0[PW-1:0]; p_acc1 = f1[PW-1:0]; p_add0 = f2[PW-1:0]; p_add1 = f3[PW-1:0];
                p_exp0 = f4[PW-1:0]; p_exp1 = f5[PW-1:0];
                n_add = n_add + 1;
            end
        end
        step(1'b0, 1'b0, 1'b0, 16'h0, 16'h0);       // flush the last vector
        $fclose(fd);

        $display("  mac_top INT8: %0d mac + %0d add vectors", n_mac, n_add);
        if (n_total == 0)
            $display("FAIL (no vectors read)");
        else if (n_err == 0)
            $display("PASS (%0d/%0d)", n_total, n_total);
        else
            $display("FAIL (%0d errors)", n_err);
        $finish;
    end

endmodule

`default_nettype wire
