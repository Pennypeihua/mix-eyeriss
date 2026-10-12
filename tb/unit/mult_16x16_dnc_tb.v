`default_nettype none
`timescale 1ns / 1ps

// -----------------------------------------------------------------------------
// mult_16x16_dnc_tb : checks all 4 taps against golden/mult_16x16_dnc.py
//
// Vector file (one per line, hex): <mode> <a> <b> <expected_p>
// Generate first:  python golden/mult_16x16_dnc.py
// Override path:   vvp build/mult_16x16_dnc_tb +vec=<file>
// -----------------------------------------------------------------------------

module mult_16x16_dnc_tb;

    logic [15:0] a, b;
    logic [1:0]  mode;
    logic [31:0] p;
    logic [31:0] exp_p;

    mult_16x16_dnc dut (
        .a    (a),
        .b    (b),
        .mode (mode),
        .p    (p)
    );

    string       vec_file;
    integer      fd, r, i;
    integer      n_total, n_err;
    integer      n_mode   [4];
    integer      err_mode [4];
    logic [3:0]  mode_in;
    string       name [4];

    initial begin
        name[0] = "INT2"; name[1] = "INT4"; name[2] = "INT8"; name[3] = "W16 ";
        for (i = 0; i < 4; i = i + 1) begin
            n_mode[i]   = 0;
            err_mode[i] = 0;
        end
        n_total = 0;
        n_err   = 0;

        if (!$value$plusargs("vec=%s", vec_file))
            vec_file = "build/mult_16x16_dnc_vectors.hex";
        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FAIL (cannot open %s; run python golden/mult_16x16_dnc.py)", vec_file);
            $finish;
        end

        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h %h %h\n", mode_in, a, b, exp_p);
            if (r == 4) begin
                mode = mode_in[1:0];
                #1;
                n_total        = n_total + 1;
                n_mode[mode]   = n_mode[mode] + 1;
                if (p !== exp_p) begin
                    n_err          = n_err + 1;
                    err_mode[mode] = err_mode[mode] + 1;
                    if (n_err <= 10)
                        $display("  mismatch mode=%s a=%h b=%h got=%h exp=%h",
                                 name[mode], a, b, p, exp_p);
                end
            end
        end
        $fclose(fd);

        for (i = 0; i < 4; i = i + 1)
            $display("  %s : %0d vectors, %0d errors", name[i], n_mode[i], err_mode[i]);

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
