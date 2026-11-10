# Out-of-context clock for single-PE synthesis.
# 5.000 ns = 200 MHz, the Eyeriss v2 clock (JETCAS 2019, Table IV).
# This is the paper's ASIC target, used only as a reference constraint.
create_clock -period 5.000 -name clk [get_ports clk]
