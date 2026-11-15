# -----------------------------------------------------------------------------
# synth_cluster.tcl : one cluster_top (12 PEs + GLB cluster + 10 routers +
# local networks), out-of-context synthesis, to see whether one cluster fits.
#
# Run from the repo root in PowerShell or cmd (not Git Bash):
#   vivado -mode batch -log syn/reports/synth_cluster.log -journal syn/reports/synth_cluster.jou ^
#          -source syn/vivado_scripts/synth_cluster.tcl [-tclargs <part> <flatten>]
# Default part = xc7z020clg400-1 (evaluation part), flatten = rebuilt.
# Parameters as in eyeriss_top: RAM_STYLE = block, LEN_HDR = 1, WGT_REQ = 1.
#
# Reports -> syn/reports/cluster_top_<part>_<flatten>/
#   util.rpt, util_hier.rpt, timing.rpt  post-synthesis
#   util_opt.rpt, util_opt_hier.rpt      after opt_design
#   sim_check.rpt                        sim_* cells / nets in the netlist (expect 0)
#
# OOC: no I/O buffers, the off-chip and mesh ports are not counted as pins.
# Not included: controller, data source for the board (ROM or AXI).
# Timing is post-synthesis only; the 5 ns clock (pe_ooc.xdc) is the paper's
# ASIC clock, used only as a reference.
# -----------------------------------------------------------------------------

set part xc7z020clg400-1
if {$argc >= 1} { set part [lindex $argv 0] }
set flatten rebuilt
if {$argc >= 2} { set flatten [lindex $argv 1] }

set root [file normalize [file join [file dirname [info script]] .. ..]]
set out  [file join $root syn reports cluster_top_${part}_${flatten}]
file mkdir $out

read_verilog -sv [concat \
    [glob [file join $root rtl cluster *.v]] \
    [glob [file join $root rtl glb *.v]] \
    [glob [file join $root rtl noc *.v]] \
    [glob [file join $root rtl pe *.v]] \
    [file join $root rtl MAC mac_top.v]]
read_xdc -mode out_of_context [file join $root syn constraints pe_ooc.xdc]

synth_design -top cluster_top -part $part -mode out_of_context -flatten_hierarchy $flatten \
    -include_dirs [file join $root rtl include] \
    -generic RAM_STYLE=\"block\" -generic LEN_HDR=1 -generic WGT_REQ=1
source [file join $root syn vivado_scripts sim_check.tcl]

report_utilization                -file [file join $out util.rpt]
report_utilization -hierarchical  -file [file join $out util_hier.rpt]
report_timing_summary             -file [file join $out timing.rpt]

opt_design
report_utilization                -file [file join $out util_opt.rpt]
report_utilization -hierarchical  -file [file join $out util_opt_hier.rpt]

puts "Reports written to $out"
