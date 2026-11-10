# -----------------------------------------------------------------------------
# synth_mac.tcl : out-of-context synthesis of mac_top ALONE (diagnostic)
#
# Why: in the pe_top run (2026-10-27) mac_top took 819 LUTs / 0 DSP, and the
#      synth log's RTL Component Statistics listed no Multipliers at all.
#      Synthesizing mac_top by itself removes cross-boundary effects from
#      pe_psum, so we can see whether Vivado recognizes `xs * ws` as a
#      multiplier and where it maps it.
#
# Run from the repo root:
#   vivado -mode batch -log syn/reports/synth_mac.log -journal syn/reports/synth_mac.jou ^
#          -source syn/vivado_scripts/synth_mac.tcl [-tclargs <part>]
#
# Reports -> syn/reports/mac_top_<part>/  (util.rpt, util_hier.rpt)
# -----------------------------------------------------------------------------

set part xc7z020clg400-1
if {$argc >= 1} { set part [lindex $argv 0] }

set root [file normalize [file join [file dirname [info script]] .. ..]]
set out  [file join $root syn reports mac_top_$part]
file mkdir $out

read_verilog -sv [file join $root rtl MAC mac_top.v]
read_xdc -mode out_of_context [file join $root syn constraints pe_ooc.xdc]

synth_design -top mac_top -part $part -mode out_of_context \
    -include_dirs [file join $root rtl include]

report_utilization                -file [file join $out util.rpt]
report_utilization -hierarchical  -file [file join $out util_hier.rpt]

puts "Reports written to $out"
