# -----------------------------------------------------------------------------
# synth_glb.tcl : out-of-context synthesis of ONE glb_cluster (12 KB)
#
# Run from the repo root (Vivado Tcl shell or cmd):
#   vivado -mode batch -log syn/reports/synth_glb.log -journal syn/reports/synth_glb.jou ^
#          -source syn/vivado_scripts/synth_glb.tcl [-tclargs <part> [block|distributed]]
# Default part = xc7z020clg400-1 (evaluation part).
#
# Reports -> syn/reports/glb_cluster_<part>_<ram_style>/
#   util.rpt       : totals for one GLB cluster
#   util_hier.rpt  : per instance (each bank)
#   timing.rpt     : post-synth estimate only (no place & route)
#
# Note: OOC synth, no I/O buffers. Nothing but the GLB cluster is included.
# -----------------------------------------------------------------------------

set part xc7z020clg400-1
if {$argc >= 1} { set part [lindex $argv 0] }
set style block
if {$argc >= 2} { set style [lindex $argv 1] }

set root [file normalize [file join [file dirname [info script]] .. ..]]
set out  [file join $root syn reports glb_cluster_${part}_${style}]
file mkdir $out

read_verilog -sv [glob [file join $root rtl glb *.v]]
read_xdc -mode out_of_context [file join $root syn constraints pe_ooc.xdc]

synth_design -top glb_cluster -part $part -mode out_of_context -flatten_hierarchy none \
    -generic RAM_STYLE=\"$style\"

report_utilization                -file [file join $out util.rpt]
report_utilization -hierarchical  -file [file join $out util_hier.rpt]
report_timing_summary             -file [file join $out timing.rpt]

puts "Reports written to $out"
