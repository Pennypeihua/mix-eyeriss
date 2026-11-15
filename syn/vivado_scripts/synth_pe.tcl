# -----------------------------------------------------------------------------
# synth_pe.tcl : out-of-context synthesis of ONE pe_top (INT8 baseline)
#
# Purpose: measure LUT / FF / LUTRAM / BRAM / DSP per PE, to estimate whether
#          192 PEs (Eyeriss v2 full scale) fit a given FPGA part.
#
# Run from the repo root (Vivado Tcl shell or cmd):
#   vivado -mode batch -log syn/reports/synth_pe.log -journal syn/reports/synth_pe.jou ^
#          -source syn/vivado_scripts/synth_pe.tcl [-tclargs <part> [rebuilt|none]]
#   (-log keeps the synth log next to the reports; without it Vivado writes
#    vivado.log into whatever directory it was started from)
# Default part = xc7z020clg400-1 (PYNQ-Z2).
#
# Reports -> syn/reports/pe_top_<part>_<flatten>/
#   util.rpt       : totals for one PE
#   util_hier.rpt  : per instance (each SPad, pe_load, pe_control, pe_psum, mac_top)
#   timing.rpt     : post-synth estimate only (no place & route)
#
# Note: OOC synth, no I/O buffers. Totals are one PE only; NoC, GLB, AXI
#       are not included.
# -----------------------------------------------------------------------------

set part xc7z020clg400-1
if {$argc >= 1} { set part [lindex $argv 0] }
# 2nd arg: -flatten_hierarchy (rebuilt = Vivado default, none = keep module
# boundaries so util_hier.rpt attributes LUTs to the module that owns them;
# with rebuilt, cross-boundary optimization can move logic between modules)
set flatten rebuilt
if {$argc >= 2} { set flatten [lindex $argv 1] }

set root [file normalize [file join [file dirname [info script]] .. ..]]
set out  [file join $root syn reports pe_top_${part}_${flatten}]
file mkdir $out

read_verilog -sv [concat \
    [glob [file join $root rtl pe *.v]] \
    [file join $root rtl MAC mac_top.v]]
read_xdc -mode out_of_context [file join $root syn constraints pe_ooc.xdc]

synth_design -top pe_top -part $part -mode out_of_context -flatten_hierarchy $flatten \
    -include_dirs [file join $root rtl include]
source [file join $root syn vivado_scripts sim_check.tcl]

report_utilization                -file [file join $out util.rpt]
report_utilization -hierarchical  -file [file join $out util_hier.rpt]
report_timing_summary             -file [file join $out timing.rpt]

# opt_design: synth LUT counts are typically higher than after implementation
# (util.rpt warning). Post-opt reports are closer to the real per-PE cost.
opt_design
report_utilization                -file [file join $out util_opt.rpt]
report_utilization -hierarchical  -file [file join $out util_opt_hier.rpt]

puts "Reports written to $out"
