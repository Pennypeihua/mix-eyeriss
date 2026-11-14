# -----------------------------------------------------------------------------
# synth_router_chain.tcl : U6 bench, N iact routers in one line (syn/bench/
# router_chain.v), register to register, out-of-context synthesis.
#
# Run from the repo root in PowerShell or cmd (not Git Bash):
#   vivado -mode batch -log syn/reports/synth_router_chain.log -journal syn/reports/synth_router_chain.jou ^
#          -source syn/vivado_scripts/synth_router_chain.tcl [-tclargs <part> <N>]
# Default: xc7z020clg400-1 (evaluation part), N = 16 (the 8×2 mesh).
#
# Reports -> syn/reports/router_chain_<part>_<N>/
#   util.rpt, timing.rpt (summary), path.rpt (worst path, logic levels)
# Timing is post-synthesis only (no place & route).
# -----------------------------------------------------------------------------

set part xc7z020clg400-1
if {$argc >= 1} { set part [lindex $argv 0] }
set n 16
if {$argc >= 2} { set n [lindex $argv 1] }

set root [file normalize [file join [file dirname [info script]] .. ..]]
set out  [file join $root syn reports router_chain_${part}_${n}]
file mkdir $out

read_verilog -sv [list [file join $root rtl noc noc_router.v] [file join $root rtl noc noc_mesh_iact.v] \
                       [file join $root syn bench router_chain.v]]
read_xdc -mode out_of_context [file join $root syn constraints pe_ooc.xdc]

synth_design -top router_chain -part $part -mode out_of_context -generic N=$n

report_utilization    -file [file join $out util.rpt]
report_timing_summary -file [file join $out timing.rpt]
report_timing -max_paths 3 -nworst 1 -file [file join $out path.rpt]

puts "Reports written to $out"
