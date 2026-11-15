# -----------------------------------------------------------------------------
# sim_check.tcl : sourced right after synth_design by synth_pe.tcl and
# synth_cluster.tcl. Simulation-only code sits in `ifndef SYNTHESIS and its
# names start with sim_; this lists any sim_* cell or net that reached the
# synthesized netlist. Expected: 0 and 0.
# A sim_* register with no load would be removed and not show up here, so also
# search the synthesis log for "sim_" (see the header of the calling script).
# Needs $out from the calling script.
# -----------------------------------------------------------------------------
set sim_cells [get_cells -hierarchical -quiet -filter {NAME =~ *sim_*}]
set sim_nets  [get_nets  -hierarchical -quiet -filter {NAME =~ *sim_*}]
set fh [open [file join $out sim_check.rpt] w]
puts $fh "sim_* cells: [llength $sim_cells]"
puts $fh "sim_* nets:  [llength $sim_nets]"
foreach c $sim_cells { puts $fh "  cell $c" }
foreach n $sim_nets  { puts $fh "  net  $n" }
close $fh
puts "sim_check: [llength $sim_cells] cells, [llength $sim_nets] nets named sim_*"
