# Slowest path of build/array_<N>/netlist.v. Called by run_timing.sh, which sets N.
#
# The clock is ideal and wires have no delay, because there is no layout. Inputs arrive at the
# clock edge, as if they came straight from registers.
set period 2.0
read_liberty build/cells.lib
read_verilog build/array_$::env(N)/netlist.v
link_design systolic_core
create_clock -name clk -period $period [get_ports clk]
set_input_delay 0 -clock clk [all_inputs -no_clocks]
set_input_transition 0.02 [all_inputs -no_clocks]
set_output_delay 0 -clock clk [all_outputs]

report_checks -path_delay max -fields {slew cap fanout} -digits 3
puts "Cells driven too weakly (no pins listed = none):"
report_check_types -max_slew -max_capacitance -violators
set slowest [expr {$period - [worst_slack -max]}]
puts [format "RESULT %d %.3f" $::env(N) $slowest]
