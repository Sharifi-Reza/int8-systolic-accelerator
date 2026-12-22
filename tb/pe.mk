# One simulation of the PE. Called by the Makefile, which sets PSW and SIM_BUILD.
SIM                 ?= icarus
TOPLEVEL_LANG       ?= verilog
WAVES               ?= 0
VERILOG_SOURCES      = $(abspath ../rtl/pe.v)
COCOTB_TOPLEVEL      = pe
COCOTB_TEST_MODULES  = test_pe
DW                  ?= 8
PSW                 ?= 19
COMPILE_ARGS        += -Ppe.DW=$(DW) -Ppe.PSW=$(PSW)

include $(shell cocotb-config --makefiles)/Makefile.sim

# cocotb deletes the old results file and runs the simulation as two separate steps. Under
# `make -j` they would run side by side, and a second `make -j4` would skip simulations silently.
.NOTPARALLEL:
