# One simulation of the N x N array with skew and de-skew. Called by the Makefile, which sets N
# and SIM_BUILD.
SIM                 ?= icarus
TOPLEVEL_LANG       ?= verilog
WAVES               ?= 0
N                   ?= 8
VERILOG_SOURCES      = $(addprefix $(abspath ../rtl)/,pe.v delay_line.v input_skew.v \
                         systolic_array.v output_deskew.v systolic_core.v)
COCOTB_TOPLEVEL      = systolic_core
COCOTB_TEST_MODULES ?= test_array
COMPILE_ARGS        += -Psystolic_core.N=$(N)

include $(shell cocotb-config --makefiles)/Makefile.sim

# cocotb deletes the old results file and runs the simulation as two separate steps. Under
# `make -j` they would run side by side, and a second `make -j4` would skip simulations silently.
.NOTPARALLEL:
