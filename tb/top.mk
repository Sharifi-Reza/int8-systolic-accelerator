# One simulation of accel_top. Called by the Makefile, which sets N, DOUBLE_BUF and SIM_BUILD.
SIM                 ?= icarus
TOPLEVEL_LANG       ?= verilog
WAVES               ?= 0
N                   ?= 8
DOUBLE_BUF          ?= 1
# 2^13 rows per buffer, enough for every test at every N
BUF_AW              ?= 13
export DOUBLE_BUF
VERILOG_SOURCES      = $(addprefix $(abspath ../rtl)/,pe.v delay_line.v input_skew.v \
                         systolic_array.v output_deskew.v systolic_core.v buffer_1r1w.v \
                         controller.v accel_top.v)
COCOTB_TOPLEVEL      = accel_top
COCOTB_TEST_MODULES ?= test_tiling
COMPILE_ARGS        += -Paccel_top.N=$(N) -Paccel_top.DOUBLE_BUF=$(DOUBLE_BUF) \
                       $(foreach b,I_AW W_AW O_AW,-Paccel_top.$(b)=$(BUF_AW))

include $(shell cocotb-config --makefiles)/Makefile.sim

# cocotb deletes the old results file and runs the simulation as two separate steps. Under
# `make -j` they would run side by side, and a second `make -j4` would skip simulations silently.
.NOTPARALLEL:
