# make            run the cocotb test in Icarus and dump sim_build/counter.fst
# make synth      map the counter to Nangate45 with Yosys (needs LIB=<path to .lib>)
SIM                 ?= icarus
TOPLEVEL_LANG       ?= verilog
WAVES               ?= 1
VERILOG_SOURCES      = $(CURDIR)/counter.v
COCOTB_TOPLEVEL      = counter
COCOTB_TEST_MODULES  = test_counter

LIB   ?= NangateOpenCellLibrary_typical.lib
YOSYS ?= yowasp-yosys

include $(shell cocotb-config --makefiles)/Makefile.sim

.PHONY: synth
synth:
	$(YOSYS) -p "read_verilog counter.v; synth -top counter -flatten; \
	  dfflibmap -liberty $(LIB); abc -liberty $(LIB); \
	  stat -liberty $(LIB); write_verilog -noattr counter_netlist.v"
