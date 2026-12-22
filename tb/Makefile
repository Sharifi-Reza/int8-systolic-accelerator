# make            all tests and the lint (-j4 runs the sizes in parallel)
# make pe         PE tests, once per partial-sum width. N = 3 has the same width as N = 4, so it
#                 is not listed.
# make pe-8       PE tests with the partial-sum width of N = 8 only
# make array      array tests, once per array size
# make array-3    array tests for N = 3 only
# make top        accelerator tests, once per array size, with and without double buffering
# make top-3      accelerator tests for N = 3 with double buffering
# make top1-3     the same without double buffering (one weight buffer)
# make show       prints the 3 x 3 Verilog array cycle by cycle and writes
#                 sim_build/show/systolic_core.fst (view: gtkwave sim_build/show/systolic_core.fst show.gtkw)
# make show-top   prints one small layer on the whole accelerator cycle by cycle and writes
#                 sim_build/show_top/accel_top.fst (view: gtkwave sim_build/show_top/accel_top.fst show_top.gtkw)
# make mnist      1,000 MNIST test images on the 8 x 8 accelerator, split over 5 simulations, then
#                 accuracy and cycles. MNIST_N=4 changes the array size
# make show-mnist prints four test images with the scores from the hardware. DIGIT=<n> picks others
# make sweep-8_100_1  one configuration of the evaluation: N = 8, M = 100, double buffering on.
#                 eval/sweep.py runs all of them
# make lint       Verilog-2005 check (the simulator itself compiles as SystemVerilog)
# Options: SEED=<n>, WAVES=1 (writes an .fst file into sim_build/<target>/, for example
#          sim_build/top_3/ for top-3)
SIZES       ?= 1 2 4 8 16
ARRAY_SIZES ?= 1 2 3 4 8 16
SEED        ?= 1
MNIST_N     ?= 8
DIGIT       ?= 0
export SEED

RTL := $(abspath ../rtl)
# PSW = 16 + ceil(log2 N)
psw = $(shell python3 -c "print(16 + ($(1) - 1).bit_length())")

.PHONY: all pe array top mnist show show-top show-mnist lint clean
all: lint pe array top mnist
	@python3 summary.py $(foreach t,$(SIZES:%=pe_%) $(ARRAY_SIZES:%=array_%) \
	  $(ARRAY_SIZES:%=top_%) $(ARRAY_SIZES:%=top1_%) $(MNIST_RUNS),sim_build/$(t)/results.xml)

pe: $(SIZES:%=pe-%)

pe-%:
	@mkdir -p sim_build/pe_$*
	$(MAKE) -f pe.mk PSW=$(call psw,$*) SIM_BUILD=sim_build/pe_$* \
	  COCOTB_RESULTS_FILE=sim_build/pe_$*/results.xml

array: $(ARRAY_SIZES:%=array-%)

array-%:
	@mkdir -p sim_build/array_$*
	$(MAKE) -f array.mk N=$* SIM_BUILD=sim_build/array_$* \
	  COCOTB_RESULTS_FILE=sim_build/array_$*/results.xml

top: $(ARRAY_SIZES:%=top-%) $(ARRAY_SIZES:%=top1-%)

top-%:
	@mkdir -p sim_build/top_$*
	$(MAKE) -f top.mk N=$* DOUBLE_BUF=1 SIM_BUILD=sim_build/top_$* \
	  COCOTB_RESULTS_FILE=sim_build/top_$*/results.xml

top1-%:
	@mkdir -p sim_build/top1_$*
	$(MAKE) -f top.mk N=$* DOUBLE_BUF=0 SIM_BUILD=sim_build/top1_$* \
	  COCOTB_RESULTS_FILE=sim_build/top1_$*/results.xml

# mnist-200 runs test images 200 to 399. The old result goes first, so a failed run cannot reuse it.
MNIST_PARTS := 0 200 400 600 800
MNIST_RUNS   = $(MNIST_PARTS:%=mnist_$(MNIST_N)_%)

mnist: $(MNIST_PARTS:%=mnist-%)
	@python3 summary_mnist.py $(MNIST_RUNS:%=sim_build/%/mnist.json)

mnist-%:
	@mkdir -p sim_build/mnist_$(MNIST_N)_$*
	@rm -f sim_build/mnist_$(MNIST_N)_$*/mnist.json
	FIRST_IMAGE=$* IMAGES=200 MNIST_RESULT=$(CURDIR)/sim_build/mnist_$(MNIST_N)_$*/mnist.json \
	  $(MAKE) -f top.mk N=$(MNIST_N) BUF_AW=15 COCOTB_TEST_MODULES=test_mnist \
	  SIM_BUILD=sim_build/mnist_$(MNIST_N)_$* \
	  COCOTB_RESULTS_FILE=sim_build/mnist_$(MNIST_N)_$*/results.xml

# The stem is <N>_<M>_<double buffering>. The old result goes first, as for mnist.
sweep-%:
	@mkdir -p sim_build/sweep_$*
	@rm -f sim_build/sweep_$*/sweep.json
	SWEEP_M=$(word 2,$(subst _, ,$*)) SWEEP_RESULT=$(CURDIR)/sim_build/sweep_$*/sweep.json \
	  $(MAKE) -f top.mk N=$(word 1,$(subst _, ,$*)) DOUBLE_BUF=$(word 3,$(subst _, ,$*)) BUF_AW=15 \
	  COCOTB_TEST_MODULES=test_sweep SIM_BUILD=sim_build/sweep_$* \
	  COCOTB_RESULTS_FILE=sim_build/sweep_$*/results.xml

show:
	@mkdir -p sim_build/show
	$(MAKE) -f array.mk N=3 WAVES=1 COCOTB_TEST_MODULES=show_array SIM_BUILD=sim_build/show \
	  COCOTB_RESULTS_FILE=sim_build/show/results.xml

show-top:
	@mkdir -p sim_build/show_top
	$(MAKE) -f top.mk N=3 WAVES=1 BUF_AW=5 COCOTB_TEST_MODULES=show_accel \
	  SIM_BUILD=sim_build/show_top COCOTB_RESULTS_FILE=sim_build/show_top/results.xml

show-mnist:
	@mkdir -p sim_build/show_mnist_$(MNIST_N)
	DIGIT=$(DIGIT) $(MAKE) -f top.mk N=$(MNIST_N) BUF_AW=15 COCOTB_TEST_MODULES=show_mnist \
	  SIM_BUILD=sim_build/show_mnist_$(MNIST_N) COCOTB_RESULTS_FILE=sim_build/show_mnist_$(MNIST_N)/results.xml

# N = 1 is checked on its own because that is where a width or a delay can become zero.
lint:
	iverilog -g2005 -Wall -t null -s accel_top $(RTL)/*.v
	iverilog -g2005 -Wall -t null -s accel_top -Paccel_top.N=1 $(RTL)/*.v
	iverilog -g2005 -Wall -t null -s accel_top -Paccel_top.DOUBLE_BUF=0 $(RTL)/*.v

clean:
	rm -rf sim_build __pycache__
