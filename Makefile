# make test      every check: the Python models, the lint and all simulations (use -j4)
# make sweep     cycles, utilization and buffer accesses for every configuration in the README
# make area      area with Yosys and the 45 nm Nangate library
# make timing    clock frequency with OpenSTA, after make area (synth/build_opensta.sh builds it)
# make plots     the two plots and the results tables, from the files in eval/results/
# make clean     deletes simulation and synthesis results, but not eval/results/ or OpenSTA
#
# tb/Makefile has the targets for single blocks and single array sizes.
.PHONY: test models sims sweep area timing plots clean
test: models sims

models:
	python3 -m pytest -q model

sims:
	$(MAKE) -C tb

sweep:
	python3 eval/sweep.py

area:
	bash synth/run_area.sh

timing:
	bash synth/run_timing.sh

plots:
	python3 eval/plots.py

clean:
	$(MAKE) -C tb clean
	rm -rf synth/build
