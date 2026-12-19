WORKERS ?= 1
OUT_DIR ?= local-runs
PROFILE ?= full

# WORKERS controls parallelism. Give each process one numerical thread.
export OMP_NUM_THREADS ?= 1
export MKL_NUM_THREADS ?= 1

# Input files for the real-data experiments.
HIGGS ?=
NIST ?= $(HOME)/datasets/nist_ground/ground.parquet
RAINFALL ?= $(HOME)/datasets/rainfall/annual_maxima.parquet
CRITEO ?=

# The retained full rainfall run already contains both spectral arms.
ifeq ($(PROFILE),full)
RAINFALL_SPECTRAL ?= local-runs/rainfall_full.csv.zst
endif

EXPERIMENTS := univariate bivariate bivariate-monotone-both nist rainfall \
               higgs-scaling criteo-scaling higgs-robustness
.PHONY: setup notebook test bivariate-both $(EXPERIMENTS)

# Avoid multiplying worker pools when several targets are requested with -j.
.NOTPARALLEL:

setup:
	uv sync --locked

notebook:
	uv run jupyter lab

test:
	uv run pytest

bivariate-both: bivariate-monotone-both

nist: EXPERIMENT_DATA = $(NIST)
rainfall: EXPERIMENT_DATA = $(RAINFALL)
rainfall: EXPERIMENT_ARGS = $(if $(RAINFALL_SPECTRAL),--reuse-spectral "$(RAINFALL_SPECTRAL)")
higgs-scaling higgs-robustness: EXPERIMENT_DATA = $(HIGGS)
criteo-scaling: EXPERIMENT_DATA = $(CRITEO)

$(EXPERIMENTS):
	taskset -c 0-$$(( $(WORKERS) - 1 )) uv run python -m paper.experiments.$(subst -,_,$@) \
		--profile "$(PROFILE)" --workers "$(WORKERS)" --out-dir "$(OUT_DIR)" \
		$(if $(EXPERIMENT_DATA),--data "$(EXPERIMENT_DATA)") $(EXPERIMENT_ARGS)
