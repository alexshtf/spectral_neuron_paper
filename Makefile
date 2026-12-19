WORKERS ?= 1
OUT_DIR ?= local-runs
PROFILE ?= full

# One numerical thread per process; WORKERS controls experiment parallelism.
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

.PHONY: nist rainfall setup notebook test univariate bivariate bivariate-both bivariate-monotone-both higgs-scaling criteo-scaling higgs-robustness

# Avoid multiplying worker pools when several targets are requested with -j.
.NOTPARALLEL:

setup:
	uv sync --locked

notebook:
	uv run jupyter lab

test:
	uv run pytest

bivariate-both: bivariate-monotone-both

univariate bivariate bivariate-monotone-both:
	mkdir -p "$(OUT_DIR)"
	taskset -c 0-$$(( $(WORKERS) - 1 )) uv run python -m paper.experiments.$(subst -,_,$@) \
		--profile "$(PROFILE)" --workers "$(WORKERS)" \
		--out "$(OUT_DIR)/$(subst -,_,$@)_$(PROFILE).csv.zst"

nist: DATA_FILE = $(NIST)
rainfall: DATA_FILE = $(RAINFALL)
rainfall: REUSE = $(if $(RAINFALL_SPECTRAL),--reuse-spectral "$(RAINFALL_SPECTRAL)")
nist rainfall:
	mkdir -p "$(OUT_DIR)"
	taskset -c 0-$$(( $(WORKERS) - 1 )) uv run python -m paper.experiments.$@ \
		--data "$(DATA_FILE)" --profile "$(PROFILE)" --workers "$(WORKERS)" \
		--out-dir "$(OUT_DIR)" $(REUSE)

higgs-scaling:
	@test -n "$(HIGGS)" || { echo "Set HIGGS to the HIGGS CSV path." >&2; exit 1; }
	mkdir -p "$(OUT_DIR)"
	taskset -c 0-$$(( $(WORKERS) - 1 )) uv run python -m paper.experiments.higgs_scaling \
		--data "$(HIGGS)" --profile "$(PROFILE)" --workers "$(WORKERS)" \
		--out "$(OUT_DIR)/higgs_scaling_$(PROFILE)_repeated_shuffle.csv"

criteo-scaling:
	@test -n "$(CRITEO)" || { echo "Set CRITEO to the Criteo TSV path." >&2; exit 1; }
	mkdir -p "$(OUT_DIR)"
	taskset -c 0-$$(( $(WORKERS) - 1 )) uv run python -m paper.experiments.criteo_scaling \
		--data "$(CRITEO)" --profile "$(PROFILE)" --workers "$(WORKERS)" \
		--out "$(OUT_DIR)/criteo_scaling_$(PROFILE)_repeated_shuffle.csv"

higgs-robustness:
	@test -n "$(HIGGS)" || { echo "Set HIGGS to the HIGGS CSV path." >&2; exit 1; }
	mkdir -p "$(OUT_DIR)"
	taskset -c 0-$$(( $(WORKERS) - 1 )) uv run python -m paper.experiments.higgs_robustness \
		--data "$(HIGGS)" --profile "$(PROFILE)" --workers "$(WORKERS)" \
		--scaling-results "$(OUT_DIR)/higgs_scaling_$(PROFILE)_repeated_shuffle.csv" \
		--noise-level 0.5 \
		--out "$(OUT_DIR)/higgs_robustness_$(PROFILE)_noise_0p5_repeated_shuffle.csv.zst"
