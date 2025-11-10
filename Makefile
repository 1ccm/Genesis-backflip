SHELL := /bin/bash

# Path to the Isaac Lab launcher script. Override when running on a different machine.
ISAACLAB_BIN ?= $(HOME)/IsaacLab/isaaclab.sh
ISAACLAB_PY := $(ISAACLAB_BIN) -p python

TASK ?= Template-Go2backflip-v0
NUM_ENVS ?= 4096
PLAY_ENVS ?= 1
ZERO_ENVS ?= 4
MAX_ITERS ?= 10000
VIDEO_LENGTH ?= 500
RUN_NAME ?=
CHECKPOINT ?=
EXTRA ?=

RUN_ARG := $(if $(RUN_NAME),--run_name $(RUN_NAME),)

.PHONY: help train play video zero-agent clean-artifacts print-config

help:
	@echo "Available targets:"
	@echo "  make train [NUM_ENVS=.. MAX_ITERS=.. RUN_NAME=.. EXTRA=\"--seed 1\"]"
	@echo "  make play CHECKPOINT=path/to/model.pt [PLAY_ENVS=.. EXTRA=..]"
	@echo "  make video CHECKPOINT=... [VIDEO_LENGTH=..]"
	@echo "  make zero-agent [ZERO_ENVS=..]"
	@echo "  make clean-artifacts  # remove logs/ and outputs/"
	@echo "Use ISAACLAB_BIN to point to your isaaclab.sh if it lives elsewhere."

train:
	@if [ ! -x "$(ISAACLAB_BIN)" ]; then \
		echo "[ERROR] ISAACLAB_BIN='$(ISAACLAB_BIN)' does not exist. Set ISAACLAB_BIN before running make."; \
		exit 1; \
	fi
	$(ISAACLAB_PY) scripts/rsl_rl/train.py \
	  --task $(TASK) \
	  --num_envs $(NUM_ENVS) \
	  --max_iterations $(MAX_ITERS) \
	  $(RUN_ARG) \
	  $(EXTRA)

play:
	@if [ -z "$(CHECKPOINT)" ]; then \
		echo "Set CHECKPOINT=/abs/path/to/model_x.pt"; \
		exit 2; \
	fi
	$(ISAACLAB_PY) scripts/rsl_rl/play.py \
	  --task $(TASK) \
	  --num_envs $(PLAY_ENVS) \
	  --checkpoint $(CHECKPOINT) \
	  $(EXTRA)

video:
	@if [ -z "$(CHECKPOINT)" ]; then \
		echo "Set CHECKPOINT=/abs/path/to/model_x.pt"; \
		exit 2; \
	fi
	$(ISAACLAB_PY) scripts/rsl_rl/play.py \
	  --task $(TASK) \
	  --num_envs $(PLAY_ENVS) \
	  --checkpoint $(CHECKPOINT) \
	  --video \
	  --video_length $(VIDEO_LENGTH) \
	  --headless \
	  $(EXTRA)

zero-agent:
	@if [ ! -x "$(ISAACLAB_BIN)" ]; then \
		echo "[ERROR] ISAACLAB_BIN='$(ISAACLAB_BIN)' does not exist. Set ISAACLAB_BIN before running make."; \
		exit 1; \
	fi
	$(ISAACLAB_PY) scripts/zero_agent.py --task $(TASK) --num_envs $(ZERO_ENVS)

clean-artifacts:
	rm -rf logs outputs
	mkdir -p logs outputs
	@echo "Removed logs/ and outputs/. They stay git-ignored."

print-config:
	@echo "ISAACLAB_BIN = $(ISAACLAB_BIN)"
	@echo "TASK         = $(TASK)"
	@echo "NUM_ENVS     = $(NUM_ENVS)"
	@echo "PLAY_ENVS    = $(PLAY_ENVS)"
	@echo "ZERO_ENVS    = $(ZERO_ENVS)"
	@echo "MAX_ITERS    = $(MAX_ITERS)"
	@echo "VIDEO_LENGTH = $(VIDEO_LENGTH)"
