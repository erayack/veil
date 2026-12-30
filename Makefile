# Build and evaluate the structured detector.
PYTHON ?= .venv/bin/python

.PHONY: help model evaluate placement

help:
	@echo 'make model      Train Veil and export Core ML packages'
	@echo 'make evaluate   Download evaluation data and score complete documents'
	@echo 'make placement  Inspect preferred Core ML compute devices'

model: .build/Veil.mlpackage

.build/veil.pt:
	bash scripts/fetch-data.sh train
	$(PYTHON) -m veil.train --structured

# Downloaded packages are ready to use regardless of checkpoint timestamps.
.build/Veil.mlpackage: | .build/veil.pt
	$(PYTHON) -m veil.evaluation.benchmark --structured

evaluate: model
	bash scripts/fetch-data.sh test
	bash scripts/fetch-data.sh gold
	$(PYTHON) -m veil.evaluation.holdout Veil
	$(PYTHON) -m veil.evaluation.holdout Veil --gold

placement: model
	xcrun swiftc -target arm64-apple-macos15.0 scripts/placement.swift -o .build/placement
	.build/placement .build/Veil.mlpackage
