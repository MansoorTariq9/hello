# Simple Makefile for common project tasks (Windows-friendly)

PY := python
PIP := $(PY) -m pip
VENV := .venv
VENV_PY := $(VENV)/Scripts/python
VENV_PIP := $(VENV)/Scripts/pip

.PHONY: help venv install install-core test train pipeline infer viz clean

help:
	@echo Available targets:
	@echo  venv           - Create virtual environment
	@echo  install        - Install requirements.txt into venv
	@echo  install-core   - Install minimal core deps (CPU demo)
	@echo  test           - Run tests (pytest if available, else unittest)
	@echo  train          - Train with base config
	@echo  pipeline       - Run end-to-end pipeline (quick CPU demo)
	@echo  infer          - 3D reconstruction from latest checkpoint
	@echo  viz            - Visualize saved 3D outputs
	@echo  clean          - Remove logs, outputs, checkpoints

venv:
	$(PY) -m venv $(VENV)
	$(VENV_PY) -m pip install -U pip

install: venv
	$(VENV_PIP) install -r requirements.txt

install-core: venv
	$(VENV_PIP) install numpy scikit-learn matplotlib opencv-contrib-python torch torchvision

test:
	-$(VENV_PY) -m pytest -q || $(VENV_PY) -m unittest discover -s tests -p "test_*.py"

train:
	$(VENV_PY) train_hsi_gaussian.py --config hsi_gaussian/configs/base_config.yaml

pipeline:
	$(VENV_PY) run_pipeline.py --config hsi_gaussian/configs/quick_cpu.yaml --epochs 1

infer:
	$(VENV_PY) inference_3d.py --checkpoint logs/checkpoints/best_model.pt --config hsi_gaussian/configs/base_config.yaml --data sample_data --output outputs/reconstruction

viz:
	$(VENV_PY) visualize_3d.py --input outputs/reconstruction

clean:
	-@if exist logs rmdir /s /q logs
	-@if exist outputs rmdir /s /q outputs
	-@if exist hloc_workspace rmdir /s /q hloc_workspace
	-@del /q /f *.pt 2>nul || exit 0

