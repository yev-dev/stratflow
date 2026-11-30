PYTHON ?= python
PIP := $(PYTHON) -m pip
TOOLS := $(PYTHON) -m piptools
.PHONY: help conda-create check-conda install install-dev deps-compile deps-compile-dev deps-sync deps-sync-dev test test-notebooks lint ui demo notebooks gap-notebooks advanced-notebooks rag-anomaly-notebooks proxy-rag-notebook proxy-data rag-anomaly-batch report-methodologies package rl-train rl-notebooks
help:
	@echo "StratFlow: conda-create install install-dev deps-compile deps-compile-dev deps-sync deps-sync-dev test lint ui notebooks package"
conda-create:
	conda env create -f environment.yml
check-conda:
	@if [ "$$CONDA_DEFAULT_ENV" != "strat_flow" ]; then echo "Activate: conda activate strat_flow"; exit 1; fi
install: check-conda
	$(PYTHON) scripts/dependencies.py install
install-dev: check-conda
	$(PYTHON) scripts/dependencies.py install-dev
deps-compile:
	$(PYTHON) scripts/dependencies.py deps-compile
deps-compile-dev:
	$(PYTHON) scripts/dependencies.py deps-compile-dev
deps-sync:
	$(PYTHON) scripts/dependencies.py deps-sync
deps-sync-dev:
	$(PYTHON) scripts/dependencies.py deps-sync-dev
test:
	$(PYTHON) -m pytest -q
test-notebooks:
	STRATFLOW_RUN_NOTEBOOKS=1 $(PYTHON) -m pytest tests/test_notebooks.py tests/test_anomaly_rag_notebooks.py tests/test_proxy_notebook.py -q
lint:
	$(PYTHON) -m ruff check src tests dashboard scripts
ui:
	$(PYTHON) -m streamlit run dashboard/app.py

demo:
	$(PYTHON) -m stratflow --detector vector --backend numpy
notebooks:
	$(PYTHON) -m jupyter lab notebooks
gap-notebooks:
	$(PYTHON) scripts/build_gap_notebooks.py
advanced-notebooks:
	$(PYTHON) scripts/build_advanced_notebooks.py
rag-anomaly-notebooks:
	$(PYTHON) scripts/build_rag_anomaly_notebooks.py
proxy-rag-notebook:
	$(PYTHON) scripts/build_proxy_rag_notebook.py
proxy-data:
	$(PYTHON) scripts/generate_proxy_sample_data.py
rag-anomaly-batch:
	$(PYTHON) -m stratflow.anomaly_rag.batch --jobs config/anomaly_batch_example.yaml
report-methodologies:
	$(PYTHON) scripts/build_methodology_report.py --format both --execute
package:
	$(PYTHON) scripts/package_project.py
rl-train:
	stratflow_rl --detector statistical --episodes 80
rl-notebooks:
	$(PYTHON) scripts/build_rl_notebooks.py
