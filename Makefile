.PHONY: help venv install smoke data figures clean

PY ?= python3

help:
	@echo "make install  - create .venv and install requirements-local.txt"
	@echo "make smoke    - run the CPU smoke test in every src/ module"
	@echo "make data     - rebuild the held-out split from data/valence_*.txt"
	@echo "make figures  - results/*.csv -> figures/*.png + printed summary"

install:
	$(PY) -m venv .venv
	./.venv/bin/pip install --upgrade pip
	./.venv/bin/pip install -r requirements-local.txt

smoke:
	@for m in config datasets model_io dials confidence steering elicit; do \
		echo "=== src/$$m.py ==="; \
		$(PY) -m src.$$m || exit 1; \
	done
	@echo "all smoke tests passed"

data:
	$(PY) data/build_splits.py

figures:
	$(PY) -m analysis.make_figures

clean:
	find . -name '__pycache__' -type d -exec rm -rf {} +
	rm -rf figures/*.png
