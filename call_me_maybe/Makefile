PYTHON = python3
UV = uv

MAIN = src

.PHONY: install run debug clean lint lint-strict test

install:
	$(UV) sync

run:
	$(UV) run python -m $(MAIN)

debug:
	$(UV) run python -m pdb -m $(MAIN)

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete

lint:
	$(UV) run flake8 src
	$(UV) run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	$(UV) run flake8 .
	$(UV) run mypy . --strict

test:
	$(UV) run pytest




# UV_CACHE_DIR=/home/msbayihi/goinfre/.uv_cache uv sync


# export HF_HOME=/goinfre/msbayihi/.cache/huggingface
# export HUGGINGFACE_HUB_CACHE=/goinfre/msbayihi/.cache/huggingface/hub
# export TRANSFORMERS_CACHE=/goinfre/msbayihi/.cache/huggingface/transformers
# mkdir -p /goinfre/msbayihi/.cache/huggingface%