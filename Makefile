PY ?= .venv/bin/python
export PYTHONPATH := src
.PHONY: venv test audit demo serve lint
venv:
	uv venv .venv --python 3.13 && uv pip install --python .venv -e '.[dev]'
test:
	$(PY) -m pytest -q
audit:
	$(PY) -m gro.cli provenance audit --lock config/dependencies.lock.yaml
	$(PY) -m gro.cli model inventory --check-cap
demo:
	$(PY) -m gro.cli episode run --case dev-n01-a --policy scripted-dev --profile development
	$(PY) -m gro.cli evaluate --manifest config/evaluation/development.yaml
serve:
	$(PY) -m gro.cli serve --profile development
