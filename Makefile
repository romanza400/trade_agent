.PHONY: sync
sync:
	@uv sync --all-packages

.PHONY: locked
locked:
	@uv lock --check

.PHONY: lint
lint: sync
	@uv run ruff check --fix
	@uv run ruff format