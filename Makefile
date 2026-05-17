LATEST_TAG:= 1.0.1-rev7ede0bcrrr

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


.PHONY: db
db:
	docker build . -t ya_week/moexapp:$(LATEST_TAG)
