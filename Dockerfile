# Multi-stage Dockerfile for MOEX Trading Bot
# Stage 1: Build with uv
FROM python:3.12-slim AS builder

ARG APP_DIR=/app
WORKDIR ${APP_DIR}

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONOPTIMIZE=1 \
    PATH="${PATH}:${APP_DIR}/.venv/bin" \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE="copy" \
    UV_PYTHON_DOWNLOADS=0

COPY packages/  ${APP_DIR}/packages/
COPY config/ ${APP_DIR}/config
COPY pyproject.toml uv.lock  ${APP_DIR}

RUN uv sync --no-python-downloads --no-cache --frozen --no-dev --no-editable

# Stage 2: Runtime
FROM python:3.12-slim AS runtime

ARG APP_DIR=/app
WORKDIR ${APP_DIR}

# libgomp1 is required by LightGBM at import time on slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder $APP_DIR/.venv $APP_DIR/.venv

COPY main.py ./
COPY packages/  ${APP_DIR}/packages/
COPY config/ ${APP_DIR}/config

ENV VIRTUAL_ENV="${APP_DIR}/.venv"
ENV PATH="${APP_DIR}/.venv/bin:${PATH}"
ENV PYTHONUNBUFFERED=1
ENV CONFIG_PATH=${APP_DIR}/config/settings.yaml
ENV TZ="Europe/Moscow"

RUN mkdir -p /data && chown 999:999 /data

CMD ["python", "main.py"]
