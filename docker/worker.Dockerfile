FROM ghcr.io/astral-sh/uv:python3.12-bookworm

ARG AUTOML_FLAVOR=flaml

WORKDIR /workspace

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

EXPOSE 2718
