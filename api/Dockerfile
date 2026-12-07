FROM python:3.12-slim

# uv binary from Astral's official image, pinned to the version used locally.
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

# Dependencies first, so this layer is cached until pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project

COPY saferoute ./saferoute

# Run as a normal user, not root.
RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["uvicorn", "saferoute.main:app", "--host", "0.0.0.0", "--port", "8000"]
