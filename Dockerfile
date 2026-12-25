FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install pinned uv binary
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

# Install dependencies first for layer caching
COPY pyproject.toml uv.lock* README.md ./
RUN uv sync --no-dev --no-install-project

# Copy source code and migrations
COPY alembic.ini ./
COPY alembic ./alembic
COPY src ./src
COPY data ./data

RUN uv sync --no-dev && \
    useradd -m -u 1000 -s /usr/sbin/nologin appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn classic_rag.api.app:app --host 0.0.0.0 --port 8000"]
