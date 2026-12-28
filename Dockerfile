FROM ghcr.io/astral-sh/uv:0.7 AS uv

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    UV_LINK_MODE=copy

WORKDIR /app

COPY --from=uv /uv /uvx /bin/
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev

COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY models/model_metadata.json ./models/model_metadata.json

EXPOSE 8000

CMD ["uv", "run", "--no-dev", "uvicorn", "selfhealing.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
