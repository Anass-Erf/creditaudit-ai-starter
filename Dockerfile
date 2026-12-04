FROM ghcr.io/astral-sh/uv:0.13.10 AS uv
FROM python:3.12.16-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY .streamlit/config.toml .streamlit/config.toml
RUN uv sync --locked --no-dev --extra application --no-editable && \
    useradd --uid 10001 --create-home researcher && \
    mkdir /state && chown 10001:10001 /state && chmod 0700 /state
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/matplotlib \
    LANGGRAPH_STRICT_MSGPACK=true LANGSMITH_TRACING=false
USER 10001:10001
CMD ["uvicorn", "creditaudit.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
