FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_SYSTEM_PYTHON=0

# Supply-chain safe: copy uv from the pinned upstream image layer
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*


# ----------------------------------------------------------------
# Stage: deps-base
# Shared Layer A: resolve and install base dependencies only.
# ----------------------------------------------------------------
FROM base AS deps-base

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./

# --no-install-project: skip flowportfolio itself so this expensive
# layer is fully reused on source-only commits.
RUN uv sync --frozen --no-install-project --no-dev


# ----------------------------------------------------------------
# Stage: builder
# Layer B for the minimal runtime target.
# ----------------------------------------------------------------
FROM deps-base AS builder

COPY flowportfolio/ ./flowportfolio/

# Full sync: installs flowportfolio into the already-populated venv.
RUN uv sync --frozen --no-dev


# ----------------------------------------------------------------
# Stage: orchestrator-builder
# Layer A+B for the Prefect orchestrator target (independent of builder).
# ----------------------------------------------------------------
FROM deps-base AS orchestrator-builder

# Install orchestrator dependencies before copying source so Prefect
# layers stay cached across source-only commits.
RUN uv sync --frozen --no-install-project --extra orchestrator --no-dev

COPY flowportfolio/ ./flowportfolio/

RUN uv sync --frozen --extra orchestrator --no-dev


# ----------------------------------------------------------------
# Stage: runtime-base
# Shared non-root foundation for all runtime targets.
# ----------------------------------------------------------------
FROM python:3.12-slim AS runtime-base

# Create non-root user before any COPY so --chown can resolve them
RUN groupadd --gid 1001 appgroup \
    && useradd --uid 1001 \
               --gid 1001 \
               --no-create-home \
               --shell /sbin/nologin \
               appuser

WORKDIR /app

# HOME and XDG_CACHE_HOME point to /tmp so libraries like yfinance
# can write cache files safely under --no-create-home.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME="/tmp" \
    XDG_CACHE_HOME="/tmp/.cache" \
    PATH="/app/.venv/bin:$PATH"


# ----------------------------------------------------------------
# Stage: orchestrator
# Prefect worker runtime image (copies exclusively from orchestrator-builder).
# ----------------------------------------------------------------
FROM runtime-base AS orchestrator

ENV PREFECT_HOME="/tmp/.prefect"

COPY --from=orchestrator-builder --chown=root:root /app/.venv /app/.venv
COPY --from=orchestrator-builder --chown=appuser:appgroup /app/flowportfolio /app/flowportfolio

USER appuser

CMD ["prefect", "worker", "start", "--pool", "default-work-pool"]


# ----------------------------------------------------------------
# Stage: runtime
# Minimal flowportfolio runtime image (default build target).
# ----------------------------------------------------------------
FROM runtime-base AS runtime

COPY --from=builder --chown=root:root /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appgroup /app/flowportfolio /app/flowportfolio

USER appuser

# Default entrypoint verifying import
CMD ["python", "-c", "import flowportfolio; print('flowportfolio', flowportfolio.__version__)"]
