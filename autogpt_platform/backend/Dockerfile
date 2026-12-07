# Node.js for Prisma and agent-browser comes from the official image, which
# gets Node's security releases before the NodeSource apt repository does.
FROM node:24.22.1-trixie-slim AS node
FROM ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0 AS uv

# ============================ DEPENDENCY BUILDER ============================ #

FROM debian:13-slim AS builder

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

RUN echo 'Acquire::http::Pipeline-Depth 0;\nAcquire::http::No-Cache true;\nAcquire::BrokenProxy true;\n' > /etc/apt/apt.conf.d/99fixbadproxy

# APT_REFRESH is part of the cache key of every RUN after it, so a new value
# re-runs the package installs below and security fixes reach the images
# instead of staying behind a cached layer. CI passes the key from
# .github/scripts/apt_refresh.py: the UTC date plus a hash of Debian's security
# package indexes, which refreshes them once a day and whenever Debian
# publishes security updates. Every stage that installs packages declares it
# before its first install.
ARG APT_REFRESH

# Install Python and build dependencies
RUN apt-get update --allow-releaseinfo-change --fix-missing \
    && apt-get install -y \
    ca-certificates \
    python3.13 \
    python3.13-dev \
    python3.13-venv \
    python3-pip \
    build-essential \
    git \
    libpq5 \
    libz-dev \
    libssl-dev \
    postgresql-client \
    && rm -rf /var/lib/apt/lists/*

COPY --from=node /usr/local/bin/node /usr/bin/node
COPY --from=node /usr/local/lib/node_modules/npm /usr/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/bin/npx

ENV POETRY_HOME=/opt/poetry
ENV POETRY_NO_INTERACTION=1
ENV POETRY_VIRTUALENVS_CREATE=true
ENV POETRY_VIRTUALENVS_IN_PROJECT=true
ENV PATH=/opt/poetry/bin:$PATH

# Poetry gets its own venv, laid out as its installer would: in the system
# site-packages pip must replace Debian's packages and cannot uninstall them.
RUN python3 -m venv $POETRY_HOME/venv \
    && $POETRY_HOME/venv/bin/pip install --no-cache-dir poetry==2.5.1 \
    && mkdir -p $POETRY_HOME/bin \
    && ln -s ../venv/bin/poetry $POETRY_HOME/bin/poetry

COPY --from=uv /uv /usr/local/bin/uv

# Copy and install dependencies
COPY autogpt_platform/autogpt_libs /app/autogpt_platform/autogpt_libs
COPY autogpt_platform/backend/poetry.lock autogpt_platform/backend/pyproject.toml autogpt_platform/backend/README.md /app/autogpt_platform/backend/
WORKDIR /app/autogpt_platform/backend
RUN poetry env use python3 \
    && poetry check --lock \
    && UV_PYTHON_DOWNLOADS=never uv tool run --isolated --python /usr/bin/python3 \
        --from poetry==2.5.1 --with poetry-plugin-export==1.10.1 \
        poetry export --with dev --format requirements.txt --output /tmp/backend-requirements.txt \
    && uv pip install --python .venv/bin/python --no-deps --compile-bytecode --requirements /tmp/backend-requirements.txt \
    && uv pip check --python .venv/bin/python \
    && rm /tmp/backend-requirements.txt \
    && rm -rf /root/.cache/uv

# Generate Prisma client
COPY autogpt_platform/backend/schema.prisma ./
COPY autogpt_platform/backend/backend/data/partial_types.py ./backend/data/partial_types.py
COPY autogpt_platform/backend/scripts/gen_prisma_types_stub.py ./scripts/
RUN poetry run prisma generate && poetry run gen-prisma-stub \
    && .venv/bin/python -m compileall -q .venv/lib/python3.13/site-packages/prisma

# =============================== DB MIGRATOR =============================== #

# Lightweight migrate stage - only needs Prisma CLI, not full Python environment
FROM debian:13-slim AS migrate

WORKDIR /app/autogpt_platform/backend

ENV DEBIAN_FRONTEND=noninteractive

# APT_REFRESH re-runs the package install below; see the builder stage.
ARG APT_REFRESH

# Install only what's needed for prisma migrate: Node.js and minimal Python for prisma-python
# libatomic1: debian:13-slim no longer ships it, but the Prisma CLI's bundled
# Node (copied from the builder, which had it via build-essential) dynamically
# links libatomic.so.1 — without it `node` exits 127 and migrate crash-loops.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.13 \
    python3.13-venv \
    ca-certificates \
    libatomic1 \
    && rm -rf /var/lib/apt/lists/*

# Copy Node.js from builder (needed for Prisma CLI)
COPY --from=builder /usr/bin/node /usr/bin/node
COPY --from=builder /usr/lib/node_modules /usr/lib/node_modules
COPY --from=builder /usr/bin/npm /usr/bin/npm

# Copy Prisma binaries
COPY --from=builder /root/.cache/prisma-python/binaries /root/.cache/prisma-python/binaries

# Install prisma-client-py directly (much smaller than copying full venv).
# Pinned to poetry.lock's version, which the engine binaries above were fetched for.
RUN python3.13 -m venv /opt/prisma \
    && /opt/prisma/bin/pip install --no-cache-dir prisma==0.15.0
ENV PATH=/opt/prisma/bin:$PATH

COPY autogpt_platform/backend/schema.prisma ./
COPY autogpt_platform/backend/backend/data/partial_types.py ./backend/data/partial_types.py
COPY autogpt_platform/backend/scripts/gen_prisma_types_stub.py ./scripts/
COPY autogpt_platform/backend/migrations ./migrations

# ============================== BACKEND SERVER ============================== #

FROM debian:13-slim AS docs-filter
# The copilot docs tools read markdown only — strip everything else
# (images, scripts, configs) so no unused or untrusted files ship in the
# server image or its layer history.
COPY docs /docs
RUN find /docs -type f ! -name '*.md' ! -name '*.mdx' -delete \
    && find /docs -type d -empty -delete

FROM debian:13-slim AS server-base

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive

# APT_REFRESH re-runs the package installs below, Chromium included; see the
# builder stage.
ARG APT_REFRESH

# Install Python, FFmpeg, ImageMagick, and CLI tools for agent use.
# bubblewrap provides OS-level sandbox (whitelist-only FS + no network)
# for the bash_exec MCP tool (fallback when E2B is not configured).
# Using --no-install-recommends saves ~650MB by skipping unnecessary deps like llvm, mesa, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.13 \
    python3-pip \
    ffmpeg \
    imagemagick \
    jq \
    ripgrep \
    tree \
    bubblewrap \
    libatomic1 \
    && rm -rf /var/lib/apt/lists/*

# Copy poetry (build-time only, for `poetry install --only-root` to create entry points)
COPY --from=builder /opt/poetry /opt/poetry
ENV PATH=/opt/poetry/bin:$PATH
# Copy Node.js installation for Prisma and agent-browser.
# npm/npx are symlinks in the builder (-> ../lib/node_modules/npm/bin/*-cli.js);
# COPY resolves them to regular files, breaking require() paths.  Recreate as
# proper symlinks so npm/npx can find their modules.
COPY --from=builder /usr/bin/node /usr/bin/node
COPY --from=builder /usr/lib/node_modules /usr/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/bin/npx
COPY --from=builder /root/.cache/prisma-python/binaries /root/.cache/prisma-python/binaries

# Install agent-browser (Copilot browser tool) using the system chromium package.
# Chrome for Testing (the binary agent-browser downloads via `agent-browser install`)
# has no ARM64 builds, so we use the distro-packaged chromium instead — verified to
# work with agent-browser via Docker tests on arm64; amd64 is validated in CI.
# Note: system chromium tracks the Debian package schedule rather than a pinned
# Chrome for Testing release. If agent-browser requires a specific Chrome version,
# verify compatibility against the chromium package version in the base image.
# agent-browser is pinned: the daemon's process lifecycle (idle shutdown,
# Chromium reaping on close) has changed across releases, and an unpinned
# install means two builds of the same commit can behave differently.
RUN apt-get update \
    && apt-get install -y --no-install-recommends chromium fonts-liberation \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g agent-browser@0.37.1 \
    && rm -rf /tmp/* /root/.npm

# The Copilot browser reaches the network only through an egress proxy that
# carries TCP. This policy stops WebRTC from sending UDP around it, in every
# frame and window; the matching command-line switch is not honoured.
RUN mkdir -p /etc/chromium/policies/managed \
    && echo '{"WebRtcIPHandling": "disable_non_proxied_udp"}' \
        > /etc/chromium/policies/managed/agent-browser-network.json

ENV AGENT_BROWSER_EXECUTABLE_PATH=/usr/bin/chromium

WORKDIR /app/autogpt_platform/backend

# Copy only the .venv from builder (not the entire /app directory)
# The .venv includes the generated Prisma client
COPY --from=builder /app/autogpt_platform/backend/.venv ./.venv
ENV PATH="/app/autogpt_platform/backend/.venv/bin:$PATH"

# Dependencies end here; AutoGPT code starts below. The single-container
# image builds on server-base so its own dependencies sit under the code.
FROM server-base AS server

# Copy dependency files + autogpt_libs (path dependency)
COPY autogpt_platform/autogpt_libs /app/autogpt_platform/autogpt_libs
COPY autogpt_platform/backend/poetry.lock autogpt_platform/backend/pyproject.toml ./

# Copy backend code + docs (markdown only — see docs-filter stage)
COPY autogpt_platform/backend ./
COPY --from=docs-filter /docs /app/docs
# Install the project package to create entry point scripts in .venv/bin/
# (e.g., rest, executor, ws, db, scheduler, notification - see [tool.poetry.scripts])
RUN POETRY_VIRTUALENVS_CREATE=true POETRY_VIRTUALENVS_IN_PROJECT=true \
    poetry install --no-ansi --only-root
RUN .venv/bin/python -m compileall -q -j 4 --invalidation-mode checked-hash \
    backend /app/autogpt_platform/autogpt_libs/autogpt_libs

# The skills catalog publish-skills-catalog publishes, last so an edit to it
# rebuilds only this layer.
COPY autogpt_platform/catalog /app/autogpt_platform/catalog

ENV PORT=8000

# The commit Sentry reports as the release. Declared after every layer so a new
# sha only changes image metadata and leaves the cached layers above intact.
ARG SENTRY_RELEASE=""
ENV SENTRY_RELEASE=${SENTRY_RELEASE}

CMD ["rest"]
