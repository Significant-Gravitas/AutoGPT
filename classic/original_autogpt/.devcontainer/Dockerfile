# Use an official Python base image from the Docker Hub
FROM python:3.12

# Install browsers
RUN apt-get update && apt-get install -y \
    chromium-driver firefox-esr \
    ca-certificates

# Install utilities
RUN apt-get install -y curl jq wget git

# Keep this the same as in classic/Dockerfile.autogpt
COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 /uv /bin/
# Not in the workspace, because the computer outside shares that
ENV UV_PROJECT_ENVIRONMENT=/home/vscode/venv UV_PYTHON_DOWNLOADS=never

# Declare working directory
WORKDIR /workspace/AutoGPT
