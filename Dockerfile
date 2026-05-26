# VRTY v1.0 self-host image.
#
# The base image is pinned by SHA-256 digest, not by tag, so a rebuild
# months from now produces the same bytes even if Docker Hub re-pushes the
# `3.11.9-slim-bookworm` tag against a newer base layer. This is the same
# pinning principle as ``IDF_DATA_SHA256`` in vrty/data_loader.py.
#
# Digest captured from Docker Hub on 2024-09-05 for tag
# ``3.11.9-slim-bookworm`` (multi-arch manifest).
FROM python@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317

# Reproducible builds: no .pyc files, unbuffered stdout, no pip version-check.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Non-root user for the runtime; the install step runs as root.
RUN useradd --create-home --shell /bin/bash vrty

WORKDIR /app
COPY pyproject.toml README.md ./
COPY vrty ./vrty

# Install from the local source tree. Zero runtime deps so this is fast
# and the resulting layer is small. The console-script entry point is
# registered, so the bare `vrty` command works.
RUN pip install . \
 && python -c "from vrty.data_loader import load_idf; load_idf()" \
 && vrty --version

USER vrty

# Default entrypoint is the CLI itself; arguments to `docker run` are
# passed straight through. Example:
#   docker run --rm vrty:1.0.0 --prompt "..." --response "..."
ENTRYPOINT ["vrty"]
CMD ["--help"]
