# Deep Research Agent - container image.
# Same interpreter line (CPython 3.13 on Debian) and the same pinned packages (requirements.lock)
# that the project was built and tested with.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Source layout: the package is imported straight from /app/src (also by the worker subprocess).
    PYTHONPATH=/app/src \
    # Persistent locations - each one is a volume in docker-compose.yml.
    DRA_DATA_DIR=/data \
    DRA_CONFIG_DIR=/config \
    DRA_LOGS_DIR=/logs \
    # Containers have no OS keyring: API keys go to the encrypted file in /data,
    # with the encryption key kept separately in /config (or supplied as DRA_MASTER_KEY).
    DRA_DISABLE_KEYRING=1

# Unprivileged user that owns the app and the three persistent folders.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data /config /logs \
    && chown -R app:app /app /data /config /logs

WORKDIR /app

# Dependencies first, so this layer is cached until requirements.lock changes.
COPY --chown=app:app requirements.lock ./
RUN pip install -r requirements.lock

# Optional: packages for "Enable local semantic retrieval" (Ollama + Chroma). Off by default.
# Build with:  docker compose build --build-arg INSTALL_SEMANTIC=1
# These two packages are not pinned in requirements.lock.
ARG INSTALL_SEMANTIC=0
RUN if [ "$INSTALL_SEMANTIC" = "1" ]; then pip install "langchain-ollama>=1,<2" "langchain-chroma>=1,<2"; fi

COPY --chown=app:app pyproject.toml README.md app.py ./
COPY --chown=app:app .streamlit ./.streamlit
COPY --chown=app:app config ./config
COPY --chown=app:app src ./src
COPY --chown=app:app tests ./tests

USER app
EXPOSE 8501
VOLUME ["/data", "/config", "/logs"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"

# Inside the container Streamlit must listen on all interfaces; docker-compose.yml publishes the
# port on 127.0.0.1 only, so the app is still reachable from this computer alone.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
