
FROM python:3.12-slim

# Environment configuration
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgomp1 \
    curl && \
    rm -rf /var/lib/apt/lists/*

# Copy dependency requirements
COPY requirements.txt .

# Install CPU-only PyTorch
RUN pip install --no-cache-dir torch==2.14.0 \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining Python dependencies
RUN pip install --no-cache-dir \
    --timeout 300 \
    --retries 10 \
    -r requirements.txt

# Verify dependency consistency
RUN pip check

# Create non-root user for Hugging Face Spaces
RUN useradd -m -u 1000 appuser

ENV HOME=/home/appuser

# Copy application source code
COPY --chown=appuser:appuser . .

# Create writable application directories
RUN mkdir -p /app/data /app/.cache/huggingface && \
    chown -R appuser:appuser /app

# Run application as non-root user
USER appuser

# Streamlit application port
EXPOSE 8501

# Application health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Start application
CMD ["python", "-m", "streamlit", "run", "app_v2.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
