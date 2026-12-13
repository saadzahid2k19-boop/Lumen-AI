# Lumen AI's backend in one container: the FastAPI web API (feed, clickbait check, Gemini rewrite, search, monitoring).
# The same image also runs the MCP server.
#   Build:      docker build -t lumen-ai .
#   API:        docker run -p 8000:8000 -e GEMINI_API_KEY=... lumen-ai        (docs at http://localhost:8000/docs)
#   + spotter:  add  -v "$(pwd)/models/clickbait:/app/models/clickbait"  (the trained model is too big for GitHub;
#               without it /clickbait answers 503 and everything else works)
#   MCP server: docker run -i lumen-ai python mcp_server.py
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    LUMEN_LOG_DIR=/tmp/lumen-logs

WORKDIR /app

# CPU-only PyTorch, for the clickbait spotter when it's mounted (a GPU build would be 2+ GB bigger)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY lumen ./lumen
COPY api.py mcp_server.py ./
COPY frontend/public/data ./frontend/public/data

# run as an ordinary user, not root
RUN useradd -m -u 1000 user && mkdir -p /app/models && chown -R user /app
USER user

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
