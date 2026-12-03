# One image for every CPU-side LoRAFleet service: router, tracegen, client, sink, scraper,
# mock vLLM and the Spark analysis (Java included for PySpark).
# Build for Alpine/x86 even on an Apple Silicon laptop:
#   docker buildx build --platform linux/amd64 -t <dockerhub-user>/lorafleet:latest -f docker/Dockerfile --push .
FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless curl procps \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY lorafleet ./lorafleet
COPY scripts ./scripts
EXPOSE 8000
CMD ["python", "-m", "lorafleet.router"]
