# Single container: builds the model at image build time, then serves the API and web UI.
# Runs on Render (see render.yaml) or anywhere Docker runs; listens on $PORT (default 7860).
FROM python:3.13-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=7860

# Train and evaluate during the build: the image ships with fresh, reproducible artifacts.
RUN python -m retention.pipeline && chown -R user:user /app/artifacts /app/reports

USER user
EXPOSE 7860
# ANTHROPIC_API_KEY is read at runtime (a secret set on the host). Without it the AI analyst is
# disabled and the rest of the app still works.
CMD ["sh", "-c", "uvicorn retention.api.main:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips='*'"]
