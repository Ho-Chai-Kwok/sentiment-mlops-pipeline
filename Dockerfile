# Image for the prediction API. Training runs outside the container; the API loads the
# champion model from the MLflow registry at startup (MLFLOW_TRACKING_URI).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Set to true to serve a champion trained with --model neural (adds the CPU PyTorch wheel).
ARG WITH_TORCH=false

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . \
    && if [ "$WITH_TORCH" = "true" ]; then \
        pip install torch --index-url https://download.pytorch.org/whl/cpu; \
    fi

# Run as an unprivileged user rather than root.
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
CMD ["sentiment-serve", "--host", "0.0.0.0", "--port", "8000"]
