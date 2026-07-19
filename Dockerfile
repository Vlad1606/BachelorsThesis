FROM python:3.12-slim

RUN apt-get update && apt-get install -y \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
ENV CFLAGS="-Wno-error=incompatible-pointer-types"
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY persona_analysis /app/persona_analysis

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
