FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PORT=10000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p data/transcripts vectorstore

EXPOSE 10000

# Single worker keeps RAM low on free tier and shares ACTIVE_STATE / QUERY_CACHE
CMD ["sh", "-c", "gunicorn main:app --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 180"]
