FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
COPY ristretto/ ristretto/

RUN pip install --no-cache-dir -e .

EXPOSE 8000

CMD ["uvicorn", "ristretto.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
