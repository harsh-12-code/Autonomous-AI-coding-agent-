FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src ./src

RUN pip install --no-cache-dir -e . --no-deps

EXPOSE 8000 8501

CMD ["uvicorn", "autonomous_coder.backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
