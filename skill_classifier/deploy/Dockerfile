FROM python:3.11-slim

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src ./src
COPY configs ./configs

ENV PYTHONPATH=/app/src
ENV SKILL_CLASSIFIER_CONFIG=/app/configs/serve.yaml

EXPOSE 8003

CMD ["uvicorn", "skill_classifier.service.app:app", "--host", "0.0.0.0", "--port", "8003"]
