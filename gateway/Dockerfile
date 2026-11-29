FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi==0.141.1 uvicorn==0.52.4 httpx prometheus-client

COPY app.py .

EXPOSE 8080

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
