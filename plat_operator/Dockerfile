FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    kopf==1.36.0 \
    kubernetes==31.0.0 \
    fastapi==0.115.0 \
    'uvicorn[standard]==0.30.6' \
    pandas==2.2.3 \
    numpy==2.0.0 \
    scipy==1.14.1 \
    scikit-learn==1.5.0 \
    joblib==1.4.2 \
    pg8000==1.31.2 \
    psycopg2-binary==2.9.9 \
    python-multipart==0.0.12 \
    prometheus_client==0.20.0 \
    skl2onnx==1.16.0 \
    onnx==1.16.0

COPY plat_operator/ /app/plat_operator/
COPY Training/ /app/Training/
COPY artifacts/churn-baseline.pkl /data/churn-baseline.pkl
COPY artifacts/iris-baseline.pkl  /data/iris-baseline.pkl
RUN mkdir -p /data/drift
EXPOSE 8000
RUN chmod +x /app/plat_operator/entrypoint.sh
ENTRYPOINT ["/app/plat_operator/entrypoint.sh"]