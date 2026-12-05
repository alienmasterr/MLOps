FROM python:3.9-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 REFERENCE_PATH=/app/reference/reference.parquet
COPY monitoring/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY monitoring/reference reference
COPY monitoring/drift_job.py drift_job.py
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}
LABEL org.opencontainers.image.revision=${GIT_COMMIT}
CMD ["python", "drift_job.py"]