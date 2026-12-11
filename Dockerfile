FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[ui]"
COPY manuals ./manuals
EXPOSE 8000
CMD ["uvicorn", "blindspot_inspector.api:app", "--host", "0.0.0.0", "--port", "8000"]
