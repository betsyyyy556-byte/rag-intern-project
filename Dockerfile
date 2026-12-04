FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV HF_HOME=/models/huggingface

WORKDIR /app

COPY pyproject.toml ./
COPY rag_app ./rag_app

RUN python -m pip install --upgrade pip \
    && python -m pip install torch \
        --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install .

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "rag_app.api:app", "--host", "0.0.0.0", "--port", "8000"]