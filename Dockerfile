FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/.cache/huggingface

COPY workbench/requirements.txt workbench/requirements.txt
COPY workbench/requirements-lora.txt workbench/requirements-lora.txt
COPY part_b/B4_Cited_Answer_Generation/requirements.txt part_b/B4_Cited_Answer_Generation/requirements.txt

RUN pip install --no-cache-dir \
    -r workbench/requirements.txt \
    -r workbench/requirements-lora.txt

COPY workbench/ workbench/
COPY retrieval/ retrieval/
COPY part_b/ part_b/
COPY indexes/ indexes/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "workbench.api:app", "--host", "0.0.0.0", "--port", "8000"]