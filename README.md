# Heard — Generative AI for HR

A generative AI tool that helps HR teams turn employee feedback into evidence-backed insights.

## Quick start — Docker (recommended)

Start Docker Desktop first, then run:

```bash
git clone https://github.com/sz3441/Heard-Generative-AI-HR.git
cd Heard-Generative-AI-HR
git lfs install && git lfs pull
docker build -t heard-workbench .
docker run --rm -p 8000:8000 -v heard-hf-cache:/app/.cache/huggingface heard-workbench
```

Open **http://localhost:8000** for the workbench, **http://localhost:8000/docs** for interactive FastAPI endpoints, or **http://localhost:8000/api/health** for status. Model downloads may take time on the first run.

**[Full Docker and local Python setup, API testing, and troubleshooting](SETUP.md)**

### Local Python alternative

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r workbench/requirements.txt
python -m uvicorn workbench.api:app --host 127.0.0.1 --port 8000
```

For LoRA classification locally, also install `workbench/requirements-lora.txt`.

## Project structure

- `data/processed/` — cleaned review datasets
- `retrieval/` and `indexes/` — evidence retrieval and saved indexes
- `eval/` — question sets, human relevance annotations, and evaluation results
- `part_b/` — LoRA aspect sentiment model, evaluations, and RAG answer generation
- `workbench/` — FastAPI + HTML workbench and optional Streamlit interface

The demo uses a fixed review subset; first model use may download Hugging Face weights. The LoRA classifier additionally needs the optional dependencies described in SETUP.md.
