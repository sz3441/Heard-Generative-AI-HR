# Heard Workbench — Local Setup

This guide starts the integrated Heard demo from the `main` branch.
Run all commands in Terminal on macOS or Linux; on Windows use a compatible shell and activate the environment accordingly.

## 1. Prerequisites

- Git and Git LFS
- Python 3.11 (recommended) and pip
- An internet connection for initial Python package and Hugging Face model downloads
- Sufficient RAM/disk space for the embedding and language models

On macOS with Homebrew, install Git LFS using `brew install git-lfs`, if needed.

## 2. Clone the project

```bash
cd ~/Desktop
git clone https://github.com/sz3441/Heard-Generative-AI-HR.git
cd Heard-Generative-AI-HR
git lfs install
git lfs pull
git switch main
git pull --ff-only origin main
```

Do not run the setup from a parent directory. The package imports and relative index paths assume that you launch commands from the repository root.

## 3. Create an isolated Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r workbench/requirements.txt
```

The requirements file includes FastAPI, Uvicorn, and the Part A + B4 retrieval and generation dependencies.
If Python 3.11 is installed as `python3.11`, use that to create the environment.

## 4. Start the web workbench (FastAPI + HTML UI)

```bash
python -m uvicorn workbench.api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/** in your browser.

- API health/status: http://127.0.0.1:8000/api/health
- API documentation: http://127.0.0.1:8000/docs

Leave the Terminal running while using the workbench. Stop with Ctrl+C.

## 5. What is available?

- Corpus overview and filters
- Review search using semantic or hybrid retrieval
- RAG answers with reviewed passage IDs / cited evidence (the small Qwen model may download on first use)
- Aspect sentiment classifier (requires a local LoRA adapter and extra dependencies)

The index datasets are fixed demo/evaluation subsets, not all company reviews. Privacy-based small-group suppression is applied to searches and answers. Retrieved evidence and displayed citations are not guarantees of factual accuracy.

## 6. Optional: LoRA classifier

The default classifier adapter path is:
`part_b/B2_LoRA_Fine_Tuning/lora_final_adapter`.

The adapter files are committed to the repository, but the full base model must download separately on first use. Install the optional dependency:

```bash
python -m pip install -r workbench/requirements-lora.txt
```

To use the alternative v2 adapter, set an environment variable before starting the server:

```bash
export HEARD_ADAPTER_PATH=part_b/B5_Model_Tuning/lora_v2
```

Classifier inference on a CPU may be slow and takes significant memory. The model predicts *sentiment for a specified aspect*, not whether the aspect is mentioned. Neutral is not equivalent to `not_mentioned`.

## 7. Alternative Streamlit interface

If you prefer the Streamlit UI:

```bash
python -m pip install streamlit
python -m streamlit run workbench/app.py
```

Open the local URL that Streamlit prints. The FastAPI + HTML interface is the primary recommended terminal demo.

## 8. Troubleshooting

- **ModuleNotFoundError**: Activate `.venv`; run `python -m pip install -r workbench/requirements.txt` from the repository root.
- **Missing embeddings / datasets**: Run `git lfs pull`; confirm `indexes/kaggle_demo/manifest.json`, `passages.parquet`, and `embeddings.npy` exist.
- **Missing model / download failure**: Check the internet connection and allow the first model download; subsequent runs can use cached models.
- **Port 8000 occupied**: Stop the other server or change to `--port 8001` and open http://127.0.0.1:8001/.
- **Classifier unavailable**: Check `/api/health` for `classifier_adapter_present`; install optional requirements; check model compatibility and memory.
- **Close or restart**: Press Ctrl+C, then rerun the Uvicorn command.

## 9. Team update workflow

```bash
git switch main
git pull --ff-only origin main
git lfs pull
```

For new changes, create a feature branch and open a pull request rather than pushing directly to `main`.

## Project directories

- `data/processed/`: Kaggle/Bright Data processed datasets
- `retrieval/`: indexing, semantic/hybrid retrieval, search evaluation
- `indexes/`: saved demo/evaluation indexes
- `eval/`: human relevance labeling sheets, consolidated gold labels, question sets, metrics
- `part_b/`: preparation, LoRA classifier, evaluation, cited answer generation
- `workbench/`: local Streamlit and FastAPI workbench UI

This guide documents repository code and the expected setup; successful end-to-end execution is machine-dependent and should be smoke-tested after cloning.
