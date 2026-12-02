"""FastAPI + static HTML frontend for the Heard employee review workbench.

Run from the repository root:
    python -m uvicorn workbench.api:app --host 127.0.0.1 --port 8000

This app integrates the existing retrieval and cited-answer modules from the
`part-b` branch. It does not train, replace, or fabricate results from any model.
"""
from __future__ import annotations

import json
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
INDEX_PATHS = {
    "kaggle_demo": ROOT / "indexes" / "kaggle_demo",
    "brightdata_eval": ROOT / "indexes" / "brightdata_eval",
}
INDEX_LABELS = {
    "kaggle_demo": "Deloitte demo (Kaggle held-out)",
    "brightdata_eval": "Bright Data external evaluation",
}
ASPECTS = (
    "work_life_balance",
    "culture_values",
    "diversity_inclusion",
    "career_opp",
    "comp_benefits",
    "senior_mgmt",
)

IndexKey = Literal["kaggle_demo", "brightdata_eval"]
FieldKey = Literal["pros", "cons", "advice"]
SearchMethod = Literal["semantic", "hybrid"]
EmploymentStatus = Literal["current", "former", "unknown"]
AspectName = Literal[
    "work_life_balance", "culture_values", "diversity_inclusion",
    "career_opp", "comp_benefits", "senior_mgmt",
]

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\w)")

# Keep the memory-heavy generator and classifier single-flight on this local demo.
_GENERATION_LOCK = threading.Lock()
_CLASSIFICATION_LOCK = threading.Lock()

app = FastAPI(
    title="Heard HR Review Workbench API",
    description=(
        "Local class-project prototype using the team's real retrieval and cited-answer "
        "generation modules. Not suitable for confidential HR data or public deployment."
    ),
    version="0.1.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    firm: str | None = Field(default=None, min_length=1, max_length=160)
    year: int | None = Field(default=None, ge=1900, le=2100)
    employment_status: EmploymentStatus | None = None
    job_level: str | None = Field(default=None, min_length=1, max_length=60)

    def for_search(self) -> dict:
        return self.model_dump(exclude_none=True)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: IndexKey = "kaggle_demo"
    query: str = Field(min_length=1, max_length=1000)
    method: SearchMethod = "hybrid"
    field: FieldKey | None = None
    filters: Filters = Field(default_factory=Filters)
    k: int = Field(default=5, ge=1, le=10)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: IndexKey = "kaggle_demo"
    question: str = Field(min_length=1, max_length=1000)
    method: SearchMethod = "hybrid"
    field: FieldKey | None = None
    filters: Filters = Field(default_factory=Filters)
    k: int = Field(default=5, ge=2, le=10)


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    review: str = Field(min_length=1, max_length=15000)
    aspect: AspectName
    review_id: str | None = Field(default=None, max_length=120)


def scrub_pii(value: object) -> str:
    """Display-only masking of common email/US-phone formats; NOT full PII removal."""
    text = str(value if value is not None else "")
    return _PHONE_RE.sub("[phone redacted]", _EMAIL_RE.sub("[email redacted]", text))


def _adapter_path() -> Path:
    configured = os.getenv("HEARD_ADAPTER_PATH", "part_b/B2_LoRA_Fine_Tuning/lora_final_adapter")
    path = Path(configured).expanduser()
    return path if path.is_absolute() else ROOT / path


def _adapter_version(path: Path) -> str:
    """Identify the selected adapter without loading model weights."""
    if path.name == "lora_v2":
        return "LoRA v2"
    if path.name == "lora_final_adapter":
        return "LoRA v1"
    return "LoRA"


def _check_index(name: IndexKey) -> Path:
    folder = INDEX_PATHS[name]
    for filename in ("manifest.json", "passages.parquet", "embeddings.npy"):
        if not (folder / filename).is_file():
            raise HTTPException(
                status_code=503,
                detail=f"Index '{name}' is incomplete: missing {filename}. "
                       "Use the part-b branch, which includes the prepared indexes.",
            )
    return folder


@lru_cache(maxsize=2)
def get_index(name: IndexKey) -> dict:
    from retrieval.search import load_index
    return load_index(_check_index(name))


@lru_cache(maxsize=1)
def get_classifier(adapter_dir: str):
    from part_b.B2_LoRA_Fine_Tuning.inference import SentimentPredictor
    return SentimentPredictor(adapter_dir)


def _load_index_or_503(name: IndexKey) -> dict:
    try:
        return get_index(name)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=(f"Could not load index '{name}'. Install the Part A dependencies "
                    "and check its files. See SETUP.md."),
        ) from exc


def _hit(row: dict) -> dict:
    """Whitelisted, minimally identifying passage data; no unreviewed fields."""
    year = row.get("year")
    try:
        year = int(year) if year is not None and str(year) != "nan" else None
    except (TypeError, ValueError):
        year = None
    return {
        "passage_id": str(row["passage_id"]),
        "review_id": str(row["review_id"]),
        "firm": scrub_pii(row.get("firm", "")),
        "field": str(row.get("field", "")),
        "year": year,
        "text": scrub_pii(row.get("text", "")),
        "score": (round(float(row["score"]), 4) if row.get("score") is not None else None),
    }


def _rows(frame) -> list[dict]:
    return [_hit(record) for record in frame.to_dict("records")]


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    """Lightweight readiness info; does not download/load any model."""
    adapter = _adapter_path()
    return {
        "status": "ok",
        "indexes": {name: all((folder / f).exists() for f in (
            "manifest.json", "passages.parquet", "embeddings.npy"))
            for name, folder in INDEX_PATHS.items()},
        "classifier_adapter_present": (adapter / "adapter_config.json").is_file(),
        "classifier_adapter_version": _adapter_version(adapter) if (adapter / "adapter_config.json").is_file() else None,
        "aspects": list(ASPECTS),
    }


@app.get("/api/indexes")
def list_indexes():
    """Read committed manifest files without triggering embedding-model loading."""
    result = []
    for name, folder in INDEX_PATHS.items():
        available = all((folder / f).is_file() for f in (
            "manifest.json", "passages.parquet", "embeddings.npy"))
        manifest = {}
        if available:
            try:
                manifest = json.loads((folder / "manifest.json").read_text())
            except (OSError, json.JSONDecodeError):
                available = False
        result.append({"id": name, "label": INDEX_LABELS[name],
                       "available": available,
                       "n_reviews": manifest.get("n_reviews") if available else None,
                       "n_passages": manifest.get("n_passages") if available else None,
                       "dims": manifest.get("dims") if available else None})
    return {"indexes": result}


@app.get("/api/filters")
def filter_options(index: IndexKey = Query("kaggle_demo")):
    idx = _load_index_or_503(index)
    passages = idx["passages"]
    def choices(col):
        if col not in passages.columns:
            return []
        return sorted({str(v) for v in passages[col].dropna().unique() if str(v).strip()})
    years = []
    if "year" in passages.columns:
        years = sorted({int(y) for y in passages["year"].dropna().unique()})
    return {"firms": choices("firm"), "years": years,
            "employment_statuses": choices("employment_status"),
            "job_levels": choices("job_level")}


@app.get("/api/overview")
def overview(index: IndexKey = Query("kaggle_demo")):
    idx = _load_index_or_503(index)
    meta = idx["info"]
    reviews = idx["passages"].drop_duplicates("review_id")
    label_distribution = []
    if "sentiment_label" in reviews.columns:
        labels = reviews["sentiment_label"].fillna("unlabeled").astype(str).value_counts()
        label_distribution = [{"label": label, "count": int(count)}
                              for label, count in labels.items() if count >= 5]
    yearly = []
    if "year" in reviews.columns:
        counts = reviews["year"].dropna().astype(int).value_counts().sort_index()
        yearly = [{"year": int(year), "reviews": int(count)}
                  for year, count in counts.items() if count >= 5]
    return {
        "index": index,
        "firm": meta.get("firm"),
        "n_reviews": int(meta["n_reviews"]),
        "n_passages": int(meta["n_passages"]),
        "dims": int(meta["dims"]),
        "rating_derived_sentiment": label_distribution,
        "reviews_by_year": yearly,
        "note": "These are fixed-corpus statistics and rating-derived weak labels; "
                "not predictions from the LoRA model or representative workforce estimates.",
    }


@app.post("/api/search")
def search(request: SearchRequest):
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="Enter a nonempty query.")
    index = _load_index_or_503(request.index)
    from retrieval.search import hybrid_search, safe_search, semantic_search
    methods = {"semantic": semantic_search, "hybrid": hybrid_search}
    try:
        result = safe_search(
            index, request.query, search_fn=methods[request.method],
            k=request.k, field=request.field, filters=request.filters.for_search(),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Review search failed; check server logs.") from exc
    if result["suppressed"]:
        # Intentionally DO NOT expose exact group_size.
        return {"suppressed": True, "message": result.get("message", "Results hidden for privacy."),
                "hits": []}
    return {"suppressed": False,
            "message": "Retrieved evidence candidates; check relevance and context.",
            "hits": _rows(result["results"])}


@app.post("/api/ask")
def ask(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Enter a nonempty question.")
    index = _load_index_or_503(request.index)
    from part_b.B4_Cited_Answer_Generation.cited_answer import generate_cited_answer
    try:
        with _GENERATION_LOCK:
            result = generate_cited_answer(
                index, request.question, search_method=request.method,
                field=request.field, filters=request.filters.for_search(), k=request.k,
            )
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail="Local Qwen generation failed. Check model installation "
                                    "or available RAM; see SETUP.md.",
        ) from exc
    if result.get("refused"):
        return {"refused": True, "reason": result.get("reason"),
                "answer": scrub_pii(result.get("answer", "Evidence unavailable.")),
                "citations": [], "evidence": []}

    allowed = set(result.get("citations", []))
    # B4 has already validated citations against its retrieval results. Fetch
    # corresponding index passages for display; never display unselected texts.
    selected = index["passages"]
    selected = selected[selected["passage_id"].isin(allowed)]
    evidence = _rows(selected)
    return {"refused": False, "reason": None,
            "answer": scrub_pii(result["answer"]),
            "citations": result["citations"], "evidence": evidence,
            "warning": "Citation IDs were validated, but their presence does not "
                       "guarantee every generated claim is supported."}


@app.post("/api/classify")
def classify(request: ClassifyRequest):
    if not request.review.strip():
        raise HTTPException(status_code=422, detail="Enter review text.")
    adapter = _adapter_path()
    if not (adapter / "adapter_config.json").is_file():
        raise HTTPException(
            status_code=503,
            detail="LoRA adapter missing. Configure HEARD_ADAPTER_PATH to a valid adapter "
                   "directory. No prediction was generated.",
        )
    try:
        with _CLASSIFICATION_LOCK:
            prediction = get_classifier(str(adapter)).predict(
                aspect=request.aspect, review=request.review,
            )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="LoRA inference failed. Check adapter files, dependencies, and "
                   "device compatibility.",
        ) from exc
    label = prediction.get("sentiment")
    if label not in {"positive", "neutral", "negative"}:
        return {"review_id": request.review_id, "aspect": request.aspect,
                "sentiment": None, "status": "invalid_model_output",
                "warning": "Model output was not a valid three-class sentiment label."}
    return {"review_id": request.review_id, "aspect": request.aspect,
            "sentiment": label, "status": "ok",
            "model_version": _adapter_version(adapter),
            "warning": "This model does not detect aspect presence. Neutral is NOT not_mentioned."}
