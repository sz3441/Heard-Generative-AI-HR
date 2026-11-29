"""Heard Workbench (existing Part A + Part B4 integration).

Run from the repository root: python -m streamlit run workbench/app.py
Search uses real A retrieval with A5 suppression; Ask uses real B4 generator.
No fabricated classification predictions. B2 requires a separately provided LoRA adapter.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Heard | HR Review Workbench", page_icon="💬", layout="wide")

# The six aspects are the exact B1/B2 aspect names.
ASPECTS = (
    "work_life_balance", "culture_values", "diversity_inclusion",
    "career_opp", "comp_benefits", "senior_mgmt",
)
INDEXES = {
    "Deloitte demo (Kaggle held-out reviews)": "kaggle_demo",
    "Bright Data (2022+ external evaluation)": "brightdata_eval",
}

@st.cache_resource(show_spinner="Loading the team's embedding index...")
def open_index(name: str):
    from retrieval.search import load_index
    return load_index(ROOT / "indexes" / name)

@st.cache_resource(show_spinner="Loading the local LoRA classifier...")
def open_classifier(adapter_dir: str):
    from part_b.B2_LoRA_Fine_Tuning.inference import SentimentPredictor
    return SentimentPredictor(adapter_dir)


def privacy_redact(text: str) -> str:
    """Best-effort display masking; NOT comprehensive PII removal."""
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[email redacted]", text)
    text = re.sub(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\w)", "[phone redacted]", text)
    return text


def show_hit(row):
    st.markdown(f"**{row.get('firm', 'Unknown company')}** · Passage `{row['passage_id']}` · Review `{row['review_id']}`")
    st.caption(f"Field: {row['field']} · Year: {row.get('year', '?')}")
    st.write(privacy_redact(str(row['text'])))


st.title("Heard · HR Review Workbench")
st.caption("Connected to your team's actual Part A retrieval and Part B4 cited-answer code · Local class-project demo")

with st.sidebar:
    st.header("Corpus")
    selected = st.selectbox("Choose a saved index", options=list(INDEXES))
    index_name = INDEXES[selected]
    st.caption("Each index is a fixed demo/evaluation corpus; this is not every Glassdoor review.")

try:
    index = open_index(index_name)
except Exception as exc:
    st.error("Cannot load the saved embedding index.")
    st.exception(exc)
    st.info("Run from the repository root and install the dependencies in the setup instructions. Run `git lfs pull` if an indexed data file is missing.")
    st.stop()

passages = index["passages"]
manifest = index["info"]

with st.sidebar:
    st.divider()
    st.header("Search filters")
    field_value = st.selectbox("Review field", ["All fields", "pros", "cons", "advice"])
    field = None if field_value == "All fields" else field_value
    years = sorted({int(v) for v in passages["year"].dropna().unique()})
    year = st.selectbox("Year", ["Any year"] + years)
    employment = st.selectbox("Employee status", ["Any status", "current", "former", "unknown"])
    levels = sorted(passages["job_level"].dropna().unique().tolist())
    level = st.selectbox("Job level", ["Any level"] + levels)
    method = st.radio("Retrieval method", ["semantic", "hybrid"], horizontal=True)

filters = {}
if year != "Any year":
    filters["year"] = year
if employment != "Any status":
    filters["employment_status"] = employment
if level != "Any level":
    filters["job_level"] = level

from retrieval.search import safe_search, semantic_search, hybrid_search
SEARCH_METHODS = {"semantic": semantic_search, "hybrid": hybrid_search}

tabs = st.tabs(["Overview", "Review Search", "Ask Heard (RAG)", "Aspect Classifier"])

with tabs[0]:
    st.subheader("Corpus overview")
    a, b, c = st.columns(3)
    a.metric("Indexed reviews", f"{manifest.get('n_reviews', 0):,}")
    b.metric("Evidence passages", f"{manifest.get('n_passages', 0):,}")
    c.metric("Embedding dimensions", str(manifest.get("dims", "unknown")))
    st.caption("Statistics reflect the fixed corpus in the saved index. They are not estimates for the full workforce.")
    if "sentiment_label" in passages:
        unique_reviews = passages.drop_duplicates("review_id")
        counts = unique_reviews["sentiment_label"].fillna("unlabeled").value_counts()
        # Avoid visualizing exceptionally small cohorts.
        counts = counts[counts >= 5]
        if len(counts):
            st.markdown("#### Rating-derived overall sentiment (proxy labels)")
            st.bar_chart(counts)
            st.caption("These are weak labels derived from overall ratings, NOT B2 model predictions.")
    st.info("For group-specific insights, use Review Search or Ask Heard; both enforce the Part A small-group privacy check.")

with tabs[1]:
    st.subheader("Review Search")
    query = st.text_input("Find employee feedback", value="complaints about promotions", key="search_q")
    if st.button("Retrieve supporting comments", type="primary", key="search_button"):
        try:
            result = safe_search(index, query, search_fn=SEARCH_METHODS[method], field=field, filters=filters, k=5)
            if result["suppressed"]:
                st.warning(result["message"])
            elif result["results"].empty:
                st.info("No passages were returned. Try different terms or filters.")
            else:
                st.caption("Retrieved passages are candidates, not validated answers. Verify relevance and context.")
                for row in result["results"].to_dict("records"):
                    show_hit(row)
                    st.divider()
        except Exception as exc:
            st.exception(exc)

with tabs[2]:
    st.subheader("Ask Heard · grounded questions with citations")
    question = st.text_area("Ask a question about these employee reviews", value="Why are employees unhappy about promotions?", height=95)
    st.caption("Uses Part B4's Qwen2.5-0.5B-Instruct generator on CPU. First use may download weights. Requests with insufficient evidence may be refused.")
    if st.button("Generate cited answer", type="primary", key="ask_button"):
        try:
            from part_b.B4_Cited_Answer_Generation.cited_answer import generate_cited_answer
            with st.spinner("Retrieving evidence and generating an answer..."):
                result = generate_cited_answer(index, question, search_method=method, field=field, filters=filters)
            if result["refused"]:
                st.warning(result["answer"])
                st.caption("Reason: " + str(result.get("reason")))
            else:
                st.markdown("#### Answer")
                st.write(result["answer"])
                st.markdown("#### Cited evidence")
                citations = result.get("citations", [])
                # Only IDs already approved as cited by B4 can be displayed.
                for pid in citations:
                    match = passages[passages["passage_id"] == pid]
                    if not match.empty:
                        show_hit(match.iloc[0])
                        st.divider()
                st.caption("Valid citation IDs mean that passages were retrieved. They do not guarantee every model-generated claim is factually supported; check the text.")
        except Exception as exc:
            st.error("The local generator failed. Check model dependencies and available memory.")
            st.exception(exc)

with tabs[3]:
    st.subheader("B2 · aspect sentiment classifier")
    st.caption("The code exists on part-b, but its LoRA adapter weights are not committed to GitHub.")
    adapter_default = ROOT / "part_b" / "B2_LoRA_Fine_Tuning" / "lora_final_adapter"
    adapter_dir = Path(st.text_input("LoRA adapter folder", value=str(adapter_default))).expanduser()
    review_id = st.text_input("Review ID (optional, for tracking)")
    review = st.text_area("Paste review text", placeholder="PROS: Supportive coworkers. CONS: Promotions are slow.", height=130)
    aspect = st.selectbox("Aspect to classify", ASPECTS)
    st.warning("B2 predicts positive/neutral/negative for a specified aspect. It does NOT detect whether an aspect was mentioned; do not equate a neutral prediction with not_mentioned.")
    if not (adapter_dir / "adapter_config.json").is_file():
        st.info("No adapter_config.json found at that path. Ask your teammate for the trained adapter directory and copy it to this machine.")
    if st.button("Classify review", key="classify_button"):
        if not review.strip():
            st.warning("Paste a review first.")
        elif not (adapter_dir / "adapter_config.json").is_file():
            st.warning("Model adapter missing: classification is unavailable until weights are supplied.")
        else:
            try:
                st.caption("B2 inference was developed using CUDA/FP16. On an M2 Mac this may need a device/dtype adjustment and sufficient free memory.")
                predictor = open_classifier(str(adapter_dir))
                result = predictor.predict(aspect=aspect, review=review)
                st.json({"review_id": review_id or None, "aspect": aspect, **result})
            except Exception as exc:
                st.exception(exc)

st.divider()
st.caption("Class-project prototype only. Basic email/phone masking is not comprehensive PII removal. Do not deploy with confidential employee data without privacy and access controls.")
