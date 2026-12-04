# Retrieval (Part A)

Owner: Zirou Zhang

## Files
- `build_index.py`: `load_reviews`, `job_level`, `make_passages`, `save_index`, `build_index`
- `search.py`: `load_index`, `semantic_search`, `bm25_search`, `bm25_stem_search`, `hybrid_search`, `group_size`, `safe_search`
- `evaluate.py`: `recall_at_k` (capped), `reciprocal_rank`, `evaluate`

## Indexes
| Folder | Data | Use |
|---|---|---|
| `indexes/brightdata_eval/` | Bright Data, 431 reviews → 1,058 passages | Evaluation (A3/A4/A6) |
| `indexes/kaggle_demo/` | Kaggle test set, Deloitte only, 4,229 reviews → 8,508 passages | Demo only (do not tune models on it) |

Each folder has:
- `passages.parquet`: one row per passage (`passage_id`, `review_id`, `field`, `chunk`, `text`, `firm`, `year`, `employment_status`, `job_title`, `overall_rating`, `sentiment_label`)
- `embeddings.npy`: one 384-dim vector per passage, same row order as `passages.parquet`
- `manifest.json`: source file, firm, model (`all-MiniLM-L6-v2`), chunking settings

`load_index` also adds a `job_level` column (from `job_title`): intern, analyst, consultant, senior, manager, senior_manager, director_partner, other, unknown.

Passage IDs: `source:review_id:field:chunk`, e.g. `brightdata:59978917:cons:0`, `kaggle_186553:pros:0`. Cite passages by this ID.

## Usage
```python
from retrieval.search import load_index, semantic_search, hybrid_search

index = load_index("indexes/brightdata_eval")   # load once at start-up
hits = semantic_search(index, "complaints about salary", k=5, field="cons")
hits = semantic_search(index, "bad management", k=5, field="cons", filters={"year": 2023})
hits[["passage_id", "text", "score"]]
```
All search functions take the same arguments and return the same table, so switching methods only changes the function name. Default method: `hybrid_search` (chosen on the dev set in A4.2).

## Group filters and privacy (A5) — use this in the app
Use `safe_search` for anything user-facing (API, generation). It filters by employee group and hides
results when fewer than 5 reviews match the filters, so individual reviewers cannot be identified.

```python
from retrieval.search import load_index, safe_search, hybrid_search

demo = load_index("indexes/kaggle_demo")
out = safe_search(demo, "complaints about promotions", field="cons",
                  filters={"job_level": "manager", "year": 2021})
# out = {"suppressed": bool, "group_size": int, "results": DataFrame, "message": str}
if out["suppressed"]:
    print(out["message"])          # show this instead of results
else:
    out["results"][["passage_id", "text", "score"]]

# choose another method: safe_search(demo, query, search_fn=hybrid_search, ...)
```

- Filter keys: `year`, `employment_status` (current/former/unknown), `job_level`; `field` (pros/cons/advice) is passed separately.
- Group size = unique reviews matching `filters`; `field` does not count as a group.
- Do NOT show `group_size` to users: an exact small count can identify people. Show `message` only.
- Reviews without a job title ("Anonymous Employee" or blank, 27% of Deloitte) have `job_level = "unknown"`; they are excluded from level filters, and their level is never inferred.
- The four search functions above do not apply suppression; they are for evaluation (A4) only.

## Evaluation (A3/A4)
- Questions: `eval/qa_questions.csv` (66 questions; `split` = dev/test, stratified by `query_type`; `gold_ids` = relevant passage IDs joined by ";").
- Gold labels (dev): pooled top 10 from 4 methods, labeled blind (`dev_labeling.xlsx`), plus a keyword supplement for questions with < 10 relevant (`dev_supplement.xlsx`); merged in `dev_labels_all.csv`. `dev_pool_sources.csv` records which method found each passage (not opened during labeling).
- Metrics: Recall@5, Recall@10, MRR. Recall is capped: hits@k / min(k, |gold|) (BEIR R_cap@k), so broad questions can reach 1.0.
- Dev results (`dev_results.csv`, 18 answerable questions): hybrid R@5 0.767, MRR 0.894; semantic R@5 0.667, MRR 0.848.
- Gold labels (test, 42 answerable questions): pooled top 5 from 4 methods, labeled blind (`test_labeling.xlsx`); keyword supplement for questions with < 5 relevant, labeled until 5 relevant / 40 rows / all hits (`test_supplement.xlsx`); merged in `test_labels_all.csv`.
- Test was run once after the method was fixed on dev (`results_at5.csv`, Recall@5 and MRR@5 for dev and test):

| method | R@5 dev | R@5 test | MRR@5 dev | MRR@5 test |
|---|---|---|---|---|
| hybrid | 0.767 | 0.658 | 0.894 | 0.779 |
| bm25_stem | 0.644 | 0.629 | 0.769 | 0.723 |
| bm25 | 0.522 | 0.548 | 0.685 | 0.673 |
| semantic | 0.667 | 0.507 | 0.833 | 0.674 |

- Test: hybrid beats semantic on 17 vs 1 questions (sign test p < 0.001); hybrid vs bm25_stem 10 vs 8 (p = 0.82, no significant difference). Semantic is weakest on acronym questions (R@5 0.289).
- Use `hybrid_search` as the default in B4 and the API.
- `QUERY_WORDS` in `search.py` is shared with B4 (import `QUERY_STEMS` / `tokenize_stem(question, is_query=True)`).
- `eval/dev_questions_for_b4.csv`: dev questions for B4 generation (A6).

## Generation evaluation (A6) and final tables (A7)
- B4 outputs (`generate_cited_answer`, hybrid, k=5, `indexes/brightdata_eval`), produced by Part B: `eval/dev_generation_v1.csv` (before B4 fix), `eval/dev_generation.csv` (final B4), `eval/test_generation.csv` (final B4, run once). Questions sent to B4: `eval/dev_questions_for_b4.csv`, `eval/test_questions_for_b4.csv`.
- B4's retrieved passages match our hybrid top 5 for every question (dev 20/20, test 46/46), so citations are judged against the gold labels.
- Metrics: outcome per question (correct answer / false refusal / correct refusal / missed refusal); citation precision = cited ∩ gold / cited; citation recall = cited ∩ gold / gold among the 5 passages shown to Qwen; answers ≤ 3 words.
- Test (final B4): 23 of 42 answerable questions answered, 19 false refusals (45%; 16 with gold in the top 5 → generation-side); 3 of 4 unanswerable questions refused; citation precision 0.738, citation recall 0.632.
- Final tables (`eval/tables/`): `a7_retrieval_overall.csv` (Recall@5 / MRR@5, dev vs test), `a7_test_by_type.csv` (test Recall@5 by query type), `a7_generation.csv` (dev v1 / dev v2 / test).

Rebuild an index:
```python
from retrieval.build_index import build_index

build_index("data/processed/brightdata_recent_clean_reviews.csv", "indexes/brightdata_eval", id_prefix="brightdata:")
build_index("data/processed/kaggle_reviews_test.csv", "indexes/kaggle_demo", firm="Deloitte")
```

## Dependencies
`pandas`, `numpy`, `pyarrow`, `sentence-transformers`, `rank-bm25`, `scikit-learn`, `nltk`
