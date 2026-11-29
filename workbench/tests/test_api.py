"""API contract tests using mocked team modules: no model downloads required."""
from __future__ import annotations

import sys
from types import ModuleType

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from workbench import api


@pytest.fixture
def client(monkeypatch):
    passages = pd.DataFrame([
        {"passage_id": "kaggle_000001:cons:0", "review_id": "kaggle_000001",
         "text": "Employees dislike the pay. Contact: someone@example.com",
         "field": "cons", "firm": "TestCo", "year": 2022,
         "employment_status": "former", "job_level": "analyst",
         "sentiment_label": "negative", "score": 0.88},
        {"passage_id": "kaggle_000002:cons:0", "review_id": "kaggle_000002",
         "text": "Promotion takes years.", "field": "cons", "firm": "TestCo",
         "year": 2023, "employment_status": "former", "job_level": "manager",
         "sentiment_label": "negative", "score": 0.82},
    ])
    index = {"passages": passages, "info": {
        "n_reviews": 2, "n_passages": 2, "dims": 384, "firm": "TestCo"}}
    monkeypatch.setattr(api, "_load_index_or_503", lambda name: index)

    dummy = ModuleType("retrieval.search")
    def safe_search(*args, **kwargs):
        if kwargs.get("filters", {}).get("year") == 2023:
            return {"suppressed": True, "message": "Fewer than 5 reviews match these filters. Results are hidden.",
                    "results": passages.head(0), "group_size": 1}
        return {"suppressed": False, "results": passages.head(1), "message": "", "group_size": 250}
    dummy.safe_search = safe_search
    dummy.semantic_search = lambda *a, **kw: passages.head(1)
    dummy.hybrid_search = lambda *a, **kw: passages.head(1)
    monkeypatch.setitem(sys.modules, "retrieval.search", dummy)

    gen = ModuleType("part_b.B4_Cited_Answer_Generation.cited_answer")
    def cited_answer(*args, **kwargs):
        if kwargs.get("filters", {}).get("year") == 2023:
            return {"refused": True, "reason": "suppressed",
                    "answer": "Results hidden for privacy.", "citations": []}
        return {"refused": False, "reason": None, "answer": "Pay concerns were raised.",
                "citations": ["kaggle_000001:cons:0"]}
    gen.generate_cited_answer = cited_answer
    monkeypatch.setitem(sys.modules, "part_b.B4_Cited_Answer_Generation.cited_answer", gen)
    return TestClient(api.app)


def test_homepage_and_health(client):
    result = client.get("/")
    assert result.status_code == 200
    assert "Heard" in result.text
    assert client.get("/api/health").status_code == 200
    assert client.get("/docs").status_code == 200


def test_search_redacts_emails_and_hides_internal_count(client):
    response = client.post("/api/search", json={"query": "pay concerns", "index": "kaggle_demo"})
    assert response.status_code == 200
    data = response.json()
    assert not data["suppressed"] and len(data["hits"]) == 1
    assert "[email redacted]" in data["hits"][0]["text"]
    assert "someone@example.com" not in response.text
    assert "group_size" not in response.text
    assert data["hits"][0]["review_id"] == "kaggle_000001"


def test_suppression_excludes_hits_and_group_counts(client):
    response = client.post("/api/search", json={
        "query": "promotion", "filters": {"year": 2023}})
    assert response.status_code == 200
    data = response.json()
    assert data["suppressed"] and data["hits"] == []
    assert "group_size" not in response.text
    assert '"group_size":1' not in response.text


def test_ask_citations_and_suppression(client):
    success = client.post("/api/ask", json={"question": "Why are employees unhappy with pay?"})
    assert success.status_code == 200
    payload = success.json()
    assert payload["citations"] == ["kaggle_000001:cons:0"]
    assert payload["evidence"][0]["review_id"] == "kaggle_000001"

    suppressed = client.post("/api/ask", json={"question": "Why?", "filters": {"year": 2023}})
    assert suppressed.status_code == 200 and suppressed.json()["refused"]
    assert suppressed.json()["evidence"] == []
    assert "group_size" not in suppressed.text


def test_classifier_unavailable_without_adapter(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_adapter_path", lambda: tmp_path / "missing")
    response = client.post("/api/classify", json={
        "review": "Work is enjoyable", "aspect": "culture_values"})
    assert response.status_code == 503
    assert "adapter missing" in response.json()["detail"].lower()


def test_bad_inputs_rejected(client):
    assert client.post("/api/search", json={"query": "test", "index": "not-a-real-index"}).status_code == 422
    assert client.post("/api/search", json={"query": " "}).status_code == 422
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/classify", json={"review": "test", "aspect": "not_mentioned"}).status_code == 422


def test_filter_options(client):
    response = client.get("/api/filters?index=kaggle_demo")
    assert response.status_code == 200
    assert response.json()["years"] == [2022, 2023]
    assert response.json()["job_levels"] == ["analyst", "manager"]


def test_default_search_method_is_hybrid(client):
    search_module = sys.modules["retrieval.search"]
    original = search_module.safe_search
    observed = []
    def capture(*args, **kwargs):
        observed.append(kwargs.get("search_fn"))
        return original(*args, **kwargs)
    search_module.safe_search = capture
    result = client.post("/api/search", json={"query": "salary complaints"})
    assert result.status_code == 200
    assert observed == [search_module.hybrid_search]
    result = client.post("/api/search", json={"query": "salary complaints", "method": "semantic"})
    assert result.status_code == 200
    assert observed[-1] is search_module.semantic_search

def test_default_ask_method_is_hybrid(client):
    gen_module = sys.modules["part_b.B4_Cited_Answer_Generation.cited_answer"]
    original = gen_module.generate_cited_answer
    observed = []
    def capture(*args, **kwargs):
        observed.append(kwargs.get("search_method"))
        return original(*args, **kwargs)
    gen_module.generate_cited_answer = capture
    result = client.post("/api/ask", json={"question": "Why do employees dislike salary?"})
    assert result.status_code == 200
    assert observed == ["hybrid"]
    result = client.post("/api/ask", json={"question": "Why do employees dislike salary?", "method": "semantic"})
    assert result.status_code == 200
    assert observed[-1] == "semantic"
