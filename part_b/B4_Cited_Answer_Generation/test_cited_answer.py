import pandas as pd

try:
    # Normal pytest collection: this directory is a Python package.
    from .cited_answer import DEFAULT_REFUSAL, generate_cited_answer
except ImportError:
    # Also support running this file directly from the B4 directory.
    from cited_answer import DEFAULT_REFUSAL, generate_cited_answer


PASSAGES = pd.DataFrame(
    [
        {"passage_id": "p:1", "text": "Promotion criteria are unclear."},
        {"passage_id": "p:2", "text": "Career progression feels slow."},
    ]
)


def _safe(payload):
    def call(*args, **kwargs):
        return payload
    return call


def test_suppression_uses_safe_search_message():
    out = generate_cited_answer(
        object(), "why?", safe_search_fn=_safe(
            {"suppressed": True, "results": PASSAGES, "message": "Privacy refusal."}
        ), semantic_search_fn=object(), hybrid_search_fn=object()
    )
    assert out == {"answer": "Privacy refusal.", "citations": [], "refused": True, "reason": "suppressed", "retrieved_ids": [], "refusal_detail": "privacy_suppression"}


def test_invalid_citations_are_filtered():
    out = generate_cited_answer(
        object(), "why?", safe_search_fn=_safe(
            {"suppressed": False, "results": PASSAGES, "message": ""}
        ), semantic_search_fn=object(), hybrid_search_fn=object(),
        generator=lambda *_: '{"answer":"Promotion is unclear.","citations":["p:1","fake"]}',
    )
    assert out["citations"] == ["p:1"]
    assert not out["refused"]
    assert out["reason"] is None


def test_no_valid_citation_refuses():
    out = generate_cited_answer(
        object(), "why?", safe_search_fn=_safe(
            {"suppressed": False, "results": PASSAGES, "message": ""}
        ), semantic_search_fn=object(), hybrid_search_fn=object(),
        generator=lambda *_: '{"answer":"Unsupported.","citations":["fake"]}',
    )
    assert out == {"answer": DEFAULT_REFUSAL, "citations": [], "refused": True, "reason": "no_evidence", "retrieved_ids": ["p:1", "p:2"], "refusal_detail": "no_valid_citations"}


def test_qwen_style_citation_objects_are_normalized():
    raw = (
        '{"answer":"Promotion criteria are unclear.","citations":['
        '{"id":"p","text":"[p:1]"},{"passage_id":"p:2"}]}'
    )
    out = generate_cited_answer(
        object(), "why?", safe_search_fn=_safe(
            {"suppressed": False, "results": PASSAGES, "message": ""}
        ), semantic_search_fn=object(), hybrid_search_fn=object(),
        generator=lambda *_: raw,
    )
    assert out["citations"] == ["p:1", "p:2"]
    assert not out["refused"]


def test_qwen_singular_citation_key_is_accepted():
    out = generate_cited_answer(
        object(), "why?", safe_search_fn=_safe(
            {"suppressed": False, "results": PASSAGES, "message": ""}
        ), semantic_search_fn=object(), hybrid_search_fn=object(),
        generator=lambda *_: '{"answer":"Supported.","citation":["p:1"]}',
    )
    assert out["citations"] == ["p:1"]
    assert not out["refused"]


def test_citation_case_is_restored_only_from_allowed_ids():
    out = generate_cited_answer(
        object(), "why?", safe_search_fn=_safe(
            {"suppressed": False, "results": PASSAGES, "message": ""}
        ), semantic_search_fn=object(), hybrid_search_fn=object(),
        generator=lambda *_: '{"answer":"Supported.","citation":["P:1"]}',
    )
    assert out["citations"] == ["p:1"]
    assert not out["refused"]


def test_unique_exact_quote_is_mapped_to_passage_id():
    out = generate_cited_answer(
        object(), "why?", safe_search_fn=_safe(
            {"suppressed": False, "results": PASSAGES, "message": ""}
        ), semantic_search_fn=object(), hybrid_search_fn=object(),
        generator=lambda *_: (
            '{"answer":"Supported.",'
            '"citation":["Promotion criteria are unclear."]}'
        ),
    )
    assert out["citations"] == ["p:1"]
    assert not out["refused"]


def test_short_or_nonmatching_quote_is_rejected():
    for citation in ("Promotion", "A claim not found in any retrieved passage"):
        out = generate_cited_answer(
            object(), "why?", safe_search_fn=_safe(
                {"suppressed": False, "results": PASSAGES, "message": ""}
            ), semantic_search_fn=object(), hybrid_search_fn=object(),
            generator=lambda *_, value=citation: (
                '{"answer":"Unsupported.","citation":' + repr([value]).replace("'", '"') + '}'
            ),
        )
        assert out == {"answer": DEFAULT_REFUSAL, "citations": [], "refused": True, "reason": "no_evidence", "retrieved_ids": ["p:1", "p:2"], "refusal_detail": "no_valid_citations"}


def test_insufficient_evidence_refuses_without_calling_generator():
    called = False

    def generator(*args):
        nonlocal called
        called = True
        return "should not run"

    out = generate_cited_answer(
        object(), "why?", safe_search_fn=_safe(
            {"suppressed": False, "results": PASSAGES.head(1), "message": ""}
        ), semantic_search_fn=object(), hybrid_search_fn=object(), generator=generator,
    )
    assert out == {"answer": DEFAULT_REFUSAL, "citations": [], "refused": True, "reason": "no_evidence", "retrieved_ids": ["p:1"], "refusal_detail": "insufficient_passages"}
    assert not called


def test_search_method_is_passed_to_safe_search():
    semantic = object()
    hybrid = object()
    observed = {}

    def safe(*args, **kwargs):
        observed.update(kwargs)
        return {"suppressed": False, "results": PASSAGES, "message": ""}

    generate_cited_answer(
        object(), "why?", safe_search_fn=safe,
        semantic_search_fn=semantic, hybrid_search_fn=hybrid,
        generator=lambda *_: '{"answer":"Supported.","citations":["p:1"]}',
    )
    assert observed["search_fn"] is hybrid


def test_hr_acronym_is_kept_in_topic_coverage():
    def generator(*args):
        return '{"answer":"","citations":[]}'

    out = generate_cited_answer(
        object(), "What do unhappy employees report about HR?",
        safe_search_fn=_safe({"suppressed": False, "results": PASSAGES, "message": ""}),
        generator=generator,
    )
    assert out["refused"] and out["reason"] == "no_evidence"
    assert out["retrieved_ids"] == ["p:1", "p:2"]


def test_coverage_ignores_year_and_request_stems():
    passages = PASSAGES.assign(text=["Employees get discounts.", "Benefits vary."])
    out = generate_cited_answer(
        object(), "Describe discounts received and appreciated in posts from 2022.",
        filters={"year": 2022},
        safe_search_fn=_safe({"suppressed": False, "results": passages, "message": ""}),
        generator=lambda *_: '{"answer":"Employees get discounts.","citations":["p:1"]}',
    )
    assert out["reason"] is None
    assert out["retrieved_ids"] == ["p:1", "p:2"]


def test_unrelated_retrieval_refuses_before_generation():
    def generator(*args):
        return '{"answer":"Neptune has an orbital period of 165 years.","citations":["p:1"]}'

    passages = PASSAGES.assign(text=["The probation period is long.", PASSAGES.iloc[1]["text"]])
    out = generate_cited_answer(
        object(), "What is the orbital period of Neptune?",
        safe_search_fn=_safe({"suppressed": False, "results": passages, "message": ""}),
        generator=generator,
    )
    assert out["refused"] and out["reason"] == "no_evidence"


def test_valid_id_for_unrelated_passage_is_not_enough():
    out = generate_cited_answer(
        object(), "What are the promotion criteria?",
        safe_search_fn=_safe({"suppressed": False, "results": PASSAGES, "message": ""}),
        generator=lambda *_: '{"answer":"Promotion criteria are unclear.","citations":["p:2"]}',
    )
    assert out["refused"] and out["reason"] == "no_evidence"


def test_numeric_claims_must_match_cited_evidence():
    passages = PASSAGES.assign(text=["Training cost $1,000,000.", "Training cost $2 million."])
    safe = _safe({"suppressed": False, "results": passages, "message": ""})
    for amount, expected in (("$1 million", None), ("$2 million", "no_evidence"),
                             ("10%", "no_evidence")):
        out = generate_cited_answer(
            object(), "What did training cost?", safe_search_fn=safe,
            generator=lambda *_: f'{{"answer":"Training cost {amount}.","citations":["p:1"]}}',
        )
        assert out["reason"] == expected


def test_bare_yes_or_no_is_retried_once_with_same_evidence():
    for retry_answer, expected in (("Promotion criteria are unclear.", None),
                                   ("Employees describe unclear promotion criteria.", "no_evidence"),
                                   ("No.", "no_evidence")):
        prompts = []

        def generator(system, user):
            if system.startswith(("Does the quote alone", "Does the proposed summary")):
                return "YES"
            if system.startswith("Summarize what the employee"):
                return "An employee reports that the promotion criteria lack clarity."
            prompts.append(user)
            answer = "Yes." if len(prompts) == 1 else retry_answer
            return f'{{"answer":"{answer}","citations":["p:1"]}}'

        out = generate_cited_answer(
            object(), "Are promotion criteria clear?",
            safe_search_fn=_safe({"suppressed": False, "results": PASSAGES, "message": ""}),
            generator=generator,
        )
        assert len(prompts) == 2 and prompts[0] == prompts[1]
        assert out["reason"] == expected


def test_low_topic_coverage_accepts_both_quote_formats():
    for raw in ("[p:1] Promotion criteria are unclear.", "Promotion criteria are unclear."):
        def generator(system, user):
            if system.startswith(("Does the quote alone", "Does the proposed summary")):
                return "YES"
            if system.startswith("Summarize what the employee"):
                assert user.endswith("Quote: Promotion criteria are unclear.")
                return "An employee reports that the promotion criteria lack clarity."
            return raw

        out = generate_cited_answer(
            object(), "How do employees describe advancement?",
            safe_search_fn=_safe({"suppressed": False, "results": PASSAGES, "message": ""}),
            generator=generator,
        )
        assert out["answer"] == "An employee reports that the promotion criteria lack clarity."
        assert out["citations"] == ["p:1"]


def test_verified_quote_still_requires_relevance():
    out = generate_cited_answer(
        object(), "Are employees satisfied with their office location?",
        safe_search_fn=_safe({"suppressed": False, "results": PASSAGES, "message": ""}),
        generator=lambda system, _: (
            "NO" if system.startswith("Does the quote alone")
            else "[p:1] Promotion criteria are unclear."
        ),
    )
    assert out["refused"]
    assert out["refusal_detail"].endswith(":quote_relevance_unconfirmed")


def test_quote_about_internationalization_cannot_answer_visa_sponsorship():
    passages = PASSAGES.assign(text=["The company is trying to become more international.", "Benefits vary."])
    out = generate_cited_answer(
        object(), "Do companies offer visa sponsorship for international employees?",
        safe_search_fn=_safe({"suppressed": False, "results": passages, "message": ""}),
        generator=lambda *_: "[p:1] The company is trying to become more international.",
    )
    assert out["refusal_detail"] == "quote_missing_key_concept"
