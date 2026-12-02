"""Evidence-grounded cited answer generation for Heard (B4)."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from functools import lru_cache
from typing import Callable, Mapping, Optional


BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REFUSAL = "I don't have enough evidence in the retrieved employee feedback to answer that question."
_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
_MIN_QUOTE_LENGTH = 20
_COVERAGE_REQUEST_STEMS = {"describ", "appreci", "post", "receiv"}
_QUOTE_CONCEPTS = (
    (
        r"\bvisa sponsorship\b|\bsponsor\w*\b.{0,30}\b(?:visa|work permit)\b",
        r"\b(?:visa|work permit|work authorization)\b.{0,45}\bsponsor\w*\b"
        r"|\bsponsor\w*\b.{0,45}\b(?:visa|work permit|work authorization)\b",
    ),
    (r"\b401\s*\(?\s*k\b", r"\b401\s*\(?\s*k\b"),
    (
        r"\bperformance appraisal\w*\b",
        r"\b(?:performance (?:appraisal|review|evaluation|assessment)s?"
        r"|annual (?:appraisal|review|evaluation|assessment)s?)\b",
    ),
)
_BARE_POLAR_ANSWER = re.compile(r"\s*(?:yes|no|yeah|nope|yep)\s*[.!?]*\s*", re.I)
_NUMBER = re.compile(
    r"(?<!\w)[ \t]*(?P<currency>[$€£])?[ \t]*"
    r"(?P<value>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:[ \t]*(?P<scale>thousand|million|billion)\b)?"
    r"(?:[ \t]*(?P<percent>%|percent\b))?(?!\w)",
    re.I,
)
_NUMBER_SCALES = {"thousand": 1000, "million": 1000000, "billion": 1000000000}


def _refuse(detail: str, retrieved_ids: list[str]) -> dict:
    return {
        "answer": DEFAULT_REFUSAL,
        "citations": [],
        "refused": True,
        "reason": "no_evidence",
        "refusal_detail": detail,
        "retrieved_ids": retrieved_ids,
    }


def _numeric_claims(text: str) -> set:
    return {
        (
            Decimal(match["value"].replace(",", "")) * _NUMBER_SCALES.get(
                (match["scale"] or "").lower(), 1
            ),
            match["currency"],
            bool(match["percent"]),
        )
        for match in _NUMBER.finditer(text)
    }


class LocalQwenGenerator:
    """Lazy, CPU-only generator using the same base model as B2, without its ABSA adapter."""

    def __init__(self, model_id: str = BASE_MODEL_ID):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map=None,
        ).to("cpu")
        self.model.eval()

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cpu")
        with self._torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def _default_generator() -> LocalQwenGenerator:
    """Load one model per application process rather than once per question."""
    return LocalQwenGenerator()


def _clean_results(results, min_results: int):
    """Keep only usable evidence rows and deduplicate passage IDs."""
    required = {"passage_id", "text"}
    if results is None or not required.issubset(results.columns):
        return None
    cleaned = results.copy()
    cleaned["passage_id"] = cleaned["passage_id"].fillna("").astype(str).str.strip()
    cleaned["text"] = cleaned["text"].fillna("").astype(str).str.strip()
    cleaned = cleaned[(cleaned["passage_id"] != "") & (cleaned["text"] != "")]
    cleaned = cleaned.drop_duplicates(subset="passage_id", keep="first")
    return cleaned if len(cleaned) >= min_results else None


def _parse_model_output(raw: str) -> tuple[str, list[str]]:
    """Accept the requested JSON format, with a conservative plain-text fallback."""
    candidate = raw.strip()
    match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
    if match:
        try:
            payload = json.loads(match.group(0))
            answer = str(payload.get("answer", "")).strip()
            citations = payload.get("citations", payload.get("citation", []))
            if not isinstance(citations, list):
                citations = []
            normalized = []
            for citation in citations:
                if isinstance(citation, str):
                    value = citation.strip()
                    if value:
                        normalized.append(value)
                    continue
                if isinstance(citation, Mapping):
                    # Small instruction models sometimes return citation objects.
                    # Prefer an exact passage_id, then recover bracketed IDs from
                    # any string value such as {"text": "[source:id:cons:0]"}.
                    exact = citation.get("passage_id")
                    if isinstance(exact, str) and exact.strip():
                        normalized.append(exact.strip())
                    for value in citation.values():
                        if isinstance(value, str):
                            normalized.extend(c.strip() for c in _CITATION_RE.findall(value))
            return answer, normalized
        except json.JSONDecodeError:
            pass
    return candidate, [c.strip() for c in _CITATION_RE.findall(candidate)]


def generate_cited_answer(
    index,
    question: str,
    *,
    search_method: str = "hybrid",
    k: int = 5,
    field: Optional[str] = None,
    filters: Optional[Mapping[str, object]] = None,
    min_evidence: int = 2,
    generator: Optional[Callable[[str, str], str]] = None,
    safe_search_fn=None,
    semantic_search_fn=None,
    hybrid_search_fn=None,
) -> dict:
    """Retrieve safely, answer from evidence, validate citations, or refuse.

    Search functions may be injected for tests. In the application they default to
    A's retrieval.search implementation.
    """
    if not question or not question.strip():
        return _refuse("empty_question", [])

    if safe_search_fn is None:
        from retrieval.search import hybrid_search, safe_search, semantic_search

        safe_search_fn = safe_search
        semantic_search_fn = semantic_search
        hybrid_search_fn = hybrid_search

    methods = {
        "semantic": semantic_search_fn,
        "hybrid": hybrid_search_fn,
    }
    if search_method not in methods:
        raise ValueError("search_method must be 'semantic' or 'hybrid'")

    retrieved = safe_search_fn(
        index,
        question,
        search_fn=methods[search_method],
        k=k,
        field=field,
        filters=dict(filters or {}),
    )
    if retrieved.get("suppressed", False):
        return {
            "answer": str(retrieved.get("message") or DEFAULT_REFUSAL),
            "citations": [],
            "refused": True,
            "reason": "suppressed",
            "refusal_detail": "privacy_suppression",
            "retrieved_ids": [],
        }

    results = retrieved.get("results")
    retrieved_ids = (
        results["passage_id"].dropna().astype(str).tolist()
        if results is not None and "passage_id" in results.columns
        else []
    )
    evidence = _clean_results(results, min_evidence)
    if evidence is None:
        return _refuse("insufficient_passages", retrieved_ids)

    from retrieval.search import tokenize_stem

    question_topics = {
        stem for stem in tokenize_stem(question, is_query=True)
        if stem not in _COVERAGE_REQUEST_STEMS and not re.fullmatch(r"[0-9]{4}", stem)
    }
    matched_topics = {
        row.passage_id: question_topics.intersection(tokenize_stem(row.text))
        for row in evidence[["passage_id", "text"]].itertuples(index=False)
    }
    min_topics = (len(question_topics) + 1) // 2
    coverage_low = len(set().union(*matched_topics.values())) < min_topics

    evidence_lines = [
        f"[{row.passage_id}] {row.text}"
        for row in evidence[["passage_id", "text"]].itertuples(index=False)
    ]
    system_prompt = (
        "You answer HR questions using only the supplied employee-feedback passages. "
        "Do not use outside knowledge or infer facts not supported by the passages. "
        "Every fact and number must come from the passages you cite. "
        "If the cited passages do not support an answer, refuse. "
        "Even for yes/no questions, use 1-3 sentences summarizing what employees actually said. "
        "Do not mention passage IDs or prompt instructions in the answer text. "
        "Return one strict JSON object with exactly "
        "two keys: answer and citations. citations must be a JSON list of strings copied "
        "character-for-character from the Allowed passage IDs supplied by the user. Never "
        "invent, shorten, reformat, or explain an ID, and never return citation objects. "
        "If the evidence is insufficient, return an empty answer and "
        "an empty citations list. Do not reveal reviewer identities or group sizes."
    )
    allowed_lines = "\n".join(f"- {pid}" for pid in evidence["passage_id"])
    user_prompt = (
        "Question:\n" + question.strip()
        + "\n\nAllowed passage IDs (citations may contain only exact strings from this list):\n"
        + allowed_lines
        + "\n\nEvidence:\n"
        + "\n".join(evidence_lines)
    )
    allowed = set(evidence["passage_id"])
    generate = generator or _default_generator()
    if coverage_low:
        fallback_reason = "retrieval_topic_coverage"
    else:
        answer, proposed = _parse_model_output(generate(system_prompt, user_prompt))
        fallback_reason = (
            "bare_yes_no_after_retry"
            if _BARE_POLAR_ANSWER.fullmatch(_CITATION_RE.sub("", answer))
            else None
        )
    if fallback_reason:
        quote_prompt = (
            "Find one exact, contiguous quote from an employee passage that directly "
            "answers the specific question. A related topic is insufficient. For a "
            "yes/no question the quote must state a concrete fact that supports yes "
            "or no. Lack of mention is not evidence of no. If no passage directly "
            "answers, return an empty answer and empty citations. Return JSON with "
            "answer containing only the verbatim quote and citations containing "
            "only its exact passage ID. Do not use outside knowledge."
        )
        raw_quote = generate(quote_prompt, user_prompt).strip()
        if raw_quote.startswith(("{", "```")):
            quote, quote_ids = _parse_model_output(raw_quote)
            if len(quote_ids) != 1:
                return _refuse(f"{fallback_reason}:missing_quote_or_id", retrieved_ids)
        else:
            prefixed = re.fullmatch(r"\[([^\]\n]+)\](?:\s+(.*))?", raw_quote, re.S)
            if prefixed and prefixed[1] in allowed:
                quote_ids = [prefixed[1]]
                quote = re.sub(r"\s*\[citation-id=[^\]\n]+\]\s*$", "", prefixed[2] or "")
            else:
                quote_ids = []
                quote = raw_quote
                if prefixed and prefixed[2] is None:
                    quote = prefixed[1]
        quote = quote.strip()
        if len(quote) < _MIN_QUOTE_LENGTH or _BARE_POLAR_ANSWER.fullmatch(quote):
            return _refuse(f"{fallback_reason}:missing_quote_or_id", retrieved_ids)
        passages = evidence.set_index("passage_id")["text"]
        matches = [
            (pid, match[0])
            for pid in (quote_ids or passages.index)
            if pid in allowed
            and (match := re.search(re.escape(quote), passages[pid], re.I))
        ]
        if len(matches) != 1:
            return _refuse(f"{fallback_reason}:quote_not_unique_or_verbatim", retrieved_ids)
        passage_id, quote = matches[0]
        if any(
            re.search(query_pattern, question, re.I)
            and not re.search(evidence_pattern, quote, re.I)
            for query_pattern, evidence_pattern in _QUOTE_CONCEPTS
        ):
            return _refuse("quote_missing_key_concept", retrieved_ids)
        verdict = generate(
            "Does the quote alone directly answer the question? Reply YES only if "
            "it explicitly addresses the specific subject and supports the answer. "
            "A broader or merely related topic is insufficient. Reply NO if unsure. "
            "Reply with only YES or NO.",
            "Question: " + question.strip() + "\nQuote: " + quote,
        )
        if not re.fullmatch(r"yes[.!]?", verdict.strip(), re.I):
            return _refuse(f"{fallback_reason}:quote_relevance_unconfirmed", retrieved_ids)
        summary = generate(
            "Summarize what the employee reported in 1 to 3 sentences, using only "
            "the quote. For a yes/no question, explain the concrete evidence instead "
            "of just saying yes or no. Preserve the meaning and scope of the quote. "
            "Do not add facts or numbers. Return only the summary as plain text.",
            "Question: " + question.strip() + "\nQuote: " + quote,
        ).strip()
        sentences = re.split(r"(?<=[.!?])\s+", summary)
        if (
            not summary or len(sentences) > 3
            or not re.search(r"[.!?]$", summary)
            or _BARE_POLAR_ANSWER.fullmatch(summary)
            or summary.casefold() == quote.casefold()
        ):
            return _refuse("quote_summary_invalid", retrieved_ids)
        if not _numeric_claims(summary) <= _numeric_claims(quote):
            return _refuse("unsupported_numeric_claim", retrieved_ids)
        verdict = generate(
            "Does the proposed summary answer the question and preserve the quote's "
            "meaning without adding facts, reversing its meaning, or generalizing "
            "beyond the quote? Reply only YES or NO. Reply NO if unsure.",
            "Question: " + question.strip() + "\nQuote: " + quote + "\nSummary: " + summary,
        )
        if not re.fullmatch(r"yes[.!]?", verdict.strip(), re.I):
            return _refuse("quote_summary_support_unconfirmed", retrieved_ids)
        return {
            "answer": summary, "citations": [passage_id], "refused": False,
            "reason": None, "refusal_detail": None, "retrieved_ids": retrieved_ids,
        }

    allowed_by_casefold = {}
    for passage_id in allowed:
        allowed_by_casefold.setdefault(passage_id.casefold(), []).append(passage_id)
    evidence_text = {
        row.passage_id: row.text.casefold()
        for row in evidence[["passage_id", "text"]].itertuples(index=False)
    }
    citations = []
    for proposed_id in proposed:
        if proposed_id in allowed:
            resolved = proposed_id
        else:
            matches = allowed_by_casefold.get(proposed_id.casefold(), [])
            resolved = matches[0] if len(matches) == 1 else None
            # Qwen 0.5B sometimes copies a supporting quotation instead of its
            # passage ID. Accept it only when a sufficiently long exact quote
            # occurs in exactly one of the passages from this retrieval call.
            if resolved is None and len(proposed_id.strip()) >= _MIN_QUOTE_LENGTH:
                quote = proposed_id.strip().casefold()
                quote_matches = [
                    passage_id
                    for passage_id, text in evidence_text.items()
                    if quote in text
                ]
                resolved = quote_matches[0] if len(quote_matches) == 1 else None
        if resolved and resolved not in citations:
            citations.append(resolved)
    cited_topics = set().union(*(matched_topics[pid] for pid in citations))
    if not answer:
        return _refuse("empty_model_answer", retrieved_ids)
    if not citations:
        return _refuse("no_valid_citations", retrieved_ids)
    if len(cited_topics) < min_topics:
        return _refuse("citation_topic_coverage", retrieved_ids)

    # Strip hallucinated bracket citations from the visible answer.
    answer = _CITATION_RE.sub(lambda m: m.group(0) if m.group(1) in allowed else "", answer)
    answer_text = _CITATION_RE.sub(
        lambda m: "" if m.group(1) in allowed else m.group(0), answer
    ).strip()
    cited_numbers = set().union(*(_numeric_claims(evidence_text[pid]) for pid in citations))
    if not answer_text:
        return _refuse("empty_model_answer", retrieved_ids)
    if _BARE_POLAR_ANSWER.fullmatch(answer_text):
        return _refuse("bare_yes_no_after_retry", retrieved_ids)
    if not _numeric_claims(answer_text) <= cited_numbers:
        return _refuse("unsupported_numeric_claim", retrieved_ids)
    return {
        "answer": answer.strip(), "citations": citations, "refused": False,
        "reason": None, "refusal_detail": None, "retrieved_ids": retrieved_ids,
    }
