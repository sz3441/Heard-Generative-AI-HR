"""B5 leadership summaries using A5 retrieval and B4 evidence checks."""

from functools import lru_cache

from part_b.B4_Cited_Answer_Generation.cited_answer import (
    LocalQwenGenerator,
    generate_cited_answer,
)


@lru_cache(maxsize=1)
def _generator():
    return LocalQwenGenerator()


def generate_leadership_summary(index, topic, *, filters=None, field=None,
                                k=8, generator=None, **retrieval_hooks):
    """Summarize the requested topic using the existing safe retrieval path."""
    def summarize(system_prompt, user_prompt):
        instructions = (
            " Write a brief leadership summary for the requested topic. "
            "Describe recurring issues or strengths only when multiple supplied "
            "passages support them. Qualify isolated observations. Avoid "
            "percentages, prevalence claims, personal details, and verbatim quotes."
        )
        return (generator or _generator())(system_prompt + instructions, user_prompt)

    result = generate_cited_answer(
        index, topic, filters=filters, field=field, k=k,
        search_method="hybrid", generator=summarize, **retrieval_hooks,
    )
    return {
        "summary": result["answer"],
        "citations": result["citations"],
        "refused": result["refused"],
        "reason": result["reason"],
    }
