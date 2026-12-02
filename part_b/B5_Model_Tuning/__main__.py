"""Command-line entry point for B5 classification and leadership summaries."""

import argparse
import json
from pathlib import Path


ADAPTER = Path(__file__).resolve().with_name("lora_v2")
ASPECTS = (
    "work_life_balance", "culture_values", "diversity_inclusion",
    "career_opp", "comp_benefits", "senior_mgmt",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    classify = actions.add_parser("classify", help="Classify one aspect with LoRA v2")
    classify.add_argument("--aspect", required=True, choices=ASPECTS)
    classify.add_argument("--review", required=True)
    summary = actions.add_parser("summary", help="Summarize evidence retrieved through A5")
    summary.add_argument("--index", default="indexes/kaggle_demo")
    summary.add_argument("--topic", required=True)
    summary.add_argument("--year", type=int)
    summary.add_argument("--job-level")
    summary.add_argument("--employment-status", choices=("current", "former", "unknown"))
    summary.add_argument("--field", choices=("pros", "cons", "advice"))
    args = parser.parse_args()

    if args.action == "classify":
        from part_b.B2_LoRA_Fine_Tuning.inference import SentimentPredictor

        result = SentimentPredictor(str(ADAPTER)).predict(args.aspect, args.review)
    else:
        from retrieval.search import load_index
        from .leadership_summary import generate_leadership_summary

        filters = {key: getattr(args, key) for key in ("year", "job_level", "employment_status")
                   if getattr(args, key) is not None}
        result = generate_leadership_summary(
            load_index(args.index), args.topic, filters=filters, field=args.field,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
