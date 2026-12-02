# B5 Model Tuning and Leadership Summaries

## Repository Contents

| File | Purpose |
| --- | --- |
| `__main__.py` | Runtime entry point for the `classify` and `summary` commands |
| `leadership_summary.py` | Summary function for callers with an A5 index |
| `lora_v2/` | Final classification adapter and tokenizer |
| `B5_LoRA_v2_X2.ipynb` | Colab training and holdout evaluation for v2 |

## Run B5

From the repository root, use a Python environment with the B2 inference, A5 retrieval, and B4 generation dependencies installed. The summary command defaults to `indexes/kaggle_demo`. Use `--index` to select a different prepared index.

```bash
python -m part_b.B5_Model_Tuning classify --aspect comp_benefits --review "The pay is excellent."
python -m part_b.B5_Model_Tuning summary --topic "promotion opportunities" --field cons
```

The classification command loads LoRA v2 with Qwen. The summary command uses A5 retrieval and B4 generation. Its JSON output contains the summary, supporting citation IDs, and refusal status.

## Reproduce LoRA v2 Training

Open `B5_LoRA_v2_X2.ipynb` in Colab and enable a GPU. When prompted, upload `X2_B5_Train_Test_Split.xlsx` and `B2_adapter_for_B3.zip` together. Obtain these inputs from the project team. The workbook records the fixed review-level split, and the ZIP supplies the B2 v1 adapter. The notebook exports `B5_LoRA_v2_Results.zip` with the trained adapter, split manifest, predictions, and metrics.

Keep the review-text workbook and detailed experiment output in the team's local project files. The notebook in this directory has cleared cell outputs.

## Final classification model

Use LoRA v2 with Qwen2.5-0.5B-Instruct. It continues v1 training on 368 human-labeled X2 training pairs. On the same 92 X2 holdout pairs, accuracy rose from 56.52% to 78.26% and Macro-F1 from 0.4873 to 0.5459. V2 correctly classified 0 of the 9 neutral pairs, compared with 3 for v1. The holdout comparison is exploratory because X2 informed earlier experiments.

V2 never predicted neutral on this holdout. The X2 training split contained only 37 neutral pairs out of 368, which may have contributed to this result. The experiment did not isolate the cause. See [B6](../B6_Final_Tagging_Results/README.md) for the class breakdown.

For the FastAPI workbench, run from the repository root and set:

```bash
export HEARD_ADAPTER_PATH=part_b/B5_Model_Tuning/lora_v2
```

Start or restart the workbench with that setting. The directory contains the v2 weights and the matching base-model tokenizer files required by the workbench classifier.

## Leadership summaries

Call the B5 module from the repository root after installing the retrieval and B4 dependencies and preparing the A5 index:

```python
from retrieval.search import load_index
from part_b.B5_Model_Tuning.leadership_summary import generate_leadership_summary

index = load_index("indexes/kaggle_demo")
result = generate_leadership_summary(
    index, "promotion opportunities",
    filters={"job_level": "manager", "year": 2021},
    field="cons",
)
```

The function returns summary, citations, refused, and reason. A5 applies its unique-review group threshold before generation. B4 checks evidence relevance and citation IDs. The summary describes retrieved evidence and should not be used to estimate prevalence across the full employee group. The classifier uses v2 and the summary uses the B4 text generator.

A5 source: origin/zirou-retrieval at f4699969f7048381054c95d47399cc94cacc1d49. The FastAPI adapter override is available on origin/heard-fastapi.
