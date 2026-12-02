# Part B Local Models and Grounded Generation

| Step | Deliverable |
| --- | --- |
| B1 | [Weak-label training data preparation](B1_Preparing_Data/) |
| B2 | [LoRA v1 training and inference](B2_LoRA_Fine_Tuning/) |
| B3 | [Base Qwen and LoRA v1 evaluation](B3_Classification_Evaluation/README.md) |
| B4 | [Cited answers and refusal](B4_Cited_Answer_Generation/README.md) |
| B5 | [LoRA v2 and leadership summaries](B5_Model_Tuning/README.md) |
| B6 | [Final tagging results](B6_Final_Tagging_Results/README.md) |

## Integration Handoff

Use the B5 adapter for sentiment classification. From the repository root, set this variable in the FastAPI workbench environment, then start or restart the server:

```bash
export HEARD_ADAPTER_PATH=part_b/B5_Model_Tuning/lora_v2
```

Pass the review text and target aspect to the classifier. Keep the review ID with the request and response for joining results. B6 documents the neutral-class limitation. For leadership summaries, call B5's summary function with the A5 index, topic, and optional filters. It uses A5 small-group suppression and B4 citation checks. See the B5 README for a local command-line smoke test and a Python example.

## B4 Quick Check

From the repository root:

```bash
pip install -r part_b/B4_Cited_Answer_Generation/requirements-dev.txt
python -m pytest -p no:debugging -q part_b/B4_Cited_Answer_Generation/test_cited_answer.py
```
