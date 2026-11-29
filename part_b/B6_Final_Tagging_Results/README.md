# B6 Final Tagging Results

The final classifier is Qwen2.5-0.5B-Instruct with the B5 LoRA v2 adapter. B5 continued training from v1 on 368 human-labeled X2 pairs. The X2 split was by review ID, which keeps all aspects of each review together.

| Evaluation | Pairs | Model | Correct | Accuracy | Macro-F1 |
| --- | ---: | --- | ---: | ---: | ---: |
| B3 full scored X2 | 460 | Base Qwen | 165 | 35.87% | 0.2883 |
| B3 full scored X2 | 460 | LoRA v1 | 298 | 64.78% | 0.5429 |
| B5 X2 holdout | 92 | LoRA v1 | 52 | 56.52% | 0.4873 |
| B5 X2 holdout | 92 | **LoRA v2** | **72** | **78.26%** | **0.5459** |

On the same 92 holdout pairs, v2 got 20 more predictions correct, a gain of 21.74 percentage points in accuracy. The holdout comparison is exploratory because X2 informed earlier tuning experiments. Compare models within each evaluation group.

## B5 Holdout Results by Class

| Gold label | Pairs | v1 F1 | v2 F1 | v1 correct | v2 correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Positive | 50 | 0.7312 | 0.8431 | 34 | 43 |
| Neutral | 9 | 0.1538 | 0.0000 | 3 | 0 |
| Negative | 33 | 0.5769 | 0.7945 | 15 | 29 |

V2 predicted neutral zero times. Of the nine neutral examples, five were predicted positive and four negative. One possible contributor is the small share of neutral examples in the X2 training split: 37 of 368 pairs (about 10%). This experiment did not isolate the cause. Nine neutral holdout pairs provide limited evidence about how often this occurs on new reviews.

Use v2 for the final integration and interpret neutral predictions with caution. The classifier takes a review and a specified aspect and predicts sentiment among the three classes. Aspect presence is outside this classifier's scope.

## Experiment Records

B3 values come from the original Colab results archive. B5 values come from the LoRA v2 Colab results archive, including the class scores and confusion matrices. B5 prompt and candidate-scoring comparisons did not improve accuracy over the original generation setup, so the final inference uses the original prompt and greedy generation.
