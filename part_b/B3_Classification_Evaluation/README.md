# B3 Classification Evaluation

B3 compared base Qwen2.5-0.5B-Instruct with the B2 LoRA v1 classifier on the same 460 scorable X2 review–aspect pairs. X2 labels were used for scoring. The evaluation excluded calibration reviews, 668 pairs labeled `not_mentioned`, and 12 labeled `unclear`.

To reproduce the comparison, open `B3_Classification_Evaluation.ipynb` in Colab with a GPU. Upload the completed X2 workbook and `B2_adapter_for_B3.zip` together at the upload prompt. Obtain these files from the team. The notebook exports metrics, confusion matrices, and individual predictions.

See [B6](../B6_Final_Tagging_Results/README.md) for the results. The workbook and prediction archive contain review text and are kept with the team's local experiment files.
