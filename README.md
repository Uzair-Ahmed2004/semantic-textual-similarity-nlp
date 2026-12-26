# Context-Aware Semantic Textual Similarity (STS) Analysis

Can two English sentences use completely different words and still mean the same thing? This project explores **Semantic Textual Similarity (STS)** by benchmarking five NLP approaches against human judgments (0–1 scale) on the **STS-B** dataset.

## Models Compared
1. **TF-IDF Baseline** – Unigram/bigram keyword matching (vocabulary learned on train split only).
2. **GloVe Embeddings** – 100-dimensional static word vectors averaged per sentence with cosine similarity.
3. **Sentence-BERT (MiniLM)** – Pretrained `all-MiniLM-L6-v2` contextual transformer using mean pooling (384-D vectors).
4. **Fine-Tuned MiniLM** – Last transformer encoder layer fine-tuned on 1,024 STS-B pairs using MSE loss and AdamW (`lr=2e-5`).
5. **Hybrid Ensemble** – Ridge regression combining all four models' similarity scores on a disjoint 1,024-pair split.

## Key Engineering Highlights
* **Data Leakage Prevention:** Reversed sentence pairs `(A, B)` and `(B, A)` are treated as duplicates; test set (1,379 pairs) is kept strictly untouched. Clean splits: **Train (5,674) | Val (1,494) | Test (1,379)**.
* **Evaluation Metrics:** Pearson correlation, Spearman rank correlation, MAE, and RMSE.
* **Challenge Suite:** Tested across **50 special edge cases** (synonyms, negation, word-sense disambiguation, role reversal, numbers, passive voice, entities) to inspect real model failure modes.
* **Interactive Demo:** Includes a Google Colab widget & form to compare custom sentences live across models.

## Visual Diagnostics
*(Make sure image filenames match the ones you uploaded)*
* `data.png` – Score distribution, sentence lengths, and Jaccard overlap vs. human rating.
* `loss.png` – Batch-wise MSE loss curve during last-layer fine-tuning.
* `comparison.png` – Model comparison (Pearson, Spearman, MAE, RMSE) and Hybrid scatter plot.
* `diagnostics.png` – 2D PCA projection of sentence vectors and similarity heatmap.

## How to Run
1. Open the `.ipynb` notebook in **Google Colab** (GPU optional).
2. Click **Runtime → Run all**.
3. The notebook automatically downloads the STS-B dataset, MiniLM weights, and 100-D GloVe vectors (~226 MB), trains/evaluates all models, and saves results to `STS_results.zip`.
4. Use the interactive cell at the bottom to test your own sentence pairs!
