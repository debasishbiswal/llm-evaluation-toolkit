# LLM Evaluation Toolkit

This repository contains a Jupyter Notebook for evaluating Large Language Model (LLM) outputs across multiple dimensions, from text quality to safety, and explaining model behavior.

## Features

### 1. Text Quality Evaluation
- **BLEU** – Measures n‑gram overlap between generated and reference text, useful for machine translation and summarization.
- **ROUGE** – Evaluates recall‑oriented similarity, with ROUGE‑1, ROUGE‑2, and ROUGE‑L for unigram, bigram, and longest common subsequence matches.

### 2. Toxicity Measurement
- Detects potentially harmful or offensive content using pre‑trained toxicity classification models.
- Produces a toxicity score for each LLM response.

### 3. Hallucination Detection
- Uses **Named Entity Recognition (NER)** and knowledge‑base lookups to check if generated facts align with real‑world data.
- Flags unsupported or fabricated entities.

### 4. Interpretability with SHAP
- Explains model predictions by calculating **Shapley values** for each feature.
- Visualizes which features contribute most to classifying a response as “chosen” or “rejected.”

### 5. BERT Embeddings & PCA
- Converts responses into semantic vector representations using **BERT**.
- Applies **Principal Component Analysis (PCA)** for dimensionality reduction, enabling clustering and visual exploration.

## File Structure

```
LLM Evaluation Toolkit Blue Rogue Toxicity Shap Bert.ipynb  # Main analysis notebook
```

## How to Run

### Prerequisites

- Python 3.9+
- Install dependencies:

```bash
pip install numpy pandas scikit‑learn shap transformers matplotlib nltk
```

### Steps

1. Clone the repo:
   ```bash
   git clone https://github.com/debasishbiswal/llm-evaluation-toolkit.git
   cd <repo‑name>
   ```
2. Open the notebook:
   ```bash
   jupyter notebook "LLM Evaluation Toolkit Blue Rogue Toxicity Shap Bert.ipynb"
   ```
3. Run all cells to reproduce the analysis.

## Example Output

- **Average BLEU Score:** 0.56  
- **Average ROUGE‑1 F1:** 0.70  
- **Average ROUGE‑2 F1:** 0.63  
- **Average ROUGE‑L F1:** 0.69

These scores indicate decent overlap with reference outputs while preserving semantic meaning.

## License

MIT License
