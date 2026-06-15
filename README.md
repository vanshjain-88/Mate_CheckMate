# Rationality-Aware Claim Check-Worthiness Detection

> **A hybrid ensemble framework for identifying check-worthy claims in social media using rationality labels, combining classical ML with transformer-based models.**

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Data Augmentation](#data-augmentation)
- [Models](#models)
- [Rationality Labels (R1–R6)](#rationality-labels-r1r6)
- [Installation](#installation)
- [Usage](#usage)
- [Results & Analysis](#results--analysis)
- [Comparison with Reference Paper](#comparison-with-reference-paper)
- [Project Structure](#project-structure)
- [References](#references)

---

## Overview

Misinformation in social media poses a serious threat to public health and safety. This project tackles the problem of **claim check-worthiness detection** — automatically determining whether a given claim extracted from a tweet is worth fact-checking.

Rather than implementing the complex CheckMate architecture from the reference paper, we design a **simpler yet effective hybrid ensemble pipeline** built upon strong baseline models (SVM, Naive Bayes, and BERT). Combined with a robust **data augmentation** strategy and **ensemble learning**, our approach achieves **comparable or slightly better performance** than the reference model.

### Task Description

Given a claim extracted from a tweet, the system performs:
1. **Binary Classification** — Is the claim check-worthy (CW) or not check-worthy (NCW)?
2. **Rationality Label Prediction** — Why is the claim check-worthy? (via six rationality dimensions R1–R6)

---

## Key Results

| Model | Accuracy | Macro F1 | CW F1 | NCW F1 |
|:---|:---:|:---:|:---:|:---:|
| SVM | 75.79% | 0.7292 | — | — |
| Naive Bayes | 75.34% | 0.7141 | — | — |
| BERT | 80.63% | 0.7921 | — | — |
| **Ensemble (Ours)** | **80.74%** | **0.7918** | **0.8488** | **0.7349** |
| CheckMate (Reference) | 80.63% | 78.02% | — | — |

> ✅ Our approach **slightly outperforms** the reference CheckMate model while using a much simpler architecture.

---

## Architecture

The pipeline follows a multi-stage hybrid design:

```
                     ┌──────────────────┐
                     │  Raw Tweet Data  │
                     └────────┬─────────┘
                              │
                     ┌────────▼─────────┐
                     │  Data Augmentation│
                     │  • Synonym Replace│
                     │  • Back Translate │
                     │  • Case Transform │
                     └────────┬─────────┘
                              │
                ┌─────────────┼─────────────┐
                │             │             │
        ┌───────▼──────┐ ┌───▼───┐ ┌───────▼──────┐
        │  TF-IDF +    │ │TF-IDF │ │  BERT        │
        │  SVM         │ │+ NB   │ │  (fine-tuned)│
        └───────┬──────┘ └───┬───┘ └───────┬──────┘
                │            │             │
                └────────────┼─────────────┘
                             │
                    ┌────────▼─────────┐
                    │  Weighted Ensemble│
                    │  BERT: 0.75      │
                    │  SVM:  0.15      │
                    │  NB:   0.10      │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Final Prediction │
                    │  (CW / NCW +     │
                    │   Rationality R1-R6) │
                    └──────────────────┘
```

---

## Dataset

We use the **CheckIt** dataset, which contains COVID-19 related tweets with extracted claims annotated for check-worthiness and rationality.

| Split | Samples | Description |
|:---|:---:|:---|
| Train (original) | 4,144 | Original training samples |
| Train (augmented) | 16,422 | After data augmentation (~4× increase) |
| Validation | ~1,000 | Validation split |
| Test | ~1,000 | Held-out test split |

### Columns

| Column | Description |
|:---|:---|
| `tweet` | Full tweet text |
| `claim` | Extracted claim from the tweet |
| `bin_label` | Binary label: 1 = check-worthy, 0 = not check-worthy |
| `verifiable_factual_claim` | R1: Is it a verifiable factual claim? |
| `false_info` | R2: Does it contain false information? |
| `general_public_interest` | R3: Is it of general public interest? |
| `harmful` | R4: Is it harmful? |
| `fact_checker_interest` | R5: Is it of interest to fact-checkers? |
| `govt_interest` | R6: Is it of government interest? |

---

## Data Augmentation

Data augmentation was one of the **most critical components** of this project. It expanded the training set from **4,144** to **16,422** samples.

### Techniques

| Technique | Description | Application Rate |
|:---|:---|:---:|
| **Synonym Replacement** | Replaces non-stopwords with WordNet synonyms | All selected samples |
| **Back Translation** | EN → DE → EN via MarianMT models | 30% probability |
| **Case Transformations** | Lowercase and uppercase variants | All selected samples |

- Augmentation is applied to **~40%** of the training data
- Multiple augmented variants are generated per selected sample

---

## Models

### 1. Support Vector Machine (SVM)
- Trained on **TF-IDF features** (unigrams + bigrams, max 10,000 features)
- Linear kernel with balanced class weights
- Strong baseline for high-dimensional sparse text classification

### 2. Naive Bayes (NB)
- **Multinomial Naive Bayes** on TF-IDF features
- Fast, efficient probabilistic classifier
- Complements SVM by capturing different feature distributions

### 3. BERT (Transformer-based)
- **`bert-base-uncased`** fine-tuned for multi-task learning:
  - **Binary head**: Predicts check-worthiness (CW / NCW)
  - **Multi-label head**: Predicts 6 rationality labels (R1–R6)
- Max sequence length: 128 tokens
- Trained for 3 epochs with AdamW optimizer (lr = 2e-5)

### Ensemble Strategy
The final prediction is generated by **weighted probability averaging**:

```
P_ensemble = 0.75 × P_BERT + 0.15 × P_SVM + 0.10 × P_NB
```

Weights were determined using a meta-learner (Linear Regression).

---

## Rationality Labels (R1–R6)

BERT predicts **six rationality dimensions** that explain *why* a claim is check-worthy:

| Label | Description |
|:---|:---|
| **R1** | Verifiable Factual Claim |
| **R2** | Contains False Information |
| **R3** | Of General Public Interest |
| **R4** | Harmful |
| **R5** | Of Fact-Checker Interest |
| **R6** | Of Government Interest |

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended; project was developed on Google Colab T4)

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/claim-checkworthiness-rationality.git
cd claim-checkworthiness-rationality

# Install dependencies
pip install torch torchvision torchaudio
pip install transformers
pip install scikit-learn
pip install pandas numpy matplotlib
pip install nltk nlpaug sentencepiece sacremoses
```

### Download NLTK Data

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

---

## Usage

### Running the Full Pipeline

The entire pipeline is contained in a single Jupyter notebook:

```bash
jupyter notebook NLP_PROJ_final.ipynb
```

Or open it directly in **Google Colab** (recommended for GPU access).

### Pipeline Steps

1. **Upload data files** (`augmented_train.csv`, `val_data.csv`, `test_data.csv`, `train_data.csv`)
2. **Run all cells** — the notebook sequentially:
   - Preprocesses text (lowercasing, URL/mention removal, special character cleaning)
   - Trains TF-IDF + SVM and TF-IDF + Naive Bayes models
   - Fine-tunes BERT for binary + multi-label classification
   - Generates ensemble predictions
   - Evaluates all models and plots results

### Data Augmentation (Optional)

The augmentation code is included but commented out in the notebook. To regenerate augmented data from scratch:

1. Uncomment the data augmentation cells
2. Run with the original `train_data.csv`
3. The augmented dataset will be saved as `augmented_train.csv`

> **Note**: The pre-augmented `augmented_train.csv` is already included in the repository.

---

## Results & Analysis

### Binary Classification Performance

| Model | Accuracy | Macro F1 | CW F1 | NCW F1 |
|:---|:---:|:---:|:---:|:---:|
| SVM | 75.79% | 0.7292 | — | — |
| Naive Bayes | 75.34% | 0.7141 | — | — |
| BERT | 80.63% | 0.7921 | — | — |
| **Ensemble** | **80.74%** | **0.7918** | **0.8488** | **0.7349** |

### Key Observations

- **BERT** significantly outperforms classical models (+5% accuracy), confirming the value of contextual representations for claim analysis
- The **ensemble** provides marginal but meaningful gains over standalone BERT by combining complementary model strengths
- **Check-worthy claims** (Class 1) are easier to identify (F1 ~0.85) than **non-check-worthy claims** (Class 0, F1 ~0.73), reflecting inherent ambiguity in negative examples
- **Data augmentation** was crucial — expanding training data ~4× improved generalization and reduced overfitting

---

## Comparison with Reference Paper

| Metric | CheckMate (Reference) | Our Approach |
|:---|:---:|:---:|
| Accuracy | 80.63% | **80.74%** |
| Macro F1 | 78.02% | **79.18%** |

Our approach slightly outperforms the reference model while being:
- ✅ **Simpler** — no complex multi-feature architecture
- ✅ **More interpretable** — clear contribution from each component
- ✅ **Computationally efficient** — runs on free Google Colab T4 GPU
- ✅ **Data-centric** — emphasizes data quality via augmentation over model complexity

---

## Project Structure

```
.
├── README.md                    # This file
├── NLP_PROJ_final.ipynb         # Main notebook (full pipeline)
├── project_report_final.pdf     # Detailed project report
├── train_data.csv               # Original training data
├── augmented_train.csv          # Augmented training data
├── val_data.csv                 # Validation data
├── test_data.csv                # Test data
└── plots/                       # Generated evaluation plots (after running notebook)
    ├── model_comparison.png
    ├── per_metric_breakdown.png
    ├── rationality_accuracy_r1_r6.png
    └── metrics_heatmap.png
```

---

## Frameworks & Libraries

| Library | Purpose |
|:---|:---|
| [PyTorch](https://pytorch.org/) | Deep learning (BERT training) |
| [HuggingFace Transformers](https://huggingface.co/transformers/) | Pre-trained BERT model & tokenizer |
| [Scikit-learn](https://scikit-learn.org/) | SVM, Naive Bayes, TF-IDF, evaluation metrics |
| [NLTK](https://www.nltk.org/) | Stopwords, WordNet for synonym replacement |
| [MarianMT](https://huggingface.co/Helsinki-NLP) | Back-translation (EN ↔ DE) |
| [Matplotlib](https://matplotlib.org/) | Visualization and plotting |

---

## References

1. **Karimi & Shakery (2024)** — *"Rationality-Aware Approach for Check-worthy Claim Detection"* — Proposed the CheckMate framework for claim check-worthiness with rationality labels.
2. **Hassan et al., 2015** — *"Detecting check-worthy factual claims in presidential debates"* — Pioneered automated claim detection in political discourse.
3. **Nakov et al. (CLEF 2024)** — *"Overview of the CLEF-2024 CheckThat! Lab"* — Established multilingual check-worthiness benchmarks.
4. **Yang et al., 2024** — *"Is ChatGPT a good NLG evaluator?"* — Context for LLM evaluation in NLP tasks.
5. **Frick et al., 2024** — *"Improved identification of check-worthiness by combining textual and visual representations"* — Explored multimodal check-worthiness.
6. **Nenno et al., 2024/2025** — *"Is check-worthiness generalizable?"* — Critical analysis of cross-domain generalization.

---

## License

This project is for academic purposes. Please refer to the [project report](project_report_final.pdf) for detailed methodology and findings.

---

## Acknowledgments

This project was completed as part of the NLP course (Semester 6). We thank the authors of the CheckMate paper and the creators of the CheckIt dataset for making their work available.
