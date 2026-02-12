
# 📄 Contract Analysis with NLP — CUAD Baseline QA

This project implements an **extractive Question Answering (QA) pipeline** for legal contract analysis using the **CUAD dataset** (Contract Understanding Atticus Dataset).

The goal is to automatically detect and extract legal clauses from long contracts using a **SQuAD v2–style QA model**, with explicit handling of **no-answer cases**.

---

## 🎯 Problem Statement

- **Input**: A legal contract (very long document)
- **Query**: A clause-specific question (e.g. *“What is the governing law?”*)
- **Output**:
  - the extracted answer span if the clause is present
  - or **no-answer** if the clause is absent

This is formulated as an **extractive QA task with no-answer support**.

---
## 🔁 Related Repository — Clause Classification Version

In addition to this QA-based approach, we developed a second repository focused on **legal clause classification**.

While this repository implements an extractive Question Answering pipeline, the **ClauseClassification repository** reformulates the problem as a **multi-class classification task**, where each clause is directly assigned to one of 41 legal categories.

The classification approach:

* avoids heavy document chunking
* is computationally more efficient
* scales better to long contracts
* achieved higher overall stability in experiments

The ClauseClassification repository contains:

* a Legal-BERT based classifier
* a full training and evaluation pipeline
* detailed class-level metrics
* improved scalability compared to QA

This QA repository serves as the **baseline extractive approach**, while the ClauseClassification repository represents the **final optimized version of the project**.

---

## 📊 Dataset: CUAD

- **CUAD v1** contains **510 real contracts**
- Each contract is queried with a fixed set of legal clause questions
- Around **68% of questions have no answer**
- Contracts are extremely long (up to tens of thousands of tokens)

**Implications**
- chunking with overlap is mandatory
- no-answer calibration is critical
- evaluation must follow **SQuAD v2 metrics**

---

## 🧠 Methodology

### Pipeline
1. Flatten CUAD JSON into SQuAD-like examples  
2. Split data **by contract** (train / validation / test) to avoid leakage  
3. Chunk long contexts using `overflow + stride`  
4. Train an extractive QA reader model  
5. Calibrate a no-answer decision threshold  
6. Evaluate with Exact Match (EM) and F1 score  

### Model
- Default model: `roberta-base`
- Training mode: **fast baseline** (subset + limited steps)
- Chunk size: `max_length = 384`, `doc_stride = 128`

---

## 🗂️ Project Structure

```

ContractAnalysisProject/
│
├── datasets/
│   └── CUAD_v1.json
│
├── src/
│   ├── config.py
│   ├── utils.py
│   ├── data.py
│   ├── features.py
│   ├── metrics.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_train_baseline.ipynb
│   ├── 03_error_analysis.ipynb
│   └── 04_demo_pipeline.ipynb
│
├── results/
│   ├── models/
│   ├── metrics/
│   └── predictions/
│
├── app.py
├── requirements.txt
└── README.md

````

---

## 🚀 Installation

```bash
pip install -r requirements.txt
````

---

## 🏋️ Training

Train the baseline QA reader:

```bash
python -m src.train
```

The trained model is saved to:

```
results/models/baseline_reader/final/
```

---

## 📈 Evaluation & Calibration

Evaluate the model and calibrate the no-answer threshold:

```bash
python -m src.evaluate
```

Generated outputs:

* validation and test EM / F1 scores
* calibrated no-answer threshold
* predictions saved as JSON files

---

## 🔍 Inference

Run a simple inference example:

```bash
python -m src.inference
```

Or use the functions programmatically:

```python
from src.inference import answer_question
```

---

## 🖥️ Demo Application (Streamlit)

Launch the interactive application:

```bash
streamlit run app.py
```

Features:

* paste or upload a contract text
* ask one or multiple clause questions
* automatic no-answer detection
* export predictions as JSON

---

## 📒 Notebooks Overview

| Notebook                  | Purpose                                  |
| ------------------------- | ---------------------------------------- |
| `01_eda.ipynb`            | Exploratory data analysis of CUAD        |
| `02_train_baseline.ipynb` | Explanation of the baseline pipeline     |
| `03_error_analysis.ipynb` | Error analysis and clause-level insights |
| `04_demo_pipeline.ipynb`  | End-to-end demonstration                 |

---

## 🧪 Limitations & Future Work

* Reader-only baseline (no retriever)
* Performance depends on chunk coverage
* Clause imbalance affects rare categories

Possible extensions:

* add a retrieval stage (BM25 or embeddings)
* smarter section-based chunking
* hybrid clause classification + QA

---

## 📚 References

* Hendrycks et al., *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review*
* SQuAD v2.0
* HuggingFace Transformers

---

## 👤 Author

**Hind Berouylate**
**Zineb Hadri**
**Daryl**
Legal NLP — Contract Analysis Project

```

