![Medical RAG Question Answering — Hybrid retrieval, QLoRA, and clinical abstention](docs/assets/cover.png)

# Medical RAG Question Answering

Research prototype for evidence-grounded question answering over unstructured clinical notes, combining sparse and dense retrieval with 4-bit QLoRA fine-tuning of BioMistral-7B and explicit abstention (`NO_ANSWER`).

[Technical Report (PDF)](Master_Thesis_Medical_RAG.pdf) · [Experiment Notebook](medical_rag_pipeline.ipynb) · [MIT License](LICENSE)

---

## Overview

Developed by **Nicola Mastromarino** as the final project for the *Short Master in Generative AI* at the **University of Bari Aldo Moro** (2025–2026, Supervisor: Prof. Marco Polignano), this work evaluates how hybrid retrieval and parameter-efficient fine-tuning affect clinical document question answering and abstention on unanswerable queries.

> **Research scope:** This repository is an academic research prototype designed to study privacy-preserving, on-premises RAG pipelines with mandatory human-in-the-loop oversight. It is **not** a clinically validated medical device or production Clinical Decision Support System (CDSS).

---

## System Architecture

![Retrieval and generation architecture](architettura.svg)

*Note: The schematic above illustrates the foundational Retriever/Generator bifurcation from the project report; exact runtime hyperparameters used in the recorded notebook experiment are detailed below.*

### Verified Pipeline Components

- **Lexical Retrieval (BM25):** `BM25Okapi` (`k1 = 1.2`, `b = 0.75`) with Porter stemming, a 54-entry clinical abbreviation expansion dictionary, global IDF estimation, and per-admission (`HADM_ID`) candidate filtering.
- **Dense Retrieval (Biomedical Embeddings + FAISS):** `pritamdeka/S-PubMedBert-MS-MARCO` (768-dimensional embeddings) indexed in FAISS `IndexIVFFlat` (`n_clusters = 376`, `nprobe = 32`, inner-product quantizer with `min_score = 0.3` admission-scoped filtering).
- **Hybrid Fusion (RRF):** Reciprocal Rank Fusion (`k = 60`, `3×` candidate oversampling, `top_k = 5`). Validation grid search selected `w_bm25 = 0.6` and `w_dense = 0.4`, raising answerable test-set `Recall@5` from `0.548` (BM25) and `0.558` (Dense) to **`0.678`** (`MRR@5 = 0.510`).
- **Generator & QLoRA Fine-Tuning:** `BioMistral/BioMistral-7B` loaded in 4-bit NF4 precision (via Unsloth) and fine-tuned with QLoRA (`r = 8`, `lora_alpha = 16`, `lora_dropout = 0`) across 7 attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), totaling **`20,971,520` trainable parameters** out of `7,262,703,616` (`0.29%`). Supervised fine-tuning ran for 2 epochs (`lr = 1e-4`, `weight_decay = 0.01`, effective batch size `8`, `max_seq_length = 1024`; inference budget `2048` tokens, `max_new_tokens = 200`, `temperature = 0.1`) in a Kaggle `2× NVIDIA T4` environment.
- **Exploratory Adaptive Query Router (`S5`):** A 7-feature lexical-vs-semantic heuristic router (`10.8%` BM25, `22.2%` Dense, `67.0%` Hybrid across the test split) evaluated post-fine-tuning with the general RAG prompt template.

---

## Dataset, Splits, and Historical Evaluation

### Corpus and Benchmark Construction

- **Clinical Note Corpus:** `100,000` sampled MIMIC-III clinical notes (`seed = 42`, spanning `9,150` unique `SUBJECT_ID`s and `11,513` `HADM_ID`s) combined with `5` synthetic anchor notes (`99,978` notes `> 50` stripped characters), segmented via sentence-aware sliding windows (~512-token target window, ~100-token overlap) into **`141,478` indexed chunks**.
- **QA Dataset (`2,038` pairs):** `1,330` regex-extracted pairs from MIMIC-III notes across 9 clinical categories (`vitals`, `lab`, `meds`, `imaging`, `procedure`, `allergy`, `diagnosis`, `chief_complaint`, `disposition`) plus `29` synthetic anchor pairs (**`1,359` answerable**) and **`679` verified `NO_ANSWER`** pairs (`97` question templates across `757` admissions).
- **Admission-Grouped Splits (`HADM_ID`):**
  - **Train:** `1,482` examples (`546` admissions)
  - **Validation:** `250` examples (`97` admissions)
  - **Test:** `306` examples (`114` admissions — `199` answerable, `107` `NO_ANSWER`)

> **Split independence caveat:** Grouping by hospital admission ID (`HADM_ID`) prevents intra-admission chunk leakage across splits, but does not guarantee patient-level (`SUBJECT_ID`) separation when a patient has multiple hospital admissions.

### Recorded Test Results (`N = 306`)

| Configuration | Exact Match | Token F1 | ROUGE-L | Hallucination Proxy* | No-Answer Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **S1** — Prompt-only baseline (zero context) | 0.085 | 0.090 | 0.090 | 0.265 | 0.243 |
| **S2** — BM25 lexical retrieval | 0.170 | 0.207 | 0.209 | 0.180 | 0.486 |
| **S3** — Hybrid retrieval (BM25 + Dense RRF) | 0.111 | 0.141 | 0.143 | 0.239 | 0.318 |
| **S4** — Hybrid retrieval + QLoRA fine-tuning | **0.212** | **0.261** | **0.266** | 0.170 | 0.514 |
| **S5** — Adaptive Query Router + fine-tuned model | 0.199 | 0.223 | 0.224 | **0.160** | **0.542** |

*\*In `evaluate_system()`, `Hallucination Proxy` measures false-positive answers generated on unanswerable (`NO_ANSWER`) test items normalized over the full 306-question test set: `(1 − No-Answer Accuracy) × (107 / 306)`.*

- **Audit provenance:** Metrics above are verified directly from the saved historical execution outputs in [`medical_rag_pipeline.ipynb`](medical_rag_pipeline.ipynb) and [`Master_Thesis_Medical_RAG.pdf`](Master_Thesis_Medical_RAG.pdf); GPU training and MIMIC-III evaluation were not re-executed during this documentation and privacy audit.
- **Key empirical takeaways:**
  - **S4 vs. S1:** QLoRA domain adaptation with hybrid context improves Token F1 from `0.090` to `0.261` (`+0.171` absolute / `+190%` relative), raises No-Answer Accuracy from `24.3%` to `51.4%` (`+111.5%` relative), and reduces the false-answer hallucination proxy from `26.5%` to `17.0%` (`−35.8%` relative).
  - **S3 vs. S2:** Adding dense retrieval without fine-tuning (`S3`) degrades zero-shot generation quality relative to BM25 (`S2`), even though `Recall@5` increases (`0.678` vs. `0.548`), showing that additional semantic passages increase distractor sensitivity until the generator is fine-tuned (`S4`).
  - **S5 vs. S4:** `S5` evaluates the fine-tuned weights with adaptive routing and the base RAG prompt template (rather than `S4`'s `FT_TEMPLATE`), yielding more conservative abstention (`No-Answer Accuracy = 0.542`, `Hallucination Proxy = 0.160`) at lower extractive Token F1 (`0.223`).

---

## Reproduction and Data Governance

```bash
git clone https://github.com/NicolaM99/medical-rag-qa.git
cd medical-rag-qa
```

1. Open [`medical_rag_pipeline.ipynb`](medical_rag_pipeline.ipynb) in a GPU-enabled notebook environment (tested on Kaggle with NVIDIA T4 GPUs).
2. Review the inline package installation cell (`transformers`, `peft`, `bitsandbytes`, `trl`, `unsloth`, `faiss-cpu`, `rank-bm25`, `sentence-transformers`, `rouge-score`); the repository does not bundle a pinned `requirements.txt` lockfile.
3. **MIMIC-III Access & Privacy:** Clinical notes from [MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/) require credentialed PhysioNet access and acceptance of the PhysioNet Data Use Agreement (DUA). Do not use unauthorized third-party dataset mirrors. Individual MIMIC-III clinical excerpts and hospital admission IDs have been sanitized from saved notebook stdout cells; when no local MIMIC-III CSV is mounted, the notebook falls back to built-in synthetic examples (`USING_REAL_DATA = False`), which serve only as structural smoke tests and do not reproduce the recorded MIMIC-III metrics.
4. **Offline Synthetic Verification (CPU-only, no MIMIC-III):** To verify core retrieval (RRF), abstention post-processing, evaluation metrics, adaptive routing, and privacy sanitization guards without a GPU or clinical data:
   ```bash
   pip install pytest numpy pandas
   pytest -v
   ```

---

## Limitations and Responsible Use

- Regex-constructed QA pairs do not replace expert clinical annotation.
- Lexical overlap metrics (`EM`, `Token F1`, `ROUGE-L`) and abstention-based hallucination proxies do not establish clinical factuality or safety.
- Admission-level (`HADM_ID`) splitting does not prevent cross-split patient overlap (`SUBJECT_ID`).
- Not intended for clinical diagnosis, treatment decisions, or deployment on Protected Health Information (PHI).

---

## References and License

- Johnson, A. E. W., et al. (2016). *MIMIC-III, a freely accessible critical care database*. Scientific Data — [PhysioNet](https://physionet.org/content/mimiciii/1.4/)
- Labrak, Y., et al. (2024). *BioMistral: A Collection of Open-Source Pretrained Large Language Models for Medical Domains* — [Hugging Face](https://huggingface.co/BioMistral/BioMistral-7B)
- Full report: [`Master_Thesis_Medical_RAG.pdf`](Master_Thesis_Medical_RAG.pdf)

Code in this repository is released under the [MIT License](LICENSE). Third-party models and datasets remain subject to their respective licenses and data use agreements.
