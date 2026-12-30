# Practical Comparison of CAG, KAG, and an Optimized Retrieval Pipeline

This repository contains the complete implementation for the **Large Language Models Engineering** course project, comparing **Cache-Augmented Generation (CAG)**, **Knowledge Graph-Augmented Generation (KAG)**, and an **Optimized Retrieval Pipeline (Adaptive RAG + Optimization)** on the knowledge base of "Aria" company and its "Ava" intelligent system.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Project Structure](#2-project-structure)
3. [Prerequisites and Setup](#3-prerequisites-and-setup)
4. [Running the Project](#4-running-the-project)
5. [System Architectures](#5-system-architectures)
6. [Evaluation Dataset](#6-evaluation-dataset)
7. [Evaluation Metrics](#7-evaluation-metrics)
8. [Experimental Results](#8-experimental-results)
9. [Charts and Error Analysis](#9-charts-and-error-analysis)
10. [Limitations](#10-limitations)
11. [Conclusion](#11-conclusion)

---

## 1. Introduction

Large Language Models (LLMs) are powerful at natural language generation, but answering questions about private organizational knowledge accurately requires knowledge injection mechanisms. In this project, two approaches — **Cache-Augmented Generation (CAG)** and **Knowledge Graph-Augmented Generation (KAG)** — together with an **Optimized Retrieval Pipeline (Optimized Pipeline)** are implemented, tested, and compared on the knowledge base of "Aria" company and its "Ava" intelligent system in terms of accuracy, multi-hop reasoning, hallucination control, response latency, and token consumption.

### Problem Statement

The goal is to design an intelligent organizational assistant capable of answering direct questions, multi-hop questions, and out-of-knowledge questions with minimal error and no hallucination.

The company's base knowledge consists of 7 core facts about Aria's founding (1395), domain of activity (software development), product (Ava intelligent system), implementation language (Python), development team (AI team), team manager (Ms. Naderi), and her alma mater (University of Tehran).

---

## 2. Project Structure

```text
.
├── data/
│   ├── company.json                    # Company base knowledge (7 facts)
│   ├── documents_05.json               # Supplementary documents for section 0.5
│   └── eval_dataset_20.jsonl           # 21-question evaluation dataset
├── src/
│   ├── cag/
│   │   ├── loader.py                   # Company knowledge loader
│   │   └── cag.py                      # CAG system
│   ├── kag/
│   │   ├── graph.py                    # Knowledge graph construction with NetworkX
│   │   ├── reasoning.py                # Multi-hop reasoning and subgraph retrieval
│   │   └── kag.py                      # KAG system and LLM integration
│   ├── optimization/
│   │   ├── retriever.py                # Lightweight TF-IDF retriever
│   │   ├── rewriting.py                # Query rewriting and expansion
│   │   ├── multi_query.py              # Multi-query retrieval
│   │   ├── reranker.py                 # Document reranking
│   │   ├── compression.py              # Contextual compression
│   │   └── adaptive.py                 # Adaptive routing and self-correction
│   ├── evaluation/
│   │   ├── metrics.py                  # EM, F1, ROUGE-L
│   │   ├── ragas_eval.py               # RAGAS-style metrics
│   │   └── benchmark.py                # Benchmark engine
│   ├── llm_client.py                   # Gemini client with rate control
│   └── config.py                       # Project configuration
├── scripts/
│   ├── run_cag_initial.py              # Initial CAG test
│   ├── run_baseline_comparison.py      # Baseline CAG vs KAG comparison
│   ├── run_opt_051.py                  # Query rewriting & expansion test
│   ├── run_opt_052_053.py              # Multi-query & reranking test
│   ├── run_opt_054_055.py              # Compression & adaptive routing test
│   ├── run_eval_06.py                  # Full section 0.6 evaluation
│   └── finalize_eval_charts.py         # Final chart generation & RAGAS fix
├── tests/
│   └── test_*.py                       # Unit tests (pytest)
├── results/
│   ├── eval_06_final_results.json
│   ├── eval_06_final_results_fixed.json
│   ├── human_eval_sheet_064.csv
│   └── charts/
│       ├── metrics_comparison.png
│       ├── f1_by_question_type.png
│       └── latency_and_tokens.png
├── requirements.txt
├── report.md
└── README.md
```

---

## 3. Prerequisites and Setup

### Prerequisites

- Python 3.10+
- A Google AI Studio account to obtain a Gemini API key
- Internet access for API calls

### Installation

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure the API key in a .env file
# Create a .env file in the project root and set your GEMINI_API_KEY
```

### Environment Variables (`.env`)

```env
GEMINI_API_KEY=your_api_key_here
MODEL_NAME=gemini-3.5-flash-lite
TEMPERATURE=0.0
MAX_OUTPUT_TOKENS=512
```

---

## 4. Running the Project

```bash
# 1. Run all unit tests
python -m pytest -v

# 2. Run the full section 0.6 evaluation (21 questions × 3 systems × 3 repeats)
python -m scripts.run_eval_06 --repeats 3

# 3. Generate charts and the final corrected table
python -m scripts.finalize_eval_charts
```

After execution, results are saved at:

- `results/eval_06_final_results.json` — full evaluation report
- `results/eval_06_final_results_fixed.json` — corrected RAGAS report
- `results/human_eval_sheet_064.csv` — human evaluation worksheet
- `results/charts/*.png` — comparison charts

---

## 5. System Architectures

### 5.1. CAG (Cache-Augmented Generation)

In the CAG approach, when the knowledge base is small and relatively static, instead of performing retrieval search at runtime for each question, the entire knowledge is loaded and preprocessed at startup time so that it can be reused across all questions.

**Difference between real KV Cache and context reuse at the application level:**

- **Real KV Cache:** At the inference engine level (e.g., vLLM or dedicated Context Caching), the Key and Value vectors of the knowledge prefix tokens are kept in GPU memory so they are not recomputed for subsequent questions.
- **Context reuse at the application level (current implementation):** Due to limitations of the chosen cloud model API, the base knowledge is loaded once at startup and reused in a fixed prompt. This approach is not equivalent to a real hardware-level KV Cache, and in input token accounting, the fixed knowledge tokens are counted in every request.

**CAG architecture:**

1. Store company knowledge in `data/company.json`.
2. Load the knowledge once at startup by `src/cag/loader.py` (initial startup time: approximately `0.000138` seconds).
3. Build the combined request (context + question) in `cag_answer(question)` with an explicit instruction to abstain when information is absent (`اطلاعات کافی در دانش موجود نیست.`).

### 5.2. KAG (Knowledge Graph-Augmented Generation)

In KAG, knowledge is represented as a **multi-directed graph (MultiDiGraph)** consisting of nodes (entities) and labeled directed edges (triple relations). This structure allows extracting only the subgraph or exact path relevant to the question, instead of sending the entire text to the language model.

**Main triple relations in the graph:**

- `(Aria) --[has product]--> (Ava)`
- `(Ava) --[developed with]--> (Python)`
- `(AI Team) --[developer of]--> (Ava)`
- `(Naderi) --[manager of]--> (AI Team)`
- `(Naderi) --[educated at]--> (University of Tehran)`

**Multi-hop reasoning:** To answer questions such as *"Where did the manager of the team developing Ava study?"*, the graph traversal algorithm extracts the following chain while preserving edge labels:

```text
Ava <--[developer of]-- AI Team <--[manager of]-- Naderi --[educated at]--> University of Tehran
```

**Graph-to-LLM integration in `kag_answer(question)`:**

1. Question entities are identified.
2. The multi-hop path or neighborhood facts are retrieved from the graph.
3. The extracted evidence together with the question is sent to the LLM.
4. If no valid evidence is found, the system returns the message `اطلاعات کافی در دانش موجود نیست.` without unnecessary calls or generating guesses.

### 5.3. Optimized Retrieval Pipeline (Optimization Pipeline)

To address the limitations of raw retrieval and reduce input tokens, the following components were implemented on the supplementary document repository:

1. **Query rewriting and expansion (`rewrite_query`, `expand_query`):** Converting context-dependent or ambiguous questions into independent questions and generating alternative vocabulary.
2. **Multi-query retrieval (`multi_query_retrieve`):** Generating 3 alternative formulations, retrieving `top_k` for each, and merging without duplicates based on `doc_id`.
3. **Reranking (`rerank`):** Due to the lack of access to a heavy Cross-Encoder model, a hybrid scorer based on lexical overlap and phrase matching was implemented to select the top 3 documents from 10 candidates (limitation: lower sensitivity to deep semantic synonyms compared to a neural Cross-Encoder).
4. **Contextual Compression:** Keeping answer-bearing sentences from the selected documents to reduce input tokens.
5. **Adaptive routing (`adaptive_answer`):** Classifying questions into simple, single-step, and multi-hop (with a document fallback path), and checking evidence sufficiency before answer generation.

---

## 6. Evaluation Dataset

The dataset `data/eval_dataset_20.jsonl` contains **21 questions** designed in three balanced categories:

| Category | Count | IDs |
| :--- | :---: | :--- |
| **Direct (`direct`)** | 7 | `eval_01` to `eval_07` |
| **Multi-hop (`multi_hop`)** | 7 | `eval_08` to `eval_14` |
| **Out-of-knowledge (`out_of_knowledge`)** | 7 | `eval_15` to `eval_21` |

Each question includes the following fields:

- `id`: unique identifier
- `type`: question category
- `answer_style`: `short` or `long`
- `question`: question text
- `reference_answer`: reference answer
- `supporting_evidence`: list of supporting evidence

---

## 7. Evaluation Metrics

### 7.1. Automatic Metrics

- **Exact Match (EM):** exact match after normalization (0 or 1).
- **F1:** token-level F1 score on normalized tokens.
- **ROUGE-L:** similarity based on the longest common subsequence (LCS).

**Why is a single metric insufficient?**  
Metrics such as EM and F1 only measure lexical overlap; for example, if the reference answer is "1395" and the model produces the fully correct sentence "Aria company was founded in 1395", EM is zero and F1 is low.

### 7.2. RAGAS Metrics

- **Faithfulness:** the degree to which the answer sentences are grounded in the retrieved evidence (no hallucination).
- **Context Recall:** the degree to which the reference evidence is present in the retrieved context.
- **Answer Relevancy:** the degree to which the answer is relevant to the question.

---

## 8. Experimental Results

### Experimental Setup

- **Same language model:** an identical client and model configuration for all three systems (`CAG`, `KAG`, `Optimized`).
- **Repetition:** each of the 21 questions was run on each of the 3 systems **3 times** (63 evaluation records and 189 runs in total).
- **Time separation:** initial load time (`Startup`) was recorded separately from online response time.

### Final Comparison Table of Systems (21 questions × 3 repeats)

| Metric | CAG | KAG | Optimized |
| :--- | :---: | :---: | :---: |
| **Exact Match** | `0.5714` | **`0.6190`** | **`0.6190`** |
| **F1** | `0.8008` | `0.7412` | **`0.8051`** |
| **ROUGE-L** | `0.7791` | `0.7341` | **`0.8006`** |
| **Faithfulness** | `0.9599` | `0.8730` | **`0.9643`** |
| **Context Recall** | **`1.0000`** | `0.6825` | `0.9365` |
| **Mean latency (s)** | **`2.2598`** | `2.5065` | `2.8474` |
| **Latency std (s)** | **`2.2229`** | `3.1250` | `2.8038` |
| **Mean input tokens** | `254.48` | `289.38` | **`205.00`** |

### F1 Breakdown by Question Type

| Question category | CAG | KAG | Optimized |
| :--- | :---: | :---: | :---: |
| **`direct`** | `0.7494` | **`0.8708`** | `0.8258` |
| **`multi_hop`** | **`0.6531`** | `0.3527` | `0.5896` |
| **`out_of_knowledge`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |

### Comparative Analysis

- **Accuracy and coverage:** For small, focused knowledge bases, CAG has the highest `Context Recall` (`1.0`) because the entire knowledge is in the prompt. However, as the knowledge base grows, this approach does not scale.
- **Token consumption:** The optimized version, with a mean of `205.00` input tokens, consumed **19.4%** less than CAG and **29.2%** less than KAG.
- **Latency and stability:** CAG is the fastest (`2.26` s) and most stable (`std = 2.22`). Latency variance in all three systems was largely caused by network latency and transient `503` API server errors during the experiment (therefore no statistical superiority is claimed and results are reported descriptively).
- **Hallucination control:** All three systems scored `1.0000` on the 7 out-of-knowledge questions.

---

## 9. Charts and Error Analysis

The comparison charts are saved at:

- `results/charts/metrics_comparison.png`
- `results/charts/f1_by_question_type.png`
- `results/charts/latency_and_tokens.png`

### Human Evaluation and Classification of 5 Major Errors

15 selected samples were extracted and reviewed in `results/human_eval_sheet_064.csv`. The 5 key observed errors:

1. **Lost relation in reverse graph traversal (`eval_11` - KAG):** The graph advanced to "AI Team" but did not retrieve the product edge and incorrectly abstained.
2. **Break in the 3-step chain (`eval_12` - KAG):** The path stopped at "Ava" and the language `Python` was not extracted (whereas the optimized version answered correctly via the document fallback path).
3. **Inability to combine scattered evidence (`eval_13` - Optimized):** The bridging document was not among the top 3 documents and the graph path also remained incomplete.
4. **Incomplete subgraph in a multi-part question (`eval_14` - KAG):** The graph found the relation `Aria -> Ava -> Python` but did not extract `AI Team`.
5. **Lexical penalty for complete answers (`eval_01`, `eval_04` CAG and `eval_02` Optimized):** The answer was fully correct from a human perspective (score 5/5) but received a low `F1` due to length mismatch with the short reference answer.

---

## 10. Limitations

1. No access to hardware-level KV Cache at the API level; preloading is simulated at the application level.
2. Small knowledge base size (7 base facts + supplementary documents), which prevents the scalability advantages of KAG and RAG from fully manifesting on large data.
3. The reranker relies on lexical overlap instead of a neural Cross-Encoder.
4. Latency variance caused by network latency and transient API server errors.

---

## 11. Conclusion

On small, static knowledge bases, **CAG** is the simplest, fastest, and least error-prone option. **KAG**, with its explicit graph structure, provides explainability of the reasoning path, but is highly sensitive to entity extraction quality and reverse traversal coverage. Combining optimized retrieval with a document fallback path (**Optimized Pipeline**) achieves a significant reduction in token consumption (`205` tokens) while delivering the highest `F1` (`0.8051`) and `Faithfulness` (`0.9643`).

---

## License

This project was prepared for educational purposes in the **Large Language Models Engineering** course.
