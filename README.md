# On-Premise RAG & vLLM Benchmark Suite (TOBB ETÜ Regulations)

Evaluation scripts, load-testing harnesses, and benchmark documentation for an on-premise Retrieval-Augmented Generation (RAG) system serving 56 TOBB ETÜ institutional regulation documents with **vLLM**, **Open WebUI**, and the **Qwen2.5** model family (`1.5B`, `7B-AWQ`, and `32B-AWQ`).

> **Full Technical Report:** [`Vllm_Rag rapor .pdf`](Vllm_Rag%20rapor%20.pdf) *(update path if moved to `docs/`)*

## Architecture Overview

- **Stage 1 — Single-Node Edge GPU (`tm216-6`, Quadro RTX 4000, 8 GB VRAM):** Served `Qwen2.5-7B-Instruct-AWQ` (4-bit weights ~5.2 GB) via `vLLM` and `Open WebUI` with `ChromaDB`, `intfloat/multilingual-e5-large` embeddings, and `BAAI/bge-reranker-v2-m3`.
- **Stage 2 — Distributed Split Deployment (`barbaros`, Quadro RTX 8000, 49 GB VRAM):** Hosted `Qwen2.5-32B-Instruct-AWQ` with prefix caching over an SSH tunnel (`ssh -L`) while keeping `Open WebUI` on the 8 GB workstation.

## Key Benchmark Highlights

### 100-Concurrent Load Test (`Qwen2.5-7B-Instruct-AWQ`, 8 GB VRAM)

| Configuration (`max_num_seqs` / `max_model_len`) | Throughput | Success Rate | Mean Latency |
| :--- | :--- | :--- | :--- |
| `16` / `4096` *(optimal)* | **407.71 tok/s** | **100% (100/100)** | 92.08 s |
| `32` / `4096` | 366.12 tok/s | 100% (100/100) | 114.55 s |
| `100` / `4096` | 343.66 tok/s | 100% (100/100) | 121.23 s |
| `1` / `4096` *(300 s timeout)* | 37.89 tok/s | 16% (16/100) | 151.34 s |

### Retrieval & End-to-End RAG Tuning (`n = 87` Turkish regulation queries)

- **Recall@5:** `78.2%` (Dense-only baseline) $\rightarrow$ **`82.8%`** (Hybrid BM25 + Dense + Cross-Encoder Reranker).
- **`TOP_K` Optimization (`15` $\rightarrow$ `5`):** Zero recall/MRR drop while cutting average context by **33.7%** (`1,081` $\rightarrow$ `717` tokens) and E2E latency by **13.6%** (`12.44 s` $\rightarrow$ `10.74 s`).
- **32B-AWQ Baseline (`barbaros`, 15 sequential requests):** **0.103 s** mean TTFT (`0.098–0.112 s`), **19.94 tok/s** mean throughput, and ~39.3 GB VRAM allocation.
- **Faithfulness Audit:** Manual 11-question evaluation across *in-scope*, *out-of-scope*, and *adversarial* prompts, flagging source-misattribution hallucinations as a priority guardrail.

## Repository Contents

- `test_model.py` / `test_7b.py` — Single-user inference and prompt checks.
- `vllm_load_test.py` — Concurrent load-testing harness for `vLLM` batch/context sweeps.
- `generate_ground_truth.py` — Ground-truth QA dataset generation (`ground_truth_remapped.jsonl`).
- `eval_retrieval_metrics.py` — Retrieval-only `Recall@k` and `MRR` evaluation against Open WebUI.
- `eval_e2e_ttft.py` — End-to-end streaming TTFT, retrieval, and generation latency profiler.
- `Vllm_Rag rapor .pdf` — Complete internship technical report and hardware logs.

## Context

Developed during an AI Infrastructure & LLMOps research internship at **TOBB University of Economics and Technology (TOBB ETÜ)** (July–September 2026).
