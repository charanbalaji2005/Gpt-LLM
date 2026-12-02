# FriendLM: Resource-Aware Hybrid Transformer-LSTM Architecture with Adaptive Retrieval and Tool-Augmented Reasoning for Small Language Models

> Template. Every number must come from `experiments/` or `krishna_state.sqlite`.
> **Verify every reference yourself** (Google Scholar / the original PDF) before submitting: the list
> below was written from memory and authors, years or venues may be wrong.

## Abstract (≈200 words, write last)
Problem (small LMs on 6 GB GPUs) → approach (from-scratch Transformer-LSTM + adaptive controller over
memory, RAG, web, math and code tools) → key measured result (B7 vs B6 quality and latency) → limitation.

## 1. Introduction
* Motivation: on-device assistants, privacy, cost; small models lack knowledge and exact reasoning.
* Gap: tool/retrieval augmentation is usually always-on or decided by large models.
* Contributions (only claim what experiments support):
  1. A from-scratch hybrid Transformer-LSTM conversational model with task adapters, trainable on one laptop GPU.
  2. AHMRR, a resource-aware controller that selects component subsets with a measured-latency, context-budgeted objective.
  3. A reproducible pipeline (Kaggle manifest, contamination filtering) and an ablation over 8 configurations.

## 2. Related work (verify each)
* Transformers and efficiency: Vaswani et al. 2017 (Attention Is All You Need); Su et al. 2021 (RoFormer/RoPE);
  Shazeer 2020 (GLU variants); Ainslie et al. 2023 (GQA); Zhang & Sennrich 2019 (RMSNorm).
* Recurrent / memory-augmented Transformers: Dai et al. 2019 (Transformer-XL); Bulatov et al. 2022 (Recurrent Memory Transformer).
* Retrieval: Lewis et al. 2020 (RAG); Karpukhin et al. 2020 (DPR); Lee et al. 2019 (ORQA, inverse cloze task);
  Robertson & Zaragoza 2009 (BM25); Cormack et al. 2009 (Reciprocal Rank Fusion).
* Tools and adaptive retrieval: Schick et al. 2023 (Toolformer); Asai et al. 2023 (Self-RAG);
  Jeong et al. 2024 (Adaptive-RAG); Chen et al. 2023 (FrugalGPT, cost-aware cascades).
* Small models: Eldan & Li 2023 (TinyStories).
* Data: Brown et al. 2020 (13-gram contamination analysis in GPT-3).
State precisely how AHMRR differs (joint subset selection over five components with measured latency,
a context-budget interaction term, and online failure adaptation, for small from-scratch models).

## 3. Method
3.1 Architecture: equations for RMSNorm, RoPE, GQA, SwiGLU, task adapters (`model/transformer.py`).
3.2 Gated LSTM memory: `x ← x + σ(W[x;P(h)])·P(h)`, turn-level LSTM update, TBPTT (`model/friendlm.py`).
3.3 Episodic memory scoring and contradiction handling (`memory/episodic.py`).
3.4 Retrieval: BM25, from-scratch dual encoder with InfoNCE + hard negatives, RRF (`rag/`).
3.5 Verified tools: math verification procedures; sandbox isolation (`tools/`).
3.6 **AHMRR**: objective J(a|q), gain model, context-budget term, online failure adaptation, λ calibration (`router/ahmrr.py`).
Algorithm box: pseudo-code of `KrishnaEngine.respond`.
3.7 Complexity: subset search O(2^m) with m = 5 (32 evaluations, negligible); KV-cached generation O(T) per token.

## 4. Experimental setup
* Data: table from `friendlm dataset list --status downloaded` (id, license, size, checksum) + `dataset stats`.
* Tokenizer: vocab size; fertility per language (`tokenizer test`).
* Models: `model info` table (exact parameters).
* Hardware: RTX 4050 Laptop 6 GB, i5-13420H, 16 GB RAM; tokens/s and peak VRAM from `train status` / SQLite.
* Training: steps, batch, LR schedule, wall-clock per stage (`research report` → runs.csv).
* Seeds: run each configuration with ≥ 3 seeds; report mean ± std.

## 5. Results (each table ← command)
| Table | Command |
|---|---|
| T1 Perplexity per stage (pretrain → SFT → memory) | `friendlm evaluate lm --checkpoint …` |
| T2 Retrieval: BM25 vs dense vs hybrid | `friendlm evaluate retrieval` |
| T3 Math: unaided vs tool-assisted, tool coverage | `friendlm evaluate math` |
| T4 Ablation B0–B7: quality, latency mean/p95 | `friendlm research ablation` |
| T5 AHMRR strategy distribution per task | `research report` → routing.csv |
| F1 Loss curves | metrics.csv |
| F2 Quality–latency Pareto plot of B0–B7 | ablation.json |
| T6 Human evaluation (naturalness, consistency; 1–5, ≥ 3 raters, blind) | your study |

## 6. Ablations and analysis
Task adapters on/off (`train sft --no-task-tokens`), LSTM on/off (B0 vs B1), learned vs rule router
(`chat --router rule|learned`), context budget sizes, λ sensitivity, failure cases with examples.

## 7. Limitations
Small model capacity; proxy metrics; hand-set benefit prior; sandbox strength depends on backend;
web results vary over time (cache and date your runs); limited Telugu/Hindi data.

## 8. Ethics
Dataset licenses and PII scrubbing; the model states it is an AI; no mental-health diagnosis;
web content treated as untrusted; code execution isolated.

## 9. Reproducibility
Release code, manifest with checksums, configs, seeds, `krishna_state.sqlite` exports and checkpoints
(where licenses allow).
