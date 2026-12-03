# FriendLM / Krishna Engine: project brief (as of 2026-12-02, evening)

This is a complete, factual snapshot of the project so another assistant can help with it. Every number here
comes from a command that was actually run. Nothing below is a projected or claimed result unless marked.

---

## 1. What the project is

**FriendLM** (engine name **Krishna Engine**, cognitive architecture **Krishna Neural Brain / KNB**) is a
small language model **trained from scratch in PyTorch** on a single laptop GPU. Goals: a friendly, informative
chat assistant with memory, reasoning, retrieval, math tools and code execution, all built without
pretrained LLM weights or external LLM APIs.

Hard constraints the owner set:
- Core language model trained from **random initialisation**. No pretrained LM weights, no OpenAI/Claude/Gemini APIs.
- No hardcoded question→answer responses; no faked reasoning, confidence or benchmark numbers.
- Must fit an **RTX 4050 Laptop GPU (6 GB VRAM)**, Intel i5-13420H, **16 GB RAM**, Windows 11.
- Speech/vision may later use optional pretrained components, kept separate from the language core.

## 2. Environment

| Item | Value |
|---|---|
| OS | Windows 11, PowerShell, Python 3.11 venv (`.venv`, managed with `uv`) |
| PyTorch | 2.6.0+cu124 |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6141 MiB |
| Package | `pip install -e .` → console command `friendlm` (entry point `krishna.cli`) |
| Tests | `pytest -q` → **242 passed, 1 skipped** |
| Docker | Docker Desktop installed; images `python:3.12-slim`, `gcc:14` used as the code sandbox |
| Data sources | Kaggle API (CLI logged in) and Hugging Face `datasets` (streaming) |
| Version control | git, commits up to `ae2822b` |

## 3. Repository layout

```
krishna/
  config.py              paths, special tokens, model-size presets, TrainConfig
  cli.py                 the `friendlm` CLI (Typer)
  engine.py              chat engine: router -> model -> tools -> grounding
  model/transformer.py   decoder-only Transformer (RoPE, RMSNorm, GQA, SwiGLU, KV cache, weight tying, grad ckpt)
  model/friendlm.py      FriendLM = Transformer + recurrent memory + optional RLRE + optional KNB brain
  tokenizer/bpe.py       custom byte-level BPE, trained from scratch; tokenizer fingerprints
  data/                  kaggle_engine (discover/approve/download), adapters (CSV/JSON/parquet -> records),
                         cleaning (normalise, PII scrub, placeholder repair, dedup, contamination), prepare
  training/              trainer.py (AMP, grad accumulation, cosine LR, clipping, resume), data.py (mixing)
  brain/                 KNB: reasoning.py (RLRE), modules.py (heads, planner, workspace, ANCF, verifier),
                         labels.py, train.py, runtime.py, learning.py (feedback learning), evaluate.py (ablations)
  memory/episodic.py     SQLite episodic memory (user facts), user-controlled deletion
  rag/                   BM25, trained dense encoder, hybrid index (reciprocal rank fusion)
  router/                learned intent router + AHMRR routing
  tools/                 SymPy math engine, advanced math, DuckDuckGo web search, Docker code sandbox
  evaluation/            conversation gate, perplexity, retrieval metrics, math eval, diagnostics
  osie/                  terminal-assistant subsystem (deterministic command safety, executor, tools)
scripts/hf_download.py   streams capped Hugging Face dataset samples into datasets/raw
scripts/run_foundation.ps1  automatic Stage 1-3 pipeline (tokenizer -> overfit -> pretrain)
datasets/raw|processed   raw downloads / cleaned train-val-test JSONL + tokenised pretrain.bin
checkpoints/             tokenizer.json, model checkpoints (old ones moved to legacy_20261202/)
docs/                    PROGRESS.md, AUDIT.md, HOW_IT_WORKS.md, HCCE_SPEC.md, OSIE_SPEC.md, PAPER_KNB.md, PAPER_TEMPLATE.md
tests/                   test_core, test_brain, test_reasoning, test_memory, test_learning, test_grounding, test_stage0, test_osie
```

## 4. Architecture

### 4.1 Language model (the foundation)
Decoder-only Transformer, all weights random at init:
- Byte-level BPE tokenizer (vocab 8192 by default; 16384 for `pro`), special tokens:
  `<PAD> <UNK> <BOS> <EOS> <SYSTEM> <USER> <ASSISTANT> <END_TURN>`, task tokens
  `<FRIENDLY> <INFORMATION> <REASONING> <MATH> <CODE> <DSA>`, tool tokens
  `<SEARCH> <MEMORY> <TOOL_CALL> <TOOL_RESULT> <DOC> <CITATION>`.
- RoPE, RMSNorm, grouped-query attention, SwiGLU FFN, PyTorch fused SDPA attention, KV cache,
  tied embeddings, GPT-2 scaled residual init, per-task low-rank adapters + task embedding.
- Mixed precision, gradient accumulation, gradient checkpointing, cosine LR with warmup, grad clip 1.0.
- SFT uses assistant-only loss and temperature-based task mixing (`--alpha`).

Size presets (`friendlm model info`; KNB counts measured on the RTX 4050, bf16, seq 512, batch 16):

| Preset | Layers | d_model | heads/kv | Params | Notes |
|---|---|---|---|---|---|
| nano | 4 | 256 | 4/2 | ~4-6M | original baseline |
| tiny | 6 | 384 | 6/2 | ~12M | |
| base | 8 | 512 | 8/4 | ~28-31M | |
| knb-nano | 6 | 320 | 5/1 | 10.76M | 73.8k tok/s, 2.02 GB peak |
| knb-tiny | 8 | 512 | 8/2 | 30.43M | ~45k tok/s, ~3 GB peak, **chosen for the next pretrain** |
| knb-base | 10 | 640 | 10/2 | 54.01M | needs --grad-ckpt above batch 8 |
| knb-advanced | 12 | 768 | 12/4 | ~90M | 2.4 GB / 13k tok/s only with grad checkpointing |

### 4.2 Recurrent conversational memory
Attention-pooled write of each finished turn → LSTMCell or GRUCell → state projected to 4 memory slots →
gated cross-attention read in the middle layer (`x + tanh(alpha) * CrossAttn(x, slots)`, alpha=0 at init so it
is an exact identity until trained). Replaced an older additive design that measurably made replies worse.
Exact facts (e.g. the user's name) go to the SQLite episodic memory, not the LSTM.

### 4.3 RLRE: Recurrent Latent Reasoning Engine
One weight-shared Transformer block iterated 1-8 times on the residual stream:
`h_{t+1} = h_t + g * (B(h_t + e_t + P x) - (h_t + e_t + P x))`, with learned halting (ACT, Graves 2016),
ponder cost in the loss, `g = tanh(beta)`, beta=0 at init (identity). Modes: `fixed` and `act`. Each iteration
has its own KV cache. Off by default (`reason_iters=0`).

### 4.4 KNB brain modules (`krishna/brain/modules.py`)
- **CognitiveHeads**: comprehension heads (intent/task, dialogue act, emotion, complexity, length) on the
  understood state.
- **ResponsePlanner**: predicts a response-plan embedding that conditions only the reply positions.
- **GlobalWorkspace**: shared slots built from module outputs, read by gated cross-attention.
- **ANCF** (Adaptive Neural Cognitive Fusion): learned per-module routing with load-balancing and cost
  penalties; experts include memory read and the reasoner.
- **RelevanceVerifier**: scores whether a reply addresses the context (trained with hard negatives).
- **HCCE runtime**: understand → plan → generate → verify loop (`brain/runtime.py`).
- **Learning cortex** (`brain/learning.py`): learns only from user-APPROVED feedback, with replay,
  unlikelihood, optional EWC, a validation gate and rollback.
All gates initialise to identity so untrained modules cannot damage a trained language model.

### 4.5 Tools and grounding
SymPy math engine (verified results override the model's number), Docker sandbox for code
(no network, memory/CPU limits), DuckDuckGo web search, local hybrid RAG over `./knowledge`, learned router.

## 5. CLI (main commands)

```
friendlm doctor | chat | ask "<q>" | heatmap
friendlm dataset discover|list|approve|download|demo|prepare [--max-per-file N]|stats
friendlm tokenizer train [--vocab 8192] | test
friendlm model info
friendlm train overfit|pretrain|sft|memory|retriever|router|status
    pretrain/sft options: --size --steps --batch --accum --lr --seq --grad-ckpt --resume (sft: --alpha --init)
friendlm brain think|train-reasoning|evaluate-reasoning|modules|architecture|train|train-hcce|evaluate-hcce|
               chat|dashboard|doctor|feedback|learn|rollback|ablation
friendlm evaluate conversation|lm|retrieval|math
friendlm research ablation|calibrate|report
friendlm rag index|search      friendlm memory list|forget|clear      friendlm web / math / dsa run
```

## 6. Data

### 6.1 Sources downloaded
**Kaggle (61 datasets)**, including DailyDialog, PersonaChat, EmpatheticDialogues (two copies), OpenAssistant
oasst1, Cornell movie dialogs, Customer-Support-on-Twitter, SQuAD, TriviaQA, HotpotQA (the 540 MB train file
is skipped; see 7), WikiText, TinyStories, CNN/DailyMail, blog corpus, python-train/test, LeetCode solutions,
Codeforces, MBPP, AIMO, SVAMP, CommonsenseQA, OpenBookQA, GoEmotions, Dolly-15k, Alpaca, Hinglish/code-mixed
Hindi-English sets, plus some off-topic ones (soccer, bridge-crack images, sarcasm headlines).

**Hugging Face (streamed, size-capped)** via `scripts/hf_download.py`:

| Dataset (HF id) | Records | Size | Category |
|---|---|---|---|
| FineWeb-Edu `HuggingFaceFW/fineweb-edu` (sample-10BT) | 69,601 | 300 MB | pretrain |
| FineWeb `HuggingFaceFW/fineweb` (sample-10BT) | 52,296 | 150 MB | pretrain |
| Wikipedia `wikimedia/wikipedia` (20231101.en) | 43,425 | 200 MB | pretrain |
| TinyStories `roneneldan/TinyStories` | 109,875 | 100 MB | pretrain |
| Cosmopedia `HuggingFaceTB/cosmopedia` (web_samples_v2) | 37,308 | 150 MB | pretrain |
| OpenWebMath `open-web-math/open-web-math` | 18,034 | 100 MB | math |
| FineMath `HuggingFaceTB/finemath` (finemath-4plus) | 21,892 | 100 MB | math |
| GSM8K `openai/gsm8k` (main) | 7,473 | 4 MB | math |
| UltraChat `HuggingFaceH4/ultrachat_200k` (train_sft) | 41,903 | 250 MB | conversation |
| OpenAssistant `OpenAssistant/oasst_top1_2023-08-25` | 12,947 | 21 MB | conversation |
| FLAN via `Open-Orca/SlimOrca` | 87,223 | 150 MB | instruction |
| The Stack `bigcode/the-stack-smol` (python/c++/java/javascript/c) | ~10k files | 95 MB | code |

Not obtained: HF DailyDialog/PersonaChat (legacy script datasets, unloadable; Kaggle copies used instead),
MATH, StrategyQA, ProofWriter, PrOntoQA, CLUTRR, ARC, CodeSearchNet, Blended Skill Talk, Project Gutenberg,
Hindi/Telugu Wikipedia.

### 6.2 Processing (`friendlm dataset prepare --max-per-file 50000`)
Normalise (NFC, HTML unescape), placeholder repair (`_comma_`→`,`, `__eou__`, `#PersonN#`), reject records with
unresolved placeholders (`number0`, `N_1`), repair pre-tokenised spacing ("do n't"), PII scrub, MinHash
near-duplicate removal, language/script detection, deterministic train/val/test split, n-gram contamination
filter against the test split, a source policy that excludes DialogSum / PII-masking / scam-helpline data,
fixed EmpatheticDialogues speaker grouping. Writes to `datasets/processed.staging`, then swaps atomically.
`pretrain.bin` is rebuilt automatically when the tokenizer fingerprint changes.

Previous full prepare (Kaggle only, before the HF downloads): ~425k records kept, ~80M estimated tokens,
961k duplicates and 5.7k contaminated records removed. Token share was heavily skewed: code 48%, pretrain 27%,
information 13%, friendly 5%, emotion 4%, math 3%, reasoning 0.1%. The new run adds ~1.6 GB of HF text
(~380M tokens) with much more conversation/instruction data.

## 7. History: what went wrong and what was fixed

1. **Demo-only model**: the first nano model was trained on ~70k tokens of synthetic templates with a 1,187-token
   tokenizer → gibberish ("MaScking"), random numbers, template replies about Rust/GitHub to "hi".
2. **Disk full** (4 GB free) crashed the Kaggle download; space was freed and it resumed.
3. **Out-of-memory in prepare**: a 540 MB JSON was loaded whole; `MAX_JSON_BYTES` lowered 600 MB → 150 MB.
4. **Corrupted processed files**: two prepare processes wrote the same files at once (an orphaned child process);
   processed output was deleted and regenerated. Several Claude Code sessions were working on the repo at the
   same time, which caused repeated collisions; ownership is now coordinated and only one training process may run.
5. **Second model** (trained on Kaggle data): fluent English but replies unrelated to the user ("hi" →
   "I bet you would be really good to have"), `_comma_` in output. Root causes found: friendly SFT dominated by
   empathy prompts, DialogSum summaries and helpline scripts; EmpatheticDialogues roles swapped (assistant
   continued the user's story); ~50% code in pretraining; 35-38% of information answers truncated away;
   reasoning data mostly True/False; stale pretrain.bin with 16,779 `_comma_` tokens; old additive LSTM memory
   made replies worse; Unicode decode crash on the Windows console. All fixed in code (see docs/PROGRESS.md).
6. **Baseline gate result** (old nano_sft, `friendlm evaluate conversation`): context ranking 39% (chance 10%,
   gate 40%), greeting 33%, context-dependent 13%, emotional 25%, artifacts 10% → **FAILED**.

## 8. Current status

| Item | Status |
|---|---|
| Foundation architecture, memory, RLRE, KNB modules, HCCE runtime, learning cortex, ablation harness, OSIE | implemented and unit-tested, **untrained** |
| Data repairs | done |
| Dataset prepare with all fixes and all new data | **running** (`prepare_v2.log`), then atomic swap |
| Tokenizer | must be retrained on the new corpus (current one was trained on old data) |
| Language model on the new data | **not trained yet** |
| Voice (speech-to-text / TTS) and vision | **not implemented** (planned only after the text model passes validation) |
| Paper | template only, no results |

Planned order (validation gate between each stage):
1. `friendlm tokenizer train --vocab 8192` and `friendlm tokenizer test`
2. `friendlm train overfit --steps 150` (sanity check)
3. `friendlm train pretrain --size knb-tiny --steps 30000 --batch 16 --accum 2 --seq 512 --lr 6e-4`
   (~490M tokens, ~3-4 h)
4. `friendlm train sft --size knb-tiny --alpha 0.2 --lr 5e-5` (alpha 0.2 ≈ balanced task mix)
5. `friendlm train memory` (frozen backbone), then `friendlm evaluate conversation` gate
6. Only if the gate passes: `friendlm brain train-reasoning` (fixed, then act), `friendlm brain train`,
   `friendlm brain train-hcce`, then B0-B7 ablations (`friendlm brain ablation`, `friendlm research ablation`)

`scripts/run_foundation.ps1` runs steps 1-3 automatically after the prepare swap, and aborts if any other
`friendlm train|tokenizer|dataset` process is already running.

## 9. Known limitations / honest expectations

- A 30M-parameter model trained on a few hundred million tokens will not reach ChatGPT-level quality. Realistic
  target: short, mostly relevant, fluent replies in its training domains, with tools handling exact math/code.
- All KNB modules (ANCF, planner, verifier, workspace, metacognition) are untrained; whether each helps must be
  shown by the B0-B7 ablations, and negative results should be reported.
- Hindi/Telugu data is small; multilingual tokenizer fertility has not been tuned.
- Several datasets in `datasets/raw` are off-topic and should be excluded by the source policy.

## 10. Useful files to read
`docs/PROGRESS.md` (status and root causes), `docs/HOW_IT_WORKS.md`, `docs/AUDIT.md`, `docs/HCCE_SPEC.md`,
`docs/PAPER_KNB.md`, `krishna/config.py`, `krishna/model/friendlm.py`, `krishna/brain/modules.py`,
`krishna/brain/reasoning.py`, `krishna/data/prepare.py`, `scripts/hf_download.py`.
