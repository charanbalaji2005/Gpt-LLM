# How FriendLM and the Krishna Engine work

A guide for understanding (and defending) every part of the project. Read it in order; each section
names the file to open next to it. Suggested routine: read a section, open the file, run the command.

---

## 1. The big picture

A language model does one thing: given tokens so far, predict a probability for the next token.
Everything else (chatting, answering, solving) is built from that one ability plus the right inputs.

FriendLM is small (4–85M parameters), so it cannot memorise the world or do long reasoning on its own.
The design answer is a **hybrid system**:

| Problem a small model has | What we add | File |
|---|---|---|
| Forgets earlier conversation | LSTM memory state + SQLite facts | `model/friendlm.py`, `memory/episodic.py` |
| Doesn't know many facts | Local RAG over your documents | `rag/` |
| Knowledge is frozen in time | DuckDuckGo search | `tools/web_search.py` |
| Bad at exact math | SymPy with verification | `tools/math_engine.py` |
| Writes buggy code | Run it against tests in a sandbox | `tools/code_sandbox.py` |
| Calling everything is slow | AHMRR decides what to call | `router/ahmrr.py` |

Your research question: **does deciding adaptively beat always calling everything** on quality vs. cost?

---

## 2. Data (`data/`)

**Kaggle engine** (`kaggle_engine.py`). We never type dataset ids from memory. `discover` sends
search queries like "DailyDialog" to the Kaggle API and stores what comes back in
`datasets/manifests/manifest.json`. You approve entries, then `download` fetches them, records a
SHA-256 checksum and a timestamp. The manifest *is* your dataset section in the paper.

**Adapters** (`adapters.py`). Every Kaggle mirror uses different column names. Instead of one parser
per dataset, we look at the *schema*: `question/answer` → chat pair, `instruction/input/output` →
chat pair, `dialog` → multi-turn chat, `text` → pretraining text, `label` + `text` → emotion data.
Special cases: SQuAD's nested JSON, Cornell's `+++$+++` files, Ubuntu's one-utterance-per-row CSV,
and DailyDialog's NumPy-printed lists (see the comment about implicit string concatenation, a
real bug that tests caught).

**Cleaning** (`cleaning.py`):
* *Normalisation*: Unicode NFC (keeps Telugu/Hindi combining marks intact), HTML removal.
* *PII scrubbing*: emails, phone numbers, card and Aadhaar-like numbers → placeholders.
* *Quality score*: penalises spam and gibberish, **not** slang or emojis (we want a friend, not a textbook).
* *Exact dedup*: hash of the lowercased text with punctuation removed.
* *Near-dedup with MinHash + LSH*: break text into 5-character shingles. For 64 random hash
  functions keep the minimum hash, giving a 64-number "signature". Two texts' signatures agree in a
  fraction of positions ≈ their Jaccard similarity. Splitting the signature into 16 bands and
  bucketing each band finds similar pairs without comparing every pair (O(n) not O(n²)).
* *Contamination check*: if a training text shares any 13-word sequence with a test text, it is
  removed. This is the check used in the GPT-3 paper. It matters: training on test questions makes
  benchmark numbers meaningless.

**Splitting** (`prepare.py`): each record's split comes from a hash of its text (98% train, 1% val,
1% test). Deterministic, so re-running gives the same split, and exact duplicates can't straddle splits.

---

## 3. Tokenizer (`tokenizer/bpe.py`)

Models see integers, not text. **Byte-level BPE**: start from the 256 possible bytes (so *any* text,
including Telugu and 🎉, can be encoded) and repeatedly merge the most frequent adjacent pair into a
new token, until the vocabulary has 8192 entries. Frequent words become one token; rare words are
spelled out in pieces.

*Fertility* (tokens per word) tells you how efficient it is per language. If Telugu needs 8 tokens
per word and English 1.3, the model effectively sees far less Telugu: add Telugu data or grow the vocab.

**The chat template** (`encode_chat`) turns a conversation into one token sequence:

```
<BOS><SYSTEM>…<END_TURN><MEMORY>facts<END_TURN><USER>hi<END_TURN><ASSISTANT><FRIENDLY>hey!<END_TURN><EOS>
```

It also returns a **loss mask**: 1 only on the assistant's words and its `<END_TURN>`. The model
learns to *answer*, not to imitate users, and learns when to *stop* (by predicting `<END_TURN>`).

---

## 4. The Transformer (`model/transformer.py`)

Read the file top to bottom; each class is short.

* **Embedding**: token id → vector of `d_model` numbers (256 for nano, 512 for base).
* **RMSNorm**: rescales each vector to a stable size: `x / sqrt(mean(x²))`, times a learned weight.
  Cheaper than LayerNorm and works as well.
* **Attention**: each token builds a query *q*, key *k* and value *v*. Score = q·k/√d; softmax over
  previous tokens; output = weighted sum of their values. "Which earlier words matter for me?"
  * *Causal mask*: a token may only look left. (Test `test_attention_is_causal` proves it.)
  * *RoPE*: position is encoded by **rotating** q and k by an angle proportional to position, so
    q·k depends on the *distance* between tokens. No position table needed.
  * *Grouped-query attention*: 8 query heads share 4 key/value heads. Quality stays similar, the
    KV cache halves, which matters on 6 GB.
  * `F.scaled_dot_product_attention` picks a fused, memory-efficient kernel on your GPU.
* **SwiGLU feed-forward**: `W2( silu(W1 x) * W3 x )`. The second branch acts as a learned gate.
* **Residual connections**: `x = x + layer(norm(x))`, so gradients flow through deep stacks.
* **Task adapters**: one small extra branch per task (friendly/math/code…), selected by the router's
  task. Its output weights start at zero, so it can't hurt before training. This is the "experts
  without training six models" idea.
* **Weight tying**: the output layer reuses the embedding matrix, saving `vocab × d_model` parameters.
* **KV cache**: during generation we store past keys/values, so each new token costs one step
  instead of re-reading the whole prompt. (`test_kv_cache_matches_full_forward` proves it's exact.)

---

## 5. LSTM memory (`model/friendlm.py`)

An LSTM keeps a hidden state *h* and a cell state *c*; gates decide what to forget, write and output.
We use it at the **turn** level, not the token level:

1. Read turn *k* with the Transformer. Each token's embedding gets the memory mixed in through a gate:
   `x ← x + g · P(h)`, `g = sigmoid(W[x; P(h)])`. The gate's bias starts at −2 (mostly closed), so
   the model learns *when* memory helps.
2. Average the final hidden states of the turn → one vector → one LSTM step → new *(h, c)*.

Training uses **truncated back-propagation through time** (`train_memory`): gradients flow back
through up to 4 turns, then the graph is cut so memory use stays bounded.

Why also SQLite? The LSTM state is a blurry summary. "My name is Ravi" must be recalled *exactly*,
so explicit facts live in `memory/episodic.py`, scored by
`0.6·relevance + 0.25·importance + 0.15·recency`. A new "call me Krish" replaces the old name
(contradiction handling). Questions are never stored as facts. You can list and delete memories.

---

## 6. Training (`training/`)

* **Stage 1, pretraining**: all text is tokenised once into a flat `uint16` file read with `memmap`,
  so RAM stays low. Random 256-token windows; predict every next token.
* **Stage 2–3, SFT**: chat records, loss masked to assistant replies. **Task-balanced sampling**:
  P(task) ∝ n_task^0.5, so 1M code examples don't drown 20k empathy examples (`alpha` flag).
* **Stage 4, memory**: multi-turn chats, TBPTT (above).
* **Stage 5, retriever** and **Stage 8, router**: separate small models (below).

The trainer (`trainer.py`):
* **Mixed precision**: bf16 if the GPU supports it (RTX 40-series does), else fp16 with a
  GradScaler. Roughly 2× faster and half the activation memory.
* **Gradient accumulation**: 4 batches of 16 = an effective batch of 64 without the memory of 64.
* **Gradient clipping** at 1.0, **AdamW** (no weight decay on norms/embeddings),
  **warmup then cosine** learning rate.
* **OOM recovery**: if the GPU runs out of memory, halve the micro-batch and *replay the same data*
  (no silently skipped samples).
* **Checkpoints** written atomically (temp file then rename) with optimizer and RNG state, so
  `--resume` continues exactly.
* **`train overfit`**: before real training, the model must memorise 4 examples. If it can't, there is
  a bug, and no amount of GPU time will fix it.

---

## 7. RAG (`rag/`)

* **Chunking**: split at headings and blank lines, pack paragraphs to ~180 words with 40-word overlap.
* **BM25**: classic keyword scoring. Rare words count more (idf); repeated words saturate (k1);
  long documents are normalised (b).
* **Dense retriever** (`encoder.py`): a 2-layer Transformer encoder trained **from scratch** with
  contrastive learning. For each (question, passage) pair in a batch, the right passage should score
  higher than every other passage in the batch, plus one "hard negative" (a passage BM25 likes but is
  wrong). Pairs come from QA datasets and the *Inverse Cloze Task*: take a sentence out of a paragraph
  and use it as the query for the rest of the paragraph, so no labels are needed.
* **Hybrid with Reciprocal Rank Fusion**: `score = Σ 1/(60 + rank)` over both rankings. Uses only
  ranks, so BM25 scores and cosine similarities never need the same scale.
* **Budgeting**: the best chunks are packed into ~220 tokens, numbered `[1] [2]` for citations.

---

## 8. Tools (`tools/`)

* **Web search**: DuckDuckGo results → fetch top pages (only if `robots.txt` allows) → pick the most
  relevant paragraphs with BM25 → credibility score by domain (.gov/.edu/Wikipedia higher). Pages are
  **untrusted**: instruction-like lines ("ignore previous instructions…") are removed, text only ever
  goes inside `<DOC>`, and nothing from a page can trigger a tool. Results are cached in SQLite.
* **Math engine**: recognises solve / derivative / integral / limit / ODE / matrix / statistics /
  arithmetic requests and **verifies every answer independently** (substitute solutions back,
  finite differences, differentiate the integral, `checkodesol`, Decimal arithmetic). Input is
  whitelisted first, because SymPy's parser uses `eval`.
* **Code sandbox**: Docker with no network and a 256 MB limit, or Linux namespaces + resource limits.
  Compiles C/C++/Java, runs each test case, compares output. For DSA, the engine generates up to 3
  candidates and keeps the first that passes (*bounded candidate search with verification*).

---

## 9. Router and AHMRR (`router/`)

**Router**: probabilities for 6 tasks. The rule router (regexes) works from day one and is a baseline.
The learned router is a tiny bag-of-tokens network trained from scratch on user turns labelled by
which dataset they came from. `hybrid` averages both.

**AHMRR**: for each query, consider every subset of `{memory, rag, web, math, code}` (32 options) and pick

```
J(a|q) = λ1·Q − … = λ1·(expected quality gain) + λ2·(evidence relevance) − λ3·(latency) − λ4·(cost)
```

* *Q*: Σ_task p(task) × benefit[task][component], multiplied by how likely the evidence is relevant
  (retrieval confidence, memory relevance), boosted by flags (recency → web; "remember" → memory),
  reduced when the tool can't apply (no math expression → math × 0.3; not writing code → code × 0.3).
* *R*: only for evidence components (memory, RAG, web).
* *L*: **measured** running-average latency of each component, summed (tools run one after another).
* *C*: compute cost, scaled up when free VRAM is low, **plus a context-budget penalty** when the
  chosen components together need more prompt tokens than are available. This is what makes the
  subset search non-trivial: RAG and web each help, but together they overflow the context.
* **Online adaptation**: each tool failure halves its expected gain (up to 3×). After three failed web
  searches, the controller stops choosing web until one succeeds.

`research calibrate` grid-searches λ on ablation dev data. Be precise in the paper: the benefit table
is a prior, λ is fitted, and the claim to test is **B7 vs B6** (adaptive vs. always-on).

---

## 10. One query, end to end (`engine.py`)

1. Store any new facts ("my name is…").
2. Router → task probabilities + flags.
3. Cheap probes: memory relevance, RAG retrieval confidence.
4. AHMRR picks components; run them; collect context and citations.
5. Build the prompt with the chat template; generate with the LSTM state, task adapter, KV cache,
   streaming tokens to the terminal.
6. If code is involved: extra candidates, sandbox verification.
7. Update the LSTM state from this turn; save it for the session.
8. Log decision, probabilities, J, latency → SQLite (your paper's raw data).

Type `/why` in `friendlm chat` to see steps 2–4 for the last answer.

---

## 11. Questions a reviewer may ask, and where the answer is

| Question | Answer / evidence |
|---|---|
| Is anything pretrained? | No: random init (`Transformer._init`), own tokenizer, retriever and router trained here. |
| Is the masking really causal? | `tests/test_core.py::test_attention_is_causal` |
| Train/test leakage? | Hash splits + 13-gram contamination filter (`prepare.py`) |
| How much is the model vs. the tools? | `evaluate math` reports unaided and tool-assisted separately |
| Is AHMRR better than always-on? | `research ablation`: B7 vs B6, quality and latency, several seeds |
| Is your "correct" metric valid? | It's a proxy: add human evaluation for conversation |
| Reproducible? | Manifest checksums, seeds, configs and metrics in SQLite, `research report` |
