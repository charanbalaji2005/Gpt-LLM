# FriendLM / Krishna Engine — Failure Audit (2026-12-01)

Scope: the `checkpoints/nano_memory/best.pt` chat failures. Everything below was checked against
the code and the processed data on disk. The model has **not** been retrained as part of this audit.

## 1. Root causes

| Symptom | Root cause (verified) |
|---|---|
| Model repeats a few memorised replies for everything | **Data.** `datasets/processed/train` holds ~680 chat records, almost all from `krishna/data/demo.py`: 12 friendly pairs ×30, 3 info QAs ×20, 4 code items ×25, one 4-line transcript ×40. The pretraining corpus is 5 records / 7.8K chars. The model memorises, it does not generalise. |
| "Nice, what did you build?" everywhere | **Memory stage collapsed the model.** `train_memory` fine-tuned *all* weights at full LR on conversations with ≥2 assistant turns — in the demo data that is only the repeated `Hi → Hey! What's up? → Just finished coding → Nice, what did you build?` transcript. `nano_memory` is also preferred over `nano_sft` by `find_checkpoint`. |
| "2+2" → "Total = 17", while the tool says 4 | **No tool-use training + no grounding.** No training example contains a `<TOOL_RESULT>` the reply must copy; every math example is the "Ravi has N apples… Total = a + b" word-problem template, so `<MATH>` → "Total = …". The engine then shown model text unconditionally. |
| "What is your name?" → GPU answer | **Routing + no identity data.** "what is" matched the `information` rule → RAG retrieved the only GPU passage. There was no identity training data; system prompt said "FriendLM", not Krishna. |
| "What is previous chat?" → unrelated | **No recall mechanism.** Nothing stored exact messages; the model was asked to reconstruct them. |
| Code requests → chit-chat | Too few code examples (4 unique) and no check that a code request produced code. Sandbox failure returned the raw (non-code) reply. |

Checked and found **correct**: assistant-only loss masking and label shift (`encode_chat` + `test_chat_loss_mask_only_on_assistant`), BOS/EOS/END_TURN handling, KV-cache equivalence, train/inference chat template (same `encode_chat`, same `SYSTEM_PROMPT` constant).

## 2. Changes made

| Area | File | Change |
|---|---|---|
| Tool grounding | `krishna/grounding.py`, `engine.py` | Structured `ToolOutput` (tool, input, status, result, verified, evidence, latency, error). A **verified** math result is authoritative: if the model's final number/expression disagrees, the reply is rebuilt from the tool result. `Response.raw_model_text` and `Response.source` keep raw-model vs system behaviour separable for evaluation. |
| Verification | `grounding.verify` | Checks: non-empty, n-gram loop, stale repeat of an earlier unrelated reply, math consistency, code present (real code body), identity. Bounded regeneration (`max_regenerations=2`), then an honest abstention message. |
| Router | `router/router.py` | Bare expressions (`2+2`, `10*5`) force math; word operators (plus, multiplied by, squared…); identity and recall flags; identity/recall no longer routed to `information`. |
| Math NL | `tools/math_engine.py` | `normalize_math`: "What is 2+2 in math?", "15 multiplied by 20", "x squared minus 5x plus 6 equals zero", "find the derivative of…", "integrate sin x". Still whitelisted SymPy parsing, no `eval` of user text. |
| Identity | `krishna/identity.py` | Configurable via `identity.json` (default **Krishna, powered by FriendLM**); one system prompt shared by training and inference; identity facts placed in `<MEMORY>` for identity questions; templated fallback only when the model fails the check. |
| Memory | `memory/episodic.py`, `engine._recall` | Exact transcript table with provenance (`user` / `model` / `tool_grounded` / …), per user+session isolation, deletion on reset. Recall questions are answered from stored messages. Generated text is never promoted to facts (only user utterances are mined). |
| Code | `engine._verify_code` | Generation separated from execution: static check (has code, Python `ast` syntax) always runs; sandbox runs only if Docker/namespace sandbox exists; otherwise labelled "generated but NOT executed". No silent host execution. |
| Decoding | `inference/generate.py` | Task-specific policies (math greedy, code T=0.2, chat T=0.8). |
| Memory training | `training/trainer.py`, `cli.py` | Backbone LR ×0.1 (`--backbone-lr-mult`), 50% single-turn SFT replay (`--replay-ratio`). |
| Data | `data/demo.py` | Tool-grounded arithmetic/symbolic examples with `context` (1,562 train records after prep), 60 identity pairs, 153 multi-turn chats surviving MinHash dedup, 40 basic code tasks. Still synthetic. |
| Tests | `tests/test_grounding.py` | 45 regression tests (routing, NL math, grounding, identity, recall, session isolation, code with/without sandbox). |

## 3. Results actually measured

`pytest -q`: **69 passed, 1 skipped**.

Live run, unchanged `nano_memory` checkpoint, CUDA:

| Query | Raw model text | Shown | Source |
|---|---|---|---|
| Hi | Hey! What's up? | same | model |
| What is your name? | Nice, what did you build? | I'm Krishna, … powered by FriendLM … | identity_fallback |
| What is 2+2? | Total = 17. | 2+2 = 4 | tool_grounded |
| What is previous chat? | – | exact transcript | transcript |
| 2+2 | Total = 17 | 2+2 = 4 | tool_grounded |
| Write a Python code | Nice, what did you build? | uncertainty message | abstain |
| Calculate 15 multiplied by 20 | Total = 30 + 15 … | 15 * 20 = 300 | tool_grounded |

**Raw model accuracy did not change: it is still wrong on every non-greeting query above.** The system now
refuses to show contradicted or irrelevant answers; it does not make the model smarter.

## 4. Required next steps (not done here)

1. `friendlm dataset demo && friendlm dataset prepare` to regenerate data with the new curriculum, then retrain
   tokenizer → pretrain → SFT → memory (the system prompt changed, so old checkpoints are mismatched).
2. Real data via `friendlm dataset discover/approve/download` (Wikipedia-style text, instruction data, GSM8K-style
   math, code instructions, multi-turn dialogue), with license review. The demo corpus cannot produce a capable model.
3. Benchmarks with held-out sets, reporting `raw_model_text` accuracy and system accuracy separately
   (identity, arithmetic exact-match, recall, code pass@k, hallucination/abstention rate).
4. Install Docker Desktop for sandboxed execution (`docker run --rm hello-world`).
5. Not implemented in this pass: semantic/preference memory tiers, citation validity checks, multi-language code
   execution tests, preference optimisation, gradient-checkpointed Tiny/Base memory measurements.
