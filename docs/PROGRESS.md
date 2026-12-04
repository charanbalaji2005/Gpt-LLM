# FriendLM / Krishna Neural Brain: progress report

Owner: Claude session `friendlm-2e` (assigned by the user 2026-12-02). Other sessions: friendlm-14 and friendlm-d8
stopped (their work merged); friendlm-32 was also told to proceed by the user and has an automatic foundation
pipeline armed (`scripts/run_foundation.ps1`) that stands down if another `friendlm train|tokenizer|dataset`
process is running. **Only one training process may run at a time.**

Every number below was produced by a command that was actually run. Nothing here is a projected result.

## Status (2026-12-02, evening)

| Phase | Item | Status |
|---|---|---|
| 1 | Git checkpoints, merge of three sessions, diagnostics merged | done (`a83bf33` … `20af053`) |
| 2 | Stage-0 data and training repairs | code done + tested; **fixed `dataset prepare` running** (`prepare_v2.log`) |
| 3 | Retrain nano from random init | **not started**: the user will run the commands after the data swap |
| 4 | Validation gate (`friendlm evaluate conversation`) | implemented, thresholds fixed; old nano_sft FAILS (baseline) |
| 5 | KNB modules (memory, RLRE, heads, planner, workspace, ANCF, verifier, metacognition, learning) | implemented + tested, **untrained** |
| 6 | HCCE (understand -> plan -> generate -> verify) | implemented in the brain runtime, **untrained** |
| 7 | B0-B7 ablation harness, reasoning eval (unaided vs tools) | implemented; no results yet (needs trained checkpoints) |
| - | OSIE (terminal assistant) | deterministic safety/executor/tools/planner/terminal done; neural command model needs training |
| - | Rename to "gpt" | **waiting for the user to define the scope** |

Tests: `pytest -q` -> **242 passed, 1 skipped** (incl. friendlm-d8 HCCE additions, c5ac35f, verified by friendlm-2e).

## Stage-0 root causes (measured on the real checkpoints and data)

| Symptom | Verified cause | Fix |
|---|---|---|
| "yes" -> empty reply, CLI exits | per-token decode of split multi-byte chars -> U+FFFD -> UnicodeEncodeError on cp850 | UTF-8 stdio, StreamDecoder, chat loop survives errors |
| "soap" -> Python code, later turns `p[2]` | learned router miscalibrated (p=1.00 code); bad reply fed back as history | short no-keyword input -> conversation; only verified replies in history |
| Unrelated / "I'm sorry to hear that" replies | pretraining ~50% code; friendly SFT dominated by empathy prompts, summaries, helpline scripts; 35-38% of info answers truncated away; reasoning True/False; 60% of math replies <= 2 words | source policy, answer-aware fitting, short-reply cap, token-share mixing, reasoning with dataset explanations |
| Speaker roles swapped (EmpatheticDialogues) | ragged CSV rows dropped by pandas (~50% of turns); grouping restarted every 5000 rows | stdlib CSV for ragged files; DialogGrouper across chunks by speaker/order |
| `_comma_`, `number0` in replies | placeholders; stale pretrain.bin (16,779 `_comma_` tokens) | placeholder repair/filter; fingerprinted bin rebuilds automatically |
| Memory-stage loss exactly 0.0 | logged ONE conversation; replies truncated away; empty steps still decayed weights | per-turn fitting, skipped/counted empty turns, 10-conv mean, frozen backbone, memory-gain gate |
| Old checkpoint + new tokenizer | only vocab size checked | tokenizer fingerprint in every checkpoint |
| LSTM memory made replies worse | mean-pooled vector added to every embedding from step 0 | attention-pooled LSTM/GRU write + gated cross-attention read, identity at init |

Baseline (old nano_sft, `experiments/validation/nano_sft_20261202_155249.*`): context ranking 39% (chance 10%,
gate 40%), greeting 33%, context-dependent 13%, emotional 25%, artifacts 10% -> **gate FAILED**.

## Hardware (measured, RTX 4050 Laptop 6 GB, bf16, seq 512, batch 16)
nano 5.97M 98.8k tok/s 1.54 GB · knb-nano 10.8M 73.8k tok/s 2.02 GB · 23M 48.8k tok/s 2.96 GB · 45M 28.5k tok/s
4.22 GB · 90M 6.0k tok/s 6.40 GB (spills; 13.2k tok/s at 2.41 GB with grad checkpointing).
Full nano with every KNB module: 9.01M parameters (`friendlm brain architecture --size nano`).

## OSIE (measured)
Validator 30/30 labelled risk classes, 0 unsafe commands allowed to auto-run, 0.09 ms per command. Executor tests:
timeout kills the process tree, secrets are not passed to child processes, blocked commands never run even after
"y", explain mode never executes. Diagnose on this PC: C:\ 93.9% full (27.9 GB free).

## What the user runs next (after `prepare_v2.log` shows "processed data swapped in" and "EXIT 0")
```
friendlm tokenizer train --vocab 8192
friendlm train overfit
friendlm train pretrain --size nano --steps 5000 --batch 16 --accum 4 --seq 512
friendlm train sft --size nano --steps 3000 --batch 16 --accum 2 --seq 384
friendlm train memory --size nano --steps 1000
friendlm evaluate conversation --size nano          # Phase-4 gate
# only after the gate passes:
friendlm brain train-reasoning --size nano --mode fixed --iters 4
friendlm brain train --size nano --steps 2000       # heads, planner, workspace, ANCF, verifier
friendlm brain train-hcce --size nano               # hard-negative verifier + memory scorer (friendlm-d8, c5ac35f)
friendlm brain evaluate-hcce --size nano
friendlm brain ablation --size nano                 # B0-B7
friendlm brain evaluate-reasoning --size nano
```

## Open items
* Train and validate the foundation model (blocking everything learned).
* Neural OSIE command model: `friendlm terminal dataset`, then `dataset prepare --only osie/templates --append`, SFT.
* PTY/ConPTY interactive sessions and the web terminal frontend (OSIE 4, 18) are not implemented.
* Speech (auditory cortex), vision and the spiking-network experiment from the KNB spec are not implemented.
* Rename scope ("gpt") awaits the user.

## FriendLM V2 / KNB-V2 implementation inventory (2026-12-02, night)

Legend: **impl** = code exists and is wired into the CLI · **tested** = automated tests with real assertions ·
**trained** = trained on real data with saved results · **validated** = passed a held-out evaluation gate.
Nothing in V2 is trained or validated yet: the foundation model (knb-tiny pretrain, started by friendlm-32 at
20:47, run 13) must pass `friendlm evaluate conversation` first. Full suite: **312 passed, 2 skipped**.

| Spec | Module | Status | Where / command |
|---|---|---|---|
| 2 | MHA/MQA/GQA, sliding-window local+global (trimmed KV cache), MLA compressed KV, GLU variants, RoPE scaling | impl, tested | model/transformer.py · `--set attn_type=mla` |
| 3 | Multi-token prediction heads (causal, aligned, lambda_mtp) | impl, tested | `train mtp` |
| 4 | Sparse MoE FFN (top-k, capacity, shared expert, balance + z-loss, collapse detection) | impl, tested | `--set ffn_type=moe`, knb-v2-moe |
| 7 | Contrastive embeddings (InfoNCE, semi-hard triplet, SupCon), held-out retrieval eval | impl, tested | `train contrastive` |
| 8 | Concept engine (hierarchy, bottleneck, composition, unseen-pair eval) | impl, tested (synthetic) | `train concepts` |
| 9 | Knowledge graph (provenance, verified flag), GCN/GAT/R-GCN, link prediction, multi-hop | impl, tested | `kg extract/path/train` (synthetic family KG MRR 0.067 vs chance 0.022) |
| 10-11 | Causal (SCM intervention, counterfactual, confounding, temporal) + abstract (analogy, sequences, composed rules w/ held-out compositions, abduction, CSP) environments | impl, tested | `train causal`, `train rlvr --domains ...` |
| 12, 15 | World model (ensemble GRU, uncertainty, contrastive) + goal agent (plan in imagination, verify in env, replan) | impl, tested (grid world) | `train world-model` |
| 13-14 | RLRE (fixed/ACT halting, ponder cost) | impl, tested | `brain train-reasoning` |
| 16-18 | KNB modules, global workspace, ANCF | impl, tested | `brain train` |
| 26-29 | HCCE runtime, planner, verifier, metacognition + calibration (ECE/Brier/selective) | impl, tested | `brain train-hcce`, `evaluate calibration` |
| 32 | DPO with frozen reference, length-bias monitoring, gate | impl, tested | `train preference` |
| 33, 35 | RLVR (GRPO-style), 19 verifiable domains, self-play with verified-only capped replay | impl, tested | `train rlvr`, `train self-play` |
| 36 | Learning cortex (approved feedback, replay, unlikelihood, EWC, rollback) | impl, tested | `brain feedback/learn/rollback` |
| 25 | OSIE validator/executor/tools/planner/troubleshooting + persistent sessions | impl, tested | `terminal ...` |
| 38 | Voice: WAV, log-mel, VAD, speech encoder + CTC (from scratch); pretrained STT/TTS optional + labelled | impl, tested; **no STT/TTS installed** | `voice --file x.wav` |
| 39 | Vision: PNG/PPM decoder, ViT/CNN, visual prefix, CLIP alignment | impl, tested; **no image dataset** | `vision train-clip data.jsonl` |
| 43 | AdamW / Lion / Adafactor / SGD, layer-wise LR, EMA | impl, tested | `--optimizer --layer-decay --ema` |
| 45 | Selective SSM mixer (pure/hybrid, recurrent cache) | impl, tested | `--set ssm_every=2`, knb-v2-ssm |
| 46 | Weight-only INT8 / packed INT4 + dynamic INT8, measured KL/loss cost | impl, tested | `model quantize` |
| 47 | SafeTensors, TorchScript, ONNX (needs `onnx`), GGUF v3 container (not runnable by llama.cpp) | impl, tested | `model export` |
| 2, 49 | Exact params / active params / FLOPs / KV bytes; knb-v2-dense/moe/recurrent/ssm/longctx presets | impl, tested | `model info --detailed <preset>` |
| 50 | benchmark (TTFT, tok/s, VRAM) | impl | `benchmark` |

Measured on this PC: knb-v2-moe 62.3M total / 36.3M active params; MLA halves knb-tiny's KV cache (2 KB vs
4 KB per token); OSIE validator 30/30, 0 unsafe auto-runs.

**Not implemented (honest gaps):** NER / POS / dependency parsing / SRL / coreference / NLI heads (spec 5: no
labelled corpora downloaded: CoNLL, UD, SNLI/MultiNLI would be needed); cross-lingual alignment and IndicCorp
(spec 37: no parallel / Indic data); FAISS index (faiss not installed; torch fallback only); ConPTY (needs
pywinpty); OCR / captioning / VQA training (no image datasets); STT/TTS engines (not installed); process-supervision
heads (spec 34: no step-level labels); speculative decoding (spec 46); curriculum scheduler over difficulty
(spec 31: generators expose difficulty, no scheduler yet); unified multi-objective trainer with gradient-conflict
mitigation (spec 42: objectives are trained by their own stages).
New dependencies: none (everything above uses PyTorch + stdlib). Optional: onnx, faiss-cpu, pywinpty,
faster-whisper, sounddevice, Pillow.

## 2026-12-03: data coverage repair and re-prepare (`prepare_v3.log`, 3.4 h, EXIT 0)
Root causes found after the knb-tiny gate FAILED (rank@1 0.39, stock "I'm sorry to hear that" replies):
* MinHash dedup false positives (any single LSH band collision on character 5-grams = "duplicate"): 71% of
  PersonaChat and 1.72M records overall were dropped. Fixed (word 3-grams, verified Jaccard >= 0.6): efa35cc.
* PersonaChat (JSON + CSV), EmpatheticDialogues Customer/Agent copy and Cornell TSV produced 0 records; fixed b862af1.
* EmpatheticDialogues capped (5000 + 3000) instead of excluded; per-task SFT draw cap 25% (friendlm-32).
Result (train records): pretrain 853k (~518M tokens, was ~79M), friendly 88k (was 33k), information 162k,
code 368k, math 38k, reasoning 36k; 145,530 contaminated records removed; friendly role-order violations 0.
Next (user runs): sft from knb-tiny_pretrain -> train contrastive-response (CCRL) -> memory -> evaluate conversation.

## 2026-12-04: cognitive dataset expansion v1 (friendlm-0c; `logs/build_cognitive_v1.log`)
All 32 datasets of the requested list are present. `scripts/build_cognitive_data.py` + `scripts/build_cross_task.py`
wrote 22 sources to `datasets/raw/<cat>/cog__<name>/` (manifest: `datasets/manifests/cognitive_v1.json`, held-out
sets: `datasets/eval/cognitive/`, never under raw/). ~542k train / ~21k eval records, 0 failed sources.
* Repaired (were 0 records or junk via the generic adapter): SNLI 50k, MultiNLI 50k (TSV had been trained as text
  incl. parse trees), STS-B 5.4k, WordNet syn/ant/hyp 70k, ProofWriter 3.1k (x4 questions each), MELD 5.1k,
  Social IQa 32k. Originals excluded in prepare.py SOURCE_POLICY, raw files untouched.
* New: WiC 5.1k, ConceptNet 60k, Wikidata 60k (RJZ/wikidata_triple_en, CC0), PrOntoQA 1.1k, CLUTRR 15k,
  COPA 1k, Blended Skill Talk 4.5k, MultiWOZ 6.7k, MATH 6.5k, CodeSearchNet-py 25k (~4.1M target tokens:
  down-weight code in the sampler), CNN/DM 15k, SAMSum 13.7k, cross-task conversations 30k.
* prepare.py: semantic/ and concepts/ -> reasoning task (were falling through to friendly); friendlm-03's
  duplicate hf__ copies (BST, MultiWOZ, MATH, CLUTRR, PrOntoQA, CSN, ConceptNet) excluded.
* Licenses: WiC, CLUTRR, DailyDialog non-commercial; SAMSum CC BY-NC-ND (research only).
* Not done yet: token-based SFT category sampler, preference/RL data, violent-reply filter for EmpatheticDialogues
  turns, rebuilding cross_task after prepare (its "word" pool is empty until cog sources are processed).
Next (user runs): `friendlm dataset prepare` (full run, not --append, so the excluded originals leave processed/),
then `python scripts/build_cross_task.py` again, then `friendlm dataset prepare --only cog/cross_task --append`.

## 2026-12-04 — Unified RL stage (`friendlm train rl`)

Status table after this change (IMPLEMENTED = code + unit tests on tiny CPU models; NOT yet run on a real
checkpoint, so no accuracy numbers are claimed):

| Feature | Status | Where |
|---|---|---|
| RL with verifiable rewards (GRPO / PPO-clip / REINFORCE, k3 KL, hacking monitor) | existed | krishna/kcin/rl.py |
| Curriculum scheduler (promote/demote per domain, learning-progress sampling) | implemented | krishna/training/curriculum.py |
| Process supervision (program-verified, grounded step rewards; chains `a = b = c` checked link by link; padding earns nothing) | implemented | krishna/training/process_reward.py |
| Gradient-conflict mitigation (PCGrad, CAGrad, conflict monitor) between RL, language anchor and alignment | implemented | krishna/training/grad_conflict.py |
| Language anchor during RL (NLL on real SFT chats) | implemented | kcin/rl.py ChatSampler |
| Multilingual alignment (symmetric InfoNCE, retrieval eval) | partial: script alignment only (Devanagari <-> romanised Hindi, built from data on disk); Hindi<->English meaning needs a translation corpus that is not downloaded | krishna/training/multilingual.py |
| RAG relevance (0.70 on unrelated passages) | fixed: IDF-weighted coverage, salience, single-term cap, no hit bonus | krishna/rag/index.py |
| Natural communication | needs the re-prepared data + SFT + conversation gate; RL does not fix it | - |

Commands (after a validated SFT; the init checkpoint is never written, output goes to `<size>_rl/`):
```
friendlm train multilingual-pairs                 # optional, builds datasets/multilingual/parallel.jsonl
friendlm train rl --size knb-tiny --steps 300     # curriculum + process 0.3 + warm-up 100 + anchor 0.5 + pcgrad
friendlm evaluate rl --size knb-tiny              # held-out verified accuracy + step correctness, sft vs rl
```
Acceptance: held-out accuracy (levels 1-3, unseen seeds, greedy) must not fall, per-task SFT loss may rise at most
3%, and no reward-hacking signal (including "answers right but steps wrong") may fire; otherwise `rejected.pt`.
