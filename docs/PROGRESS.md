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
