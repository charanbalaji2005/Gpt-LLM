# FriendLM / Krishna Neural Brain: progress report

Owner: Claude session `friendlm-2e` (sole owner from 2026-12-02 15:2x; sessions `friendlm-14`,
`friendlm-d8` and `friendlm-32` stopped, their changes reviewed and merged).
Every number below comes from a command that was actually run; where something has not been run, the
report says so.

## Stage status

| Phase | Item | Status |
|---|---|---|
| 1 | Git checkpoint of all three sessions' work | done: commit `a83bf33` (repo initialised; data, checkpoints, `.venv` ignored) |
| 1 | Merge diagnostics modules | done: `krishna/evaluation/diagnostics.py` (`krishna/diagnostics.py` is a shim) |
| 1 | Review `training/data.py` (friendlm-14) | done: kept stale-bin fingerprint, chat cap, context trimming; extended |
| 1 | Read `docs/HCCE_SPEC.md` | done: integrated into the Phase 5–6 plan below |
| 1 | Single data / GPU process | old `dataset prepare` (PID 2636, pre-fix code) left to finish; nothing else runs |
| 2 | Stage-0 data and training repairs | code done, tested; **processed data must be regenerated** |
| 3 | Retrain nano from random init | not started (waits for regenerated data + new tokenizer) |
| 4 | Validation gate | not started |
| 5–7 | KNB, ANCF, HCCE, research | not started (gated on Phase 4) |

## Stage-0 root causes (measured 2026-12-02 on the real checkpoints and data)

| Symptom | Verified cause | Fix |
|---|---|---|
| "yes" -> empty reply, then `friendlm chat` exits | per-token decode of split multi-byte chars -> U+FFFD -> `UnicodeEncodeError` on the cp850 console; chat loop caught nothing | UTF-8 stdio, `StreamDecoder`, chat loop survives any turn error |
| "soap" -> Python code, later turns `p[2]` | learned router: `soap`->code p=1.00, `yes`->information, `no`->reasoning (miscalibrated); bad reply fed back as history | short input without task keyword -> conversation; only verified model replies enter history |
| Unrelated, empathy-template replies | data: pretraining ~50% code; friendly SFT dominated by EmpatheticDialogues prompts, DialogSum summaries, scam-helpline scripts; info answers truncated away (35–38% zero target); reasoning = True/False; 60% of math replies <=2 words | source policy, answer-aware fitting, short-reply cap, token-share mixing, reasoning with explanations |
| User/assistant roles swapped in EmpatheticDialogues | ragged CSV rows (extra distractor field) dropped by pandas `on_bad_lines="skip"` (~50% of turns); dialogue grouping restarted every 5000-row chunk | stdlib CSV reader for ragged files; `DialogGrouper` across chunks, by speaker and utterance order |
| `_comma_`, `number0` in replies | placeholders in raw data; `pretrain.bin` never rebuilt (16,779 `_comma_` tokens) | placeholder repair/filter; bin fingerprint -> automatic rebuild |
| Memory-stage loss exactly 0.0 | logged value was ONE conversation; replies truncated away by long user turns; empty steps still applied weight decay; QA replay without its passage | per-turn fitting, empty turns skipped/counted, 10-conversation mean, frozen backbone, held-out memory-gain gate |
| (risk) old checkpoint + new tokenizer with same vocab size | vocab-size check only | tokenizer fingerprint stored in every checkpoint and enforced |

Pipeline invariants verified correct on the real checkpoints: label shift, assistant-only mask, causal
mask, KV-cache equivalence (max |diff| 1.2e-5).

Baseline behaviour of the OLD checkpoints (raw model, `diag_20261202_150442.json`): nano_sft (6.0M params)
held-out assistant loss friendly 2.97 / information 3.29 / math 1.60 / code 1.60; replies fluent-ish but
unrelated ("what is a list in python?" -> "I am so happy for you!"). nano_memory vs nano_sft: +1–3% loss
(mild forgetting, not catastrophic). base_pretrain (31.5M) stopped at step 10,610/20,000.

## Blockers

* The running `dataset prepare` uses the pre-fix code. Its output is superseded; a new prepare
  (staging dir, atomic swap) starts when it exits.

## Next steps

1. Re-run `friendlm dataset prepare --max-per-file 50000` with the fixes; audit 200 records per file.
2. Retrain the tokenizer on the new corpus (old checkpoints are moved to `checkpoints/legacy_20261202/`).
3. Rebuild `pretrain.bin` (automatic), pretrain nano from random init, SFT with token-share mix, memory with
   frozen backbone.
4. Validation gate (Phase 4) with the raw model only.
