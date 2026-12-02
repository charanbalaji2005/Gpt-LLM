# Krishna Neural Brain: A Resource-Aware Modular Cognitive Architecture with Adaptive Neural Fusion for Small Language Models

> IEEE-style paper TEMPLATE (KNB spec section 18). No result in this file is real yet: every number must be
> copied from `experiments/` or `krishna_state.sqlite` after the runs exist, and every reference must be checked
> against the original paper (the list below was written from memory: authors, years and venues may be wrong).
> Do not claim novelty for ANCF, the workspace or RLRE before the related-work comparison in section II is done:
> they combine known ideas (mixture-of-experts routing, global-workspace-inspired modules, adaptive computation).

## Abstract (write last, about 200 words)
Problem: small language models trained from scratch on one 6 GB laptop GPU produce fluent but context-insensitive
replies. Approach: a single shared Transformer backbone extended with (i) a recurrent LSTM/GRU conversational memory
read by gated cross-attention, (ii) a weight-shared recurrent latent reasoning block with adaptive halting (RLRE),
(iii) cognitive heads and a response planner that decide WHAT to say before generation (HCCE), (iv) a global
workspace, and (v) ANCF, cost-aware per-token routing over these modules. Result: [B7 vs B0 numbers from
`friendlm brain ablation`, `friendlm evaluate conversation`, `friendlm brain evaluate-reasoning`]. Limitation:
[scale, weak labels, single-seed results unless repeated].

## I. Introduction
* Motivation: private on-device assistants; compute budget of student hardware.
* Problem statement: given a fixed parameter/compute budget, does explicit understanding, planning, memory and
  adaptive computation improve contextual relevance over a plain Transformer of similar size?
* Contributions (keep only those the experiments support):
  1. A reproducible from-scratch pipeline with verified data repairs (Stage-0 audit: speaker-role alignment,
     truncation-aware supervision, token-share task mixing) and a fixed validation gate.
  2. ANCF: routing s_i = w_i^T h + b_i - lambda c_i over memory, reasoning and expert modules, fused as
     z = h + sum_i alpha_i P_i(f_i(h)), with load-balance and cost objectives.
  3. A two-pass understand -> plan -> generate decoder (HCCE) with a learned relevance verifier.
  4. B0-B7 ablations including latency and peak VRAM on an RTX 4050 (6 GB).

## II. Related work (verify every entry)
* Transformer components: Vaswani et al. 2017; Su et al. 2021 (RoPE); Shazeer 2020 (GLU variants); Ainslie et al.
  2023 (GQA); Zhang & Sennrich 2019 (RMSNorm).
* Memory-augmented / recurrent Transformers: Dai et al. 2019 (Transformer-XL); Bulatov et al. 2022 (Recurrent
  Memory Transformer); Alayrac et al. 2022 (Flamingo: gated cross-attention, tanh gate initialised at 0).
* Adaptive computation and recurrence in depth: Graves 2016 (ACT); Dehghani et al. 2019 (Universal Transformers);
  Banino et al. 2021 (PonderNet).
* Mixture-of-experts and routing: Shazeer et al. 2017 (sparsely-gated MoE); Fedus et al. 2022 (Switch Transformer,
  load-balancing loss); Lepikhin et al. 2021 (GShard).
* Global workspace inspiration: Baars 1988 (global workspace theory); Goyal et al. 2022 (shared global workspace
  for neural modules).
* Dialogue planning, emotion, relevance: Li et al. 2017 (DailyDialog acts); Rashkin et al. 2019
  (EmpatheticDialogues); Demszky et al. 2020 (GoEmotions); Humeau et al. 2020 (Poly-encoders, response ranking).
* Continual learning: Kirkpatrick et al. 2017 (EWC); Welleck et al. 2020 (unlikelihood training).
State exactly what differs: combination and cost-aware routing at small scale, measured on consumer hardware.

## III. Mathematical formulation
* Language model: decoder-only Transformer, assistant-only next-token loss L_lm.
* Memory (`krishna/model/friendlm.py`): write m_t = Cell(AttnPool(H_t), m_{t-1}); read
  x <- x + tanh(a) CrossAttn(x, Slots(m)), a = 0 at initialisation.
* RLRE (`krishna/brain/reasoning.py`): h_{t+1} = h_t + g (B(h_t + e_t + P x) - (h_t + e_t + P x)); ACT halting
  p_t = sigma(w^T h_{t+1} + b); output sum_t w_t h_{t+1}; ponder cost N + R.
* ANCF (`krishna/brain/modules.py`): s_i = w_i^T RMSNorm(h) + b_i - lambda c_i; alpha = softmax / top-k;
  z = h + sum_i alpha_i P_i(f_i(h)); L_balance (Switch), L_cost = E[sum_i alpha_i c_i].
* HCCE: h_c = backbone state at the reply boundary; heads (intent, emotion, act, length, follow-up, clarify,
  complexity); plan p = sum_f softmax(l_f) E_f added to reply positions only; workspace W = Update^K(W_0, sources).
* Verifier: s(c, r) = exp(tau) cos(f(h_c), g(r)), InfoNCE.
* Total: L = L_lm + aux(balance, cost, ponder) + w_head sum L_head + w_route L_route + w_ver L_ver + w_emo L_emo.

## IV. Architecture
Figure: `friendlm brain architecture --size <size>` (real parameter counts per module). Table: parameter counts of
nano / knb-nano / knb-tiny from `friendlm model info` and `friendlm brain modules`.

## V. Training methodology
Stages and gates (docs/PROGRESS.md): data audit -> tokenizer -> pretraining -> SFT (token-share mix 25/25/20/15/15)
-> frozen-backbone memory -> validation gate -> RLRE (fixed, then ACT) -> brain stage (frozen backbone) -> joint.
Report measured tokens consumed, throughput, peak VRAM (SQLite `metrics`: sup_tokens, nonpad_tokens, tok_per_s,
peak_vram_gb).

## VI. Experimental setup
Data sources, licences and the source policy (krishna/data/prepare.py SOURCE_POLICY); held-out splits; the probe
suite (krishna/evaluation/suites/conversation_v1.json, written before training); hardware (RTX 4050 Laptop 6 GB,
i5-13420H, 16 GB RAM); seeds.

## VII. Baselines and ablations
B0-B7 as defined in krishna/evaluation/ablation_knb.py. State clearly which rows are inference-time ablations of one
checkpoint and which are separately trained models.

## VIII. Results
Tables to fill from: `friendlm evaluate conversation` (gate, ranking@1, category pass rates), `friendlm brain
ablation`, `friendlm brain evaluate-reasoning` (unaided vs tool-assisted, separately), `friendlm terminal evaluate`
(OSIE validator safety). Include failures.

## IX. Limitations
Model size; weak/heuristic labels for dialogue acts and complexity; lexical rubric metrics are proxies (add human
ratings); single seed unless repeated; synthetic OSIE command data.

## X. Ethical considerations
No pretrained or external LLMs; PII scrubbing; dataset licences; the assistant states it is an AI and does not claim
emotions or consciousness; OSIE executes only validated commands with explicit approval; feedback learning only
from approved items.

## XI. Future work
Scaling to knb-tiny/base; human preference evaluation; separately trained equal-compute baselines; OSIE neural
command model on licensed documentation.

## References
Fill from section II after verifying each entry.
