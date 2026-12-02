"""Central configuration for FriendLM / Krishna Engine.

Everything that more than one module needs lives here: paths, special tokens,
task labels and model-size presets. Change values here, not inside modules.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("FRIENDLM_HOME", Path.cwd()))
DATA_DIR = ROOT / "datasets"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_DIR = DATA_DIR / "manifests"
CKPT_DIR = ROOT / "checkpoints"
KNOWLEDGE_DIR = ROOT / "knowledge"          # put your own .txt/.md/.pdf files here for RAG
STATE_DB = ROOT / "krishna_state.sqlite"    # memory, search cache, experiment logs
TOKENIZER_PATH = CKPT_DIR / "tokenizer.json"

# ---------------------------------------------------------------- special tokens
# Conversation structure tokens
BASE_SPECIAL = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<SYSTEM>", "<USER>",
                "<ASSISTANT>", "<END_TURN>"]
# Task-conditioning and tool tokens (the router chooses one task token per reply)
TASK_TOKENS = ["<FRIENDLY>", "<INFORMATION>", "<REASONING>", "<MATH>", "<CODE>",
               "<DSA>"]
TOOL_TOKENS = ["<SEARCH>", "<MEMORY>", "<TOOL_CALL>", "<TOOL_RESULT>", "<DOC>",
               "<CITATION>"]
SPECIAL_TOKENS = BASE_SPECIAL + TASK_TOKENS + TOOL_TOKENS

# Labels used by the router and by the dataset categories
TASKS = ["friendly", "information", "reasoning", "math", "code", "dsa"]
TASK_TO_TOKEN = {t: f"<{t.upper()}>" for t in TASKS}


@dataclass
class ModelConfig:
    name: str = "nano"
    vocab_size: int = 8192
    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 4
    n_kv_heads: int = 2          # grouped-query attention: fewer K/V heads than Q heads
    ffn_mult: float = 8 / 3      # SwiGLU hidden size = ffn_mult * d_model (rounded)
    max_seq_len: int = 512
    dropout: float = 0.0
    rope_theta: float = 10000.0
    n_tasks: int = len(TASKS)
    # ---- architecture variants (defaults = the validated baseline; see krishna/model/transformer.py)
    attn_type: str = "gqa"           # gqa (n_kv_heads=n_heads -> MHA, =1 -> MQA) | mla (latent, compressed KV)
    kv_latent_dim: int = 0           # MLA latent rank (0 = d_model // 4)
    sliding_window: int = 0          # 0 = full causal attention; >0 = local window
    global_every: int = 0            # with sliding_window: every n-th layer stays global (local + global)
    rope_scaling: float = 1.0        # >1: longer RoPE table and base theta * scaling (long-context experiment)
    glu: str = "swiglu"              # swiglu | geglu | reglu
    ffn_type: str = "dense"          # dense | moe
    moe_experts: int = 8
    moe_topk: int = 2
    moe_every: int = 2               # MoE in every n-th block (others dense)
    moe_shared: bool = True          # always-on shared expert
    moe_capacity_factor: float = 1.25
    moe_balance_weight: float = 0.01
    moe_zloss_weight: float = 0.001
    ssm_every: int = 0               # 0 = attention only; 1 = pure SSM; k = SSM mixer in every k-th block (hybrid)
    ssm_state: int = 16
    ssm_expand: int = 2
    ssm_conv: int = 4
    mtp_depth: int = 1               # multi-token prediction: 1 = next token only; D = also predict t+2..t+D
    mtp_weight: float = 0.3          # lambda_mtp
    use_lstm_memory: bool = True
    lstm_hidden: int = 256
    memory_type: str = "xattn"   # xattn: attention-pooled write + gated cross-attention read (default)
                                 # gated_add: legacy additive memory (checkpoints before 2026-12-02)
    memory_cell: str = "lstm"    # lstm | gru (comparative alternative)
    memory_slots: int = 4        # memory vectors the Transformer can attend to
    # Recurrent Latent Reasoning Engine (krishna/brain/reasoning.py). 0 = off (plain language model).
    reason_iters: int = 0        # maximum recurrent iterations of the shared reasoning block (1-8)
    reason_min_iters: int = 1
    reason_mode: str = "act"     # act: learned halting (adaptive depth) | fixed: always reason_iters
    ponder_weight: float = 0.01  # lambda for the ACT ponder cost N+R in the training loss
    # Krishna Neural Brain modules (krishna/brain/modules.py). False = plain language model.
    brain: bool = False
    n_experts: int = 4               # ANCF SwiGLU experts (plus the memory and reasoner modules)
    ancf_topk: int = 0               # 0 = soft routing (initial training), k > 0 = sparse top-k
    ancf_cost_lambda: float = 0.1    # lambda in s_i = w_i.h + b_i - lambda c_i
    ancf_balance_weight: float = 0.01
    ancf_cost_weight: float = 0.01
    workspace_slots: int = 4
    workspace_iters: int = 2
    verifier_dim: int = 128

    def to_dict(self) -> dict:
        return asdict(self)


# Approximate sizes; the exact count is computed by `friendlm model info`.
PRESETS: dict[str, ModelConfig] = {
    "nano": ModelConfig("nano", n_layers=4, d_model=256, n_heads=4, n_kv_heads=2, lstm_hidden=256),
    "tiny": ModelConfig("tiny", n_layers=6, d_model=384, n_heads=6, n_kv_heads=2, lstm_hidden=384),
    "base": ModelConfig("base", n_layers=8, d_model=512, n_heads=8, n_kv_heads=4, lstm_hidden=512),
    "plus": ModelConfig("plus", n_layers=10, d_model=640, n_heads=10, n_kv_heads=5, lstm_hidden=640),
    "pro":  ModelConfig("pro", n_layers=12, d_model=768, n_heads=12, n_kv_heads=4, lstm_hidden=768,
                        vocab_size=16384),
    # Krishna Neural Brain language-cortex sizes. Counts measured with an 8192-token vocabulary
    # (experiments/benchmarks/size_bench_20261202.txt, RTX 4050 6 GB, bf16, seq 512, batch 16).
    "knb-nano": ModelConfig("knb-nano", n_layers=6, d_model=320, n_heads=5, n_kv_heads=1, lstm_hidden=320),
    #   10.76M params · 73.8k tok/s · 2.02 GB peak
    "knb-tiny": ModelConfig("knb-tiny", n_layers=8, d_model=512, n_heads=8, n_kv_heads=2, lstm_hidden=512),
    #   30.43M params · ~45k tok/s (23M: 48.8k) · ~3 GB peak
    "knb-base": ModelConfig("knb-base", n_layers=10, d_model=640, n_heads=10, n_kv_heads=2, lstm_hidden=640),
    #   54.01M params · use --grad-ckpt above batch 8
    "knb-advanced": ModelConfig("knb-advanced", n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
                                lstm_hidden=768),
    #   ~90M params · experimental: 6.4 GB without gradient checkpointing (spills), 2.4 GB / 13k tok/s with it
    # KNB-V2 experimental variants (all feature flags; none is used by existing checkpoints)
    "knb-v2-dense": ModelConfig("knb-v2-dense", n_layers=8, d_model=512, n_heads=8, n_kv_heads=2, lstm_hidden=512,
                                mtp_depth=2),
    "knb-v2-moe": ModelConfig("knb-v2-moe", n_layers=8, d_model=512, n_heads=8, n_kv_heads=2, lstm_hidden=512,
                              ffn_type="moe", moe_experts=8, moe_topk=2, moe_every=2),
    "knb-v2-recurrent": ModelConfig("knb-v2-recurrent", n_layers=8, d_model=512, n_heads=8, n_kv_heads=2,
                                    lstm_hidden=512, reason_iters=4, reason_mode="act"),
    "knb-v2-ssm": ModelConfig("knb-v2-ssm", n_layers=8, d_model=512, n_heads=8, n_kv_heads=2, lstm_hidden=512,
                              ssm_every=2),
    "knb-v2-longctx": ModelConfig("knb-v2-longctx", n_layers=8, d_model=512, n_heads=8, n_kv_heads=2, lstm_hidden=512,
                                  max_seq_len=2048, sliding_window=256, global_every=4, attn_type="mla"),
}


@dataclass
class TrainConfig:
    batch_size: int = 16
    grad_accum: int = 4
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 200
    max_steps: int = 5000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seq_len: int = 256
    eval_every: int = 250
    eval_batches: int = 20
    save_every: int = 500
    seed: int = 1337
    grad_checkpointing: bool = False
    extra: dict = field(default_factory=dict)


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, MANIFEST_DIR, CKPT_DIR, KNOWLEDGE_DIR):
        d.mkdir(parents=True, exist_ok=True)
