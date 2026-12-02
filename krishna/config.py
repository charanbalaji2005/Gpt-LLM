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
    use_lstm_memory: bool = True
    lstm_hidden: int = 256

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
