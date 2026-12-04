"""Custom byte-level BPE tokenizer (trained from scratch on OUR corpus).

Byte-level means: any string (Telugu, Hindi, emoji, code) can be encoded,
because the base alphabet is the 256 bytes. BPE then learns merges for the
most frequent byte sequences in our data. No pretrained vocab is used.

Also defines the chat template, so training and inference format text the
exact same way (a classic source of bugs if they differ).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from krishna.config import SPECIAL_TOKENS, TASK_TO_TOKEN, TOKENIZER_PATH


def tokenizer_fingerprint(path: Path = TOKENIZER_PATH) -> str | None:
    """Content hash of tokenizer.json. Two tokenizers with the same vocab SIZE can map ids to different
    strings; a checkpoint is only valid with the tokenizer it was trained with."""
    import hashlib
    path = Path(path)
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


class KrishnaTokenizer:
    def __init__(self, tok, fingerprint: str | None = None):
        self.tok = tok
        self.fingerprint = fingerprint
        self.special = {t: tok.token_to_id(t) for t in SPECIAL_TOKENS}
        self.pad_id = self.special["<PAD>"]
        self.bos_id = self.special["<BOS>"]
        self.eos_id = self.special["<EOS>"]
        self.end_turn_id = self.special["<END_TURN>"]

    # ------------------------------------------------------------ training
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 8192, path: Path = TOKENIZER_PATH,
              min_frequency: int = 2) -> "KrishnaTokenizer":
        from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
        tok = Tokenizer(models.BPE(unk_token="<UNK>", byte_fallback=False))
        tok.normalizer = normalizers.NFC()
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
        tok.train_from_iterator(texts, trainer=trainer)
        path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(path))
        return cls(tok)

    @classmethod
    def load(cls, path: Path = TOKENIZER_PATH) -> "KrishnaTokenizer":
        from tokenizers import Tokenizer
        if not Path(path).exists():
            raise FileNotFoundError(f"No tokenizer at {path}. Run: friendlm tokenizer train")
        return cls(Tokenizer.from_file(str(path)), tokenizer_fingerprint(path))

    # ------------------------------------------------------------ basic API
    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special)

    def fertility(self, text: str) -> float:
        """Tokens per word: lower = more efficient. Used to compare en/hi/te."""
        words = max(1, len(text.split()))
        return len(self.encode(text)) / words

    # ------------------------------------------------------------ chat template
    def encode_chat(self, messages: list[dict], task: str | None = None, context: str | None = None,
                    system: str | None = None, memory: str | None = None,
                    add_generation_prompt: bool = False) -> tuple[list[int], list[int]]:
        """Returns (ids, loss_mask). loss_mask=1 only on assistant reply tokens.

        Layout:
          <BOS>[<SYSTEM>sys<END_TURN>][<MEMORY>facts<END_TURN>]
          <USER>u1<END_TURN><ASSISTANT><TASK>a1<END_TURN>
          <USER>u2<END_TURN>[<TOOL_RESULT>context<END_TURN>]<ASSISTANT><TASK>a2<END_TURN><EOS>
        """
        S = self.special
        ids: list[int] = [self.bos_id]
        mask: list[int] = [0]

        def add(tok_ids, train=False):
            ids.extend(tok_ids)
            mask.extend([1 if train else 0] * len(tok_ids))

        if system:
            add([S["<SYSTEM>"]] + self.encode(system) + [self.end_turn_id])
        if memory:
            add([S["<MEMORY>"]] + self.encode(memory) + [self.end_turn_id])
        task_tok = S[TASK_TO_TOKEN[task]] if task in TASK_TO_TOKEN else None
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        for i, m in enumerate(messages):
            if m["role"] == "user":
                add([S["<USER>"]] + self.encode(m["content"]) + [self.end_turn_id])
                if i == last_user and context:
                    add([S["<TOOL_RESULT>"], S["<DOC>"]] + self.encode(context) + [self.end_turn_id])
            elif m["role"] == "assistant":
                add([S["<ASSISTANT>"]] + ([task_tok] if task_tok is not None else []))
                # train=False on a message keeps it as context without loss (e.g. a human-life claim).
                add(self.encode(m["content"]) + [self.end_turn_id], train=m.get("train", True))
        if add_generation_prompt:
            add([S["<ASSISTANT>"]] + ([task_tok] if task_tok is not None else []))
        else:
            add([self.eos_id])
        return ids, mask
