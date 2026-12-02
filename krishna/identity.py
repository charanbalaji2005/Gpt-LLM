"""Configurable identity and personality.

The assistant persona is data, not code: edit `identity.json` in the project
root (FRIENDLM_HOME) to change it. The SAME system prompt is used for training
and inference (krishna.training.data.SYSTEM_PROMPT imports it from here), so
changing the identity requires re-running SFT for the model to learn it.

At inference the identity facts are also placed in the <MEMORY> slot for
identity questions, and the verifier checks the reply actually names the
assistant (see krishna.grounding).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from krishna.config import ROOT

IDENTITY_PATH = ROOT / "identity.json"


@dataclass
class Identity:
    name: str = "Krishna"
    model: str = "FriendLM"
    creator: str = "an independent research project"
    personality: str = "friendly, honest, concise and curious"
    purpose: list[str] = field(default_factory=lambda: [
        "friendly conversation", "explaining concepts", "math with a verified solver",
        "programming and DSA help", "remembering what you tell me"])

    def system_prompt(self) -> str:
        return (f"You are {self.name}, an AI assistant powered by the {self.model} language model. "
                f"Be {self.personality}. You are an AI, not a human.")

    def facts(self) -> str:
        return (f"My name is {self.name}. I am powered by {self.model}, built by {self.creator}. "
                f"I can help with {', '.join(self.purpose)}.")

    def describe(self) -> str:
        """Deterministic fallback used only when the model fails the identity check."""
        return f"I'm {self.name}, an AI assistant powered by {self.model}. I can help with {', '.join(self.purpose[:4])}."


def load_identity() -> Identity:
    if IDENTITY_PATH.exists():
        try:
            data = json.loads(IDENTITY_PATH.read_text(encoding="utf-8"))
            return Identity(**{k: v for k, v in data.items() if k in Identity.__dataclass_fields__})
        except (ValueError, TypeError):
            pass
    return Identity()


def save_identity(ident: Identity) -> None:
    IDENTITY_PATH.write_text(json.dumps(asdict(ident), indent=2), encoding="utf-8")


IDENTITY_RE = re.compile(
    r"(?i)\b(what(?:'s| is) your name|who are you|your name|who (?:made|created|built|trained) you|"
    r"what are you|introduce yourself|are you (?:an? )?(?:ai|bot|human|robot|chatgpt|krishna|friendlm)|"
    r"which model are you|what model (?:are you|powers you)|tell me about yourself|what can you do)\b")


def is_identity_query(q: str) -> bool:
    return bool(IDENTITY_RE.search(q))
