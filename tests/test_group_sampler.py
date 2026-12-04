"""Capability-group token-balanced SFT sampling (2026-12-04)."""
import json
from collections import Counter

import pytest
import torch

from krishna.training.data import (SFT_GROUPS, SFT_GROUP_TARGETS, ChatDataset, collate, parse_group_weights,
                                   record_group)
from krishna.training.trainer import InfiniteWeightedSampler, sampler_seed


def test_record_group_routes_by_source_then_task():
    assert record_group("friendly", "marvelsamuel/empathetic-dialogues") == "emotional"
    assert record_group("reasoning", "cog/social_iqa") == "emotional"
    assert record_group("friendly", "cog/meld") == "emotional"
    assert record_group("reasoning", "cog/snli") == "reasoning"
    assert record_group("dsa", "x/leetcode") == "code"
    assert record_group("friendly", "cog/cross_task") == "conversation"
    assert abs(sum(SFT_GROUP_TARGETS.values()) - 1.0) < 1e-9


def test_parse_group_weights():
    w = parse_group_weights("conversation=0.5")
    assert abs(sum(w.values()) - 1) < 1e-9 and w["conversation"] > w["code"]
    assert parse_group_weights("") is None
    with pytest.raises(ValueError):
        parse_group_weights("poetry=0.2")


def test_resumed_sampler_does_not_replay_first_draws():
    w = [1.0] * 1000
    a = [x for _, x in zip(range(200), InfiniteWeightedSampler(w, seed=sampler_seed(7, 0)))]
    a2 = [x for _, x in zip(range(200), InfiniteWeightedSampler(w, seed=sampler_seed(7, 0)))]
    b = [x for _, x in zip(range(200), InfiniteWeightedSampler(w, seed=sampler_seed(7, 500)))]
    b2 = [x for _, x in zip(range(200), InfiniteWeightedSampler(w, seed=sampler_seed(7, 500)))]
    assert a == a2 and b == b2          # reproducible
    assert a != b                       # a resume continues with a different stream


@pytest.fixture(scope="module")
def tok():
    from krishna.tokenizer.bpe import KrishnaTokenizer
    try:
        return KrishnaTokenizer.load()
    except Exception:
        pytest.skip("no trained tokenizer")


def _write(d, name, recs):
    (d / "train").mkdir(parents=True, exist_ok=True)
    with open(d / "train" / f"chat_{name}.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def test_long_code_answers_do_not_dominate_target_tokens(tmp_path, tok):
    # ~10x longer than the chat replies but inside the 256-token window (replies cut by the window are redrawn)
    code = "def f(x):\n    return " + " + ".join(f"x*{i}" for i in range(25))
    _write(tmp_path, "code", [{"type": "chat", "task": "code", "source": "a/code",
                                "messages": [{"role": "user", "content": f"Write function {i}"},
                                             {"role": "assistant", "content": code + f"  # {i}"}]}
                               for i in range(300)])
    _write(tmp_path, "friendly", [{"type": "chat", "task": "friendly", "source": "a/chat",
                                    "messages": [{"role": "user", "content": f"How was day {i}?"},
                                                 {"role": "assistant", "content": f"It was fine, thanks {i}!"}]}
                                   for i in range(300)])
    ds = ChatDataset(tok, "train", 256, data_dir=tmp_path)
    w = ds.group_balanced_weights({"conversation": 0.5, "code": 0.5})
    it = iter(InfiniteWeightedSampler(w, seed=0))
    toks = Counter()
    for _ in range(1500):
        item = ds[next(it)]
        toks[SFT_GROUPS[item["group_id"]]] += int(item["loss_mask"].sum())
    share = toks["code"] / sum(toks.values())
    assert 0.40 < share < 0.60, share              # natural share would be ~0.9 (code answers are ~10x longer)
    b = collate([ds[0], ds[1]])
    assert b["group_ids"] is not None and b["group_ids"].dtype == torch.int64
