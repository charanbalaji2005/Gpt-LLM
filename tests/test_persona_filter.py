"""Human-life-claim masking and complete-reply sampling (root causes from the run-17 samples, 2026-12-04)."""
import json

import pytest

from krishna.data.persona_filter import claims_human_life, mark_persona_turns


@pytest.mark.parametrize("reply", [
    "hi i am a beebile girl", "hey, i am a nurse and you?", "hey, just got home from work. what about you?",
    "great! just got back from the store. how are you?", "i am married. i am 45 and my husband and i have been married",
    "nothing much. i work as a roofer during the day.", "i still live with my parents", "i have two kids",
])
def test_human_life_claims_detected(reply):
    assert claims_human_life(reply)


@pytest.mark.parametrize("reply", [
    "I'm an AI, so I don't have a family, but I'd love to hear about yours!", "That sounds like fun! Enjoy the trip.",
    "I like hiking too.", "Congratulations to her! Are you part of the wedding?", "def add(a, b):\n    return a + b",
    "Paris.", "Sorry to hear that. Was the exam difficult?",
    "Sure! Here's a short story. " + "Maria walked home. " * 25 + "I work at the bakery, she said.",
])
def test_ordinary_replies_not_flagged(reply):
    assert not claims_human_life(reply)


def test_mark_persona_turns_only_marks_assistant_claims():
    msgs = [{"role": "user", "content": "i am a nurse"}, {"role": "assistant", "content": "i am a nurse too!"},
            {"role": "user", "content": "nice"}, {"role": "assistant", "content": "What do you enjoy about it?"}]
    out, n = mark_persona_turns(msgs)
    assert n == 1 and out[1]["train"] is False and "train" not in out[3] and "train" not in out[0]
    assert "train" not in msgs[1]                       # input not mutated


@pytest.fixture(scope="module")
def tok():
    from krishna.tokenizer.bpe import KrishnaTokenizer
    try:
        return KrishnaTokenizer.load()
    except Exception:
        pytest.skip("no trained tokenizer")


def test_masked_turn_is_context_without_loss(tok):
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "i am a nurse and you?"},
            {"role": "user", "content": "I'm a teacher."}, {"role": "assistant", "content": "What do you teach?"}]
    ids_a, mask_a = tok.encode_chat(msgs)
    ids_b, mask_b = tok.encode_chat(mark_persona_turns(msgs)[0])
    assert ids_a == ids_b                               # the claim is still in the context
    trained = tok.decode([t for t, m in zip(ids_b, mask_b) if m], skip_special=False)
    assert "nurse" not in trained and "What do you teach" in trained
    assert sum(mask_b) < sum(mask_a)


def test_reply_cut_by_window_is_redrawn(tmp_path, tok):
    from krishna.training.data import ChatDataset
    (tmp_path / "train").mkdir()
    recs = [{"type": "chat", "task": "friendly", "source": "a/x", "messages": [
        {"role": "user", "content": f"Tell me about item {i}."},
        {"role": "assistant", "content": ("word " * 400) if i % 2 else f"Item {i} is small and blue."}]}
        for i in range(40)]
    (tmp_path / "train" / "chat_friendly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs),
                                                           encoding="utf-8")
    ds = ChatDataset(tok, "train", 128, data_dir=tmp_path)
    for i in range(40):
        item, rec = ds.item_with_record(i)
        assert "small and blue" in rec["messages"][-1]["content"]      # long (cut) replies never returned
        ids, mask = item["targets"].tolist(), item["loss_mask"].tolist()
        last = max(p for p, m in enumerate(mask) if m)
        assert ids[last] == tok.end_turn_id                             # the reply ends inside the window
    assert ds.incomplete_redrawn > 0
    off = ChatDataset(tok, "train", 128, data_dir=tmp_path, require_complete_reply=False)
    assert any("word word" in off.item_with_record(i)[1]["messages"][-1]["content"] for i in range(40))
