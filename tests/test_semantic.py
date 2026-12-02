"""Contrastive semantic encoder: losses and held-out retrieval improvement."""
import random

import pytest
import torch

from krishna.brain import semantic as S
from krishna.config import ModelConfig


def test_losses_are_lower_for_aligned_embeddings():
    torch.manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    assert S.info_nce(q, q) < S.info_nce(q, q.roll(1, 0))
    assert S.triplet_semi_hard(q, q) < S.triplet_semi_hard(q, q.roll(1, 0)) + 1e-6
    lab = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    z_good = torch.nn.functional.normalize(torch.eye(4).repeat_interleave(2, 0) + 0.01 * torch.randn(8, 4), dim=-1)
    assert S.supcon(z_good, lab) < S.supcon(z_good, lab.roll(1))


@pytest.mark.parametrize("loss", ["infonce", "triplet", "supcon"])
def test_training_improves_heldout_retrieval(loss, tmp_path):
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    rnd = random.Random(0)
    topics = {"cats": "kittens purr meow whiskers", "rockets": "launch orbit fuel thrust", "rain": "clouds wet storm umbrella",
              "chess": "king queen checkmate board", "bread": "flour bake oven yeast", "music": "guitar melody song drum"}
    words = " ".join(topics) + " " + " ".join(topics.values()) + " tell me about what is"
    tok = KrishnaTokenizer.train([words] * 50, 300, tmp_path / "t.json", min_frequency=1)
    def pairs(n, seed):
        r = random.Random(seed)
        out = []
        for _ in range(n):
            t = r.choice(list(topics))
            ws = topics[t].split()
            out.append((f"tell me about {t}", " ".join(r.sample(ws, 3)), t))
        return out
    torch.manual_seed(0)
    m = FriendLM(ModelConfig("t", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                             max_seq_len=64, use_lstm_memory=False))
    enc = S.SemanticEncoder(m, tok, dim=32)
    held = pairs(60, 99)
    before = S.evaluate(enc, held)
    S.train_contrastive(enc, pairs(400, 1), steps=150, batch=16, loss=loss, log=lambda *a: None)
    after = S.evaluate(enc, held)
    assert after["mrr"] > before["mrr"] and all(p.grad is None for p in m.parameters())   # backbone frozen
