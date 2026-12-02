"""Self-play verifiers, DPO and RLVR (GRPO-style) on tiny models."""
import json
import random

import pytest
import torch

from krishna.config import ModelConfig
from krishna.training import selfplay as SP


@pytest.mark.parametrize("domain", SP.DOMAINS)
def test_every_domain_verifies_its_reference_and_rejects_wrong(domain):
    rng = random.Random(1)
    for d in (1, 2, 3):
        t = SP.make_task(domain, d, rng)
        assert SP.verify(t, SP.reference_solution(t))[0] == 1.0, (domain, t.prompt, SP.reference_solution(t))
        assert SP.verify(t, "I am not sure.")[0] == 0.0


def test_verifier_cannot_be_fooled_by_claims():
    t = SP.make_task("arithmetic", 2, random.Random(0))
    wrong = t.answer + 1
    assert SP.verify(t, f"I verified with a calculator. The answer is {wrong}.")[0] == 0.0
    assert SP.verify(SP.make_task("json_format", 1, random.Random(0)), "{name: broken")[0] == 0.0


def test_collect_verified_only_keeps_correct_unique():
    t = SP.make_task("sort_list", 1, random.Random(0))
    recs = SP.collect_verified([(t, SP.reference_solution(t), 1.0), (t, SP.reference_solution(t), 1.0),
                                (t, "wrong", 0.0)])
    assert len(recs) == 1 and recs[0]["source"] == "selfplay/sort_list"


def test_dpo_loss_direction():
    from krishna.training.preference import dpo_loss
    z = torch.zeros(4)
    good, _ = dpo_loss(z + 2, z, z, z, beta=0.5)       # policy prefers chosen more than the reference does
    bad, _ = dpo_loss(z, z + 2, z, z, beta=0.5)
    assert float(good) < 0.6931 < float(bad)


@pytest.fixture()
def tiny(tmp_path, monkeypatch):
    import krishna.training.data as D
    import krishna.tracking as tr
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "s.sqlite")
    rnd = random.Random(0)
    words = "hello how are you the answer is 1 2 3 4 5 6 7 8 9 0 yes no python list compute solve sort".split()
    tok = KrishnaTokenizer.train([" ".join(rnd.choices(words, k=10)) for _ in range(300)], 500, tmp_path / "t.json",
                                 min_frequency=1)
    for split in ("train", "val"):
        d = tmp_path / "data" / split
        d.mkdir(parents=True)
        recs = [{"task": "friendly", "messages": [{"role": "user", "content": "hello"},
                                                   {"role": "assistant", "content": "hello how are you"}]}] * 20
        (d / "chat_friendly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    monkeypatch.setattr(D, "PROCESSED_DIR", tmp_path / "data")
    torch.manual_seed(0)
    m = FriendLM(ModelConfig("tiny", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                             max_seq_len=256, use_lstm_memory=False))
    ck = tmp_path / "tiny_sft" / "best.pt"
    m.save(ck)
    return tok, ck


def test_train_dpo_end_to_end(tiny):
    from krishna.training.preference import train_dpo
    tok, ck = tiny
    pairs = [{"prompt": [{"role": "user", "content": "hello"}], "chosen": "hello how are you",
              "rejected": "python list sort"}] * 6
    res = train_dpo(ck, tok, torch.device("cpu"), pairs, beta=0.5, lr=1e-3, steps=15, batch=2, seq=200,
                    max_regress=10.0, log=lambda *a: None)
    assert res["val_pref_acc_after"] >= res["val_pref_acc_before"]
    assert res["status"] == "accepted" and "length_bias_corr" in res


def test_train_rlvr_end_to_end(tiny):
    from krishna.training.preference import train_rlvr
    tok, ck = tiny
    res = train_rlvr(ck, tok, torch.device("cpu"), steps=2, group=2, prompts_per_step=2, domains=["string_reverse"],
                     max_new_tokens=6, eval_n=2, seq=200, max_regress=10.0, log=lambda *a: None)
    for k in ("heldout_acc_before", "heldout_acc_after", "reward_hacking_signals", "status", "last"):
        assert k in res
    assert {"reward", "kl", "entropy", "unique_frac"} <= set(res["last"])


# ---------------------------------------------------------------- causal + abstract environments
def test_new_domains_reference_and_wrong_answers():
    from krishna.training import reasoning_envs as RE
    rng = random.Random(5)
    for dom in RE.CAUSAL + RE.ABSTRACT:
        for d in (1, 2, 3):
            t = SP.make_task(dom, d, rng)
            assert SP.verify(t, SP.reference_solution(t))[0] == 1.0, (dom, t.prompt)
            assert SP.verify(t, "The answer is definitely-wrong-zz.")[0] == 0.0


def test_csp_solutions_are_unique_by_brute_force():
    import itertools
    from krishna.training import reasoning_envs as RE
    rng = random.Random(1)
    for _ in range(20):
        t = RE.make("constraint_csp", 2, rng)
        names = t.prompt.split("Each of ")[1].split(" takes")[0].split(", ")
        cons = t.prompt.split(". ", 1)[1].rsplit(". What", 1)[0].split("; ")
        sols = [p for p in itertools.permutations(range(1, len(names) + 1))
                if all(dict(zip(names, p))[c.split()[0]] < dict(zip(names, p))[c.split()[2]] for c in cons)]
        assert len(sols) == 1


def test_heldout_compositions_never_in_training():
    from krishna.training import reasoning_envs as RE
    train = RE.batch(300, ["rule_induction"], seed=3)
    assert not ({t.meta["composition"] for t in train} & RE.HELDOUT_COMPOSITIONS)
    assert {t.meta["composition"] for t in RE.heldout_tasks(50)} <= RE.HELDOUT_COMPOSITIONS


def test_intervention_differs_from_observation():
    """do(X) cuts X's incoming edges: forcing X never changes X's causes."""
    from krishna.training import reasoning_envs as RE
    r = random.Random(0)
    names, mech = RE._scm(r, 5)
    roots = {names[0]: True}
    x = names[2]
    for v in (True, False):
        forced = RE._run(names, mech, roots, {x: v})
        assert forced[x] == v and forced[names[0]] == roots[names[0]]
