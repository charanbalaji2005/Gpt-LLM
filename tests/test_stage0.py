"""Regression tests for the Stage-0 repair (audit 2026-12-02). Each test pins one verified root cause."""
import json
import random

import pytest
import torch

from krishna.config import ModelConfig


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from krishna.tokenizer.bpe import KrishnaTokenizer
    rnd = random.Random(0)
    words = ("hello how are you the answer is paris france capital what who why yes no python list "
             "function return value sad happy exam story").split()
    texts = [" ".join(rnd.choices(words, k=14)) for _ in range(500)]
    texts += ["नमस्ते दोस्त कैसे हो", "హాయ్ ఎలా ఉన్నావు", "That’s great 🎉"] * 30
    return KrishnaTokenizer.train(texts, 700, tmp_path_factory.mktemp("tok") / "tok.json", min_frequency=1)


@pytest.fixture()
def cfg(tok):
    return ModelConfig("test", vocab_size=tok.vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                       max_seq_len=128, lstm_hidden=32)


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    import krishna.tracking as tr
    monkeypatch.setattr(tr, "STATE_DB", tmp_path / "state.sqlite")


# ---------------------------------------------------------------- streaming / generation
@pytest.mark.parametrize("text", ["नमस्ते दोस्त कैसे हो", "హాయ్ ఎలా ఉన్నావు", "That’s great 🎉", "hello"])
def test_stream_decoder_never_emits_partial_characters(tok, text):
    """Old bug: per-token decode produced U+FFFD for split multi-byte chars -> cp850 console crash."""
    from krishna.inference.generate import StreamDecoder
    ids = tok.encode(text)
    sd = StreamDecoder(tok)
    pieces = [sd.push(i) for i in ids] + [sd.flush()]
    assert "".join(pieces) == tok.decode(ids)
    assert all("�" not in p for p in pieces)


def test_min_new_tokens_prevents_empty_reply(tok, cfg):
    from krishna.inference.generate import GenConfig, generate
    from krishna.model.friendlm import FriendLM
    torch.manual_seed(0)
    m = FriendLM(cfg).eval()
    with torch.no_grad():
        first = int(m(torch.tensor([[tok.bos_id]]))["logits"][0, -1].argmax())
    keep = (first + 1) % tok.vocab_size
    stop = set(range(tok.vocab_size)) - {keep}            # every token except `keep` stops generation
    new0, _ = generate(m, [tok.bos_id], stop, GenConfig(max_new_tokens=4, temperature=0, min_new_tokens=0))
    assert new0 == []                                     # old behaviour: greedy picks a stop token -> empty
    new, _ = generate(m, [tok.bos_id], stop, GenConfig(max_new_tokens=4, temperature=0, min_new_tokens=1))
    assert new and new[0] == keep                         # stop tokens masked for the first token


def test_chat_loop_survives_errors_and_unicode(monkeypatch):
    """One failing turn must not end the session (old: any exception closed `friendlm chat`)."""
    from typer.testing import CliRunner
    import krishna.engine as E
    from krishna.cli import app

    class FakeEngine:
        def __init__(self, *a, **k):
            self.ckpt, self.device, self.session, self.online = None, "cpu", "s", False
            self.model = object()
            self.router = type("R", (), {"mode": "rule"})()
            self.calls = 0

        def available(self):
            return {"rag": False}

        def respond(self, q, on_token=None):
            self.calls += 1
            if q == "boom":
                raise RuntimeError("generation failed")
            on_token("नमस्ते �")
            from types import SimpleNamespace
            return SimpleNamespace(text="नमस्ते", raw_model_text="नमस्ते", gen_stats={"streamed": True},
                                   source="model", verification={}, tools=[], memories_used=[],
                                   memories_stored=[], citations=[], task="friendly", strategy="x", probs={},
                                   decision={}, total_ms=1.0)

    monkeypatch.setattr(E, "KrishnaEngine", FakeEngine)
    res = CliRunner().invoke(app, ["chat", "--offline"], input="boom\nhi\n/quit\n")
    assert res.exit_code == 0, res.output
    assert "error while answering" in res.output and "नमस्ते" in res.output


# ---------------------------------------------------------------- router
@pytest.mark.parametrize("q", ["soap", "yes", "no", "youtube", "ok", "who"])
def test_short_input_without_task_keyword_is_conversation(q):
    from krishna.router.router import Router

    class Learned:                                    # the real learned router: confidently wrong
        def predict_ids(self, ids):
            return {"friendly": 0.0, "information": 0.97, "reasoning": 1.0, "math": 0.0, "code": 1.0, "dsa": 0.0}

    r = Router(None, "rule")
    r.learned, r.mode, r.tok = Learned(), "hybrid", type("T", (), {"encode": staticmethod(lambda s: [1])})()
    probs, _ = r.route(q)
    assert max(probs, key=probs.get) == "friendly"


def test_short_input_with_task_keyword_keeps_task():
    from krishna.router.router import Router
    r = Router(None, "rule")
    probs, _ = r.route("sort this array")
    assert max(probs, key=probs.get) in ("dsa", "code")


# ---------------------------------------------------------------- data adapters / cleaning
def test_dialog_grouper_survives_chunk_boundaries_and_speakers():
    from krishna.data.adapters import DialogGrouper
    rows = [{"conv_id": "a", "utterance_idx": i, "speaker_idx": s, "utterance": u}
            for i, s, u in [(1, 1, "I lost my keys"), (2, 2, "Oh no, where?"), (3, 1, "At work"),
                            (4, 1, "I think"), (5, 2, "Did you check the desk?")]]
    g = DialogGrouper()
    out = list(g.feed(rows[:2])) + list(g.feed(rows[2:])) + list(g.flush())     # split across chunks
    assert out == [{"__dialog__": ["I lost my keys", "Oh no, where?", "At work I think", "Did you check the desk?"]}]


def test_ragged_csv_rows_are_kept(tmp_path):
    """EmpatheticDialogues listener rows have an extra field; pandas skipped them (half of every chat)."""
    from krishna.data.adapters import _iter_csv
    p = tmp_path / "ed.csv"
    p.write_text("conv_id,utterance_idx,speaker_idx,utterance\n"
                 "c1,1,1,I got a puppy\n"
                 "c1,2,2,How cute! What breed?,extra distractors|here\n"
                 "c1,3,1,A beagle\n"
                 "c1,4,2,Beagles are lovely,more|junk\n", encoding="utf-8")
    out = list(_iter_csv(p))
    assert out == [{"__dialog__": ["I got a puppy", "How cute! What breed?", "A beagle", "Beagles are lovely"]}]


def test_svamp_number_slots_filled():
    from krishna.data.adapters import row_to_record
    r = row_to_record({"Question": "number0 red apples and number1 green apples . how many ?", "Numbers": "7 2",
                       "Answer": "9.0"})
    assert r["messages"][0]["content"].startswith("7 red apples and 2 green")


def test_reasoning_records_keep_explanations():
    from krishna.data.adapters import row_to_record
    s = row_to_record({"question": "Could a cat fly a plane?", "answer": False,
                       "facts": ["Cats cannot read instruments", "Planes need trained pilots"]})
    assert s["messages"][1]["content"] == ("Cats cannot read instruments. Planes need trained pilots. "
                                           "So the answer is no.")
    mc = row_to_record({"question_stem": "The sun is responsible for", "answerKey": "B",
                        "choices": "{'text': array(['rain' 'plants growing'], dtype=object), "
                                   "'label': array(['A' 'B'], dtype=object)}"})
    assert mc["messages"][0]["content"].endswith("A) rain\nB) plants growing")
    assert mc["messages"][1]["content"] == "The answer is B) plants growing."


def test_placeholders_and_tokenized_spacing():
    from krishna.data.cleaning import fix_tokenized_spacing, has_placeholder, normalize
    assert normalize("Yes_comma_ I did") == "Yes, I did"
    assert has_placeholder("number0 apples") and not has_placeholder("phone numbers")
    assert fix_tokenized_spacing("hello , how are you ? i ' m fine .") == "hello, how are you? i'm fine."
    code = "x = f(a , b)\nreturn x"
    assert fix_tokenized_spacing(code) == code


def test_source_policy():
    from krishna.data.prepare import _apply_policy
    rec = {"type": "chat", "messages": [{"role": "user", "content": "Reverse a list."},
                                        {"role": "assistant", "content": "def r(x): return x[::-1]"}]}
    out, task = _apply_policy(rec, "elindbergs/python-train", "code")
    assert out["messages"][0]["content"].startswith("Write a Python function") and task == "code"
    assert _apply_policy(dict(rec), "marawanxmamdouh/dialogsum", "friendly")[0] is None
    assert _apply_policy(dict(rec), "thedevastator/alpaca-instructions-word-level-classification", "code")[1] \
        == "information"


# ---------------------------------------------------------------- SFT dataset
def test_fit_chat_keeps_answer_inside_long_passage(tok):
    from krishna.training.data import fit_chat
    ctx = " ".join(["filler words here"] * 300) + " The capital of France is Paris. " + \
          " ".join(["more filler"] * 300)
    msgs = [{"role": "user", "content": "what is the capital of france?"},
            {"role": "assistant", "content": "Paris"}]
    ids, mask = fit_chat(tok, msgs, "information", ctx, 256)   # test tokenizer: system prompt = 114 tokens
    assert len(ids) <= 257 and sum(mask) > 0
    assert "Paris." in tok.decode(ids[: ids.index(tok.special["<ASSISTANT>"])])     # passage window has it


def test_fit_chat_long_multiturn_keeps_last_reply(tok):
    from krishna.training.data import fit_chat
    msgs = []
    for i in range(20):
        msgs += [{"role": "user", "content": "how are you " * 5}, {"role": "assistant", "content": f"fine {i}"}]
    ids, mask = fit_chat(tok, msgs, "friendly", None, 192)
    assert sum(mask) > 0 and "fine 19" in tok.decode([t for t, m in zip(ids, mask) if m])


def _write_chat(d, name, recs):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def test_chat_dataset_filters_and_token_balance(tok, tmp_path):
    from krishna.training.data import ChatDataset
    d = tmp_path / "train"
    long = lambda t: {"messages": [{"role": "user", "content": "tell me"},  # noqa: E731
                                   {"role": "assistant", "content": "hello how are you " * 10}], "task": t}
    short = lambda t: {"messages": [{"role": "user", "content": "who"},  # noqa: E731
                                    {"role": "assistant", "content": "paris"}], "task": t}
    bad = {"messages": [{"role": "user", "content": "number0 apples"}, {"role": "assistant", "content": "5"}],
           "task": "math"}
    _write_chat(d, "chat_friendly.jsonl", [long("friendly")] * 50)
    _write_chat(d, "chat_information.jsonl", [short("information")] * 90 + [long("information")] * 10)
    _write_chat(d, "chat_math.jsonl", [bad] * 5 + [long("math")] * 20)
    ds = ChatDataset(tok, "train", 192, data_dir=tmp_path)
    assert ds.skipped["placeholder"] == 5
    w = ds.token_balanced_weights({"friendly": 0.5, "information": 0.25, "math": 0.25})
    rep = ds.mix_report(w, 1000)
    info = [i for i, (_, _, t) in enumerate(ds.index) if t == "information"]
    short_share = sum(w[i] for i in info if ds.short[i]) / sum(w[i] for i in info)
    assert short_share == pytest.approx(0.15, abs=1e-6)             # short replies capped, not removed
    for t, target in {"friendly": 0.5, "information": 0.25, "math": 0.25}.items():
        assert rep[t]["token_share"] == pytest.approx(target, abs=0.02)
    for i in range(len(ds)):
        assert int(ds[i]["loss_mask"].sum()) > 0


# ---------------------------------------------------------------- memory stage
def test_memory_stage_freezes_backbone_and_skips_empty_turns(tok, cfg, tmp_path):
    from krishna.config import TrainConfig
    from krishna.model.friendlm import FriendLM
    from krishna.training.trainer import train_memory
    torch.manual_seed(0)
    m = FriendLM(cfg)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    conv = {"task": "friendly", "messages": [
        {"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi how are you"},
        {"role": "user", "content": "sad exam"}, {"role": "assistant", "content": "sorry about the exam"},
        {"role": "user", "content": "yes"}, {"role": "assistant", "content": "what happened"}]}
    tc = TrainConfig(max_steps=3, lr=1e-2, warmup_steps=1, seq_len=127, extra={"tbptt": 2})
    train_memory(m, tok, [conv], tc, torch.device("cpu"), tmp_path, log=lambda *a: None, val_conversations=[conv])
    changed = {n for n, p in m.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all(n.startswith("memory.") for n in changed)
    assert (tmp_path / "best.pt").exists() or (tmp_path / "rejected.pt").exists()


# ---------------------------------------------------------------- checkpoint / tokenizer compatibility
def test_tokenizer_fingerprint_mismatch_is_refused(tok, cfg, tmp_path, monkeypatch):
    import krishna.tokenizer.bpe as B
    from krishna.model.friendlm import FriendLM
    from krishna.training.trainer import load_or_init
    m = FriendLM(cfg)
    torch.save({"config": cfg.to_dict(), "model": m.state_dict(), "extra": {"tokenizer_fp": "aaaa"}},
               tmp_path / "x.pt")
    monkeypatch.setattr(B, "tokenizer_fingerprint", lambda path=None: "bbbb")
    with pytest.raises(ValueError, match="different tokenizer"):
        load_or_init(cfg, tmp_path / "x.pt", torch.device("cpu"))


# ---------------------------------------------------------------- friendly sources that yielded 0 records (2026-12-03)
def test_personachat_json_reader(tmp_path):
    from krishna.data.adapters import iter_file_records
    d = {"train": [{"personality": ["i like dogs ."], "utterances": [
        {"history": ["hi !"], "candidates": ["x", "hello , how are you ?"]},
        {"history": ["hi !", "hello , how are you ?", "good , you ?"], "candidates": ["y", "great , thanks ."]}]}],
        "valid": []}
    p = tmp_path / "pc.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    r = list(iter_file_records(p, "friendly"))
    assert len(r) == 1 and [m["role"] for m in r[0]["messages"]] == ["user", "assistant", "user", "assistant"]
    assert r[0]["messages"][-1]["content"] == "great , thanks ."                 # gold = last candidate


def test_personachat_csv_chat_column(tmp_path):
    from krishna.data.adapters import iter_file_records
    p = tmp_path / "personality.csv"
    p.write_text(',Persona,chat\n0,i like dogs.,"hi there\nhello! do you like dogs?\nyes i do"\n', encoding="utf-8")
    r = list(iter_file_records(p, "friendly"))
    assert r and r[0]["messages"][0] == {"role": "user", "content": "hi there"}


def test_empathetic_customer_agent_reader(tmp_path):
    from krishna.data.adapters import iter_file_records
    p = tmp_path / "ed.csv"
    p.write_text(',Situation,emotion,empathetic_dialogues,labels\n'
                 '0,x,sad,"Customer :I lost my dog today.\nAgent :","Oh no, I am so sorry. What happened?"\n',
                 encoding="utf-8")
    r = list(iter_file_records(p, "friendly"))
    assert r == [{"type": "chat", "messages": [{"role": "user", "content": "I lost my dog today."},
                                                {"role": "assistant", "content": "Oh no, I am so sorry. What happened?"}]}]


def test_cornell_tsv_reader(tmp_path):
    from krishna.data.adapters import iter_dataset_files, iter_file_records
    (tmp_path / "movie_lines.tsv").write_text("L2\tu1\tm0\tB\tFine, you?\r\nL1\tu0\tm0\tA\tHow are you?\r\n"
                                              "L3\tu0\tm0\tA\tGreat.\r\n", encoding="utf-8")
    (tmp_path / "movie_conversations.tsv").write_text("u0\tu1\tm0\t['L1' 'L2' 'L3']\n", encoding="utf-8")
    files = list(iter_dataset_files(tmp_path))
    assert [f.name for f in files] == ["movie_lines.tsv"]                      # conversations file is not re-read
    r = list(iter_file_records(files[0], "friendly"))
    # turns ordered by the conversation file; the trailing unanswered user turn is dropped (records end on a reply)
    assert [m["content"] for m in r[0]["messages"]] == ["How are you?", "Fine, you?"]


def test_source_cap_policy_present():
    from krishna.data.prepare import SOURCE_POLICY
    assert SOURCE_POLICY["marvelsamuel/empathetic-dialogues"]["max_records"] > 0


def test_minhash_does_not_merge_different_small_talk_but_catches_near_copies():
    from krishna.data.cleaning import MinHashDeduper
    a = ("hi how are you today | doing great. i had the day off, you? | i only worked half a day i work at the bank | "
         "that is nice . i work a lot | what do you do ? | just office work , but it is a lot | oh ok i am a teller")
    b = ("hello there how are you ? | i am doing well. how are you? | i am great thanks, do like boating? | i like it "
         "when i can get away from my job at the grocery store | its my favorite activity outside of being a dad")
    d = MinHashDeduper()
    assert not d.is_duplicate(a) and not d.is_duplicate(b)                        # previously: b flagged
    near = a.replace("work at the bank", "work at the bank downtown").replace("teller", "bank teller")
    assert d.is_duplicate(near) and d.is_duplicate(a)                             # near-copy and exact copy


def test_find_checkpoint_skips_stale_later_stage(tmp_path, monkeypatch):
    """Chat must not load a memory checkpoint built before the current SFT (audit 2026-12-03)."""
    import os
    import time
    import krishna.engine as E
    monkeypatch.setattr(E, "CKPT_DIR", tmp_path)
    def mk(name, t):
        p = tmp_path / name / "best.pt"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x")
        os.utime(p, (t, t))
        return p
    now = time.time()
    mk("knb-tiny_pretrain", now - 300)
    mem = mk("knb-tiny_memory", now - 200)
    sft = mk("knb-tiny_sft", now - 100)                     # SFT retrained after memory was built
    notes = []
    assert E.find_checkpoint(warn=notes.append) == sft and notes and "stale" in notes[0]
    os.utime(mem, (now, now))                                # memory re-run on the new SFT
    assert E.find_checkpoint() == mem
    mk("nano_sft", now - 10_000)                             # older model size is not chosen
    assert E.find_checkpoint() == mem


def test_find_checkpoint_skips_corrupt_archive(tmp_path, monkeypatch):
    """A torn / text-mangled zip checkpoint must not be chosen (2026-12-04 knb-tiny_memory incident)."""
    import os
    import time
    import torch
    import krishna.engine as E
    monkeypatch.setattr(E, "CKPT_DIR", tmp_path)
    now = time.time()
    sft = tmp_path / "knb-tiny_sft" / "best.pt"
    sft.parent.mkdir()
    torch.save({"model": {}}, sft)
    os.utime(sft, (now - 100, now - 100))
    mem = tmp_path / "knb-tiny_memory" / "best.pt"
    mem.parent.mkdir()
    good = sft.read_bytes()
    mem.write_bytes(good.decode("utf-8", errors="replace").encode("utf-8"))   # the exact text-copy damage seen
    notes = []
    assert E.checkpoint_readable(sft) and not E.checkpoint_readable(mem)
    assert E.find_checkpoint(warn=notes.append) == sft and any("unreadable" in n for n in notes)


def test_model_save_is_atomic(tmp_path):
    from krishna.model.friendlm import FriendLM
    import inspect
    assert ".tmp" in inspect.getsource(FriendLM.save)
