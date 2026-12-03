"""Builder for definition / identity SFT data and the processed-data source caps (audit 2026-12-04)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("bdi", ROOT / "scripts" / "build_definitions_identity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lead_regex_and_sentences():
    b = _builder()
    m = b.LEAD.match(b._sentences("Alabama (/ˌæləˈbæmə/) is a state in the Southeastern region of the US.", 1))
    assert m and m.group("subj") == "Alabama" and m.group("verb") == "is"
    m2 = b.LEAD.match("He went home and is a doctor.")
    assert m2 is None or not b.good_subject(m2.group("subj"))         # clause subjects rejected
    assert b.good_subject("Alabama") and b.good_subject("Albert Einstein")
    assert not b.good_subject("The cat") and not b.good_subject("A digital refractometer") and not b.good_subject("Paris and London")
    assert b._sentences("A is a b. C is d. E is f.", 2) == "A is a b. C is d."


def test_identity_examples_are_grounded_in_identity_facts():
    b = _builder()
    from krishna.identity import load_identity
    ident = load_identity()
    ex = b.identity_examples(50)
    assert len(ex) == 50
    for r in ex:
        u, a = r["messages"]
        assert u["role"] == "user" and a["role"] == "assistant" and a["content"]
    names = [r for r in ex if "name" in r["messages"][0]["content"].lower()]
    assert names and all(ident.name in r["messages"][1]["content"] for r in names)


def test_apply_source_caps_only_rewrites_capped_files(tmp_path, monkeypatch):
    import krishna.data.prepare as prep
    d = tmp_path / "train"
    d.mkdir()
    capped = "vissarionmoutafis/triviaqatosquad"
    cap = prep.SOURCE_POLICY[capped]["max_records"]
    rows = [{"source": capped, "i": i} for i in range(cap + 7)] + [{"source": "other", "i": 0}]
    (d / "chat_information.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    untouched = d / "chat_code.jsonl"
    untouched.write_text(json.dumps({"source": "other"}) + "\n", encoding="utf-8")
    mtime = untouched.stat().st_mtime_ns
    monkeypatch.setattr(prep, "PROCESSED_DIR", tmp_path)
    removed = prep.apply_source_caps("train", log=lambda *_: None)
    assert removed == {capped: 7}
    kept = [json.loads(line) for line in (d / "chat_information.jsonl").open(encoding="utf-8")]
    assert sum(r["source"] == capped for r in kept) == cap and kept[-1]["source"] == "other"
    assert untouched.stat().st_mtime_ns == mtime
    assert not list(d.glob("*.capping"))


def test_instruction_sources_capped_and_language_filtered():
    from krishna.data.cleaning import detect_script
    from krishna.data.prepare import SOURCE_POLICY
    for s in ("hf/smoltalk_magpie", "hf/tulu3_sft", "hf/smoltalk2_if"):
        assert SOURCE_POLICY[s]["max_records"] <= 25000 and SOURCE_POLICY[s]["keep_lang"] == ["en"]
    assert detect_script("Explain photosynthesis in simple words.") in SOURCE_POLICY["hf/tulu3_sft"]["keep_lang"]
    assert detect_script("请解释光合作用的过程以及它为什么重要。") not in SOURCE_POLICY["hf/tulu3_sft"]["keep_lang"]
