"""Dataset adapters: turn any downloaded file into unified FriendLM records.

Kaggle mirrors of the same dataset use different column names, so instead of
one adapter per dataset id we detect the *schema* (column names / structure).

Unified record types (one JSON object per line):
  {"type": "text", "text": ...}                                   -> language pretraining
  {"type": "chat", "messages": [{"role","content"}...], "context"?} -> conversation / QA / math / code
  {"type": "label", "text": ..., "label": ...}                    -> auxiliary emotion data
Every record also gets "task", "source", "lang" later in prepare.py.
"""
from __future__ import annotations

import ast
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

TEXT_EXT = {".txt", ".md"}
MAX_JSON_BYTES = 250_000_000   # whole-file json.loads needs ~10x RAM; 600MB OOM'd a 16GB machine (210MB PersonaChat loads in ~2GB)

PAIR_KEYS = [  # (user column, assistant column, optional extra-input column)
    ("instruction", "output", "input"), ("instruction", "response", "context"),
    ("question", "answer", None), ("question", "answers", None), ("problem", "solution", None),
    ("prompt", "completion", None), ("prompt", "response", None), ("prompt", "chosen", None),
    ("query", "response", None), ("input", "output", None), ("input", "target", None),
    ("context", "response", None), ("text", "summary", None), ("dialogue", "summary", None),
    ("question", "code", None), ("problem", "code", None), ("intent", "snippet", None),
    ("func_documentation_string", "func_code_string", None), ("docstring", "code", None),
]
DIALOG_KEYS = ["dialog", "dialogue", "dialogs", "utterances", "conversation", "turns", "dialog_text", "chat"]
TEXT_KEYS = ["text", "story", "content", "article", "body", "sentence", "passage", "document"]
GROUP_KEYS = ["dialogueid", "dialogue_id", "conversation_id", "conv_id", "dialog_id", "conv"]
SPEAKER_LINE = re.compile(r"^\s*([A-Za-z][\w .'-]{0,24}?)\s*:\s+(.+)$")


# ---------------------------------------------------------------- helpers
def _turns_to_messages(turns: list[str]) -> list[dict]:
    turns = [str(t).strip() for t in turns if str(t).strip()]
    if len(turns) % 2:            # conversations must end with an assistant reply
        turns = turns[:-1]
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]


def _parse_dialog_cell(cell) -> list[str]:
    """Handles python lists, numpy-repr lists ("['a' 'b']"), __eou__ and newline separated text."""
    if isinstance(cell, (list, tuple)):
        return [str(x) for x in cell]
    s = str(cell)
    if "__eou__" in s:
        return [t for t in s.split("__eou__") if t.strip()]
    if s.startswith("[") and s.endswith("]"):
        quoted = re.findall(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"", s)
        # NumPy repr "['a' 'b']" has no commas; literal_eval would CONCATENATE the strings
        # (implicit string concatenation) and merge the whole dialogue into one turn.
        if quoted and re.search(r"['\"]\s+['\"]", s) and "," not in re.sub(r"'[^']*'|\"[^\"]*\"", "", s):
            return [a or b for a, b in quoted]
        try:
            v = ast.literal_eval(s)
            if isinstance(v, (list, tuple)):
                return [str(x) for x in v]
        except Exception:
            if quoted:
                return [a or b for a, b in quoted]
    lines = [ln for ln in s.split("\n") if ln.strip()]
    return [SPEAKER_LINE.sub(r"\2", ln) for ln in lines]


def _answer_text(v) -> str:
    """SQuAD-style answers come as dicts / string-repr dicts."""
    if isinstance(v, dict):
        t = v.get("text")
        return str(t[0] if isinstance(t, (list, tuple)) and t else t or "")
    s = str(v)
    if s.startswith("{") and "text" in s:
        try:
            return _answer_text(ast.literal_eval(s))
        except Exception:
            m = re.search(r"'text':\s*\[?'([^']+)'", s)
            return m.group(1) if m else s
    return s


_NUM_SLOT = re.compile(r"\bnumber(\d+)\b")


def fill_number_slots(row: dict) -> dict:
    """SVAMP / ASDiv-A / MAWPS store questions as 'number0 apples and number1 pears' plus a
    'Numbers' column ('7 2'). Substitute the real values; leftover slots make the record unusable
    (it is dropped later by the placeholder filter in cleaning)."""
    cols = {k.lower().strip(): k for k in row}
    if "numbers" not in cols:
        return row
    nums = str(row[cols["numbers"]] or "").split()
    out = dict(row)
    for k, v in row.items():
        if isinstance(v, str) and "number" in v and k != cols["numbers"]:
            out[k] = _NUM_SLOT.sub(lambda m: (nums[int(m.group(1))] if int(m.group(1)) < len(nums) else m.group(0)), v)
    return out


_NP_ARRAY = re.compile(r"array\((\[.*?\])(?:,\s*dtype=\w+)?\)", re.S)


def _parse_choices(v) -> list[tuple[str, str]]:
    """Multiple-choice options as [(label, text)] from: list of dicts, {'label': [...], 'text': [...]}
    or the NumPy repr pandas writes ("{'label': array(['A' 'B'], dtype=object), ...}")."""
    if isinstance(v, str):
        s = _NP_ARRAY.sub(r"\1", v.replace("\n", " "))
        s = re.sub(r"'\s+'", "', '", s)                     # numpy repr has no commas between items
        try:
            v = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return []
    if isinstance(v, dict) and "label" in v and "text" in v:
        labels = [str(l) for l in v["label"]]
        if any(len(l) > 2 for l in labels):              # a Kaggle OpenBookQA copy repeats the texts as labels
            labels = [chr(65 + i) for i in range(len(v["text"]))]
        return list(zip(labels, (str(t) for t in v["text"])))
    if isinstance(v, list):
        return [(str(c.get("label", "")), str(c.get("text", ""))) for c in v if isinstance(c, dict)]
    return []


def _yes_no(v) -> str | None:
    s = str(v).strip().lower()
    return "Yes" if s in ("true", "yes", "1") else "No" if s in ("false", "no", "0") else None


def reasoning_record(row: dict) -> dict | None:
    """Reasoning data WITH the dataset's own explanations (audit: chat_reasoning held only bare
    'True'/'False' targets, which teach a label, not reasoning). Nothing is generated here: replies are
    assembled from human-written fields (StrategyQA `facts`, OpenBookQA `fact1`)."""
    cols = {k.lower().strip(): k for k in row}
    get = lambda name: row.get(cols[name]) if name in cols else None  # noqa: E731
    # StrategyQA: implicit multi-hop yes/no question + supporting facts
    if "question" in cols and "answer" in cols and "facts" in cols:
        yn = _yes_no(get("answer"))
        facts = get("facts")
        if isinstance(facts, str):
            try:
                facts = ast.literal_eval(facts)
            except (ValueError, SyntaxError):
                facts = [facts]
        facts = [str(f).strip().rstrip(".") + "." for f in (facts or []) if str(f).strip()]
        if yn is None or not facts:
            return None
        reply = " ".join(facts) + f" So the answer is {yn.lower()}."
        return {"type": "chat", "messages": [{"role": "user", "content": str(get("question")).strip()},
                                             {"role": "assistant", "content": reply}]}
    # OpenBookQA / CommonsenseQA / ARC: multiple choice with an answer key
    if "answerkey" in cols and ("choices" in cols or "question" in cols):
        key = str(get("answerkey") or "").strip()
        q = get("question_stem") or get("question")
        if isinstance(q, str) and q.strip().startswith("{"):
            try:
                q = ast.literal_eval(q)
            except (ValueError, SyntaxError):
                pass
        choices = _parse_choices(get("choices")) if "choices" in cols else []
        if isinstance(q, dict):
            choices = choices or _parse_choices(q.get("choices"))
            q = q.get("stem") or q.get("question")
        if not key or not q or not choices:
            return None
        ans = dict(choices).get(key)
        if ans is None:
            return None
        opts = "\n".join(f"{l}) {t}" for l, t in choices)
        fact = str(get("fact1") or "").strip()
        reply = (fact[0].upper() + fact[1:].rstrip(".") + f". So the answer is {key}) {ans}." if fact
                 else f"The answer is {key}) {ans}.")
        return {"type": "chat", "messages": [{"role": "user", "content": f"{str(q).strip()}\n{opts}"},
                                             {"role": "assistant", "content": reply}]}
    return None


_CUSTOMER = re.compile(r"Customer\s*:\s*(.*?)\s*(?:Agent\s*:\s*)?$", re.S)


def empathetic_customer_agent(row: dict) -> dict | None:
    """atharvjairath/empathetic-dialogues: cell 'Customer :<text>\nAgent :' + labels = the agent's reply.
    (Previously matched the emotion-LABEL branch because of its `emotion` column and yielded nothing.)"""
    cols = {k.lower().strip(): k for k in row}
    if "empathetic_dialogues" not in cols or "labels" not in cols:
        return None
    cell, reply = str(row[cols["empathetic_dialogues"]] or ""), str(row[cols["labels"]] or "").strip()
    m = _CUSTOMER.search(cell.split("Customer :")[-1] and "Customer :" + cell.split("Customer :")[-1])
    user = (m.group(1) if m else "").strip()
    if not user or not reply or reply.lower() == "nan":
        return None
    return {"type": "chat", "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]}


def row_to_record(row: dict) -> dict | None:
    row = fill_number_slots(row)
    rec = reasoning_record(row) or empathetic_customer_agent(row)
    if rec is not None:
        return rec
    cols = {k.lower().strip(): k for k in row}
    get = lambda name: row.get(cols[name]) if name in cols else None  # noqa: E731

    # ShareGPT / OpenAI style messages column
    for key in ("messages", "conversations"):
        if key in cols:
            msgs = get(key)
            if isinstance(msgs, str):
                try:
                    msgs = json.loads(msgs)
                except Exception:
                    try:
                        msgs = ast.literal_eval(msgs)
                    except Exception:
                        msgs = None
            if isinstance(msgs, list) and msgs:
                turns = [m.get("content") or m.get("value") or "" for m in msgs if isinstance(m, dict)]
                sys = [m for m in msgs if isinstance(m, dict) and (m.get("role") or m.get("from")) == "system"]
                if sys:
                    turns = turns[1:]
                out = _turns_to_messages(turns)
                if out:
                    return {"type": "chat", "messages": out}

    for u, a, extra in PAIR_KEYS:
        if u in cols and a in cols and get(u) not in (None, "") and get(a) not in (None, ""):
            user = str(get(u))
            if extra and extra in cols and get(extra) not in (None, "") and str(get(extra)) != "nan":
                user = f"{user}\n\n{get(extra)}"
            ans = _answer_text(get(a)) if a == "answers" else str(get(a))
            rec = {"type": "chat", "messages": _turns_to_messages([user, ans])}
            if "context" in cols and extra != "context" and u != "context":
                rec["context"] = str(get("context"))   # passage for RAG-grounded training
            return rec if rec["messages"] else None

    for k in DIALOG_KEYS:
        if k in cols and get(k) not in (None, ""):
            msgs = _turns_to_messages(_parse_dialog_cell(get(k)))
            if msgs:
                return {"type": "chat", "messages": msgs}

    if "label" in cols or "emotion" in cols or "labels" in cols:
        lab = get("label") if "label" in cols else get("emotion") if "emotion" in cols else get("labels")
        for k in TEXT_KEYS + ["utterance"]:
            if k in cols and get(k):
                return {"type": "label", "text": str(get(k)), "label": str(lab)}

    for k in TEXT_KEYS:
        if k in cols and get(k) not in (None, "") and str(get(k)) != "nan":
            return {"type": "text", "text": str(get(k))}
    return None


# ---------------------------------------------------------------- readers (streaming)
def _csv_has_ragged_rows(path: Path, sep: str, probe: int = 2000) -> bool:
    """True if some data rows have MORE fields than the header (e.g. EmpatheticDialogues: listener rows
    carry an extra distractor-candidates field). pandas on_bad_lines='skip' silently dropped those rows -
    half of every ED conversation - which shifted user/assistant alternation (audit 2026-12-02)."""
    import csv
    try:
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            rd = csv.reader(f, delimiter=sep)
            header = next(rd, [])
            for i, row in enumerate(rd):
                if len(row) > len(header):
                    return True
                if i >= probe:
                    break
    except (csv.Error, OSError):
        return False
    return False


def _iter_csv(path: Path, sep=None) -> Iterator[dict]:
    import pandas as pd
    if sep is None:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
    grouper = DialogGrouper()
    if _csv_has_ragged_rows(path, sep):
        # keep every row, drop only the surplus trailing fields (pandas' python engine also chokes on the
        # stray quotes inside ED's distractor field, so use the stdlib csv reader here)
        import csv
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            rd = csv.reader(f, delimiter=sep)
            header = next(rd, [])
            batch: list[dict] = []
            for row in rd:
                if not row:
                    continue
                batch.append(dict(zip(header, row[:len(header)] + [""] * (len(header) - len(row)))))
                if len(batch) >= 5000:
                    yield from grouper.feed(batch)
                    batch = []
            yield from grouper.feed(batch)
        yield from grouper.flush()
        return
    try:
        for chunk in pd.read_csv(path, sep=sep, chunksize=5000, dtype=str, on_bad_lines="skip",
                                 encoding_errors="replace", engine="python" if sep == "\t" else "c"):
            yield from grouper.feed(chunk.fillna("").to_dict("records"))
    except Exception:
        pass
    yield from grouper.flush()


SPEAKER_KEYS = ["speaker_idx", "speaker_id", "speaker", "author", "role", "from", "user_id"]
ORDER_KEYS = ["utterance_idx", "turn_id", "turn", "utterance_id", "turn_idx", "message_idx"]


class DialogGrouper:
    """Ubuntu/EmpatheticDialogues-style CSVs store one utterance per row with a dialogue id column.

    Fixes (audit 2026-12-02): rows used to be grouped per 5000-row pandas chunk, so any conversation
    crossing a chunk boundary was split and its second half started on the LISTENER's turn (roles
    swapped); utterance order and speaker ids were ignored. Now: groups persist across chunks (a
    dialogue is emitted when its id changes, rows of one dialogue are contiguous in these files),
    turns are sorted by the order column, and consecutive turns by the same speaker are merged so
    alternation always follows real speaker changes. The first speaker becomes the user."""

    def __init__(self):
        self.cols = None
        self.cur_id, self.rows = None, []
        self.done: set[str] = set()

    def _setup(self, row: dict):
        cols = {k.lower().strip(): k for k in row}
        gk = next((cols[g] for g in GROUP_KEYS if g in cols), None)
        tk = next((cols[t] for t in ("text", "utterance", "message") if t in cols), None)
        sk = next((cols[s] for s in SPEAKER_KEYS if s in cols), None)
        ok = next((cols[o] for o in ORDER_KEYS if o in cols), None)
        self.cols = (gk, tk, sk, ok) if gk and tk else ()

    def _emit(self) -> Iterator[dict]:
        rows, self.rows = self.rows, []
        if len(rows) < 2:
            return
        _, tk, sk, ok = self.cols
        if ok:
            def order(r):
                try:
                    return float(r[ok])
                except (TypeError, ValueError):
                    return 0.0
            rows = sorted(rows, key=order)
        turns: list[str] = []
        prev = object()
        for r in rows:
            text = str(r[tk]).strip()
            if not text:
                continue
            spk = r[sk] if sk else None
            if sk and turns and spk == prev:
                turns[-1] += " " + text           # same speaker twice in a row: one turn
            else:
                turns.append(text)
            prev = spk
        if len(turns) >= 2:
            yield {"__dialog__": turns}

    def feed(self, rows: list[dict]) -> Iterator[dict]:
        if not rows:
            return
        if self.cols is None:
            self._setup(rows[0])
        if not self.cols:
            yield from rows
            return
        gk = self.cols[0]
        for r in rows:
            gid = r[gk]
            if gid != self.cur_id:
                yield from self._emit()
                self.cur_id = gid
            self.rows.append(r)

    def flush(self) -> Iterator[dict]:
        if self.cols:
            yield from self._emit()


def _maybe_grouped(rows: list[dict]) -> Iterator[dict]:
    """Group an in-memory list of utterance rows (kept for callers outside the CSV reader)."""
    g = DialogGrouper()
    yield from g.feed(rows)
    yield from g.flush()


def _iter_json(path: Path) -> Iterator[dict]:
    if path.suffix.lower() == ".jsonl" or path.name.endswith(".jsonl"):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    v = json.loads(line)
                    if isinstance(v, dict):
                        yield v
                except json.JSONDecodeError:
                    continue
        return
    if path.stat().st_size > MAX_JSON_BYTES:
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError:   # many ".json" files are really JSON-lines
        yield from _iter_jsonl_fallback(path)
        return
    if isinstance(data, dict) and any(isinstance(v, list) and v and isinstance(v[0], dict) and "utterances" in v[0]
                                      for v in data.values()):
        # PersonaChat (self_original): the last utterance's history + its gold reply (last candidate) is the whole
        # dialogue; history[0] is the partner, so the bot (gold reply side) becomes the assistant.
        for split in data.values():
            for dialog in split if isinstance(split, list) else []:
                utts = dialog.get("utterances") or []
                if utts and utts[-1].get("candidates"):
                    turns = list(utts[-1].get("history", [])) + [utts[-1]["candidates"][-1]]
                    if len(turns) >= 2:
                        yield {"__dialog__": turns}
        return
    if isinstance(data, dict):
        if "data" in data and isinstance(data["data"], list):      # SQuAD v1/v2 nested format
            for art in data["data"]:
                for p in art.get("paragraphs", []) if isinstance(art, dict) else []:
                    for qa in p.get("qas", []):
                        ans = (qa.get("answers") or [{}])
                        if ans and ans[0].get("text"):
                            yield {"question": qa["question"], "answer": ans[0]["text"], "context": p["context"]}
            return
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    for v in data if isinstance(data, list) else []:
        if isinstance(v, dict):
            yield v
        elif isinstance(v, list):
            yield {"__dialog__": v}


def _iter_jsonl_fallback(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                v = json.loads(line)
                if isinstance(v, dict):
                    yield v
            except json.JSONDecodeError:
                continue


def _iter_parquet(path: Path) -> Iterator[dict]:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000):
        yield from batch.to_pylist()


def _iter_text(path: Path, category: str) -> Iterator[dict]:
    with open(path, encoding="utf-8", errors="replace") as f:
        head = f.read(4000)
    if "+++$+++" in head:                         # Cornell movie dialogs
        yield from _cornell(path.parent)
        return
    speaker_lines = sum(bool(SPEAKER_LINE.match(ln)) for ln in head.splitlines())
    if category != "pretrain" and speaker_lines >= 4:   # "Human 1: hi" / "A: hey" transcripts
        yield from _speaker_transcript(path)
        return
    buf: list[str] = []
    size = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                if size > 1500:
                    yield {"__text__": "".join(buf)}
                    buf, size = [], 0
                continue
            buf.append(line)
            size += len(line)
            if size > 4000:
                yield {"__text__": "".join(buf)}
                buf, size = [], 0
    if buf:
        yield {"__text__": "".join(buf)}


def _speaker_transcript(path: Path) -> Iterator[dict]:
    turns: list[str] = []
    prev = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = SPEAKER_LINE.match(line)
            if not m:
                if not line.strip() and len(turns) >= 2:     # blank line = new conversation
                    yield {"__dialog__": turns}
                    turns, prev = [], None
                continue
            spk, text = m.groups()
            # files without blank lines (e.g. human_chat.txt): a fresh greeting starts a new conversation,
            # and very long transcripts are cut into 10-turn windows
            if len(turns) >= 2 and (len(turns) >= 10 or re.match(r"(?i)^\s*(hi|hello|hey)\b[!. ]*$", text)):
                yield {"__dialog__": turns}
                turns, prev = [], None
            if spk == prev and turns:
                turns[-1] += " " + text
            else:
                turns.append(text)
            prev = spk
    if len(turns) >= 2:
        yield {"__dialog__": turns}


_cornell_done: set[str] = set()


def _cornell(folder: Path) -> Iterator[dict]:
    if str(folder) in _cornell_done:
        return
    _cornell_done.add(str(folder))
    lines_f = next(folder.rglob("movie_lines.txt"), None)
    conv_f = next(folder.rglob("movie_conversations.txt"), None)
    if not lines_f or not conv_f:
        return
    lines = {}
    with open(lines_f, encoding="iso-8859-1") as f:
        for ln in f:
            p = ln.split(" +++$+++ ")
            if len(p) == 5:
                lines[p[0]] = p[4].strip()
    with open(conv_f, encoding="iso-8859-1") as f:
        for ln in f:
            ids = ast.literal_eval(ln.split(" +++$+++ ")[-1].strip())
            turns = [lines[i] for i in ids if i in lines]
            if len(turns) >= 2:
                yield {"__dialog__": turns}


def _cornell_tsv(folder: Path) -> Iterator[dict]:
    """Kaggle TSV copy of the Cornell movie-dialog corpus: movie_lines.tsv (id, user, movie, name, text) and
    movie_conversations.tsv (u1, u2, movie, "['L194' 'L195' ...]")."""
    lines_f, conv_f = folder / "movie_lines.tsv", folder / "movie_conversations.tsv"
    if not lines_f.exists() or not conv_f.exists():
        return
    lines = {}
    with open(lines_f, encoding="utf-8", errors="replace") as f:
        for ln in f:
            p = ln.rstrip("\r\n").split("\t")
            if len(p) >= 5:
                lines[p[0]] = p[4].strip()
    with open(conv_f, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ids = re.findall(r"L\d+", ln.split("\t")[-1])
            turns = [lines[i] for i in ids if lines.get(i)]
            if len(turns) >= 2:
                yield {"__dialog__": turns}


def _iter_xml(path: Path) -> Iterator[dict]:
    import xml.etree.ElementTree as ET
    try:
        for _, el in ET.iterparse(path, events=("end",)):
            if el.text and len(el.text.strip()) > 40 and len(el) == 0:
                yield {"__text__": el.text}
            el.clear()
    except ET.ParseError:
        return


def _iter_arrow(path: Path) -> Iterator[dict]:
    """Hugging Face `save_to_disk` shards. Text columns are read directly; pre-tokenized shards
    (input_ids only, e.g. TinyStories 'train-ready') are decoded with the tokenizer.json shipped
    alongside them - never with ours."""
    import pyarrow as pa
    with pa.memory_map(str(path)) as src:
        try:
            table = pa.ipc.open_stream(src).read_all()
        except pa.ArrowInvalid:
            table = pa.ipc.open_file(src).read_all()
    cols = table.column_names
    text_col = next((c for c in TEXT_KEYS if c in cols), None)
    if text_col:
        for batch in table.select([text_col]).to_batches(2048):
            for t in batch.column(0).to_pylist():
                if t:
                    yield {"__text__": t}
        return
    if "input_ids" not in cols:
        return
    tok_file = next((d / "tokenizer.json" for d in path.parents if (d / "tokenizer.json").exists()), None)
    if tok_file is None:
        return
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_file))
    for batch in table.select(["input_ids"]).to_batches(1024):
        for text in tok.decode_batch(batch.column(0).to_pylist(), skip_special_tokens=True):
            if text.strip():
                yield {"__text__": text.strip()}


WIKI_HEAD = re.compile(r"^ = [^=].* = $")


def _iter_wikitext(path: Path) -> Iterator[dict]:
    """WikiText *.raw: one article per ' = Title = ' heading; undo the @-@ @,@ @.@ escapes."""
    buf: list[str] = []

    def flush():
        text = "".join(buf).replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        text = re.sub(r" ([.,;:!?)'])", r"\1", re.sub(r"\( ", "(", text)).strip()
        return {"__text__": text} if len(text) > 200 else None

    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if WIKI_HEAD.match(line) and buf:
                if rec := flush():
                    yield rec
                buf = []
            buf.append(line)
    if buf and (rec := flush()):
        yield rec


OASST_COLS = {"message_id", "parent_id", "role", "text"}


def _oasst_columns(path: Path) -> bool:
    try:
        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq
            return OASST_COLS <= set(pq.read_schema(path).names)
        if path.suffix.lower() == ".csv":
            with open(path, encoding="utf-8", errors="replace") as f:
                return OASST_COLS <= set(f.readline().strip().split(","))
    except Exception:
        return False
    return False


def _iter_oasst(path: Path, lang: str = "en") -> Iterator[dict]:
    """OpenAssistant message trees -> conversations. Each prompter turn is followed by its BEST-ranked
    assistant reply (rank 0); every root-to-leaf path along those replies becomes one chat.
    Deleted / non-English messages are skipped."""
    import pandas as pd
    cols = ["message_id", "parent_id", "role", "text", "lang", "rank", "deleted"]
    df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    df = df[[c for c in cols if c in df.columns]]
    if "lang" in df:
        df = df[df["lang"] == lang]
    if "deleted" in df:
        df = df[~df["deleted"].astype(str).str.lower().eq("true")]
    if "rank" in df:
        df = df.sort_values("rank", na_position="last")
    kids: dict[str, list] = defaultdict(list)
    for r in df.itertuples(index=False):
        kids[str(r.parent_id) if isinstance(r.parent_id, str) else ""].append(r)

    def walk(msg, turns):
        turns = turns + [msg.text]
        children = kids.get(msg.message_id, [])
        if msg.role == "prompter":
            children = children[:1]                    # best-ranked assistant reply only
        if not children:
            if len(turns) >= 2:
                yield {"__dialog__": turns if msg.role == "assistant" else turns[:-1]}
            return
        for ch in children[:2]:                        # at most 2 branches per prompter follow-up
            yield from walk(ch, turns)

    for root in kids.get("", []):
        if root.role == "prompter":
            yield from walk(root, [])


def iter_file_records(path: Path, category: str, limit: int | None = None) -> Iterator[dict]:
    ext = path.suffix.lower()
    if ext in (".parquet", ".csv") and _oasst_columns(path):
        rows = _iter_oasst(path)
    elif ext == ".arrow":
        rows = _iter_arrow(path)
    elif ext == ".raw":
        rows = _iter_wikitext(path)
    elif path.name == "movie_lines.tsv":
        rows = _cornell_tsv(path.parent)
    elif ext in (".csv", ".tsv"):
        rows = _iter_csv(path)
    elif ext in (".json", ".jsonl"):
        rows = _iter_json(path)
    elif ext == ".parquet":
        rows = _iter_parquet(path)
    elif ext in TEXT_EXT:
        rows = _iter_text(path, category)
    elif ext == ".xml":
        rows = _iter_xml(path)
    else:
        return
    n = 0
    for row in rows:
        if "__dialog__" in row:
            msgs = _turns_to_messages(row["__dialog__"])
            rec = {"type": "chat", "messages": msgs} if msgs else None
        elif "__text__" in row:
            rec = {"type": "text", "text": row["__text__"]}
        else:
            rec = row_to_record(row)
        if rec:
            yield rec
            n += 1
            if limit and n >= limit:
                return


def iter_dataset_files(folder: Path) -> Iterator[Path]:
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".csv", ".tsv", ".json", ".jsonl", ".parquet", ".txt", ".md", ".xml",
                                                ".arrow", ".raw"}:
            if "movie_conversations" in p.name or "movie_titles" in p.name or "movie_characters" in p.name \
                    or "raw_script_urls" in p.name:
                continue
            yield p
