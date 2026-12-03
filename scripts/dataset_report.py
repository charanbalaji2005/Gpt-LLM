"""Measured report + fingerprint of the processed SFT data (run after `friendlm dataset prepare`).

Every number is MEASURED by encoding records exactly as training does (ChatDataset.encode_fit / fit_chat at the
training seq_len), not estimated from characters:
  accepted records per split/file and per capability group, rejected/dropped counts from prepare's stats.json,
  reply-filter negatives (neg_*.jsonl), assistant-target tokens after truncation, zero-target samples,
  truncation rates (sequence over the window / reply partly cut), and the group token distribution that the
  group sampler will produce. Writes a fingerprint (sha256 of every processed file + tokenizer fingerprint).

    python scripts/dataset_report.py [--seq 384] [--sample 0]      # 0 = every record
Output: datasets/manifests/processed_report.json (+ printed summary)
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from krishna.config import PROCESSED_DIR  # noqa: E402
from krishna.tokenizer.bpe import KrishnaTokenizer, tokenizer_fingerprint  # noqa: E402
from krishna.training.data import SFT_GROUP_TARGETS, SYSTEM_PROMPT, fit_chat, record_group  # noqa: E402

OUT = ROOT / "datasets" / "manifests" / "processed_report.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv):
    seq = int(argv[argv.index("--seq") + 1]) if "--seq" in argv else 384
    sample = int(argv[argv.index("--sample") + 1]) if "--sample" in argv else 0
    tok = KrishnaTokenizer.load()
    t0 = time.time()
    rep: dict = {"seq_len": seq, "sampled_per_file": sample or "all", "files": {}, "groups": {},
                 "tokenizer_fingerprint": tokenizer_fingerprint(), "system_prompt_tokens": len(tok.encode(SYSTEM_PROMPT))}
    grp_tok, grp_rec = Counter(), Counter()
    for split_dir in sorted(p for p in PROCESSED_DIR.iterdir() if p.is_dir()):
        for f in sorted(split_dir.glob("*.jsonl")):
            key = f"{split_dir.name}/{f.stem}"
            with open(f, "rb") as fh:                       # streamed: pretrain.jsonl is several GB
                n_lines = sum(1 for _ in fh)
            info = {"records": n_lines, "sha256": sha256(f), "bytes": f.stat().st_size}
            if f.stem.startswith("chat_"):
                idx = range(n_lines)
                if sample and n_lines > sample:
                    idx = sorted(random.Random(0).sample(range(n_lines), sample))
                want = set(idx)
                c = Counter()
                sources = Counter()
                with open(f, encoding="utf-8") as fh:
                    picked = [line for k, line in enumerate(fh) if k in want]
                for line in picked:
                    r = json.loads(line)
                    msgs, task = r["messages"], r.get("task", "friendly")
                    full_ids, full_mask = tok.encode_chat(msgs, task=task, context=r.get("context"),
                                                          system=SYSTEM_PROMPT)
                    ids, mask = fit_chat(tok, msgs, task, r.get("context"), seq)
                    sup, full_sup = sum(mask[1:]), sum(full_mask[1:])
                    c["target_tokens"] += sup
                    c["zero_target"] += sup == 0
                    c["over_window"] += len(full_ids) > seq + 1
                    c["reply_partly_cut"] += 0 < sup < full_sup
                    g = record_group(task, r.get("source", ""))
                    scale = n_lines / len(picked)
                    grp_tok[g] += sup * scale
                    grp_rec[g] += scale
                    sources[r.get("source", "?")] += 1
                n = len(picked)
                info.update({"measured": n, "target_tokens_measured": c["target_tokens"],
                             "est_target_tokens_total": int(c["target_tokens"] * n_lines / max(1, n)),
                             "mean_target_tokens": round(c["target_tokens"] / max(1, n), 1),
                             "zero_target_rate": round(c["zero_target"] / max(1, n), 4),
                             "over_window_rate": round(c["over_window"] / max(1, n), 4),
                             "reply_partly_cut_rate": round(c["reply_partly_cut"] / max(1, n), 4),
                             "top_sources": dict(sources.most_common(8))})
            elif f.stem.startswith("neg_"):
                with open(f, encoding="utf-8") as fh:
                    info["filter_reasons"] = dict(Counter(json.loads(l).get("filter_reason") for l in fh))
            rep["files"][key] = info
            print(f"  {key:28s} {json.dumps({k: v for k, v in info.items() if k not in ('sha256', 'top_sources')})}",
                  flush=True)
    tot = sum(v for k, v in grp_tok.items()) or 1
    rep["groups"] = {g: {"records_all_splits": int(grp_rec[g]), "target_tokens_all_splits": int(grp_tok[g]),
                         "natural_token_share": round(grp_tok[g] / tot, 4), "sampler_target": SFT_GROUP_TARGETS.get(g)}
                     for g in sorted(grp_tok)}
    st = PROCESSED_DIR / "stats.json"
    if st.exists():
        s = json.loads(st.read_text(encoding="utf-8"))
        rep["prepare_dropped"] = s.get("dropped")
        rep["prepare_records"] = s.get("records")
    rep["fingerprint"] = hashlib.sha256(json.dumps({k: v["sha256"] for k, v in sorted(rep["files"].items())},
                                                   sort_keys=True).encode()).hexdigest()[:16]
    rep["seconds"] = round(time.time() - t0)
    OUT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({"groups": rep["groups"], "fingerprint": rep["fingerprint"],
                      "prepare_dropped": rep.get("prepare_dropped")}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
