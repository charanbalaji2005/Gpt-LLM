"""Download the extra datasets requested on 2026-12-04 (resumable; skips folders that have a .done marker).

Chat/reasoning/semantic sets go to datasets/raw/<category>/hf__<name>/ (read by `dataset prepare`).
Preference sets (HH-RLHF, HelpSteer2) go to datasets/preference/ — NOT raw/ — because prepare would otherwise
treat chosen+rejected pairs as plain friendly SFT data. ConceptNet is streamed and filtered to English-English edges.
"""
import csv, gzip, io, json, sys, urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1] / "datasets"
PQ = "refs/convert/parquet"
HF = [  # (dest, repo, revision, allow_patterns)
    ("raw/friendly/hf__blended_skill_talk", "ParlAI/blended_skill_talk", PQ, ["default/*"]),
    ("raw/friendly/hf__multiwoz_v22", "pfb30/multi_woz_v22", PQ, ["v2.2/*"]),
    ("raw/math/hf__hendrycks_math", "EleutherAI/hendrycks_math", None, ["*/*.parquet"]),
    ("raw/reasoning/hf__clutrr", "CLUTRR/v1", PQ, ["gen_train234_test2to10/*"]),
    ("raw/reasoning/hf__prontoqa", "renma/ProntoQA", None, ["*.json", "README.md"]),
    ("raw/semantic/hf__paws", "google-research-datasets/paws", None, ["labeled_final/*", "labeled_swap/*"]),
    ("raw/code/hf__codesearchnet_python", "code-search-net/code_search_net", PQ, ["python/*"]),
    ("preference/hf__hh_rlhf", "Anthropic/hh-rlhf", None, ["helpful-*/*", "harmless-base/*", "README.md"]),
    ("preference/hf__helpsteer2", "nvidia/HelpSteer2", None, ["*.jsonl.gz", "*/*.jsonl.gz", "README.md"]),
]
CONCEPTNET = "https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz"


def hf(dest, repo, rev, pats):
    d = ROOT / dest
    if (d / ".done").exists():
        print("skip", dest); return
    print("download", repo, "->", dest, flush=True)
    snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=pats, local_dir=d)
    (d / ".done").write_text(f"{repo} {rev or 'main'} {pats}\n")


def conceptnet():
    d = ROOT / "raw/concepts/hf__conceptnet_en"
    if (d / ".done").exists():
        print("skip conceptnet"); return
    d.mkdir(parents=True, exist_ok=True)
    print("stream", CONCEPTNET, flush=True)
    n = 0
    with urllib.request.urlopen(CONCEPTNET) as r, gzip.open(r, "rt", encoding="utf-8") as gz, \
            open(d / "conceptnet_en.jsonl", "w", encoding="utf-8") as out:
        for line in gz:
            uri, rel, a, b, meta = line.rstrip("\n").split("\t")
            if not (a.startswith("/c/en/") and b.startswith("/c/en/")):
                continue
            w = json.loads(meta).get("weight", 1.0)
            out.write(json.dumps({"rel": rel[3:], "head": a.split("/")[3].replace("_", " "),
                                  "tail": b.split("/")[3].replace("_", " "), "weight": w}) + "\n")
            n += 1
    (d / ".done").write_text(f"{CONCEPTNET} english edges={n}\n")
    print("conceptnet english edges:", n)


if __name__ == "__main__":
    for job in HF:
        try:
            hf(*job)
        except Exception as e:
            print("FAILED", job[1], type(e).__name__, e, file=sys.stderr)
    try:
        conceptnet()
    except Exception as e:
        print("FAILED conceptnet", type(e).__name__, e, file=sys.stderr)
    print("ALL DONE")
