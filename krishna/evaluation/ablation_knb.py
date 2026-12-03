"""B0-B7 component ablation for the Krishna Neural Brain (KNB spec section 15).

  B0  standard Transformer                  brain, memory, reasoner off
  B1  + LSTM memory                         memory read from the conversation history
  B2  + RAG                                 retrieval is ENGINE-level (tools); reported by `research ablation`
  B3  + specialised modules                 ANCF experts, uniform fusion (no learned routing), no plan/workspace
  B4  + fixed module routing                every token routed to one fixed module (reasoner if present)
  B5  conventional mixture-of-experts       learned router, top-2, no cost penalty, no plan/workspace
  B6  global workspace, fixed fusion        plan + workspace on, uniform module fusion
  B7  ANCF (complete KNB)                   learned cost-aware routing + plan + workspace + memory + reasoner

IMPORTANT: by default these are INFERENCE-TIME ablations of ONE trained brain checkpoint - components are switched
off after training. That isolates each component's contribution in that model, but it is NOT the same as training
each baseline from scratch with equal compute. Pass separately trained checkpoints with `extra` for that
comparison; reports label which kind each row is.

KCIN extension (spec section 26, additive - B0-B7 above are unchanged):
  B8  response planning                     learned routing + memory + reasoner + response plan, NO workspace
                                            (B8 vs B7 isolates the workspace; B8 vs B4/B5 the planner)
  B9  + RL                                  complete brain on the separately trained RL checkpoint
                                            (<size>_rlvr, else <size>_dpo); skipped when none exists
  B10 adaptive fusion                       learned cost-aware SPARSE (top-2) routing + plan + workspace + memory
                                            + reasoner (adaptive compute; B5 is top-2 without cost/plan/workspace)
  B11 complete KCIN                         every component on the KCIN checkpoint (<size>_kcin, else
                                            <size>_kcin_mt); skipped when none exists
Rows with `checkpoint_stage` are evaluated on THAT checkpoint (same size prefix) and labelled
"separately trained checkpoint"; all other rows are inference-time ablations of the given checkpoint.
KCIN_SPEC_MAP maps the KCIN spec's B-labels onto these rows (B2/RAG remains engine-level).
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from krishna.config import ROOT

CONFIGS = {
    "B0": dict(desc="standard Transformer", brain=False, memory=False, reasoner=False),
    "B1": dict(desc="+ LSTM memory", brain=False, memory=True, reasoner=False),
    "B3": dict(desc="+ specialised modules (uniform fusion)", brain=True, memory=False, reasoner=False,
               route="uniform", plan=False, workspace=False),
    "B4": dict(desc="+ fixed module routing", brain=True, memory=True, reasoner=True, route="fixed",
               plan=False, workspace=False),
    "B5": dict(desc="conventional MoE (learned top-2, no cost)", brain=True, memory=False, reasoner=False,
               route="learned", topk=2, cost=0.0, plan=False, workspace=False),
    "B6": dict(desc="global workspace, fixed fusion", brain=True, memory=True, reasoner=True, route="uniform",
               plan=True, workspace=True),
    "B7": dict(desc="ANCF, complete KNB", brain=True, memory=True, reasoner=True, route="learned", plan=True,
               workspace=True),
}

# ---- KCIN additions (additive; existing rows above are unchanged)
CONFIGS.update({
    "B8": dict(desc="response planning (plan, no workspace)", brain=True, memory=True, reasoner=True,
               route="learned", plan=True, workspace=False),
    "B9": dict(desc="+ RL (RLVR / DPO checkpoint)", brain=True, memory=True, reasoner=True, route="learned",
               plan=True, workspace=True, checkpoint_stage=("rlvr", "dpo")),
    "B10": dict(desc="adaptive fusion (cost-aware sparse top-2 routing)", brain=True, memory=True, reasoner=True,
                route="learned", topk=2, plan=True, workspace=True),
    "B11": dict(desc="complete KCIN", brain=True, memory=True, reasoner=True, route="learned", plan=True,
                workspace=True, checkpoint_stage=("kcin", "kcin_mt")),
})

# KCIN spec B-label -> row evaluated here (spec names follow the KNB component order; B2 is engine-level RAG,
# measured by `friendlm research ablation` / kcin.independent retrieval-assisted mode)
KCIN_SPEC_MAP = {
    "B0": ("B0", "standard Transformer"), "B1": ("B1", "+ recurrent memory"),
    "B2": (None, "+ RAG (engine-level; see research ablation / kcin.independent)"),
    "B3": ("B3", "+ specialised modules"), "B4": ("B4", "+ fixed routing"), "B5": ("B5", "conventional MoE"),
    "B6": ("B6", "global workspace"), "B7": ("B7", "ANCF / complete KNB"), "B8": ("B8", "response planning"),
    "B9": ("B9", "RL"), "B10": ("B10", "adaptive fusion"), "B11": ("B11", "complete KCIN"),
}


def stage_checkpoint(checkpoint: Path, stages) -> Path | None:
    """<size>_<stage>/best.pt next to `checkpoint` (same size prefix), first stage that exists."""
    size = Path(checkpoint).parent.name.split("_")[0]
    for st in stages:
        p = Path(checkpoint).parent.parent / f"{size}_{st}" / "best.pt"
        if p.exists():
            return p
    return None


@contextmanager
def configured(model, cfg: dict):
    """Temporarily switch components; everything is restored afterwards."""
    saved = {"brain": model.brain, "reasoner": model.reasoner}
    b = model.brain
    if b is not None:
        saved.update(override=b.ancf.override, topk=b.ancf.topk, lam=b.ancf.lam, plan=b.use_plan,
                     ws=b.use_workspace)
    try:
        if not cfg.get("reasoner", True):
            model.reasoner = None
        if not cfg.get("brain", True):
            model.brain = None
        elif b is not None:
            route = cfg.get("route", "learned")
            if route == "uniform":
                b.ancf.override = "uniform"
            elif route == "fixed":
                b.ancf.override = ("fixed", b.ancf.names.index("reasoner"))
            else:
                b.ancf.override = None
            if "topk" in cfg:
                b.ancf.topk = cfg["topk"]
            if "cost" in cfg:
                b.ancf.lam = cfg["cost"]
            b.use_plan, b.use_workspace = cfg.get("plan", True), cfg.get("workspace", True)
        yield model
    finally:
        model.brain, model.reasoner = saved["brain"], saved["reasoner"]
        if b is not None:
            b.ancf.override, b.ancf.topk, b.ancf.lam = saved["override"], saved["topk"], saved["lam"]
            b.use_plan, b.use_workspace = saved["plan"], saved["ws"]


def run(checkpoint: Path, configs: list[str] | None = None, ranking_n: int = 150, samples: int = 2,
        device: str = "auto", extra: dict[str, Path] | None = None, log=print) -> dict:
    from krishna.evaluation.conversation_eval import ranking_accuracy, run_suite
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                       ("cpu" if device == "auto" else device))
    tok = KrishnaTokenizer.load()
    model, meta = FriendLM.load(checkpoint, dev)
    model.eval()
    rows = {}

    def measure(m, name, cfg, kind):
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        use_brain = cfg.get("brain", False) and m.brain is not None
        suite = run_suite(m, tok, samples=samples, brain=use_brain, memory=cfg.get("memory", False))
        rank = ranking_accuracy(m, tok, n=ranking_n, brain=use_brain)
        rows[name] = {"desc": cfg.get("desc", name), "kind": kind, "category_pass": suite["category_pass"],
                      "loop_rate": suite["loop_rate"], "code_leak_rate": suite["code_leak_rate"],
                      "artifact_rate": suite["artifact_rate"], "ranking_acc": rank.get("acc@1"),
                      "ranking_mrr": rank.get("mrr"), "seconds": round(time.perf_counter() - t0, 1),
                      "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev.type == "cuda" else 0}
        log(f"  {name}: rank@1 {rows[name]['ranking_acc']}  {suite['category_pass']}")

    for name in configs or list(CONFIGS):
        cfg = CONFIGS[name]
        if cfg.get("checkpoint_stage"):                    # KCIN rows that need their own trained checkpoint
            alt = stage_checkpoint(checkpoint, cfg["checkpoint_stage"])
            if alt is None:
                rows[name] = {"desc": cfg["desc"], "skipped": "no separately trained checkpoint ("
                              + " / ".join(cfg["checkpoint_stage"]) + ")"}
                continue
            log(f"· {name} {cfg['desc']} ({alt})")
            m2, _ = FriendLM.load(alt, dev)
            with configured(m2.eval(), cfg) as m:
                measure(m, name, cfg, f"separately trained checkpoint {alt.parent.name}")
            del m2
            continue
        if cfg.get("brain") and model.brain is None:
            rows[name] = {"desc": cfg["desc"], "skipped": "checkpoint has no brain modules"}
            continue
        log(f"· {name} {cfg['desc']}")
        with configured(model, cfg) as m:
            measure(m, name, cfg, "inference-time ablation of one checkpoint")
    for name, path in (extra or {}).items():
        log(f"· {name} (separately trained) {path}")
        m2, _ = FriendLM.load(path, dev)
        measure(m2.eval(), name, {"desc": str(path), "brain": m2.brain is not None, "memory": True},
                "separately trained checkpoint")
        del m2
    out = {"checkpoint": str(checkpoint), "checkpoint_meta": {k: v for k, v in meta.items() if k != "val"},
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows,
           "note": "inference-time ablations isolate components of ONE trained model; they are not equal-compute "
                   "retrainings. B2 (RAG) is engine-level: see `friendlm research ablation`."}
    d = ROOT / "experiments" / "ablation_knb"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"knb_{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    out["_path"] = str(f)
    return out
