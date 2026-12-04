"""CLI for the unified RL stage (registered into `friendlm train` by krishna/cli.py).

  friendlm train rl                    GRPO/PPO/REINFORCE on verifiable tasks + curriculum + process supervision
                                       + language anchor (+ multilingual alignment) with PCGrad/CAGrad
  friendlm train multilingual-pairs    build datasets/multilingual/parallel.jsonl (Devanagari <-> romanised Hindi)
  friendlm evaluate rl                 held-out verified accuracy / step correctness of sft vs rl checkpoints
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer


def register(train_app: typer.Typer, eval_app: typer.Typer, log) -> None:

    @train_app.command("rl")
    def train_rl_cmd(size: str = "knb-tiny", steps: int = 200,
                     algo: str = typer.Option("grpo", help="grpo | ppo | reinforce"),
                     group: int = 4, prompts: int = 4, lr: float = 2e-6, kl_coef: float = 0.05,
                     temperature: float = 0.9, max_new_tokens: int = 96, seq: int = 320,
                     domains: Optional[str] = typer.Option(None, help="comma list; default: all selfplay domains"),
                     difficulty: int = typer.Option(1, help="start level (curriculum) or fixed level"),
                     curriculum: bool = typer.Option(True, help="adaptive difficulty + learning-progress sampling"),
                     max_level: int = 5,
                     process_weight: float = typer.Option(0.3, help="step-level verified reward weight (0 = off)"),
                     warmup_steps: int = typer.Option(100, help="supervised step-format warm-up before RL"),
                     anchor_weight: float = typer.Option(0.5, help="language anchor on real SFT chats (0 = off)"),
                     align_weight: float = typer.Option(0.0, help="multilingual alignment (needs parallel pairs)"),
                     grad_combine: str = typer.Option("pcgrad", help="sum | pcgrad | cagrad"),
                     eval_n: int = 96, max_regress: float = 0.03, init: Optional[Path] = None,
                     out_name: str = "rl", device: str = "auto", seed: int = 0):
        """Unified RL stage (run AFTER a validated SFT). Saves checkpoints/<size>_<out_name>/best.pt only if
        held-out verified accuracy does not fall, SFT loss regresses <= max_regress and no reward-hacking signal
        fires; otherwise rejected.pt. The init checkpoint is never written."""
        from krishna.kcin.rl import train_kcin_rl
        res = train_kcin_rl(size=size, steps=steps, algo=algo, group=group, prompts_per_step=prompts, lr=lr,
                            kl_coef=kl_coef, temperature=temperature, max_new_tokens=max_new_tokens, seq=seq,
                            difficulty=difficulty, domains=domains.split(",") if domains else None, eval_n=eval_n,
                            max_regress=max_regress, init=init, out_name=out_name, device=device, seed=seed,
                            log=log, curriculum=curriculum, max_level=max_level, process_weight=process_weight,
                            anchor_weight=anchor_weight, align_weight=align_weight, grad_combine=grad_combine,
                            warmup_steps=warmup_steps)
        log(json.dumps({k: res[k] for k in ("status", "heldout_before", "heldout_after", "worst_relative_regression",
                                            "reward_hacking_signals", "gradient_conflict", "saved") if k in res},
                       indent=1, default=str))

    @train_app.command("multilingual-pairs")
    def ml_pairs_cmd(limit: int = 20000, seed: int = 0):
        """Build script-parallel pairs (Devanagari Hindi <-> deterministic romanisation) from datasets/raw.
        This aligns SCRIPTS only; Hindi<->English meaning needs a translation corpus (not on disk)."""
        from krishna.training.multilingual import PARALLEL, build_script_pairs
        n = build_script_pairs(limit=limit, seed=seed)
        log(f"{n} pairs -> {PARALLEL}")

    @eval_app.command("rl")
    def eval_rl_cmd(size: str = "knb-tiny", n: int = 96, difficulty: int = 1, process: bool = True,
                    checkpoint: Optional[Path] = None, device: str = "auto", max_new_tokens: int = 96):
        """Held-out verified accuracy (greedy, unseen seeds) and step correctness for sft / rl checkpoints."""
        from krishna import config as C
        from krishna.kcin.rl import heldout_accuracy
        from krishna.model.friendlm import FriendLM
        from krishna.tokenizer.bpe import KrishnaTokenizer
        from krishna.training.trainer import pick_device
        dev, tok = pick_device(device), KrishnaTokenizer.load()
        cks = [Path(checkpoint)] if checkpoint else [p for st in ("sft", "rl", "kcin_rl", "rlvr")
                                                      if (p := C.CKPT_DIR / f"{size}_{st}" / "best.pt").exists()]
        for ck in cks:
            m, _ = FriendLM.load(ck, dev)
            r = heldout_accuracy(m, tok, n, difficulty, None, 10_000, max_new_tokens, "reasoning", process)
            log(f"{ck.parent.name}: {json.dumps(r)}")
            del m
