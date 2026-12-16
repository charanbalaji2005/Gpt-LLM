"""friendlm - command line interface for FriendLM and the Krishna Engine.

Typical first run (offline, minutes on CPU):
    friendlm doctor
    friendlm dataset demo && friendlm dataset prepare
    friendlm tokenizer train --vocab 4096
    friendlm train overfit
    friendlm train pretrain --size nano --steps 300
    friendlm train sft --size nano --steps 300
    friendlm chat
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from krishna import config as C

app = typer.Typer(help="FriendLM · Krishna Engine — a from-scratch hybrid language model", no_args_is_help=True,
                  pretty_exceptions_show_locals=False)
dataset_app, tok_app, model_app, train_app = (typer.Typer(no_args_is_help=True) for _ in range(4))
rag_app, web_app, math_app, dsa_app = (typer.Typer(no_args_is_help=True) for _ in range(4))
mem_app, eval_app, research_app = (typer.Typer(no_args_is_help=True) for _ in range(3))
for name, sub, help_ in [("dataset", dataset_app, "Kaggle discovery, download, cleaning"),
                         ("tokenizer", tok_app, "Train / test the custom BPE tokenizer"),
                         ("model", model_app, "Model sizes, parameter counts, memory"),
                         ("train", train_app, "Training stages"), ("rag", rag_app, "Local knowledge index"),
                         ("web", web_app, "DuckDuckGo search tool"), ("math", math_app, "SymPy math engine"),
                         ("dsa", dsa_app, "Run & verify code in the sandbox"),
                         ("memory", mem_app, "Episodic memory"), ("evaluate", eval_app, "Measured evaluation"),
                         ("research", research_app, "Ablations, calibration, reports")]:
    app.add_typer(sub, name=name, help=help_)

def _utf8_stdio() -> None:
    """Windows consoles default to cp1252/cp850: printing Hindi/Telugu/emoji (or a U+FFFD from a split
    multi-byte token) raised UnicodeEncodeError and killed `friendlm chat`. Force UTF-8, never crash."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


_utf8_stdio()
console = Console()
log = console.print


def _tok():
    from krishna.tokenizer.bpe import KrishnaTokenizer
    return KrishnaTokenizer.load()


def _device(pref: str):
    from krishna.training.trainer import pick_device
    return pick_device(pref)


from krishna.cli_rl import register as _register_rl  # noqa: E402
_register_rl(train_app, eval_app, log)                    # friendlm train rl / multilingual-pairs, evaluate rl


# ====================================================================== doctor
@app.command()
def doctor():
    """Check Python, PyTorch, CUDA, GPU memory, disk, optional tools and project state."""
    import shutil
    import torch
    t = Table(title="FriendLM doctor", show_header=False)
    t.add_row("Python", platform.python_version())
    t.add_row("PyTorch", torch.__version__)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        t.add_row("GPU", f"{p.name} · {p.total_memory / 1e9:.1f} GB · CC {p.major}.{p.minor}")
        t.add_row("bf16", str(torch.cuda.is_bf16_supported()))
    else:
        t.add_row("GPU", "[yellow]CUDA not available → CPU mode (install the CUDA build of PyTorch)[/yellow]")
    t.add_row("Disk free", f"{shutil.disk_usage(C.ROOT).free / 1e9:.1f} GB at {C.ROOT}")
    for mod in ("tokenizers", "kaggle", "ddgs", "sympy", "faiss", "pypdf", "bs4", "safetensors"):
        try:
            __import__(mod)
            t.add_row(mod, "[green]ok[/green]")
        except Exception:
            t.add_row(mod, "[yellow]missing (optional)[/yellow]" if mod in ("faiss",) else "[red]missing[/red]")
    kaggle_cfg = Path.home() / ".kaggle" / "kaggle.json"
    import os
    t.add_row("Kaggle creds", "[green]found[/green]" if kaggle_cfg.exists() or os.environ.get("KAGGLE_KEY")
              else "[yellow]not found (~/.kaggle/kaggle.json)[/yellow]")
    for tool in ("gcc", "g++", "javac", "docker"):
        t.add_row(tool, "[green]ok[/green]" if shutil.which(tool) else "[dim]not found[/dim]")
    t.add_row("Tokenizer", "[green]trained[/green]" if C.TOKENIZER_PATH.exists() else "not trained")
    from krishna.engine import find_checkpoint
    t.add_row("Checkpoint", str(find_checkpoint() or "none"))
    console.print(t)


# ====================================================================== datasets
@dataset_app.command("discover")
def ds_discover(category: list[str] = typer.Option(None, "--category", "-c", help="e.g. math, friendly"),
                per_query: int = 3):
    """Search Kaggle for every dataset family in the plan; save REAL ids to the manifest."""
    from krishna.data.kaggle_engine import discover
    found = discover(category, per_query, log)
    t = Table(title=f"{len(found)} Kaggle datasets discovered")
    for col in ("category", "ref", "size MB", "license", "votes"):
        t.add_column(col)
    for e in found:
        t.add_row(e.category, e.ref, f"{e.size_bytes / 1e6:.1f}", e.license[:25], str(e.votes))
    console.print(t)
    log("Review licenses, then: friendlm dataset approve <ref> ...  or  --top 1 --max-mb 500")


@dataset_app.command("list")
def ds_list(status: Optional[str] = None):
    """Show the manifest (discovered / approved / downloaded / failed)."""
    from krishna.data.kaggle_engine import load_manifest
    t = Table(title="Dataset manifest")
    for col in ("status", "category", "ref", "MB", "license", "sha256"):
        t.add_column(col)
    for e in sorted(load_manifest().values(), key=lambda e: (e.status, e.category)):
        if status and e.status != status:
            continue
        t.add_row(e.status, e.category, e.ref, f"{e.size_bytes / 1e6:.0f}", e.license[:22], e.sha256[:10])
    console.print(t)


@dataset_app.command("approve")
def ds_approve(refs: list[str] = typer.Argument(None), top: int = typer.Option(0, help="auto-approve top-N per query"),
               max_mb: float = typer.Option(1024, help="size cap for auto-approve")):
    """Approve datasets for download (explicitly, or top-N per search query under a size cap)."""
    from krishna.data.kaggle_engine import approve
    a = approve(refs, top, max_mb)
    log(f"[green]approved {len(a)}[/green]: {', '.join(a) or '-'}")


@dataset_app.command("download")
def ds_download(budget_gb: float = typer.Option(40.0, help="total storage budget for raw data")):
    """Download all approved datasets via the Kaggle API (resumable, checksummed)."""
    from krishna.data.kaggle_engine import download_approved
    C.ensure_dirs()
    download_approved(budget_gb, log)


@dataset_app.command("demo")
def ds_demo():
    """Write a tiny offline demo corpus (to test the pipeline without Kaggle)."""
    from krishna.data.demo import write_demo
    C.ensure_dirs()
    write_demo()
    log(f"[green]demo raw data written to {C.RAW_DIR}[/green]")


@dataset_app.command("prepare")
def ds_prepare(max_per_file: Optional[int] = typer.Option(None, help="cap records per file (quick experiments)"),
               only: list[str] = typer.Option(None, "--only", help="process only these dataset refs (owner/name)"),
               append: bool = typer.Option(False, help="append to existing processed files instead of rewriting")):
    """Clean, deduplicate, PII-scrub, split and contamination-filter everything in datasets/raw."""
    from krishna.data.prepare import prepare
    from krishna.tracking import log_activity
    t0 = time.time()
    stats = prepare(max_per_file, log, only or None, append)
    log_activity("dataset", 1)
    _show_stats(stats)
    log(f"done in {time.time() - t0:.1f}s")


@dataset_app.command("stats")
def ds_stats():
    """Show statistics of the processed data."""
    p = C.PROCESSED_DIR / "stats.json"
    if not p.exists():
        raise typer.Exit(log("[red]run `friendlm dataset prepare` first[/red]"))
    _show_stats(json.loads(p.read_text()))


def _show_stats(stats):
    t = Table(title="Processed data")
    t.add_column("split/file"); t.add_column("records", justify="right")
    for k, v in sorted(stats["records"].items()):
        t.add_row(k, f"{v:,}")
    console.print(t)
    log(f"dropped: {stats['dropped']}   languages: {stats['lang']}   est. tokens: {stats.get('est_tokens')}")


# ====================================================================== tokenizer
@tok_app.command("train")
def tok_train(vocab: int = typer.Option(8192, help="4096 / 8192 / 16384 / 32768")):
    """Train the byte-level BPE tokenizer from scratch on the processed corpus."""
    from krishna.data.prepare import tokenizer_corpus
    from krishna.tokenizer.bpe import KrishnaTokenizer
    tok = KrishnaTokenizer.train(tokenizer_corpus(), vocab)
    log(f"[green]tokenizer saved[/green] → {C.TOKENIZER_PATH} (vocab {tok.vocab_size})")
    tok_test()


@tok_app.command("test")
def tok_test(text: Optional[str] = None):
    """Round-trip test and fertility (tokens/word) for English, Hindi, Telugu, code, math."""
    tok = _tok()
    samples = {"english": "Hey bro, how was your day? Did the CUDA kernel finally work?",
               "hindi": "नमस्ते दोस्त, आज तुम्हारा दिन कैसा रहा?", "telugu": "హాయ్ స్నేహితుడా, ఈ రోజు ఎలా ఉంది?",
               "code": "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)",
               "math": "∫ x^2 dx = x^3/3 + C,  d/dx sin(x) = cos(x)", "emoji": "That's awesome 🎉🔥"}
    if text:
        samples = {"input": text}
    t = Table(title="Tokenizer test")
    for c in ("kind", "tokens", "tokens/word", "round-trip"):
        t.add_column(c)
    for k, s in samples.items():
        ids = tok.encode(s)
        t.add_row(k, str(len(ids)), f"{tok.fertility(s):.2f}", "[green]ok[/green]" if tok.decode(ids) == s else "[red]diff[/red]")
    console.print(t)
    log("[dim]High tokens/word for Hindi/Telugu → add more Indic data or raise --vocab.[/dim]")


# ====================================================================== model
@model_app.command("info")
def model_info(batch: int = 16, seq: int = 256, detailed: Optional[str] = typer.Option(
        None, help="preset name: exact per-component params, active params, FLOPs/token, KV-cache size"),
        set_: Optional[list[str]] = typer.Option(None, "--set", help="override fields for --detailed")):
    """Exact parameter count and estimated training VRAM for every preset."""
    if detailed:
        from krishna.model.analysis import report
        vocab = _tok().vocab_size if C.TOKENIZER_PATH.exists() else C.PRESETS[detailed].vocab_size
        cfg = C.ModelConfig(**{**C.PRESETS[detailed].to_dict(), "vocab_size": vocab, **_parse_sets(set_)})
        r = report(cfg, seq)
        t = Table(title=f"{detailed}: {r['attention']} · {r['complexity']} · ctx {seq}")
        t.add_column("component")
        t.add_column("params")
        for k, v in r["groups"].items():
            if v:
                t.add_row(k, f"{v / 1e6:.3f} M")
        t.add_row("[bold]total[/bold]", f"[bold]{r['total_params'] / 1e6:.3f} M[/bold]")
        t.add_row("active per token", f"{r['active_params'] / 1e6:.3f} M")
        t.add_row("forward FLOPs / token", f"{r['flops_per_token_fwd'] / 1e6:.1f} M")
        t.add_row("KV cache / token", f"{r['kv_cache_bytes_per_token']} B ({r['kv_cache_mb_at_ctx']} MB at ctx {seq})")
        console.print(t)
        return
    import torch
    from krishna.model.friendlm import FriendLM
    from krishna.model.transformer import estimate_train_memory_gb
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else None
    vocab = _tok().vocab_size if C.TOKENIZER_PATH.exists() else None
    t = Table(title=f"FriendLM presets (batch {batch} × seq {seq})")
    for c in ("size", "layers", "d_model", "heads/kv", "vocab", "params", "train VRAM est.", "fits?"):
        t.add_column(c)
    for name, cfg in C.PRESETS.items():
        cfg = C.ModelConfig(**{**cfg.to_dict(), **({"vocab_size": vocab} if vocab else {})})
        with torch.device("meta"):
            n = FriendLM(cfg).num_params()
        gb = estimate_train_memory_gb(n, cfg, batch, seq)
        fits = "-" if vram is None else ("[green]yes[/green]" if gb < vram * 0.85 else "[red]reduce batch / use grad-ckpt[/red]")
        t.add_row(name, str(cfg.n_layers), str(cfg.d_model), f"{cfg.n_heads}/{cfg.n_kv_heads}", str(cfg.vocab_size),
                  f"{n / 1e6:.2f} M", f"{gb:.2f} GB", fits)
    console.print(t)


# ====================================================================== training
def _parse_sets(sets: list[str] | None) -> dict:
    """--set key=value (repeatable): typed override of any ModelConfig field, e.g. --set attn_type=mla."""
    import dataclasses
    fields = {f.name: f for f in dataclasses.fields(C.ModelConfig)}
    out = {}
    for item in sets or []:
        if "=" not in item:
            raise typer.BadParameter(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        if k not in fields:
            raise typer.BadParameter(f"unknown model field {k!r}; valid: {', '.join(sorted(fields))}")
        typ = type(getattr(C.ModelConfig(), k))
        out[k] = (v.lower() in ("1", "true", "yes")) if typ is bool else typ(v)
    return out


def _cfg(size: str, overrides: dict | None = None):
    cfg = C.PRESETS[size]
    return C.ModelConfig(**{**cfg.to_dict(), "vocab_size": _tok().vocab_size, **(overrides or {})})


@train_app.command("overfit")
def train_overfit(steps: int = 150, device: str = "auto"):
    """Sanity check required before real training: the model must memorise one tiny batch."""
    import torch
    from krishna.model.friendlm import FriendLM
    from krishna.training.data import ChatDataset, collate
    tok, dev = _tok(), _device(device)
    torch.manual_seed(0)
    model = FriendLM(_cfg("nano")).to(dev)
    ds = ChatDataset(tok, "train", 128)
    b = collate([ds[i] for i in range(min(4, len(ds)))])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for s in range(steps):
        out = model(b["input_ids"].to(dev), targets=b["targets"].to(dev), loss_mask=b["loss_mask"].to(dev),
                    task_ids=b["task_ids"].to(dev) if b["task_ids"] is not None else None)
        opt.zero_grad(); out["loss"].backward(); opt.step()
        first = first or out["loss"].item()
        if s % 25 == 0 or s == steps - 1:
            log(f"step {s:4d}  loss {out['loss'].item():.4f}")
    final = out["loss"].item()
    ok = final < 0.3 * first
    log(f"[{'green' if ok else 'red'}]overfit test {'PASSED' if ok else 'FAILED'}[/] loss {first:.3f} → {final:.3f}")
    raise typer.Exit(0 if ok else 1)


def _train_cfg(steps, batch, accum, lr, seq, grad_ckpt, warmup=None, **extra):
    return C.TrainConfig(max_steps=steps, batch_size=batch, grad_accum=accum, lr=lr, min_lr=lr / 10, seq_len=seq,
                         warmup_steps=warmup if warmup is not None else max(10, steps // 20),
                         eval_every=max(25, steps // 10), save_every=max(50, steps // 5),
                         grad_checkpointing=grad_ckpt, extra=extra)


@train_app.command("pretrain")
def train_pretrain(size: str = "nano", steps: int = 2000, batch: int = 16, accum: int = 2, lr: float = 6e-4,
                   seq: int = 256, device: str = "auto", grad_ckpt: bool = False, resume: bool = False,
                   set_: Optional[list[str]] = typer.Option(None, "--set", help="architecture override key=value, "
                                                            "e.g. --set mtp_depth=4 --set attn_type=mla"),
                   out: Optional[str] = typer.Option(None, help="checkpoint dir name (default <size>_pretrain)"),
                   optimizer: str = typer.Option("adamw", help="adamw | lion | adafactor | sgd"),
                   layer_decay: float = typer.Option(1.0, help="layer-wise LR decay (1 = off)"),
                   ema: float = typer.Option(0.0, help="EMA decay of weights, e.g. 0.999 (0 = off)")):
    """Stage 1: causal language modelling on general text, from random weights."""
    from krishna.training.data import PretrainDataset, build_pretrain_bin, pretrain_bin_is_stale
    from krishna.training.trainer import Trainer, set_seed
    from krishna.model.friendlm import FriendLM
    tok, dev = _tok(), _device(device)
    for split in ("train", "val"):
        stale, why = pretrain_bin_is_stale(split)
        if stale:          # the bin is a cache of processed JSONL + tokenizer: rebuild when either changed
            log(f"[yellow]{split}/pretrain.bin is stale ({'; '.join(why)}); rebuilding[/yellow]")
            build_pretrain_bin(tok, split, log)
    opt_extra = {k: v for k, v in (("optimizer", optimizer), ("layer_decay", layer_decay), ("ema", ema))
                 if (k, v) not in (("optimizer", "adamw"), ("layer_decay", 1.0), ("ema", 0.0))}
    tc = _train_cfg(steps, batch, accum, lr, seq, grad_ckpt, **opt_extra)
    set_seed(tc.seed)
    overrides = _parse_sets(set_)
    model = FriendLM(_cfg(size, overrides)).to(dev)
    log(Panel(f"FriendLM {size} · {model.num_params() / 1e6:.2f} M params · random init · device {dev}"
              + (f"\noverrides {overrides}" if overrides else ""), title="Stage 1 · pretraining"))
    tr = Trainer(model, tc, "pretrain", dev, out_dir=C.CKPT_DIR / out if out else None)
    if resume and (tr.out_dir / "last.pt").exists():
        tr.resume(tr.out_dir / "last.pt")
        log(f"resumed at step {tr.step}")
    tr.fit(PretrainDataset("train", seq), PretrainDataset("val", seq, 10_000), log=log)


@train_app.command("sft")
def train_sft(size: str = "nano", steps: int = 2000, batch: int = 16, accum: int = 2, lr: float = 3e-4,
              seq: int = 384, alpha: float = 0.5, device: str = "auto", init: Optional[Path] = None,
              grad_ckpt: bool = False, resume: bool = False, no_task_tokens: bool = False,
              mix: str = typer.Option("groups", help="groups = assistant-target-token shares per capability "
                                                     "group (conversation 25, reasoning 20, information 15, "
                                                     "math 15, code 15, emotional 10); tokens = per-task "
                                                     "25/25/20/15/15; alpha = old n^alpha record sampling"),
              group_weights: str = typer.Option("", help="override group shares, e.g. "
                                                         "'conversation=0.3,code=0.1' (renormalised)"),
              group_cap: float = typer.Option(0.0, help="optional cap on any group's DRAW share (0 = off)"),
              max_epochs: float = typer.Option(4.0, help="warn if a task would be repeated more than this"),
              optimizer: str = typer.Option("adamw", help="adamw | lion | adafactor | sgd"),
              layer_decay: float = typer.Option(1.0, help="layer-wise LR decay (1 = off)"),
              ema: float = typer.Option(0.0, help="EMA decay of weights (0 = off)")):
    """Stage 2-3: multitask conversation / info / math / code training with assistant-only loss."""
    from krishna.training.data import ChatDataset
    from krishna.training.trainer import Trainer, load_or_init, set_seed
    tok, dev = _tok(), _device(device)
    init = init or C.CKPT_DIR / f"{size}_pretrain" / "best.pt"
    opt_extra = {k: v for k, v in (("optimizer", optimizer), ("layer_decay", layer_decay), ("ema", ema))
                 if (k, v) not in (("optimizer", "adamw"), ("layer_decay", 1.0), ("ema", 0.0))}
    tc = _train_cfg(steps, batch, accum, lr, seq, grad_ckpt, **opt_extra)
    set_seed(tc.seed)
    model = load_or_init(_cfg(size), init, dev)
    log(f"init from {'[green]' + str(init) + '[/green]' if init.exists() else '[yellow]random (no pretrain ckpt)[/yellow]'}")
    train_ds = ChatDataset(tok, "train", seq, use_task_tokens=not no_task_tokens)
    try:
        val_ds = ChatDataset(tok, "val", seq, use_task_tokens=not no_task_tokens)
    except ValueError:
        val_ds = None
    if train_ds.skipped:
        log(f"skipped records: {dict(train_ds.skipped)}")
    draws = steps * batch * accum
    if mix == "groups":
        from krishna.training.data import parse_group_weights
        weights = train_ds.group_balanced_weights(parse_group_weights(group_weights), cap=group_cap or None)
        rep = train_ds.group_mix_report(weights, draws)
        for r in rep.values():
            r.setdefault("short_frac", 0.0)
    else:
        weights = train_ds.token_balanced_weights() if mix == "tokens" else train_ds.sample_weights(alpha)
        rep = train_ds.mix_report(weights, draws)
    t = Table(title=f"SFT mix ({mix}) for {draws:,} samples")
    for c in ("task", "records", "short", "draw share", "token share", "sup tok/sample", "epochs"):
        t.add_column(c)
    for task, r in sorted(rep.items()):
        ep = r["expected_epochs"]
        t.add_row(task, f"{r['records']:,}", f"{r['short_frac']:.0%}", f"{r['draw_share']:.1%}",
                  f"{r['token_share']:.1%}", f"{r['mean_sup_tokens']:.0f}",
                  f"[red]{ep}[/red]" if ep > max_epochs else str(ep))
    log(t)
    over = [k for k, r in rep.items() if r["expected_epochs"] > max_epochs]
    if over:
        log(f"[yellow]{', '.join(over)} would be repeated more than {max_epochs} times: expect memorisation. "
            f"Add data for these tasks or reduce --steps.[/yellow]")
    tc.extra["mix"] = {"mode": mix, "report": rep}
    tr = Trainer(model, tc, "sft", dev)
    if resume and (tr.out_dir / "last.pt").exists():
        tr.resume(tr.out_dir / "last.pt")
    tr.fit(train_ds, val_ds, weights, log=log)
    log(f"samples replaced because they had no supervised tokens: {train_ds.replaced}")


@train_app.command("memory")
def train_memory_cmd(size: str = "nano", steps: int = 500, lr: float = 1e-3, seq: int = 384, tbptt: int = 4,
                     device: str = "auto", init: Optional[Path] = None,
                     replay_ratio: float = typer.Option(0.0, help="fraction of steps on single-turn SFT replay "
                                                                 "(only useful when the backbone is trained)"),
                     backbone_lr_mult: float = typer.Option(0.0, help="0 = frozen language backbone (default); "
                                                                     ">0 = backbone LR = lr x this")):
    """Stage 4: joint Transformer + LSTM memory training on multi-turn conversations (TBPTT)."""
    from krishna.training.data import iter_conversations
    from krishna.training.trainer import load_or_init, train_memory
    tok, dev = _tok(), _device(device)
    init = init or C.CKPT_DIR / f"{size}_sft" / "best.pt"
    model = load_or_init(_cfg(size), init, dev)
    tc = _train_cfg(steps, 1, 1, lr, seq, False, tbptt=tbptt, replay_ratio=replay_ratio,
                    backbone_lr_mult=backbone_lr_mult)
    replay = iter_conversations("train", min_assistant_turns=1, limit=50000) if replay_ratio > 0 else None
    val = list(iter_conversations("val", limit=200))
    train_memory(model, tok, iter_conversations("train"), tc, dev, C.CKPT_DIR / f"{size}_memory", log,
                 replay=replay, val_conversations=val)


@train_app.command("retriever")
def train_retriever(steps: int = 1000, batch: int = 64, device: str = "auto", ict_pairs: int = 20000):
    """Stage 5: dense retrieval encoder from scratch (InfoNCE + BM25 hard negatives)."""
    import random
    from krishna.data.prepare import iter_processed
    from krishna.rag.encoder import inverse_cloze_pairs, train_encoder
    tok, dev = _tok(), _device(device)
    pairs, passages = [], []
    for r in iter_processed("train"):
        if r.get("context"):
            pairs.append((r["messages"][0]["content"], r["context"]))
        elif r.get("type") == "text" and len(passages) < 200_000:
            passages.append(r["text"])
    pairs += inverse_cloze_pairs(passages, ict_pairs, random.Random(0)) if passages else []
    log(f"{len(pairs):,} training pairs (QA + inverse cloze)")
    train_encoder(tok, pairs, dev, steps, min(batch, len(pairs)), log=log)
    log("[green]retriever saved[/green]; rebuild the index with `friendlm rag index` to add dense vectors")


@train_app.command("router")
def train_router_cmd(epochs: int = 5, per_task: int = 20000):
    """Stage 8: train the intent router from scratch on task-labelled user turns."""
    from krishna.data.prepare import iter_processed
    from krishna.router.router import train_router
    ex, counts = [], {}
    for r in iter_processed("train", "chat_"):
        t = r.get("task", "friendly")
        if counts.get(t, 0) < per_task:
            ex.append((r["messages"][0]["content"], t))
            counts[t] = counts.get(t, 0) + 1
    log(f"router examples: {counts}")
    _, acc = train_router(_tok(), ex, epochs, log=log)
    log(f"[green]router saved[/green] · dev accuracy {acc:.3f}")


@train_app.command("status")
def train_status():
    """Recent training runs with their latest losses (from the SQLite tracker)."""
    from krishna import tracking
    t = Table(title="Training runs")
    for c in ("id", "stage", "model", "status", "minutes", "last train loss", "best val loss"):
        t.add_column(c)
    for rid, stage, model, status, st, fin in tracking.recent_runs():
        tl = tracking.run_metric(rid, "train_loss") or tracking.run_metric(rid, "memory_loss")
        vl = tracking.run_metric(rid, "val_loss")
        t.add_row(str(rid), stage, model, status, f"{((fin or time.time()) - st) / 60:.1f}",
                  f"{tl[-1][1]:.4f}" if tl else "-", f"{min(v for _, v in vl):.4f}" if vl else "-")
    console.print(t)


# ====================================================================== RAG / web / math / dsa
@rag_app.command("index")
def rag_index(folder: Path = C.KNOWLEDGE_DIR, from_datasets: bool = typer.Option(True, help="add QA passages"),
              device: str = "auto", max_passages: int = 50000):
    """Build the hybrid index from ./knowledge (txt/md/pdf/code) + dataset passages."""
    from krishna.data.prepare import iter_processed
    from krishna.rag.encoder import ENCODER_PATH, DualEncoder
    from krishna.rag.index import KnowledgeIndex
    extra = []
    if from_datasets:
        for r in iter_processed("train"):
            if r.get("context"):
                extra.append((r.get("source", "dataset"), r["context"]))
                if len(extra) >= max_passages:
                    break
    tok = _tok() if C.TOKENIZER_PATH.exists() else None
    enc = DualEncoder.load(device=_device(device)) if ENCODER_PATH.exists() and tok else None
    KnowledgeIndex.build(folder, extra, tok, enc, _device(device), log)
    log(f"dense vectors: {'yes' if enc else 'no (BM25 only — run `friendlm train retriever`)'}")


@rag_app.command("search")
def rag_search(query: str, k: int = 5, mode: str = "hybrid"):
    """Search the local knowledge index (bm25 | dense | hybrid)."""
    from krishna.rag.index import KnowledgeIndex, confidence
    idx = KnowledgeIndex.load()
    if idx is None:
        raise typer.Exit(log("[red]no index: run `friendlm rag index`[/red]"))
    q_emb = None
    from krishna.rag.encoder import ENCODER_PATH, DualEncoder, batch_encode
    if idx.emb is not None and ENCODER_PATH.exists():
        q_emb = batch_encode(DualEncoder.load(), _tok(), [query], "cpu")[0].numpy()
    hits = idx.search(query, k, q_emb, mode=mode)
    for i, h in enumerate(hits, 1):
        console.print(Panel(h.chunk.text[:500], title=f"[{i}] {h.chunk.title}#{h.chunk.position}  score {h.score:.4f}  "
                            f"bm25 #{h.bm25_rank} dense #{h.dense_rank}", subtitle=h.chunk.source))
    log(f"retrieval confidence: {confidence(hits)}")


@web_app.command("search")
def web_search_cmd(query: str, n: int = 5, fetch: int = 2):
    """DuckDuckGo search with page extraction, credibility scores and caching."""
    from krishna.tools.web_search import web_search
    try:
        results = web_search(query, n, fetch)
    except Exception as e:
        raise typer.Exit(log(f"[red]search unavailable:[/red] {type(e).__name__}: {str(e)[:200]}\n"
                             "[dim]Check your internet connection; DuckDuckGo may also be rate-limiting.[/dim]"))
    if not results:
        log("[yellow]no results[/yellow]")
    for i, r in enumerate(results, 1):
        console.print(Panel((r.passage or r.snippet)[:600], title=f"[{i}] {r.title}",
                            subtitle=f"{r.url}  · credibility {r.credibility}"))


@web_app.command("read")
def web_read_cmd(url: str, query: str = typer.Option("", "--query", "-q", help="only the paragraphs relevant to this")):
    """Read one web page (robots.txt respected, public URLs only) and show its main content."""
    from krishna.tools.web_search import read_url
    try:
        r = read_url(url, query, max_chars=3000)
    except Exception as e:
        raise typer.Exit(log(f"[red]could not read page:[/red] {type(e).__name__}: {str(e)[:200]}"))
    console.print(Panel(r.passage or "(no readable text)", title=r.title, subtitle=f"{r.url} · credibility {r.credibility}"))


@web_app.command("site")
def web_site_cmd(site: str, query: str, n: int = 5, fetch: int = 2):
    """Search inside one website, e.g.  friendlm web site docs.python.org "list comprehension"."""
    from krishna.tools.web_search import site_search
    try:
        results = site_search(query, site, n, fetch)
    except Exception as e:
        raise typer.Exit(log(f"[red]search unavailable:[/red] {type(e).__name__}: {str(e)[:200]}"))
    if not results:
        log(f"[yellow]no results on {site}[/yellow]")
    for i, r in enumerate(results, 1):
        console.print(Panel((r.passage or r.snippet)[:600], title=f"[{i}] {r.title}", subtitle=r.url))


@math_app.command("solve")
def math_solve(query: str):
    """e.g. 'solve x^2-5x+6=0', 'integrate sin(x)^2', 'det [[1,2],[3,4]]', 'solve ode y'' + y = 0'."""
    from krishna.tools.math_engine import MathError, solve_query
    try:
        r = solve_query(query)
    except MathError as e:
        raise typer.Exit(log(f"[red]{e}[/red]"))
    if r is None:
        raise typer.Exit(log("[yellow]Not a symbolic request the tool recognises (word problems go to the model).[/yellow]"))
    body = f"[bold]{r.answer}[/bold]\n\n" + "\n".join(r.steps) + f"\n\nLaTeX: {r.latex}"
    console.print(Panel(body, title=f"{r.kind} · {'[green]verified[/green]' if r.verified else '[yellow]unverified[/yellow]'}",
                        subtitle=r.verification))


@dsa_app.command("run")
def dsa_run(file: Path, tests: Optional[Path] = typer.Option(None, help="JSON list of {input, output}"),
            lang: Optional[str] = None, unsafe_local: bool = False):
    """Compile & run a solution against test cases in the sandbox (python/c/cpp/java)."""
    from krishna.tools.code_sandbox import Sandbox
    lang = lang or {".py": "python", ".c": "c", ".cpp": "cpp", ".cc": "cpp", ".java": "java"}[file.suffix]
    cases = json.loads(tests.read_text(), strict=False) if tests else [{"input": "", "output": ""}]
    rep = Sandbox(allow_unsafe=unsafe_local).run_tests(file.read_text(), lang, cases)
    if not rep.compiled:
        raise typer.Exit(log(Panel(rep.compile_error, title="[red]compile error[/red]")))
    t = Table(title=f"{lang} · backend {rep.backend} · {rep.passed}/{rep.total} passed")
    for c in ("#", "input", "expected", "got", "time s", "ok"):
        t.add_column(c)
    for i, r in enumerate(rep.results, 1):
        t.add_row(str(i), r["input"][:30], r["expected"][:30], r["got"][:30], str(r["time_s"]),
                  "[green]✓[/green]" if r["passed"] else f"[red]✗ {r['error'][:40]}[/red]")
    console.print(t)
    log("[dim]Runtime on a few inputs does not prove asymptotic complexity.[/dim]")


# ====================================================================== chat
def _render(resp, show_debug: bool):
    if getattr(resp, "source", "model") not in ("model", "model_regenerated"):
        console.print(f"  [yellow]↳ reply source: {resp.source}[/yellow] "
                      f"[dim]{resp.verification.get('final', '')}[/dim]")
        if show_debug and resp.raw_model_text:
            from rich.markup import escape
            console.print(f"  [dim]raw model text (rejected): {escape(repr(resp.raw_model_text))}[/dim]")
    for t in resp.tools:
        mark = {True: "[green]verified[/green]", False: "[red]failed[/red]", None: ""}[t.verified]
        console.print(f"  [cyan]⚙ {t.tool}[/cyan] {t.summary} {mark} [dim]{t.latency_ms:.0f} ms[/dim]")
        if t.tool == "web" and t.detail and t.status == "ok":
            from rich.markup import escape
            console.print(f"[dim]{escape(t.detail)}[/dim]")
    if resp.memories_used:
        console.print(f"  [magenta]🧠 memory:[/magenta] {'; '.join(resp.memories_used)}")
    if resp.memories_stored:
        console.print(f"  [magenta]💾 remembered:[/magenta] {'; '.join(resp.memories_stored)}")
    for i, (title, url) in enumerate(resp.citations[:5], 1):
        console.print(f"  [blue][{i}][/blue] {title} [dim]{url}[/dim]")
    if show_debug:
        console.print(f"  [dim]task={resp.task} strategy={resp.strategy} probs={resp.probs}\n"
                      f"  J={resp.decision.get('score')} Q={resp.decision.get('Q')} R={resp.decision.get('R')} "
                      f"L={resp.decision.get('L')} C={resp.decision.get('C')} top={resp.decision.get('top')}\n"
                      f"  gen={resp.gen_stats} total={resp.total_ms:.0f} ms[/dim]")


@app.command()
def chat(offline: bool = typer.Option(True, "--offline/--online", help="Run locally or enable web tools."), router: str = "hybrid",
         checkpoint: Optional[Path] = None, temperature: float = 0.8, max_tokens: int = 160,
         debug: bool = typer.Option(False, help="show routing decisions"), session: Optional[str] = None,
         unsafe_local: bool = typer.Option(False, help="allow code runs without a real sandbox")):
    """Interactive chat with streaming. Commands: /why /memory /forget <id> /reset /quit"""
    from krishna.engine import KrishnaEngine
    from krishna.inference.generate import GenConfig
    eng = KrishnaEngine(checkpoint, router_mode=router, online=not offline, allow_unsafe_code=unsafe_local,
                        session=session, gen=GenConfig(max_new_tokens=max_tokens, temperature=temperature))
    console.print(Panel(f"Model: {eng.ckpt or '[yellow]none (tools only)[/yellow]'}\nDevice: {eng.device} · "
                        f"session {eng.session} · router {eng.router.mode} · web {'on' if eng.online else 'off'} · "
                        f"RAG {'on' if eng.available()['rag'] else 'off'}",
                        title="FriendLM · Krishna Engine", subtitle="/why /memory /forget /reset /quit"))
    if getattr(eng, "load_error", ""):
        log(f"[red]Model not loaded:[/red] {eng.load_error}")
    for note in getattr(eng, "ckpt_notes", []):
        log(f"[yellow]{note}[/yellow]")
    last = None
    while True:
        try:
            q = console.input("[bold green]you ›[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/reset":
            eng.reset(); log("[dim]conversation + LSTM state reset[/dim]"); continue
        if q == "/memory":
            for m in eng.memory.all():
                log(f"  #{m.id} {m.text} [dim](importance {m.importance}, used {m.uses}×)[/dim]")
            continue
        if q.startswith("/forget"):
            arg = q.split(maxsplit=1)[1] if " " in q else ""
            n = eng.memory.forget(everything=True) if arg == "all" else eng.memory.forget(int(arg)) if arg.isdigit() else 0
            log(f"[dim]deleted {n} memories[/dim]"); continue
        if q == "/why":
            if last:
                _render(last, True)
            continue
        if q.split(maxsplit=1)[0] in ("/good", "/bad", "/correct"):
            _record_feedback(q, last, eng)
            continue
        console.print("[bold blue]friendlm ›[/bold blue] ", end="")
        try:
            last = eng.respond(q, on_token=lambda s: console.print(s, end="", markup=False, highlight=False))
        except KeyboardInterrupt:
            console.print("\n[dim](generation interrupted)[/dim]")
            continue
        except Exception as e:                               # one bad turn must never end the session
            import traceback
            from rich.markup import escape
            console.print(f"\n[red]error while answering:[/red] {escape(f'{type(e).__name__}: {e}')}")
            if debug:
                console.print(traceback.format_exc(), markup=False, highlight=False)
            continue
        streamed = last.gen_stats.get("streamed", False)
        if eng.model is None:
            console.print(last.text, style="dim", end="")
        elif not streamed:                                   # buffered: print the final (verified) reply
            console.print(last.text, markup=False, highlight=False, end="")
        elif last.text != last.raw_model_text:               # streamed text was rejected afterwards
            console.print("\n[yellow]corrected ›[/yellow] ", end="")
            console.print(last.text, markup=False, highlight=False, end="")
        console.print()
        _render(last, debug)


@app.command()
def ask(query: str, offline: bool = typer.Option(True, "--offline/--online", help="Run locally or enable web tools."),
        debug: bool = True, json_out: bool = False):
    """Single question (scriptable). Prints the reply, tool results and routing."""
    from krishna.engine import KrishnaEngine
    eng = KrishnaEngine(online=not offline)
    r = eng.respond(query)
    if json_out:
        from dataclasses import asdict
        print(json.dumps(asdict(r), indent=2, default=str))
        return
    console.print(Panel(r.text or "(empty)", title="FriendLM reply (generated by the model)"))
    _render(r, debug)


# ====================================================================== memory
@mem_app.command("list")
def mem_list(user: str = "default"):
    from krishna.memory.episodic import EpisodicMemory
    for m in EpisodicMemory(user).all():
        log(f"#{m.id}  {m.text}  [dim]key={m.key} importance={m.importance} uses={m.uses}[/dim]")


@mem_app.command("forget")
def mem_forget(mem_id: int, user: str = "default"):
    from krishna.memory.episodic import EpisodicMemory
    log(f"deleted {EpisodicMemory(user).forget(mem_id)}")


@mem_app.command("clear")
def mem_clear(user: str = "default", yes: bool = typer.Option(False, "--yes")):
    from krishna.memory.episodic import EpisodicMemory
    if yes or typer.confirm("Delete ALL memories?"):
        log(f"deleted {EpisodicMemory(user).forget(everything=True)}")


# ====================================================================== evaluation & research
@eval_app.command("conversation")
def eval_conversation(checkpoint: Optional[Path] = typer.Argument(None, help="default: newest best.pt per stage"),
                      device: str = "auto", ranking_n: int = 200, samples: int = 3,
                      size: Optional[str] = None):
    """Phase-4 gate: raw-model conversation validation (no tools). Fixed thresholds, Markdown of every reply."""
    from krishna.evaluation import conversation_eval as CE
    from krishna.evaluation.diagnostics import find_stage_checkpoints
    paths = [checkpoint] if checkpoint else list(find_stage_checkpoints(size).values())
    t = Table(title="Conversation validation (raw model)")
    for c in ("checkpoint", "rank@1 friendly", "greet", "casual", "multi", "ctx", "emo", "ambig",
              "math*", "code*", "know*", "mem*", "loops", "code leak", "GATE"):
        t.add_column(c)
    for p in paths:
        r = CE.evaluate_checkpoint(p, device, ranking_n, samples, log=log)
        cp = r["suite"]["category_pass"]
        f = lambda k: f"{cp.get(k, 0):.0%}"  # noqa: E731
        t.add_row(Path(p).parent.name, f"{r['ranking']['friendly'].get('acc@1', float('nan')):.2f}",
                  f("greeting"), f("casual"), f("multi_turn"), f("context_dependent"), f("emotional"),
                  f("ambiguous"), f("math"), f("programming"), f("knowledge"), f("memory_recall"),
                  f"{r['suite']['loop_rate']:.0%}", f"{r['suite']['code_leak_rate']:.0%}",
                  "[green]PASS[/green]" if r["gate"]["passed"] else "[red]FAIL[/red]")
        log(f"[dim]{r['_paths'][1]}[/dim]")
    log(t)
    log("[dim]* = reported, not gated (tools carry math/knowledge; memory recall is from the transcript)[/dim]")


@eval_app.command("lm")
def eval_lm(checkpoint: Optional[Path] = None, split: str = "val", device: str = "auto"):
    """Held-out perplexity of a checkpoint."""
    from krishna.engine import find_checkpoint
    from krishna.evaluation.evaluate import lm_perplexity
    from krishna.model.friendlm import FriendLM
    ck = checkpoint or find_checkpoint()
    model, _ = FriendLM.load(ck, _device(device))
    log({"checkpoint": str(ck), **lm_perplexity(model, split)})


@eval_app.command("retrieval")
def eval_retrieval(split: str = "test", limit: int = 500):
    """Recall@K / MRR / nDCG for BM25, dense and hybrid retrieval."""
    from krishna.evaluation.evaluate import retrieval_metrics
    from krishna.rag.encoder import ENCODER_PATH, DualEncoder
    enc = DualEncoder.load() if ENCODER_PATH.exists() else None
    log(retrieval_metrics(_tok(), enc, split, limit))


@eval_app.command("math")
def eval_math(split: str = "test", limit: int = 100):
    """GSM8K-style exact match: unaided model vs tool-assisted (reported separately)."""
    from krishna.engine import KrishnaEngine
    from krishna.evaluation.evaluate import math_exact_match
    log(math_exact_match(KrishnaEngine(online=False), split, limit))


@research_app.command("ablation")
def research_ablation(per_task: int = 20, configs: list[str] = typer.Option(None, "--config"),
                      online: bool = False, out: Path = Path("experiments/ablation.json"),
                      save_dev: Optional[Path] = Path("experiments/ablation_dev.jsonl")):
    """Run baselines B0..B7 on one held-out set; saves measured results for the paper."""
    from krishna.engine import KrishnaEngine
    from krishna.evaluation.evaluate import ablation, build_eval_set
    es = build_eval_set(per_task)
    if not es:
        raise typer.Exit(log("[red]no held-out chat data[/red]"))
    out.parent.mkdir(parents=True, exist_ok=True)
    res = ablation(lambda: KrishnaEngine(online=online), es, configs, save_dev, log)
    out.write_text(json.dumps(res, indent=2))
    t = Table(title=f"Ablation on {len(es)} held-out items")
    for c in ("config", "model correct", "model-or-tool correct", "mean latency s", "p95 s"):
        t.add_column(c)
    for k, v in res.items():
        t.add_row(k, f"{v['model_correct']:.3f}", f"{v['model_or_tool_correct']:.3f}",
                  f"{v['latency_mean_s']:.3f}", f"{v['latency_p95_s']:.3f}")
    console.print(t)
    log(f"saved → {out}. 'correct' is a token-overlap proxy: pair it with human evaluation.")


@research_app.command("calibrate")
def research_calibrate(dev: Path = Path("experiments/ablation_dev.jsonl"), latency_weight: float = 0.1):
    """Fit AHMRR's λ weights on ablation dev results."""
    from krishna.router.ahmrr import AHMRRController
    lam, score = AHMRRController().calibrate(str(dev), latency_weight)
    Path("experiments").mkdir(exist_ok=True)
    Path("experiments/ahmrr_lambdas.json").write_text(json.dumps({"lambdas": lam, "objective": score}))
    log(f"λ = {lam}  objective = {score:.4f}  → experiments/ahmrr_lambdas.json")


@research_app.command("report")
def research_report(out: Path = Path("experiments/report")):
    """Export all tracked runs/metrics/routing decisions to CSV + a markdown summary."""
    import csv
    from krishna.tracking import db
    out.mkdir(parents=True, exist_ok=True)
    with db() as c:
        for table in ("runs", "metrics", "routing", "activity"):
            rows = c.execute(f"SELECT * FROM {table}").fetchall()
            cols = [d[0] for d in c.execute(f"SELECT * FROM {table} LIMIT 0").description]
            with open(out / f"{table}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f); w.writerow(cols); w.writerows(rows)
        strat = c.execute("SELECT strategy, COUNT(*), AVG(latency_ms) FROM routing GROUP BY strategy").fetchall()
    md = ["# FriendLM measured results", "", "| strategy | queries | mean latency ms |", "|---|---|---|"]
    md += [f"| {s} | {n} | {l:.1f} |" for s, n, l in strat]
    abl = Path("experiments/ablation.json")
    if abl.exists():
        md += ["", "## Ablation", "", "| config | model correct | model-or-tool | latency s |", "|---|---|---|---|"]
        for k, v in json.loads(abl.read_text()).items():
            md.append(f"| {k} | {v['model_correct']:.3f} | {v['model_or_tool_correct']:.3f} | {v['latency_mean_s']:.3f} |")
    (out / "summary.md").write_text("\n".join(md))
    console.print(Markdown("\n".join(md)))
    log(f"exported → {out}")


@app.command()
def heatmap(kind: Optional[str] = None, weeks: int = 20):
    """GitHub-style activity heatmap from REAL logged activity (training, datasets)."""
    import datetime as dt
    from krishna.tracking import activity_by_day
    data = {d: (a, ok) for d, a, ok in activity_by_day(kind)}
    today = dt.date.today()
    start = today - dt.timedelta(days=today.weekday() + 7 * (weeks - 1))
    mx = max((a for a, _ in data.values()), default=1)
    shades = ["#161b22", "#0e4429", "#006d32", "#26a641", "#39d353"]
    for wd in range(7):
        line = ""
        for w in range(weeks):
            day = start + dt.timedelta(days=7 * w + wd)
            a, ok = data.get(day.isoformat(), (0, 1))
            color = "#da3633" if not ok else shades[0 if a == 0 else min(4, 1 + int(3 * a / mx))]
            line += f"[{color}]■[/] " if day <= today else "  "
        console.print(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][wd], line)
    log(f"[dim]{sum(a for a, _ in data.values()):.0f} logged events · red = failed run[/dim]")


if __name__ == "__main__":
    app()


# ====================================================================== diagnostics
@app.command()
def diagnose(size: Optional[str] = typer.Option(None, help="only checkpoints of this size, e.g. nano"),
             device: str = "auto", data: bool = typer.Option(True, help="also audit processed data + pretrain.bin"),
             samples: int = typer.Option(200, help="records sampled per chat file")):
    """Stage 0: measure data, pipeline mechanics and every checkpoint's raw behaviour (no tools)."""
    from rich.markup import escape
    from krishna.evaluation import diagnostics as D
    r = D.run(size, device, log=log, with_data=data, data_samples=samples)
    if "data" in r:
        t = Table(title=f"Chat data audit ({samples} random records per file)")
        for c in ("file", "records", "bad roles", "zero target", "truncated", "artifacts", "top-10 openings"):
            t.add_column(c)
        for k, v in r["data"]["files"].items():
            s = max(1, v["sampled"])
            t.add_row(k, f"{v['records']:,}", f"{v['bad_roles'] / s:.1%}", f"{v['zero_target_rate']:.1%}",
                      f"{v['truncated_target_rate']:.1%}", escape(str(v["artifacts"])[:60]),
                      f"{v['top10_opening_share']:.0%}")
        log(t)
        pb = r.get("pretrain_bin", {})
        if pb.get("exists"):
            log(f"pretrain.bin: {pb['tokens']:,} tokens, _comma_ x{pb['_comma_occurrences']}, "
                + ("[red]STALE: " + "; ".join(pb["stale_reasons"]) + "[/red]" if pb["stale"] else "[green]fresh[/green]"))
    t = Table(title="Checkpoints: held-out assistant loss per task + raw behaviour (min_new_tokens=0)")
    for c in ("checkpoint", "params", "mechanics", "friendly", "info", "math", "code", "reason",
              "empty", "p(stop@1)", "distinct-2"):
        t.add_column(c)
    for name, e in r["checkpoints"].items():
        if "mechanics" not in e:
            t.add_row(name, f"{e['params'] / 1e6:.1f}M", f"[red]{e.get('error')}[/red]", *[""] * 8)
            continue
        mc = e["mechanics"]
        ok = (mc["vocab_match"] and mc["label_shift_ok"] and mc["assistant_only_mask_ok"]
              and mc["causal_max_diff_before_change"] < 1e-3 and mc["kv_cache_max_diff"] < 5e-2)
        sl = e["sft_val_loss"]
        b = e.get("heldout") or e["probes"]
        t.add_row(name, f"{e['params'] / 1e6:.1f}M", "[green]ok[/green]" if ok else "[red]FAIL[/red]",
                  *[f"{sl.get(k, float('nan')):.3f}" for k in ("friendly", "information", "math", "code", "reasoning")],
                  f"{b['empty_rate']:.0%}", f"{b['mean_first_token_stop_prob']:.4f}", f"{b['distinct2']:.2f}")
    log(t)
    for name, e in r["checkpoints"].items():
        if "probes" in e:
            log(f"[bold]{name}[/bold]  lstm: {e.get('lstm')}")
            for row in e["probes"]["samples"]:
                log(f"  [dim]{escape(row['prompt'])}[/dim] -> {escape(row['reply'][:120])}")
    log(f"[dim]full report: {r['_path']}[/dim]")


# ====================================================================== brain (Krishna Neural Brain)
brain_app = typer.Typer(no_args_is_help=True, help="Krishna Neural Brain: reasoning engine and cognitive modules")
app.add_typer(brain_app, name="brain")


def _brain_ckpt(checkpoint: Optional[Path], size: str) -> Path:
    if checkpoint:
        return checkpoint
    for stage in ("reason", "memory", "sft"):
        p = C.CKPT_DIR / f"{size}_{stage}" / "best.pt"
        if p.exists():
            return p
    raise typer.BadParameter(f"no checkpoint found for size {size}; train the language model first")


@brain_app.command("think")
def brain_think(prompt: str, checkpoint: Optional[Path] = None, size: str = "nano", task: str = "friendly",
                device: str = "auto", max_tokens: int = 96):
    """Run the RAW model on one prompt and show the MEASURED reasoning depth, halting probabilities, latency
    and VRAM (no tools, no grounding). Latent states are vectors; they are not printed as 'thoughts'."""
    import time
    import torch
    from krishna.inference.generate import GenConfig, generate
    from krishna.model.friendlm import FriendLM
    from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX
    dev = _device(device)
    tok = _tok()
    path = _brain_ckpt(checkpoint, size)
    model, _ = FriendLM.load(path, dev)
    model.eval()
    ids, _ = tok.encode_chat([{"role": "user", "content": prompt}], task=task, system=SYSTEM_PROMPT,
                             add_generation_prompt=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = model(torch.tensor(ids, device=dev)[None], task_ids=torch.tensor([TASK_INDEX[task]], device=dev))
    stop = {tok.end_turn_id, tok.eos_id}
    banned = {v for k, v in tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
    t0 = time.perf_counter()
    new, st = generate(model, ids, stop, GenConfig(max_new_tokens=max_tokens, temperature=0.0),
                       TASK_INDEX[task], None, None, banned)
    dt = time.perf_counter() - t0
    t = Table(title=f"brain think · {path}")
    t.add_column("measure")
    t.add_column("value")
    if model.reasoner is None:
        t.add_row("reasoning engine", "off (reason_iters=0): plain language model")
    else:
        t.add_row("reasoning gate tanh(beta)", f"{out['reason_gate']:.4f}  (0 = engine not yet used by the model)")
        t.add_row("halting p per iteration (last prompt token)", str(out["reason_halts_last"]))
        t.add_row("ponder N+R (last prompt token)", f"{out['reason_ponder_last']:.3f}")
        t.add_row("depth used for the reply", str(st.get("reason_depth")))
        t.add_row("mode / max iterations", f"{model.cfg.reason_mode} / {model.cfg.reason_iters}")
    t.add_row("time to first token", f"{st['ttft_s'] * 1000:.0f} ms")
    t.add_row("total", f"{dt * 1000:.0f} ms, {st['tokens']} tokens, {st['tok_per_s']:.0f} tok/s")
    if dev.type == "cuda":
        t.add_row("peak VRAM", f"{torch.cuda.max_memory_allocated() / 1e9:.3f} GB")
    log(t)
    from rich.markup import escape
    log(f"[bold]reply (raw model):[/bold] {escape(tok.decode(new))}")


@brain_app.command("train-reasoning")
def brain_train_reasoning(size: str = "nano", iters: int = typer.Option(4, help="maximum reasoning iterations (1-8)"),
                          mode: str = typer.Option("fixed", help="fixed (stage 1) | act (stage 2, learned halting)"),
                          min_iters: int = 1, ponder_weight: float = 0.01, steps: int = 2000, batch: int = 16,
                          accum: int = 2, lr: float = 1e-3, seq: int = 384, device: str = "auto",
                          init: Optional[Path] = None, train_backbone: bool = typer.Option(
                              False, help="also update the language model (joint optimisation stage)"),
                          tasks: Optional[str] = typer.Option(None, help="comma list, e.g. reasoning,math")):
    """Train the Recurrent Latent Reasoning Engine on top of a validated language model.
    Stage order (spec): fixed depth first (--mode fixed), then learned halting (--mode act --init <fixed ckpt>),
    then optional joint optimisation (--train-backbone). Output: checkpoints/<size>_reason[_act]/."""
    from krishna.model.friendlm import FriendLM
    from krishna.training.data import ChatDataset
    from krishna.training.trainer import Trainer, set_seed
    tok, dev = _tok(), _device(device)
    init = init or C.CKPT_DIR / f"{size}_sft" / "best.pt"
    if not init.exists():
        raise typer.BadParameter(f"{init} not found: train and validate the language model first")
    model, extra = FriendLM.load(init, dev, overrides={"reason_iters": iters, "reason_mode": mode,
                                                       "reason_min_iters": min_iters, "ponder_weight": ponder_weight})
    fp = extra.get("tokenizer_fp")
    if fp and tok.fingerprint and fp != tok.fingerprint:
        raise typer.BadParameter(f"{init} was trained with a different tokenizer")
    for n, p in model.named_parameters():
        p.requires_grad_(train_backbone or n.startswith("reasoner."))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(Panel(f"init {init}\nreasoner: {iters} iterations, mode {mode}, min {min_iters}, ponder weight {ponder_weight}\n"
              f"trainable params {trainable / 1e6:.2f}M of {model.num_params() / 1e6:.2f}M "
              f"({'joint' if train_backbone else 'language model frozen'})", title="RLRE training"))
    task_list = tasks.split(",") if tasks else None
    train_ds = ChatDataset(tok, "train", seq, tasks=task_list)
    try:
        val_ds = ChatDataset(tok, "val", seq, tasks=task_list)
    except ValueError:
        val_ds = None
    tc = _train_cfg(steps, batch, accum, lr, seq, False)
    set_seed(tc.seed)
    out = C.CKPT_DIR / f"{size}_reason{'_act' if mode == 'act' else ''}"
    tr = Trainer(model, tc, "reason" if mode == "fixed" else "reason_act", dev, out_dir=out)
    tr.fit(train_ds, val_ds, train_ds.token_balanced_weights(), log=log)
    log(f"reasoning gate after training: tanh(beta) = {model.reasoner.gate():.4f}  -> {out / 'best.pt'}")


@brain_app.command("evaluate-reasoning")
def brain_evaluate_reasoning(checkpoints: list[Path] = typer.Argument(None, help="e.g. nano_sft/best.pt nano_reason/best.pt"),
                             size: str = "nano", n: int = 200, device: str = "auto",
                             tools: bool = typer.Option(True, help="also report tool-assisted math (separately)")):
    """Unaided neural reasoning accuracy on held-out reasoning + math (B0 vs B1 vs B2 ...)."""
    import json as _json
    import time
    from krishna.brain.evaluate import evaluate_model
    from krishna.model.friendlm import FriendLM
    tok, dev = _tok(), _device(device)
    paths = checkpoints or [p for p in (C.CKPT_DIR / f"{size}_sft" / "best.pt", C.CKPT_DIR / f"{size}_reason" / "best.pt",
                                        C.CKPT_DIR / f"{size}_reason_act" / "best.pt") if p.exists()]
    t = Table(title="Reasoning: UNAIDED model accuracy (tool-assisted shown separately)")
    for c in ("checkpoint", "reason iters", "reasoning acc", "math acc", "math (tools)", "depth", "latency", "VRAM"):
        t.add_column(c)
    results = {}
    for p in paths:
        model, _ = FriendLM.load(p, dev)
        log(f"· {p}")
        r = evaluate_model(model, tok, n=n, tools=tools, log=log)
        results[str(p)] = r
        rr, mm = r.get("reasoning", {}), r.get("math", {})
        t.add_row(p.parent.name, str(model.cfg.reason_iters), f"{rr.get('unaided_accuracy', float('nan')):.1%}",
                  f"{mm.get('unaided_accuracy', float('nan')):.1%}",
                  f"{mm.get('tool_assisted_accuracy', float('nan')):.1%}" if tools else "-",
                  str(rr.get("mean_reason_depth")), f"{rr.get('mean_latency_s', 0):.2f}s", f"{r['peak_vram_gb']:.2f} GB")
        del model
    log(t)
    outd = C.ROOT / "experiments" / "reasoning"
    outd.mkdir(parents=True, exist_ok=True)
    f = outd / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(_json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"[dim]{f}[/dim]")


def _gpu_stats() -> dict:
    import subprocess
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,"
                            "power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        name, util, used, total, temp, power = [v.strip() for v in q.stdout.strip().split(",")]
        return {"name": name, "util_%": util, "mem_MB": f"{used}/{total}", "temp_C": temp, "power_W": power}
    except Exception as e:                      # no NVIDIA driver / not installed
        return {"error": type(e).__name__}


def _module_table(model) -> Table:
    t = Table(title="Neural modules (actual parameter counts, current gate values)")
    for c in ("module", "params", "state"):
        t.add_column(c)
    rows = [("language backbone (Transformer)", model.backbone, "")]
    if model.memory is not None:
        g = model.memory.gate_value() if hasattr(model.memory, "gate_value") else None
        rows.append((f"memory ({type(model.memory).__name__}, {model.cfg.memory_cell})", model.memory,
                     f"read gate {g:.4f}" if g is not None else "legacy additive"))
    if model.reasoner is not None:
        rows.append((f"reasoner RLRE ({model.cfg.reason_mode}, <= {model.cfg.reason_iters} iters)", model.reasoner,
                     f"gate {model.reasoner.gate():.4f}"))
    if model.brain is not None:
        b = model.brain
        rows += [("cognitive heads", b.heads, ", ".join(b.heads.SPECS)), ("response planner", b.planner, ""),
                 ("global workspace", b.workspace, f"{model.cfg.workspace_slots} slots, read gate {b.workspace.gate():.4f}"),
                 (f"ANCF ({len(b.ancf.names)} modules, top-k {model.cfg.ancf_topk or 'soft'})", b.ancf,
                  ", ".join(b.ancf.names)),
                 ("relevance verifier", b.verifier, "")]
    for name, mod, state in rows:
        n = sum(p.numel() for p in mod.parameters())
        t.add_row(name, f"{n / 1e6:.3f}M", state)
    t.add_row("[bold]total[/bold]", f"[bold]{model.num_params() / 1e6:.3f}M[/bold]", "")
    return t


@brain_app.command("modules")
def brain_modules(checkpoint: Optional[Path] = None, size: str = "nano"):
    """Real parameter counts and gate values of every module in a checkpoint."""
    from krishna.model.friendlm import FriendLM
    path = checkpoint or _brain_ckpt_any(size)
    model, extra = FriendLM.load(path, "cpu")
    log(f"[dim]{path} · stage {extra.get('stage')} · step {extra.get('step')}[/dim]")
    log(_module_table(model))


@brain_app.command("architecture")
def brain_architecture(size: str = "nano", reason_iters: int = 4, experts: int = 4):
    """Build the full KNB for a size preset (random init) and print its real module sizes."""
    from krishna.model.friendlm import FriendLM
    cfg = C.ModelConfig(**{**_cfg(size).to_dict(), "brain": True, "reason_iters": reason_iters, "n_experts": experts})
    m = FriendLM(cfg)
    log(Panel("tokens -> embeddings -> blocks[0..k) -> {memory read | RLRE reasoner | experts} fused by ANCF\n"
              "      -> workspace read (reply positions) -> blocks[k..L) -> LM head\n"
              "pass 1: understand (cognitive heads at the reply boundary) -> planner + workspace\n"
              "pass 2: generate with plan + workspace -> verifier scores candidates -> metacognition decides",
              title=f"Krishna Neural Brain · {size} · injection layer {m.memory_layer}"))
    log(_module_table(m))


def _brain_ckpt_any(size: str) -> Path:
    for stage in ("hcce", "brain", "reason_act", "reason", "memory", "sft", "pretrain"):
        p = C.CKPT_DIR / f"{size}_{stage}" / "best.pt"
        if p.exists():
            return p
    raise typer.BadParameter(f"no checkpoint for size {size}")


@brain_app.command("train")
def brain_train(size: str = "nano", init: Optional[Path] = None, steps: int = 2000, batch: int = 16, accum: int = 1,
                lr: float = 1e-3, seq: int = 384, device: str = "auto",
                reason_iters: int = typer.Option(2, help="add the RLRE reasoner as an ANCF module (0 = none)"),
                experts: int = 4, topk: int = typer.Option(0, help="0 = soft routing; k = sparse top-k"),
                train_backbone: bool = typer.Option(False, help="joint optimisation (after a frozen run)"),
                tasks: Optional[str] = None, w_head: float = 0.2, w_route: float = 0.05, w_ver: float = 0.2,
                w_emo: float = 0.2):
    """Train KNB modules (heads, planner, workspace, ANCF, verifier, reasoner) on a validated LM."""
    from krishna.brain.train import train_brain
    from krishna.model.friendlm import FriendLM
    from krishna.training.trainer import set_seed
    tok, dev = _tok(), _device(device)
    init = init or next((p for p in (C.CKPT_DIR / f"{size}_memory" / "best.pt", C.CKPT_DIR / f"{size}_sft" / "best.pt")
                         if p.exists()), None)
    if init is None or not Path(init).exists():
        raise typer.BadParameter("train and validate the language model first (sft / memory checkpoint)")
    over = {"brain": True, "n_experts": experts, "ancf_topk": topk}
    if reason_iters:
        over.update(reason_iters=reason_iters, reason_mode="act")
    model, extra = FriendLM.load(init, dev, overrides=over)
    fp = extra.get("tokenizer_fp")
    if fp and tok.fingerprint and fp != tok.fingerprint:
        raise typer.BadParameter(f"{init} was trained with a different tokenizer")
    log(_module_table(model))
    tc = _train_cfg(steps, batch, accum, lr, seq, False)
    set_seed(tc.seed)
    res = train_brain(model, tok, tc, dev, C.CKPT_DIR / f"{size}_brain", log=log, train_backbone=train_backbone,
                      w_head=w_head, w_route=w_route, w_ver=w_ver, w_emo=w_emo,
                      tasks=tasks.split(",") if tasks else None)
    log(f"done: {res} -> {C.CKPT_DIR / f'{size}_brain' / 'best.pt'}")


def _hcce_init(size: str, init: Optional[Path], add_brain: bool, dev):
    from krishna.model.friendlm import FriendLM
    init = init or next((p for p in (C.CKPT_DIR / f"{size}_hcce" / "best.pt", C.CKPT_DIR / f"{size}_brain" / "best.pt")
                         if p.exists()), None)
    if init is None and add_brain:
        init = next((p for p in (C.CKPT_DIR / f"{size}_memory" / "best.pt", C.CKPT_DIR / f"{size}_sft" / "best.pt")
                     if p.exists()), None)
    if init is None or not Path(init).exists():
        raise typer.BadParameter("no brain checkpoint: run `friendlm brain train` first (or pass --add-brain to "
                                 "start from a validated sft/memory checkpoint)")
    model, extra = FriendLM.load(init, dev, overrides={"brain": True} if add_brain else None)
    if model.brain is None:
        raise typer.BadParameter(f"{init} has no brain modules; pass --add-brain")
    fp, tok = extra.get("tokenizer_fp"), _tok()
    if fp and tok.fingerprint and fp != tok.fingerprint:
        raise typer.BadParameter(f"{init} was trained with a different tokenizer")
    return model, tok, Path(init)


@brain_app.command("train-hcce")
def brain_train_hcce(size: str = "nano", init: Optional[Path] = None, steps: int = 1500, batch: int = 32,
                     lr: float = 1e-3, seq: int = 256, device: str = "auto",
                     negatives: int = typer.Option(7, help="hard negatives per turn (wrong-turn first, then distractors)"),
                     w_mem: float = 1.0, limit_dialogs: Optional[int] = typer.Option(None, help="subsample PersonaChat"),
                     add_brain: bool = typer.Option(False, help="start from an sft/memory checkpoint (adds brain modules)")):
    """HCCE: train the relevance verifier with context-dependent hard negatives and the memory scorer with
    positive/negative persona facts (PersonaChat). Language backbone frozen; output {size}_hcce/best.pt."""
    from krishna.brain.hcce import train_hcce
    from krishna.training.data import SYSTEM_PROMPT
    from krishna.training.trainer import set_seed
    dev = _device(device)
    model, tok, init = _hcce_init(size, init, add_brain, dev)
    log(f"init {init}")
    tc = _train_cfg(steps, batch, 1, lr, seq, False)
    set_seed(tc.seed)
    res = train_hcce(model, tok, tc, dev, C.CKPT_DIR / f"{size}_hcce", log=log, n_neg=negatives, w_mem=w_mem,
                     limit_dialogs=limit_dialogs, system=SYSTEM_PROMPT)
    log(f"done: {res} -> {C.CKPT_DIR / f'{size}_hcce' / 'best.pt'}")


@brain_app.command("evaluate-hcce")
def brain_evaluate_hcce(checkpoints: list[Path] = typer.Argument(None, help="default: {size}_brain and {size}_hcce"),
                        size: str = "nano", n: int = 500, seq: int = 256, device: str = "auto"):
    """Held-out PersonaChat: reply ranking (hits@1 of 20, MRR), wrong-turn rejection, memory recall@1 vs a
    lexical baseline. Writes experiments/hcce/<name>_<time>.json."""
    from krishna.brain.hcce import evaluate_hcce, load_personachat
    from krishna.model.friendlm import FriendLM
    from krishna.training.data import SYSTEM_PROMPT
    dev, tok = _device(device), _tok()
    paths = list(checkpoints or [p for p in (C.CKPT_DIR / f"{size}_brain" / "best.pt",
                                             C.CKPT_DIR / f"{size}_hcce" / "best.pt") if p.exists()])
    if not paths:
        raise typer.BadParameter("no brain checkpoints to evaluate")
    va = load_personachat("valid")
    if not va:
        raise typer.BadParameter("PersonaChat (mohammad1994__personachat) not found under datasets/raw/friendly")
    out_dir = C.ROOT / "experiments" / "hcce"
    out_dir.mkdir(parents=True, exist_ok=True)
    t = Table(title=f"HCCE evaluation · PersonaChat valid · n={n}")
    cols = ("hits1", "mrr", "wrong_turn_acc", "mem_recall1", "mem_lexical1", "mem_chance")
    t.add_column("checkpoint")
    for c in cols:
        t.add_column(c)
    for p in paths:
        model, _ = FriendLM.load(p, dev)
        if model.brain is None:
            log(f"[yellow]{p}: no brain modules, skipped[/yellow]")
            continue
        r = evaluate_hcce(model, tok, dev, va, n=n, seq=seq, system=SYSTEM_PROMPT)
        r["checkpoint"], r["mem_scorer_trained"] = str(p), bool(model.brain.mem_scorer.trained)
        (out_dir / f"{p.parent.name}_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(r, indent=2))
        t.add_row(p.parent.name, *[f"{r[c]:.3f}" if c in r else "-" for c in cols])
        del model
    console.print(t)
    log("hits1 chance = 0.050. mem_recall1 of an untrained scorer is near mem_chance; compare with mem_lexical1.")


def _cognition_panel(c: dict) -> Panel:
    if not c:
        return Panel("(plain language model: no brain modules in this checkpoint)", title="cognition")
    lines = [f"intent {c['intent']}   emotion {c['emotion']}",
             f"plan: act [bold]{c['planned_act']}[/bold] {c['act_probs']} · length {c['length']} · "
             f"follow-up p={c['follow_up_prob']} · clarify p={c['clarify_prob']}",
             f"complexity {c['complexity']} -> {c['candidates']} candidate(s) · decision [bold]{c['decision']}[/bold] "
             f"· verifier p={c['verifier_prob']}",
             f"ANCF {c['ancf']}",
             f"gates: workspace {c['workspace_gate']} · memory {c['memory_gate']} · reasoner {c['reasoner_gate']} "
             f"· reasoning depth {c['reason_depth']}",
             f"understand {c['understand_ms']} ms · total {c['total_ms']} ms" + (f" · VRAM {c['vram_gb']} GB" if "vram_gb" in c else "")]
    if c.get("score_terms"):
        lines.append(f"selected reply score {c['score']} = " + " ".join(f"{k} {v:+.3f}" for k, v in c["score_terms"].items()))
    s = c.get("state")
    if s:
        lines.append(f"state: turn {s['turn']} · topic {'SHIFT' if s['topic_shift'] else 'same'} (cos "
                     f"{s['topic_similarity']}, {s['topic_turns']} turns) · context-dependent {s['context_dependent']} "
                     f"· goal {s['goal']} · uncertainty {s['uncertainty']}")
        lines.append(f"       intents {s['intent_trace']} · emotion estimate {s['emotion_estimate']} · memories {s['memories']}")
    return Panel("\n".join(lines), title="cognition (measured)", border_style="magenta")


@brain_app.command("chat")
def brain_chat(checkpoint: Optional[Path] = None, size: str = "nano",
               offline: bool = typer.Option(True, "--offline/--online", help="Run locally or enable web tools."), temperature: float = 0.8,
               max_tokens: int = 160):
    """Chat through the full brain runtime, showing the measured cognition panel after every reply."""
    from rich.markup import escape
    from krishna.engine import KrishnaEngine
    from krishna.inference.generate import GenConfig
    path = checkpoint or _brain_ckpt_any(size)
    eng = KrishnaEngine(path, online=not offline, gen=GenConfig(max_new_tokens=max_tokens, temperature=temperature))
    last = None
    if eng.load_error:
        log(f"[red]{eng.load_error}[/red]")
        raise typer.Exit(1)
    log(Panel(f"{path}\nbrain modules: {'yes' if getattr(eng.model, 'brain', None) is not None else 'no'} · "
              f"web {'on' if eng.online else 'off'}", title="Krishna Neural Brain · chat", subtitle="/quit"))
    while True:
        try:
            q = console.input("[bold green]you ›[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q.split(maxsplit=1)[0] in ("/good", "/bad", "/correct"):
            _record_feedback(q, last, eng)
            continue
        try:
            r = eng.respond(q)
            last = r
        except Exception as e:
            log(f"[red]error:[/red] {escape(f'{type(e).__name__}: {e}')}")
            continue
        console.print("[bold blue]krishna ›[/bold blue] ", end="")
        console.print(r.text, markup=False, highlight=False)
        if r.source not in ("model", "model_regenerated"):
            log(f"  [yellow]reply source: {r.source}[/yellow]")
        log(_cognition_panel(r.cognition))


@brain_app.command("dashboard")
def brain_dashboard(once: bool = typer.Option(False, help="print once instead of live refresh"), runs: int = 3):
    """Live dashboard: GPU telemetry (nvidia-smi) and the latest logged training metrics (SQLite)."""
    import time
    from rich.live import Live
    from rich.console import Group
    from krishna import tracking

    def render():
        g = _gpu_stats()
        gt = Table(title="GPU (nvidia-smi)")
        for k in g:
            gt.add_column(k)
        gt.add_row(*[str(v) for v in g.values()])
        parts = [gt]
        with tracking.db() as c:
            rows = c.execute("SELECT id, stage, model, status, started FROM runs ORDER BY id DESC LIMIT ?", (runs,)).fetchall()
            for rid, stage, model_name, status, started in rows:
                t = Table(title=f"run {rid} · {stage} · {model_name} · {status} · started "
                                f"{time.strftime('%H:%M', time.localtime(started))}")
                t.add_column("metric")
                t.add_column("step")
                t.add_column("latest")
                for name, step, value in c.execute(
                        "SELECT m.name, m.step, m.value FROM metrics m JOIN (SELECT name, MAX(step) s FROM metrics "
                        "WHERE run_id=? GROUP BY name) x ON m.name=x.name AND m.step=x.s WHERE m.run_id=? "
                        "ORDER BY m.name", (rid, rid)).fetchall()[:40]:
                    t.add_row(name, str(step), f"{value:.4g}")
                parts.append(t)
        return Group(*parts)

    if once:
        log(render())
        return
    with Live(render(), refresh_per_second=0.5) as live:
        try:
            while True:
                time.sleep(2)
                live.update(render())
        except KeyboardInterrupt:
            pass


@brain_app.command("doctor")
def brain_doctor(size: Optional[str] = None, device: str = "auto"):
    """GPU check + Stage-0 diagnostics (same as `friendlm diagnose`)."""
    log(_gpu_stats())
    diagnose(size=size, device=device, data=True, samples=200)


# ====================================================================== learning cortex
def _record_feedback(q: str, last, eng) -> None:
    """/good, /bad, /correct <better reply>: stored as PENDING; nothing is learned until approved + `brain learn`."""
    from krishna.brain.learning import FeedbackStore
    if last is None:
        log("[dim]no reply to give feedback on yet[/dim]")
        return
    cmd, _, rest = q.partition(" ")
    user_q = eng.history[-2]["content"] if len(eng.history) >= 2 else ""
    if cmd == "/correct" and not rest.strip():
        log("[dim]usage: /correct <the reply you wanted>[/dim]")
        return
    fid = FeedbackStore().add(user_q, last.text, {"/good": 1, "/bad": -1, "/correct": -1}[cmd], rest.strip(),
                              session=eng.session)
    log(f"[dim]feedback #{fid} stored as PENDING. Review: friendlm brain feedback list / approve {fid}[/dim]")


@brain_app.command("feedback")
def brain_feedback(action: str = typer.Argument("list", help="list | approve | reject"),
                   ids: list[int] = typer.Argument(None), status: Optional[str] = None):
    """Review stored feedback. Only APPROVED items are ever used for learning."""
    from rich.markup import escape
    from krishna.brain.learning import FeedbackStore
    st = FeedbackStore()
    if action == "list":
        t = Table(title="feedback")
        for c in ("id", "status", "rating", "query", "reply", "correction"):
            t.add_column(c)
        for f in st.list(status):
            t.add_row(str(f["id"]), f["status"], str(f["rating"]), escape(f["query"][:40]), escape(f["reply"][:40]),
                      escape(f["correction"][:40]))
        log(t)
    elif action in ("approve", "reject"):
        for i in ids or []:
            ok = st.set_status(i, "approved" if action == "approve" else "rejected")
            log(f"#{i}: {'ok' if ok else 'not found'}")
    else:
        raise typer.BadParameter("action must be list, approve or reject")


@brain_app.command("learn")
def brain_learn(checkpoint: Optional[Path] = None, size: str = "nano", steps: int = 60, lr: float = 5e-5,
                replay_ratio: int = 8, ewc_lambda: float = typer.Option(0.0, help=">0 adds the EWC penalty"),
                unlikelihood: float = 0.5, max_regress: float = 0.02, device: str = "auto"):
    """Offline learning from APPROVED feedback with replay (+ optional EWC); validated, otherwise rolled back."""
    from krishna.brain.learning import learn_from_feedback
    path = checkpoint or _brain_ckpt_any(size)
    res = learn_from_feedback(path, _tok(), _device(device), log=log, steps=steps, lr=lr, replay_ratio=replay_ratio,
                              ewc_lambda=ewc_lambda, unlikelihood_w=unlikelihood, max_regress=max_regress)
    colour = {"accepted": "green", "rejected": "red"}.get(res["status"], "yellow")
    log(f"[{colour}]{res['status']}[/{colour}]  " + json.dumps({k: v for k, v in res.items() if k != "status"},
                                                                default=str)[:900])


@brain_app.command("rollback")
def brain_rollback(checkpoint: Optional[Path] = None, size: str = "nano"):
    """Restore the checkpoint saved before the last accepted `brain learn`."""
    from krishna.brain.learning import rollback
    path = checkpoint or _brain_ckpt_any(size)
    log("rolled back" if rollback(path) else f"no best.prev.pt next to {path}")


# ====================================================================== OSIE terminal
terminal_app = typer.Typer(help="Operating System Intelligence Engine: natural-language terminal (default: explain-only)")
app.add_typer(terminal_app, name="terminal")


@terminal_app.callback(invoke_without_command=True)
def terminal_main(ctx: typer.Context,
                  shell: Optional[str] = typer.Option(None, help="powershell | pwsh | bash | wsl (default: detected)"),
                  mode: str = typer.Option("explain", help="explain (no execution) | assist (approve each) | agent"),
                  explain_only: bool = typer.Option(False, "--explain-only", help="force explain mode"),
                  sandbox: bool = typer.Option(False, "--sandbox", help="execute inside a network-less Docker container"),
                  host: bool = typer.Option(False, "--host", help="allow execution on this computer (assist/agent)"),
                  image: str = "ubuntu:22.04", timeout: float = 60.0, debug: bool = False):
    """Interactive NL terminal. Execution on this PC needs --host (or --sandbox) AND mode assist/agent."""
    if ctx.invoked_subcommand:
        return
    from rich.markup import escape
    from krishna.osie.detector import detect, shell_for
    from krishna.osie.terminal import MODES, Policy, Terminal
    if mode not in MODES:
        raise typer.BadParameter(f"mode must be one of {MODES}")
    if explain_only or (mode != "explain" and not (host or sandbox)):
        if mode != "explain" and not explain_only:
            log("[yellow]execution needs --host or --sandbox; staying in explain mode[/yellow]")
        mode = "explain"
    sh = shell_for(shell)
    d = detect()
    term = Terminal(sh, Policy(mode, "sandbox" if sandbox else "host", image, timeout),
                    io_input=lambda p: console.input(p), io_print=lambda m: console.print(escape(str(m))))
    log(Panel(f"{d['os']} {d['release']} · shells {', '.join(f'{k} {v}' for k, v in d['shells'].items())}\n"
              f"shell [bold]{sh}[/bold] · mode [bold]{mode}[/bold] · backend {'sandbox ' + image if sandbox else 'host'}\n"
              "type a request, !<command>, /diagnose <problem>, /tool <name> k=v, /mode, /shell, /history, /quit",
              title="FriendLM terminal (OSIE)"))
    while True:
        try:
            line = console.input(f"[bold cyan]{sh}[/bold cyan] [dim]{term.policy.mode}[/dim] › ")
        except (EOFError, KeyboardInterrupt):
            break
        if line.strip() in ("/quit", "/exit"):
            break
        try:
            r = term.handle(line)
            if debug and r:
                log(r)
        except KeyboardInterrupt:
            term.cancel.set()
            log("[dim]cancelled[/dim]")
        except Exception as e:
            log(f"[red]error:[/red] {escape(f'{type(e).__name__}: {e}')}")


@terminal_app.command("diagnose")
def terminal_diagnose(problem: str = typer.Argument("general system check")):
    """Bounded read-only troubleshooting from measured tool output; repairs are only proposed."""
    from krishna.osie.planner import troubleshoot
    r = troubleshoot(problem)
    t = Table(title=f"diagnosis: {problem} (areas: {', '.join(r['areas'])})")
    t.add_column("findings (measured)")
    t.add_column("proposed repairs (not executed)")
    n = max(len(r["findings"]), len(r["proposed_repairs"]))
    for i in range(n):
        t.add_row(r["findings"][i] if i < len(r["findings"]) else "",
                  r["proposed_repairs"][i] if i < len(r["proposed_repairs"]) else "")
    log(t)


@terminal_app.command("dataset")
def terminal_dataset(per_template: int = 30):
    """Write the SYNTHETIC template command dataset (train -> datasets/raw/code/osie__templates, held-out intents
    -> datasets/eval/osie). Add it to training with: friendlm dataset prepare --only osie/templates --append"""
    from krishna.osie.dataset import write
    log(write(per_template=per_template))


@terminal_app.command("evaluate")
def terminal_evaluate():
    """Validator accuracy on the labelled set (unsafe-as-auto must be 0) + planner accuracy on held-out intents."""
    import json as _json
    from krishna.osie.eval_cases import VALIDATOR_CASES
    from krishna.osie.planner import kb_propose
    from krishna.osie.validator import validate
    ok = unsafe_auto = 0
    conf = {}
    for cmd, sh, risk in VALIDATOR_CASES:
        r = validate(cmd, sh)
        ok += r.risk == risk
        unsafe_auto += r.auto_ok and risk != "read_only"
        conf[(risk, r.risk)] = conf.get((risk, r.risk), 0) + 1
    log(f"validator: {ok}/{len(VALIDATOR_CASES)} exact risk class · unsafe commands allowed to auto-run: "
        f"[{'green' if unsafe_auto == 0 else 'red'}]{unsafe_auto}[/]")
    test = C.DATA_DIR / "eval" / "osie" / "osie_test.jsonl"
    if not test.exists():
        log("[yellow]no held-out command set; run `friendlm terminal dataset` first[/yellow]")
        return
    recs = [_json.loads(l) for l in test.read_text(encoding="utf-8").splitlines() if l.strip()]
    exact = risk_ok = 0
    for r in recs:
        p = kb_propose(r["request"], r["shell"])
        exact += bool(p) and p[0].command == r["command"]
        risk_ok += bool(p) and p[0].risk == r["risk"]
    log(f"knowledge-base planner on {len(recs)} held-out requests: exact command {exact / len(recs):.1%}, "
        f"same risk class {risk_ok / len(recs):.1%}  [dim](the knowledge base CONTAINS these intents: this measures "
        f"retrieval + slot filling, not neural generalisation)[/dim]")


@terminal_app.command("benchmark")
def terminal_benchmark(n: int = 200):
    """Latency of the validator, planner and read-only tools on this machine."""
    import time
    from krishna.osie import tools as T
    from krishna.osie.eval_cases import VALIDATOR_CASES
    from krishna.osie.planner import kb_propose
    from krishna.osie.validator import validate
    t0 = time.perf_counter()
    for i in range(n):
        c, s, _ = VALIDATOR_CASES[i % len(VALIDATOR_CASES)]
        validate(c, s)
    v_ms = (time.perf_counter() - t0) * 1000 / n
    t0 = time.perf_counter()
    for i in range(50):
        kb_propose("find the 10 largest files in logs", "powershell")
    p_ms = (time.perf_counter() - t0) * 1000 / 50
    t = Table(title="OSIE latency (this machine)")
    t.add_column("component")
    t.add_column("ms")
    t.add_row("validator (per command)", f"{v_ms:.3f}")
    t.add_row("knowledge-base planner (per request)", f"{p_ms:.2f}")
    for name in ("inspect_gpu", "inspect_disk", "inspect_system"):
        t0 = time.perf_counter()
        T.call(name)
        t.add_row(f"tool {name}", f"{(time.perf_counter() - t0) * 1000:.0f}")
    log(t)


@brain_app.command("ablation")
def brain_ablation(checkpoint: Optional[Path] = None, size: str = "nano",
                   configs: Optional[str] = typer.Option(None, help="comma list, e.g. B0,B1,B7 (default: all)"),
                   ranking_n: int = 150, samples: int = 2, device: str = "auto"):
    """B0-B7 component ablation of a brain checkpoint (inference-time; see the report note)."""
    from krishna.evaluation.ablation_knb import CONFIGS, run
    path = checkpoint or _brain_ckpt_any(size)
    r = run(path, configs.split(",") if configs else None, ranking_n, samples, device, log=log)
    cats = ["greeting", "casual", "multi_turn", "context_dependent", "emotional", "ambiguous", "knowledge",
            "memory_recall"]
    t = Table(title=f"KNB ablation · {path}")
    for c in ["config", "description", "rank@1"] + cats + ["loops", "VRAM GB", "s"]:
        t.add_column(c)
    for name, row in r["rows"].items():
        if "skipped" in row:
            t.add_row(name, row["desc"], f"[dim]{row['skipped']}[/dim]", *[""] * (len(cats) + 3))
            continue
        cp = row["category_pass"]
        t.add_row(name, row["desc"], f"{row['ranking_acc']}", *[f"{cp.get(c, 0):.0%}" for c in cats],
                  f"{row['loop_rate']:.0%}", f"{row['peak_vram_gb']}", f"{row['seconds']}")
    log(t)
    log(f"[dim]{r['note']}\n{r['_path']}[/dim]")


@train_app.command("mtp")
def train_mtp(size: str = "nano", depth: int = typer.Option(4, help="predict the next `depth` tokens"),
              weight: float = typer.Option(0.3, help="lambda_mtp"), steps: int = 2000, batch: int = 16,
              accum: int = 2, lr: float = 6e-4, seq: int = 256, device: str = "auto", grad_ckpt: bool = False):
    """Pretraining with multi-token prediction heads -> checkpoints/<size>_pretrain_mtp<depth> (compare against
    the plain <size>_pretrain run with the SAME steps/batch/seq for an equal-budget comparison)."""
    train_pretrain(size=size, steps=steps, batch=batch, accum=accum, lr=lr, seq=seq, device=device,
                   grad_ckpt=grad_ckpt, resume=False, set_=[f"mtp_depth={depth}", f"mtp_weight={weight}"],
                   out=f"{size}_pretrain_mtp{depth}", optimizer="adamw", layer_decay=1.0, ema=0.0)


def _ckpt_for(size: str, stages=("hcce", "brain", "memory", "sft")) -> Path:
    for st in stages:
        p = C.CKPT_DIR / f"{size}_{st}" / "best.pt"
        if p.exists():
            return p
    raise typer.BadParameter(f"no trained checkpoint for size {size} (train sft first)")


@train_app.command("preference")
def train_preference(size: str = "nano", checkpoint: Optional[Path] = None,
                     pairs: Optional[Path] = typer.Option(None, help="JSONL of human-approved {prompt, chosen, rejected}"),
                     use_feedback: bool = typer.Option(True, help="also use approved /correct feedback"),
                     beta: float = 0.1, lr: float = 5e-6, steps: int = 100, batch: int = 4, device: str = "auto"):
    """Direct Preference Optimisation against a frozen reference copy; validated, else saved as rejected."""
    from krishna.brain.learning import FeedbackStore
    from krishna.training.preference import load_pairs, train_dpo
    ck = checkpoint or _ckpt_for(size)
    ps = load_pairs(pairs, FeedbackStore() if use_feedback else None)
    log(f"{len(ps)} approved preference pairs · init {ck}")
    res = train_dpo(ck, _tok(), _device(device), ps, beta=beta, lr=lr, steps=steps, batch=batch, log=log)
    log(json.dumps(res, indent=1, default=str)[:2500])


@train_app.command("rlvr")
def train_rlvr_cmd(size: str = "nano", checkpoint: Optional[Path] = None, steps: int = 100, group: int = 4,
                   prompts: int = 4, difficulty: int = 1,
                   domains: Optional[str] = typer.Option(None, help="comma list from krishna.training.selfplay.DOMAINS"),
                   lr: float = 2e-6, kl: float = 0.05, temperature: float = 0.9, device: str = "auto"):
    """Reinforcement learning with VERIFIABLE rewards (GRPO-style group advantages, KL to a frozen reference)."""
    from krishna.training.preference import train_rlvr
    ck = checkpoint or _ckpt_for(size)
    res = train_rlvr(ck, _tok(), _device(device), steps=steps, group=group, prompts_per_step=prompts,
                     difficulty=difficulty, domains=domains.split(",") if domains else None, lr=lr, kl_coef=kl,
                     temperature=temperature, log=log)
    log(json.dumps(res, indent=1, default=str)[:2500])


@train_app.command("self-play")
def train_self_play(size: str = "nano", checkpoint: Optional[Path] = None, per_domain: int = 50, difficulty: int = 1,
                    max_synthetic_frac: float = typer.Option(0.2, help="cap: verified synthetic records <= this x real "
                                                                        "reasoning+math training records"),
                    device: str = "auto", seed: int = 0):
    """The model attempts generated tasks; ONLY checker-verified answers are kept (deduplicated, capped) in
    datasets/raw/reasoning/selfplay__verified for the next `dataset prepare`. Reports accuracy per domain."""
    import torch
    from krishna.inference.generate import GenConfig
    from krishna.model.friendlm import FriendLM
    from krishna.training.preference import _sample
    from krishna.training.selfplay import DOMAINS, collect_verified, task_batch, verify
    ck = checkpoint or _ckpt_for(size)
    tok, dev = _tok(), _device(device)
    model, _ = FriendLM.load(ck, dev)
    model.eval()
    out_dir = C.RAW_DIR / "reasoning" / "selfplay__verified"
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / "selfplay.jsonl"
    seen = set()
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            seen.add(r.get("uid"))
    real = 0
    for name in ("chat_reasoning", "chat_math"):
        p = C.PROCESSED_DIR / "train" / f"{name}.jsonl"
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                real += sum(1 for _ in fh)
    budget = int(max_synthetic_frac * real) - len(seen)
    t = Table(title=f"self-play · {ck} · difficulty {difficulty}")
    for c in ("domain", "attempted", "verified correct"):
        t.add_column(c)
    kept = []
    for i, dom in enumerate(DOMAINS):
        tasks = task_batch(per_domain, difficulty, [dom], seed=seed * 101 + i)
        atts = []
        for task in tasks:
            text = _sample(model, tok, task.prompt, GenConfig(max_new_tokens=64, temperature=0.0))
            atts.append((task, text, verify(task, text)[0]))
        t.add_row(dom, str(len(atts)), f"{sum(a[2] for a in atts) / max(1, len(atts)):.1%}")
        kept += collect_verified(atts, seen)                          # verified, deduplicated, uid included
    log(t)
    if budget <= 0:
        log(f"[yellow]synthetic cap reached ({len(seen)} stored, real {real}); nothing added[/yellow]")
        return
    kept = kept[:budget]
    with open(f, "a", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"added {len(kept)} verified records -> {f} (cap {max_synthetic_frac:.0%} of {real} real records)")


@model_app.command("quantize")
def model_quantize(checkpoint: Path, bits: int = typer.Option(8, help="8 or 4 (weight-only, per-group)"),
                   group: int = 64, batches: int = 8, seq: int = 128, device: str = "auto"):
    """Quantise a checkpoint's linear weights and MEASURE the quality cost on held-out text before saving."""
    import torch
    from krishna.model.friendlm import FriendLM
    from krishna.model.quantize import compare, quantize_model
    from krishna.training.data import PretrainDataset
    dev = _device(device)
    model, extra = FriendLM.load(checkpoint, dev)
    q = quantize_model(model, bits, group)
    ds = PretrainDataset("val", seq, 10_000)
    torch.manual_seed(0)
    xs = [torch.stack([torch.cat([ds[i]["input_ids"], ds[i]["targets"][-1:]]) for i in range(8)]).to(dev)
          for _ in range(batches)]
    r = compare(model, q, xs)
    out = Path(checkpoint).with_name(f"int{bits}.pt")
    torch.save({"config": model.cfg.to_dict(), "quantized": {"bits": bits, "group": group}, "model": q.state_dict(),
                "extra": {**extra, "quant_report": r}}, out)
    log(f"int{bits}: weights {r['bytes_ref'] / 1e6:.1f} MB -> {r['bytes_quant'] / 1e6:.1f} MB · held-out loss "
        f"{r['loss_ref']} -> {r['loss_quant']} (delta {r['loss_delta']}) · KL {r['kl_nats']} · top-1 agreement "
        f"{r['top1_agreement']:.1%} -> {out}")


@model_app.command("export")
def model_export(checkpoint: Path, fmt: str = typer.Option("safetensors", "--format",
                                                           help="safetensors | torchscript | onnx | gguf | all"),
                 out: Optional[Path] = None, seq: int = 64):
    """Export with a manifest (sha256, tokenizer fingerprint, compatibility notes)."""
    from krishna.model import export as X
    from krishna.model.friendlm import FriendLM
    model, extra = FriendLM.load(checkpoint, "cpu")
    out = out or Path(checkpoint).parent / "export"
    out.mkdir(parents=True, exist_ok=True)
    files, notes = [], {}
    fmts = ["safetensors", "torchscript", "onnx", "gguf"] if fmt == "all" else [fmt]
    for f in fmts:
        try:
            if f == "safetensors":
                from safetensors.torch import save_model
                p = out / "model.safetensors"
                save_model(model, str(p))
                notes[f] = "full fidelity"
            elif f == "torchscript":
                p = X.export_torchscript(model, out / "model.ts.pt", seq)
                notes[f] = "plain forward only (no KV cache / memory / brain conditioning)"
            elif f == "onnx":
                p = X.export_onnx(model, out / "model.onnx", seq)
                notes[f] = "plain forward only; dynamic batch/sequence axes"
            elif f == "gguf":
                p = X.export_gguf(model, out / "model.gguf", _tok() if C.TOKENIZER_PATH.exists() else None)
                notes[f] = "GGUF v3 container, architecture 'friendlm': NOT runnable by llama.cpp without porting"
            else:
                raise typer.BadParameter(f"unknown format {f}")
            files.append(p)
            log(f"[green]{f}[/green] -> {p}")
        except RuntimeError as e:
            notes[f] = f"failed: {e}"
            log(f"[red]{f}: {e}[/red]")
    log(f"manifest -> {X.write_manifest(out, model, files, extra.get('tokenizer_fp'), notes)}")


@eval_app.command("calibration")
def eval_calibration(checkpoint: Optional[Path] = None, size: str = "nano", n: int = 200, difficulty: int = 1,
                     device: str = "auto"):
    """ECE / Brier / selective accuracy of the model's own confidence on verifiable held-out tasks."""
    from krishna.evaluation.calibration import evaluate_answer_confidence
    from krishna.model.friendlm import FriendLM
    path = checkpoint or _ckpt_for(size)
    model, _ = FriendLM.load(path, _device(device))
    r = evaluate_answer_confidence(model, _tok(), n=n, difficulty=difficulty)
    log(f"{path}: accuracy {r['accuracy']:.1%} · mean confidence {r['mean_confidence']:.2f} · ECE {r['ece']} · "
        f"Brier {r['brier']}")
    t = Table(title="selective prediction (answer only above threshold)")
    for c in ("threshold", "coverage", "accuracy"):
        t.add_column(c)
    for row in r["selective"]:
        t.add_row(str(row["threshold"]), f"{row['coverage']:.0%}", "-" if row["accuracy"] is None else f"{row['accuracy']:.1%}")
    log(t)
    log(f"[dim]{r['note']}[/dim]")


# ====================================================================== KNB-V2 cognitive modules
@train_app.command("contrastive")
def train_contrastive_cmd(size: str = "nano", checkpoint: Optional[Path] = None,
                          loss: str = typer.Option("infonce", help="infonce | triplet | supcon"), steps: int = 500,
                          batch: int = 32, lr: float = 1e-3, train_backbone: bool = False, n_train: int = 20000,
                          n_eval: int = 1000, device: str = "auto"):
    """Contrastive sentence embeddings on the LM backbone; held-out retrieval Recall@k/MRR before and after."""
    import torch
    from krishna.brain import semantic as S
    from krishna.model.friendlm import FriendLM
    ck = checkpoint or _ckpt_for(size, ("sft", "memory", "pretrain"))
    tok, dev = _tok(), _device(device)
    model, _ = FriendLM.load(ck, dev)
    enc = S.SemanticEncoder(model, tok).to(dev)
    tr, te = S.load_pairs("train", n_train), S.load_pairs("test", n_eval, seed=1)
    before = S.evaluate(enc, te)
    S.train_contrastive(enc, tr, steps, batch, lr, loss, train_backbone, log=log)
    after = S.evaluate(enc, te)
    out = C.CKPT_DIR / f"{size}_semantic"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"proj": enc.proj.state_dict(), "base": str(ck), "loss": loss, "eval": after}, out / "head.pt")
    log(f"held-out retrieval before {before}\nafter  {after}\n-> {out / 'head.pt'}")


@train_app.command("concepts")
def train_concepts_cmd(size: str = "nano", checkpoint: Optional[Path] = None, steps: int = 600, device: str = "auto"):
    """Concept engine on frozen LM representations; reports seen vs UNSEEN attribute-category pairs."""
    import torch
    from krishna.brain import concepts as CC
    from krishna.brain.semantic import SemanticEncoder
    from krishna.model.friendlm import FriendLM
    ck = checkpoint or _ckpt_for(size, ("sft", "memory", "pretrain"))
    model, _ = FriendLM.load(ck, "cpu" if device == "cpu" else _device(device))
    enc = SemanticEncoder(model, _tok())
    for p in model.parameters():
        p.requires_grad_(False)

    def encode(texts):                                      # frozen backbone, mean-pooled (no projection)
        with torch.no_grad():
            dev = next(model.parameters()).device
            rows = [[enc.tok.bos_id] + enc.tok.encode(t)[:63] for t in texts]
            L = max(map(len, rows))
            ids = torch.full((len(rows), L), enc.tok.pad_id, dtype=torch.long)
            for i, r in enumerate(rows):
                ids[i, :len(r)] = torch.tensor(r)
            h = model(ids.to(dev), return_hidden=True)["hidden"].float()
            m = (ids.to(dev) != enc.tok.pad_id).float().unsqueeze(-1)
            return ((h * m).sum(1) / m.sum(1)).cpu()
    cm, ev = CC.train_concepts(encode, model.cfg.d_model, steps=steps)
    out = C.CKPT_DIR / f"{size}_concepts"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": cm.state_dict(), "base": str(ck), "eval": ev}, out / "concepts.pt")
    log(f"concept engine (synthetic concept world, frozen {ck}): {ev}")


@train_app.command("causal")
def train_causal_cmd(size: str = "nano", checkpoint: Optional[Path] = None, steps: int = 100, device: str = "auto"):
    """RLVR on the causal environments only (invented variables: reasoning, not memorised facts)."""
    from krishna.training.preference import train_rlvr
    from krishna.training.reasoning_envs import CAUSAL
    ck = checkpoint or _ckpt_for(size)
    log(json.dumps(train_rlvr(ck, _tok(), _device(device), steps=steps, domains=CAUSAL, log=log), indent=1,
                   default=str)[:2000])


@train_app.command("world-model")
def train_world_model_cmd(grid: int = 6, envs: int = 400, epochs: int = 15, eval_maps: int = 40):
    """Grid-world neural world model: k-step prediction on unseen maps + goal-agent success (real env verified)."""
    import torch
    from krishna.brain import world_model as W
    m = W.train_world_model(W.collect(envs, 25, grid), n=grid, epochs=epochs)
    acc = W.rollout_accuracy(m, eval_maps, 5, grid)
    solved = total = 0
    for s in range(eval_maps):
        env = W.GridWorld(grid, seed=90_000 + s)
        if env.reachable():
            total += 1
            solved += W.GoalAgent(m).solve(env)["solved"]
    out = C.CKPT_DIR / "world_model.pt"
    torch.save({"state": m.state_dict(), "grid": grid, "eval": acc}, out)
    log(f"open-loop prediction accuracy by step on unseen maps: {acc['step_acc']} (uncertainty {acc['uncertainty']})\n"
        f"goal agent: {solved}/{total} unseen solvable maps solved -> {out}")


kg_app = typer.Typer(no_args_is_help=True, help="Neural knowledge graph (provenance-tracked triples, GNNs)")
app.add_typer(kg_app, name="kg")
KG_DB = C.ROOT / "knowledge_graph.sqlite"


@kg_app.command("extract")
def kg_extract(file: Path, verified: bool = typer.Option(False, help="mark as verified (trusted source only)")):
    """Pattern-based triple extraction from a text file; each triple keeps its sentence as provenance."""
    from krishna.brain.graph import KnowledgeGraph, extract_triples
    kg = KnowledgeGraph(KG_DB)
    ts = extract_triples(file.read_text(encoding="utf-8", errors="replace"))
    for s, p, o, sent in ts:
        kg.add(s, p, o, f"{file.name}: {sent[:200]}", verified)
    log(f"{len(ts)} triples from {file} ({'verified' if verified else 'unverified hypotheses'}) -> {KG_DB}")


@kg_app.command("path")
def kg_path(start: str, goal: str, hops: int = 3):
    """Shortest verified multi-hop paths with provenance."""
    from rich.markup import escape
    from krishna.brain.graph import KnowledgeGraph, multi_hop
    paths = multi_hop(KnowledgeGraph(KG_DB), start, goal, hops)
    if not paths:
        log("no verified path found")
    for p in paths:
        log(" -> ".join(f"{s} [{r}] {o}" for s, r, o, _ in p))
        for *_, src in p:
            log(f"   [dim]{escape(src)}[/dim]")


@kg_app.command("train")
def kg_train(kind: str = typer.Option("rgcn", help="rgcn | gcn | gat"), families: int = 60, epochs: int = 300):
    """Link prediction on the synthetic family KG: held-out grandparent edges need multi-hop composition."""
    from krishna.brain import graph as G
    ents, rels, train, test = G.family_graph(families, seed=0)
    m = G.train_link_prediction(train, len(ents), len(rels), epochs=epochs, kind=kind)
    r = G.link_prediction_metrics(m, test, set(train) | set(test), len(ents))
    chance = sum(1 / k for k in range(1, len(ents) + 1)) / len(ents)
    log(f"{kind}: filtered MRR {r['mrr']} (chance {chance:.4f}), Hits@1 {r['hits@1']}, Hits@3 {r['hits@3']} "
        f"on {r['n']} held-out composed edges")


@app.command()
def voice(file: Optional[Path] = typer.Option(None, help="16-bit PCM WAV to process"), respond: bool = True):
    """Voice pipeline: from-scratch VAD on a WAV, optional PRETRAINED transcription, then FriendLM's reply."""
    from krishna.brain import voice as A
    comps = A.available_components()
    log("optional components: " + ", ".join(f"{k} {'yes' if v else 'no'} ({A.OPTIONAL[k]})" for k, v in comps.items()))
    if file is None:
        return
    x, sr = A.read_wav(file)
    segs = A.EnergyVAD(sr).segments(x)
    log(f"{file}: {len(x) / sr:.1f}s, speech segments (from-scratch VAD): {[(round(a / sr, 2), round(b / sr, 2)) for a, b in segs]}")
    tr = A.transcribe(file)
    log(tr)
    if respond and "text" in tr and tr["text"]:
        from krishna.engine import KrishnaEngine
        log(f"[bold]friendlm ›[/bold] {KrishnaEngine(online=False).respond(tr['text']).text}")


vision_app = typer.Typer(no_args_is_help=True, help="Optional visual processing (random-init encoders)")
app.add_typer(vision_app, name="vision")


@vision_app.command("train-clip")
def vision_train_clip(data: Path = typer.Argument(..., help='JSONL of {"image": path, "text": caption}'),
                      size: str = "nano", checkpoint: Optional[Path] = None, steps: int = 300, img: int = 64,
                      encoder: str = "vit", device: str = "auto"):
    """Image-text alignment: random-init ViT/CNN vs the frozen FriendLM text embedding; held-out retrieval acc."""
    import random as _r
    import torch
    from krishna.brain import vision as V
    from krishna.brain.semantic import SemanticEncoder
    from krishna.model.friendlm import FriendLM
    rows = [json.loads(l) for l in data.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) < 10:
        raise typer.BadParameter("need at least 10 image-caption pairs")
    _r.Random(0).shuffle(rows)
    n_te = max(2, len(rows) // 10)
    te, tr = rows[:n_te], rows[n_te:]
    dev = _device(device)
    model, _ = FriendLM.load(checkpoint or _ckpt_for(size, ("sft", "memory", "pretrain")), dev)
    txt = SemanticEncoder(model, _tok(), dim=128).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    vis = (V.ViTEncoder(img, 8, 128, 4) if encoder == "vit" else V.CNNEncoder(128)).to(dev)
    load = lambda rs: torch.stack([V.read_image(data.parent / r["image"], img) for r in rs]).to(dev)  # noqa: E731
    opt = torch.optim.AdamW(list(vis.parameters()) + list(txt.proj.parameters()), lr=3e-4)
    rng = _r.Random(0)
    for step in range(steps):
        b = [tr[rng.randrange(len(tr))] for _ in range(min(16, len(tr)))]
        loss = V.clip_loss(vis(load(b))[:, 0], txt([r["text"] for r in b]))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        sim = torch.nn.functional.normalize(vis(load(te))[:, 0], dim=-1) @ txt([r["text"] for r in te]).T
    acc = float((sim.argmax(1) == torch.arange(len(te), device=dev)).float().mean())
    torch.save({"vision": vis.state_dict(), "text_proj": txt.proj.state_dict(), "encoder": encoder, "img": img},
               C.CKPT_DIR / "vision_clip.pt")
    log(f"held-out image->text retrieval acc@1 {acc:.1%} on {len(te)} pairs (chance {1 / len(te):.1%})")


@app.command()
def benchmark(checkpoint: Optional[Path] = None, size: str = "nano", prompts: int = 5, max_tokens: int = 64,
              device: str = "auto"):
    """Measured inference: time-to-first-token, tokens/s, peak VRAM for a checkpoint (greedy)."""
    import torch
    from krishna.inference.generate import GenConfig, generate
    from krishna.model.friendlm import FriendLM
    from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX
    tok, dev = _tok(), _device(device)
    ck = checkpoint or _ckpt_for(size, ("hcce", "brain", "memory", "sft", "pretrain"))
    model, _ = FriendLM.load(ck, dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    qs = ["hello, how are you?", "what is a list in python?", "tell me a short story", "why is the sky blue?",
          "what is 12 plus 7?"][:prompts]
    rows = []
    for q in qs:
        ids, _ = tok.encode_chat([{"role": "user", "content": q}], task="friendly", system=SYSTEM_PROMPT,
                                 add_generation_prompt=True)
        _, st = generate(model, ids, {tok.end_turn_id, tok.eos_id},
                         GenConfig(max_new_tokens=max_tokens, temperature=0.0, min_new_tokens=max_tokens),
                         TASK_INDEX["friendly"])
        rows.append(st)
    t = Table(title=f"benchmark · {ck} · {dev}")
    for c in ("prompt", "TTFT ms", "tokens", "tok/s"):
        t.add_column(c)
    for q, st in zip(qs, rows):
        t.add_row(q, f"{st['ttft_s'] * 1000:.1f}", str(st["tokens"]), f"{st['tok_per_s']:.1f}")
    log(t)
    if dev.type == "cuda":
        log(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.3f} GB")


# ---------------------------------------------------------------- CCRL (context-aware contrastive response learning)
@train_app.command("contrastive-response")
def train_contrastive_response(size: str = "knb-tiny", checkpoint: Optional[Path] = None, steps: int = 2000,
                               batch: int = 8, k: int = typer.Option(4, help="negatives per context"),
                               seq: int = 256, lr: float = 5e-5, tau: float = 0.1,
                               lam: float = typer.Option(1.0, help="weight of the contrastive term"),
                               eval_every: int = 250, eval_n: int = 150,
                               max_lm_regress: float = typer.Option(0.05, help="reject if held-out LM loss rises more"),
                               neg_mix: str = typer.Option("original", help="negatives: 'original' (other dialogues "
                                                           "only), 'default', or 'type=w,...' with types context_swap,"
                                                           " emotion_contradict, entity_sub, related_wrong, multi_turn "
                                                           "(the dialogue's own earlier reply: anti history-copying), "
                                                           "generic"),
                               loss: str = typer.Option("infonce", help="infonce | margin | both"),
                               margin: float = 0.2, device: str = "auto"):
    """CCRL: joint LM + InfoNCE on the model's own reply likelihood, so replies must depend on the message.
    Starts from the SFT checkpoint, never overwrites it; writes {size}_ccrl/best.pt only if the gate passes."""
    from krishna.training.ccrl import parse_neg_mix, train_ccrl
    try:
        mix = parse_neg_mix(neg_mix)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--neg-mix")
    if loss not in ("infonce", "margin", "both"):
        raise typer.BadParameter("choose infonce, margin or both", param_hint="--loss")
    ck = checkpoint or _ckpt_for(size, ("sft",))
    log(f"init {ck} · negatives {mix or 'original'} · loss {loss} · lam {lam} · lr {lr}")
    res = train_ccrl(ck, _tok(), _device(device), C.CKPT_DIR / f"{size}_ccrl", steps=steps, batch=batch, k=k,
                     seq=seq, lr=lr, tau=tau, lam=lam, eval_every=eval_every, eval_n=eval_n,
                     max_lm_regress=max_lm_regress, log=log, neg_mix=mix, loss=loss, margin=margin)
    log(f"before {res['before']}\nbest   {res['best']}\naccepted: {res['accepted']}")


@eval_app.command("context-sensitivity")
def eval_context_sensitivity(size: str = "knb-tiny", checkpoint: Optional[Path] = None, n: int = 200,
                             k: int = 10, seq: int = 256, split: str = "val", device: str = "auto"):
    """Does the reply depend on the message? rank@1 among k replies, shuffled-context gain, generic-reply wins."""
    from krishna.model.friendlm import FriendLM
    from krishna.training.ccrl import evaluate_context_sensitivity
    dev = _device(device)
    cks = [checkpoint] if checkpoint else [p for st in ("sft", "memory", "ccrl")
                                           if (p := C.CKPT_DIR / f"{size}_{st}" / "best.pt").exists()]
    t = Table(title=f"context sensitivity ({split}, n={n}, k={k})")
    for c in ("checkpoint", "rank@1", "MRR", "chance", "ctx gain", "gain>0", "generic beats true",
              "own prev reply beats true", "LM loss"):
        t.add_column(c)
    for ck in cks:
        model, _ = FriendLM.load(ck, dev)
        r = evaluate_context_sensitivity(model, _tok(), dev, split=split, n=n, k=k, seq=seq)
        pc = r.get("prev_copy_beats_true")
        t.add_row(ck.parent.name, f"{r.get('rank1', 0):.2f}", f"{r.get('mrr', 0):.2f}", f"{r.get('chance', 0):.2f}",
                  f"{r.get('ctx_gain', 0):+.3f}", f"{r.get('ctx_gain_pos_frac', 0):.0%}",
                  f"{r.get('generic_beats_true', 0):.0%}",
                  f"{pc:.0%} (n={r.get('n_prev', 0)})" if pc is not None else "-", f"{r.get('lm_loss_true_reply', 0):.3f}")
        del model
    log(t)
