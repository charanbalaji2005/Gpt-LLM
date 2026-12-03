"""Auto-learn: gated, unattended SFT continuation while the laptop is on and charging.

One CYCLE (started by Windows Task Scheduler at log-on, see scripts/autolearn_task.ps1):

  1. guards      single instance (lock file) · AC power · no other FriendLM train/tokenizer/dataset/download job ·
                 enough free disk · a readable incumbent checkpoint
  2. incumbent   {size}_autosft/best.pt if it exists and is readable, else {size}_sft/best.pt.
                 NEITHER is ever modified by training.
  3. train       a bounded SFT chunk FROM the incumbent, in a separate process, into {size}_autosft_candidate/.
                 New seed per cycle (different samples each time); group-balanced mix; watchdog stops it on
                 battery or when another FriendLM job starts (the candidate is then discarded).
  4. evaluate    the fixed conversation gate (krishna.evaluation.conversation_eval) on the candidate; the
                 incumbent's evaluation is cached per (path, size, mtime).
  5. decide      promote only if: the candidate passes every mechanics check (stop-token, artifacts, loops,
                 code leak), passes at least as many gate checks as the incumbent, and its quality score
                 (mean of the gated conversation categories and friendly rank@1) is higher by >= min_gain.
  6. promote     copy the candidate into {size}_autosft/ (tmp + replace, atomic); the previous promoted model
                 goes to {size}_autosft/history/<time>/ (last 3 kept). {size}_sft/ is never touched.

Every cycle appends its measured numbers and decision to experiments/autolearn/history.jsonl and a one-line
status to logs/autolearn.status. Nothing is promoted on a guess: no evaluation -> no promotion.

    python -m krishna.training.autolearn cycle --size knb-tiny          # what the scheduled task runs
    python -m krishna.training.autolearn status
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from krishna.config import CKPT_DIR, PROCESSED_DIR, ROOT

LOG_DIR = ROOT / "logs"
HIST_DIR = ROOT / "experiments" / "autolearn"
STATE = LOG_DIR / "autolearn_state.json"
LOCK = LOG_DIR / "autolearn.lock"
STATUS = LOG_DIR / "autolearn.status"
# Shares measured as better balanced for knb-tiny on 2026-12-04 (conversation was 0.21 epochs, reasoning 5.7,
# emotional 6.5 with the defaults); see the SFT mix table printed at the start of every chunk.
DEFAULT_GROUPS = "conversation=0.40,information=0.16,code=0.16,math=0.15,reasoning=0.08,emotional=0.05"
MECHANICS = ("first_token_stop_prob", "artifact_rate", "loop_rate", "code_leak_rate")
OTHER_JOB = re.compile(r"(friendlm(\.exe)?\"?|krishna\.cli)\s+(train|tokenizer|dataset)\b|hf_download\.py|"
                       r"download_extra_datasets\.py|build_cognitive_data\.py|build_cross_task\.py", re.I)


@dataclass
class Config:
    size: str = "knb-tiny"
    steps: int = 4000                 # ~40 min on the RTX 4050 at 16x2x512 (measured ~107 steps/min)
    lr: float = 1e-4                  # continuation: below the 3e-4 used from pretrain
    batch: int = 16
    accum: int = 2
    seq: int = 512
    groups: str = DEFAULT_GROUPS
    min_gain: float = 0.02            # quality score must improve by this much (evaluation noise margin)
    min_free_gb: float = 4.0
    train_timeout_min: float = 120.0
    keep_history: int = 3
    ranking_n: int = 200
    samples: int = 3
    python: str = sys.executable
    extra: dict = field(default_factory=dict)


# ====================================================================== guards
def on_ac_power() -> bool | None:
    """True on charger, False on battery, None if unknown (desktop / non-Windows -> treated as allowed)."""
    if os.name != "nt":
        return None
    import ctypes

    class _SPS(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                    ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    s = _SPS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return None
    return {1: True, 0: False}.get(s.ACLineStatus)


def other_jobs(exclude: set[int] | None = None) -> list[tuple[int, str]]:
    """Running FriendLM training / tokenizer / dataset / download processes (not ours)."""
    exclude = exclude or set()
    try:
        import psutil
    except ImportError:
        return []
    me = {os.getpid(), *(p.pid for p in psutil.Process().children(recursive=True))} | exclude
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
        except Exception:
            continue
        if p.info["pid"] not in me and OTHER_JOB.search(cmd):
            out.append((p.info["pid"], cmd[:160]))
    return out


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def checkpoint_ok(p: Path) -> bool:
    import zipfile
    if not p.exists():
        return False
    try:
        with zipfile.ZipFile(p) as z:
            return len(z.namelist()) > 0
    except Exception:
        return False


def acquire_lock() -> bool:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text().strip() or 0)
            import psutil
            if pid and psutil.pid_exists(pid):
                return False
        except Exception:
            pass
    LOCK.write_text(str(os.getpid()))
    return True


def release_lock() -> None:
    try:
        if LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()):
            LOCK.unlink()
    except OSError:
        pass


# ====================================================================== decision
def quality(result: dict) -> float:
    """Scalar used to compare checkpoints: mean of the GATED conversation categories and friendly rank@1."""
    from krishna.evaluation.conversation_eval import GATE
    cp = result["suite"]["category_pass"]
    cats = [cp.get(c, 0.0) for c in GATE["suite_pass_min"]]
    rank = result["ranking"].get("friendly", {}).get("acc@1", 0.0)
    return round(0.5 * sum(cats) / max(1, len(cats)) + 0.5 * rank, 4)


def decide(cand: dict, inc: dict | None, min_gain: float) -> tuple[bool, str]:
    checks = cand["gate"]["checks"]
    bad = [m for m in MECHANICS if not checks.get(m, False)]
    if bad:
        return False, f"candidate fails mechanics: {', '.join(bad)}"
    if inc is None:
        return False, "no incumbent evaluation"
    n_c = sum(cand["gate"]["checks"].values())
    n_i = sum(inc["gate"]["checks"].values())
    if n_c < n_i:
        return False, f"candidate passes fewer gate checks ({n_c} < {n_i})"
    q_c, q_i = quality(cand), quality(inc)
    if q_c < q_i + min_gain:
        return False, f"quality {q_c:.4f} not >= incumbent {q_i:.4f} + {min_gain}"
    return True, f"quality {q_c:.4f} > {q_i:.4f} (+{q_c - q_i:.4f}); gate checks {n_c} >= {n_i}"


# ====================================================================== paths / state
def incumbent(size: str) -> Path | None:
    for p in (CKPT_DIR / f"{size}_autosft" / "best.pt", CKPT_DIR / f"{size}_sft" / "best.pt"):
        if checkpoint_ok(p):
            return p
    return None


def _key(p: Path) -> str:
    st = p.stat()
    return f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {"cycles": 0, "evals": {}}


def save_state(s: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1), encoding="utf-8")
    os.replace(tmp, STATE)


def promote(cand_dir: Path, size: str, keep: int = 3) -> Path:
    """Atomic promotion into {size}_autosft/; the previous promoted model is archived (last `keep` kept)."""
    dst = CKPT_DIR / f"{size}_autosft"
    dst.mkdir(parents=True, exist_ok=True)
    files = [f for f in ("best.pt", "best.safetensors", "best.json") if (cand_dir / f).exists()]
    if (dst / "best.pt").exists():
        arch = dst / "history" / time.strftime("%Y%m%d_%H%M%S")
        arch.mkdir(parents=True, exist_ok=True)
        for f in files:
            if (dst / f).exists():
                shutil.copy2(dst / f, arch / f)
        olds = sorted((dst / "history").iterdir())
        for old in olds[:-keep] if keep else olds:
            shutil.rmtree(old, ignore_errors=True)
    for f in files:                                       # copy to tmp in the SAME dir, then atomic replace
        tmp = dst / (f + ".tmp")
        shutil.copy2(cand_dir / f, tmp)
        os.replace(tmp, dst / f)
    return dst / "best.pt"


def record(entry: dict) -> None:
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    with open(HIST_DIR / "history.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {entry.get('outcome')}: {entry.get('reason', '')}\n")


# ====================================================================== subprocess steps
def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        import psutil
        p = psutil.Process(proc.pid)
        for c in p.children(recursive=True):
            c.kill()
        p.kill()
    except Exception:
        proc.kill()


def run_watched(cmd: list[str], log_path: Path, timeout_min: float, poll_s: float = 30.0) -> tuple[int | None, str]:
    """Run a child process; stop it (and its children) on battery, on another FriendLM job, or on timeout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
        t0 = time.time()
        while True:
            try:
                rc = proc.wait(timeout=poll_s)
                return rc, "finished"
            except subprocess.TimeoutExpired:
                pass
            if on_ac_power() is False:
                _kill_tree(proc)
                return None, "stopped: on battery"
            others = other_jobs({proc.pid})
            if others:
                _kill_tree(proc)
                return None, f"stopped: another FriendLM job started (pid {others[0][0]})"
            if time.time() - t0 > timeout_min * 60:
                _kill_tree(proc)
                return None, f"stopped: exceeded {timeout_min:.0f} min"


def train_chunk(init: str, out_dir: str, size: str, steps: int, lr: float, batch: int, accum: int, seq: int,
                seed: int, groups: str) -> None:
    """The SFT chunk (runs in its own process): same data, sampler and trainer as `friendlm train sft`."""
    import torch
    from krishna.config import TrainConfig
    from krishna.model.friendlm import FriendLM
    from krishna.tokenizer.bpe import KrishnaTokenizer
    from krishna.training.data import ChatDataset, parse_group_weights
    from krishna.training.trainer import Trainer, pick_device, set_seed
    dev = pick_device("auto")
    tok = KrishnaTokenizer.load()
    model, extra = FriendLM.load(Path(init), dev)
    fp = extra.get("tokenizer_fp")
    if model.cfg.vocab_size != tok.vocab_size or (fp and tok.fingerprint and fp != tok.fingerprint):
        raise SystemExit(f"{init} does not match the current tokenizer: retrain the base model first")
    tc = TrainConfig(batch_size=batch, grad_accum=accum, lr=lr, min_lr=lr / 10, warmup_steps=max(10, steps // 20),
                     max_steps=steps, seq_len=seq, eval_every=max(25, steps // 10), save_every=max(50, steps // 5),
                     seed=seed)
    set_seed(seed)
    tr_ds = ChatDataset(tok, "train", seq)
    try:
        va_ds = ChatDataset(tok, "val", seq)
    except ValueError:
        va_ds = None
    weights = tr_ds.group_balanced_weights(parse_group_weights(groups))
    rep = tr_ds.group_mix_report(weights, steps * batch * accum)
    print("SFT mix:", json.dumps({k: {kk: v[kk] for kk in ("records", "draw_share", "token_share",
                                                             "expected_epochs") if kk in v} for k, v in rep.items()}),
          flush=True)
    tc.extra["mix"] = {"mode": "groups", "groups": groups, "report": rep, "autolearn_init": init}
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    Trainer(model, tc, "sft", dev, out_dir=out).fit(tr_ds, va_ds, weights, log=print)
    if torch.cuda.is_available():
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)


def evaluate_to(path: str, out_json: str, ranking_n: int, samples: int) -> None:
    from krishna.evaluation.conversation_eval import evaluate_checkpoint
    r = evaluate_checkpoint(Path(path), "auto", ranking_n, samples, log=print)
    Path(out_json).write_text(json.dumps({k: v for k, v in r.items() if k != "_paths"} | {"_paths": r["_paths"]},
                                         ensure_ascii=False), encoding="utf-8")


def _evaluate(path: Path, cfg: Config, tag: str) -> tuple[dict | None, str]:
    out = LOG_DIR / f"autolearn_eval_{tag}.json"
    out.unlink(missing_ok=True)
    rc, why = run_watched([cfg.python, "-m", "krishna.training.autolearn", "_evaluate", str(path), str(out),
                           str(cfg.ranking_n), str(cfg.samples)], LOG_DIR / f"autolearn_eval_{tag}.log", 45.0)
    if rc != 0 or not out.exists():
        return None, why if rc is None else f"evaluation exit {rc}"
    return json.loads(out.read_text(encoding="utf-8")), "ok"


# ====================================================================== one cycle
def cycle(cfg: Config) -> dict:
    t0 = time.time()
    entry: dict = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "config": {k: v for k, v in asdict(cfg).items()
                                                                          if k not in ("python", "extra")}}

    def done(outcome: str, reason: str, **kw) -> dict:
        entry.update(outcome=outcome, reason=reason, minutes=round((time.time() - t0) / 60, 1), **kw)
        record(entry)
        return entry

    if not acquire_lock():
        return done("skipped", "another auto-learn cycle is running")
    try:
        if on_ac_power() is False:
            return done("skipped", "on battery")
        others = other_jobs()
        if others:
            return done("skipped", f"another FriendLM job is running (pid {others[0][0]}): {others[0][1][:80]}")
        if (PROCESSED_DIR.parent / "processed.staging").exists() or not (PROCESSED_DIR / "train").exists():
            return done("skipped", "processed data missing or being rebuilt")
        if free_gb(CKPT_DIR) < cfg.min_free_gb:
            return done("skipped", f"only {free_gb(CKPT_DIR):.1f} GB free (< {cfg.min_free_gb})")
        inc = incumbent(cfg.size)
        if inc is None:
            return done("skipped", f"no readable {cfg.size}_autosft or {cfg.size}_sft checkpoint")
        entry["incumbent"] = str(inc)
        state = load_state()
        state["cycles"] = state.get("cycles", 0) + 1
        seed = 1000 + state["cycles"]
        save_state(state)
        cand_dir = CKPT_DIR / f"{cfg.size}_autosft_candidate"
        rc, why = run_watched([cfg.python, "-m", "krishna.training.autolearn", "_train", str(inc), str(cand_dir),
                               cfg.size, str(cfg.steps), str(cfg.lr), str(cfg.batch), str(cfg.accum), str(cfg.seq),
                               str(seed), cfg.groups], LOG_DIR / "autolearn_train.log", cfg.train_timeout_min)
        entry.update(seed=seed, train=why)
        if rc != 0:
            return done("aborted", why if rc is None else f"training exit {rc} (logs/autolearn_train.log)")
        cand = cand_dir / "best.pt"
        if not checkpoint_ok(cand):
            return done("aborted", "training produced no readable best.pt")
        key = _key(inc)
        inc_res = state.get("evals", {}).get(key)
        if inc_res is None:
            inc_res, why = _evaluate(inc, cfg, "incumbent")
            if inc_res is None:
                return done("aborted", f"incumbent evaluation: {why}")
            state = load_state()
            state.setdefault("evals", {})[key] = inc_res
            save_state(state)
        cand_res, why = _evaluate(cand, cfg, "candidate")
        if cand_res is None:
            return done("aborted", f"candidate evaluation: {why}")
        ok, reason = decide(cand_res, inc_res, cfg.min_gain)
        summary = lambda r: {"quality": quality(r), "gate_passed": r["gate"]["passed"],  # noqa: E731
                             "gate_checks": sum(r["gate"]["checks"].values()),
                             "category_pass": r["suite"]["category_pass"],
                             "rank1_friendly": r["ranking"].get("friendly", {}).get("acc@1"),
                             "report": r.get("_paths", [None, None])[-1]}
        entry.update(incumbent_eval=summary(inc_res), candidate_eval=summary(cand_res))
        if ok:
            new = promote(cand_dir, cfg.size, cfg.keep_history)
            state = load_state()
            state.setdefault("evals", {})[_key(new)] = cand_res
            save_state(state)
            return done("promoted", reason, promoted=str(new))
        return done("rejected", reason)
    finally:
        release_lock()


def status(n: int = 10) -> str:
    lines = []
    p = HIST_DIR / "history.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines()[-n:]:
            e = json.loads(ln)
            q = e.get("candidate_eval", {}).get("quality")
            lines.append(f"{e['time']}  {e['outcome']:9s} {e.get('minutes', 0):5.1f} min  "
                         f"{'q=' + str(q) + '  ' if q is not None else ''}{e.get('reason', '')}")
    return "\n".join(lines) or "no auto-learn cycles recorded yet"


def main(argv: list[str] | None = None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if a and a[0] == "_train":
        train_chunk(a[1], a[2], a[3], int(a[4]), float(a[5]), int(a[6]), int(a[7]), int(a[8]), int(a[9]), a[10])
        return 0
    if a and a[0] == "_evaluate":
        evaluate_to(a[1], a[2], int(a[3]), int(a[4]))
        return 0
    ap = argparse.ArgumentParser(prog="python -m krishna.training.autolearn")
    ap.add_argument("command", choices=["cycle", "status"])
    for f, v in asdict(Config()).items():
        if f not in ("python", "extra"):
            ap.add_argument("--" + f.replace("_", "-"), type=type(v), default=v)
    ns = ap.parse_args(a)
    if ns.command == "status":
        print(status())
        return 0
    cfg = Config(**{k: v for k, v in vars(ns).items() if k != "command"})
    e = cycle(cfg)
    print(json.dumps(e, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
