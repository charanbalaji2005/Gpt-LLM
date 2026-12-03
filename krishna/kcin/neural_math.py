"""KCIN neural arithmetic: the language model itself answers arithmetic, no tool, no SymPy (spec 5 / 8).

Status (be precise about what this file is):
  IMPLEMENTED  curriculum generator with exact labels (Python int / fractions.Fraction), digit-spacing pre-step,
               place-value embeddings, NAC / NALU layers, right-to-left GRU arithmetic head, curriculum
               fine-tuning with a validation gate, model-only evaluation (per op x digit length, OOD digits,
               unseen operator combinations), standalone NAC/NALU extrapolation experiment.
  TESTED       tests/test_kcin_neural_math.py on tiny CPU models (2 layers, d_model 64): label correctness,
               held-out disjointness, gradient reaches backbone.blocks[0], gate never overwrites the init
               checkpoint, NAC learns addition and extrapolates (synthetic vectors only).
  NOT TRAINED  no knb-* checkpoint has been fine-tuned with this yet; no accuracy numbers exist for the real model.
               Run `train_neural_math("knb-tiny", ...)` then `evaluate_neural_math(...)` to get them.

Design
------
1. Digit spacing. The project BPE merges digit runs irregularly ('12345' -> '12','3','45'; '62' -> ' 6','2'),
   so place value is invisible to the model. `digit_space` rewrites every number into single digits
   ('27 + 35' -> '2 7 + 3 5'); the byte-level pre-tokenizer then emits exactly one token per digit ('2',' 7').
   The SAME function is applied to training text and to evaluation prompts; answers are compared after
   `undigit_space`.
2. Place-value embeddings. `NeuralMath.pv_emb` is a learned embedding indexed by 1 + position-from-right inside
   a digit run, ADDED to the token embedding of every digit in the PROMPT (via a forward hook on
   backbone.tok_emb, so FriendLM's own forward/KV-cache/generation code is reused unchanged). It is zero-
   initialised (identity at start). Digits the model is generating get no place-value id: their position from
   the right is not known yet, and computing it would leak future tokens.
3. Arithmetic head (`ArithmeticHead`), reads the backbone's FINAL hidden states of the operand digits:
     probe     Linear(d,10) on each operand digit state -> digit CE (gradient straight into the backbone)
     NAC       per-op NAC over the probe's expected digit values [va_j, vb_j] (learns [1,1] / [1,-1])
     GRU       GRUCell over columns j = 0..n-1 RIGHT-TO-LEFT; its state is the carry/borrow; emits the result
               digit of column j (10's-complement digits for subtraction) and the final borrow = sign
     NALU      on the reconstructed operand values (A, B) for multiplication -> log-magnitude loss (the
               multiplicative path of NALU is exp(W log|x|), exactly what a product needs)
   The head is column-local, so its digit loss is used for + and - only; * gets probe + NALU magnitude.
   It is an AUXILIARY teacher for the shared backbone and a diagnostic (`head_predict`); the answer the user
   sees always comes from the LM's own greedy decode.
4. Objective per batch:  L = L_LM(math chat replies [+ carry scratchpad] + replayed SFT replies)
                             + aux_weight * L_head.
   Chat formatting goes through training.data.fit_chat, exactly as SFT / CCRL do.
5. Gate: save checkpoints/<size>_neural_math/best.pt (+ neural_math.pt for the place-value/head weights) only
   if held-out in-distribution exact-match (greedy, model only) beats the start AND the best so far, AND the
   held-out SFT reply LM loss rises by at most `max_lm_regress` (relative). The init checkpoint is never written.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from krishna.config import CKPT_DIR, TASKS

OPS = ["add", "sub", "mul", "div", "frac", "pct", "cmp", "multi", "word"]
HEAD_OPS = {"add": 0, "sub": 1, "mul": 2}
MULTI_OPS = ["+", "-", "*"]
# operator pairs for 3-operand expressions that are NEVER generated for training (compositional OOD test)
HELDOUT_COMBOS = {("-", "*"), ("*", "+")}
TRAIN_COMBOS = [(a, b) for a in MULTI_OPS for b in MULTI_OPS if (a, b) not in HELDOUT_COMBOS]
NAMES = ["Asha", "Ravi", "Meera", "Arjun", "Kiran", "Divya", "Sanjay", "Lakshmi", "Vikram", "Priya"]
ITEMS = ["apples", "pencils", "marbles", "books", "stickers", "coins", "mangoes", "cards"]
MATH_TASK = "math"
_NUM = re.compile(r"\d+")
_SPACED = re.compile(r"(?<=\d) (?=\d)")


# ====================================================================== digit-level text
def digit_space(text: str) -> str:
    """'27 + 35 = 62' -> '2 7 + 3 5 = 6 2'. Applied consistently to train AND eval text.
    Caveat: two numbers separated only by a single space become ambiguous; the generator never does that."""
    return _NUM.sub(lambda m: " ".join(m.group()), text)


def undigit_space(text: str) -> str:
    """Inverse of digit_space: '6 2' -> '62'."""
    return _SPACED.sub("", text)


def normalize_answer(s: str) -> str:
    s = undigit_space(s.strip())
    s = s.rstrip(". ").strip()
    return re.sub(r"\s+", "", s)


def extract_answer(reply: str) -> str:
    """Text after the LAST 'A:' (the scratchpad may precede it), normalised."""
    i = reply.rfind("A:")
    return normalize_answer(reply[i + 2:] if i >= 0 else reply)


# ====================================================================== verified curriculum
@dataclass
class Problem:
    op: str
    digits: int
    question: str            # raw (not digit-spaced), e.g. "27 + 35 ="
    answer: str              # canonical raw answer, e.g. "62"
    value: object            # exact label (int / Fraction / str)
    operands: tuple = ()     # (a, b) for head ops
    scratch: str = ""        # optional process-supervision text (raw)
    meta: dict = field(default_factory=dict)

    def user_text(self) -> str:
        return digit_space(f"Q: {self.question}")

    def reply_text(self, scratchpad: bool = False) -> str:
        body = f"A: {self.answer}"
        if scratchpad and self.scratch:
            body = f"Work: {self.scratch} {body}"
        return digit_space(body)

    def messages(self, scratchpad: bool = False) -> list[dict]:
        return [{"role": "user", "content": self.user_text()},
                {"role": "assistant", "content": self.reply_text(scratchpad)}]

    @property
    def uid(self) -> str:
        return hashlib.sha1(f"{self.op}|{self.question}".encode()).hexdigest()


def is_heldout(p: Problem) -> bool:
    """Deterministic 10% split by question hash: training never generates these exact questions."""
    return int(p.uid[:8], 16) % 10 == 0


def _n(r: random.Random, d: int) -> int:
    return r.randint(0, 9) if d <= 1 else r.randint(10 ** (d - 1), 10 ** d - 1)


def _frac_str(q: Fraction) -> str:
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def add_scratch(a: int, b: int) -> str:
    """Column addition right-to-left with carries, e.g. 27+35: '7 + 5 = 12 carry 1 ; 2 + 3 + 1 = 6 carry 0 .'"""
    da, db = str(a)[::-1], str(b)[::-1]
    c, parts = 0, []
    for j in range(max(len(da), len(db))):
        x = int(da[j]) if j < len(da) else 0
        y = int(db[j]) if j < len(db) else 0
        s = x + y + c
        parts.append(f"{x} + {y}" + (f" + {c}" if c else "") + f" = {s} carry {s // 10}")
        c = s // 10
    return " ; ".join(parts) + " ."


def sub_scratch(a: int, b: int) -> str:
    """Column subtraction with borrows of max(a,b) - min(a,b); the sign is stated first."""
    neg = a < b
    hi, lo = (b, a) if neg else (a, b)
    dh, dl = str(hi)[::-1], str(lo)[::-1]
    br, parts = 0, []
    for j in range(len(dh)):
        x = int(dh[j])
        y = int(dl[j]) if j < len(dl) else 0
        t = x - y - br
        nb = 1 if t < 0 else 0
        parts.append(f"{x} - {y}" + (f" - {br}" if br else "") + f" = {t + 10 * nb} borrow {nb}")
        br = nb
    head = f"{a} < {b} so negative ; " if neg else ""
    return head + " ; ".join(parts) + " ."


def mul_scratch(a: int, b: int) -> str:
    """Partial products of a by each digit of b (right-to-left), then their sum."""
    db = str(b)[::-1]
    parts = [f"{a} * {int(d)} * {10 ** j} = {a * int(d) * 10 ** j}" for j, d in enumerate(db)]
    return " ; ".join(parts) + f" ; sum = {a * b} ."


def eval_expr(nums: list[int], ops: list[str]) -> int:
    """Exact evaluation with standard precedence (* before + / -), left-associative. No eval(), no SymPy."""
    terms, signs = [nums[0]], []
    for o, v in zip(ops, nums[1:]):
        if o == "*":
            terms[-1] = terms[-1] * v
        else:
            signs.append(o)
            terms.append(v)
    out = terms[0]
    for o, t in zip(signs, terms[1:]):
        out = out + t if o == "+" else out - t
    return out


def make_problem(op: str, digits: int, rng: random.Random, combo: tuple | None = None) -> Problem:
    d = max(1, int(digits))
    r = rng
    if op == "add":
        a, b = _n(r, d), _n(r, d)
        return Problem(op, d, f"{a} + {b} =", str(a + b), a + b, (a, b), add_scratch(a, b))
    if op == "sub":
        a, b = _n(r, d), _n(r, d)
        return Problem(op, d, f"{a} - {b} =", str(a - b), a - b, (a, b), sub_scratch(a, b))
    if op == "mul":
        a, b = _n(r, d), _n(r, d)
        return Problem(op, d, f"{a} * {b} =", str(a * b), a * b, (a, b), mul_scratch(a, b) if b else "")
    if op == "div":
        a = _n(r, d)
        b = r.randint(2, max(2, 10 ** max(1, d // 2) - 1))
        q, rem = divmod(a, b)
        return Problem(op, d, f"{a} ÷ {b} = (quotient R remainder)", f"{q} R {rem}", (q, rem),
                       scratch=f"{b} * {q} = {b * q} ; {a} - {b * q} = {rem} .")
    if op == "frac":
        hi = max(3, 10 ** d - 1)
        b1, b2 = r.randint(2, hi), r.randint(2, hi)
        a1, a2 = r.randint(1, b1 - 1), r.randint(1, b2 - 1)
        sym = r.choice("+-")
        v = Fraction(a1, b1) + Fraction(a2, b2) if sym == "+" else Fraction(a1, b1) - Fraction(a2, b2)
        den = b1 * b2 // math.gcd(b1, b2)
        sc = f"common denominator {den} ; {a1 * den // b1} {sym} {a2 * den // b2} = " \
             f"{a1 * den // b1 + (1 if sym == '+' else -1) * (a2 * den // b2)} ; simplify ."
        return Problem(op, d, f"{a1}/{b1} {sym} {a2}/{b2} =", _frac_str(v), v, scratch=sc)
    if op == "pct":
        k = r.randint(1 if d == 1 else 10 ** (d - 1), 10 ** d - 1)
        m = r.randint(1, 20)
        base, p = 20 * k, 5 * m                     # (20k)(5m)/100 = k*m: always an integer
        return Problem(op, d, f"{p}% of {base} =", str(k * m), k * m,
                       scratch=f"{base} / 100 * {p} = {k * m} .")
    if op == "cmp":
        a = _n(r, d)
        b = a if r.random() < 0.15 else _n(r, d)
        if r.random() < 0.4 and d > 1:              # near misses: same length, one digit differs
            s = list(str(a))
            j = r.randrange(len(s))
            s[j] = str((int(s[j]) + r.randint(1, 9)) % 10) if j else str(r.randint(1, 9))
            b = int("".join(s))
        sym = "<" if a < b else (">" if a > b else "=")
        return Problem(op, d, f"compare {a} and {b}", f"{a} {sym} {b}", sym)
    if op == "multi":
        combo = combo or r.choice(TRAIN_COMBOS)
        nums = [_n(r, d) for _ in range(3)]
        v = eval_expr(nums, list(combo))
        return Problem(op, d, f"{nums[0]} {combo[0]} {nums[1]} {combo[1]} {nums[2]} =", str(v), v,
                       meta={"combo": tuple(combo)})
    if op == "word":
        name, item = r.choice(NAMES), r.choice(ITEMS)
        kind = r.choice(["add", "sub", "mul", "div"])
        a, b = max(1, _n(r, d)), max(1, _n(r, d))
        if kind == "add":
            q, v = f"{name} has {a} {item} and gets {b} more. How many {item} does {name} have now?", a + b
        elif kind == "sub":
            a, b = max(a, b), min(a, b)
            q, v = f"{name} has {a} {item} and gives away {b}. How many {item} are left?", a - b
        elif kind == "mul":
            q, v = f"{name} buys {a} boxes with {b} {item} in each box. How many {item} in total?", a * b
        else:
            b = r.randint(2, 9)
            q, v = f"{name} shares {a * b} {item} equally among {b} friends. How many does each friend get?", a
        return Problem(op, d, q, str(v), v, meta={"kind": kind})
    raise ValueError(f"unknown op {op}")


def sample_problem(op: str, digits: int, rng: random.Random, split: str = "train", combo=None,
                   tries: int = 200) -> Problem:
    """split='train' never returns a held-out question or a held-out combo; split='heldout' only held-out
    questions (falls back to any question when the space is too small to contain held-out ones)."""
    p = None
    for _ in range(tries):
        p = make_problem(op, digits, rng, combo)
        if split == "train" and not is_heldout(p) and p.meta.get("combo") not in HELDOUT_COMBOS:
            return p
        if split == "heldout" and is_heldout(p):
            return p
    if split == "train":
        raise RuntimeError(f"could not sample a training question for {op}/{digits}")
    return p


def heldout_suite(max_train_digits: int = 3, ood_digits: int = 2, n_per_cell: int = 20, seed: int = 7,
                  ops=OPS) -> dict[str, list[Problem]]:
    """Fixed evaluation sets, reported separately:
      in_dist   every op x digits 1..max_train_digits (held-out questions)
      ood_len   add/sub/mul/cmp with max_train_digits+1 .. +ood_digits digits (never trained)
      ood_combo 3-operand expressions using HELDOUT_COMBOS (never trained)"""
    r = random.Random(seed)
    out = {"in_dist": [], "ood_len": [], "ood_combo": []}
    for op in ops:
        for d in range(1, max_train_digits + 1):
            out["in_dist"] += [sample_problem(op, d, r, "heldout") for _ in range(n_per_cell)]
    for op in [o for o in ("add", "sub", "mul", "cmp") if o in ops]:
        for d in range(max_train_digits + 1, max_train_digits + 1 + ood_digits):
            out["ood_len"] += [make_problem(op, d, r) for _ in range(n_per_cell)]
    for combo in sorted(HELDOUT_COMBOS):
        for d in range(1, max_train_digits + 1):
            out["ood_combo"] += [make_problem("multi", d, r, combo) for _ in range(n_per_cell)]
    return out


# ====================================================================== NAC / NALU (Trask et al. 2018)
class NAC(nn.Module):
    """Neural Accumulator: y = x W^T with W = tanh(W_hat) * sigmoid(M_hat), biased towards {-1, 0, 1}."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W_hat = nn.Parameter(torch.empty(out_dim, in_dim))
        self.M_hat = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.xavier_uniform_(self.W_hat)
        nn.init.xavier_uniform_(self.M_hat)

    @property
    def W(self) -> torch.Tensor:
        return torch.tanh(self.W_hat) * torch.sigmoid(self.M_hat)

    def forward(self, x):
        return F.linear(x, self.W.to(x.dtype))


class NALU(nn.Module):
    """Neural Arithmetic Logic Unit: y = g * NAC(x) + (1 - g) * exp(NAC(log(|x| + eps))), g = sigmoid(G x)."""

    def __init__(self, in_dim: int, out_dim: int, eps: float = 1e-7):
        super().__init__()
        self.nac = NAC(in_dim, out_dim)           # shared W for both paths, as in the paper
        self.G = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.xavier_uniform_(self.G)
        self.eps = eps

    def forward(self, x):
        a = self.nac(x)
        g = torch.sigmoid(F.linear(x, self.G.to(x.dtype)))
        m = torch.exp(self.nac(torch.log(x.abs() + self.eps)).clamp(max=60.0))
        return g * a + (1 - g) * m


def run_nalu_experiment(op: str = "add", layer: str = "nac", in_dim: int = 4, steps: int = 3000,
                        lr: float = 0.05, train_range=(0.0, 10.0), test_range=(10.0, 100.0), n_train: int = 256,
                        n_test: int = 512, seed: int = 0, baseline: bool = True) -> dict:
    """Synthetic extrapolation test: y = x0 (op) x1, other inputs are distractors. Trains on train_range,
    reports relative error on held-in samples and on test_range (extrapolation), next to a ReLU MLP baseline.
    op in {add, sub, mul}; layer in {nac, nalu}. Pure synthetic vectors: says nothing about the LM."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    def data(n, lo, hi):
        x = lo + (hi - lo) * torch.rand(n, in_dim, generator=g)
        y = {"add": x[:, 0] + x[:, 1], "sub": x[:, 0] - x[:, 1], "mul": x[:, 0] * x[:, 1]}[op]
        return x, y[:, None]

    xtr, ytr = data(n_train, *train_range)
    xin, yin = data(n_test, *train_range)
    xex, yex = data(n_test, *test_range)

    def fit(model, lr_):
        opt = torch.optim.Adam(model.parameters(), lr=lr_)
        for _ in range(steps):
            opt.zero_grad()
            loss = F.mse_loss(model(xtr), ytr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            rel = lambda x, y: float(((model(x) - y).abs() / y.abs().clamp(min=1e-3)).mean())  # noqa: E731
            return {"train_mse": float(F.mse_loss(model(xtr), ytr)), "rel_err_interp": rel(xin, yin),
                    "rel_err_extrap": rel(xex, yex)}

    model = NAC(in_dim, 1) if layer == "nac" else NALU(in_dim, 1)
    res = {"op": op, "layer": layer, "train_range": list(train_range), "test_range": list(test_range),
           layer: fit(model, lr)}
    res["learned_W"] = [round(float(v), 4) for v in (model.W if layer == "nac" else model.nac.W).flatten()]
    if baseline:
        torch.manual_seed(seed)
        mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        res["mlp"] = fit(mlp, min(lr, 1e-2))
    return res


# ====================================================================== digit positions in token space
class DigitIndex:
    """Token id -> digit value (0-9), -2 for whitespace-only tokens (transparent inside a run), -1 otherwise."""

    def __init__(self, tok):
        specials = set(tok.special.values())
        self.val = torch.full((tok.vocab_size,), -1, dtype=torch.long)
        for i in range(tok.vocab_size):
            if i in specials:
                continue
            s = tok.decode([i])
            st = s.strip()
            if len(st) == 1 and st.isdigit() and st.isascii():
                self.val[i] = int(st)
            elif s and not st:
                self.val[i] = -2
        self.user_id = tok.special["<USER>"]
        self.end_turn_id = tok.special["<END_TURN>"]
        self.assistant_id = tok.special["<ASSISTANT>"]

    def runs(self, ids: list[int], start: int = 0, end: int | None = None) -> list[list[int]]:
        """Maximal digit runs (token positions, left to right) in ids[start:end]."""
        end = len(ids) if end is None else end
        out, cur = [], []
        for p in range(start, end):
            v = int(self.val[ids[p]]) if 0 <= ids[p] < len(self.val) else -1
            if v >= 0:
                cur.append(p)
            elif v == -2 and cur:
                continue
            elif cur:
                out.append(cur)
                cur = []
        if cur:
            out.append(cur)
        return out

    def prompt_end(self, ids: list[int]) -> int:
        """Position of the LAST <ASSISTANT> token: everything before it is prompt."""
        return max((p for p, t in enumerate(ids) if t == self.assistant_id), default=len(ids))

    def place_ids(self, ids: list[int], max_places: int) -> list[int]:
        """1 + position-from-right for prompt digits (capped), 0 elsewhere (incl. every reply token)."""
        pv = [0] * len(ids)
        for run in self.runs(ids, 0, self.prompt_end(ids)):
            for k, p in enumerate(run):
                pv[p] = min(len(run) - k, max_places)
        return pv

    def operand_positions(self, ids: list[int]) -> tuple[list[int], list[int]] | None:
        """First two digit runs of the LAST user turn (the operands of 'Q: a op b =')."""
        u = max((p for p, t in enumerate(ids) if t == self.user_id), default=-1)
        if u < 0:
            return None
        e = next((p for p in range(u, len(ids)) if ids[p] == self.end_turn_id), len(ids))
        rs = self.runs(ids, u, e)
        return (rs[0], rs[1]) if len(rs) >= 2 else None


# ====================================================================== neural modules
class ArithmeticHead(nn.Module):
    """Right-to-left GRU over digit columns of backbone hidden states (see module docstring, item 3)."""

    def __init__(self, d_model: int, hidden: int = 128):
        super().__init__()
        self.probe = nn.Linear(d_model, 10)
        self.proj = nn.Linear(d_model, hidden)
        self.op_emb = nn.Embedding(len(HEAD_OPS), hidden)
        self.nac = nn.ModuleList(NAC(2, 1) for _ in range(2))      # add, sub
        self.gru = nn.GRUCell(3 * hidden + 1, hidden)
        self.out_digit = nn.Linear(hidden, 10)
        self.out_sign = nn.Linear(hidden, 2)
        self.nalu = NALU(2, 1)
        self.register_buffer("digits", torch.arange(10, dtype=torch.float), persistent=False)

    def forward(self, hidden: torch.Tensor, batch: dict) -> dict:
        """hidden (B,T,d). batch: pos_a/pos_b (N,P) token positions per column (right-to-left, -1 = absent),
        row (N,) which sequence, op (N,), dig_a/dig_b (N,P) true operand digits (-100 pad),
        target (N,P) result digits (-100 = no loss), sign (N,), n_cols (N,), prod (N,) float |a*b|."""
        h = hidden.float()
        N, P = batch["pos_a"].shape
        rows = batch["row"][:, None].expand(N, P)

        def gather(pos):
            ok = (pos >= 0)
            hs = h[rows, pos.clamp(min=0)] * ok[..., None].float()
            return hs, ok

        ha, oka = gather(batch["pos_a"])
        hb, okb = gather(batch["pos_b"])
        la, lb = self.probe(ha), self.probe(hb)                          # (N,P,10)
        va = (la.softmax(-1) @ self.digits) * oka.float()               # expected digit value per column
        vb = (lb.softmax(-1) @ self.digits) * okb.float()
        op = batch["op"]
        z_op = self.op_emb(op)
        pa, pb = self.proj(ha) * oka[..., None].float(), self.proj(hb) * okb[..., None].float()
        state = torch.zeros(N, self.gru.hidden_size, device=h.device)
        dig_logits, states = [], []
        for j in range(P):
            col = torch.stack([va[:, j], vb[:, j]], -1)                  # (N,2)
            nac = torch.where(op == HEAD_OPS["sub"], self.nac[1](col)[:, 0], self.nac[0](col)[:, 0])
            state = self.gru(torch.cat([pa[:, j], pb[:, j], z_op, nac[:, None] / 10.0], -1), state)
            dig_logits.append(self.out_digit(state))
            states.append(state)
        dig_logits = torch.stack(dig_logits, 1)                          # (N,P,10)
        last = torch.stack(states, 1)[torch.arange(N, device=h.device), (batch["n_cols"] - 1).clamp(min=0)]
        sign_logits = self.out_sign(last)
        place = (10.0 ** torch.arange(P, device=h.device, dtype=torch.float))
        A, B = (va * place).sum(1), (vb * place).sum(1)
        mag = self.nalu(torch.stack([A, B], -1))[:, 0]
        return {"probe_a": la, "probe_b": lb, "digits": dig_logits, "sign": sign_logits, "mag": mag}

    def loss(self, out: dict, batch: dict, w_mag: float = 0.1) -> tuple[torch.Tensor, dict]:
        probe = 0.5 * (F.cross_entropy(out["probe_a"].reshape(-1, 10), batch["dig_a"].reshape(-1), ignore_index=-100)
                       + F.cross_entropy(out["probe_b"].reshape(-1, 10), batch["dig_b"].reshape(-1), ignore_index=-100))
        has_dig = (batch["target"] != -100).any()
        dig = F.cross_entropy(out["digits"].reshape(-1, 10), batch["target"].reshape(-1), ignore_index=-100) \
            if has_dig else out["digits"].sum() * 0.0
        sub = batch["op"] == HEAD_OPS["sub"]
        sign = F.cross_entropy(out["sign"][sub], batch["sign"][sub]) if sub.any() else out["sign"].sum() * 0.0
        mul = batch["op"] == HEAD_OPS["mul"]
        mag = (torch.log1p(out["mag"][mul].abs()) - torch.log1p(batch["prod"][mul])).pow(2).mean() \
            if mul.any() else out["mag"].sum() * 0.0
        total = probe + dig + sign + w_mag * mag
        return total, {"probe": float(probe), "digit": float(dig), "sign": float(sign), "mag": float(mag)}


class NeuralMath(nn.Module):
    """Attachable to any FriendLM: place-value embeddings (via a hook on backbone.tok_emb) + ArithmeticHead.
    Saved separately (neural_math.pt) so FriendLM checkpoints keep loading with strict key checks."""

    def __init__(self, d_model: int, max_places: int = 24, head_hidden: int = 128):
        super().__init__()
        self.d_model, self.max_places, self.head_hidden = d_model, max_places, head_hidden
        self.pv_emb = nn.Embedding(max_places + 1, d_model)
        nn.init.zeros_(self.pv_emb.weight)            # identity at init: cannot damage the LM before training
        self.head = ArithmeticHead(d_model, head_hidden)
        self._pv: torch.Tensor | None = None

    def config(self) -> dict:
        return {"d_model": self.d_model, "max_places": self.max_places, "head_hidden": self.head_hidden}

    @contextlib.contextmanager
    def attached(self, model, pv_ids: torch.Tensor | None):
        """While active, model.backbone.tok_emb outputs + pv_emb(pv_ids) whenever the call's (B,T) equals
        pv_ids' shape (the prompt / full training sequence). Incremental decode steps (T=1) are untouched."""
        self._pv = pv_ids

        def hook(_mod, _inp, out):
            if self._pv is not None and tuple(out.shape[:2]) == tuple(self._pv.shape):
                return out + self.pv_emb(self._pv.to(out.device)).to(out.dtype)
            return out

        handle = model.backbone.tok_emb.register_forward_hook(hook)
        try:
            yield self
        finally:
            handle.remove()
            self._pv = None

    def save(self, path: Path, extra: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config(), "state": self.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load(cls, path: Path, device="cpu") -> "NeuralMath":
        ck = torch.load(path, map_location=device, weights_only=False)
        m = cls(**ck["config"])
        m.load_state_dict(ck["state"])
        return m.to(device)


# ====================================================================== batching
def _digits_rtl(x: int, n: int) -> list[int]:
    s = str(abs(x))[::-1]
    return [int(s[j]) if j < len(s) else 0 for j in range(n)]


def head_example(p: Problem, ids: list[int], didx: DigitIndex) -> dict | None:
    """Column layout for ArithmeticHead (right-to-left). None when not a head op or operands not found."""
    if p.op not in HEAD_OPS or len(p.operands) != 2:
        return None
    ops = didx.operand_positions(ids)
    if ops is None:
        return None
    a, b = p.operands
    ra, rb = ops[0][::-1], ops[1][::-1]
    if len(ra) != len(str(a)) or len(rb) != len(str(b)):
        return None                                   # truncated / unexpected tokenisation: skip, never guess
    la, lb = len(ra), len(rb)
    n = {"add": max(la, lb) + 1, "sub": max(la, lb), "mul": la + lb}[p.op]
    if p.op == "add":
        tgt = _digits_rtl(a + b, n)
    elif p.op == "sub":
        tgt = _digits_rtl((a - b) % (10 ** n), n)    # 10's complement: column-local even when a < b
    else:
        tgt = [-100] * n                             # column-local head cannot multiply: probe + NALU only
    return {"pos_a": ra, "pos_b": rb, "dig_a": _digits_rtl(a, la), "dig_b": _digits_rtl(b, lb), "target": tgt,
            "op": HEAD_OPS[p.op], "sign": int(p.op == "sub" and a < b), "n_cols": n, "prod": float(a * b)}


def collate_head(examples: list[tuple[int, dict]], device) -> dict | None:
    if not examples:
        return None
    P = max(max(e["n_cols"], len(e["pos_a"]), len(e["pos_b"])) for _, e in examples)

    def pad(xs, v):
        return xs + [v] * (P - len(xs))

    t = lambda rows, dt=torch.long: torch.tensor(rows, dtype=dt, device=device)  # noqa: E731
    return {"row": t([r for r, _ in examples]),
            "pos_a": t([pad(e["pos_a"], -1) for _, e in examples]),
            "pos_b": t([pad(e["pos_b"], -1) for _, e in examples]),
            "dig_a": t([pad(e["dig_a"], -100) for _, e in examples]),
            "dig_b": t([pad(e["dig_b"], -100) for _, e in examples]),
            "target": t([pad(e["target"], -100) for _, e in examples]),
            "op": t([e["op"] for _, e in examples]), "sign": t([e["sign"] for _, e in examples]),
            "n_cols": t([e["n_cols"] for _, e in examples]),
            "prod": t([e["prod"] for _, e in examples], torch.float)}


def _task_id(task: str) -> int:
    return TASKS.index(task) if task in TASKS else 0


def encode_problem(tok, p: Problem, seq: int, scratchpad: bool = False) -> tuple[list[int], list[int]]:
    from krishna.training.data import fit_chat
    return fit_chat(tok, p.messages(scratchpad), MATH_TASK, None, seq)


def build_batch(tok, didx: DigitIndex, nm: NeuralMath, problems: list[Problem], replay: list[dict], seq: int,
                device, scratch_flags: list[bool] | None = None) -> dict | None:
    """Math chat examples (+ optional scratchpad) and replayed SFT examples -> padded tensors + head layout."""
    from krishna.training.data import fit_chat
    seqs, tids, heads = [], [], []
    for i, p in enumerate(problems):
        sp = bool(scratch_flags[i]) if scratch_flags else False
        ids, mask = encode_problem(tok, p, seq, sp)
        if sum(mask) == 0:
            continue
        he = head_example(p, ids, didx)
        if he is not None:
            heads.append((len(seqs), he))
        seqs.append((ids, mask))
        tids.append(_task_id(MATH_TASK))
    for it in replay:
        ids, mask = fit_chat(tok, it["msgs"] + [{"role": "assistant", "content": it["reply"]}], it["task"],
                             it.get("ctx"), seq)
        if sum(mask) == 0:
            continue
        seqs.append((ids, mask))
        tids.append(_task_id(it["task"]))
    if not seqs:
        return None
    L = max(len(ids) for ids, _ in seqs)
    X = torch.full((len(seqs), L), tok.pad_id, dtype=torch.long)
    M = torch.zeros((len(seqs), L), dtype=torch.float)
    PV = torch.zeros((len(seqs), L), dtype=torch.long)
    for r, (ids, mask) in enumerate(seqs):
        X[r, :len(ids)] = torch.tensor(ids)
        M[r, :len(mask)] = torch.tensor(mask, dtype=torch.float)
        PV[r, :len(ids)] = torch.tensor(didx.place_ids(ids, nm.max_places))
    return {"X": X.to(device), "M": M.to(device), "PV": PV[:, :-1].contiguous().to(device),
            "tids": torch.tensor(tids, device=device), "head": collate_head(heads, device),
            "n_math": len(problems), "n": len(seqs)}


def batch_loss(model, nm: NeuralMath, b: dict, aux_weight: float = 0.5, w_mag: float = 0.1) -> tuple[torch.Tensor, dict]:
    """LM loss on all replies + aux_weight * head loss. One forward; the head reads the same hidden states, so
    its gradient reaches every backbone block."""
    X, M = b["X"], b["M"]
    with nm.attached(model, b["PV"]):
        out = model(X[:, :-1], targets=X[:, 1:], loss_mask=M[:, 1:], task_ids=b["tids"], return_hidden=True)
    loss = out["loss"]
    st = {"lm": float(out["loss"])}
    if out.get("aux_loss") is not None:
        loss = loss + out["aux_loss"]
    if b["head"] is not None and aux_weight > 0:
        ho = nm.head(out["hidden"], b["head"])
        hl, hst = nm.head.loss(ho, b["head"], w_mag)
        loss = loss + aux_weight * hl
        st.update({"head": float(hl), **{f"head_{k}": v for k, v in hst.items()}})
    return loss, st


# ====================================================================== model-only inference / evaluation
def prompt_ids(tok, p: Problem) -> list[int]:
    from krishna.training.data import SYSTEM_PROMPT
    ids, _ = tok.encode_chat([{"role": "user", "content": p.user_text()}], task=MATH_TASK, system=SYSTEM_PROMPT,
                             add_generation_prompt=True)
    return ids


@torch.no_grad()
def answer(model, nm: NeuralMath | None, tok, p: Problem, didx: DigitIndex, max_new_tokens: int | None = None,
           scratchpad: bool = False) -> str:
    """Greedy decode by the LM alone (no tools, no SymPy, no retrieval); returns the raw reply text."""
    from krishna.inference.generate import GenConfig, generate
    ids = prompt_ids(tok, p)
    budget = max_new_tokens or (16 + 3 * len(p.answer) + (12 * (p.digits + 2) * 3 if scratchpad else 0))
    g = GenConfig(max_new_tokens=budget, temperature=0.0, repetition_penalty=1.0, top_k=0, top_p=1.0)
    stop = {tok.end_turn_id, tok.eos_id}
    if nm is None:
        new, _ = generate(model, ids, stop, g, task_id=_task_id(MATH_TASK))
    else:
        pv = torch.tensor([didx.place_ids(ids[-(model.cfg.max_seq_len - budget):], nm.max_places)])
        with nm.attached(model, pv):
            new, _ = generate(model, ids, stop, g, task_id=_task_id(MATH_TASK))
    return tok.decode(new)


@torch.no_grad()
def head_predict(model, nm: NeuralMath, tok, p: Problem, didx: DigitIndex, device) -> int | None:
    """Diagnostic: the arithmetic head's own answer (add/sub only) from the prompt's hidden states."""
    if p.op not in ("add", "sub"):
        return None
    ids = prompt_ids(tok, p)
    he = head_example(p, ids, didx)
    if he is None:
        return None
    b = collate_head([(0, he)], device)
    x = torch.tensor([ids], device=device)
    with nm.attached(model, torch.tensor([didx.place_ids(ids, nm.max_places)], device=device)):
        h = model(x, task_ids=torch.tensor([_task_id(MATH_TASK)], device=device), return_hidden=True)["hidden"]
    o = nm.head(h, b)
    n = he["n_cols"]
    digs = o["digits"][0, :n].argmax(-1).tolist()
    v = sum(d * 10 ** j for j, d in enumerate(digs))
    if p.op == "sub" and int(o["sign"][0].argmax()) == 1:
        v -= 10 ** n
    return v


@torch.no_grad()
def evaluate_problems(model, nm: NeuralMath | None, tok, problems: list[Problem], device, didx: DigitIndex | None = None,
                      scratchpad: bool = False, with_head: bool = True, examples: int = 3) -> dict:
    """Exact-match accuracy, broken down by op x digit length (and combo for multi-step)."""
    was = model.training
    model.eval()
    didx = didx or DigitIndex(tok)
    cells: dict[str, list[int]] = {}
    head_ok = head_n = 0
    shown = []
    for p in problems:
        reply = answer(model, nm, tok, p, didx, scratchpad=scratchpad)
        ok = int(extract_answer(reply) == normalize_answer(p.answer))
        key = f"{p.op}/{p.digits}d" + (f"/{''.join(p.meta['combo'])}" if "combo" in p.meta else "")
        cells.setdefault(key, []).append(ok)
        if len(shown) < examples:
            shown.append({"q": p.question, "gold": p.answer, "reply": reply[:120], "ok": bool(ok)})
        if with_head and nm is not None:
            hp = head_predict(model, nm, tok, p, didx, device)
            if hp is not None:
                head_n += 1
                head_ok += int(hp == p.value)
    model.train(was)
    n = sum(len(v) for v in cells.values())
    res = {"n": n, "acc": round(sum(sum(v) for v in cells.values()) / max(n, 1), 4),
           "per_cell": {k: {"acc": round(sum(v) / len(v), 4), "n": len(v)} for k, v in sorted(cells.items())},
           "examples": shown}
    by_op: dict[str, list[int]] = {}
    for k, v in cells.items():
        by_op.setdefault(k.split("/")[0], []).extend(v)
    res["per_op"] = {k: round(sum(v) / len(v), 4) for k, v in sorted(by_op.items())}
    if head_n:
        res["head_acc_add_sub"] = round(head_ok / head_n, 4)
        res["head_n"] = head_n
    return res


@torch.no_grad()
def sft_lm_loss(model, nm: NeuralMath | None, tok, device, items: list[dict], seq: int = 256, batch: int = 8) -> float | None:
    """Held-out LM loss on true SFT replies (same encoding as CCRL) with the math module attached."""
    from krishna.training.ccrl import encode_candidate, score_sequences
    if not items:
        return None
    was = model.training
    model.eval()
    didx = DigitIndex(tok) if nm is not None else None
    nll = ntok = 0.0
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        seqs = [encode_candidate(tok, it, it["reply"], seq) for it in chunk]
        keep = [(s, it) for s, it in zip(seqs, chunk) if sum(s[1]) > 0]
        if not keep:
            continue
        seqs = [s for s, _ in keep]
        tids = [_task_id(it["task"]) for _, it in keep]
        ctx = contextlib.nullcontext()
        if nm is not None:
            L = max(len(s[0]) for s in seqs)
            pv = torch.zeros((len(seqs), L - 1), dtype=torch.long)
            for r, (ids, _) in enumerate(seqs):
                pv[r, :len(ids) - 1] = torch.tensor(didx.place_ids(ids, nm.max_places)[:len(ids) - 1])
            ctx = nm.attached(model, pv.to(device))
        with ctx:
            _, s_nll, s_n = score_sequences(model, seqs, tids, tok.pad_id, device)
        nll += float(s_nll.sum())
        ntok += float(s_n.sum())
    model.train(was)
    return nll / ntok if ntok else None


# ====================================================================== training
def _resolve(size: str, init: Path | None, out_dir: Path | None) -> tuple[Path, Path]:
    init = Path(init) if init else CKPT_DIR / f"{size}_sft" / "best.pt"
    out_dir = Path(out_dir) if out_dir else CKPT_DIR / f"{size}_neural_math"
    if (out_dir / "best.pt").resolve() == init.resolve():
        raise ValueError("out_dir/best.pt would overwrite the init checkpoint")
    return init, out_dir


def train_neural_math(size: str = "knb-tiny", steps: int = 3000, batch: int = 16, lr: float = 1e-4, seq: int = 192,
                      max_train_digits: int = 3, scratchpad_frac: float = 0.3, aux_weight: float = 0.5,
                      replay_frac: float = 0.25, eval_every: int = 250, eval_n_per_cell: int = 10,
                      lm_eval_n: int = 100, max_lm_regress: float = 0.05, promote_acc: float = 0.8,
                      ops=tuple(OPS), init: Path | None = None, out_dir: Path | None = None, device="auto",
                      tok=None, data_dir: Path | None = None, seed: int = 1337, log=print) -> dict:
    """Curriculum fine-tuning of the WHOLE model + NeuralMath from the SFT checkpoint.

    Curriculum: training starts at 1-digit operands; the level rises by one digit whenever held-out accuracy at
    the current level reaches `promote_acc` (30% of each batch is drawn from lower levels). Each batch mixes
    math chat examples (a `scratchpad_frac` share with the carry/borrow work text) with `replay_frac` real SFT
    replies to protect general ability.
    Gate: writes out_dir/best.pt + out_dir/neural_math.pt only when held-out in-distribution accuracy improves on
    the start and the best so far AND held-out SFT reply loss <= start * (1 + max_lm_regress). Never writes init."""
    from krishna.model.friendlm import FriendLM
    from krishna.training.ccrl import load_pairs
    from krishna.training.trainer import pick_device
    init, out_dir = _resolve(size, init, out_dir)
    dev = pick_device(device) if isinstance(device, str) else device
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    random.seed(seed)
    torch.manual_seed(seed)
    model, extra = FriendLM.load(init, dev)
    model.train()
    nm = NeuralMath(model.cfg.d_model).to(dev)
    didx = DigitIndex(tok)
    ops = [o for o in ops if o in OPS]
    replay = load_pairs("train", ("friendly", "information"), limit=20000, seed=seed, data_dir=data_dir)
    lm_items = load_pairs("val", ("friendly", "information"), limit=lm_eval_n, seed=seed + 1, data_dir=data_dir)
    suite = heldout_suite(max_train_digits, ood_digits=0, n_per_cell=eval_n_per_cell, seed=seed + 2, ops=ops)["in_dist"]
    params = [p for p in list(model.parameters()) + list(nm.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    use_amp = dev.type == "cuda"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if use_amp else None
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None

    def evaluate(level: int) -> dict:
        ev = evaluate_problems(model, nm, tok, suite, dev, didx, with_head=False, examples=2)
        lvl = [v for k, v in ev["per_cell"].items() if k.split("/")[1] == f"{level}d"]
        ev["level_acc"] = round(sum(c["acc"] * c["n"] for c in lvl) / max(1, sum(c["n"] for c in lvl)), 4)
        ev["lm_loss"] = sft_lm_loss(model, nm, tok, dev, lm_items, seq=max(seq, 256))
        return ev

    level = 1
    base = evaluate(level)
    log(f"[neural-math] before: acc {base['acc']} per_op {base['per_op']} lm_loss {base['lm_loss']}")
    rng = random.Random(seed)
    best, best_eval, hist = -1.0, None, []
    n_replay = int(round(batch * replay_frac)) if replay else 0
    n_math = max(1, batch - n_replay)
    for step in range(1, steps + 1):
        probs = []
        for _ in range(n_math):
            d = level if rng.random() >= 0.3 or level == 1 else rng.randint(1, level - 1)
            probs.append(sample_problem(rng.choice(ops), d, rng, "train"))
        flags = [rng.random() < scratchpad_frac for _ in probs]
        rep = rng.sample(replay, min(n_replay, len(replay))) if n_replay else []
        b = build_batch(tok, didx, nm, probs, rep, seq, dev, flags)
        if b is None:
            continue
        with torch.autocast("cuda", dtype=dtype) if dtype else torch.autocast("cpu", enabled=False):
            loss, st = batch_loss(model, nm, b, aux_weight)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            log(f"[neural-math] step {step}: non-finite loss, skipped")
            continue
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
        else:
            loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        (scaler.step(opt), scaler.update()) if scaler else opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            log(f"[neural-math] step {step}/{steps} level {level}d loss {float(loss):.4f} "
                + " ".join(f"{k} {v:.3f}" for k, v in st.items()) + f" gnorm {gn:.2f}")
        if step % eval_every == 0 or step == steps:
            ev = evaluate(level)
            lm_ok = (ev["lm_loss"] is None or base["lm_loss"] is None
                     or ev["lm_loss"] <= base["lm_loss"] * (1 + max_lm_regress))
            hist.append({"step": step, "level": level, "acc": ev["acc"], "per_op": ev["per_op"],
                         "level_acc": ev["level_acc"], "lm_loss": ev["lm_loss"], "lm_ok": lm_ok})
            log(f"[neural-math] eval step {step}: acc {ev['acc']} level {level}d acc {ev['level_acc']} "
                f"lm {ev['lm_loss']} lm_ok={lm_ok}")
            if lm_ok and ev["acc"] > best and ev["acc"] > base["acc"]:
                best, best_eval = ev["acc"], ev
                info = {"stage": "neural_math", "step": step, "init": str(init), "level": level,
                        "max_train_digits": max_train_digits, "digit_spacing": True,
                        "eval_before": {k: base[k] for k in ("acc", "per_op", "lm_loss")},
                        "eval": {k: ev[k] for k in ("acc", "per_op", "lm_loss")}}
                model.save(out_dir / "best.pt", extra={**{k: v for k, v in extra.items() if k != "tokenizer_fp"}, **info})
                nm.save(out_dir / "neural_math.pt", extra=info)
                log(f"[neural-math] saved {out_dir / 'best.pt'}")
            if ev["level_acc"] >= promote_acc and level < max_train_digits:
                level += 1
                log(f"[neural-math] curriculum -> {level}-digit operands")
    res = {"before": {k: base[k] for k in ("acc", "per_op", "lm_loss")}, "best": best_eval and
           {k: best_eval[k] for k in ("acc", "per_op", "per_cell", "lm_loss")}, "history": hist,
           "accepted": best_eval is not None, "final_level": level,
           "out": str(out_dir / "best.pt") if best_eval else None, "status": "trained (gate result above); "
           "held-out numbers are greedy model-only decodes"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "neural_math_report.json").write_text(json.dumps(res, indent=2, default=str))
    if best_eval is None:
        log("[neural-math] REJECTED: no checkpoint improved held-out accuracy within the LM-loss budget; nothing saved.")
    return res


def load_with_neural_math(ckpt: Path, device="cpu"):
    """(FriendLM, NeuralMath | None, extra). neural_math.pt is looked up next to the checkpoint."""
    from krishna.model.friendlm import FriendLM
    model, extra = FriendLM.load(ckpt, device)
    nmp = Path(ckpt).parent / "neural_math.pt"
    nm = NeuralMath.load(nmp, device) if nmp.exists() else None
    return model, nm, extra


def evaluate_neural_math(size: str = "knb-tiny", checkpoint: Path | None = None, n_per_cell: int = 20,
                         max_train_digits: int = 3, ood_digits: int = 2, scratchpad: bool = False, device="auto",
                         tok=None, seed: int = 7, ops=tuple(OPS), log=print) -> dict:
    """Model-only (greedy, tools disabled) exact-match accuracy, reported SEPARATELY for
       in_dist (op x 1..max_train_digits), ood_len (longer operands), ood_combo (held-out operator pairs).
    Default checkpoint: {size}_neural_math/best.pt, else {size}_sft/best.pt (baseline, no NeuralMath)."""
    from krishna.training.trainer import pick_device
    dev = pick_device(device) if isinstance(device, str) else device
    if checkpoint is None:
        checkpoint = next((p for p in (CKPT_DIR / f"{size}_neural_math" / "best.pt", CKPT_DIR / f"{size}_sft" / "best.pt")
                           if p.exists()), None)
        if checkpoint is None:
            raise FileNotFoundError(f"no {size}_neural_math or {size}_sft checkpoint")
    if tok is None:
        from krishna.tokenizer.bpe import KrishnaTokenizer
        tok = KrishnaTokenizer.load()
    model, nm, _ = load_with_neural_math(checkpoint, dev)
    didx = DigitIndex(tok)
    suite = heldout_suite(max_train_digits, ood_digits, n_per_cell, seed, ops=[o for o in ops if o in OPS])
    res = {"checkpoint": str(checkpoint), "neural_math_module": nm is not None, "mode": "model-only greedy, no tools",
           "max_train_digits": max_train_digits}
    for name, probs in suite.items():
        if probs:
            res[name] = evaluate_problems(model, nm, tok, probs, dev, didx, scratchpad=scratchpad)
            log(f"[neural-math] {name}: acc {res[name]['acc']} (n={res[name]['n']}) per_op {res[name]['per_op']}")
    return res
