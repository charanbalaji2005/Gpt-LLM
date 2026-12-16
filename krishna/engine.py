"""Krishna Engine - the runtime that turns FriendLM into an assistant.

  query
    │
    ├─► episodic memory: store new facts, score stored ones
    ├─► Router: p(task | query) + flags (recency, memory, search)
    ├─► cheap probes: memory relevance, RAG retrieval confidence
    ├─► AHMRR controller: pick component subset maximising J(a|q)
    ├─► run chosen tools: memory · local RAG · DuckDuckGo · SymPy · code sandbox
    ├─► build prompt: <SYSTEM> <MEMORY> history <USER> <TOOL_RESULT><DOC> <ASSISTANT><TASK>
    ├─► FriendLM generates the reply (LSTM memory state + task adapter + KV cache)
    ├─► code replies: bounded candidates, verified in the sandbox, first passing kept
    └─► update LSTM state, log decision + latencies (SQLite) for the paper

Grounding policy (krishna/grounding.py): the reply normally comes from FriendLM's
own network, but a VERIFIED deterministic tool result is authoritative - if the
model contradicts it, the reply is rebuilt from the tool result. Exact recall of
earlier messages is read from the stored transcript. Every reply records
`raw_model_text` and `source`, so raw-model accuracy and system accuracy are
always evaluated separately.
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import torch

from krishna import grounding as G
from krishna import tracking
from krishna.grounding import ToolOutput
from krishna.identity import load_identity
from krishna.config import CKPT_DIR, TOKENIZER_PATH
from krishna.inference.generate import GenConfig, generate, task_config
from krishna.memory.episodic import EpisodicMemory
from krishna.router.ahmrr import AHMRRController
from krishna.router.router import Router
from krishna.training.data import SYSTEM_PROMPT, TASK_INDEX

STAGE_PREFERENCE = ("hcce", "brain", "memory", "personality", "autosft", "sft", "pretrain")


@dataclass
class Response:
    text: str
    task: str
    strategy: str
    probs: dict
    decision: dict
    tools: list[ToolOutput] = field(default_factory=list)
    citations: list[tuple[str, str]] = field(default_factory=list)
    memories_used: list[str] = field(default_factory=list)
    memories_stored: list[str] = field(default_factory=list)
    gen_stats: dict = field(default_factory=dict)
    total_ms: float = 0.0
    raw_model_text: str = ""            # FriendLM's own first reply, BEFORE grounding/verification
    source: str = "model"               # model | model_regenerated | tool_grounded | transcript | identity_fallback | abstain
    verification: dict = field(default_factory=dict)
    cognition: dict = field(default_factory=dict)     # brain checkpoints: measured understanding/plan/routing


CHAT_STAGES = ("hcce", "brain", "memory", "personality", "autosft", "sft")   # stages that produce a chat model


def _size_of(p: Path) -> str:
    return p.parent.name.rsplit("_", 1)[0]


def checkpoint_readable(p: Path) -> bool:
    """Cheap integrity check: a torch zip checkpoint whose central directory cannot be read is corrupt
    (2026-12-04: knb-tiny_memory/best.pt had been pushed through a UTF-8 text copy and broke `chat`).
    Legacy non-zip pickles are not judged here."""
    import zipfile
    try:
        with open(p, "rb") as f:
            if f.read(4) != b"PK":
                return True
        with zipfile.ZipFile(p) as z:
            return any(n.endswith("data.pkl") for n in z.namelist())
    except (OSError, zipfile.BadZipFile, ValueError):
        return False


def find_checkpoint(size: str | None = None, warn=None) -> Path | None:
    """Most refined UP-TO-DATE chat checkpoint.

    Audit 2026-12-03: a later stage (memory, brain, hcce) is built ON TOP of an earlier one (sft). Picking it by
    stage priority alone meant `chat` kept loading a memory checkpoint from 01:01 that was derived from the
    first (gate-failing) SFT run, although SFT had since been retrained at 22:23. A later-stage checkpoint is now
    used only if it is NEWER than every earlier chat stage of the same model size; otherwise it is stale and the
    newest earlier stage is used instead. Pretrain is only a fallback when no chat stage exists."""
    hits = [p for st in STAGE_PREFERENCE for p in CKPT_DIR.glob(f"{(size or '*')}_{st}/best.pt")]
    bad = [p for p in hits if not checkpoint_readable(p)]
    for p in bad:
        if warn:
            warn(f"skipping unreadable {p.parent.name}/{p.name}: corrupt archive (quarantine or re-run that stage)")
    hits = [p for p in hits if p not in bad]
    if not hits:
        return None
    sizes = {}
    for p in hits:
        sizes.setdefault(_size_of(p), []).append(p)
    # model size: the one whose newest checkpoint is most recent (or the requested one)
    best_size = size or max(sizes, key=lambda k: max(x.stat().st_mtime for x in sizes[k]))
    by_stage = {p.parent.name[len(best_size) + 1:]: p for p in sizes.get(best_size, [])}
    chat = [st for st in CHAT_STAGES if st in by_stage]
    for i, st in enumerate(chat):
        later_than_bases = all(by_stage[st].stat().st_mtime >= by_stage[b].stat().st_mtime for b in chat[i + 1:])
        if later_than_bases:
            return by_stage[st]
        if warn:
            newer = [b for b in chat[i + 1:] if by_stage[b].stat().st_mtime > by_stage[st].stat().st_mtime]
            warn(f"skipping stale {by_stage[st].parent.name}: built before the newer {', '.join(newer)} checkpoint "
                 f"(re-run that stage to use it)")
    return by_stage.get("pretrain")


class KrishnaEngine:
    def __init__(self, checkpoint: Path | None = None, device: str = "auto", router_mode: str = "hybrid",
                 online: bool = False, allow_unsafe_code: bool = False, user: str = "default",
                 session: str | None = None, gen: GenConfig | None = None, n_code_candidates: int = 3,
                 max_regenerations: int = 2, grounding: bool = True):
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                   ("cpu" if device == "auto" else device))
        self.online, self.allow_unsafe_code = online, allow_unsafe_code
        self.gen_cfg = gen or GenConfig()
        self.n_code_candidates = n_code_candidates
        self.max_regenerations, self.grounding = max_regenerations, grounding
        self.identity = load_identity()
        self.tok = None
        if TOKENIZER_PATH.exists():
            from krishna.tokenizer.bpe import KrishnaTokenizer
            self.tok = KrishnaTokenizer.load()
        self.ckpt_notes: list[str] = []
        self.model, self.ckpt = None, checkpoint or find_checkpoint(warn=self.ckpt_notes.append)
        self.load_error = ""
        if self.ckpt and Path(self.ckpt).exists() and self.tok:
            from krishna.model.friendlm import FriendLM
            self.model, ck_extra = FriendLM.load(self.ckpt, self.device)
            self.model.eval()
            fp = ck_extra.get("tokenizer_fp")
            if fp and self.tok.fingerprint and fp != self.tok.fingerprint:
                self.load_error = (f"checkpoint {self.ckpt} was trained with a different tokenizer "
                                   f"({fp} vs current {self.tok.fingerprint}). Running in tools-only mode.")
                self.model = None
            elif self.model.cfg.vocab_size != self.tok.vocab_size:
                # token ids >= the model's vocab would index past its embedding table (CUDA device-side assert)
                self.load_error = (f"checkpoint {self.ckpt} was trained with a {self.model.cfg.vocab_size}-token "
                                   f"vocabulary but the current tokenizer has {self.tok.vocab_size}. Retrain: "
                                   f"friendlm train pretrain -> sft -> memory. Running in tools-only mode.")
                self.model = None
                torch.cuda.empty_cache() if self.device.type == "cuda" else None
        self.router = Router(self.tok, router_mode)
        self.ctrl = AHMRRController()
        self.memory = EpisodicMemory(user)
        self.session = session or uuid.uuid4().hex[:8]
        self.history: list[dict] = []
        self.history_turns = 3          # user+assistant pairs placed in the prompt
        self.forced_memory: str | None = None   # evaluation only: fixed <MEMORY> text instead of retrieval
        self.memory_enabled = True      # False: never read/write long-term memory (evaluations)
        from krishna.brain.hcce import CognitiveState
        self.cog_state = CognitiveState()              # HCCE 2: carried across turns (brain checkpoints)
        self._last_turn = None
        self.lstm_state, self.turns = (None, 0)
        if self.model is not None and self.model.memory is not None:
            self.lstm_state, self.turns = self.memory.load_state(self.session, self.device)
            if self.lstm_state is None:
                self.lstm_state = self.model.memory.init_state(1, self.device)
        self.index, self.encoder = None, None
        try:
            from krishna.rag.index import KnowledgeIndex
            self.index = KnowledgeIndex.load()
            from krishna.rag.encoder import ENCODER_PATH, DualEncoder
            if self.index is not None and self.index.emb is not None and ENCODER_PATH.exists():
                self.encoder = DualEncoder.load(device=self.device)
        except Exception:
            self.index = None
        self._sandbox = None

    # ------------------------------------------------------------ helpers
    def available(self) -> dict[str, bool]:
        return {"memory": True, "rag": self.index is not None and bool(self.index.chunks),
                "web": self.online, "math": True, "code": self.model is not None}

    def sandbox(self):
        if self._sandbox is None:
            from krishna.tools.code_sandbox import Sandbox
            self._sandbox = Sandbox(allow_unsafe=self.allow_unsafe_code, offline=not self.online)
        return self._sandbox

    def _rag(self, query: str, k: int = 4):
        from krishna.rag.encoder import batch_encode
        from krishna.rag.index import confidence
        q_emb = batch_encode(self.encoder, self.tok, [query], self.device)[0].numpy() if self.encoder else None
        hits = self.index.search(query, k=k, q_emb=q_emb)
        return hits, confidence(hits)

    def _vram_free(self) -> float:
        if self.device.type != "cuda":
            return 1.0
        free, total = torch.cuda.mem_get_info()
        return free / total

    @staticmethod
    def parse_tests(query: str) -> list[dict]:
        """Accepts lines like  `input: 3 1 2 => output: 1 2 3`  in the user's message."""
        tests = []
        for m in re.finditer(r"(?im)^\s*input:\s*(.*?)\s*(?:=>|->)\s*output:\s*(.*)$", query):
            tests.append({"input": m.group(1).replace("\\n", "\n") + "\n", "output": m.group(2)})
        return tests

    # ------------------------------------------------------------ main entry
    def respond(self, query: str, on_token=None, force: tuple[str, ...] | None = None) -> Response:
        t0 = time.perf_counter()
        stored = self.memory.extract_and_store(query) if self.memory_enabled else []
        probs, flags = self.router.route(query)
        task = max(probs, key=probs.get)

        # cheap probes so the controller can judge usefulness BEFORE paying for tools
        tm = time.perf_counter()
        mems = self.memory.retrieve(query) if self.memory_enabled else []
        self.ctrl.observe_latency("memory", (time.perf_counter() - tm) * 1000)
        mem_rel = max((m.score for m in mems), default=0.0)
        hits, rconf = [], 0.0
        if self.available()["rag"]:
            tr = time.perf_counter()
            hits, rconf = self._rag(query)
            self.ctrl.observe_latency("rag", (time.perf_counter() - tr) * 1000)

        d = self.ctrl.decide(probs, flags, self.available(), rconf, mem_rel, self._vram_free(), force)
        resp = Response("", task, d.name, {k: round(v, 3) for k, v in probs.items()},
                        {"score": d.score, **d.breakdown, "top": d.alternatives}, memories_stored=stored)
        context_parts: list[str] = []

        if "rag" in d.components and hits:
            from krishna.rag.index import budget_context
            ctx, kept = budget_context(hits, self.tok, 220)
            context_parts.append(ctx)
            resp.citations += [(f"local:{h.chunk.title}#{h.chunk.position}", h.chunk.source) for h in kept]
            resp.tools.append(ToolOutput("rag", f"{len(kept)} passages, confidence {rconf:.2f}"))
        from krishna.tools.web_search import parse_web_request
        web_req = parse_web_request(query)
        # an explicit URL (or 'search X on site.com') is a direct request: honour it even if AHMRR skipped web
        if self.online and ("web" in d.components or web_req["mode"] == "read" or
                            (web_req["mode"] == "site" and flags.get("explicit_search"))):
            from krishna.tools.web_search import read_url, results_to_context, site_search, web_search
            tw = time.perf_counter()
            try:
                if web_req["mode"] == "read":
                    res, label = [read_url(web_req["url"], web_req["query"])], f"read {web_req['url']}"
                elif web_req["mode"] == "site":
                    res = site_search(web_req["query"], web_req["site"])
                    label = f"{len(res)} results from {web_req['site']} (DuckDuckGo site:)"
                else:
                    res = web_search(query)
                    label = f"{len(res)} DuckDuckGo results"
                ms = (time.perf_counter() - tw) * 1000
                self.ctrl.observe_latency("web", ms)
                if res:
                    context_parts.append(results_to_context(res, 900))
                    resp.citations += [(r.title, r.url) for r in res[:5]]
                self.ctrl.observe_verification("web", bool(res))
                resp.tools.append(ToolOutput("web", label, None, "\n\n".join(
                    f"[{i}] {r.title}\n{(r.passage or r.snippet)[:500]}" for i, r in enumerate(res[:3], 1)), ms,
                    input=query, result=results_to_context(res, 900) if res else ""))
            except Exception as e:
                self.ctrl.observe_verification("web", False)   # repeated failures -> controller stops choosing web
                resp.tools.append(ToolOutput("web", f"search unavailable ({type(e).__name__}); answering offline", False,
                                             str(e)[:300]))
        math_out = None
        if "math" in d.components:
            from krishna.tools.math_engine import MathError, solve_query
            tmm = time.perf_counter()
            try:
                mr = solve_query(query)
                ms = (time.perf_counter() - tmm) * 1000
                self.ctrl.observe_latency("math", ms)
                if mr:
                    self.ctrl.observe_verification("math", mr.verified)
                    context_parts.insert(0, f"{mr.kind}: {mr.answer}")
                    math_out = ToolOutput("math", f"{mr.kind}: {mr.answer}", mr.verified,
                                          mr.verification + ("\n" + "\n".join(mr.steps) if mr.steps else ""), ms,
                                          input=mr.query, kind=mr.kind, result=mr.answer)
                    resp.tools.append(math_out)
            except MathError as e:
                self.ctrl.observe_verification("math", False)
                resp.tools.append(ToolOutput("math", f"not solved by tool: {e}", False, input=query,
                                             status="error", error=str(e)))
        mem_scores = [(m.text, round(m.score, 3)) for m in mems]
        if "memory" in d.components and mems and self.model is not None and self.tok is not None:
            # HCCE 8: a TRAINED memory scorer re-ranks the lexical hits given the conversation and drops the
            # ones it judges irrelevant, so unrelated memories cannot dominate (None = scorer untrained)
            from krishna.brain.hcce import select_memories
            sel = select_memories(self.model, self.tok, self._prompt(query, task, None, None),
                                  [m.text for m in mems], task_id=TASK_INDEX.get(task))
            if sel is not None:
                mems = [m for t, _ in sel for m in mems if m.text == t]
                mem_scores = sel
        if "memory" in d.components and mems:
            resp.memories_used = [m.text for m in mems]
        memory_txt = "; ".join(resp.memories_used) or None
        if self.forced_memory is not None:
            memory_txt = self.forced_memory or None
        if flags.get("identity"):
            memory_txt = "; ".join(x for x in (self.identity.facts(), memory_txt) if x)

        # ---------- generation by FriendLM itself, then verification / grounding
        context = "\n".join(context_parts) or None
        if flags.get("recall"):
            resp.text, resp.source = self._recall(query), "transcript"
            resp.tools.append(ToolOutput("transcript", "exact stored messages of this session", True,
                                         input=query, result=resp.text))
        elif self.model is None or self.tok is None:
            resp.text = ("(No trained FriendLM checkpoint found yet, so there is no model reply. "
                         "Tool results below are from deterministic tools. Train with `friendlm train ...`.)")
            if math_out is not None and math_out.verified:
                resp.text, resp.source = G.render_math(math_out.input, math_out), "tool_grounded"
        else:
            wants_code = task in ("code", "dsa") and flags.get("write_code", False)
            # never stream text that is about to be checked against an authoritative source:
            # the user would see e.g. "Total = 17" before grounding replaces it with "2+2 = 4"
            will_check = (math_out is not None and math_out.verified) or flags.get("identity") or wants_code
            stream = None if (self.grounding and will_check) else on_token
            self.cog_state.observe_message(query, bool(self.history))
            self._last_turn = None
            resp.text, resp.gen_stats = self._generate(query, task, context, memory_txt, stream)
            resp.cognition = resp.gen_stats.pop("cognition", {})
            resp.raw_model_text = resp.text
            resp.gen_stats["streamed"] = stream is not None
            if "code" in d.components or wants_code:
                resp.text = self._verify_code(query, task, resp, context)
            if self.grounding:
                self._verify_and_ground(query, task, resp, context, memory_txt, flags, math_out, wants_code)
            self._update_lstm(query, resp.text, task)
            if self._last_turn is not None:               # once per turn, from the first (main) generation
                self.cog_state.update(self._last_turn.h_c, self._last_turn.cognition,
                                      mem_scores if resp.memories_used else [])
                resp.cognition["state"] = self.cog_state.snapshot()
        self.memory.log_message(self.session, "user", query, "user")
        self.memory.log_message(self.session, "assistant", resp.text, resp.source)
        # Only verified model replies go back into the model's context. Abstentions, fallbacks and tool
        # renderings are not things the model said; feeding them (or a misrouted code reply) back as
        # history made every later turn continue in the wrong register (audit 2026-12-02).
        if resp.source in ("model", "model_regenerated", "tool_grounded") and resp.text.strip():
            self.history += [{"role": "user", "content": query}, {"role": "assistant", "content": resp.text}]
        self.history = self.history[-12:]
        resp.total_ms = (time.perf_counter() - t0) * 1000
        tracking.log_routing(query, resp.probs, d.name, d.score if d.score == d.score else -1, resp.total_ms)
        return resp

    # ------------------------------------------------------------ verification & grounding
    def _verify_and_ground(self, query, task, resp: Response, context, memory_txt, flags, math_out, wants_code):
        """Check the reply; regenerate a bounded number of times; then ground or abstain."""
        kw = dict(wants_code=wants_code, identity_query=flags.get("identity", False),
                  identity_name=self.identity.name, math=math_out)
        v = G.verify(resp.raw_model_text, query, task, self.history, **kw)
        resp.verification = {**resp.verification, "raw_model": v.checks, "raw_reasons": v.reasons}
        if resp.text != resp.raw_model_text:             # code path already picked a better candidate
            v = G.verify(resp.text, query, task, self.history, **kw)
        attempts = 1
        # tool grounding first: a verified deterministic answer is authoritative
        if not v.ok and math_out is not None and math_out.verified and not (
                v.checks.get("math_consistent", True) and v.checks.get("no_false_arithmetic", True)):
            resp.text, resp.source = G.render_math(math_out.input, math_out), "tool_grounded"
            resp.verification.update(attempts=attempts, final="replaced: model contradicted verified tool result")
            return
        for attempt in range(self.max_regenerations):
            if v.ok:
                break
            text, _ = self._generate(query, task, context, memory_txt, None, seed=1000 + attempt)
            attempts += 1
            v = G.verify(text, query, task, self.history, **kw)
            if v.ok:
                resp.text, resp.source = text, "model_regenerated"
        resp.verification["attempts"] = attempts
        if v.ok:
            resp.verification["final"] = "accepted"
            return
        if flags.get("identity") and not v.checks.get("identity", True):
            resp.text, resp.source = self.identity.describe(), "identity_fallback"
        else:
            resp.text, resp.source = G.UNCERTAIN, "abstain"
        resp.verification["final"] = f"rejected: {'; '.join(v.reasons)}"

    def _recall(self, query: str) -> str:
        """Exact previous messages from the stored transcript (falls back to in-RAM history)."""
        msgs = self.memory.messages(self.session, 40) or self.history
        users = [m["content"] for m in msgs if m["role"] == "user"]
        if not users:
            return "This is the start of our conversation - there are no earlier messages yet."
        if re.search(r"(?i)\b(question|asked|ask|query|message)\b", query) and \
                not re.search(r"(?i)\b(chat|conversation|history|messages)\b", query):
            return f'Your previous message was: "{users[-1]}"'
        lines = [f'{"You" if m["role"] == "user" else self.identity.name}: {m["content"]}' for m in msgs[-6:]]
        return "Here is our recent conversation (exact stored messages):\n" + "\n".join(lines)

    def _prompt(self, query, task, context, memory):
        hist = self.history[-2 * self.history_turns:] if self.history_turns > 0 else []
        msgs = hist + [{"role": "user", "content": query}]
        return self.tok.encode_chat(msgs, task=task, context=context, system=SYSTEM_PROMPT, memory=memory,
                                    add_generation_prompt=True)[0]

    def _generate(self, query, task, context, memory, on_token=None, seed=None):
        ids = self._prompt(query, task, context, memory)
        stop = {self.tok.end_turn_id, self.tok.eos_id}
        banned = {v for k, v in self.tok.special.items() if k not in ("<END_TURN>", "<EOS>")}
        g = task_config(self.gen_cfg, task)
        if seed is not None:                              # regeneration must actually sample something new
            g = GenConfig(**{**g.__dict__, "seed": seed, "temperature": max(g.temperature, 0.7)})
        cb = None
        if on_token:                                      # UTF-8-safe incremental detokenisation
            from krishna.inference.generate import StreamDecoder
            sd = StreamDecoder(self.tok)

            def cb(i):
                piece = sd.push(i)
                if piece:
                    on_token(piece)
        if getattr(self.model, "brain", None) is not None:      # understand -> plan -> generate -> verify
            from krishna.brain.runtime import BrainRuntime
            turn = BrainRuntime(self.model, self.tok).respond(
                ids, task, g, TASK_INDEX.get(task), self.lstm_state, banned, cb, history=self.history,
                state=self.cog_state, memory_texts=memory.split("; ") if memory else None)
            if seed is None:
                self._last_turn = turn
            if on_token and len(turn.candidates) > 1:
                on_token(turn.text)                               # several candidates: show the selected one
            elif on_token:
                tail = sd.flush()
                if tail:
                    on_token(tail)
            return turn.text, {"tokens": len(self.tok.encode(turn.text)), "cognition": turn.cognition,
                               "candidates": turn.candidates, "streamed_by_brain": on_token is not None}
        out, stats = generate(self.model, ids, stop, g, TASK_INDEX.get(task), self.lstm_state, cb, banned)
        if on_token:
            tail = sd.flush()
            if tail:
                on_token(tail)
        return self.tok.decode(out).strip(), stats

    def _verify_code(self, query, task, resp: Response, context) -> str:
        """Code GENERATION is separate from code EXECUTION.
        1. bounded candidates from the model; 2. static checks (contains code, Python syntax);
        3. sandbox execution only if a real sandbox exists - never silent host execution."""
        from krishna.tools.code_sandbox import extract_code
        tests = self.parse_tests(query)
        lang_hint = next((l for l in ("python", "cpp", "java", "c") if re.search(rf"\b{l}\b", query, re.I)), "python")
        candidates = [resp.text] + [self._generate(query, task, context, None, None, seed=s)[0]
                                    for s in range(1, self.n_code_candidates)]
        static_ok = []
        for i, cand in enumerate(candidates):
            code = extract_code(cand, lang_hint)
            if not code:
                continue
            ok, err = G.python_syntax_ok(code[1]) if code[0] == "python" else (True, "")
            resp.tools.append(ToolOutput("code", f"candidate {i + 1}: {'syntax ok' if ok else 'syntax error'} "
                                         f"({code[0]}, static check)", ok, err, input=query))
            if ok:
                static_ok.append((i, cand, code))
        if not static_ok:
            resp.verification["code_static"] = "no candidate contained valid code"
            return resp.text                         # verifier flags 'contains_code' -> regenerate / abstain
        try:
            sb = self.sandbox()
        except RuntimeError as e:
            resp.tools.append(ToolOutput("code", "generated but NOT executed: no sandbox (install Docker)", None,
                                         str(e), status="unavailable", error=str(e)))
            return static_ok[0][1]
        for i, cand, code in static_ok:
            t = time.perf_counter()
            rep = sb.run_tests(code[1], code[0], tests or [{"input": "", "output": ""}])
            ms = (time.perf_counter() - t) * 1000
            self.ctrl.observe_latency("code", ms)
            ok = rep.all_passed if tests else rep.compiled and (rep.results[0]["error"] in ("", None))
            self.ctrl.observe_verification("code", ok)
            resp.tools.append(ToolOutput("code", f"candidate {i + 1}: {rep.passed}/{rep.total} tests "
                                         f"({rep.backend})" if tests else f"candidate {i + 1}: "
                                         f"{'runs' if ok else 'fails'} ({rep.backend})", ok,
                                         rep.compile_error or str(rep.results[:3]), ms, input=query))
            if ok:
                return cand
        return static_ok[0][1]

    @torch.no_grad()
    def _update_lstm(self, query, reply, task):
        if self.model.memory is None or self.lstm_state is None:
            return
        # identical to training (trainer._conv_turns): same template, system prompt and fitting
        from krishna.training.data import fit_chat
        ids, _ = fit_chat(self.tok, [{"role": "user", "content": query}, {"role": "assistant", "content": reply}],
                          task, None, self.model.cfg.max_seq_len - 1)
        ids = ids[:-1]
        x = torch.tensor(ids, device=self.device)[None]
        out = self.model(x, task_ids=torch.tensor([TASK_INDEX.get(task, 0)], device=self.device),
                         mem_state=self.lstm_state, return_hidden=True)
        self.lstm_state = self.model.memory.update(out["hidden"].float(), torch.ones_like(x, dtype=torch.bool),
                                                   self.lstm_state)
        self.turns += 1
        self.memory.save_state(self.session, self.lstm_state, self.turns)

    def reset(self):
        self.history = []
        from krishna.brain.hcce import CognitiveState
        self.cog_state, self._last_turn = CognitiveState(), None
        if self.model is not None and self.model.memory is not None:
            self.lstm_state, self.turns = self.model.memory.init_state(1, self.device), 0
        self.memory.reset_session(self.session)

