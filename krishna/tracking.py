"""Experiment tracking in SQLite: every run, every metric, every routing decision.

Your paper's tables and figures should be generated from this database, so
every number is traceable to a real run (never typed in by hand).
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager

from krishna.config import STATE_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, stage TEXT, model TEXT, config TEXT,
    started REAL, finished REAL, status TEXT);
CREATE TABLE IF NOT EXISTS metrics(run_id INTEGER, step INTEGER, name TEXT, value REAL, t REAL);
CREATE TABLE IF NOT EXISTS activity(day TEXT, kind TEXT, amount REAL, ok INTEGER);
CREATE TABLE IF NOT EXISTS routing(t REAL, query TEXT, probs TEXT, strategy TEXT, score REAL,
    latency_ms REAL);
CREATE INDEX IF NOT EXISTS ix_metrics ON metrics(run_id, name);
"""


@contextmanager
def db():
    STATE_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(STATE_DB, timeout=30)
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def start_run(stage: str, model: str, config: dict) -> int:
    with db() as c:
        cur = c.execute("INSERT INTO runs(stage,model,config,started,status) VALUES(?,?,?,?,?)",
                        (stage, model, json.dumps(config, default=str), time.time(), "running"))
        return cur.lastrowid


def finish_run(run_id: int, status: str = "finished") -> None:
    with db() as c:
        c.execute("UPDATE runs SET finished=?, status=? WHERE id=?", (time.time(), status, run_id))
    log_activity("train", 1, ok=status == "finished")


def log_metrics(run_id: int, step: int, **metrics) -> None:
    t = time.time()
    with db() as c:
        c.executemany("INSERT INTO metrics VALUES(?,?,?,?,?)",
                      [(run_id, step, k, float(v), t) for k, v in metrics.items()])


def log_activity(kind: str, amount: float = 1, ok: bool = True) -> None:
    with db() as c:
        c.execute("INSERT INTO activity VALUES(?,?,?,?)", (time.strftime("%Y-%m-%d"), kind, amount, int(ok)))


def log_routing(query: str, probs: dict, strategy: str, score: float, latency_ms: float) -> None:
    with db() as c:
        c.execute("INSERT INTO routing VALUES(?,?,?,?,?,?)",
                  (time.time(), query[:500], json.dumps(probs), strategy, score, latency_ms))


def recent_runs(limit: int = 20):
    with db() as c:
        return c.execute("SELECT id, stage, model, status, started, finished FROM runs "
                         "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()


def run_metric(run_id: int, name: str):
    with db() as c:
        return c.execute("SELECT step, value FROM metrics WHERE run_id=? AND name=? ORDER BY step",
                         (run_id, name)).fetchall()


def activity_by_day(kind: str | None = None):
    with db() as c:
        q = "SELECT day, SUM(amount), MIN(ok) FROM activity " + ("WHERE kind=? " if kind else "") + "GROUP BY day"
        return c.execute(q, (kind,) if kind else ()).fetchall()
