"""Concept engine (compositional generalisation) and world model / goal agent."""
import random

import torch

from krishna.brain import concepts as CC
from krishna.brain import world_model as W


def test_concept_engine_generalises_to_unseen_pairs():
    vocab = sorted({w for e in [CC.make_example(random.Random(i)) for i in range(400)]
                    for w in e["text"].lower().replace(",", " ").replace(".", " ").split()} | set(CC.FINE) | set(CC.COLOURS))
    torch.manual_seed(0)                                   # encoder init must not depend on earlier tests
    enc = CC.BagEncoder(vocab, 64)
    cm, ev = CC.train_concepts(enc, 64, steps=300, extra_params=enc.parameters())
    assert ev["seen_pairs"]["fine_acc"] > 0.9
    assert ev["unseen_pairs"]["fine_acc"] > 0.8 and ev["unseen_pairs"]["colour_acc"] > 0.8   # never-seen combos
    assert ev["unseen_pairs"]["prop_acc"] > 0.9                                               # via bottleneck only


def test_bottleneck_props_depend_only_on_concepts():
    cm = CC.ConceptModule(16)
    h = torch.randn(4, 16)
    out = cm(h)
    assert torch.allclose(out["props"], cm.bottleneck_to_props(out["concepts"]))


def test_world_model_predicts_and_agent_reaches_goal():
    torch.manual_seed(0)
    data = W.collect(n_envs=300, steps=25, n=5, seed=0)
    m = W.train_world_model(data, n=5, epochs=12)
    acc = W.rollout_accuracy(m, n_envs=40, horizon=3, n=5)
    assert acc["step_acc"][0] > 0.8                                     # one-step prediction on unseen maps
    solved, total = 0, 0
    for s in range(15):
        env = W.GridWorld(5, seed=5000 + s)
        if not env.reachable():
            continue
        total += 1
        solved += W.GoalAgent(m).solve(env)["solved"]
    assert total and solved / total > 0.5                              # verified by the REAL environment


def test_agent_reports_failure_honestly_when_goal_unreachable():
    env = W.GridWorld(5, seed=1)
    env.walls |= {(env.goal[0] + di, env.goal[1] + dj) for di, dj in W.ACTIONS
                  if 0 <= env.goal[0] + di < 5 and 0 <= env.goal[1] + dj < 5} - {env.start}
    if env.start in env.walls:
        env.walls.discard(env.start)
    torch.manual_seed(0)
    m = W.train_world_model(W.collect(50, 10, 5), n=5, epochs=2)
    r = W.GoalAgent(m, max_replans=2, max_steps=20).solve(env)
    assert r["solved"] is False and r["optimal"] is None
