"""Knowledge graph: provenance, extraction, GNN layers, link prediction, multi-hop."""
import torch

from krishna.brain import graph as G


def test_store_keeps_provenance_and_verification():
    kg = G.KnowledgeGraph()
    kg.add("Paris", "located_in", "France", "wikipedia:Paris", verified=True)
    kg.add("Paris", "located_in", "Germany", "model:friendlm", verified=False, confidence=0.3)
    assert len(kg.triples(verified_only=True)) == 1
    assert {t[3] for t in kg.triples()} == {"wikipedia:Paris", "model:friendlm"}


def test_extraction_is_deterministic_with_provenance():
    out = G.extract_triples("Paris is in France. A dog is a mammal. Asha is the mother of Ravi.")
    assert ("Paris", "located_in", "France") in [t[:3] for t in out]
    assert ("Asha", "mother_of", "Ravi") in [t[:3] for t in out]
    assert all(t[3] for t in out)


def test_gnn_layers_shapes_and_message_passing():
    x = torch.randn(5, 8)
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]])
    rel = torch.tensor([0, 1, 0])
    for layer in (G.GCNLayer(8, 4), G.GATLayer(8, 4), G.RGCNLayer(8, 4, 2)):
        y = layer(x, edges, 2, rel)
        assert y.shape == (5, 4)
        x2 = x.clone()
        x2[0] += 5.0
        y2 = layer(x2, edges, 2, rel)
        assert not torch.allclose(y[1], y2[1]) and torch.allclose(y[4], y2[4], atol=1e-6)   # 4 is isolated


def test_link_prediction_beats_chance_on_heldout_compositions():
    ents, rels, train, test = G.family_graph(30, seed=0)
    m = G.train_link_prediction(train, len(ents), len(rels), epochs=300, d=32, seed=0)
    known = set(train) | set(test)
    r = G.link_prediction_metrics(m, test, known, len(ents))
    chance_mrr = sum(1 / k for k in range(1, len(ents) + 1)) / len(ents)
    assert r["mrr"] > 3 * chance_mrr, (r, chance_mrr)


def test_multi_hop_paths_use_verified_edges_only():
    kg = G.KnowledgeGraph()
    kg.add("A", "parent_of", "B", "doc1", True)
    kg.add("B", "parent_of", "C", "doc2", True)
    kg.add("A", "parent_of", "C", "model", False)
    paths = G.multi_hop(kg, "A", "C")
    assert paths and all(len(p) == 2 for p in paths) and paths[0][0][3] == "doc1"
