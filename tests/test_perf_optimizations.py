"""Fast unit tests for single-pass client evaluation, in-place param copy, and probe ranking loss."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.models.encoder import GraphSAGEEncoder
from src.models.predictor import NeuralLinkPredictor
from src.training.caga import make_probe_loss_fn, pairwise_rank_loss
from src.training.caga_probe import compute_block_index_map, probe_rank_loss_on_arrays, score_arrays_on_probe
from src.training.evaluate import evaluate as eval_fn
from src.training.evaluate import score_edges
from src.training.fl_client import FedDDIClient
from src.training.trainer import Trainer


class _StubEvaluator:
    def eval(self, d):
        pos, neg = d["y_pred_pos"], d["y_pred_neg"]
        if neg.numel() == 0:
            return {"hits@20": 0.0}
        k = min(20, neg.numel())
        thresh = torch.topk(neg, k).values.min()
        return {"hits@20": float((pos > thresh).float().mean().item())}


def _make_trainer(seed: int = 0) -> Trainer:
    torch.manual_seed(seed)
    n, e, h, d = 30, 80, 16, 8
    src = torch.randint(0, n, (e,))
    dst = torch.randint(0, n, (e,))
    edge_index = torch.stack([src, dst], dim=0)
    feats = torch.randn(n, d)
    edges_t = edge_index.t()
    neg = torch.stack([torch.randint(0, n, (12,)), torch.randint(0, n, (12,))], dim=1)
    split = {
        "train": {"edge": edges_t[:48]},
        "valid": {"edge": edges_t[48:64], "edge_neg": neg},
        "test": {"edge": edges_t[64:], "edge_neg": neg},
    }
    cfg = OmegaConf.create({
        "model": {"hidden_dim": h, "num_layers": 2, "dropout": 0.0, "normalize": False},
        "predictor": {"hidden_dim": h, "num_layers": 2, "dropout": 0.0},
        "dataset": {"num_anchors": 0},
        "training": {
            "lr": 0.01, "weight_decay": 0.0, "epochs": 1,
            "batch_size": 32, "num_neg_samples": 1,
            "save_dir": "/tmp/test_perf_opt_ckpt", "grad_clip": 1.0,
        },
    })
    enc = GraphSAGEEncoder(num_nodes=n, hidden_dim=h, num_layers=2, dropout=0.0, node_features=feats)
    pred = NeuralLinkPredictor(emb_dim=h, hidden_dim=h, num_layers=2, dropout=0.0)
    return Trainer(enc, pred, edge_index, split, _StubEvaluator(), cfg, torch.device("cpu"))


def test_score_edges_empty_and_to_cpu_flag():
    tr = _make_trainer()
    h = tr.encoder(tr.edge_index)
    empty = torch.empty((0, 2), dtype=torch.long)
    out_cpu = score_edges(h, tr.predictor, empty, 16, "cpu", to_cpu=True)
    out_dev = score_edges(h, tr.predictor, empty, 16, "cpu", to_cpu=False)
    assert out_cpu.shape == (0,) and out_dev.shape == (0,)

    edges = tr.split["valid"]["edge"]
    s1 = score_edges(h, tr.predictor, edges, 8, "cpu", to_cpu=True)
    s2 = score_edges(h, tr.predictor, edges, 8, "cpu", to_cpu=False)
    assert torch.allclose(s1, s2)


def test_set_parameters_updates_inplace_and_validates_length():
    tr = _make_trainer()
    client = FedDDIClient(cid="0", trainer=tr, local_epochs=1, device=torch.device("cpu"))
    orig_ids = [id(p) for p in client._aggregated_param_tensors()]
    new_arrays = [np.full_like(a, 0.25) for a in client.get_parameters({})]
    client.set_parameters(new_arrays)
    assert [id(p) for p in client._aggregated_param_tensors()] == orig_ids
    for p in client._aggregated_param_tensors():
        assert torch.allclose(p, torch.full_like(p, 0.25))
    with pytest.raises(ValueError):
        client.set_parameters(new_arrays[:-1])


def test_client_evaluate_single_encoder_pass_matches_separate_eval():
    tr = _make_trainer(seed=4)
    client = FedDDIClient(cid="0", trainer=tr, local_epochs=1, device=torch.device("cpu"))
    params = client.get_parameters({})

    mask = torch.zeros(tr.encoder.num_nodes, dtype=torch.bool)
    mask[:10] = True
    client.drifted_node_mask = mask
    client.poison_fabricated_edges = tr.split["valid"]["edge"][:4]
    client.poison_suppressed_edges = tr.split["valid"]["edge"][4:8]
    client.poison_target_edges = tr.split["valid"]["edge"][:8]

    orig_forward = tr.encoder.forward
    calls = {"n": 0}

    def counted_forward(edge_index):
        calls["n"] += 1
        return orig_forward(edge_index)

    tr.encoder.forward = counted_forward  # type: ignore[method-assign]
    _, n_ex, metrics = client.evaluate(params, {})
    assert calls["n"] == 1
    assert n_ex == tr.split["valid"]["edge"].size(0)

    tr.encoder.forward = orig_forward  # type: ignore[method-assign]
    val_edges = tr.split["valid"]["edge"]
    val_neg = tr.split["valid"]["edge_neg"]
    inc = mask[val_edges[:, 0]] | mask[val_edges[:, 1]]
    ref_global = eval_fn(tr.encoder, tr.predictor, tr.edge_index, val_edges, val_neg, tr.evaluator, 32, "cpu")
    ref_drift = eval_fn(tr.encoder, tr.predictor, tr.edge_index, val_edges[inc], val_neg, tr.evaluator, 32, "cpu")
    ref_nondrift = eval_fn(tr.encoder, tr.predictor, tr.edge_index, val_edges[~inc], val_neg, tr.evaluator, 32, "cpu")
    assert metrics["Hits@20"] == pytest.approx(ref_global["Hits@20"])
    assert metrics["drift_region_Hits@20"] == pytest.approx(ref_drift["Hits@20"])
    assert metrics["non_drift_region_Hits@20"] == pytest.approx(ref_nondrift["Hits@20"])
    assert "poison_attack_mean_prob" in metrics
    assert "poison_fabricated_mean_prob" in metrics
    assert "poison_suppressed_mean_prob" in metrics


def test_client_evaluate_include_global_false_skips_when_no_diag():
    tr = _make_trainer(seed=5)
    client = FedDDIClient(cid="0", trainer=tr, local_epochs=1, device=torch.device("cpu"))
    params = client.get_parameters({})
    _, _, metrics = client.evaluate(params, {}, include_global=False)
    assert metrics == {}


def test_probe_rank_loss_on_arrays_matches_numpy_pairwise_rank_loss():
    tr = _make_trainer(seed=7)
    block_map = compute_block_index_map(tr.encoder, tr.predictor)
    probe = torch.cat([tr.split["valid"]["edge"][:10], tr.split["valid"]["edge_neg"][:10]], dim=0)
    arrays = [np.random.default_rng(1).normal(0, 0.2, size=p.shape).astype(np.float32)
              for p in FedDDIClient("0", tr, 1, torch.device("cpu")).get_parameters({})]

    logits = score_arrays_on_probe(tr, block_map, arrays, probe)
    ref = pairwise_rank_loss(logits, 10)
    got = probe_rank_loss_on_arrays(tr, block_map, arrays, probe, 10)
    loss_fn = make_probe_loss_fn(tr, block_map, probe)
    got_fn = loss_fn(arrays)

    assert np.allclose(got, ref, atol=1e-6, rtol=1e-6)
    assert np.allclose(got_fn, ref, atol=1e-6, rtol=1e-6)
