"""Flower NumPyClient for FedDDI-GNN"""

from __future__ import annotations

import logging
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from flwr.client import NumPyClient
from flwr.common import Scalar

from src.training.trainer import Trainer

logger = logging.getLogger(__name__)


_ENCODER_AGG_KEYS = frozenset(["convs", "feature_proj"])
_PREDICTOR_AGG_KEYS = frozenset(["mlp"])


def round_lr_factor(
    server_round: int,
    epoch_in_round: int,
    local_epochs: int,
    num_rounds: int,
    floor: float = 0.05,
) -> float:
    """Cosine learning-rate factor over the whole run, from 1.0 at the first local epoch of round 1 to
    `floor` after the last epoch of the last round. Each round continues where the previous one ended.
    """
    total = max(num_rounds * local_epochs, 1)
    t = min(max(server_round - 1, 0) * local_epochs + epoch_in_round, total)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t / total))


def _is_aggregated_encoder_param(name: str) -> bool:
    return any(key in name for key in _ENCODER_AGG_KEYS)


def _is_aggregated_predictor_param(name: str) -> bool:
    return any(key in name for key in _PREDICTOR_AGG_KEYS)


class FedDDIClient(NumPyClient):
    def __init__(
        self,
        cid: str,
        trainer: Trainer,
        local_epochs: int,
        device: torch.device,
        algorithm: str = "fedavg",
        mu: float = 0.0,
        num_rounds: int = 1,
        update_scale: float = 1.0,
        poison_target_edges: Optional[torch.Tensor] = None,
        drifted_node_mask: Optional[torch.Tensor] = None,
        c_id_int: Optional[int] = None,
        poisoning_simulator: Optional[object] = None,
        data_drift_simulator: Optional[object] = None,
        round_lr_decay: bool = False,
    ):
        self.cid = cid
        self.trainer = trainer
        self.local_epochs = local_epochs
        self.device = device
        self.algorithm = algorithm.lower()
        self.mu = mu
        self.num_rounds = num_rounds
        # Without this, every round restarts the learning rate at its base value, so it never decays
        # across the run and late rounds keep taking full-size steps.
        self.round_lr_decay = round_lr_decay

        self.update_scale = update_scale
        self.poison_target_edges = poison_target_edges
        # Fabricated (emerged) and suppressed (false-negative) edges move in opposite directions under
        # a successful attack, so they are also scored separately.
        self.poison_fabricated_edges: Optional[torch.Tensor] = None
        self.poison_suppressed_edges: Optional[torch.Tensor] = None
        self.c_id_int = c_id_int
        self.poisoning_simulator = poisoning_simulator
        self.data_drift_simulator = data_drift_simulator

        self.drifted_node_mask = drifted_node_mask

        self.encoder = trainer.encoder
        self.predictor = trainer.predictor
        self._agg_params: Optional[List[torch.nn.Parameter]] = None

        self._num_model_params: int = len(self.get_parameters(config={}))

        if not self.encoder.uses_fixed_features:
            logger.warning(
                "[Client %s] Encoder is in LEGACY EMBEDDING mode (no fixed features). "
                "Federated Hits@20 will be near-zero due to orthogonal client spaces. "
                "Set use_features=true and feature_types=[structural] to enable "
                "Feature Bootstrapping (fixed global features).",
                cid,
            )

    def _refresh_round_state(self, config: Dict[str, Scalar]) -> None:
        """Re-derive this round's poisoned dataset, update_scale, poison target edges, and drift
        delta from `config["server_round"]`
        """
        server_round = int(config.get("server_round", 0))

        if self.poisoning_simulator is not None and self.c_id_int is not None:
            current_datasets = self.poisoning_simulator.step(server_round)
            ds = current_datasets[self.c_id_int]
            self.trainer.split["train"]["edge"] = ds.edges.to(self.device)
            self.poison_fabricated_edges = (
                ds.emerged_edges if ds.emerged_edges.numel() else None
            )
            self.poison_suppressed_edges = (
                ds.false_negative_edges if ds.false_negative_edges.numel() else None
            )
            if ds.emerged_edges.numel() or ds.false_negative_edges.numel():
                self.poison_target_edges = torch.cat(
                    [ds.emerged_edges, ds.false_negative_edges], dim=0
                ).to(self.device)
            else:
                self.poison_target_edges = None
            self.update_scale = self.poisoning_simulator.update_scale(
                self.c_id_int, server_round
            )

        if self.data_drift_simulator is not None and self.c_id_int is not None:
            deltas = self.data_drift_simulator.step(server_round)
            self.encoder.set_feature_delta_(deltas.get(self.c_id_int))
            self.drifted_node_mask = self.data_drift_simulator.drifted_node_mask(
                self.c_id_int
            )

    def _aggregated_param_tensors(self) -> List[torch.nn.Parameter]:
        """Cached list of aggregated parameter tensors (supports __new__ construction in tests)."""
        agg = getattr(self, "_agg_params", None)
        if agg is None:
            agg = [
                param for name, param in self.encoder.named_parameters()
                if _is_aggregated_encoder_param(name)
            ] + [
                param for name, param in self.predictor.named_parameters()
                if _is_aggregated_predictor_param(name)
            ]
            self._agg_params = agg
        return agg

    def get_parameters(self, config: Dict[str, Scalar]) -> List[np.ndarray]:
        """Return the subset of parameters to be aggregated by the server"""
        return [p.detach().cpu().numpy() for p in self._aggregated_param_tensors()]

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """Install aggregated parameters received from the server."""
        agg = self._aggregated_param_tensors()
        if len(parameters) != len(agg):
            raise ValueError(f"Expected {len(agg)} parameter arrays, got {len(parameters)}")
        with torch.no_grad():
            for param, arr in zip(agg, parameters):
                param.copy_(torch.as_tensor(arr, dtype=param.dtype))

    def _sync_cuda(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Scalar],
    ) -> Tuple[List[np.ndarray], int, Dict[str, Scalar]]:
        """Install global weights, run local_epochs of SGD, return updated weights"""

        _t_fit0 = time.perf_counter()
        self._refresh_round_state(config)

        for group in self.trainer.optimizer.param_groups:
            group["params_backup_lr"] = group["lr"]
        self.trainer.optimizer.state.clear()
        for group in self.trainer.optimizer.param_groups:
            group["lr"] = group.get("params_backup_lr", self.trainer.cfg.training.lr)

        self.set_parameters(parameters)

        global_params_t: Optional[List[torch.Tensor]] = None
        if self.algorithm == "fedprox" and self.mu > 0.0:
            global_params_t = [
                torch.as_tensor(p, dtype=torch.float32).to(self.device)
                for p in parameters
            ]

        logger.info(
            "[Client %s] Starting local training (%s) for %d epochs",
            self.cid,
            self.algorithm,
            self.local_epochs,
        )

        for param_group in self.trainer.optimizer.param_groups:
            param_group["lr"] = self.trainer.cfg.training.lr

        if getattr(self, "round_lr_decay", False):
            rnd = int(config.get("server_round", 1))
            self.trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.trainer.optimizer,
                lambda k: round_lr_factor(rnd, k, self.local_epochs, self.num_rounds),
            )
        else:
            self.trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.trainer.optimizer,
                T_max=max(self.num_rounds * self.local_epochs, 1),
            )

        original_epochs = self.trainer.cfg.training.epochs
        self.trainer.cfg.training.epochs = self.local_epochs

        _t_train0 = time.perf_counter()
        loss = 0.0
        for _ in range(self.local_epochs):
            loss = self.trainer.train_epoch(
                fedprox_mu=self.mu if self.algorithm == "fedprox" else 0.0,
                global_params=global_params_t,
            )

        self.trainer.cfg.training.epochs = original_epochs
        _t_train = time.perf_counter() - _t_train0

        print(
            f"[timing] client {self.cid} round {int(config.get('server_round', -1))} fit: "
            f"setup {_t_train0 - _t_fit0:.2f}s train {_t_train:.2f}s "
            f"(epochs={self.local_epochs} dense_adj={getattr(self.trainer.encoder, 'use_dense_adj', '?')} "
            f"fast_neg={getattr(self.trainer, '_fast_neg', '?')})",
            flush=True,
        )

        new_params = self.get_parameters(config={})

        if self.update_scale != 1.0:
            new_params = [
                old + self.update_scale * (new - old)
                for old, new in zip(parameters, new_params)
            ]
            logger.info(
                "[Client %s] Malicious client — boosting returned update "
                "by update_scale=%.2f before aggregation.",
                self.cid,
                self.update_scale,
            )

        num_examples = int(self.trainer.edge_index.size(1))
        result = (
            new_params,
            num_examples,
            {"loss": float(loss), "cid": int(self.cid)},
        )

        return result

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Scalar],
        include_global: bool = True,
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        """Score the global model on the global validation set"""
        self._refresh_round_state(config)
        val_edges = self.trainer.split["valid"]["edge"].to(self.device)
        num_examples = int(val_edges.size(0))

        poison_target = getattr(self, "poison_target_edges", None)
        poison_fab = getattr(self, "poison_fabricated_edges", None)
        poison_sup = getattr(self, "poison_suppressed_edges", None)
        has_drift = self.drifted_node_mask is not None
        has_poison = (
            (poison_target is not None and poison_target.numel() > 0)
            or (poison_fab is not None and poison_fab.numel() > 0)
            or (poison_sup is not None and poison_sup.numel() > 0)
        )

        if not include_global and not has_drift and not has_poison:
            return 0.0, num_examples, {}

        self.set_parameters(parameters)

        from src.training.evaluate import score_edges

        self.encoder.eval()
        self.predictor.eval()
        batch_size = self.trainer.cfg.training.batch_size

        with torch.no_grad():
            h = self.encoder(self.trainer.edge_index.to(self.device))

            metrics: Dict[str, Scalar] = {}
            if include_global or has_drift:
                val_edges_neg = self.trainer.split["valid"]["edge_neg"].to(self.device)
                pos_scores = score_edges(
                    h, self.predictor, val_edges, batch_size, self.device, self.trainer.dist_enc
                )
                neg_scores = score_edges(
                    h, self.predictor, val_edges_neg, batch_size, self.device, self.trainer.dist_enc
                )

                def _hits20(pos_s: torch.Tensor) -> float:
                    res = self.trainer.evaluator.eval({"y_pred_pos": pos_s, "y_pred_neg": neg_scores})
                    norm = {k.replace("hits@", "Hits@"): float(v) for k, v in res.items()}
                    return float(norm.get("Hits@20", 0.0))

                if include_global:
                    global_val_h20 = _hits20(pos_scores)
                    metrics["Hits@20"] = global_val_h20
                    logger.info(
                        "[Client %s] evaluate — federated Val Hits@20: %.4f",
                        self.cid,
                        global_val_h20,
                    )

                if has_drift:
                    assert self.drifted_node_mask is not None
                    mask = self.drifted_node_mask.to(self.device)
                    incident = (mask[val_edges[:, 0]] | mask[val_edges[:, 1]]).cpu()
                    n_drift = int(incident.sum().item())
                    if n_drift > 0:
                        metrics["drift_region_Hits@20"] = _hits20(pos_scores[incident])
                        metrics["drift_region_n"] = n_drift
                        logger.info(
                            "[Client %s] evaluate — drift-region Val Hits@20: %.4f (n=%d)",
                            self.cid,
                            metrics["drift_region_Hits@20"],
                            n_drift,
                        )

                    n_non_drift = num_examples - n_drift
                    if n_non_drift > 0:
                        metrics["non_drift_region_Hits@20"] = _hits20(pos_scores[~incident])
                        metrics["non_drift_region_n"] = n_non_drift

            if poison_target is not None and poison_target.numel() > 0:
                logits = score_edges(
                    h, self.predictor, poison_target.to(self.device),
                    batch_size, self.device, self.trainer.dist_enc, to_cpu=False,
                )
                mean_prob = float(torch.sigmoid(logits).mean().item())
                n_target = int(poison_target.size(0))
                metrics["poison_attack_mean_prob"] = mean_prob
                metrics["poison_attack_n"] = n_target
                logger.info(
                    "[Client %s] evaluate — poisoning attack mean_prob: %.4f (n=%d)",
                    self.cid,
                    mean_prob,
                    n_target,
                )

            for key, edges in (
                ("poison_fabricated_mean_prob", poison_fab),
                ("poison_suppressed_mean_prob", poison_sup),
            ):
                if edges is not None and edges.numel() > 0:
                    logits = score_edges(
                        h, self.predictor, edges.to(self.device),
                        batch_size, self.device, self.trainer.dist_enc, to_cpu=False,
                    )
                    metrics[key] = float(torch.sigmoid(logits).mean().item())

        return 0.0, num_examples, metrics
