"""Small-scale CPU pilot comparing FedAvg, norm clipping, FLTrust, CAGA and other robust baselines
(LFR, ERR, Zeno, Krum, coordinate median, trimmed mean) without Flower or a GPU.

Client training, attack simulation and aggregation use the repository's own code (FedDDIClient,
PoisoningSimulator, DataDriftSimulator, caga_round, fltrust_aggregate, clip_and_average). Only the
Flower/Ray orchestration is replaced by a sequential loop, and the model and data are scaled down.
Results are an early signal for deciding whether to spend GPU time, not results for the paper.

Example:
    python scripts/cpu_pilot.py --method caga --cond joint --seed 0 --out results/cpu_pilot
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import journal_protocol as jp  # noqa: E402
from src.data.data_drift import DataDriftSimulator, FeatureDriftEvent  # noqa: E402
from src.data.dataset import get_edge_split, load_dataset  # noqa: E402
from src.data.features import compute_fixed_global_features  # noqa: E402
from src.data.local_observations import (  # noqa: E402
    LocalObservationDataset,
    build_edge_lookup,
    generate_client_observations,
    sample_observations,
)
from src.data.poisoning import (  # noqa: E402
    SERVER_CORRUPTIONS,
    PoisonEvent,
    PoisoningSimulator,
    RiskIndex,
    corrupt_server_data,
)
from src.training.caga import CAGAHyperparams, caga_round, make_probe_loss_fn  # noqa: E402
from src.training.caga_probe import (  # noqa: E402
    compute_block_index_map,
    probe_seed,
    sample_probe_edges,
    sample_risk_probe,
)
from src.training.caga import pairwise_rank_loss  # noqa: E402
from src.training.caga_probe import score_arrays_on_probe  # noqa: E402
from src.training.evaluate import score_edges  # noqa: E402
from src.training.fl_client import FedDDIClient  # noqa: E402
from src.training.fltrust import fltrust_aggregate  # noqa: E402
from src.training.robust_aggregation import (  # noqa: E402
    anchor_correct,
    centered_clip_aggregate,
    clip_and_average,
    dnc_aggregate,
    err_aggregate,
    flame_aggregate,
    freqfed_aggregate,
    fedval_aggregate,
    krum_aggregate,
    lfr_aggregate,
    median_aggregate,
    probe_auroc_error,
    trimmed_mean_aggregate,
    zeno_aggregate,
)
from src.training import safety_metrics as sm  # noqa: E402
from src.training.model_attacks import (
    ATTACKS as MODEL_ATTACKS,
    apply_model_attack,
    trust_cone_update,
)  # noqa: E402
from src.training.trainer import build_client_trainer  # noqa: E402
from src.utils.utils import seed_everything  # noqa: E402

METHODS = (
    "fedavg",
    "fedavg_root",
    "normclip",
    "fltrust",
    "caga",
    "caga_noblock",
    "lfr",
    "err",
    "zeno",
    "krum",
    "median",
    "trimmed",
    "fedval",
    "anchor",
    "cclip",
    "dnc",
    "flame",
    "freqfed",
)
# Methods that reserve clean server ("root") edges: CAGA and FLTrust train or probe on them; LFR, ERR
# and Zeno score candidates on the same probe CAGA uses.
# FedVal scores clients per risk class of the same probe; the risk-anchored method trains on root edges.
ROOT_METHODS = (
    "caga",
    "caga_noblock",
    "fltrust",
    "fedavg_root",
    "lfr",
    "err",
    "zeno",
    "fedval",
    "anchor",
)
PROBE_METHODS = ("caga", "caga_noblock", "lfr", "err", "zeno", "fedval")
DRIFT_LEVELS = jp.DRIFT_LEVELS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--cond", choices=tuple(jp.CONDITIONS), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--drift-level",
        choices=tuple(DRIFT_LEVELS),
        default=jp.PROTOCOL["drift_strength"],
    )
    p.add_argument("--out", default="results/cpu_pilot")
    p.add_argument("--data", default=os.path.join(ROOT, "data"))
    p.add_argument("--dataset", choices=("ogbl-ddi", "drugbank"), default="ogbl-ddi")
    p.add_argument(
        "--db-dir",
        default="drugbank",
        help="Folder under --data holding the labelled DDI build (drugbank, or ddinter_graph for DDInter).",
    )
    p.add_argument(
        "--split", choices=("random", "cold"), default="random", help="DrugBank split."
    )
    p.add_argument("--num-clients", type=int, default=10)
    p.add_argument(
        "--all-edges",
        action="store_true",
        help="Centralized ceiling: the single client trains on every training edge (no class-skewed "
        "sampling); needs --num-clients 1.",
    )
    p.add_argument(
        "--fixed-client-data",
        action="store_true",
        help="Under a poisoning attack, every client keeps its own fixed observations each round (as with no "
        "attack) instead of re-sampling them each round from all training edges, server pairs included.",
    )
    p.add_argument(
        "--partition",
        choices=("sampled", "disjoint"),
        default="sampled",
        help="disjoint: the client pool is split so no pair is held by two clients (per-class Dirichlet "
        "split, same alpha); needs --fixed-client-data and ignores --obs-per-client.",
    )
    p.add_argument(
        "--save-scores",
        action="store_true",
        help="Write the last round's test scores, risk classes, drug ATC classes and threshold to scores.npz.",
    )
    # Revision 2 (2026-11-22, professor's review): imperfect server data, systemic under-reporting and
    # heterogeneous centres. See RESPONSE_TO_PROFESSOR.md.
    p.add_argument(
        "--server-corrupt",
        choices=SERVER_CORRUPTIONS,
        default=None,
        help="Corrupt the server's trusted pairs (risk_noise, risk_downgrade, drop, drop_high, fake); "
        "evaluation labels stay clean. Needs a method that uses server data.",
    )
    p.add_argument(
        "--server-corrupt-frac",
        type=float,
        default=0.0,
        help="Share corrupted (e.g. 0.05, 0.1, 0.2).",
    )
    p.add_argument(
        "--underreport-clients",
        type=int,
        nargs="*",
        default=[],
        help="Clients that under-report (any client, drifted ones included); they are not counted as "
        "attackers by the defenses that need a count.",
    )
    p.add_argument(
        "--underreport-rho",
        type=float,
        default=0.8,
        help="Share each of them leaves out.",
    )
    p.add_argument(
        "--underreport-rho-range",
        type=float,
        nargs=2,
        default=None,
        help="Draw each under-reporting client's share from Uniform(lo, hi) instead (seeded).",
    )
    p.add_argument(
        "--underreport-scope",
        choices=("high", "all"),
        default="high",
        help="high: leave out Major pairs only; all: leave out pairs of any severity at random.",
    )
    p.add_argument(
        "--underreport-start",
        type=int,
        default=1,
        help="First round of under-reporting.",
    )
    p.add_argument(
        "--client-size-range",
        type=int,
        nargs=2,
        default=None,
        help="Each client holds a log-uniform number of pairs in [lo, hi] (seeded); needs "
        "--fixed-client-data.",
    )
    p.add_argument(
        "--client-high-range",
        type=float,
        nargs=2,
        default=None,
        help="Each client's share of Major pairs is drawn from Uniform(lo, hi) (seeded); needs "
        "--fixed-client-data and risk labels.",
    )
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--attack-start", type=int, default=15)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--obs-per-client", type=int, default=20_000)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument(
        "--poison-strength", choices=("moderate", "strong"), default="moderate"
    )
    p.add_argument(
        "--poisoned-count",
        type=int,
        default=None,
        help="Keep only the first K of the protocol's poisoned clients (e.g. 1 for a single attacker).",
    )
    p.add_argument(
        "--extra-poisoned",
        type=int,
        nargs="*",
        default=[],
        help="More poisoned clients; each copies the protocol's poison events in turn.",
    )
    p.add_argument(
        "--no-boost",
        action="store_true",
        help="Poisoned clients send normal-size updates.",
    )
    p.add_argument(
        "--round-lr-decay",
        action="store_true",
        help="Cosine learning-rate decay across rounds.",
    )
    p.add_argument(
        "--lie-clients",
        type=int,
        nargs="*",
        default=[],
        help="Clients running the 'A Little Is Enough' attack from --attack-start onwards.",
    )
    p.add_argument(
        "--lie-z",
        type=float,
        default=None,
        help="Override the attack's z (default: the paper's value for the number of attackers).",
    )
    p.add_argument(
        "--model-attack",
        choices=MODEL_ATTACKS,
        default=None,
        help="Replace --model-attack-clients' updates from --attack-start on (step 7 attacks).",
    )
    p.add_argument("--model-attack-clients", type=int, nargs="*", default=[])
    p.add_argument(
        "--conv",
        choices=("sage", "gcn", "gat"),
        default="sage",
        help="Encoder layers: GraphSAGE (default), GCN or GAT (the other architectures).",
    )
    p.add_argument(
        "--trust-cone-cos",
        type=float,
        default=None,
        help="Adaptive attack against HARBOR/FLTrust: --model-attack-clients send a high-risk-suppressing "
        "update at this cosine to their estimate of the server's (risk-enriched) update.",
    )
    p.add_argument("--ipm-eps", type=float, default=0.5)
    p.add_argument("--gauss-scale", type=float, default=1.0)
    p.add_argument(
        "--on-off",
        default=None,
        help="Poisoned clients attack only in these rounds, e.g. '12-20,30-40' (on-off attacker).",
    )
    p.add_argument(
        "--adaptive-hide",
        action="store_true",
        help="Adaptive hiders: each round, blend the hiding update with the honest mean as far as their "
        "estimated harm stays under the harm-reputation gate's limit.",
    )
    p.add_argument(
        "--adaptive-margin",
        type=float,
        default=0.9,
        help="Adaptive hiders aim at this fraction of the estimated limit.",
    )
    p.add_argument(
        "--adaptive-knows-probe",
        action="store_true",
        help="Adaptive hiders estimate harm on the server's probe of the round (only possible without a "
        "secret probe); otherwise on their own high-risk pairs.",
    )
    p.add_argument(
        "--hide-high",
        type=float,
        default=0.0,
        help="Poisoned clients drop this share of their own high-risk positives (DrugBank); "
        "replaces the class-based suppress/emerge attack.",
    )
    p.add_argument(
        "--fabricate-high",
        type=float,
        default=0.0,
        help="Poisoned clients add this share of fake interactions between drugs from high-risk "
        "ATC class pairs (DrugBank); replaces the class-based suppress/emerge attack.",
    )
    p.add_argument(
        "--byz-c",
        type=int,
        default=None,
        help="Attackers assumed by LFR/ERR (c), Zeno (b) and Krum (f). Default: the true number of "
        "attackers, or 2 when there are none.",
    )
    p.add_argument("--zeno-rho", type=float, default=0.0005)
    p.add_argument(
        "--trim",
        type=float,
        default=0.2,
        help="Trimmed mean: share dropped from each end.",
    )
    p.add_argument(
        "--anchor-base",
        choices=("fltrust", "fedavg", "none"),
        default="fltrust",
        help="Risk-anchored aggregation: the aggregate the server corrects; 'none' is the server-only "
        "control (the server trains on its own sample and ignores the clients).",
    )
    p.add_argument(
        "--anchor-high-frac",
        type=float,
        default=0.5,
        help="Share of high-risk pairs in the server's anchoring sample (the root's own share is ~0.25).",
    )
    p.add_argument(
        "--anchor-kappa",
        type=float,
        default=1.0,
        help="Cap on the anchoring step, relative to the norm of the aggregate's update.",
    )
    p.add_argument(
        "--anchor-feedback",
        type=int,
        choices=(0, 1),
        default=1,
        help="0: the anchored model is only deployed (evaluated); training continues from the base "
        "aggregate (a server fine-tune that is not fed back).",
    )
    p.add_argument(
        "--fltrust-high-frac",
        type=float,
        default=None,
        help="FLTrust's server sample with this share of high-risk pairs (default: the root's own mix).",
    )
    p.add_argument(
        "--client-high-weight",
        type=float,
        default=1.0,
        help="Honest clients weight high-risk positives by this factor in their loss (batch-normalised).",
    )
    p.add_argument(
        "--log-cch",
        action="store_true",
        help="Log every client's Counterfactual Clinical Harm each round (leave-one-out).",
    )
    p.add_argument(
        "--cch-anchor",
        type=int,
        default=2000,
        help="High-risk validation positives (and as many validation negatives) in the CCH anchor.",
    )
    p.add_argument("--root-frac", type=float, default=0.12)
    p.add_argument("--probe-size", type=int, default=4000)
    p.add_argument("--caga-tol-z", type=float, default=2.0)
    p.add_argument("--caga-tol-rel", type=float, default=0.0)
    p.add_argument("--caga-warmup", type=int, default=0)
    p.add_argument(
        "--caga-class-aware",
        action="store_true",
        help="Judge each client on its own drug classes.",
    )
    p.add_argument(
        "--caga-reputation",
        action="store_true",
        help="Gate only clients with a bad running record.",
    )
    p.add_argument("--caga-rep-beta", type=float, default=0.7)
    p.add_argument("--caga-rep-threshold", type=float, default=1.0)
    p.add_argument(
        "--caga-outlier",
        action="store_true",
        help="Only clients whose leave-one-out effect is a robust outlier across clients may be gated.",
    )
    p.add_argument("--caga-outlier-k", type=float, default=3.0)
    p.add_argument(
        "--caga-baseline",
        action="store_true",
        help="With --caga-outlier: subtract each client's warm-up score first.",
    )
    p.add_argument(
        "--caga-final-check",
        choices=("z", "cap"),
        default="z",
        help="CAGA's final step-size check: paired test (z) or only the divergence cap (cap).",
    )
    p.add_argument(
        "--caga-harm-gate",
        action="store_true",
        help="Harm-gated CAGA (Paper A): gate only clients whose CCH on the probe exceeds the tolerance.",
    )
    p.add_argument(
        "--caga-harm-tol",
        type=float,
        default=0.01,
        help="CCH tolerance as a share of the probe's high-risk positives.",
    )
    p.add_argument("--caga-harm-mode", choices=("loo", "solo"), default="loo")
    p.add_argument(
        "--caga-harm-rep",
        action="store_true",
        help="Gate on each client's running mean harm, relative to the median client's.",
    )
    p.add_argument("--caga-harm-rep-delta", type=float, default=0.2)
    p.add_argument(
        "--caga-probe-high-frac",
        type=float,
        default=0.5,
        help="With --caga-harm-gate: share of probe positives drawn from high-risk pairs.",
    )
    p.add_argument(
        "--caga-secret-probe",
        action="store_true",
        help="Seed each round's probe with a server secret instead of the round number.",
    )
    p.add_argument(
        "--device", default="cpu", help="cpu or cuda; GPU runs use the same protocol."
    )
    p.add_argument("--clip-multiplier", type=float, default=1.5)
    p.add_argument(
        "--root-obs",
        type=int,
        default=None,
        help="Root edges the server trains on per round (FLTrust, fedavg_root); default: --obs-per-client.",
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--tag",
        default="",
        help="Suffix for the run name, e.g. a hyperparameter setting.",
    )
    return p.parse_args()


def make_cfg(a: argparse.Namespace, save_dir: str) -> Any:
    return OmegaConf.create(
        {
            "dataset": {"num_anchors": 0},
            "model": {
                "hidden_dim": a.hidden,
                "num_layers": 2,
                "dropout": 0.3,
                "normalize": False,
                "conv": a.conv,
            },
            "predictor": {"hidden_dim": a.hidden, "num_layers": 3, "dropout": 0.3},
            "training": {
                "batch_size": a.batch_size,
                "num_neg_samples": 1,
                "lr": a.lr,
                "weight_decay": 0.0,
                "epochs": 1,
                "save_dir": save_dir,
                "grad_clip": 1.0,
            },
            "perf": {"dense_adj": True, "fast_negatives": True},
        }
    )


def load_features(
    data_root: str, edge_index: torch.Tensor, num_nodes: int, seed: int
) -> torch.Tensor:
    path = os.path.join(
        data_root, f"fixed_features_cache_n{num_nodes}_a32_s16_seed{seed}.pt"
    )
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    feats = compute_fixed_global_features(
        edge_index.cpu(), num_nodes, num_anchors=32, num_spectral=16, seed=seed
    )
    torch.save(feats, path)
    return feats


def build_events(a: argparse.Namespace, num_features: int = 50):
    P = dict(
        jp.PROTOCOL,
        attack_start=a.attack_start,
        poison_strength=a.poison_strength,
        drift_strength=a.drift_level,
    )
    poison_specs, drift_specs = jp.build_specs(P)
    pk, dk = jp.CONDITIONS[a.cond]
    poison = [
        PoisonEvent(
            client_id=s["client_id"],
            start_round=s["start_round"],
            suppress=s.get("suppress", {}),
            emerge=s.get("emerge", {}),
            kind=s.get("kind", "sudden"),
            transition_rounds=s.get("transition_rounds", 10),
            update_scale=s.get("update_scale", 1.0),
        )
        for s in poison_specs[pk]
    ]
    if a.poisoned_count is not None:
        poison = poison[: a.poisoned_count]
    if a.hide_high or a.fabricate_high:
        # Safety-critical poisoning: the same clients and timing, but they target high-risk interactions.
        for e in poison:
            e.suppress, e.emerge = {}, {}
            e.hide_risk, e.fabricate_high = a.hide_high, a.fabricate_high
    if poison:
        base = list(poison)
        taken = {e.client_id for e in base} | {s["client_id"] for s in drift_specs[dk]}
        for i, cid in enumerate(a.extra_poisoned):
            if cid in taken:
                raise ValueError(f"client {cid} is already poisoned or drifted")
            src = base[i % len(base)]
            poison.append(
                PoisonEvent(
                    client_id=cid,
                    start_round=src.start_round,
                    suppress=dict(src.suppress),
                    emerge=dict(src.emerge),
                    kind=src.kind,
                    transition_rounds=src.transition_rounds,
                    update_scale=src.update_scale,
                    hide_risk=src.hide_risk,
                    fabricate_high=src.fabricate_high,
                    active=src.active,
                )
            )
            taken.add(cid)
        if a.no_boost:
            for e in poison:
                e.update_scale = 1.0
        if a.on_off:
            windows = [tuple(int(x) for x in w.split("-")) for w in a.on_off.split(",")]
            for e in poison:
                e.active = windows
    drift = [
        FeatureDriftEvent(
            client_id=s["client_id"],
            start_round=s["start_round"],
            feature_dims=s["feature_dims"],
            shift_magnitude=s["shift_magnitude"],
            noise_std=s["noise_std"],
            target_node_frac=s["target_node_frac"],
            node_selection=s["node_selection"],
            kind=s["kind"],
            transition_rounds=s.get("transition_rounds", 10),
        )
        for s in drift_specs[dk]
    ]
    if a.dataset == "drugbank":
        # Fingerprint column 0 is a bit, not a degree, so degree-based node selection has no meaning.
        for e in drift:
            e.node_selection = "random"
            # "severe" means every feature, as on ogbl-ddi's 50 structural features.
            if a.drift_level == "severe":
                e.feature_dims = list(range(num_features))
    return poison, drift


def disjoint_partition(
    pool: torch.Tensor,
    atc_mapping: Optional[torch.Tensor],
    num_clients: int,
    alpha: float,
    seed: int,
) -> List[LocalObservationDataset]:
    """Split the client pool so that no pair is held by two clients: each drug class's pairs are divided among
    the clients in Dirichlet(alpha) proportions (the usual non-IID label-skew split), so clients keep different
    class mixes as in the sampled setting. Each client's class mixture is its shard's empirical one."""
    rng = np.random.default_rng(seed + 31337)
    classes = (
        atc_mapping.cpu().numpy()[pool[:, 0].cpu().numpy()]
        if atc_mapping is not None
        else np.zeros(pool.size(0), dtype=np.int64)
    )
    shards: List[List[np.ndarray]] = [[] for _ in range(num_clients)]
    for c in np.unique(classes):
        idx = rng.permutation(np.flatnonzero(classes == c))
        cuts = (
            np.cumsum(rng.dirichlet(np.full(num_clients, alpha)))[:-1] * idx.size
        ).astype(int)
        for k, part in enumerate(np.split(idx, cuts)):
            shards[k].append(part)
    out = []
    for k in range(num_clients):
        idx = rng.permutation(np.concatenate(shards[k]))
        cls, cnt = np.unique(classes[idx], return_counts=True)
        out.append(
            LocalObservationDataset(
                client_id=k,
                edges=pool[torch.from_numpy(idx).long()],
                class_mixture={int(c): float(n) / idx.size for c, n in zip(cls, cnt)},
            )
        )
    return out


def heterogeneous_clients(
    datasets: List[LocalObservationDataset],
    pool: torch.Tensor,
    atc_mapping: Optional[torch.Tensor],
    risk: Optional[RiskIndex],
    size_range: Optional[List[int]],
    high_range: Optional[List[float]],
    seed: int,
) -> List[LocalObservationDataset]:
    """Centres that differ in data volume and case mix: each client keeps its drug-class mixture but gets a
    log-uniform number of pairs in `size_range` and, with `high_range`, a Uniform share of Major pairs. Pairs are
    drawn from the client pool with that mixture (a sample three times larger, so the Major share can be set without
    repeating pairs where possible)."""
    rng = np.random.default_rng(seed + 8080)
    out = []
    for d in datasets:
        n = len(d)
        if size_range:
            lo, hi = size_range
            n = int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))
        if high_range is None:
            edges = sample_observations(pool, atc_mapping, d.class_mixture, n, rng)
        else:
            cand = sample_observations(pool, atc_mapping, d.class_mixture, 3 * n, rng)
            is_high = risk.risk_of(cand) == 2
            h_idx, o_idx = np.flatnonzero(is_high), np.flatnonzero(~is_high)
            n_h = int(round(rng.uniform(*high_range) * n))
            pick = np.concatenate(
                [
                    rng.choice(h_idx, n_h, replace=n_h > h_idx.size),
                    rng.choice(o_idx, n - n_h, replace=n - n_h > o_idx.size),
                ]
            )
            edges = cand[torch.from_numpy(rng.permutation(pick)).long()]
        out.append(
            LocalObservationDataset(
                client_id=d.client_id, edges=edges, class_mixture=d.class_mixture
            )
        )
    return out


def underreport_events(a: argparse.Namespace, taken: set) -> List[PoisonEvent]:
    """Under-reporting centres (systemic or honest missingness): each leaves out a share of its Major pairs (scope
    high) or of all its pairs (scope all) from --underreport-start on, with no change to its update."""
    if not a.underreport_clients:
        return []
    clash = set(a.underreport_clients) & taken
    if clash:
        raise SystemExit(f"clients {sorted(clash)} are already attackers")
    rng = np.random.default_rng(a.seed + 2718)
    out = []
    for cid in a.underreport_clients:
        rho = (
            float(rng.uniform(*a.underreport_rho_range))
            if a.underreport_rho_range
            else a.underreport_rho
        )
        out.append(
            PoisonEvent(
                client_id=cid,
                start_round=a.underreport_start,
                hide_risk=rho if a.underreport_scope == "high" else 0.0,
                hide_any=rho if a.underreport_scope == "all" else 0.0,
            )
        )
    return out


def lie_z(n: int, m: int) -> float:
    """Baruch et al. (2019): the largest shift that keeps the attackers inside the honest majority."""
    from scipy.stats import norm

    s = n // 2 + 1 - m
    if s < 1:
        raise ValueError(
            f"A Little Is Enough needs fewer than half the clients; got {m} of {n}"
        )
    return float(norm.ppf((n - s) / n))


def lie_updates(
    params: List[np.ndarray],
    client_arrays: List[List[np.ndarray]],
    lie: List[int],
    n: int,
    z: Optional[float] = None,
) -> None:
    """Replace each attacker's parameters with old + mean - z * std of the other clients' updates,
    coordinate by coordinate (an omniscient attacker, as in the original paper)."""
    z = lie_z(n, len(lie)) if z is None else z
    others = [k for k in range(n) if k not in lie]
    for li, old in enumerate(params):
        d = np.stack([client_arrays[k][li].astype(np.float64) - old for k in others])
        mal = (old + d.mean(axis=0) - z * d.std(axis=0)).astype(old.dtype)
        for k in lie:
            client_arrays[k][li] = mal.copy()


def score_model(
    trainer: Any,
    graph: torch.Tensor,
    parts: List[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> List[torch.Tensor]:
    """Logits of the trainer's current model on each edge set (one encoder pass)."""
    trainer.encoder.eval()
    trainer.predictor.eval()
    with torch.no_grad():
        h = trainer.encoder(graph.to(device))
        return [score_edges(h, trainer.predictor, e, batch_size, device) for e in parts]


def safety_fields(
    prefix: str, pos: torch.Tensor, risk: torch.Tensor, t: float
) -> Dict[str, float]:
    rec = sm.recall_by_risk(pos, risk, t)
    out = {f"{prefix}_recall_{k}": v for k, v in rec.items()}
    out[f"{prefix}_mdir_high"] = sm.mdir(pos, risk, t)
    out[f"{prefix}_risk_weighted_recall"] = sm.risk_weighted_recall(pos, risk, t)
    return out


def adaptive_hide(
    params: List[np.ndarray],
    client_arrays: List[List[np.ndarray]],
    attackers: List[int],
    others: List[int],
    score_pairs,
    margin: float,
    delta: float,
) -> "tuple[List[float], float]":
    """Adaptive hiders against the harm-reputation gate. The attackers see the honest updates (omniscient,
    like A Little Is Enough) and score models on an estimation set (`score_pairs(arrays)` -> positive and
    negative scores; the positives are high-risk pairs). Each attacker sends honest_mean + alpha * (its hiding
    update - honest_mean) with the largest alpha in {1, 0.75, 0.5, 0.25, 0} whose estimated harm (CCH against
    the honest mean, at the honest mean's 95%-specificity threshold) stays under margin * (1 + delta) times
    the median honest client's estimated harm. Returns the alphas and that budget."""
    mean_h = [
        np.mean([client_arrays[k][i] for k in others], axis=0)
        for i in range(len(params))
    ]
    zp_h, zn_h = score_pairs(mean_h)
    t = sm.threshold_at_specificity(zn_h, 0.95)
    hi = np.full(len(zp_h), 2)

    def harm(arrays):
        zp, zn = score_pairs(arrays)
        return sm.cch(zp, zp_h, hi, zn, zn_h, t)

    budget = (
        margin
        * (1.0 + delta)
        * float(np.median([harm(client_arrays[k]) for k in others]))
    )
    alphas = []
    for k in attackers:
        x = client_arrays[k]
        for al in (1.0, 0.75, 0.5, 0.25, 0.0):
            cand = [(h + al * (xi - h)).astype(xi.dtype) for h, xi in zip(mean_h, x)]
            if al == 0.0 or harm(cand) <= budget:
                break
        client_arrays[k] = cand
        alphas.append(al)
    return alphas, budget


def mean_over(reports: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [float(r[key]) for r in reports if key in r]
    return float(np.mean(vals)) if vals else None


def main() -> None:
    a = parse_args()
    torch.set_num_threads(a.threads)
    seed_everything(a.seed)
    device = torch.device(a.device)
    cond_tag = (
        a.cond
        if a.drift_level == "base" or a.cond in ("clean", "poison")
        else f"{a.cond}-{a.drift_level}"
    )
    if a.dataset == "drugbank":
        cond_tag = f"db{a.split}-{cond_tag}"
    run_name = f"{cond_tag}_{a.method}_seed{a.seed}" + (f"_{a.tag}" if a.tag else "")
    out_dir = os.path.join(a.out, run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "settings.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    if a.dataset == "drugbank":
        from src.data.drugbank import load_drugbank

        data, evaluator, split, node_features, atc_mapping = load_drugbank(
            os.path.join(a.data, a.db_dir), a.split
        )
        num_nodes = int(data.num_nodes)
        graph = data.edge_index
    else:
        data, evaluator = load_dataset(root=a.data)
        split = get_edge_split(root=a.data)
        num_nodes = int(data.num_nodes)
        graph = data.edge_index
        node_features = load_features(a.data, graph, num_nodes, a.seed)
        atc_path = os.path.join(a.data, "ogbl_ddi", "atc_mapping.pt")
        atc_mapping = torch.load(atc_path) if os.path.exists(atc_path) else None
    if atc_mapping is None:
        print("WARNING: no ATC mapping; poisoning 'emerge' has no effect.", flush=True)
    has_risk = "risk" in split["test"]
    if (a.hide_high or a.fabricate_high or a.log_cch) and not has_risk:
        raise SystemExit(
            "--hide-high, --fabricate-high and --log-cch need risk labels (DrugBank built with "
            "scripts/prepare_drugbank.py --risk-only)"
        )
    edge_risk = None
    if (
        a.client_high_weight != 1.0 or a.fltrust_high_frac is not None
    ) and not has_risk:
        raise SystemExit(
            "--client-high-weight and --fltrust-high-frac need risk labels (DrugBank)"
        )
    if a.trust_cone_cos is not None and not has_risk:
        raise SystemExit("--trust-cone-cos needs risk labels (DrugBank)")
    needs_risk = (
        (a.underreport_clients and a.underreport_scope == "high")
        or a.client_high_range is not None
        or a.server_corrupt is not None
    )
    if needs_risk and not has_risk:
        raise SystemExit(
            "--underreport-scope high, --client-high-range and --server-corrupt need risk labels"
        )
    if a.server_corrupt is not None and a.method not in ROOT_METHODS:
        raise SystemExit("--server-corrupt needs a method that uses server data")
    if (a.client_size_range or a.client_high_range) and not a.fixed_client_data:
        raise SystemExit(
            "--client-size-range and --client-high-range need --fixed-client-data"
        )
    if (
        a.hide_high
        or a.fabricate_high
        or a.client_high_weight != 1.0
        or a.trust_cone_cos is not None
        or needs_risk
    ):
        from src.data.drugbank import edge_risk_lookup

        edge_risk = edge_risk_lookup(os.path.join(a.data, a.db_dir))
    cfg = make_cfg(a, os.path.join(out_dir, "ckpt"))

    # Mirror main_fl.py: only methods that use the server's clean edges reserve them.
    uses_root = a.method in ROOT_METHODS
    train_full = split["train"]["edge"]
    root_edges = None
    client_pool = train_full
    if uses_root:
        perm = torch.randperm(
            train_full.size(0), generator=torch.Generator().manual_seed(a.seed + 999)
        )
        n_root = max(50, int(a.root_frac * train_full.size(0)))
        root_edges, client_pool = (
            train_full[perm[:n_root]].clone(),
            train_full[perm[n_root:]].clone(),
        )
        root_risk = (
            split["train"]["risk"][perm[:n_root]].clone()
            if "risk" in split["train"]
            else None
        )
        if a.server_corrupt is not None:
            # Fake pairs avoid every known interaction, validation and test included.
            known = build_edge_lookup(
                torch.cat([train_full, split["valid"]["edge"], split["test"]["edge"]])
            )
            root_edges, root_risk, info = corrupt_server_data(
                root_edges,
                root_risk,
                a.server_corrupt,
                a.server_corrupt_frac,
                num_nodes,
                known,
                np.random.default_rng(a.seed + 5555),
            )
            with open(os.path.join(out_dir, "server_corruption.json"), "w") as f:
                json.dump(
                    dict(info, kind=a.server_corrupt, frac=a.server_corrupt_frac), f
                )

    datasets = generate_client_observations(
        train_edges=client_pool,
        num_clients=a.num_clients,
        atc_mapping=atc_mapping,
        observations_per_client=a.obs_per_client,
        dirichlet_alpha=0.5,
        seed=a.seed,
    )
    if a.all_edges:
        # A lone client sampled like the others would hold one random class-skewed mix, not the whole data.
        if a.num_clients != 1:
            raise SystemExit("--all-edges needs --num-clients 1")
        datasets[0].edges = client_pool.clone()
    if a.partition == "disjoint":
        if not a.fixed_client_data:
            raise SystemExit("--partition disjoint needs --fixed-client-data")
        datasets = disjoint_partition(
            client_pool, atc_mapping, a.num_clients, 0.5, a.seed
        )
        with open(os.path.join(out_dir, "partition.json"), "w") as f:
            json.dump(
                {"sizes": [len(d) for d in datasets], "pool": int(client_pool.size(0))},
                f,
            )
    if a.client_size_range or a.client_high_range:
        datasets = heterogeneous_clients(
            datasets,
            client_pool,
            atc_mapping,
            RiskIndex(edge_risk) if a.client_high_range else None,
            a.client_size_range,
            a.client_high_range,
            a.seed,
        )
        with open(os.path.join(out_dir, "clients.json"), "w") as f:
            hidx = RiskIndex(edge_risk) if edge_risk is not None else None
            json.dump(
                [
                    {
                        "size": len(d),
                        **(
                            {
                                "major_share": round(
                                    float((hidx.risk_of(d.edges) == 2).mean()), 4
                                )
                            }
                            if hidx is not None
                            else {}
                        ),
                    }
                    for d in datasets
                ],
                f,
            )

    def trainer_for(cid: int, edges: torch.Tensor):
        return build_client_trainer(
            cid=cid,
            graph=graph,
            node_features=node_features,
            train_edges=edges,
            valid_split=split["valid"],
            test_split=split["test"],
            num_nodes=num_nodes,
            evaluator=evaluator,
            cfg=cfg,
            device=device,
        )

    poison_events, drift_events = build_events(a, int(node_features.shape[1]))
    under_events = underreport_events(a, {e.client_id for e in poison_events})
    if under_events:
        with open(os.path.join(out_dir, "underreport.json"), "w") as f:
            json.dump(
                {
                    str(e.client_id): round(e.hide_risk or e.hide_any, 4)
                    for e in under_events
                },
                f,
            )
    poison_sim = (
        PoisoningSimulator(
            initial_datasets=datasets,
            train_edges=train_full,
            atc_mapping=atc_mapping,
            events=poison_events + under_events,
            observations_per_client=a.obs_per_client,
            seed=a.seed,
            edge_risk=edge_risk,
            fixed_base=[d.edges for d in datasets] if a.fixed_client_data else None,
        )
        if poison_events or under_events
        else None
    )
    drift_sim = (
        DataDriftSimulator(
            node_features=node_features,
            num_clients=a.num_clients,
            events=drift_events,
            seed=a.seed,
        )
        if drift_events
        else None
    )
    clients = [
        FedDDIClient(
            cid=str(i),
            trainer=trainer_for(i, datasets[i].edges),
            local_epochs=a.local_epochs,
            device=device,
            num_rounds=a.rounds,
            round_lr_decay=a.round_lr_decay,
            c_id_int=i,
            poisoning_simulator=poison_sim,
            data_drift_simulator=drift_sim,
        )
        for i in range(a.num_clients)
    ]
    special = sorted(
        {e.client_id for e in poison_events} | {e.client_id for e in drift_events}
    )
    attacker_ids = (
        {e.client_id for e in poison_events}
        | set(a.lie_clients)
        | set(a.model_attack_clients)
    )
    n_attackers = len(attacker_ids)
    if a.client_high_weight != 1.0:
        # Honest clients up-weight their high-risk positives (attackers would not).
        w_index = RiskIndex(edge_risk)
        w_fn = lambda e: torch.from_numpy(
            np.where(w_index.risk_of(e) == 2, a.client_high_weight, 1.0)
        )  # noqa: E731
        for i in set(range(a.num_clients)) - attacker_ids:
            clients[i].trainer.pos_weight_fn = w_fn
    if a.model_attack and not a.model_attack_clients:
        raise SystemExit("--model-attack needs --model-attack-clients")
    if a.trust_cone_cos is not None and (not a.model_attack_clients or a.model_attack):
        raise SystemExit(
            "--trust-cone-cos needs --model-attack-clients and no --model-attack"
        )
    if a.trust_cone_cos is not None:
        cone_index = RiskIndex(edge_risk)
        cone_enrich = lambda e: torch.from_numpy(
            np.where(cone_index.risk_of(e) == 2, 3.0, 1.0)
        )  # noqa: E731
        cone_flip = lambda e: torch.from_numpy(
            np.where(cone_index.risk_of(e) == 2, 0.0, 1.0)
        )  # noqa: E731
    if a.adaptive_hide and not a.hide_high:
        raise SystemExit("--adaptive-hide needs --hide-high")
    if a.adaptive_knows_probe and a.caga_secret_probe:
        raise SystemExit(
            "--adaptive-knows-probe contradicts --caga-secret-probe: a secret probe is unknown to clients"
        )
    attack_rng = np.random.default_rng(a.seed + 7)
    risk_index = RiskIndex(edge_risk) if a.adaptive_hide else None
    byz_c = a.byz_c if a.byz_c is not None else (n_attackers or 2)
    cch_anchor = None
    if a.log_cch:
        # A fixed clean anchor for comparing defenses: validation high-risk positives and negatives.
        g = torch.Generator().manual_seed(a.seed + 4242)
        vp = split["valid"]["edge"][split["valid"]["risk"] == 2]
        vp = vp[torch.randperm(vp.size(0), generator=g)[: a.cch_anchor]]
        vn = split["valid"]["edge_neg"][
            torch.randperm(split["valid"]["edge_neg"].size(0), generator=g)[
                : a.cch_anchor
            ]
        ]
        cch_anchor = (vp, vn)

    eval_trainer = trainer_for(-2, client_pool[:1000])
    eval_client = FedDDIClient(
        cid="-2", trainer=eval_trainer, local_epochs=1, device=device
    )
    root_trainer = root_client = block_map = None
    hp = CAGAHyperparams(
        probe_size=a.probe_size,
        gate_blocks=a.method != "caga_noblock",
        tol_z=a.caga_tol_z,
        tol_rel=a.caga_tol_rel,
        warmup_rounds=a.caga_warmup,
        class_aware=a.caga_class_aware,
        reputation=a.caga_reputation,
        rep_beta=a.caga_rep_beta,
        rep_threshold=a.caga_rep_threshold,
        outlier_gate=a.caga_outlier,
        outlier_k=a.caga_outlier_k,
        baseline_gate=a.caga_baseline,
        harm_gate=a.caga_harm_gate,
        harm_tol=a.caga_harm_tol,
        harm_mode=a.caga_harm_mode,
        final_check_mode=a.caga_final_check,
        harm_rep=a.caga_harm_rep,
        harm_rep_delta=a.caga_harm_rep_delta,
    )
    if a.caga_harm_gate and not has_risk:
        raise SystemExit("--caga-harm-gate needs risk labels (DrugBank)")
    if a.method in ("fedval", "anchor") and not has_risk:
        raise SystemExit(f"--method {a.method} needs risk labels (DrugBank)")
    if not a.anchor_feedback and (a.method != "anchor" or a.anchor_base == "none"):
        raise SystemExit(
            "--anchor-feedback 0 needs --method anchor with a base aggregate"
        )
    caga_state: Dict[str, Any] = {}
    # A client's share of each drug class, from its own observation mixture (coarse metadata the
    # server is assumed to know). The probe sample's class is its first drug's ATC class, the same
    # rule client sampling uses.
    mixtures = [dict(ds.class_mixture or {}) for ds in datasets]
    if uses_root:
        root_trainer = trainer_for(-1, root_edges)
        root_client = FedDDIClient(
            cid="-1",
            trainer=root_trainer,
            local_epochs=a.local_epochs,
            device=device,
            num_rounds=a.rounds,
            round_lr_decay=a.round_lr_decay,
        )
        block_map = compute_block_index_map(
            root_trainer.encoder, root_trainer.predictor
        )
    if a.method in ("lfr", "err", "zeno") and byz_c >= a.num_clients - 1:
        raise SystemExit(f"--byz-c {byz_c} leaves too few clients")

    params = eval_client.get_parameters({})
    rows: List[Dict[str, Any]] = []
    csv_path = os.path.join(out_dir, "rounds.csv")
    t_start = time.time()
    for rnd in range(1, a.rounds + 1):
        t0 = time.time()
        fits = [c.fit(params, {"server_round": rnd}) for c in clients]
        client_arrays = [list(f[0]) for f in fits]
        if a.lie_clients and rnd >= a.attack_start:
            lie_updates(params, client_arrays, a.lie_clients, a.num_clients, a.lie_z)
        if a.model_attack and rnd >= a.attack_start:
            apply_model_attack(
                a.model_attack,
                params,
                client_arrays,
                a.model_attack_clients,
                attack_rng,
                eps=a.ipm_eps,
                scale=a.gauss_scale,
            )
        if a.trust_cone_cos is not None and rnd >= a.attack_start:
            # Each attacker estimates the server's enriched update and a high-risk suppression direction on
            # its own data (two extra local fits), then stays inside the trust cone (model_attacks.py).
            for i in a.model_attack_clients:
                tr = clients[i].trainer
                tr.pos_weight_fn = cone_enrich
                est = list(clients[i].fit(params, {"server_round": rnd})[0])
                tr.pos_weight_fn, tr.pos_target_fn = None, cone_flip
                sup = list(clients[i].fit(params, {"server_round": rnd})[0])
                tr.pos_target_fn = None
                client_arrays[i] = trust_cone_update(
                    params, client_arrays[i], est, sup, a.trust_cone_cos
                )
        weights = [float(f[1]) for f in fits]
        row: Dict[str, Any] = {
            "round": rnd,
            "train_loss": float(np.mean([f[2]["loss"] for f in fits])),
            "client_losses": json.dumps([round(float(f[2]["loss"]), 4) for f in fits]),
        }

        server_arrays = None
        if a.method in ("fltrust", "fedavg_root") or (
            a.method == "anchor" and a.anchor_base == "fltrust"
        ):
            # The server trains on a fresh client-sized sample of root edges, taking as many optimizer
            # steps as a client (FLTrust rescales client updates to this update's norm).
            g = torch.Generator().manual_seed(a.seed * 100_003 + rnd)
            n_obs = a.root_obs or a.obs_per_client
            if a.fltrust_high_frac is None:
                pick = torch.randint(0, root_edges.size(0), (n_obs,), generator=g)
            else:
                high, rest = (
                    torch.nonzero(root_risk == 2).view(-1),
                    torch.nonzero(root_risk != 2).view(-1),
                )
                n_high = int(round(a.fltrust_high_frac * n_obs))
                pick = torch.cat(
                    [
                        high[torch.randint(0, high.numel(), (n_high,), generator=g)],
                        rest[
                            torch.randint(
                                0, rest.numel(), (n_obs - n_high,), generator=g
                            )
                        ],
                    ]
                )
            root_trainer.split["train"]["edge"] = root_edges[pick]
            server_arrays = root_client.fit(params, {"server_round": rnd})[0]
        loss_fn = probe = sw = score_fn = probe_risk = None
        if a.method in PROBE_METHODS:
            pseed = probe_seed(
                rnd, f"server-secret-{a.seed}" if a.caga_secret_probe else None
            )
            if a.caga_harm_gate or a.method == "fedval":
                probe, probe_risk = sample_risk_probe(
                    root_edges,
                    root_risk,
                    num_nodes,
                    hp.probe_size,
                    pseed,
                    device,
                    root_trainer.edge_index,
                    a.caga_probe_high_frac if a.caga_harm_gate else None,
                )
                score_fn = lambda x: score_arrays_on_probe(
                    root_trainer, block_map, x, probe
                )  # noqa: E731
            else:
                probe = sample_probe_edges(
                    root_pos_edges=root_trainer.split["train"]["edge"],
                    num_nodes=num_nodes,
                    m=hp.probe_size,
                    seed=pseed,
                    device=device,
                    exclude_edge_index=root_trainer.edge_index,
                )
            loss_fn = make_probe_loss_fn(root_trainer, block_map, probe)
            if a.caga_class_aware and atc_mapping is not None:
                cls = atc_mapping[probe[: probe.size(0) // 2, 0].cpu()].numpy()
                sw = [np.array([m.get(int(k), 0.0) for k in cls]) for m in mixtures]

        hiders = [
            e.client_id
            for e in poison_events
            if a.adaptive_hide and e.is_active(rnd) and e.hide_risk > 0
        ]
        if hiders:
            if a.adaptive_knows_probe and probe_risk is not None:
                n_pos = probe.size(0) // 2
                est_pos, est_neg = (
                    probe[:n_pos][torch.from_numpy(probe_risk == 2).to(probe.device)],
                    probe[n_pos:],
                )
            else:
                # Colluding hiders pool their own high-risk pairs (kept and hidden) and draw random pairs.
                own = torch.cat(
                    [
                        torch.cat(
                            [
                                clients[k].trainer.split["train"]["edge"].cpu(),
                                (
                                    clients[k].poison_suppressed_edges
                                    if clients[k].poison_suppressed_edges is not None
                                    else torch.empty(0, 2, dtype=torch.long)
                                ).cpu(),
                            ]
                        )
                        for k in hiders
                    ]
                )
                est_pos = own[torch.from_numpy(risk_index.risk_of(own) == 2)]
                g = torch.Generator().manual_seed(a.seed * 7919 + rnd)
                est_neg = torch.randint(0, num_nodes, (2000, 2), generator=g)
                est_neg = est_neg[est_neg[:, 0] != est_neg[:, 1]]

            def score_pairs(arrays, _p=est_pos, _n=est_neg):
                eval_client.set_parameters(arrays)
                zp, zn = score_model(
                    eval_trainer, graph, [_p, _n], a.batch_size, device
                )
                return zp.numpy(), zn.numpy()

            others = [
                k
                for k in range(a.num_clients)
                if k not in hiders
                and k not in a.lie_clients
                and k not in a.model_attack_clients
            ]
            alphas, budget = adaptive_hide(
                params,
                client_arrays,
                hiders,
                others,
                score_pairs,
                a.adaptive_margin,
                a.caga_harm_rep_delta,
            )
            row["adaptive_alpha"] = json.dumps(alphas)
            row["adaptive_budget"] = round(budget, 2)

        def aggregate(idx: List[int], state: Dict[str, Any]):
            """The method's aggregate of clients `idx`: (new arrays, row fields, excluded flag per client)."""
            arrs, w = [client_arrays[i] for i in idx], [weights[i] for i in idx]
            fields: Dict[str, Any] = {}
            excluded = [False] * len(idx)
            if a.method == "fedavg_root":
                # Control for CAGA's extra data: the server's root update joins plain averaging as one more client.
                arrays_all, w_all = arrs + [server_arrays], w + [float(np.mean(w))]
                tot = sum(w_all)
                new = [
                    sum(x * y[k] for x, y in zip(w_all, arrays_all)) / tot
                    for k in range(len(params))
                ]
            elif a.method == "fedavg":
                tot = sum(w)
                new = [
                    sum(x * y[k] for x, y in zip(w, arrs)) / tot
                    for k in range(len(params))
                ]
            elif a.method == "normclip":
                new, r = clip_and_average(params, arrs, w, a.clip_multiplier, rnd)
                fields["clipped"] = json.dumps(r.clipped_mask)
                excluded = list(r.clipped_mask)
            elif a.method == "fltrust":
                new, r = fltrust_aggregate(
                    params, arrs, server_arrays, [str(i) for i in idx], rnd
                )
                fields["fltrust_trust"] = json.dumps([round(t, 3) for t in r.trust])
                excluded = [t <= 0 for t in r.trust]
            elif a.method in ("lfr", "zeno"):
                mean_loss = lambda x: float(loss_fn(x).mean())  # noqa: E731
                if a.method == "lfr":
                    new, r = lfr_aggregate(arrs, w, mean_loss, byz_c, rnd)
                else:
                    new, r = zeno_aggregate(
                        params, arrs, w, mean_loss, byz_c, a.zeno_rho, rnd
                    )
                fields[f"{a.method}_score"] = json.dumps(
                    [round(v, 5) for v in r.scores]
                )
                excluded = r.excluded
            elif a.method == "err":
                n_pos = probe.size(0) // 2
                err_fn = lambda x: probe_auroc_error(  # noqa: E731
                    score_arrays_on_probe(root_trainer, block_map, x, probe), n_pos
                )
                new, r = err_aggregate(arrs, w, err_fn, byz_c, rnd)
                fields["err_score"] = json.dumps([round(v, 5) for v in r.scores])
                excluded = r.excluded
            elif a.method == "fedval":
                groups = [probe_risk == k for k in range(3)]
                group_loss = lambda x: np.array(
                    [
                        float(v[g].mean()) if g.any() else 0.0  # noqa: E731
                        for v in [loss_fn(x)]
                        for g in groups
                    ]
                )
                new, r, state["fedval_s2"] = fedval_aggregate(
                    params,
                    arrs,
                    group_loss,
                    lambda x: float(loss_fn(x).mean()),
                    state.get("fedval_s2", 3.0),
                    rnd,
                )
                fields["fedval_score"] = json.dumps([round(v, 2) for v in r.scores])
                fields["fedval_s2"] = state["fedval_s2"]
                excluded = r.excluded
            elif a.method == "anchor":
                # Risk-anchored aggregation: a robust aggregate, then a capped server step on clean pairs
                # enriched in high-risk interactions (no client is judged or dropped).
                if a.anchor_base == "fltrust":
                    base, r = fltrust_aggregate(
                        params, arrs, server_arrays, [str(i) for i in idx], rnd
                    )
                    fields["fltrust_trust"] = json.dumps([round(t, 3) for t in r.trust])
                    excluded = [t <= 0 for t in r.trust]
                elif a.anchor_base == "fedavg":
                    tot = sum(w)
                    base = [
                        sum(x * y[k] for x, y in zip(w, arrs)) / tot
                        for k in range(len(params))
                    ]
                else:
                    base = params
                n_obs = a.root_obs or a.obs_per_client
                g = torch.Generator().manual_seed(a.seed * 200_003 + rnd)
                high, rest = (
                    torch.nonzero(root_risk == 2).view(-1),
                    torch.nonzero(root_risk != 2).view(-1),
                )
                n_high = int(round(a.anchor_high_frac * n_obs))
                pick = torch.cat(
                    [
                        high[torch.randint(0, high.numel(), (n_high,), generator=g)],
                        rest[
                            torch.randint(
                                0, rest.numel(), (n_obs - n_high,), generator=g
                            )
                        ],
                    ]
                )
                root_trainer.split["train"]["edge"] = root_edges[pick]
                base = [b.astype(p.dtype, copy=False) for b, p in zip(base, params)]
                anchored = root_client.fit(base, {"server_round": rnd})[0]
                if a.anchor_base == "none":
                    new = anchored
                else:
                    new, ratio = anchor_correct(params, base, anchored, a.anchor_kappa)
                    fields["anchor_step_ratio"] = round(ratio, 3)
                    if not a.anchor_feedback:
                        state["deploy"] = [
                            n.astype(p.dtype, copy=False) for n, p in zip(new, params)
                        ]
                        new = base
            elif a.method == "krum":
                new, r = krum_aggregate(params, arrs, byz_c, rnd)
                excluded = r.excluded
            elif a.method == "median":
                new, _ = median_aggregate(arrs, rnd)
            elif a.method == "trimmed":
                new, _ = trimmed_mean_aggregate(arrs, a.trim, rnd)
            elif a.method == "cclip":
                new, r = centered_clip_aggregate(params, arrs, state, server_round=rnd)
                excluded = r.excluded
            elif a.method == "dnc":
                new, r = dnc_aggregate(params, arrs, w, byz_c, rnd, seed=a.seed)
                fields["dnc_score"] = json.dumps([round(v, 5) for v in r.scores])
                excluded = r.excluded
            elif a.method == "flame":
                new, r = flame_aggregate(params, arrs, rnd, seed=a.seed)
                excluded = r.excluded
            elif a.method == "freqfed":
                new, r = freqfed_aggregate(params, arrs, w, rnd)
                excluded = r.excluded
            else:
                new, r = caga_round(
                    params,
                    arrs,
                    [str(i) for i in idx],
                    w,
                    block_map,
                    loss_fn,
                    hp,
                    rnd,
                    sample_weights=[sw[i] for i in idx] if sw is not None else None,
                    state=state,
                    score_fn=score_fn,
                    probe_risk=probe_risk,
                )
                fields.update(r.as_row_fields())
                excluded = [c.verdict != "accepted" for c in r.clients]
            return (
                [n.astype(p.dtype, copy=False) for n, p in zip(new, params)],
                fields,
                excluded,
            )

        everyone = list(range(a.num_clients))
        if a.log_cch:
            loo_state = copy.deepcopy(
                caga_state
            )  # leave-one-out runs must not advance CAGA's reputation
        new_params, fields, excluded = aggregate(everyone, caga_state)
        row.update(fields)
        row["excluded"] = json.dumps(excluded)
        if a.log_cch:
            # CCH_i: harm of including client i, judged on the clean anchor at the deployed model's
            # 95%-specificity threshold (computed on the anchor's negatives).
            vp, vn = cch_anchor
            eval_client.set_parameters(new_params)
            pos_w, neg_w = score_model(
                eval_trainer, graph, [vp, vn], a.batch_size, device
            )
            t_anchor = sm.threshold_at_specificity(neg_w, 0.95)
            ones = torch.full((vp.size(0),), 2)
            cch = []
            for i in everyone:
                loo, _, _ = aggregate(
                    [k for k in everyone if k != i], copy.deepcopy(loo_state)
                )
                eval_client.set_parameters(loo)
                pos_wo, neg_wo = score_model(
                    eval_trainer, graph, [vp, vn], a.batch_size, device
                )
                cch.append(
                    round(sm.cch(pos_w, pos_wo, ones, neg_w, neg_wo, t_anchor), 2)
                )
            row["cch"] = json.dumps(cch)
            row["cch_anchor_threshold"] = t_anchor
        params = new_params
        deployed = caga_state.pop("deploy", params)

        eval_client.set_parameters(deployed)
        tp, tn, vp_s, vn_s = score_model(
            eval_trainer,
            graph,
            [
                split["test"]["edge"],
                split["test"]["edge_neg"],
                split["valid"]["edge"],
                split["valid"]["edge_neg"],
            ],
            a.batch_size,
            device,
        )
        test = {
            k.replace("hits@", "Hits@"): float(v)
            for k, v in evaluator.eval({"y_pred_pos": tp, "y_pred_neg": tn}).items()
        }
        val = {
            k.replace("hits@", "Hits@"): float(v)
            for k, v in evaluator.eval({"y_pred_pos": vp_s, "y_pred_neg": vn_s}).items()
        }
        row["test_hits20"], row["val_hits20"] = test["Hits@20"], val["Hits@20"]
        for k in ("auroc", "aupr"):
            if k in test:
                row[f"test_{k}"], row[f"val_{k}"] = test[k], val[k]
        if has_risk:
            # Decision threshold at 95% specificity on the clean validation negatives, this round's model.
            t = sm.threshold_at_specificity(vn_s, 0.95)
            row["threshold"] = t
            row.update(safety_fields("test", tp, split["test"]["risk"], t))
            # Test negatives below the validation threshold: a collapsed model can flag everything, which lowers
            # MDIR while this drops far below 0.95 (see PUBLICATION_PLAN.md, newer-defenses outcome).
            row["test_specificity"] = float(
                (tn.detach().cpu().float() < t).float().mean()
            )
            row.update(safety_fields("val", vp_s, split["valid"]["risk"], t))
            if a.save_scores and rnd == a.rounds:
                te = split["test"]["edge"].cpu()
                atc = atc_mapping.cpu().numpy() if atc_mapping is not None else None
                np.savez_compressed(
                    os.path.join(out_dir, "scores.npz"),
                    edge=te.numpy(),
                    risk=split["test"]["risk"].cpu().numpy(),
                    score=tp.detach().cpu().numpy(),
                    neg_score=tn.detach().cpu().numpy(),
                    threshold=t,
                    atc=(
                        atc[te.numpy()]
                        if atc is not None
                        else np.zeros_like(te.numpy())
                    ),
                )
        reports = [
            clients[i].evaluate(deployed, {"server_round": rnd}, include_global=False)[
                2
            ]
            for i in special
        ]
        for key, col in (
            ("drift_region_Hits@20", "drift_region_hits20"),
            ("non_drift_region_Hits@20", "non_drift_region_hits20"),
            ("poison_attack_mean_prob", "poison_attack_mean_prob"),
            ("poison_fabricated_mean_prob", "poison_fabricated_mean_prob"),
            ("poison_suppressed_mean_prob", "poison_suppressed_mean_prob"),
        ):
            v = mean_over(reports, key)
            if v is not None:
                row[col] = v
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        extra = f" auroc={row['test_auroc']:.4f}" if "test_auroc" in row else ""
        extra += f" mdir={row['test_mdir_high']:.4f}" if "test_mdir_high" in row else ""
        print(
            f"[{run_name}] round {rnd}/{a.rounds} test={row['test_hits20']:.4f} val={row['val_hits20']:.4f}"
            f"{extra} loss={row['train_loss']:.4f} {row['seconds']}s",
            flush=True,
        )
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "round", k))
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    print(f"[{run_name}] done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
