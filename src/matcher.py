"""RideMates matching core — the standalone product module.

Profile(s) in -> ranked list out. No CLI, no course scaffolding: this is the
interface an app (or a licensing partner) integrates.

    from matcher import Matcher
    m = Matcher()                       # loads config + champion weights
    result = m.rank(query_idx=2439)     # or m.rank_profile(custom_rider_dict)

The pipeline is the project's two-stage design: hard-constraint gate
(region, shared day, trip type, mutual distance) -> two-tower compatibility
scores -> candidates sorted by score.
"""
import numpy as np

from evaluate import load_dataset
from features import encode_riders, standardize
from generate import PROJECT_DIR, load_config
from model import build_two_tower

CHAMPION_HYPERPARAMS = {"tower": [64, 32, 16], "head": [32, 16],
                        "dropout": 0.1, "l2": 0.0}
CHAMPION_WEIGHTS = ("champion.weights.h5", "s_E.weights.h5")  # first found wins


def query_gate(riders, q):
    """Hard-constraint mask of eligible candidates for rider q (gate stage)."""
    n = riders["region"].shape[0]
    same_region = riders["region"] == riders["region"][q]            # (n,)
    shared_day = (riders["days"] & riders["days"][q]).any(axis=1)    # (n,)
    same_trip = riders["trip"] == riders["trip"][q]                  # (n,)
    dist = np.linalg.norm(riders["xy"] - riders["xy"][q], axis=1)    # (n,) km
    max_ok = dist <= np.minimum(riders["max_km"], riders["max_km"][q])
    mask = same_region & shared_day & same_trip & max_ok
    mask[q] = False
    return mask, dist


def gate_funnel(riders, q):
    """Per-constraint survival counts (diagnostics for UIs and demos)."""
    n = riders["region"].shape[0]
    same_region = riders["region"] == riders["region"][q]
    shared_day = (riders["days"] & riders["days"][q]).any(axis=1)
    same_trip = riders["trip"] == riders["trip"][q]
    dist = np.linalg.norm(riders["xy"] - riders["xy"][q], axis=1)
    max_ok = dist <= np.minimum(riders["max_km"], riders["max_km"][q])
    return {"others": n - 1,
            "same_region": int(same_region.sum()) - 1,
            "plus_shared_day": int((same_region & shared_day).sum()) - 1,
            "plus_trip_type": int((same_region & shared_day & same_trip).sum()) - 1,
            "plus_distance": int((same_region & shared_day & same_trip
                                  & max_ok).sum()) - 1}


class Matcher:
    """Loads the population, train-fitted scaler stats, and champion model."""

    def __init__(self, scale="full", config_path=None, weights=None):
        self.cfg = load_config(config_path)
        self.arrays, self.riders = load_dataset(scale, self.cfg)
        self.encoded_std = standardize(encode_riders(self.riders, self.cfg),
                                       self.arrays["train_idx"])     # (n, 14)
        self.model = self._load_model(weights)

    def _load_model(self, weights):
        model = build_two_tower(self.encoded_std.shape[1],
                                CHAMPION_HYPERPARAMS["tower"],
                                CHAMPION_HYPERPARAMS["head"],
                                CHAMPION_HYPERPARAMS["dropout"],
                                CHAMPION_HYPERPARAMS["l2"], self.cfg["seed"])
        models_dir = PROJECT_DIR / "models"
        candidates = [weights] if weights else CHAMPION_WEIGHTS
        for name in candidates:
            path = models_dir / name
            if path.exists():
                model.load_weights(path)
                return model
        raise FileNotFoundError(
            "No champion weights found in models/. Train one first:\n"
            "  python src/train.py --scale full --lr 1e-3 --dropout 0.1 "
            "--tower 64,32,16 --head 32,16 --tag champion")

    def add_profile(self, rider):
        """Append a custom rider (dict of scalars/arrays); returns its index."""
        merged = {key: np.concatenate([self.riders[key],
                                       np.asarray(rider[key])])
                  for key in self.riders}
        self.riders = merged
        self.encoded_std = standardize(encode_riders(self.riders, self.cfg),
                                       self.arrays["train_idx"])
        return self.riders["region"].shape[0] - 1

    def scores_for(self, q, candidate_idx):
        """Two-tower scores of rider q against candidate indices. (k,)"""
        q_block = np.repeat(self.encoded_std[q][np.newaxis, :],
                            candidate_idx.size, axis=0)              # (k, 14)
        return self.model.predict(
            [q_block, self.encoded_std[candidate_idx]], verbose=0).ravel()

    def rank(self, q, top=10, apply_gate=True):
        """Ranked candidates for rider index q.

        Returns dict: candidates (global ids), scores, distances_km, funnel.
        apply_gate=False ranks ALL riders (diagnostic mode; a production
        system must keep the gate on — see the gate-off ablation).
        """
        mask, dist = query_gate(self.riders, q)
        funnel = gate_funnel(self.riders, q)
        pool = (np.flatnonzero(mask) if apply_gate
                else np.setdiff1d(np.arange(self.riders["region"].shape[0]),
                                  [q]))
        if pool.size == 0:
            return {"candidates": np.array([], dtype=int),
                    "scores": np.array([]), "distances_km": np.array([]),
                    "funnel": funnel, "eligible_mask": mask}
        scores = self.scores_for(q, pool)                            # (k,)
        order = np.argsort(-scores, kind="stable")[:top]
        return {"candidates": pool[order], "scores": scores[order],
                "distances_km": dist[pool[order]], "funnel": funnel,
                "eligible_mask": mask}
