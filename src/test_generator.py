"""Unit tests for the synthetic generator: oracle probes, gate, ranges, leakage, determinism."""
import copy
import unittest

import numpy as np

from generate import build_dataset, eligibility, load_config, soft_scores


def make_pair(**overrides):
    """Two identical eligible riders; override individual fields per test."""
    riders = {
        "xy": np.array([[10.0, 10.0], [12.0, 10.0]]),
        "region": np.array([0, 0]),
        "days": np.ones((2, 7), dtype=bool),
        "trip": np.array([0, 0]),
        "max_km": np.array([50.0, 50.0]),
        "bike": np.array([0, 0]),
        "style": np.array([0, 0]),
        "pace": np.array([5, 5]),
        "miles": np.array([100.0, 100.0]),
        "stops": np.array([2, 2]),
        "weather": np.array([5, 5]),
        "age": np.array([30, 30]),
        "experience": np.array([5.0, 5.0]),
        "sex": np.array([0, 0]),
    }
    riders.update(overrides)
    return riders


class TestOracleProbes(unittest.TestCase):
    """Counterfactual probes for the v1 base score."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = copy.deepcopy(load_config())
        cls.cfg["oracle"]["version"] = 1  # pin: probes assert exact v1 values

    def test_identical_profile_scores_max(self):
        riders = make_pair()
        score = soft_scores(riders, np.array([0]), np.array([1]), self.cfg)[0]
        self.assertAlmostEqual(score, 1.0)

    def test_pace_mismatch_lowers_score(self):
        riders = make_pair(pace=np.array([1, 10]))
        score = soft_scores(riders, np.array([0]), np.array([1]), self.cfg)[0]
        self.assertAlmostEqual(score, 1.0 - self.cfg["oracle"]["weights"]["pace"])
        self.assertLess(score, 1.0)

    def test_gate_blocks_region_days_trip_distance(self):
        cases = {
            "region": make_pair(region=np.array([0, 1])),
            "days": make_pair(days=np.array([[True] * 3 + [False] * 4,
                                             [False] * 3 + [True] * 4])),
            "trip": make_pair(trip=np.array([0, 1])),
            "distance": make_pair(xy=np.array([[0.0, 0.0], [90.0, 0.0]]),
                                  max_km=np.array([100.0, 60.0])),
        }
        for name, riders in cases.items():
            elig = eligibility(riders, np.array([0, 1]))
            self.assertFalse(elig[0, 1], msg=f"gate must block: {name}")

    def test_gate_passes_eligible_pair(self):
        elig = eligibility(make_pair(), np.array([0, 1]))
        self.assertTrue(elig[0, 1])
        self.assertFalse(elig[0, 0], msg="self-pairs are never eligible")


class TestOracleV2Probes(unittest.TestCase):
    """Each v2 interaction must change scores exactly as configured."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = copy.deepcopy(load_config())
        cls.cfg["oracle"]["version"] = 2
        cls.mods = cls.cfg["oracle"]["v2_modifiers"]
        cls.styles = cls.cfg["features"]["riding_style"]["categories"]

    def _score(self, riders):
        return soft_scores(riders, np.array([0]), np.array([1]), self.cfg)[0]

    @staticmethod
    def _desaturate():
        """Mismatches on non-interacting features keep scores off the [0,1] clip."""
        return dict(miles=np.array([50.0, 400.0]), stops=np.array([1, 5]),
                    weather=np.array([1, 10]))

    def test_pace_sensitivity_depends_on_style(self):
        spirited = self.styles.index("spirited")
        longhaul = self.styles.index("longhaul")
        # bike mismatch removes the synergy bonus that would clip the no-gap pair
        off_clip = dict(bike=np.array([0, 1]), **self._desaturate())
        drops = {}
        for name, idx in (("spirited", spirited), ("neutral", longhaul)):
            same = make_pair(style=np.array([idx] * 2), **off_clip)
            gap = make_pair(style=np.array([idx] * 2), pace=np.array([3, 8]),
                            **off_clip)
            drops[name] = self._score(same) - self._score(gap)
        self.assertAlmostEqual(
            drops["spirited"],
            drops["neutral"] * self.mods["pace_factor_both_spirited"], places=10,
            msg="same pace gap must cost more for two spirited riders")

    def test_synergy_bonus_on_bike_and_style_match(self):
        longhaul = self.styles.index("longhaul")
        off_clip = self._desaturate()
        base = make_pair(style=np.array([longhaul] * 2), pace=np.array([4, 6]),
                         **off_clip)
        no_bike = make_pair(style=np.array([longhaul] * 2), pace=np.array([4, 6]),
                            bike=np.array([0, 1]), **off_clip)
        expected = (self.cfg["oracle"]["weights"]["bike_type"]
                    + self.mods["synergy_bonus_bike_and_style"])
        self.assertAlmostEqual(self._score(base) - self._score(no_bike),
                               expected, places=10)

    def test_safety_penalty_uses_levels_not_differences(self):
        longhaul = self.styles.index("longhaul")
        # bike mismatch kills the synergy term; miles mismatch keeps scores off the clip
        off_clip = dict(bike=np.array([0, 1]), miles=np.array([50.0, 400.0]))
        risky = make_pair(style=np.array([longhaul] * 2),
                          experience=np.array([2.0, 15.0]), pace=np.array([8, 8]),
                          **off_clip)
        calm = make_pair(style=np.array([longhaul] * 2),
                         experience=np.array([2.0, 15.0]), pace=np.array([5, 5]),
                         **off_clip)
        # |a-b| pace features are identical for both pairs; only max(pace) differs
        self.assertAlmostEqual(self._score(calm) - self._score(risky),
                               self.mods["safety_penalty"], places=10)


class TestDebugDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.data = build_dataset(cls.cfg, "debug")
        cls.riders = cls.data["riders"]

    def test_splits_disjoint_and_complete(self):
        train = set(self.data["train_idx"].tolist())
        dev = set(self.data["dev_idx"].tolist())
        test = set(self.data["test_idx"].tolist())
        n = self.cfg["scales"]["debug"]["n_riders"]
        self.assertEqual(len(train | dev | test), n)
        self.assertFalse(train & dev or train & test or dev & test)

    def test_feature_ranges(self):
        r = self.riders
        feats = self.cfg["features"]
        self.assertTrue(r["days"].any(axis=1).all(), "rider with no available day")
        self.assertTrue((r["pace"] >= feats["pace"]["min"]).all()
                        and (r["pace"] <= feats["pace"]["max"]).all())
        self.assertTrue((r["miles"] >= feats["miles_per_day"]["min"]).all()
                        and (r["miles"] <= feats["miles_per_day"]["max"]).all())
        self.assertTrue((r["age"] >= feats["age"]["min"]).all()
                        and (r["age"] <= feats["age"]["max"]).all())
        cap = np.minimum(feats["experience"]["max_years"], r["age"] - 16)
        self.assertTrue((r["experience"] <= cap + 1e-9).all(),
                        "experience must respect min(30, age-16)")
        n_regions = int(np.prod(self.cfg["map"]["region_grid"]))
        self.assertTrue((r["region"] >= 0).all() and (r["region"] < n_regions).all())

    def test_train_pairs_are_eligible_and_inside_train_split(self):
        pairs = self.data["train_pairs"]
        train_set = set(self.data["train_idx"].tolist())
        self.assertTrue(set(pairs["query"].tolist()) <= train_set)
        self.assertTrue(set(pairs["cand"].tolist()) <= train_set)
        local = {g: i for i, g in enumerate(self.data["train_idx"].tolist())}
        elig = eligibility(self.riders, self.data["train_idx"])
        q_local = np.array([local[g] for g in pairs["query"].tolist()])
        c_local = np.array([local[g] for g in pairs["cand"].tolist()])
        self.assertTrue(elig[q_local, c_local].all(),
                        "sampled train pair violates the hard gate")
        recomputed = soft_scores(self.riders, pairs["query"], pairs["cand"], self.cfg)
        np.testing.assert_allclose(pairs["score"], recomputed, rtol=0, atol=1e-6)

    def test_pools_eligible_capped_with_positive(self):
        for split in ("dev", "test"):
            pools = self.data[f"{split}_pools"]
            split_idx = self.data[f"{split}_idx"]
            split_set = set(split_idx.tolist())
            self.assertTrue(set(pools["query"].tolist()) <= split_set)
            self.assertTrue(set(pools["cand"].tolist()) <= split_set)
            local = {g: i for i, g in enumerate(split_idx.tolist())}
            elig = eligibility(self.riders, split_idx)
            q_local = np.array([local[g] for g in pools["query"].tolist()])
            c_local = np.array([local[g] for g in pools["cand"].tolist()])
            self.assertTrue(elig[q_local, c_local].all(),
                            f"{split} pool contains a gate-violating candidate")
            cap = self.cfg["eval"]["pool_cap"]
            sizes = np.diff(pools["offsets"])
            self.assertTrue((sizes <= cap).all())
            for q in range(sizes.size):
                seg = slice(pools["offsets"][q], pools["offsets"][q + 1])
                self.assertGreaterEqual(pools["label"][seg].sum(), 1,
                                        "pool without a positive must be skipped")

    def test_positive_rate_in_loose_debug_range(self):
        rate = self.data["stats"]["train"]["positive_rate"]
        self.assertGreaterEqual(rate, 0.15, "positive rate far below target band")
        self.assertLessEqual(rate, 0.45, "positive rate far above target band")

    def test_deterministic_regeneration(self):
        again = build_dataset(self.cfg, "debug")
        np.testing.assert_array_equal(self.data["train_pairs"]["label"],
                                      again["train_pairs"]["label"])
        np.testing.assert_array_equal(self.riders["pace"], again["riders"]["pace"])
        np.testing.assert_array_equal(self.data["dev_pools"]["cand"],
                                      again["dev_pools"]["cand"])


if __name__ == "__main__":
    unittest.main()
