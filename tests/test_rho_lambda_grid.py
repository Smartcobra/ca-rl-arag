#!/usr/bin/env python3
"""Point-2 presets and the frozen rho x lambda re-score. No GPU."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.config import load_config, load_yaml
from rescore_rho_lambda_grid import (
    TABLE2_REWARD,
    build_report,
    load_frozen,
    mean_reward_eq1,
)


def test_point2_presets_hold_action_charge_at_zero() -> None:
    presets = load_yaml(ROOT / "configs" / "reward_weights.yaml")["presets"]
    expected = {
        "frontier_lambda30": 30.0,
        "frontier_lambda40": 40.0,
        "frontier_lambda60": 60.0,
    }
    base = presets["frontier_lambda20"]
    for name, lam in expected.items():
        weights = presets[name]
        assert float(weights["lambda_cost"]) == lam
        assert float(weights["act_penalty"]) == 0.0
        assert weights.get("normalize_cost") in (None, False)
        for key in ("alpha", "beta", "gamma", "mu_latency", "hall_weight"):
            assert float(weights[key]) == float(base[key])
        cfg = load_config("configs/retrieve_first.yaml", reward_preset=name)
        assert cfg["reward_preset_name"] == name
        assert float(cfg["reward_weights"]["lambda_cost"]) == lam
        assert not bool(cfg["reward_weights"].get("normalize_cost", False))


def test_table2_rescore_matches_logged_default_reward() -> None:
    frozen = load_frozen()
    for name, expected in TABLE2_REWARD.items():
        got = mean_reward_eq1(frozen[name], 2.0, 0.02)
        assert abs(got - expected) < 1e-9, (name, got, expected)


def test_rho_002_oneshot_wins_and_rho_0_flips_between_30_and_40() -> None:
    report = build_report()
    eq1 = {(row["rho"], row["lambda"]): row for row in report["grid_eq1"]}
    for lam in (2.0, 5.0, 20.0, 30.0, 40.0, 60.0, 80.0):
        assert eq1[(0.02, lam)]["winner"] == "oneshot"
    assert eq1[(0.0, 20.0)]["winner"] == "max_tools"
    assert eq1[(0.0, 30.0)]["winner"] == "max_tools"
    assert eq1[(0.0, 40.0)]["winner"] == "oneshot"
    assert eq1[(0.0, 80.0)]["winner"] == "oneshot"
    crossover = report["crossover_eq1_rho0"]
    assert crossover is not None
    assert 30.0 < crossover < 40.0
    derived = report["derivation"]
    assert abs(derived["max_tools_extra_usd"] - 5.75524e-4) < 1e-9
    assert abs(derived["max_tools_extra_quality"] - 0.02498) < 5e-4
    assert 42.0 < derived["lambda_star_quality_over_dollars"] < 45.0


def test_normalized_grid_oneshot_wins_from_lambda_20() -> None:
    report = build_report()
    eq2 = {(row["rho"], row["lambda"]): row for row in report["grid_eq2"]}
    for rho in (0.0, 0.02):
        for lam in (20.0, 30.0, 40.0, 60.0, 80.0):
            assert eq2[(rho, lam)]["winner"] == "oneshot"


def main() -> None:
    test_point2_presets_hold_action_charge_at_zero()
    test_table2_rescore_matches_logged_default_reward()
    test_rho_002_oneshot_wins_and_rho_0_flips_between_30_and_40()
    test_normalized_grid_oneshot_wins_from_lambda_20()
    print("RHO LAMBDA GRID OK")


if __name__ == "__main__":
    main()
