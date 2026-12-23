#!/usr/bin/env python3
"""Point-1 2x2 helpers. No GPU, no MiniLM download, no eval slice."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.config import load_config
from src.obs_embed import EMBED_DIM, set_encoder_for_tests
from src.policies.learned import MAX_PARAM_COUNT, LearnedPolicy, PolicyMLP, legal_mask, parameter_count
from src.rag_env import DENSE_OBS_DIM, OBS_DIM, obs_dim_for, vectorize_structured_obs
from src.rewards import RewardComputer
from train_policy import _progress_path, load_progress, save_progress


def _fake_encoder(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        out[i, 0] = float(len(text) % 7) / 7.0
        out[i, 1] = 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.clip(norms, 1e-9, None)


def _reward_kwargs(cost_usd: float) -> dict:
    return dict(
        pred="paris",
        gold="paris",
        evidence=[{"title": "t", "text": "paris", "score": 10.0}],
        supporting_titles=None,
        verify_out=None,
        cost_summary={"total_usd": cost_usd, "usd_by_action": {"retrieve": 0.4 * cost_usd, "stop": 0.6 * cost_usd}},
        n_actions=2,
        verified=False,
        abstained=False,
        budget={"max_usd": 0.05, "violated": False},
    )


def test_default_reward_ignores_oneshot_cost() -> None:
    weights = {
        "lambda_cost": 20.0,
        "mu_latency": 0.0,
        "alpha": 1.0,
        "beta": 0.0,
        "gamma": 0.0,
        "act_penalty": 0.0,
        "unused_budget_bonus": 0.0,
        "hall_weight": 0.0,
    }
    computer = RewardComputer(weights)
    a = computer.compute(**_reward_kwargs(0.001), oneshot_usd=0.001)
    b = computer.compute(**_reward_kwargs(0.001), oneshot_usd=0.010)
    assert a.reward == b.reward
    assert abs(a.reward - (1.0 - 20.0 * 0.001)) < 1e-9


def test_normalized_reward_divides_dollars_by_oneshot() -> None:
    weights = {
        "lambda_cost": 20.0,
        "mu_latency": 0.0,
        "alpha": 1.0,
        "beta": 0.0,
        "gamma": 0.0,
        "normalize_cost": True,
        "act_penalty": 0.0,
        "unused_budget_bonus": 0.0,
        "hall_weight": 0.0,
    }
    computer = RewardComputer(weights)
    # Same dollars as the one-shot bill: the cost term is 1/20.
    same = computer.compute(**_reward_kwargs(0.001), oneshot_usd=0.001)
    assert abs(same.reward - (1.0 - 1.0 / 20.0)) < 1e-9
    assert abs(same.quality - 1.0) < 1e-9
    assert abs(same.cost_term - 1.0 / 20.0) < 1e-9
    # Twice the one-shot bill: the cost term is 2/20.
    twice = computer.compute(**_reward_kwargs(0.002), oneshot_usd=0.001)
    assert abs(twice.reward - (1.0 - 2.0 / 20.0)) < 1e-9
    assert abs(twice.cost_term - 2.0 / 20.0) < 1e-9
    # Lookup by example id, the path the env uses.
    computer.oneshot_usd_by_id = {"q1": 0.001}
    computer.current_example_id = "q1"
    looked = computer.compute(**_reward_kwargs(0.001))
    assert abs(looked.reward - same.reward) < 1e-12


def test_normalized_reward_lambda_zero_drops_dollar_term() -> None:
    weights = {
        "lambda_cost": 0.0,
        "mu_latency": 0.0,
        "alpha": 1.0,
        "beta": 0.0,
        "gamma": 0.0,
        "normalize_cost": True,
        "act_penalty": 0.0,
        "unused_budget_bonus": 0.0,
        "hall_weight": 0.0,
    }
    computer = RewardComputer(weights)
    rb = computer.compute(**_reward_kwargs(0.002), oneshot_usd=0.001)
    assert abs(rb.reward - 1.0) < 1e-9


def test_normalized_reward_requires_oneshot_cost() -> None:
    computer = RewardComputer(
        {"lambda_cost": 20.0, "normalize_cost": True, "alpha": 1.0, "beta": 0.0, "gamma": 0.0}
    )
    try:
        computer.compute(**_reward_kwargs(0.001))
    except ValueError as exc:
        assert "one-shot" in str(exc)
    else:
        raise AssertionError("normalize_cost must refuse a missing one-shot cost")


def test_norm_preset_loads() -> None:
    cfg = load_config("configs/retrieve_first.yaml", reward_preset="frontier_lambda20_norm")
    assert cfg["reward_weights"]["normalize_cost"] is True
    assert float(cfg["reward_weights"]["lambda_cost"]) == 20.0
    plain = load_config("configs/retrieve_first.yaml", reward_preset="frontier_lambda20")
    assert not plain["reward_weights"].get("normalize_cost")


def test_dense_obs_appends_after_the_25() -> None:
    set_encoder_for_tests(_fake_encoder)
    try:
        cfg = load_config("configs/retrieve_first_embed.yaml")
        assert obs_dim_for(cfg) == DENSE_OBS_DIM
        assert DENSE_OBS_DIM == OBS_DIM + 2 * EMBED_DIM
        plain = vectorize_structured_obs({"query": "Who is Ada?"}, {"agent": {"max_steps": 8}})
        dense = vectorize_structured_obs(
            {"query": "Who is Ada?", "passage_texts": ["Ada Lovelace. notes"]},
            cfg,
        )
        assert tuple(plain.shape) == (OBS_DIM,)
        assert tuple(dense.shape) == (DENSE_OBS_DIM,)
        assert np.allclose(dense[:OBS_DIM], plain)
        # Passage half is zeros before retrieval.
        empty = vectorize_structured_obs({"query": "Who is Ada?"}, cfg)
        assert np.allclose(empty[OBS_DIM + EMBED_DIM :], 0.0)
        mask = legal_mask(dense, cfg)
        assert mask.shape == (5,)
    finally:
        set_encoder_for_tests(None)


def test_embed_head_keeps_hidden_16_and_lifts_720_cap() -> None:
    mlp = PolicyMLP(16, obs_dim=DENSE_OBS_DIM)
    n = parameter_count(mlp)
    assert n > MAX_PARAM_COUNT
    out = mlp(torch.randn(2, DENSE_OBS_DIM))
    assert tuple(out.shape) == (2, 5)
    # Published head is unchanged.
    assert parameter_count(PolicyMLP(16)) == 501


def test_embed_checkpoint_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "embed.pt"
        pol = LearnedPolicy(hidden=16, seed=3, obs_dim=DENSE_OBS_DIM)
        pol.save(dest)
        loaded = LearnedPolicy.load(dest)
        assert loaded.obs_dim == DENSE_OBS_DIM
        x = torch.zeros(1, DENSE_OBS_DIM)
        assert torch.allclose(pol.mlp(x), loaded.mlp(x))


def test_progress_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "learned_policy.pt"
        path = _progress_path(ckpt)
        assert path.name == "learned_policy_progress.pt"
        policy = LearnedPolicy(hidden=8, seed=0)
        opt = torch.optim.Adam(policy.parameters(), lr=0.003)
        dummy = torch.zeros(1, OBS_DIM)
        loss = policy.mlp(dummy).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        save_progress(
            path,
            epoch=2,
            next_index=17,
            order_ids=["a", "b", "c"],
            policy=policy,
            optimizer=opt,
            baseline=0.1,
            best_eval_reward=0.2,
            epoch_rewards=[0.3, 0.4],
            epoch_em=[1.0, 0.0],
            epoch_steps=[2.0, 3.0],
            epoch_retrieve=[1.0, 2.0],
            epoch_verify=[0.0, 1.0],
            phase="train",
            seed=42,
            hidden=8,
        )
        loaded = load_progress(path)
        assert int(loaded["epoch"]) == 2
        assert int(loaded["next_index"]) == 17
        assert loaded["order_ids"] == ["a", "b", "c"]
        assert loaded["phase"] == "train"
        restored = LearnedPolicy(hidden=8, seed=0)
        restored.mlp.load_state_dict(loaded["policy_state"])
        assert torch.allclose(policy.mlp(dummy), restored.mlp(dummy))


def main() -> None:
    test_default_reward_ignores_oneshot_cost()
    test_normalized_reward_divides_dollars_by_oneshot()
    test_normalized_reward_lambda_zero_drops_dollar_term()
    test_normalized_reward_requires_oneshot_cost()
    test_norm_preset_loads()
    test_dense_obs_appends_after_the_25()
    test_embed_head_keeps_hidden_16_and_lifts_720_cap()
    test_embed_checkpoint_roundtrip()
    test_progress_roundtrip()
    print("POINT1 2x2 OK")


if __name__ == "__main__":
    main()
