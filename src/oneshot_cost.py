"""One-shot dollar cost of retrieve-then-stop, cached per question id.

The normalized reward divides the episode dollar cost by this number.
The cache does not depend on λ, so train, valid, and eval can share it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .policies import naive_stop_policy
from .rag_env import ACTION_TO_IDX, AgenticRAGEnv


def normalize_cost_enabled(cfg: dict[str, Any]) -> bool:
    return bool((cfg.get("reward_weights") or {}).get("normalize_cost"))


def oneshot_cache_path(metrics_dir: str | Path) -> Path:
    return Path(metrics_dir) / "oneshot_usd_cache.json"


def naive_episode(env: AgenticRAGEnv, cfg: dict[str, Any], example: dict[str, Any]) -> tuple[float, float]:
    """Deterministic retrieve-then-stop. Returns (reward, total_usd)."""
    _obs, info = env.reset(options={"example": example})
    state = env._state
    done = False
    reward = 0.0
    while not done and state is not None:
        structured = info.get("structured_obs") or state.observation(env._tracker, cfg)
        action_name = naive_stop_policy(structured, state)
        _obs, reward, term, trunc, info = env.step(ACTION_TO_IDX[action_name])
        state = env._state
        done = bool(term or trunc)
    ep = info.get("episode_result") or {}
    cost = ep.get("cost") or {}
    return float(reward), float(cost.get("total_usd") or 0.0)


def attach_oneshot_cache(reward_computer, cache: dict[str, float]) -> None:
    reward_computer.oneshot_usd_by_id = {str(k): float(v) for k, v in cache.items()}


def ensure_oneshot_usd_cache(
    env: AgenticRAGEnv,
    cfg: dict[str, Any],
    examples: list[dict[str, Any]],
    path: Path,
) -> dict[str, float]:
    stored: dict[str, float] = {}
    if path.exists():
        blob = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(blob, dict):
            stored = {str(k): float(v) for k, v in (blob.get("usd") or {}).items()}
    missing = [ex for ex in examples if str(ex.get("id")) not in stored]
    if missing:
        print(f"Caching one-shot USD for {len(missing)} questions")
    # The USD is the tracker total. Turn normalization off while we measure it,
    # otherwise compute() would ask for the cache we are still filling.
    was_norm = bool(getattr(env.reward_computer, "normalize_cost", False))
    env.reward_computer.normalize_cost = False
    try:
        for i, ex in enumerate(missing, start=1):
            _reward, usd = naive_episode(env, cfg, ex)
            stored[str(ex.get("id"))] = float(usd)
            if i % 25 == 0 or i == len(missing):
                print(f"  oneshot usd {i}/{len(missing)}")
                _write_cache(path, stored)
    finally:
        env.reward_computer.normalize_cost = was_norm
    if missing:
        _write_cache(path, stored)
    attach_oneshot_cache(env.reward_computer, stored)
    return stored


def _write_cache(path: Path, usd: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"n": len(usd), "usd": usd}, indent=2),
        encoding="utf-8",
    )
