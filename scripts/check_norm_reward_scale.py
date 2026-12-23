#!/usr/bin/env python3
"""Short scale check for the normalized reward.

Loads a trained checkpoint, rolls greedy episodes, and prints:
- the action mix
- the mean quality term
- the mean cost term

The cost term must be clearly smaller than the quality term. A cost near 20
means the reward is still multiplying by λ, and the nine full runs should
not start.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agentic_rag import ACTIONS, AgenticRAG
from src.config import load_config, resolve_path
from src.generation import build_generator
from src.gpu import cleanup_gpu_resources, log_gpu_memory
from src.oneshot_cost import (
    attach_oneshot_cache,
    ensure_oneshot_usd_cache,
    normalize_cost_enabled,
    oneshot_cache_path,
)
from src.policies.learned import LearnedPolicy
from src.rag_env import AgenticRAGEnv
from src.retrieval import BM25Retriever
from src.utils import ensure_dir, read_jsonl


def _mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Print quality vs cost after a short normalized-reward train.")
    parser.add_argument("--config", default="configs/retrieve_first.yaml")
    parser.add_argument("--reward-preset", default="frontier_lambda20_norm")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--split",
        choices=["train", "valid"],
        default="valid",
        help="Questions to score. Default: the 180 validation questions.",
    )
    parser.add_argument(
        "--out",
        default="results/metrics/point1_norm_reward_scale_check.json",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, reward_preset=args.reward_preset)
    if not normalize_cost_enabled(cfg):
        raise SystemExit("Stop. This check is for a normalize_cost preset.")
    lam = float(cfg["reward_weights"]["lambda_cost"])

    split_key = "valid_file" if args.split == "valid" else "train_file"
    examples = read_jsonl(resolve_path(cfg, cfg["data"][split_key]))
    corpus = read_jsonl(resolve_path(cfg, cfg["data"]["corpus_file"]))
    ckpt = resolve_path(cfg, args.checkpoint)
    if not ckpt.exists():
        raise SystemExit(f"missing checkpoint {ckpt}")

    metrics_dir = ensure_dir(resolve_path(cfg, cfg["logging"]["metrics_dir"]))
    retriever = BM25Retriever(corpus)
    generator = None
    agent = None
    env = None
    log_gpu_memory("before model creation")
    generator = build_generator(cfg)
    log_gpu_memory("after model creation")

    try:
        agent = AgenticRAG(cfg, retriever, generator=generator)
        env = AgenticRAGEnv(cfg, retriever, examples, seed=int(cfg["experiment"]["seed"]), agent=agent)
        cache = ensure_oneshot_usd_cache(env, cfg, examples, oneshot_cache_path(metrics_dir))
        attach_oneshot_cache(env.reward_computer, cache)
        policy = LearnedPolicy.load(ckpt, device="cpu")
        policy.mlp.eval()

        actions = Counter()
        qualities: list[float] = []
        costs: list[float] = []
        n_retrieve_then_stop = 0

        for ex in examples:
            obs, _info = env.reset(options={"example": ex})
            done = False
            last_info: dict = {}
            while not done:
                state = env._state
                already = bool(state is not None and state.current_query in state.retrieved_queries)
                action_idx, _, _ = policy.act(
                    obs,
                    cfg=cfg,
                    deterministic=True,
                    query_already_searched=already,
                )
                obs, _r, term, trunc, last_info = env.step(action_idx)
                done = bool(term or trunc)
            history = list(env._state.action_history) if env._state is not None else []
            for name in history:
                actions[name] += 1
            if history[:2] == ["retrieve", "stop"]:
                n_retrieve_then_stop += 1
            rb = (last_info.get("episode_result") or {}).get("reward_breakdown") or {}
            qualities.append(float(rb.get("quality") or 0.0))
            costs.append(float(rb.get("cost_term") or 0.0))

        n = len(examples)
        n_actions = sum(actions.values()) or 1
        mean_quality = _mean(qualities)
        mean_cost = _mean(costs)
        report = {
            "checkpoint": str(ckpt),
            "preset": cfg["reward_preset_name"],
            "split": args.split,
            "n": n,
            "lambda_cost": lam,
            "action_mix": {name: actions.get(name, 0) for name in ACTIONS},
            "action_frac": {name: actions.get(name, 0) / n_actions for name in ACTIONS},
            "n_retrieve_then_stop": n_retrieve_then_stop,
            "mean_quality": mean_quality,
            "mean_cost_term": mean_cost,
            "oneshot_cost_if_lambda_ok": (1.0 / lam) if lam else None,
        }
        print("action mix:")
        for name in ACTIONS:
            count = actions.get(name, 0)
            print(f"  {name:8} {count:5d}  {count / n_actions:.3f}")
        print(f"retrieve-then-stop episodes: {n_retrieve_then_stop}/{n}")
        print(f"mean quality term per episode: {mean_quality:.4f}")
        print(f"mean cost term per episode:    {mean_cost:.4f}")
        if lam:
            print(f"one-shot cost term at this λ should be about {1.0 / lam:.4f}")

        out = resolve_path(cfg, args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("wrote", out)

        if mean_quality <= 0.0:
            raise SystemExit("Stop. Mean quality is 0. Do not start the nine runs.")
        if mean_cost >= mean_quality:
            raise SystemExit(
                "Stop. Mean cost term is not smaller than mean quality. "
                "Do not start the nine runs."
            )
        if mean_cost > 10.0 * max(mean_quality, 1e-9) or mean_cost >= 5.0:
            raise SystemExit(
                "Stop. Mean cost term is still on the old λ-multiply scale. "
                "Do not start the nine runs."
            )
        print("scale check ok: cost term is clearly smaller than quality. The nine runs can start.")
    finally:
        log_gpu_memory("before cleanup")
        cleanup_gpu_resources(env, agent, generator)
        env = agent = generator = None
        log_gpu_memory("after cleanup")


if __name__ == "__main__":
    main()
