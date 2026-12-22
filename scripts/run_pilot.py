#!/usr/bin/env python3
"""Run Milestone-2 pilot: baseline RAG + agentic policies + optional env rollouts."""

from __future__ import annotations

# Secondary CUDA allocator hint. Must be set before torch is imported.
# This does not free referenced tensors; lifecycle cleanup below is the primary fix.
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agentic_rag import AgenticRAG
from src.config import load_config, resolve_path
from src.data.loaders import stratified_limit
from src.data.preflight import assert_ranking_data, corpus_fingerprint
from src.evaluate import evaluate_agent, evaluate_baseline, save_metrics
from src.generation import build_generator
from src.gpu import cleanup_gpu_resources, log_gpu_memory
from src.metrics import counts_by_dataset, format_eval_summary, merge_pilot_summary_results
from src.oneshot_cost import (
    attach_oneshot_cache,
    ensure_oneshot_usd_cache,
    normalize_cost_enabled,
    oneshot_cache_path,
)
from src.policies import get_policy
from src.rag_baseline import RAGBaseline
from src.rag_env import ACTION_TO_IDX, AgenticRAGEnv
from src.retrieval import BM25Retriever
from src.utils import ensure_dir, read_jsonl, set_seed, write_jsonl


def _clean_suffix(suffix: str | None) -> str:
    return (suffix or "").strip().strip("_")


def _artifact_stem(policy_name: str, preset: str, suffix: str | None) -> str:
    """Unsuffixed files stay `<policy>_<preset>`. A suffix forks every policy.

    The suffix is how one index is kept apart from another. A frozen baseline
    re-run on a rebuilt corpus must not overwrite the file that an older
    figure was built from.
    """
    stem = f"{policy_name}_{preset}"
    cleaned = _clean_suffix(suffix)
    if cleaned:
        return f"{stem}_{cleaned}"
    return stem


def _write_result_figures(summary_path: Path, figs_dir: Path, ablation_path: Path) -> None:
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from plot_results import write_figures

    write_figures(summary_path, figs_dir, ablation_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--reward-preset", default=None)
    parser.add_argument("--split", choices=["eval", "train"], default="eval")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional stratified cap (preserves Hotpot/NQ mix). Default: full eval file.",
    )
    parser.add_argument(
        "--policies",
        default="naive_rag,rule_based,max_tools,learned",
        help=(
            "Comma-separated policies. learned is skipped if the checkpoint is missing. "
            "This run's rows merge into an existing pilot_summary_*.json; they do not drop other policies."
        ),
    )
    parser.add_argument(
        "--learned-checkpoint",
        default=None,
        help="Override policy.learned.checkpoint (eval scoring only; does not train).",
    )
    parser.add_argument(
        "--artifact-suffix",
        default=None,
        help=(
            "Append to every metric, trajectory, and summary filename (example: best, v3). "
            "Use when scoring <stem>_best.pt, and when re-running frozen baselines on a "
            "rebuilt corpus, so the earlier files stay as the record of the earlier index."
        ),
    )
    parser.add_argument("--run-env-check", action="store_true", help="Roll a few Gymnasium episodes")
    parser.add_argument(
        "--skip-data-check",
        action="store_true",
        help="Skip eval-size + corpus-size preflight (synthetic / extractive debug only).",
    )
    parser.add_argument(
        "--no-abstain",
        action="store_true",
        help="Refusal ablation: never emit ABSTAIN (generation.allow_abstain=false).",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip rewriting results/figs (use when scoring a non-ranking preset).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, reward_preset=args.reward_preset)
    if args.no_abstain:
        cfg.setdefault("generation", {})["allow_abstain"] = False
    set_seed(int(cfg["experiment"]["seed"]))

    corpus = read_jsonl(resolve_path(cfg, cfg["data"]["corpus_file"]))
    examples = read_jsonl(resolve_path(cfg, cfg["data"][f"{args.split}_file"]))
    n_file = counts_by_dataset(examples)
    if not args.skip_data_check:
        assert_ranking_data(cfg, examples, corpus, split=args.split)
    examples = stratified_limit(examples, args.limit, seed=int(cfg["experiment"]["seed"]))
    n_run = counts_by_dataset(examples)
    if args.limit:
        print(f"Stratified --limit {args.limit}: {n_file} -> {n_run}")

    retriever = BM25Retriever(corpus)
    fingerprint = corpus_fingerprint(corpus)
    print(
        f"Corpus={len(retriever)} examples={len(examples)} by_dataset={n_run} "
        f"preset={cfg['reward_preset_name']}"
    )
    print(f"Corpus fingerprint: {fingerprint['n_passages']} passages, id sha1 {fingerprint['sha1']}")

    traj_dir = ensure_dir(resolve_path(cfg, cfg["logging"]["trajectory_dir"]))
    metrics_dir = ensure_dir(resolve_path(cfg, cfg["logging"]["metrics_dir"]))

    results = {}
    generator = None
    baseline = None
    agent = None
    env = None
    policy_names = [p.strip() for p in args.policies.split(",") if p.strip()]
    run_naive = any(p == "naive_rag" for p in policy_names)

    # Strategy B: one immutable inference model shared across policies.
    # Isolation is at the policy/reward layer, not by loading a new Qwen copy.
    log_gpu_memory("before model creation")
    generator = build_generator(cfg)
    log_gpu_memory("after model creation")

    try:
        # Same generator for the one-shot cache, the baseline, and the agent.
        agent = AgenticRAG(cfg, retriever, generator=generator)
        # Normalized reward needs each question's retrieve-then-stop dollar cost
        # before any policy is scored. The cache is shared across presets.
        if normalize_cost_enabled(cfg):
            cache_env = AgenticRAGEnv(
                cfg,
                retriever,
                examples,
                seed=int(cfg["experiment"]["seed"]),
                agent=agent,
            )
            oneshot_cache = ensure_oneshot_usd_cache(
                cache_env,
                cfg,
                examples,
                oneshot_cache_path(metrics_dir),
            )
            attach_oneshot_cache(agent.reward_computer, oneshot_cache)
            print(f"one-shot USD cache n={len(oneshot_cache)}")

        # 1) Standard RAG baseline (only if requested — skip on --policies learned)
        if run_naive:
            log_gpu_memory("before naive_rag")
            baseline = RAGBaseline(cfg, retriever, generator=generator)
            if normalize_cost_enabled(cfg):
                attach_oneshot_cache(baseline.reward_computer, oneshot_cache)
            base_artifact = _artifact_stem("baseline", cfg["reward_preset_name"], args.artifact_suffix)
            base_path = traj_dir / f"{base_artifact}.jsonl"
            if base_path.exists():
                base_path.unlink()
            base_out = evaluate_baseline(baseline, examples, out_path=base_path)
            save_metrics(
                metrics_dir / f"{base_artifact}.json",
                base_out["summary"],
                {"policy": "naive_rag", "artifact": base_artifact, "corpus": fingerprint},
            )
            results["naive_rag"] = base_out["summary"]
            print(format_eval_summary("naive_rag", base_out["summary"]))
            del base_out
            log_gpu_memory("after naive_rag")

        # 2) Agentic policies — same generator, different action policies
        if any(p.lower() in {"learned", "reinforce"} for p in policy_names):
            from src.policies.learned import learned_checkpoint_path

            ckpt = learned_checkpoint_path(cfg, args.learned_checkpoint)
            learned_only = all(p.lower() in {"learned", "reinforce"} for p in policy_names)
            if not ckpt.exists():
                msg = (
                    f"learned checkpoint missing: {ckpt}. "
                    "Train first: python scripts/train_policy.py"
                )
                if learned_only:
                    raise SystemExit(msg)
                print(f"Skipping learned: {msg}")
                policy_names = [p for p in policy_names if p.lower() not in {"learned", "reinforce"}]
        for name in policy_names:
            if name == "naive_rag":
                continue
            policy_fn, policy_name = get_policy(name, cfg=cfg, checkpoint=args.learned_checkpoint)
            log_gpu_memory(f"before {policy_name}")
            artifact = _artifact_stem(policy_name, cfg["reward_preset_name"], args.artifact_suffix)
            out_path = traj_dir / f"{artifact}.jsonl"
            if out_path.exists():
                out_path.unlink()
            out = evaluate_agent(agent, examples, policy_fn, policy_name, out_path=out_path)
            save_metrics(
                metrics_dir / f"{artifact}.json",
                out["summary"],
                {"policy": policy_name, "artifact": artifact, "corpus": fingerprint},
            )
            results[policy_name] = out["summary"]
            print(format_eval_summary(policy_name, out["summary"]))
            del out
            log_gpu_memory(f"after {policy_name}")

        # 3) Optional Gymnasium env sanity — reuse the agent (do not load a third model)
        if args.run_env_check and examples:
            log_gpu_memory("before env_check")
            env = AgenticRAGEnv(cfg, retriever, examples, seed=cfg["experiment"]["seed"], agent=agent)
            env_rows = []
            for i, ex in enumerate(examples[: min(5, len(examples))]):
                # rule-like action sequence via env API
                obs, info = env.reset(options={"example": ex})
                done = False
                total_r = 0.0
                steps = 0
                policy_fn, _ = get_policy("rule_based")
                # Use structured obs from info for policy; env also exposes vector obs
                state = env._state
                while not done and steps < int(cfg["agent"]["max_steps"]):
                    structured = info.get("structured_obs") or state.observation(env._tracker, cfg)
                    action_name = policy_fn(structured, state)
                    obs, r, term, trunc, info = env.step(ACTION_TO_IDX[action_name])
                    total_r += float(r)
                    done = term or trunc
                    steps += 1
                    state = env._state
                env_rows.append(
                    {
                        "id": ex.get("id"),
                        "reward": total_r,
                        "em": (info.get("episode_result") or {}).get("em"),
                        "f1": (info.get("episode_result") or {}).get("f1"),
                    }
                )
            write_jsonl(traj_dir / "env_rollouts.jsonl", env_rows)
            print("env_rollouts:", json.dumps(env_rows, indent=2))
            log_gpu_memory("after env_check")

        n_by_dataset = counts_by_dataset(examples)
        suffix = _clean_suffix(args.artifact_suffix)
        summary_name = f"pilot_summary_{cfg['reward_preset_name']}"
        if suffix:
            summary_name = f"{summary_name}_{suffix}"
        summary_path = metrics_dir / f"{summary_name}.json"
        existing_summary = None
        # A suffixed exam (the _best.pt row) must not replace the last-epoch summary.
        if suffix:
            existing_summary = None
        elif summary_path.exists():
            try:
                loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"Could not read existing {summary_path.name} ({exc}); writing this run only")
            else:
                if isinstance(loaded, dict):
                    existing_summary = loaded
        merged_results = merge_pilot_summary_results(existing_summary, results)
        kept = [k for k in merged_results if k not in results]
        if existing_summary is None:
            print(f"Wrote new {summary_path.name} (no prior file)")
        elif kept:
            print(
                f"Merged into existing {summary_path.name} "
                f"(kept {', '.join(kept)}; wrote {', '.join(results) or 'nothing'})"
            )
        else:
            print(f"Merged into existing {summary_path.name} (wrote {', '.join(results) or 'nothing'})")
        summary_path.write_text(
            json.dumps(
                {
                    "reward_preset": cfg["reward_preset_name"],
                    "n_examples": len(examples),
                    "n_examples_by_dataset": n_by_dataset,
                    "n_examples_in_file": sum(n_file.values()),
                    "n_examples_by_dataset_in_file": n_file,
                    "limit": args.limit,
                    "split": args.split,
                    "corpus": fingerprint,
                    "results": merged_results,
                    "ablation_presets_available": cfg["reward_ablation_presets"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Wrote {summary_path}")
        if not args.no_figures:
            figs_dir = ensure_dir(resolve_path(cfg, cfg["logging"]["figs_dir"]))
            _write_result_figures(summary_path, figs_dir, metrics_dir / "reward_ablation_table.json")
    finally:
        log_gpu_memory("before cleanup")
        cleanup_gpu_resources(env, agent, baseline, generator)
        env = agent = baseline = generator = None
        log_gpu_memory("after cleanup")


if __name__ == "__main__":
    main()
