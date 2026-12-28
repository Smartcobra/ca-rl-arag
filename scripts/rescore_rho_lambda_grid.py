#!/usr/bin/env python3
"""Re-score logged trajectories on a rho x lambda grid. No GPU.

The frozen controllers are already on disk. Changing rho or lambda does not
change the answers, the dollars, or the latency. It only changes the reward.

Equation 1:
    R = Q - lambda * dollars - c_lat - p_hall - rho * max(0, n_steps - 1)
        - p_bud + unused_budget_bonus

The frozen v4 files store wall-clock c_lat. Table 2 matches that scoring.
Later learned files store nominal c_lat. This script uses the c_lat already
logged on each row.

  python scripts/rescore_rho_lambda_grid.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "results" / "trajectories"
METRICS = ROOT / "results" / "metrics"
OUT = METRICS / "rho_lambda_grid.json"

ALPHA = 1.0
BETA = 0.4
GAMMA = 0.15

FROZEN = (
    ("oneshot", "baseline_default_v4.jsonl"),
    ("rule", "rule_based_default_v4.jsonl"),
    ("max_tools", "max_tools_default_v4.jsonl"),
    ("six_step", "fixed_recipe_default_v4.jsonl"),
)

LAMBDAS = (2.0, 5.0, 20.0, 30.0, 40.0, 60.0, 80.0)
RHOS = (0.0, 0.02)

# Table 2, default weights lambda=2 and rho=0.02.
TABLE2_REWARD = {
    "oneshot": 0.5810578474870248,
    "rule": 0.5341919942566355,
    "max_tools": 0.5026069203298525,
    "six_step": 0.4981635728075926,
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def quality(row: dict) -> float:
    return (
        ALPHA * float(row["q_ans"])
        + BETA * float(row["q_ground"])
        + GAMMA * float(row["q_cal"])
    )


def reward_eq1(row: dict, lam: float, rho: float) -> float:
    p_act = float(rho) * max(0, int(row["n_steps"]) - 1)
    return (
        quality(row)
        - float(lam) * float(row["total_usd"])
        - float(row["c_lat"])
        - float(row["p_hall"])
        - p_act
        - float(row.get("p_bud") or 0.0)
        + float(row.get("unused_budget_bonus") or 0.0)
    )


def reward_eq2(row: dict, oneshot_usd: float, lam: float, rho: float) -> float:
    p_act = float(rho) * max(0, int(row["n_steps"]) - 1)
    dollars = float(row["total_usd"])
    denom = float(oneshot_usd) if float(oneshot_usd) > 0.0 else 1e-12
    if float(lam) == 0.0:
        cost = float(row["c_lat"])
    else:
        cost = (dollars / denom) / float(lam) + float(row["c_lat"])
    return (
        quality(row)
        - cost
        - float(row["p_hall"])
        - p_act
        - float(row.get("p_bud") or 0.0)
        + float(row.get("unused_budget_bonus") or 0.0)
    )


def mean(xs: list[float]) -> float:
    if not xs:
        raise ValueError("empty list")
    return float(sum(xs) / len(xs))


def load_frozen() -> dict[str, list[dict]]:
    loaded = {}
    for name, filename in FROZEN:
        path = TRAJ / filename
        if not path.exists():
            raise SystemExit(f"missing frozen trajectories: {path}")
        rows = load_jsonl(path)
        if len(rows) != 300:
            raise SystemExit(f"{filename} has {len(rows)} rows, expected 300")
        loaded[name] = rows
    return loaded


def mean_reward_eq1(rows: list[dict], lam: float, rho: float) -> float:
    return mean([reward_eq1(row, lam, rho) for row in rows])


def derivation(frozen: dict[str, list[dict]]) -> dict:
    oneshot = {row["id"]: row for row in frozen["oneshot"]}
    max_rows = frozen["max_tools"]
    extra_usd = mean(
        [float(row["total_usd"]) - float(oneshot[row["id"]]["total_usd"]) for row in max_rows]
    )
    extra_q = mean(
        [quality(row) - quality(oneshot[row["id"]]) for row in max_rows]
    )
    extra_steps = mean(
        [float(row["n_steps"]) - float(oneshot[row["id"]]["n_steps"]) for row in max_rows]
    )
    extra_lat = mean(
        [float(row["c_lat"]) - float(oneshot[row["id"]]["c_lat"]) for row in max_rows]
    )
    lambda_star_dollars = extra_q / extra_usd if extra_usd else None
    retrieve_usd = 5e-5
    oneshot_usd = mean([float(row["total_usd"]) for row in frozen["oneshot"]])
    return {
        "oneshot_usd": oneshot_usd,
        "max_tools_extra_usd": extra_usd,
        "max_tools_extra_quality": extra_q,
        "max_tools_extra_steps": extra_steps,
        "max_tools_extra_c_lat": extra_lat,
        "rho_charge_on_extra_steps": 0.02 * extra_steps,
        "dollar_term_lambda2": 2.0 * extra_usd,
        "dollar_term_lambda20": 20.0 * extra_usd,
        "dollar_term_lambda80": 80.0 * extra_usd,
        "lambda_star_quality_over_dollars": lambda_star_dollars,
        "bm25_retrieve_usd": retrieve_usd,
        "rho_over_lambda2_retrieve": 0.02 / (2.0 * retrieve_usd),
        "normalized_retrieve_share": retrieve_usd / oneshot_usd,
        "normalized_max_tools_extra_bills": mean(
            [
                (float(row["total_usd"]) - float(oneshot[row["id"]]["total_usd"]))
                / float(oneshot[row["id"]]["total_usd"])
                for row in max_rows
            ]
        ),
    }


def grid_eq1(frozen: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for rho in RHOS:
        for lam in LAMBDAS:
            scores = {
                name: mean_reward_eq1(frozen[name], lam, rho) for name, _ in FROZEN
            }
            winner = max(scores, key=scores.get)
            rows.append(
                {
                    "equation": 1,
                    "rho": rho,
                    "lambda": lam,
                    "rewards": scores,
                    "winner": winner,
                }
            )
    return rows


def grid_eq2(frozen: dict[str, list[dict]]) -> list[dict]:
    oneshot = {row["id"]: row for row in frozen["oneshot"]}
    rows = []
    for rho in RHOS:
        for lam in LAMBDAS:
            scores = {}
            for name, _ in FROZEN:
                scores[name] = mean(
                    [
                        reward_eq2(row, float(oneshot[row["id"]]["total_usd"]), lam, rho)
                        for row in frozen[name]
                    ]
                )
            winner = max(scores, key=scores.get)
            rows.append(
                {
                    "equation": 2,
                    "rho": rho,
                    "lambda": lam,
                    "rewards": scores,
                    "winner": winner,
                }
            )
    return rows


def crossover_lambda(frozen: dict[str, list[dict]], rho: float) -> float | None:
    """Lambda where max tools and one-shot tie under Equation 1. None if no tie in (0, 200)."""
    lo, hi = 0.0, 200.0
    s_max_lo = mean_reward_eq1(frozen["max_tools"], lo, rho)
    s_one_lo = mean_reward_eq1(frozen["oneshot"], lo, rho)
    s_max_hi = mean_reward_eq1(frozen["max_tools"], hi, rho)
    s_one_hi = mean_reward_eq1(frozen["oneshot"], hi, rho)
    if (s_max_lo - s_one_lo) * (s_max_hi - s_one_hi) > 0:
        return None
    for _ in range(50):
        mid = (lo + hi) / 2.0
        s_max = mean_reward_eq1(frozen["max_tools"], mid, rho)
        s_one = mean_reward_eq1(frozen["oneshot"], mid, rho)
        if s_max > s_one:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def check_table2(frozen: dict[str, list[dict]]) -> None:
    for name, expected in TABLE2_REWARD.items():
        got = mean_reward_eq1(frozen[name], 2.0, 0.02)
        if abs(got - expected) > 1e-9:
            raise SystemExit(
                f"Table 2 mismatch for {name}: rescored {got} vs logged {expected}"
            )


def normalized_lambda20_collapsed() -> list[dict]:
    """Read the already-run normalized lambda=20 exams. No training."""
    rows = []
    specs = (
        ("current", 42, "learned_frontier_lambda20_norm_p1n42.json"),
        ("current", 43, "learned_frontier_lambda20_norm_p1n43.json"),
        ("current", 44, "learned_frontier_lambda20_norm_p1n44.json"),
        ("embed", 42, "learned_frontier_lambda20_norm_p1en42.json"),
        ("embed", 43, "learned_frontier_lambda20_norm_p1en43.json"),
        ("embed", 44, "learned_frontier_lambda20_norm_p1en44.json"),
    )
    for controller, seed, filename in specs:
        path = METRICS / filename
        if not path.exists():
            rows.append(
                {
                    "controller": controller,
                    "seed": seed,
                    "path": filename,
                    "present": False,
                }
            )
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        summary = blob["summary"] if "summary" in blob else blob
        rows.append(
            {
                "controller": controller,
                "seed": seed,
                "path": filename,
                "present": True,
                "n_correct": summary.get("n_correct"),
                "mean_n_steps": summary.get("mean_n_steps"),
                "mean_total_usd": summary.get("mean_total_usd"),
                "retrieve_then_stop": (
                    float(summary.get("mean_n_steps") or 0.0) == 2.0
                    and float(summary.get("mean_n_retrieve") or 0.0) == 1.0
                ),
            }
        )
    return rows


def build_report() -> dict:
    frozen = load_frozen()
    check_table2(frozen)
    derived = derivation(frozen)
    eq1 = grid_eq1(frozen)
    eq2 = grid_eq2(frozen)
    return {
        "latency": "logged c_lat on each frozen row; Table 2 matches this scoring",
        "n": 300,
        "derivation": derived,
        "crossover_eq1_rho0": crossover_lambda(frozen, 0.0),
        "crossover_eq1_rho002": crossover_lambda(frozen, 0.02),
        "grid_eq1": eq1,
        "grid_eq2": eq2,
        "normalized_lambda20": normalized_lambda20_collapsed(),
    }


def print_report(report: dict) -> None:
    d = report["derivation"]
    print("Equation 1 magnitudes, frozen controllers, 300 questions")
    print(f"  one-shot bill                 {d['oneshot_usd']:.6e}")
    print(f"  max tools extra dollars       {d['max_tools_extra_usd']:.6e}")
    print(f"  max tools extra quality       {d['max_tools_extra_quality']:.5f}")
    print(f"  extra steps                   {d['max_tools_extra_steps']:.2f}")
    print(f"  rho=0.02 charge on those steps {d['rho_charge_on_extra_steps']:.3f}")
    print(f"  dollar term at lambda=2       {d['dollar_term_lambda2']:.5f}")
    print(f"  dollar term at lambda=20      {d['dollar_term_lambda20']:.5f}")
    print(f"  dollar term at lambda=80      {d['dollar_term_lambda80']:.5f}")
    print(f"  lambda* quality/dollars       {d['lambda_star_quality_over_dollars']:.2f}")
    print(f"  crossover rho=0               {report['crossover_eq1_rho0']}")
    print(f"  crossover rho=0.02            {report['crossover_eq1_rho002']}")
    print()
    print("Equation 1 grid. Winner is the frozen controller with the highest mean reward.")
    for row in report["grid_eq1"]:
        rewards = " ".join(f"{k}={v:.3f}" for k, v in row["rewards"].items())
        print(f"  rho={row['rho']:<4} lambda={row['lambda']:<4} winner={row['winner']:<9} {rewards}")
    print()
    print("Equation 2 grid, same frozen trajectories.")
    for row in report["grid_eq2"]:
        print(
            f"  rho={row['rho']:<4} lambda={row['lambda']:<4} winner={row['winner']}"
        )
    print()
    print("Normalized lambda=20 exams already on disk:")
    for row in report["normalized_lambda20"]:
        if not row["present"]:
            print(f"  missing {row['path']}")
            continue
        print(
            f"  {row['controller']:7} seed {row['seed']}  "
            f"{int(row['n_correct'])}/300  steps {row['mean_n_steps']}  "
            f"retrieve-then-stop {row['retrieve_then_stop']}"
        )


def main() -> None:
    report = build_report()
    print_report(report)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
