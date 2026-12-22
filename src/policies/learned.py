"""Tiny MLP action head for Milestone-3 REINFORCE (train-only).

Input is the 25-d vector from ``AgenticRAGEnv._vector_obs``. Output is 5
logits in ``ACTIONS`` order. Hidden width is capped: the train slice is
too small for a wide net.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from ..agentic_rag import ACTIONS, AgentState
from ..rag_env import DENSE_OBS_DIM, IDX_TO_ACTION, OBS_DIM, vectorize_structured_obs

N_ACTIONS = len(ACTIONS)
MAX_HIDDEN = 32
# 25→16→5 = 501. 25→32→5 = 997, which is over the cap, so width 32 raises.
# Width 23 is 718 and still fits. The cap stays 720.
MAX_PARAM_COUNT = 720

# Vector layout must match AgenticRAGEnv._vector_obs. Append-only:
# [mean_score, n_evidence/10, remaining_steps/max, remaining_usd/max_usd,
#  verify_support, verify_contra, retrieve/3, rewrite/2, rerank/2, verify/2,
#  top1_bm25, top1_top2_gap, verify_one_hot × 3, top5_min,
#  question_length, who, what, when, which, yes/no, entity_count,
#  draft_abstain, draft_overlap]
# Score channels are train-slice z-scores clipped to [-3, 3], not tanh(score/5).
_IDX_N_EVIDENCE = 1
_IDX_REMAINING_STEPS = 2
_IDX_RETRIEVE = 6
_IDX_REWRITE = 7
_IDX_RERANK = 8
_IDX_VERIFY = 9


def assert_train_only_path(path: str | Path) -> Path:
    """Refuse any path whose filename looks like the locked eval split."""
    p = Path(path)
    if "eval" in p.name.lower():
        raise ValueError(
            f"Refusing to load eval data for training: {p}. "
            "Use train_slice.jsonl or valid_slice.jsonl. Never eval_slice.jsonl."
        )
    return p


def parameter_count(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def _block_inert_actions(
    allow: np.ndarray,
    *,
    enabled: bool,
    query_already_searched: bool,
    n_verify: float,
    remaining_steps: float,
) -> None:
    """Block actions that cannot change the answer written at stop.

    A retrieve of a query already searched returns the same passages. A second
    verify does not enter the generator call at stop. A rewrite in the last
    slot before the forced stop cannot be followed by a retrieve. The first
    verify stays legal. The flag is ``agent.block_inert_actions``.
    """
    if not enabled:
        return
    if query_already_searched:
        allow[ACTIONS.index("retrieve")] = False
    if n_verify >= 1.0 - 1e-5:
        allow[ACTIONS.index("verify")] = False
    # remaining_steps == 1 is already stop-only. At 2, the next decision is that stop.
    if remaining_steps <= 2.0 + 1e-5:
        allow[ACTIONS.index("rewrite")] = False


def legal_mask(
    obs_vec: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    query_already_searched: bool = False,
) -> np.ndarray:
    """Boolean mask over ACTIONS. Cuts illegal / wasted tools on a tiny dataset.

    ``query_already_searched`` is read only when ``agent.block_inert_actions``
    is set. It is not one of the 25 network inputs.
    """
    cfg = cfg or {}
    agent = cfg.get("agent") or {}
    max_steps = float(agent.get("max_steps", 8))
    max_retrieve = float(agent.get("max_retrieve", 3))
    max_rewrite = float(agent.get("max_rewrite", 2))
    max_rerank = float(agent.get("max_rerank", 2))
    max_verify = float(agent.get("max_verify", 2))

    vec = np.asarray(obs_vec, dtype=np.float32).reshape(-1)
    # Embedding channels are appended after the 25. The mask still reads
    # indices 1, 2, and 6–9 of that prefix.
    if vec.size < OBS_DIM:
        raise ValueError(f"expected obs dim at least {OBS_DIM}, got {vec.size}")

    n_ev = float(vec[_IDX_N_EVIDENCE]) * 10.0
    remaining_steps = float(vec[_IDX_REMAINING_STEPS]) * max_steps
    n_retrieve = float(vec[_IDX_RETRIEVE]) * 3.0
    n_rewrite = float(vec[_IDX_REWRITE]) * 2.0
    n_rerank = float(vec[_IDX_RERANK]) * 2.0
    n_verify = float(vec[_IDX_VERIFY]) * 2.0

    allow = np.ones(N_ACTIONS, dtype=bool)
    if remaining_steps <= 1.0 + 1e-5:
        allow[:] = False
        allow[ACTIONS.index("stop")] = True
        return allow

    # The retrieve-first variant. Step 0 is not a learned choice: the second
    # action is the first one that can see a BM25 score.
    if bool(agent.get("force_first_retrieve")) and n_retrieve <= 1e-5:
        allow[:] = False
        allow[ACTIONS.index("retrieve")] = True
        return allow

    if n_ev < 0.5:
        allow[ACTIONS.index("rerank")] = False
        allow[ACTIONS.index("verify")] = False
        allow[ACTIONS.index("stop")] = False
        if n_retrieve >= max_retrieve - 1e-5:
            allow[ACTIONS.index("retrieve")] = False
        if n_rewrite >= max_rewrite - 1e-5:
            allow[ACTIONS.index("rewrite")] = False
    else:
        if n_retrieve >= max_retrieve - 1e-5:
            allow[ACTIONS.index("retrieve")] = False
        if n_rewrite >= max_rewrite - 1e-5:
            allow[ACTIONS.index("rewrite")] = False
        if n_rerank >= max_rerank - 1e-5:
            allow[ACTIONS.index("rerank")] = False
        if n_verify >= max_verify - 1e-5:
            allow[ACTIONS.index("verify")] = False

    _block_inert_actions(
        allow,
        enabled=bool(agent.get("block_inert_actions")),
        query_already_searched=bool(query_already_searched),
        n_verify=n_verify,
        remaining_steps=remaining_steps,
    )
    if not allow.any():
        allow[ACTIONS.index("stop")] = True
    return allow


class PolicyMLP(nn.Module):
    """obs_dim → hidden → 5. Default 25→16 is 501 parameters. Width 32 exceeds the 720 cap.

    The 720 cap applies only to the published 25-d head. The embedding head
    keeps hidden width 16 and is allowed to exceed 720, because the extra
    inputs are the point of that controller.
    """

    def __init__(self, hidden: int = 16, obs_dim: int = OBS_DIM):
        super().__init__()
        hidden = int(hidden)
        obs_dim = int(obs_dim)
        if hidden < 1 or hidden > MAX_HIDDEN:
            raise ValueError(f"hidden must be in 1..{MAX_HIDDEN} (got {hidden}); the train slice is not much data")
        if obs_dim not in {OBS_DIM, DENSE_OBS_DIM}:
            raise ValueError(f"obs_dim must be {OBS_DIM} or {DENSE_OBS_DIM} (got {obs_dim})")
        self.hidden = hidden
        self.obs_dim = obs_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),
        )
        if obs_dim == OBS_DIM and parameter_count(self) > MAX_PARAM_COUNT:
            raise ValueError(f"policy has {parameter_count(self)} params; cap is {MAX_PARAM_COUNT}")

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class LearnedPolicy:
    """CPU Categorical policy over the env action ids."""

    def __init__(self, hidden: int = 16, seed: int = 42, device: str = "cpu", obs_dim: int = OBS_DIM):
        self.hidden = int(hidden)
        self.obs_dim = int(obs_dim)
        self.seed = int(seed)
        self.device = torch.device(device)
        # Private CPU stream. Categorical.sample() uses the global RNG, so one
        # extra torch draw anywhere in the episode shifts every later action.
        self._rng = torch.Generator(device="cpu")
        self._rng.manual_seed(self.seed)
        # Weight init must depend on this seed, not on how many draws Qwen's
        # load took from the global RNG before the policy was built.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.mlp = PolicyMLP(self.hidden, obs_dim=self.obs_dim).to(self.device)
        self.mlp.train()

    def reseed_sampler(self, seed: int) -> None:
        """Restart the action stream. Called once per training question."""
        self._rng.manual_seed(int(seed) & 0x7FFFFFFF)

    def parameters(self):
        return self.mlp.parameters()

    def _dist(
        self,
        obs_np: np.ndarray,
        cfg: dict[str, Any] | None,
        *,
        query_already_searched: bool = False,
    ) -> Categorical:
        vec = np.asarray(obs_np, dtype=np.float32).reshape(-1)
        if vec.size != self.obs_dim:
            raise ValueError(f"expected obs dim {self.obs_dim}, got {vec.size}")
        obs = torch.as_tensor(vec.reshape(1, self.obs_dim), device=self.device)
        logits = self.mlp(obs)
        if cfg is not None:
            mask = torch.as_tensor(
                legal_mask(obs_np, cfg, query_already_searched=query_already_searched),
                device=self.device,
            )
            logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
        return Categorical(logits=logits)

    def act(
        self,
        obs_np: np.ndarray,
        cfg: dict[str, Any] | None = None,
        *,
        deterministic: bool = False,
        query_already_searched: bool = False,
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        dist = self._dist(obs_np, cfg, query_already_searched=query_already_searched)
        if deterministic:
            action = dist.probs.argmax(dim=-1)
        else:
            # Same distribution as Categorical.sample(), on self._rng only.
            action = torch.multinomial(dist.probs, num_samples=1, generator=self._rng).squeeze(-1)
        log_prob = dist.log_prob(action).squeeze()
        entropy = dist.entropy().squeeze()
        return int(action.item()), log_prob, entropy

    def log_prob_action(
        self,
        obs_np: np.ndarray,
        action_idx: int,
        cfg: dict[str, Any] | None = None,
        *,
        query_already_searched: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self._dist(obs_np, cfg, query_already_searched=query_already_searched)
        action = torch.as_tensor([int(action_idx)], device=self.device)
        return dist.log_prob(action).squeeze(), dist.entropy().squeeze()

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "state_dict": self.mlp.state_dict(),
            "hidden": self.hidden,
            "seed": self.seed,
            "obs_dim": self.obs_dim,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "LearnedPolicy":
        path = Path(path)
        try:
            payload = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location=device)
        saved_dim = int(payload.get("obs_dim") or OBS_DIM)
        if saved_dim not in {OBS_DIM, DENSE_OBS_DIM}:
            raise ValueError(
                f"{path} was trained with obs_dim={saved_dim}; this code expects {OBS_DIM} "
                f"or {DENSE_OBS_DIM}. A 10-d, 15-d, or 16-d checkpoint will not load into this head. "
                "Train a new checkpoint."
            )
        pol = cls(
            hidden=int(payload["hidden"]),
            seed=int(payload.get("seed") or 0),
            device=device,
            obs_dim=saved_dim,
        )
        try:
            pol.mlp.load_state_dict(payload["state_dict"])
        except RuntimeError as exc:
            raise ValueError(
                f"{path} does not match obs_dim={saved_dim}. "
                "A 10-d, 15-d, or 16-d checkpoint cannot load into this head."
            ) from exc
        return pol

    def as_callable(self, cfg: dict[str, Any], *, deterministic: bool = True):
        """``(structured_obs, state) -> action_name`` for ``evaluate_agent`` / ``run_pilot``."""
        self.mlp.eval()

        def policy_fn(obs: dict[str, Any], state: AgentState | None = None) -> str:
            del state
            vec = vectorize_structured_obs(obs, cfg)
            if vec.size != self.obs_dim:
                raise ValueError(
                    f"checkpoint obs_dim={self.obs_dim} but this config vectorized {vec.size}. "
                    "Score an embedding checkpoint with configs/retrieve_first_embed.yaml."
                )
            already = bool(obs.get("query_already_searched"))
            with torch.no_grad():
                action_idx, _, _ = self.act(
                    vec,
                    cfg=cfg,
                    deterministic=deterministic,
                    query_already_searched=already,
                )
            return IDX_TO_ACTION[action_idx]

        return policy_fn


def learned_checkpoint_path(cfg: dict[str, Any], checkpoint: str | Path | None = None) -> Path:
    from ..config import resolve_path

    learned = (cfg.get("policy") or {}).get("learned") or {}
    rel = checkpoint if checkpoint is not None else learned.get("checkpoint", "results/checkpoints/learned_policy.pt")
    if cfg.get("root"):
        return resolve_path(cfg, rel)
    return Path(rel)


def load_learned_policy_fn(
    cfg: dict[str, Any] | None,
    checkpoint: str | Path | None = None,
    *,
    deterministic: bool = True,
):
    if cfg is None:
        raise ValueError("learned policy requires cfg to resolve the checkpoint")
    path = learned_checkpoint_path(cfg, checkpoint)
    if not path.exists():
        raise FileNotFoundError(
            f"learned checkpoint missing: {path}. Train first: python scripts/train_policy.py"
        )
    return LearnedPolicy.load(path).as_callable(cfg, deterministic=deterministic)
