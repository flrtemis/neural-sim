"""
self_modify.py — Adaptive Self-Modification Engine with Bayesian optimization
(RBF Gaussian Process + exact math.erf Expected Improvement), multi-objective
Pareto front (loss, forgetting, efficiency), evolutionary hyperparameter
population, 3-step diagnostic planning, delayed confidence scoring, parameter
interdependence rules, and automatic rollback.

Works seamlessly in two modes:
  1. Autonomous Meta-Optimizer (zero torch/scipy dependency; ideal for live
     CPU/NumPy Transformer training and Hugging Face Spaces): combines GP-EI,
     evolutionary population search, and diagnostic rule planning.
  2. LLM Tool-Call Mode: when given a PyTorch HuggingFace causal LM & tokenizer,
     prompts the model to inspect its own diagnostics and emit `self_modify`.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from metrics import safe_float

try:
    import torch
    _HAS_TORCH = True
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Modification:
    """A single recorded hyperparameter modification."""
    parameter: str
    old_value: float
    new_value: float
    reason: str
    timestamp: float
    step: int
    confidence: float = 0.5
    expected_improvement: float = 0.0
    source: str = "hybrid"
    rolled_back: bool = False


@dataclass
class ParetoPoint:
    """A non-dominated point on the (loss ↓, forgetting ↓, efficiency ↑) front."""
    loss: float
    forgetting: float
    efficiency: float
    parameters: dict
    step: int


SELF_MODIFY_TOOL = {
    "name": "self_modify",
    "description": (
        "Modify one of your own training parameters to improve learning. "
        "Analyze the diagnostic data and adjust a parameter if you identify an issue."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "parameter": {
                "type": "string",
                "enum": [
                    "learning_rate", "dropout", "temperature",
                    "gradient_clip_norm", "ewc_lambda", "weight_decay",
                    "beta1", "beta2", "sam_rho", "distill_alpha",
                    "replay_ratio", "llrd_factor",
                ],
            },
            "new_value": {"type": "number"},
            "reason": {"type": "string"},
        },
        "required": ["parameter", "new_value", "reason"],
    },
}


# ---------------------------------------------------------------------------
# Exact normal CDF/PDF (dependency-free via math.erf)
# ---------------------------------------------------------------------------

def _norm_cdf(x: np.ndarray) -> np.ndarray:
    vec_erf = np.vectorize(math.erf)
    return 0.5 * (1.0 + vec_erf(x / math.sqrt(2.0)))


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * np.clip(x, -30.0, 30.0) ** 2) / math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------------------
# SimpleGP — RBF Gaussian Process surrogate with Cholesky/ridge solve
# ---------------------------------------------------------------------------

class SimpleGP:
    """Minimal RBF-kernel Gaussian Process for Bayesian Expected Improvement."""

    def __init__(self, noise: float = 0.02, length_scale: float = 0.55):
        self.noise = noise
        self.length_scale = length_scale
        self.X: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self._K_inv: Optional[np.ndarray] = None
        self._alpha: Optional[np.ndarray] = None

    def _rbf_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        diff = X1[:, np.newaxis, :] - X2[np.newaxis, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
        return np.exp(-0.5 * dist_sq / max(self.length_scale ** 2, 1e-6))

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = np.asarray(X, dtype=np.float64).copy()
        self.y = np.asarray(y, dtype=np.float64).copy()
        n = len(self.X)
        K = self._rbf_kernel(self.X, self.X) + (self.noise + 1e-6) * np.eye(n)
        try:
            L = np.linalg.cholesky(K)
            L_inv = np.linalg.inv(L)
            self._K_inv = L_inv.T @ L_inv
            self._alpha = self._K_inv @ self.y
        except np.linalg.LinAlgError:
            self._K_inv = np.linalg.pinv(K)
            self._alpha = self._K_inv @ self.y

    def predict(self, X_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xs = np.asarray(X_star, dtype=np.float64)
        if self.X is None or len(self.X) == 0 or self._K_inv is None or self._alpha is None:
            return np.zeros(len(Xs)), np.ones(len(Xs))
        K_s = self._rbf_kernel(Xs, self.X)
        mean = K_s @ self._alpha
        var = 1.0 - np.sum((K_s @ self._K_inv) * K_s, axis=1)
        std = np.sqrt(np.clip(var, 1e-10, None))
        return mean, std

    def expected_improvement(self, X_star: np.ndarray, y_best: float, xi: float = 0.01) -> np.ndarray:
        mean, std = self.predict(X_star)
        improvement = y_best - mean - xi
        z = improvement / np.maximum(std, 1e-10)
        ei = improvement * _norm_cdf(z) + std * _norm_pdf(z)
        ei[std < 1e-9] = 0.0
        return np.maximum(0.0, ei)


# ---------------------------------------------------------------------------
# SelfModificationEngine
# ---------------------------------------------------------------------------

VALID_STRATEGIES = ("hybrid", "bayesian", "evolutionary", "planner", "llm")


class SelfModificationEngine:
    """Autonomous & LLM-assisted adaptive hyperparameter self-modification engine."""

    PARAM_NAMES = [
        "learning_rate", "dropout", "temperature",
        "gradient_clip_norm", "ewc_lambda", "weight_decay",
        "beta1", "beta2", "sam_rho", "distill_alpha",
        "replay_ratio", "llrd_factor",
    ]

    INTERDEPENDENCE = {
        "learning_rate": [("gradient_clip_norm", 1.25)],
        "dropout":       [("ewc_lambda", 0.90)],
        "sam_rho":       [("learning_rate", 1.08)],
        "distill_alpha": [("learning_rate", 0.94)],
    }

    DEFAULT_BOUNDS: Dict[str, List[float]] = {
        "learning_rate": [1e-4, 2e-2],
        "dropout": [0.0, 0.4],
        "temperature": [0.1, 2.0],
        "gradient_clip_norm": [0.2, 5.0],
        "ewc_lambda": [0.0, 10.0],
        "weight_decay": [0.0, 0.15],
        "beta1": [0.5, 0.99],
        "beta2": [0.85, 0.9999],
        "sam_rho": [0.0, 0.25],
        "distill_alpha": [0.0, 0.8],
        "replay_ratio": [0.0, 0.85],
        "llrd_factor": [0.6, 1.0],
    }

    def __init__(self, model, tokenizer, trainer, config: Optional[dict] = None, hook_manager=None):
        self.model = model
        self.tokenizer = tokenizer
        self.trainer = trainer
        self.config = config or {}
        self.sm_cfg = self.config.get("self_modify", {})
        self.hooks = hook_manager

        self.enabled = bool(self.sm_cfg.get("enabled", True))
        self.eval_every = max(5, int(self.sm_cfg.get("evaluate_every_n_steps", 25)))
        strat = str(self.sm_cfg.get("strategy", "hybrid")).lower()
        self.strategy = strat if strat in VALID_STRATEGIES else "hybrid"
        self._confidence_threshold = float(self.sm_cfg.get("confidence_threshold", 0.45))
        self._rollback_threshold = float(self.sm_cfg.get("rollback_threshold", 1.25))

        self.bounds: Dict[str, List[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in self.DEFAULT_BOUNDS.items()
        }
        for param, b in self.sm_cfg.get("parameter_bounds", {}).items():
            if isinstance(b, (list, tuple)) and len(b) == 2:
                self.bounds[param] = [float(b[0]), float(b[1])]

        self.reset()

    def reset(self) -> None:
        self.history: List[Modification] = []
        self._last_eval_step = 0
        self._eval_count = 0
        self._rollback_count = 0
        self._pareto_front: List[ParetoPoint] = []
        self._gp = SimpleGP(noise=0.02, length_scale=0.55)
        self._gp_X: List[np.ndarray] = []
        self._gp_y: List[float] = []
        self._gp_fitted = False
        self._population: List[Dict[str, float]] = self._init_population(8)
        self._population_fitness: List[Optional[float]] = [None] * 8
        self._active_genome_idx = 0
        self._pop_gen = 0
        self._confidence_history: Dict[str, List[Tuple[float, float]]] = {p: [] for p in self.PARAM_NAMES}
        self._pending_outcome: Optional[Tuple[str, float]] = None
        self._rollback_state: Optional[Dict[str, float]] = None
        self._rollback_loss_at_change: Optional[float] = None
        self._rollback_loss_window: List[float] = []
        self._rollback_window_size = 8
        self._plateau_history: List[float] = []
        self._curriculum_level = 1
        self._plan_queue: List[Dict[str, Any]] = []
        self._rng = np.random.RandomState(77)

    def configure(
        self,
        enabled: Optional[bool] = None,
        eval_every: Optional[int] = None,
        strategy: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        rollback_threshold: Optional[float] = None,
    ) -> dict:
        if enabled is not None:
            self.enabled = bool(enabled)
        if eval_every is not None:
            self.eval_every = int(np.clip(eval_every, 5, 1000))
        if strategy is not None:
            s = strategy.lower()
            if s not in VALID_STRATEGIES:
                raise ValueError(f"Invalid strategy '{strategy}'. Valid: {VALID_STRATEGIES}")
            self.strategy = s
        if confidence_threshold is not None:
            self._confidence_threshold = float(np.clip(confidence_threshold, 0.0, 0.95))
        if rollback_threshold is not None:
            self._rollback_threshold = float(np.clip(rollback_threshold, 1.02, 3.0))
        return self.get_optimization_state()

    def _init_population(self, pop_size: int) -> List[Dict[str, float]]:
        state = self.trainer.get_state() if self.trainer is not None else {}
        rng = np.random.RandomState(0)
        pop = []
        for i in range(pop_size):
            cfg: Dict[str, float] = {}
            for param in self.PARAM_NAMES:
                lo, hi = self.bounds.get(param, [0.0, 1.0])
                cur = float(np.clip(safe_float(state.get(param, 0.5 * (lo + hi))), lo, hi))
                if i == 0:
                    cfg[param] = cur
                elif param == "learning_rate":
                    log_lo, log_hi = math.log(max(lo, 1e-8)), math.log(max(hi, 1e-7))
                    cfg[param] = float(math.exp(rng.uniform(log_lo, log_hi)))
                else:
                    # Centered mildly around current defaults for stability
                    span = hi - lo
                    cfg[param] = float(np.clip(cur + rng.uniform(-0.35, 0.35) * span, lo, hi))
            pop.append(cfg)
        return pop

    def should_evaluate(self, step: int) -> bool:
        if not self.enabled or step <= 0:
            return False
        return (step - self._last_eval_step) >= self.eval_every

    def observe_loss(self, current_loss: float) -> Optional[Modification]:
        """Track loss every step so automatic rollback reacts promptly to spikes."""
        if self._rollback_state is None or self._rollback_loss_at_change is None:
            return None
        loss = safe_float(current_loss)
        self._rollback_loss_window.append(loss)
        if len(self._rollback_loss_window) > self._rollback_window_size:
            self._rollback_loss_window = self._rollback_loss_window[-self._rollback_window_size:]
        if len(self._rollback_loss_window) >= 4 and self._rollback_loss_at_change > 0.05:
            recent_avg = float(np.mean(self._rollback_loss_window[-4:]))
            baseline = self._rollback_loss_at_change
            if recent_avg > baseline * self._rollback_threshold:
                return self.rollback(
                    reason=f"Auto-rollback: 4-step loss {recent_avg:.3f} exceeded {self._rollback_threshold:.2f}× baseline {baseline:.3f}"
                )
        return None

    def rollback(self, reason: str = "Manual rollback to last safe checkpoint") -> Optional[Modification]:
        """Restore the most recently snapshotted parameter configuration."""
        if not self._rollback_state or self.trainer is None:
            return None
        state = self.trainer.get_state()
        restored_param = "learning_rate"
        old_val = safe_float(state.get(restored_param, 0.0))
        new_val = safe_float(self._rollback_state.get(restored_param, old_val))
        for param, val in self._rollback_state.items():
            if val is not None:
                cur = safe_float(state.get(param, val))
                if abs(cur - float(val)) > 1e-10:
                    restored_param, old_val, new_val = param, cur, float(val)
                self.trainer.update_param(param, float(val))
        if self.history and not self.history[-1].rolled_back:
            self.history[-1].rolled_back = True
        if self._pending_outcome is not None:
            p_name, loss_before = self._pending_outcome
            last_loss = self._rollback_loss_window[-1] if self._rollback_loss_window else loss_before * 1.3
            self._record_outcome(p_name, loss_before, max(last_loss, loss_before * 1.1))
            self._pending_outcome = None
        self._rollback_count += 1
        self._rollback_state = None
        self._rollback_loss_at_change = None
        self._rollback_loss_window.clear()
        self._plan_queue.clear()

        mod = Modification(
            parameter=restored_param,
            old_value=old_val,
            new_value=new_val,
            reason=reason,
            timestamp=time.time(),
            step=int(state.get("step", 0)),
            confidence=1.0,
            expected_improvement=0.0,
            source="rollback",
            rolled_back=True,
        )
        self.history.append(mod)
        return mod

    # -----------------------------------------------------------------------
    # Pareto front, GP surrogate, evolutionary breeding, confidence
    # -----------------------------------------------------------------------

    def _param_to_vector(self, params: dict) -> np.ndarray:
        vec = []
        for param in self.PARAM_NAMES:
            lo, hi = self.bounds.get(param, [0.0, 1.0])
            val = safe_float(params.get(param, 0.5 * (lo + hi)))
            if param == "learning_rate":
                llo, lhi = math.log(max(lo, 1e-8)), math.log(max(hi, 1e-7))
                norm = (math.log(max(val, 1e-8)) - llo) / max(lhi - llo, 1e-8)
            else:
                norm = (val - lo) / max(hi - lo, 1e-8)
            vec.append(float(np.clip(norm, 0.0, 1.0)))
        return np.array(vec, dtype=np.float64)

    def _vector_to_params(self, vec: np.ndarray) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for i, param in enumerate(self.PARAM_NAMES):
            lo, hi = self.bounds.get(param, [0.0, 1.0])
            u = float(np.clip(vec[i], 0.0, 1.0))
            if param == "learning_rate":
                llo, lhi = math.log(max(lo, 1e-8)), math.log(max(hi, 1e-7))
                out[param] = float(math.exp(llo + u * (lhi - llo)))
            else:
                out[param] = float(lo + u * (hi - lo))
        return out

    def _update_pareto_front(self, loss: float, forgetting: float, efficiency: float, params: dict, step: int) -> None:
        pt = ParetoPoint(
            loss=safe_float(loss),
            forgetting=safe_float(forgetting),
            efficiency=safe_float(efficiency),
            parameters={p: safe_float(params.get(p, 0.0)) for p in self.PARAM_NAMES if p in params},
            step=int(step),
        )
        dominated_idx = []
        for i, ex in enumerate(self._pareto_front):
            ex_dom = (
                ex.loss <= pt.loss and ex.forgetting <= pt.forgetting and ex.efficiency >= pt.efficiency
                and (ex.loss < pt.loss or ex.forgetting < pt.forgetting or ex.efficiency > pt.efficiency)
            )
            if ex_dom:
                return
            pt_dom = (
                pt.loss <= ex.loss and pt.forgetting <= ex.forgetting and pt.efficiency >= ex.efficiency
                and (pt.loss < ex.loss or pt.forgetting < ex.forgetting or pt.efficiency > ex.efficiency)
            )
            if pt_dom:
                dominated_idx.append(i)
        self._pareto_front = [p for i, p in enumerate(self._pareto_front) if i not in dominated_idx]
        self._pareto_front.append(pt)
        if len(self._pareto_front) > 24:
            self._pareto_front = sorted(self._pareto_front, key=lambda p: p.loss)[:24]

    def _gp_update(self, param_vec: np.ndarray, objective: float) -> None:
        self._gp_X.append(param_vec.copy())
        self._gp_y.append(safe_float(objective))
        if len(self._gp_X) > 64:
            self._gp_X = self._gp_X[-64:]
            self._gp_y = self._gp_y[-64:]
        if len(self._gp_X) >= 3:
            X = np.array(self._gp_X, dtype=np.float64)
            y = np.array(self._gp_y, dtype=np.float64)
            y_norm = (y - y.mean()) / (y.std() + 1e-6)
            self._gp.fit(X, y_norm)
            self._gp_fitted = True

    def _suggest_bayesian(self, current_params: dict) -> Optional[Dict[str, Any]]:
        if not self._gp_fitted or len(self._gp_y) < 3:
            return None
        cur_vec = self._param_to_vector(current_params)
        # Generate local single-parameter perturbations + global exploration candidates
        candidates = []
        param_choices = []
        tunable = ["learning_rate", "weight_decay", "sam_rho", "distill_alpha", "replay_ratio", "ewc_lambda", "gradient_clip_norm", "llrd_factor"]
        for p in tunable:
            idx = self.PARAM_NAMES.index(p)
            for delta in (-0.22, -0.10, 0.10, 0.22):
                cand = cur_vec.copy()
                cand[idx] = float(np.clip(cand[idx] + delta, 0.0, 1.0))
                if abs(cand[idx] - cur_vec[idx]) > 1e-4:
                    candidates.append(cand)
                    param_choices.append(p)
        if not candidates:
            return None
        C = np.array(candidates, dtype=np.float64)
        y = np.array(self._gp_y, dtype=np.float64)
        y_best_norm = (y.min() - y.mean()) / (y.std() + 1e-6)
        ei = self._gp.expected_improvement(C, float(y_best_norm), xi=0.01)
        best_i = int(np.argmax(ei))
        if ei[best_i] <= 1e-6:
            return None
        p_name = param_choices[best_i]
        new_val = self._vector_to_params(C[best_i])[p_name]
        return {
            "parameter": p_name,
            "new_value": new_val,
            "reason": f"GP-EI acquisition peak (EI={ei[best_i]:.4f}) predicts lower composite loss.",
            "expected_improvement": float(ei[best_i]),
            "source": "bayesian",
        }

    def _evolve_population(self, current_params: dict, loss: float, forgetting: float) -> Optional[Dict[str, Any]]:
        # Correct fitness: higher is better; penalize BOTH higher loss AND higher forgetting!
        fitness = -(safe_float(loss) * (1.0 + max(0.0, safe_float(forgetting))))
        idx = self._active_genome_idx % len(self._population)
        self._population[idx] = {
            p: safe_float(current_params.get(p, self._population[idx].get(p, 0.0)))
            for p in self.PARAM_NAMES
        }
        self._population_fitness[idx] = fitness
        self._active_genome_idx = (idx + 1) % len(self._population)

        if all(f is not None for f in self._population_fitness):
            self._breed_population()

        # Propose the highest-impact single-gene nudge toward the next unevaluated genome
        target = self._population[self._active_genome_idx]
        best_param, best_diff = "learning_rate", 0.0
        for p in ("learning_rate", "sam_rho", "replay_ratio", "weight_decay", "distill_alpha", "ewc_lambda"):
            lo, hi = self.bounds[p]
            cur = safe_float(current_params.get(p, lo))
            tgt = safe_float(target.get(p, cur))
            diff = abs(tgt - cur) / max(hi - lo, 1e-8)
            if diff > best_diff:
                best_diff, best_param = diff, p
        cur_v = safe_float(current_params.get(best_param, 0.0))
        tgt_v = safe_float(target.get(best_param, cur_v))
        blended = 0.65 * cur_v + 0.35 * tgt_v
        return {
            "parameter": best_param,
            "new_value": blended,
            "reason": f"Evolutionary gen {self._pop_gen}: probing genome #{self._active_genome_idx} (best fitness {max(f for f in self._population_fitness if f is not None):.3f}).",
            "expected_improvement": 0.0,
            "source": "evolutionary",
        }

    def _breed_population(self) -> None:
        self._pop_gen += 1
        scored = [
            (i, f if f is not None else -1e9) for i, f in enumerate(self._population_fitness)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        p1 = self._population[scored[0][0]]
        p2 = self._population[scored[1][0]]
        new_pop = [dict(p1), dict(p2)]
        new_fit: List[Optional[float]] = [scored[0][1], scored[1][1]]
        for _ in range(len(self._population) - 2):
            child = {}
            for param in self.PARAM_NAMES:
                lo, hi = self.bounds[param]
                a = float(self._rng.rand())
                val = a * p1[param] + (1.0 - a) * p2[param]
                if self._rng.rand() < 0.25:
                    val += float(self._rng.randn()) * (hi - lo) * 0.08
                child[param] = float(np.clip(val, lo, hi))
            new_pop.append(child)
            new_fit.append(None)
        self._population = new_pop
        self._population_fitness = new_fit
        self._active_genome_idx = 2

    def _estimate_confidence(self, param: str) -> float:
        hist = self._confidence_history.get(param, [])
        if not hist:
            return 0.65  # Optimistic-neutral prior so unexplored params can be tried
        # Beta(2, 1.2) smoothed empirical win rate (loss_after < loss_before)
        wins = sum(1 for before, after in hist if after < before)
        return float((wins + 2.0) / (len(hist) + 3.2))

    def _record_outcome(self, param: str, loss_before: float, loss_after: float) -> None:
        self._confidence_history.setdefault(param, []).append((safe_float(loss_before), safe_float(loss_after)))
        if len(self._confidence_history[param]) > 24:
            self._confidence_history[param] = self._confidence_history[param][-24:]

    def _generate_plan(self, ai_metrics: dict, bio_metrics: dict) -> List[Dict[str, Any]]:
        plan: List[Dict[str, Any]] = []
        state = self.trainer.get_state() if self.trainer else {}
        clip_rate = safe_float(ai_metrics.get("clip_rate", 0.0))
        grad_snr = safe_float(ai_metrics.get("gradient_snr", 2.0))
        forgetting = safe_float(ai_metrics.get("forgetting_score", 0.0))
        sam_sharp = safe_float(ai_metrics.get("sam_sharpness", 0.0))
        adapt = safe_float(ai_metrics.get("adaptation_speed", 0.0))
        loss = safe_float(ai_metrics.get("loss", 0.0))
        cur_lr = safe_float(state.get("learning_rate", 0.003))

        if clip_rate > 0.45:
            plan.append({
                "parameter": "learning_rate",
                "new_value": cur_lr * 0.78,
                "reason": f"High gradient clipping rate ({clip_rate:.0%}) — dampening LR for stability.",
                "source": "planner",
            })
        elif sam_sharp > 0.25:
            plan.append({
                "parameter": "sam_rho",
                "new_value": safe_float(state.get("sam_rho", 0.03)) + 0.015,
                "reason": f"Elevated SAM sharpness ({sam_sharp:.3f}) — widening perturbation radius toward flatter minima.",
                "source": "planner",
            })
        elif grad_snr < 0.8 and loss > 0.5:
            plan.append({
                "parameter": "learning_rate",
                "new_value": cur_lr * 0.85,
                "reason": f"Low gradient SNR ({grad_snr:.2f}) — trimming learning rate to reduce variance.",
                "source": "planner",
            })
        elif self._is_plateau() and loss > 0.4:
            if adapt >= -0.002:
                plan.append({
                    "parameter": "learning_rate",
                    "new_value": cur_lr * 1.18,
                    "reason": "Loss plateau detected — nudging LR upward to escape flat basin.",
                    "source": "planner",
                })

        if forgetting > 0.18:
            plan.append({
                "parameter": "ewc_lambda",
                "new_value": max(0.3, safe_float(state.get("ewc_lambda", 0.25)) * 1.6),
                "reason": f"Forgetting score {forgetting:.2f} — strengthening EWC Fisher consolidation.",
                "source": "planner",
            })
            plan.append({
                "parameter": "replay_ratio",
                "new_value": min(0.7, safe_float(state.get("replay_ratio", 0.25)) + 0.10),
                "reason": "Boosting experience replay share to protect earlier memories.",
                "source": "planner",
            })

        bio_state = str(bio_metrics.get("brain_state", "")) if bio_metrics else ""
        if bio_state == "consolidating" and safe_float(state.get("distill_alpha", 0.0)) < 0.35:
            plan.append({
                "parameter": "distill_alpha",
                "new_value": safe_float(state.get("distill_alpha", 0.08)) + 0.06,
                "reason": "Bio cortex entered consolidating delta state — raising EMA teacher distillation.",
                "source": "planner",
            })

        return plan[:3]

    def _record_plateau(self, loss: float) -> bool:
        if loss <= 0.0:
            return False
        self._plateau_history.append(safe_float(loss))
        if len(self._plateau_history) > 12:
            self._plateau_history = self._plateau_history[-12:]
        return self._is_plateau()

    def _is_plateau(self) -> bool:
        if len(self._plateau_history) >= 6:
            older = float(np.mean(self._plateau_history[:3]))
            newer = float(np.mean(self._plateau_history[-3:]))
            return (older - newer) < 0.015
        return False

    # -----------------------------------------------------------------------
    # Evaluation & application
    # -----------------------------------------------------------------------

    async def evaluate(self, ai_metrics: dict, bio_metrics: Optional[dict] = None) -> Optional[Modification]:
        bio_metrics = bio_metrics or {}
        step = int(ai_metrics.get("step", self.trainer.get_state().get("step", 0) if self.trainer else 0))
        self._last_eval_step = step
        self._eval_count += 1
        current_loss = safe_float(ai_metrics.get("loss", 0.0))
        forgetting = safe_float(ai_metrics.get("forgetting_score", 0.0))
        efficiency = safe_float(ai_metrics.get("parameter_efficiency", 1.0))

        # Close out previous modification's delayed confidence outcome
        if self._pending_outcome is not None:
            p_name, loss_before = self._pending_outcome
            self._record_outcome(p_name, loss_before, current_loss)
            self._pending_outcome = None

        # Check rollback first
        rb = self.observe_loss(current_loss)
        if rb is not None:
            return rb

        state_params = self.trainer.get_state() if self.trainer else {}
        composite_obj = current_loss * (1.0 + max(0.0, forgetting)) + 0.5 * safe_float(ai_metrics.get("sam_sharpness", 0.0))
        self._update_pareto_front(current_loss, forgetting, efficiency, state_params, step)
        self._gp_update(self._param_to_vector(state_params), composite_obj)
        evo_proposal = self._evolve_population(state_params, current_loss, forgetting)

        # Update curriculum tier on plateau
        if self._record_plateau(current_loss) and self._curriculum_level < 3:
            self._curriculum_level += 1

        # Continue pending multi-step plan if one exists
        if self._plan_queue:
            return self._validate_and_apply(self._plan_queue.pop(0), current_loss)

        proposal: Optional[Dict[str, Any]] = None

        if self.strategy == "llm" and _HAS_TORCH and isinstance(self.model, torch.nn.Module) and hasattr(self.model, "generate"):
            prompt = self.compile_diagnostic_summary(ai_metrics, bio_metrics)
            try:
                loop = asyncio.get_running_loop()
                proposal = await loop.run_in_executor(None, self._run_llm_eval, prompt)
            except Exception:
                proposal = None

        if proposal is None:
            plan = self._generate_plan(ai_metrics, bio_metrics)
            if self.strategy == "planner":
                if plan:
                    proposal = plan[0]
                    self._plan_queue = plan[1:3]
            elif self.strategy == "bayesian":
                proposal = self._suggest_bayesian(state_params) or (plan[0] if plan else evo_proposal)
            elif self.strategy == "evolutionary":
                proposal = evo_proposal
            else:  # hybrid (default): urgent diagnostic plan -> GP-EI -> evolutionary probe
                if plan:
                    proposal = plan[0]
                    self._plan_queue = plan[1:3]
                else:
                    gp_prop = self._suggest_bayesian(state_params)
                    proposal = gp_prop if (gp_prop and self._eval_count % 3 != 0) else evo_proposal

        if proposal is None:
            return None
        return self._validate_and_apply(proposal, current_loss)

    def _run_llm_eval(self, diagnostic_text: str) -> Optional[Dict[str, Any]]:
        if not _HAS_TORCH or self.model is None or self.tokenizer is None:
            return None
        prompt = (
            "You are an AI model analyzing your own training diagnostics. "
            'Respond with a single JSON object {"parameter": "...", "new_value": 0.0, "reason": "..."} '
            "if an adjustment will help, or NONE.\n\n" + diagnostic_text
        )
        was_training = bool(getattr(self.model, "training", False))
        self.model.eval()
        if self.hooks:
            self.hooks.enabled = False
        try:
            dev = next(self.model.parameters()).device
            enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(dev)
            with torch.no_grad():
                out = self.model.generate(
                    **enc, max_new_tokens=96, temperature=0.3, do_sample=True, top_p=0.9,
                    pad_token_id=getattr(self.tokenizer, "pad_token_id", 0),
                )
            resp = self.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            m = re.search(r'\{[^{}]*"parameter"[^{}]*\}', resp, re.DOTALL)
            if m:
                data = json.loads(m.group())
                data["source"] = "llm"
                return data
        except Exception:
            return None
        finally:
            if self.hooks:
                self.hooks.enabled = True
            if was_training:
                self.model.train()
        return None

    def _save_rollback_state(self, current_loss: float) -> None:
        state = self.trainer.get_state() if self.trainer else {}
        self._rollback_state = {
            p: safe_float(state[p]) for p in self.PARAM_NAMES if p in state and state[p] is not None
        }
        self._rollback_loss_at_change = safe_float(current_loss)
        self._rollback_loss_window = [safe_float(current_loss)]

    def _validate_and_apply(self, data: dict, current_loss: float = 0.0) -> Optional[Modification]:
        param = str(data.get("parameter", ""))
        if param not in self.bounds or self.trainer is None:
            return None
        try:
            new_val = float(data["new_value"])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(new_val):
            return None

        lo, hi = self.bounds[param]
        new_val = float(np.clip(new_val, lo, hi))
        state = self.trainer.get_state()
        old_val = safe_float(state.get(param, new_val))
        if abs(new_val - old_val) <= max(1e-7, (hi - lo) * 1e-4):
            return None

        confidence = self._estimate_confidence(param)
        if len(self._confidence_history.get(param, [])) >= 4 and confidence < self._confidence_threshold:
            return None

        self._save_rollback_state(current_loss)
        self.trainer.update_param(param, new_val)

        # Interdependence nudges (only when primary parameter moved significantly upward)
        if new_val > old_val * 1.12:
            for dep, scale in self.INTERDEPENDENCE.get(param, []):
                cur_d = safe_float(state.get(dep))
                dlo, dhi = self.bounds.get(dep, [0.0, 10.0])
                adj = float(np.clip(cur_d * scale, dlo, dhi))
                self.trainer.update_param(dep, adj)

        self._pending_outcome = (param, safe_float(current_loss))
        mod = Modification(
            parameter=param,
            old_value=old_val,
            new_value=new_val,
            reason=str(data.get("reason", "Adaptive adjustment"))[:220],
            timestamp=time.time(),
            step=int(state.get("step", 0)),
            confidence=safe_float(confidence, ndigits=3),
            expected_improvement=safe_float(data.get("expected_improvement", 0.0), ndigits=5),
            source=str(data.get("source", self.strategy)),
        )
        self.history.append(mod)
        if len(self.history) > 200:
            self.history = self.history[-200:]
        return mod

    def apply_params(self, params: Dict[str, float], reason: str = "Applied Pareto/genome configuration") -> Optional[Modification]:
        """Apply a full parameter snapshot (e.g., clicked from Pareto front) with rollback protection."""
        if not self.trainer or not params:
            return None
        state = self.trainer.get_state()
        self._save_rollback_state(safe_float(state.get("loss", 0.0)))
        first_change = None
        for p, v in params.items():
            if p in self.bounds:
                lo, hi = self.bounds[p]
                nv = float(np.clip(safe_float(v), lo, hi))
                ov = safe_float(state.get(p, nv))
                if first_change is None and abs(nv - ov) > 1e-8:
                    first_change = (p, ov, nv)
                self.trainer.update_param(p, nv)
        if first_change is None:
            return None
        p, ov, nv = first_change
        mod = Modification(
            parameter=p,
            old_value=ov,
            new_value=nv,
            reason=reason[:220],
            timestamp=time.time(),
            step=int(state.get("step", 0)),
            confidence=0.8,
            expected_improvement=0.0,
            source="pareto",
        )
        self.history.append(mod)
        return mod

    def compile_diagnostic_summary(self, ai_metrics: dict, bio_metrics: dict) -> str:
        lines = [
            f"=== Training Diagnostics (Step {ai_metrics.get('step', 0)}) ===",
            f"Loss: {safe_float(ai_metrics.get('loss')):.4f} | PPL: {safe_float(ai_metrics.get('perplexity'), 1.0):.2f} | Acc: {safe_float(ai_metrics.get('accuracy')):.2%}",
            f"Grad SNR: {safe_float(ai_metrics.get('gradient_snr')):.3f} | Clip rate: {safe_float(ai_metrics.get('clip_rate')):.1%} | SAM sharpness: {safe_float(ai_metrics.get('sam_sharpness')):.4f}",
            f"Forgetting: {safe_float(ai_metrics.get('forgetting_score')):.3f} | CKA: {safe_float(ai_metrics.get('mean_cka')):.3f} | LoRA util: {safe_float(ai_metrics.get('lora_rank_utilization')):.3f}",
            f"Bio state: {bio_metrics.get('brain_state', 'unknown')} | Hz: {safe_float(bio_metrics.get('mean_firing_rate')):.1f} | Sigma: {safe_float(bio_metrics.get('criticality_sigma'), 1.0):.3f}",
        ]
        return "\n".join(lines)

    def get_history(self) -> list:
        return [
            {
                "parameter": m.parameter,
                "old_value": safe_float(m.old_value),
                "new_value": safe_float(m.new_value),
                "reason": m.reason,
                "timestamp": safe_float(m.timestamp),
                "step": int(m.step),
                "confidence": safe_float(m.confidence, ndigits=3),
                "expected_improvement": safe_float(m.expected_improvement, ndigits=5),
                "source": m.source,
                "rolled_back": bool(m.rolled_back),
            }
            for m in self.history
        ]

    def get_optimization_state(self) -> dict:
        gp_means: List[float] = []
        gp_stds: List[float] = []
        if self._gp_fitted and self._population:
            X_pop = np.array([self._param_to_vector(p) for p in self._population], dtype=np.float64)
            means, stds = self._gp.predict(X_pop)
            gp_means = [safe_float(v, ndigits=4) for v in means]
            gp_stds = [safe_float(v, ndigits=4) for v in stds]

        return {
            "enabled": self.enabled,
            "strategy": self.strategy,
            "strategies": list(VALID_STRATEGIES),
            "eval_every": self.eval_every,
            "confidence_threshold": self._confidence_threshold,
            "rollback_threshold": self._rollback_threshold,
            "can_rollback": self._rollback_state is not None,
            "rollback_count": int(self._rollback_count),
            "eval_count": int(self._eval_count),
            "gp_fitted": self._gp_fitted,
            "gp_observations": len(self._gp_y),
            "pareto_front": [
                {
                    "loss": safe_float(p.loss, ndigits=4),
                    "forgetting": safe_float(p.forgetting, ndigits=4),
                    "efficiency": safe_float(p.efficiency, ndigits=4),
                    "step": int(p.step),
                    "parameters": {k: safe_float(v) for k, v in p.parameters.items()},
                }
                for p in self._pareto_front
            ],
            "gp_mean": gp_means,
            "gp_std": gp_stds,
            "population_fitness": [
                safe_float(f, ndigits=4) if f is not None else None for f in self._population_fitness
            ],
            "active_genome_idx": int(self._active_genome_idx),
            "population": [{k: safe_float(v) for k, v in g.items()} for g in self._population],
            "evolutionary_generation": int(self._pop_gen),
            "confidence_by_param": {p: safe_float(self._estimate_confidence(p), ndigits=3) for p in self.PARAM_NAMES},
            "bounds": {p: list(self.bounds[p]) for p in self.PARAM_NAMES},
            "interdependence": {k: [[d, s] for d, s in v] for k, v in self.INTERDEPENDENCE.items()},
            "curriculum_level": int(self._curriculum_level),
            "pending_plan_steps": len(self._plan_queue),
            "pending_plan": list(self._plan_queue),
            "history_count": len(self.history),
        }
