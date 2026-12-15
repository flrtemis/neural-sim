"""
neuro_bridge.py — Bidirectional closed-loop coupling between the biological
spiking cortex (IzhikevichNetwork) and the artificial Transformer (Trainer).

Modes:
  - coupled:   Full bidirectional closed-loop (AI -> Bio & Bio -> AI)
  - ai_to_bio: Transformer loss/entropy/gradients/activations drive Bio cortex
  - bio_to_ai: Bio neuromodulators/criticality/state gate Transformer plasticity
  - uncoupled: Both brains run independently (useful for A/B ablation)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from metrics import safe_float

VALID_MODES = ("coupled", "ai_to_bio", "bio_to_ai", "uncoupled")


class NeuroBridge:
    """Computes cross-brain neuromodulatory signals and synchrony telemetry."""

    def __init__(self, config: dict | None = None):
        cfg = (config or {}).get("bridge", {})
        mode = str(cfg.get("mode", "coupled")).lower()
        self.mode = mode if mode in VALID_MODES else "coupled"
        self.strength = float(np.clip(cfg.get("strength", 0.65), 0.0, 1.0))

        self._prev_loss: float | None = None
        self._loss_hist: List[float] = []
        self._rate_hist: List[float] = []
        self._grad_hist: List[float] = []
        self._apical_hist: List[float] = []

        self.last_state: Dict[str, Any] = {
            "mode": self.mode,
            "strength": self.strength,
            "ai_to_bio_active": self.mode in ("coupled", "ai_to_bio"),
            "bio_to_ai_active": self.mode in ("coupled", "bio_to_ai"),
            "coherence": 0.5,
            "representational_alignment": 0.5,
            "predictive_alignment": 0.5,
            "transfer_ai_to_bio": 0.0,
            "transfer_bio_to_ai": 0.0,
            "ai_to_bio_flux": 0.0,
            "bio_to_ai_flux": 0.0,
            "lr_multiplier": 1.0,
            "noise_multiplier": 1.0,
            "sam_multiplier": 1.0,
            "ewc_multiplier": 1.0,
            "lobe_drive": {},
            "modulator_drive": {"dopamine": 0.0, "acetylcholine": 0.0, "norepinephrine": 0.0, "serotonin": 0.0},
            "fiber_flux": [0.15] * 16,
        }

    def configure(self, mode: str | None = None, strength: float | None = None) -> dict:
        if mode is not None:
            m = mode.lower()
            if m not in VALID_MODES:
                raise ValueError(f"Invalid bridge mode '{mode}'. Valid: {VALID_MODES}")
            self.mode = m
        if strength is not None:
            self.strength = float(np.clip(strength, 0.0, 1.0))
        self.last_state["mode"] = self.mode
        self.last_state["strength"] = self.strength
        self.last_state["ai_to_bio_active"] = self.mode in ("coupled", "ai_to_bio")
        self.last_state["bio_to_ai_active"] = self.mode in ("coupled", "bio_to_ai")
        return dict(self.last_state)

    def reset(self) -> None:
        self._prev_loss = None
        self._loss_hist.clear()
        self._rate_hist.clear()
        self._grad_hist.clear()
        self._apical_hist.clear()

    def compute_ai_to_bio(self, ai_metrics: dict) -> tuple[Dict[str, float], Dict[str, float]]:
        """Return (modulator_drive, lobe_drive) derived from Transformer step metrics."""
        if self.mode not in ("coupled", "ai_to_bio") or self.strength <= 0.0:
            zero_mod = {"dopamine": 0.0, "acetylcholine": 0.0, "norepinephrine": 0.0, "serotonin": 0.0}
            return zero_mod, {}

        s = self.strength
        loss = safe_float(ai_metrics.get("loss", 0.0))
        delta_loss = (self._prev_loss - loss) if self._prev_loss is not None else 0.0  # positive = improved
        self._prev_loss = loss

        attn_ent = safe_float(ai_metrics.get("mean_attention_entropy", 0.5))
        grad_norm = safe_float(ai_metrics.get("raw_grad_norm", 0.5))
        clip_rate = safe_float(ai_metrics.get("clip_rate", 0.0))
        confidence = safe_float(ai_metrics.get("confidence", 0.3))
        forgetting = safe_float(ai_metrics.get("forgetting_score", 0.0))

        mod_drive = {
            "dopamine": float(np.clip(math.tanh(delta_loss * 5.0) * 0.42 * s, -0.45, 0.45)),
            "acetylcholine": float(np.clip((math.tanh((attn_ent - 0.8) * 0.8)) * 0.35 * s, -0.4, 0.4)),
            "norepinephrine": float(np.clip((math.tanh(grad_norm * 0.6) * 0.35 + clip_rate * 0.35) * s, -0.3, 0.45)),
            "serotonin": float(np.clip(((confidence - 0.5) * 0.3 - forgetting * 0.4) * s, -0.4, 0.4)),
        }

        # Map Transformer layer activation / gradient energies across cortical lobes
        layer_acts = ai_metrics.get("layer_activation_norms") or ai_metrics.get("gradient_norms") or []
        lobe_drive: Dict[str, float] = {}
        if layer_acts:
            arr = np.array([max(0.0, safe_float(v)) for v in layer_acts], dtype=np.float32)
            mx = float(arr.max()) + 1e-6
            normed = arr / mx
            nl = len(normed)
            # Early -> occipital/temporal, mid -> parietal/limbic, late -> frontal
            lobe_drive = {
                "occipital": float(normed[0] * s),
                "temporal": float(normed[min(nl - 1, max(0, nl // 3))] * s),
                "parietal": float(normed[min(nl - 1, nl // 2)] * s),
                "limbic": float(min(1.5, (abs(delta_loss) * 2.5 + normed[min(nl - 1, (2 * nl) // 3)]) * 0.7) * s),
                "frontal": float(normed[-1] * s),
                "thalamus": float(min(1.2, (0.3 + attn_ent * 0.25)) * s),
            }
        return mod_drive, lobe_drive

    def compute_bio_to_ai(self, bio_metrics: dict) -> Dict[str, float]:
        """Return safe bounded training modulation multipliers derived from Bio cortex."""
        if self.mode not in ("coupled", "bio_to_ai") or self.strength <= 0.0 or not bio_metrics:
            return {"lr_mult": 1.0, "noise_mult": 1.0, "sam_mult": 1.0, "ewc_mult": 1.0}

        s = self.strength
        da = safe_float(bio_metrics.get("dopamine", 0.5))
        ach = safe_float(bio_metrics.get("acetylcholine", 0.5))
        ne = safe_float(bio_metrics.get("norepinephrine", 0.35))
        sigma = safe_float(bio_metrics.get("criticality_sigma", 1.0), 1.0)
        state = str(bio_metrics.get("brain_state", "resting"))
        bands = bio_metrics.get("oscillation_bands") or {}
        delta_p = safe_float(bands.get("delta", 0.1))

        # Criticality gate peaks near sigma = 1.0 (edge of chaos)
        crit_gate = math.exp(-((sigma - 1.0) ** 2) / 0.35)
        lr_target = 0.65 + 0.55 * da + 0.25 * crit_gate
        noise_target = 0.6 + 1.1 * ne - 0.35 * ach
        sam_target = 0.75 + 0.7 * (1.0 - crit_gate) + 0.3 * ne
        ewc_target = 1.0 + (1.2 if state == "consolidating" else 0.0) + delta_p * 1.5

        def blend(target: float, lo: float, hi: float) -> float:
            return float(np.clip(1.0 + s * (target - 1.0), lo, hi))

        return {
            "lr_mult": blend(lr_target, 0.5, 1.6),
            "noise_mult": blend(noise_target, 0.3, 2.2),
            "sam_mult": blend(sam_target, 0.5, 1.8),
            "ewc_mult": blend(ewc_target, 0.8, 2.8),
        }

    def update_telemetry(
        self,
        ai_metrics: dict,
        bio_metrics: dict,
        mod_drive: Dict[str, float],
        lobe_drive: Dict[str, float],
        bio_gains: Dict[str, float],
    ) -> dict:
        """Compute cross-brain coherence, alignment, and lag-1 transfer correlation."""
        loss = safe_float(ai_metrics.get("loss", 0.0))
        grad = safe_float(ai_metrics.get("raw_grad_norm", 0.0))
        rate = safe_float(bio_metrics.get("mean_firing_rate", 0.0))
        apical = safe_float(bio_metrics.get("apical_error", 0.0))

        self._loss_hist.append(loss)
        self._grad_hist.append(grad)
        self._rate_hist.append(rate)
        self._apical_hist.append(apical)
        max_h = 80
        for buf in (self._loss_hist, self._grad_hist, self._rate_hist, self._apical_hist):
            if len(buf) > max_h:
                del buf[:-max_h]

        # Representational alignment: cosine similarity between 5 normalized lobe rates & 5 AI depth bins
        lobe_rates = bio_metrics.get("lobe_rates") or {}
        bio_vec = np.array([
            safe_float(lobe_rates.get(k, 0.0))
            for k in ("occipital", "temporal", "parietal", "limbic", "frontal")
        ], dtype=np.float32)
        ai_layers = ai_metrics.get("layer_activation_norms") or ai_metrics.get("gradient_norms") or []
        if len(ai_layers) >= 1:
            xs = np.linspace(0, len(ai_layers) - 1, 5)
            ai_vec = np.interp(xs, np.arange(len(ai_layers)), [max(0.0, safe_float(v)) for v in ai_layers]).astype(np.float32)
            denom = float(np.linalg.norm(bio_vec) * np.linalg.norm(ai_vec)) + 1e-8
            rep_align = float(np.clip(np.dot(bio_vec, ai_vec) / denom, 0.0, 1.0)) if denom > 1e-6 else 0.5
        else:
            rep_align = 0.5

        def lag_corr(src: List[float], dst: List[float]) -> float:
            if len(src) < 12 or len(dst) < 12:
                return 0.0
            a = np.array(src[:-1], dtype=np.float64)
            b = np.array(dst[1:], dtype=np.float64)
            if np.std(a) < 1e-8 or np.std(b) < 1e-8:
                return 0.0
            return safe_float(np.clip(np.corrcoef(a, b)[0, 1], -1.0, 1.0))

        t_a2b = lag_corr(self._grad_hist, self._rate_hist)
        t_b2a = lag_corr(self._rate_hist, self._loss_hist)
        pred_align = 0.5 + 0.5 * abs(lag_corr(self._loss_hist, self._apical_hist))

        a2b_flux = safe_float(min(1.0, sum(abs(v) for v in mod_drive.values()) * 1.4))
        b2a_flux = safe_float(min(1.0, abs(bio_gains["lr_mult"] - 1.0) * 1.8 + abs(bio_gains["ewc_mult"] - 1.0) * 0.6))

        coherence = safe_float(np.clip(
            0.40 * rep_align + 0.25 * pred_align + 0.20 * (0.5 * (abs(t_a2b) + abs(t_b2a))) + 0.15 * self.strength,
            0.0, 1.0,
        ))

        fiber_flux = []
        lobe_vals = list(lobe_drive.values()) or [0.2]
        for i in range(16):
            if i < 8:
                base = a2b_flux * 0.6 + lobe_vals[i % len(lobe_vals)] * 0.4
            else:
                base = b2a_flux * 0.65 + (bio_vec[i % len(bio_vec)] / (bio_vec.max() + 1e-4)) * 0.35
            fiber_flux.append(safe_float(np.clip(base, 0.05, 1.0), ndigits=3))

        self.last_state = {
            "mode": self.mode,
            "strength": safe_float(self.strength, ndigits=3),
            "ai_to_bio_active": self.mode in ("coupled", "ai_to_bio"),
            "bio_to_ai_active": self.mode in ("coupled", "bio_to_ai"),
            "coherence": safe_float(coherence, ndigits=3),
            "representational_alignment": safe_float(rep_align, ndigits=3),
            "predictive_alignment": safe_float(pred_align, ndigits=3),
            "transfer_ai_to_bio": safe_float(t_a2b, ndigits=3),
            "transfer_bio_to_ai": safe_float(t_b2a, ndigits=3),
            "ai_to_bio_flux": safe_float(a2b_flux, ndigits=3),
            "bio_to_ai_flux": safe_float(b2a_flux, ndigits=3),
            "lr_multiplier": safe_float(bio_gains["lr_mult"], ndigits=3),
            "noise_multiplier": safe_float(bio_gains["noise_mult"], ndigits=3),
            "sam_multiplier": safe_float(bio_gains["sam_mult"], ndigits=3),
            "ewc_multiplier": safe_float(bio_gains["ewc_mult"], ndigits=3),
            "lobe_drive": {k: safe_float(v, ndigits=3) for k, v in lobe_drive.items()},
            "modulator_drive": {k: safe_float(v, ndigits=3) for k, v in mod_drive.items()},
            "fiber_flux": fiber_flux,
        }
        return dict(self.last_state)
