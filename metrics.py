"""
metrics.py — Diagnostic dataclasses, strict JSON sanitization, and 48-metric computer.

Supports both the PyTorch HuggingFace training stack and the pure-NumPy causal
Transformer engine without requiring PyTorch at import time.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, List, Optional

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Strict finite JSON sanitization
# ---------------------------------------------------------------------------

def safe_float(value: Any, default: float = 0.0, ndigits: Optional[int] = None) -> float:
    """Convert a scalar to a finite Python float, never returning NaN or Inf."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    if ndigits is not None:
        return round(v, ndigits)
    return v


def sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf/numpy scalars so json.dumps(..., allow_nan=False) succeeds."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else 0.0
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return str(obj)


# ---------------------------------------------------------------------------
# Exact Linear CKA (Kornblith et al., 2019)
# ---------------------------------------------------------------------------

def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact centered Linear CKA between two [n_samples, d] activation matrices."""
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] < 2 or x.shape[0] != y.shape[0]:
        return 0.0
    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.mean(axis=0, keepdims=True)
    cross = xc.T @ yc
    hsic_xy = float(np.sum(cross * cross))
    xx = xc.T @ xc
    yy = yc.T @ yc
    hsic_xx = float(np.sum(xx * xx))
    hsic_yy = float(np.sum(yy * yy))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 0.0))
    if denom < 1e-12:
        return 0.0
    return safe_float(min(1.0, max(0.0, hsic_xy / denom)))


# ---------------------------------------------------------------------------
# AIMetrics — 48 core metrics + rich visual diagnostics
# ---------------------------------------------------------------------------

@dataclass
class AIMetrics:
    """All 48 AI-side diagnostic values plus structured visualization payloads."""
    step: int = 0
    loss: float = 0.0
    accuracy: float = 0.0

    # ---- Original 24 metrics ----
    connectivity: float = 0.0
    loss_curve: float = 0.0
    error_delta: float = 0.0
    mutual_info: float = 0.0
    gradient_norms: list = field(default_factory=list)
    latent_x: list = field(default_factory=list)
    latent_y: list = field(default_factory=list)
    latent_labels: list = field(default_factory=list)
    activation_survival: list = field(default_factory=list)
    attention_entropy: list = field(default_factory=list)
    mean_attention_entropy: float = 0.0
    weight_norms: list = field(default_factory=list)
    loss_sharpness: float = 0.0
    ln_means: list = field(default_factory=list)
    ln_vars: list = field(default_factory=list)
    confidence: float = 0.0
    prediction_entropy: float = 0.0
    momentum_velocity: float = 0.0
    effective_lr: float = 0.0
    weight_sparsity: list = field(default_factory=list)
    mean_sparsity: float = 0.0
    residual_ratios: list = field(default_factory=list)
    embedding_drift: float = 0.0
    context_mass: list = field(default_factory=list)
    effective_context_ratio: float = 0.0
    raw_grad_norm: float = 0.0
    clip_triggered: bool = False
    clip_rate: float = 0.0
    forgetting_score: float = 0.0
    effective_rank: float = 0.0
    effective_rank_normalized: float = 0.0
    gradient_snr: float = 0.0
    cka_values: list = field(default_factory=list)
    mean_cka: float = 0.0
    expert_load: list = field(default_factory=list)
    expert_entropy: float = 0.0

    # ---- Extended 24 metrics (25..48) ----
    perplexity: float = 1.0
    prediction_calibration: float = 0.0
    attention_head_entropy: float = 0.0
    dead_head_fraction: float = 0.0
    gradient_direction_coherence: float = 0.0
    weight_update_velocity_mean: float = 0.0
    fisher_weighted_loss: float = 0.0
    activation_kurtosis_mean: float = 3.0
    spectral_radius: float = 0.0
    hessian_trace_estimate: float = 0.0
    layer_saturation_mean: float = 0.0
    feature_redundancy_mean: float = 0.0
    token_perplexity_variance: float = 0.0
    curriculum_difficulty: float = 1.0
    adaptation_speed: float = 0.0
    knowledge_retention: float = 1.0
    parameter_efficiency: float = 0.0
    generalization_gap_estimate: float = 0.0
    sam_sharpness: float = 0.0
    meta_gradient_alignment: float = 0.0
    replay_benefit: float = 0.0
    distillation_agreement: float = 1.0
    lora_rank_utilization: float = 0.0
    cross_layer_information_flow: float = 0.0

    # ---- Rich v2 observability payloads ----
    layer_activation_norms: list = field(default_factory=list)
    cka_matrix: list = field(default_factory=list)
    activation_histograms: list = field(default_factory=list)
    head_importance: list = field(default_factory=list)
    rank_ratios: list = field(default_factory=list)
    fisher_diagonal_mean: list = field(default_factory=list)
    synaptic_tag_mean: list = field(default_factory=list)
    gradient_flow_direction: list = field(default_factory=list)
    distill_loss: float = 0.0
    replay_loss: float = 0.0
    ewc_loss: float = 0.0
    pcgrad_conflicts: int = 0
    step_time_ms: float = 0.0
    tokens_per_sec: float = 0.0


# ---------------------------------------------------------------------------
# BioMetrics — original 24 + extended 7 + v2 electrophysiology payloads
# ---------------------------------------------------------------------------

@dataclass
class BioMetrics:
    """All biological spiking-cortex diagnostic values."""
    step: int = 0

    # --- Original 24 ---
    synaptic_weight: float = 0.0
    mastery: float = 0.0
    delta: float = 0.0
    dopamine: float = 0.5
    sparsity: float = 1.0
    dendritic_signal: list = field(default_factory=list)
    place_x: list = field(default_factory=list)
    place_y: list = field(default_factory=list)
    place_labels: list = field(default_factory=list)
    active_fraction: float = 0.0
    attention_focus: float = 0.3
    homeostatic_norms: list = field(default_factory=list)
    attractor_variance: float = 0.0
    mean_firing_rate: float = 0.0
    certainty: float = 0.1
    habit_strength: float = 0.0
    plasticity: float = 1.0
    synapse_density: float = 0.0
    bypass_ratios: list = field(default_factory=list)
    cortical_stability: float = 1.0
    wm_profile: list = field(default_factory=list)
    pain_triggered: float = 0.0
    pain_rate: float = 0.0
    memory_retention: float = 1.0
    population_diversity: float = 0.0
    noise_benefit: float = 0.5
    column_differentiation: float = 0.0
    specialisation: list = field(default_factory=list)
    specialisation_entropy: float = 0.0

    # Visualization helpers
    neuron_activities: list = field(default_factory=list)
    spike_pairs: list = field(default_factory=list)

    # --- Extended bio fields ---
    oscillation_bands: dict = field(default_factory=lambda: {
        "delta": 0.0, "theta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0
    })
    brain_state: str = "resting"
    thalamic_input: float = 0.0
    neuromodulator_levels: dict = field(default_factory=lambda: {
        "dopamine": 0.5, "acetylcholine": 0.5, "norepinephrine": 0.35, "serotonin": 0.55
    })
    column_sync: list = field(default_factory=list)
    apical_error: float = 0.0
    consolidation_score: float = 0.0
    brain_positions: list = field(default_factory=list)
    spike_arcs: list = field(default_factory=list)

    # --- v2 electrophysiology & intervention telemetry ---
    serotonin: float = 0.55
    acetylcholine: float = 0.5
    norepinephrine: float = 0.35
    lzc_complexity: float = 0.5
    criticality_sigma: float = 1.0
    theta_gamma_pac: float = 0.0
    ei_ratio: float = 1.0
    spike_count: int = 0
    spike_raster_ids: list = field(default_factory=list)
    eeg_channels: list = field(default_factory=list)
    psd_freqs: list = field(default_factory=list)
    psd_power: list = field(default_factory=list)
    laminar_rates: dict = field(default_factory=lambda: {
        "L1": 0.0, "L23": 0.0, "L4": 0.0, "L5": 0.0, "L6": 0.0, "THAL": 0.0, "CEREB": 0.0
    })
    lobe_rates: dict = field(default_factory=lambda: {
        "frontal": 0.0, "parietal": 0.0, "temporal": 0.0, "occipital": 0.0,
        "limbic": 0.0, "thalamus": 0.0, "cerebellum": 0.0
    })
    lesioned_lobes: list = field(default_factory=list)
    active_stimuli: list = field(default_factory=list)
    synaptogenesis_count: int = 0
    pruned_count: int = 0
    preset_name: str = "awake"
    sleep_remaining: int = 0
    sim_time_ms: float = 0.0
    step_time_ms: float = 0.0
    receptor_gains: dict = field(default_factory=lambda: {
        "ampa": 1.0, "nmda": 1.0, "gaba": 1.0
    })


def ai_to_dict(m: AIMetrics) -> dict:
    """Serialize AIMetrics to a strictly finite JSON-safe dict."""
    return sanitize_json(asdict(m))


def bio_to_dict(m: BioMetrics) -> dict:
    """Serialize BioMetrics to a strictly finite JSON-safe dict."""
    return sanitize_json(asdict(m))


# ---------------------------------------------------------------------------
# MetricComputer (PyTorch / HookSnapshot path)
# ---------------------------------------------------------------------------

class MetricComputer:
    """Computes all 48 AI-side metrics from PyTorch hook snapshots and optimizer state."""

    def __init__(self, model=None, config: Optional[dict] = None):
        self.model = model
        self.config = config or {}
        self._loss_history: List[float] = []
        self._grad_norm_history: List[float] = []
        self._clip_history: List[float] = []
        self._initial_embedding = None
        self._pruning_threshold = self.config.get("training", {}).get("pruning_threshold", 0.05)
        self._prev_grad_vec: Optional[np.ndarray] = None
        self._prev_weight_norms: Optional[List[float]] = None
        self._adaptation_loss_history: List[float] = []

    def set_initial_embedding(self, emb_tensor):
        if _HAS_TORCH and isinstance(emb_tensor, torch.Tensor):
            self._initial_embedding = emb_tensor.detach().float().cpu()
        elif isinstance(emb_tensor, np.ndarray):
            self._initial_embedding = emb_tensor.astype(np.float32).copy()

    def compute(
        self,
        hook_snapshot,
        optimizer,
        scheduler,
        loss_value: float,
        step: int,
        raw_grad_norm: float,
        clip_triggered: bool,
        logits=None,
        forgetting_score: float = 0.0,
        perplexity: float = 1.0,
        dead_neurons_per_layer: Optional[List[float]] = None,
        sam_sharpness: float = 0.0,
        distill_loss: float = 0.0,
        meta_loss: float = 0.0,
        replay_loss: float = 0.0,
        token_importance_mean: float = 0.0,
        ewc_loss: float = 0.0,
        pcgrad_conflicts: int = 0,
    ) -> AIMetrics:
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required for MetricComputer.compute().")

        loss_value = safe_float(loss_value)
        raw_grad_norm = safe_float(raw_grad_norm)
        m = AIMetrics(step=step, loss=loss_value)

        self._loss_history.append(loss_value)
        if len(self._loss_history) > 100:
            self._loss_history = self._loss_history[-100:]
        self._grad_norm_history.append(raw_grad_norm)
        if len(self._grad_norm_history) > 100:
            self._grad_norm_history = self._grad_norm_history[-100:]
        self._clip_history.append(1.0 if clip_triggered else 0.0)
        if len(self._clip_history) > 100:
            self._clip_history = self._clip_history[-100:]

        snap = hook_snapshot
        m.weight_norms = [safe_float(v) for v in snap.layer_weight_norms]
        m.connectivity = safe_float(np.mean(m.weight_norms)) if m.weight_norms else 0.0
        m.loss_curve = loss_value
        m.error_delta = (self._loss_history[-1] - self._loss_history[-2]) if len(self._loss_history) >= 2 else 0.0
        m.layer_activation_norms = [safe_float(v) for v in snap.layer_activation_norms]
        pos_acts = [v for v in m.layer_activation_norms if v > 0]
        m.mutual_info = safe_float(np.mean(pos_acts)) if pos_acts else 0.0
        m.gradient_norms = [safe_float(v) for v in snap.layer_gradient_norms]

        # Latent space PCA
        if snap.hidden_vectors and len(snap.hidden_vectors) >= 2:
            try:
                mat = np.array(snap.hidden_vectors, dtype=np.float32)
                mat = mat - mat.mean(axis=0, keepdims=True)
                u, s, _ = np.linalg.svd(mat, full_matrices=False)
                coords = u[:, :2] * s[:2]
                m.latent_x = [safe_float(v) for v in coords[:, 0]]
                m.latent_y = [safe_float(v) for v in coords[:, 1]] if coords.shape[1] > 1 else [0.0] * len(m.latent_x)
                m.latent_labels = list(range(len(m.latent_x)))
            except Exception:
                pass

        m.activation_survival = [safe_float(v) for v in snap.activation_survival]
        all_ent = [safe_float(e) for layer_ent in snap.attention_entropies for e in layer_ent]
        m.attention_entropy = all_ent
        m.mean_attention_entropy = safe_float(np.mean(all_ent)) if all_ent else 0.0
        m.loss_sharpness = safe_float(np.var(self._loss_history[-20:])) if len(self._loss_history) >= 5 else 0.0
        m.ln_means = [safe_float(s[0]) for s in snap.layernorm_stats]
        m.ln_vars = [safe_float(s[1]) for s in snap.layernorm_stats]

        if logits is not None:
            try:
                with torch.no_grad():
                    probs = torch.softmax(logits[:, -1, :].float(), dim=-1)
                    ent = -(probs * torch.log(probs.clamp(min=1e-10))).sum(dim=-1).mean().item()
                    max_ent = math.log(max(2, logits.shape[-1]))
                    m.prediction_entropy = safe_float(ent)
                    m.confidence = safe_float(max(0.0, 1.0 - ent / max_ent))
                    max_prob = probs.max(dim=-1)[0].mean().item()
                    acc_proxy = max(0.0, 1.0 - loss_value / max_ent)
                    m.prediction_calibration = safe_float(max(0.0, 1.0 - abs(max_prob - acc_proxy)))
            except Exception:
                pass

        try:
            velocities = []
            for group in optimizer.param_groups:
                for p in group["params"]:
                    st = optimizer.state.get(p)
                    if st and "exp_avg" in st:
                        velocities.append(st["exp_avg"].detach().float().norm().item())
            m.momentum_velocity = safe_float(np.mean(velocities)) if velocities else 0.0
        except Exception:
            m.momentum_velocity = 0.0

        try:
            m.effective_lr = safe_float(scheduler.get_last_lr()[0] if scheduler else optimizer.param_groups[0]["lr"])
        except Exception:
            m.effective_lr = safe_float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else 0.0

        sparsities = []
        lora_mats = []
        if self.model is not None:
            for name, param in self.model.named_parameters():
                if param.requires_grad and ("lora" in name.lower() or param.dim() >= 2):
                    if "lora" in name.lower():
                        sparsities.append(safe_float((param.detach().abs() < self._pruning_threshold).float().mean().item()))
                        if param.dim() == 2:
                            lora_mats.append(param.detach().float().cpu())
        m.weight_sparsity = sparsities
        m.mean_sparsity = safe_float(np.mean(sparsities)) if sparsities else 0.0
        m.residual_ratios = [safe_float(v) for v in snap.residual_ratios]

        if self._initial_embedding is not None and self.model is not None:
            try:
                for name, param in self.model.named_parameters():
                    if ("embed_tokens" in name or "wte" in name) and "weight" in name:
                        curr = param.detach().float().cpu().flatten()
                        init = self._initial_embedding.flatten()
                        if curr.shape == init.shape:
                            cos = torch.dot(curr, init) / (curr.norm() * init.norm() + 1e-10)
                            m.embedding_drift = safe_float(1.0 - cos.item())
                        break
            except Exception:
                pass

        m.context_mass = [safe_float(v) for v in snap.attention_position_mass]
        if m.context_mass:
            half = len(m.context_mass) // 2
            m.effective_context_ratio = safe_float(sum(m.context_mass[half:]))

        m.raw_grad_norm = raw_grad_norm
        m.clip_triggered = bool(clip_triggered)
        m.clip_rate = safe_float(np.mean(self._clip_history[-50:])) if self._clip_history else 0.0
        m.forgetting_score = safe_float(forgetting_score)

        if lora_mats:
            try:
                w = max(lora_mats, key=lambda t: t.numel())
                s = torch.linalg.svdvals(w[:256, :256])
                s_norm = s / (s.sum() + 1e-10)
                ent = -(s_norm * torch.log(s_norm + 1e-10)).sum().item()
                m.effective_rank = safe_float(math.exp(ent))
                m.effective_rank_normalized = safe_float(m.effective_rank / max(1, min(w[:256, :256].shape)))
                m.spectral_radius = safe_float(s[0].item())
                utils = []
                for lw in lora_mats[:16]:
                    sv = torch.linalg.svdvals(lw[:128, :128])
                    utils.append(float((sv > sv.max() * 0.01).float().mean().item()))
                m.lora_rank_utilization = safe_float(np.mean(utils)) if utils else 0.0
            except Exception:
                pass

        if len(self._grad_norm_history) >= 5:
            win = self._grad_norm_history[-20:]
            m.gradient_snr = safe_float(np.mean(win) / (np.std(win) + 1e-10))

        # Layer-wise CKA (exact when hidden_matrices present, otherwise norm ratio fallback)
        hidden_mats = getattr(snap, "hidden_matrices", None)
        if hidden_mats and len(hidden_mats) >= 2:
            nl = len(hidden_mats)
            mat = [[1.0 if i == j else 0.0 for j in range(nl)] for i in range(nl)]
            for i in range(nl):
                for j in range(i + 1, nl):
                    c = linear_cka(hidden_mats[i], hidden_mats[j])
                    mat[i][j] = c
                    mat[j][i] = c
            m.cka_matrix = mat
            m.cka_values = [mat[i][i + 1] for i in range(nl - 1)]
        else:
            norms = m.layer_activation_norms
            m.cka_values = [
                safe_float(min(norms[i], norms[i + 1]) / (max(norms[i], norms[i + 1]) + 1e-10))
                for i in range(len(norms) - 1)
                if norms[i] > 0 and norms[i + 1] > 0
            ]
        m.mean_cka = safe_float(np.mean(m.cka_values)) if m.cka_values else 0.0

        if all_ent:
            total = sum(abs(e) for e in all_ent) + 1e-10
            loads = [abs(e) / total for e in all_ent]
            m.expert_load = loads
            m.expert_entropy = safe_float(-sum(p * math.log(p + 1e-10) for p in loads))
            m.attention_head_entropy = m.expert_entropy
            m.dead_head_fraction = safe_float(sum(1 for e in all_ent if abs(e) < 1e-4) / len(all_ent))

        m.perplexity = safe_float(perplexity if perplexity > 0 else math.exp(min(loss_value, 20.0)))

        gvec = np.array(m.gradient_norms, dtype=np.float32)
        if self._prev_grad_vec is not None and gvec.size == self._prev_grad_vec.size and gvec.size > 0:
            denom = float(np.linalg.norm(gvec) * np.linalg.norm(self._prev_grad_vec)) + 1e-10
            m.gradient_direction_coherence = safe_float(np.clip(np.dot(gvec, self._prev_grad_vec) / denom, -1.0, 1.0))
        self._prev_grad_vec = gvec.copy()

        if self._prev_weight_norms is not None and len(m.weight_norms) == len(self._prev_weight_norms) and m.weight_norms:
            m.weight_update_velocity_mean = safe_float(
                np.mean([abs(c - p) for c, p in zip(m.weight_norms, self._prev_weight_norms)])
            )
        self._prev_weight_norms = list(m.weight_norms)

        fisher_vals = [safe_float(v) for v in getattr(snap, "fisher_diagonal_mean", [])]
        m.fisher_diagonal_mean = fisher_vals
        m.fisher_weighted_loss = safe_float(loss_value * (1.0 + (float(np.mean(fisher_vals)) if fisher_vals else 0.0)))

        hists = getattr(snap, "activation_histograms", [])
        m.activation_histograms = sanitize_json(hists)
        if hists:
            kurts = []
            for hist in hists:
                if hist and len(hist) >= 4:
                    arr = np.array(hist, dtype=np.float64)
                    arr = arr / (arr.sum() + 1e-10)
                    idx = np.arange(len(arr), dtype=np.float64)
                    mu = np.sum(idx * arr)
                    var = np.sum(((idx - mu) ** 2) * arr)
                    if var > 1e-8:
                        kurts.append(float(np.sum(((idx - mu) ** 4) * arr) / (var ** 2)))
            m.activation_kurtosis_mean = safe_float(np.mean(kurts), 3.0) if kurts else 3.0

        m.layer_saturation_mean = safe_float(np.mean(snap.saturation_fractions)) if getattr(snap, "saturation_fractions", None) else 0.0
        m.feature_redundancy_mean = safe_float(np.mean(snap.feature_correlation_mean)) if getattr(snap, "feature_correlation_mean", None) else 0.0
        m.curriculum_difficulty = safe_float(loss_value / (float(np.mean(self._loss_history[-10:])) + 1e-10), 1.0) if len(self._loss_history) >= 5 else 1.0

        self._adaptation_loss_history.append(loss_value)
        if len(self._adaptation_loss_history) > 20:
            self._adaptation_loss_history = self._adaptation_loss_history[-20:]
        if len(self._adaptation_loss_history) >= 5:
            xs = np.arange(len(self._adaptation_loss_history), dtype=np.float64)
            ys = np.array(self._adaptation_loss_history, dtype=np.float64)
            m.adaptation_speed = safe_float(-np.polyfit(xs, ys, 1)[0])

        m.knowledge_retention = safe_float(max(0.0, 1.0 - m.forgetting_score))
        if self.model is not None:
            n_tr = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            m.parameter_efficiency = safe_float(max(1.0, m.effective_rank) / (n_tr / 1e6 + 1e-6))
        m.generalization_gap_estimate = safe_float(min(1.0, m.loss_sharpness * 2.0 + m.sam_sharpness))
        m.sam_sharpness = safe_float(sam_sharpness)
        m.meta_gradient_alignment = safe_float(m.gradient_direction_coherence if meta_loss > 0 else 0.0)
        m.replay_benefit = safe_float(max(0.0, 1.0 - replay_loss / (loss_value + 1e-10)) if replay_loss > 0 and loss_value > 0 else 0.0)
        m.distillation_agreement = safe_float(1.0 / (1.0 + max(0.0, distill_loss)))
        m.cross_layer_information_flow = m.mean_cka
        m.head_importance = sanitize_json(getattr(snap, "head_importance", []))
        m.rank_ratios = [safe_float(v) for v in getattr(snap, "rank_ratios", [])]
        m.synaptic_tag_mean = [safe_float(v) for v in getattr(snap, "synaptic_tag_mean", [])]
        m.gradient_flow_direction = [safe_float(v) for v in getattr(snap, "gradient_flow_direction", [])]
        m.distill_loss = safe_float(distill_loss)
        m.replay_loss = safe_float(replay_loss)
        m.ewc_loss = safe_float(ewc_loss)
        m.pcgrad_conflicts = int(pcgrad_conflicts)
        return m

    def to_dict(self, m: AIMetrics) -> dict:
        return ai_to_dict(m)

    def bio_to_dict(self, m: BioMetrics) -> dict:
        return bio_to_dict(m)
