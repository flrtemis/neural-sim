"""
micro_transformer.py — Pure-NumPy Causal Transformer LM with exact analytical
backpropagation, LoRA adapters, and full research-grade training stack.

Architecture (modern Llama/Qwen-style decoder):
  - Lossless 256-byte UTF-8 tokenizer (zero external vocab files, zero OOV)
  - RMSNorm (pre-norm)
  - Rotary Position Embeddings (RoPE)
  - Causal Multi-Head Self-Attention with live per-head ablation mask
  - Low-Rank Adaptation (LoRA A/B) on Q, K, V, O projections
  - SwiGLU MLP (silu(x W_gate) * (x W_up) @ W_down)
  - Untied LM head

Training & continual learning algorithms:
  - AdamW with Layer-Wise Learning Rate Decay (LLRD)
  - SGDR (cosine annealing with warm restarts) + linear warmup
  - SAM (Sharpness-Aware Minimization) — true two-step weight perturbation
  - Prioritized Experience Replay ring buffer (512 chunks)
  - PCGrad (Gradient Surgery) between task/SAM and replay gradients
  - EWC (Elastic Weight Consolidation) with diagonal Fisher information
  - EMA Teacher online knowledge distillation (with flowing KL gradients!)
  - Token-level importance weighting & Gaussian gradient noise injection

Mechanistic interpretability & observability:
  - Full [L][H][S][S] causal attention matrices + live per-head ablation
  - Logit Lens (intermediate layer residual-stream decoding)
  - Filter-normalized 2D Loss Landscape slice (Li et al., 2018)
  - Per-token top-k probability & entropy microscope during generation
  - Exact Linear CKA matrix across all transformer layers
  - All 48+ AIMetrics (SVD effective rank, spectral radius, activation
    histograms, Fisher diagonal, empirical Hessian trace, ECE calibration, etc.)
  - Compressed .npz checkpoint export & import
"""

from __future__ import annotations

import asyncio
import base64
import io
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from metrics import AIMetrics, ai_to_dict, linear_cka, safe_float
from persistence import MAX_CHECKPOINT_B64_BYTES, validate_npz_bytes


# ---------------------------------------------------------------------------
# Byte-level UTF-8 Tokenizer (vocab = 256)
# ---------------------------------------------------------------------------

class ByteTokenizer:
    """Lossless UTF-8 byte-level tokenizer requiring zero external downloads."""

    vocab_size: int = 256
    pad_token_id: int = 0
    eos_token_id: int = 0

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, ids: List[int]) -> str:
        raw = bytes(int(i) & 0xFF for i in ids)
        return raw.decode("utf-8", errors="replace")

    @staticmethod
    def token_label(tid: int) -> str:
        b = int(tid) & 0xFF
        if b == 32:
            return "␣"
        if b == 10:
            return "↵"
        if b == 9:
            return "⇥"
        if b == 13:
            return "␍"
        if 33 <= b <= 126:
            return chr(b)
        return f"\\x{b:02x}"

    def __call__(self, text: str, truncation: bool = True, max_length: int = 128, **_kwargs) -> dict:
        ids = self.encode(text)
        if truncation and len(ids) > max_length:
            ids = ids[:max_length]
        return {"input_ids": ids}


# ---------------------------------------------------------------------------
# Model configuration presets
# ---------------------------------------------------------------------------

@dataclass
class TransformerConfig:
    name: str = "micro"
    vocab_size: int = 256
    n_layers: int = 4
    d_model: int = 96
    n_heads: int = 4
    d_ff: int = 256
    lora_rank: int = 8
    lora_alpha: float = 16.0
    max_seq_len: int = 256
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0
    dtype: str = "float32"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def lora_scale(self) -> float:
        return self.lora_alpha / max(1, self.lora_rank)


MODEL_PRESETS: Dict[str, TransformerConfig] = {
    "nano": TransformerConfig(
        name="nano", n_layers=2, d_model=64, n_heads=4, d_ff=160, lora_rank=4, lora_alpha=8.0
    ),
    "micro": TransformerConfig(
        name="micro", n_layers=4, d_model=96, n_heads=4, d_ff=256, lora_rank=8, lora_alpha=16.0
    ),
    "mini": TransformerConfig(
        name="mini", n_layers=6, d_model=128, n_heads=8, d_ff=320, lora_rank=8, lora_alpha=16.0
    ),
}


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -60.0, 0.0))
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _rmsnorm_fwd(x: np.ndarray, gamma: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    u = x * inv_rms
    return u * gamma, inv_rms, u


def _rmsnorm_bwd(
    dy: np.ndarray, gamma: np.ndarray, inv_rms: np.ndarray, u: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    dgamma = np.sum(dy * u, axis=tuple(range(dy.ndim - 1)))
    du = dy * gamma
    dx = inv_rms * (du - u * np.mean(du * u, axis=-1, keepdims=True))
    return dx, dgamma


def _build_rope_cache(max_seq: int, head_dim: int, theta: float, dtype) -> Tuple[np.ndarray, np.ndarray]:
    half = head_dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) / max(1, half)))
    pos = np.arange(max_seq, dtype=np.float64)[:, None]
    angles = pos * freqs[None, :]
    return np.cos(angles).astype(dtype), np.sin(angles).astype(dtype)


def _rope_fwd(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x: [B, H, T, Dh], cos/sin: [T, Dh/2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def _rope_bwd(dy: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = dy.shape[-1] // 2
    dy1, dy2 = dy[..., :half], dy[..., half:]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return np.concatenate([dy1 * c + dy2 * s, -dy1 * s + dy2 * c], axis=-1)


# ---------------------------------------------------------------------------
# MicroTransformerLM — pure-NumPy causal Transformer with LoRA
# ---------------------------------------------------------------------------

class MicroTransformerLM:
    """Modern decoder-only Transformer with RoPE, RMSNorm, SwiGLU, and LoRA."""

    def __init__(self, cfg: TransformerConfig, seed: int = 1337, lora_only: bool = False):
        self.cfg = cfg
        self.dtype = np.float64 if cfg.dtype == "float64" else np.float32
        self.lora_only = bool(lora_only)
        self.seed = seed
        self.params: Dict[str, np.ndarray] = {}
        self.grads: Dict[str, np.ndarray] = {}
        self.ablation_mask = np.ones((cfg.n_layers, cfg.n_heads), dtype=self.dtype)
        self._cache: Optional[dict] = None
        self.last_diag: Dict[str, Any] = {}
        self.training = True

        self._rope_cos, self._rope_sin = _build_rope_cache(
            cfg.max_seq_len, cfg.head_dim, cfg.rope_theta, self.dtype
        )
        self._init_weights(seed)

    def _init_weights(self, seed: int) -> None:
        rng = np.random.RandomState(seed)
        c = self.cfg
        dt = self.dtype
        std = 0.02
        resid_std = std / math.sqrt(2.0 * c.n_layers)

        self.params.clear()
        self.params["embed_tokens.weight"] = (rng.randn(c.vocab_size, c.d_model) * 0.05).astype(dt)
        std = 0.04
        resid_std = std / math.sqrt(2.0 * c.n_layers)

        for i in range(c.n_layers):
            p = f"layers.{i}"
            self.params[f"{p}.norm1.weight"] = np.ones(c.d_model, dtype=dt)
            self.params[f"{p}.norm2.weight"] = np.ones(c.d_model, dtype=dt)
            for proj, pstd in (("q_proj", std), ("k_proj", std), ("v_proj", std), ("o_proj", resid_std)):
                self.params[f"{p}.attn.{proj}.weight"] = (rng.randn(c.d_model, c.d_model) * pstd).astype(dt)
                # Standard LoRA init: Kaiming-like A, small non-zero or zero B
                self.params[f"{p}.attn.{proj}.lora_A"] = (
                    rng.randn(c.d_model, c.lora_rank) * (1.0 / math.sqrt(c.d_model))
                ).astype(dt)
                self.params[f"{p}.attn.{proj}.lora_B"] = np.zeros((c.lora_rank, c.d_model), dtype=dt)
            self.params[f"{p}.mlp.w_gate"] = (rng.randn(c.d_model, c.d_ff) * std).astype(dt)
            self.params[f"{p}.mlp.w_up"] = (rng.randn(c.d_model, c.d_ff) * std).astype(dt)
            self.params[f"{p}.mlp.w_down"] = (rng.randn(c.d_ff, c.d_model) * resid_std).astype(dt)

        self.params["norm_f.weight"] = np.ones(c.d_model, dtype=dt)
        self.params["lm_head.weight"] = (rng.randn(c.d_model, c.vocab_size) * 0.02).astype(dt)
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}

    def is_trainable(self, name: str) -> bool:
        if not self.lora_only:
            return True
        return "lora_" in name

    def param_count(self) -> Tuple[int, int]:
        total = sum(p.size for p in self.params.values())
        trainable = sum(p.size for k, p in self.params.items() if self.is_trainable(k))
        return int(total), int(trainable)

    def zero_grad(self) -> None:
        for g in self.grads.values():
            g.fill(0.0)

    def _linear_lora_fwd(self, x: np.ndarray, prefix: str, params: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        # x: [B, T, D]
        W = params[f"{prefix}.weight"]
        A = params[f"{prefix}.lora_A"]
        B = params[f"{prefix}.lora_B"]
        h = x @ A
        y = x @ W + (self.cfg.lora_scale * (h @ B))
        return y, h

    def _linear_lora_bwd(
        self, dy: np.ndarray, x: np.ndarray, h: np.ndarray, prefix: str
    ) -> np.ndarray:
        # Flatten batch & seq for BLAS matmuls
        x2 = x.reshape(-1, x.shape[-1])
        dy2 = dy.reshape(-1, dy.shape[-1])
        h2 = h.reshape(-1, h.shape[-1])
        scale = self.cfg.lora_scale
        W = self.params[f"{prefix}.weight"]
        A = self.params[f"{prefix}.lora_A"]
        B = self.params[f"{prefix}.lora_B"]

        if self.is_trainable(f"{prefix}.weight"):
            self.grads[f"{prefix}.weight"] += x2.T @ dy2
        if self.is_trainable(f"{prefix}.lora_B"):
            self.grads[f"{prefix}.lora_B"] += scale * (h2.T @ dy2)
        dh2 = scale * (dy2 @ B.T)
        if self.is_trainable(f"{prefix}.lora_A"):
            self.grads[f"{prefix}.lora_A"] += x2.T @ dh2
        dx2 = dy2 @ W.T + dh2 @ A.T
        return dx2.reshape(x.shape)

    def forward(
        self,
        input_ids: np.ndarray,
        return_cache: bool = False,
        collect_diag: bool = False,
        params_override: Optional[Dict[str, np.ndarray]] = None,
        dropout_p: float = 0.0,
        dropout_rng: Optional[np.random.RandomState] = None,
    ) -> np.ndarray:
        """Run forward pass. input_ids: [B, T] int array -> logits: [B, T, V]."""
        params = params_override if params_override is not None else self.params
        c = self.cfg
        B, T = input_ids.shape
        if T > c.max_seq_len:
            input_ids = input_ids[:, -c.max_seq_len:]
            T = c.max_seq_len

        use_drop = bool(dropout_p > 0.0 and dropout_p < 1.0 and dropout_rng is not None)
        drop_scale = self.dtype(1.0 / (1.0 - dropout_p)) if use_drop else self.dtype(1.0)

        cos = self._rope_cos[:T]
        sin = self._rope_sin[:T]
        causal_mask = np.triu(np.full((T, T), -1e9, dtype=self.dtype), k=1)[None, None, :, :]
        inv_sqrt_dh = 1.0 / math.sqrt(c.head_dim)

        x = params["embed_tokens.weight"][input_ids].copy()
        layer_caches = []
        hidden_states = []
        attn_weights_all = []
        act_norms, survivals, resid_ratios, saturations, ln_stats = [], [], [], [], []
        hists, feat_corrs, head_ents = [], [], []

        for i in range(c.n_layers):
            p = f"layers.{i}"
            x_in = x

            # Pre-norm 1
            xn1, ir1, u1 = _rmsnorm_fwd(x, params[f"{p}.norm1.weight"], c.rms_eps)
            if collect_diag:
                w1 = params[f"{p}.norm1.weight"]
                ln_stats.append((float(w1.mean()), float(w1.var())))

            # Q, K, V with LoRA
            q, hq = self._linear_lora_fwd(xn1, f"{p}.attn.q_proj", params)
            k, hk = self._linear_lora_fwd(xn1, f"{p}.attn.k_proj", params)
            v, hv = self._linear_lora_fwd(xn1, f"{p}.attn.v_proj", params)

            qh = q.reshape(B, T, c.n_heads, c.head_dim).transpose(0, 2, 1, 3)
            kh = k.reshape(B, T, c.n_heads, c.head_dim).transpose(0, 2, 1, 3)
            vh = v.reshape(B, T, c.n_heads, c.head_dim).transpose(0, 2, 1, 3)

            qr = _rope_fwd(qh, cos, sin)
            kr = _rope_fwd(kh, cos, sin)

            scores = np.matmul(qr, kr.transpose(0, 1, 3, 2)) * inv_sqrt_dh + causal_mask
            probs = _softmax(scores, axis=-1)
            attn_out = np.matmul(probs, vh)  # [B, H, T, Dh]

            hmask = self.ablation_mask[i][None, :, None, None]
            attn_masked = attn_out * hmask
            attn_cat = attn_masked.transpose(0, 2, 1, 3).reshape(B, T, c.d_model)
            o_out, ho = self._linear_lora_fwd(attn_cat, f"{p}.attn.o_proj", params)

            mask_o = None
            if use_drop:
                mask_o = (dropout_rng.rand(*o_out.shape) >= dropout_p).astype(self.dtype) * drop_scale
                o_out = o_out * mask_o

            x_mid = x_in + o_out

            # Pre-norm 2 + SwiGLU MLP
            xn2, ir2, u2 = _rmsnorm_fwd(x_mid, params[f"{p}.norm2.weight"], c.rms_eps)
            g = xn2 @ params[f"{p}.mlp.w_gate"]
            u = xn2 @ params[f"{p}.mlp.w_up"]
            sig = _sigmoid(g)
            silu_g = g * sig
            mlp_h = silu_g * u
            mlp_out = mlp_h @ params[f"{p}.mlp.w_down"]

            mask_m = None
            if use_drop:
                mask_m = (dropout_rng.rand(*mlp_out.shape) >= dropout_p).astype(self.dtype) * drop_scale
                mlp_out = mlp_out * mask_m

            x = x_mid + mlp_out

            if return_cache:
                layer_caches.append((
                    xn1, ir1, u1, hq, hk, hv, qr, kr, vh, probs, attn_cat, ho,
                    xn2, ir2, u2, g, u, sig, silu_g, mlp_h, mask_o, mask_m,
                ))

            if collect_diag:
                attn_weights_all.append(probs[0].astype(np.float32).copy())
                hidden_states.append(x[0].astype(np.float32).copy())
                anorm = float(np.linalg.norm(x) / math.sqrt(max(1, B * T)))
                act_norms.append(anorm)
                survivals.append(float((np.abs(mlp_h) > 0.02).mean()))
                r_norm = float(np.linalg.norm(x_in))
                t_norm = float(np.linalg.norm(x - x_in))
                resid_ratios.append(r_norm / (r_norm + t_norm + 1e-10))
                xmax = float(np.abs(x).max()) + 1e-10
                saturations.append(float((np.abs(x) > 0.85 * xmax).mean()))
                hv_vals, _ = np.histogram(x.ravel(), bins=16, range=(-4.0, 4.0))
                hists.append((hv_vals / (hv_vals.sum() + 1e-10)).astype(float).tolist())
                # Mean pairwise channel correlation (sample up to 32 channels)
                ch = x[0, :, :min(32, c.d_model)]
                if ch.shape[0] > 2 and ch.shape[1] > 1:
                    cc = ch - ch.mean(axis=0, keepdims=True)
                    cn = np.linalg.norm(cc, axis=0, keepdims=True)
                    valid = (cn.ravel() > 1e-6)
                    if valid.sum() > 1:
                        ccv = cc[:, valid] / cn[:, valid]
                        corr = ccv.T @ ccv
                        tri = corr[np.triu_indices_from(corr, k=1)]
                        feat_corrs.append(float(np.abs(tri).mean()))
                    else:
                        feat_corrs.append(0.0)
                else:
                    feat_corrs.append(0.0)
                # Attention entropy per head
                p_cl = np.clip(probs, 1e-10, 1.0)
                ent = -(p_cl * np.log(p_cl)).sum(axis=-1).mean(axis=(0, 2))  # [H]
                head_ents.append([float(e) for e in ent])

        xf, irf, uf = _rmsnorm_fwd(x, params["norm_f.weight"], c.rms_eps)
        logits = xf @ params["lm_head.weight"]

        if return_cache:
            self._cache = {
                "input_ids": input_ids,
                "cos": cos,
                "sin": sin,
                "layer_caches": layer_caches,
                "xf": xf,
                "irf": irf,
                "uf": uf,
            }

        if collect_diag:
            self.last_diag = {
                "hidden_states": hidden_states,
                "attn_weights": attn_weights_all,
                "layer_activation_norms": act_norms,
                "activation_survival": survivals,
                "residual_ratios": resid_ratios,
                "saturation_fractions": saturations,
                "layernorm_stats": ln_stats,
                "activation_histograms": hists,
                "feature_correlation_mean": feat_corrs,
                "attention_entropies": head_ents,
            }
        return logits

    def backward(self, dlogits: np.ndarray, collect_head_imp: bool = False) -> Tuple[List[float], List[float], List[List[float]]]:
        """Exact analytical backward pass populating self.grads."""
        assert self._cache is not None, "Call forward(..., return_cache=True) before backward()."
        c = self.cfg
        cache = self._cache
        input_ids = cache["input_ids"]
        cos, sin = cache["cos"], cache["sin"]
        B, T = input_ids.shape
        inv_sqrt_dh = 1.0 / math.sqrt(c.head_dim)

        xf = cache["xf"]
        # Untied LM head: logits = xf @ lm_head.weight
        dl2 = dlogits.reshape(-1, c.vocab_size)
        xf2 = xf.reshape(-1, c.d_model)
        if self.is_trainable("lm_head.weight"):
            self.grads["lm_head.weight"] += xf2.T @ dl2
        dxf = (dl2 @ self.params["lm_head.weight"].T).reshape(B, T, c.d_model)

        dx, dgf = _rmsnorm_bwd(dxf, self.params["norm_f.weight"], cache["irf"], cache["uf"])
        if self.is_trainable("norm_f.weight"):
            self.grads["norm_f.weight"] += dgf

        layer_grad_norms = [0.0] * c.n_layers
        flow_dirs = [0.5] * c.n_layers
        head_imp = [[0.0] * c.n_heads for _ in range(c.n_layers)]

        for i in range(c.n_layers - 1, -1, -1):
            p = f"layers.{i}"
            (
                xn1, ir1, u1, hq, hk, hv, qr, kr, vh, probs, attn_cat, ho,
                xn2, ir2, u2, g, u, sig, silu_g, mlp_h, mask_o, mask_m,
            ) = cache["layer_caches"][i]

            g_out_norm = float(np.linalg.norm(dx))
            layer_grad_norms[i] = g_out_norm

            # MLP backward (inverted dropout mask applied to residual branch only)
            dy_mlp = (dx * mask_m) if mask_m is not None else dx
            dy2 = dy_mlp.reshape(-1, c.d_model)
            mh2 = mlp_h.reshape(-1, c.d_ff)
            xn2_2 = xn2.reshape(-1, c.d_model)
            if self.is_trainable(f"{p}.mlp.w_down"):
                self.grads[f"{p}.mlp.w_down"] += mh2.T @ dy2
            dmh = (dy2 @ self.params[f"{p}.mlp.w_down"].T).reshape(B, T, c.d_ff)
            du = dmh * silu_g
            dsilu = dmh * u
            dg = dsilu * (sig * (1.0 + g * (1.0 - sig)))
            if self.is_trainable(f"{p}.mlp.w_gate"):
                self.grads[f"{p}.mlp.w_gate"] += xn2_2.T @ dg.reshape(-1, c.d_ff)
            if self.is_trainable(f"{p}.mlp.w_up"):
                self.grads[f"{p}.mlp.w_up"] += xn2_2.T @ du.reshape(-1, c.d_ff)
            dxn2 = (
                dg.reshape(-1, c.d_ff) @ self.params[f"{p}.mlp.w_gate"].T
                + du.reshape(-1, c.d_ff) @ self.params[f"{p}.mlp.w_up"].T
            ).reshape(B, T, c.d_model)

            dx_n2, dg2 = _rmsnorm_bwd(dxn2, self.params[f"{p}.norm2.weight"], ir2, u2)
            if self.is_trainable(f"{p}.norm2.weight"):
                self.grads[f"{p}.norm2.weight"] += dg2

            dx_mid = dx + dx_n2

            # Attention output projection (inverted dropout mask on residual branch)
            do_attn = (dx_mid * mask_o) if mask_o is not None else dx_mid
            d_attn_cat = self._linear_lora_bwd(do_attn, attn_cat, ho, f"{p}.attn.o_proj")
            d_attn_masked = d_attn_cat.reshape(B, T, c.n_heads, c.head_dim).transpose(0, 2, 1, 3)
            hmask = self.ablation_mask[i][None, :, None, None]
            d_attn_out = d_attn_masked * hmask

            if collect_head_imp:
                # Michel et al. head importance: mean |A_out * dA_out|
                hi_vals = np.abs(d_attn_out * np.matmul(probs, vh)).mean(axis=(0, 2, 3))
                head_imp[i] = [float(v) for v in hi_vals]

            # Attention backward
            dvh = np.matmul(probs.transpose(0, 1, 3, 2), d_attn_out)
            dprobs = np.matmul(d_attn_out, vh.transpose(0, 1, 3, 2))
            dscores = probs * (dprobs - np.sum(dprobs * probs, axis=-1, keepdims=True))
            dqr = np.matmul(dscores, kr) * inv_sqrt_dh
            dkr = np.matmul(dscores.transpose(0, 1, 3, 2), qr) * inv_sqrt_dh

            dqh = _rope_bwd(dqr, cos, sin)
            dkh = _rope_bwd(dkr, cos, sin)

            dq = dqh.transpose(0, 2, 1, 3).reshape(B, T, c.d_model)
            dk = dkh.transpose(0, 2, 1, 3).reshape(B, T, c.d_model)
            dv = dvh.transpose(0, 2, 1, 3).reshape(B, T, c.d_model)

            dxn1 = (
                self._linear_lora_bwd(dq, xn1, hq, f"{p}.attn.q_proj")
                + self._linear_lora_bwd(dk, xn1, hk, f"{p}.attn.k_proj")
                + self._linear_lora_bwd(dv, xn1, hv, f"{p}.attn.v_proj")
            )
            dx_n1, dg1 = _rmsnorm_bwd(dxn1, self.params[f"{p}.norm1.weight"], ir1, u1)
            if self.is_trainable(f"{p}.norm1.weight"):
                self.grads[f"{p}.norm1.weight"] += dg1

            dx = dx_mid + dx_n1
            g_in_norm = float(np.linalg.norm(dx))
            flow_dirs[i] = g_out_norm / (g_out_norm + g_in_norm + 1e-10)

        # Embedding lookup backward
        if self.is_trainable("embed_tokens.weight"):
            np.add.at(self.grads["embed_tokens.weight"], input_ids, dx)

        return layer_grad_norms, flow_dirs, head_imp

    def loss_and_grad(
        self,
        input_ids: np.ndarray,
        targets: np.ndarray,
        token_weights: Optional[np.ndarray] = None,
        teacher_logits: Optional[np.ndarray] = None,
        distill_alpha: float = 0.0,
        collect_diag: bool = False,
        collect_head_imp: bool = False,
        dropout_p: float = 0.0,
        dropout_rng: Optional[np.random.RandomState] = None,
    ) -> Tuple[float, float, np.ndarray, float, float, Tuple]:
        """Compute cross-entropy (+ optional EMA KL distillation) and run backward."""
        self.zero_grad()
        logits = self.forward(
            input_ids,
            return_cache=True,
            collect_diag=collect_diag,
            dropout_p=dropout_p,
            dropout_rng=dropout_rng,
        )
        B, T, V = logits.shape
        probs = _softmax(logits, axis=-1)
        b_idx = np.arange(B)[:, None]
        t_idx = np.arange(T)[None, :]
        p_true = np.clip(probs[b_idx, t_idx, targets], 1e-12, 1.0)
        per_tok_loss = -np.log(p_true)

        if token_weights is None:
            w = np.ones((B, T), dtype=self.dtype)
        else:
            w = token_weights.astype(self.dtype)
            w = w / (np.mean(w) + 1e-10)

        ce_loss = float(np.mean(w * per_tok_loss))
        acc = float((np.argmax(logits, axis=-1) == targets).mean())
        ppl_var = float(np.var(np.exp(np.clip(per_tok_loss, 0.0, 10.0))))

        dlogits = probs.copy()
        dlogits[b_idx, t_idx, targets] -= 1.0
        dlogits *= (w[:, :, None] / (B * T))

        kl_val = 0.0
        if teacher_logits is not None and distill_alpha > 0.0:
            t_kd = 2.0
            ps = _softmax(logits / t_kd, axis=-1)
            pt = _softmax(teacher_logits / t_kd, axis=-1)
            kl = np.sum(pt * (np.log(np.clip(pt, 1e-12, 1.0)) - np.log(np.clip(ps, 1e-12, 1.0))))
            kl_val = float((kl / (B * T)) * (t_kd * t_kd))
            dlogits += (distill_alpha * t_kd / (B * T)) * (ps - pt)

        bwd_info = self.backward(dlogits, collect_head_imp=collect_head_imp)
        return ce_loss, kl_val, logits, acc, ppl_var, bwd_info

    # -----------------------------------------------------------------------
    # Generation & Mechanistic Interpretability
    # -----------------------------------------------------------------------

    def generate(
        self,
        tokenizer: ByteTokenizer,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.75,
        top_k: int = 24,
        top_p: float = 0.92,
        repetition_penalty: float = 1.06,
        seed: Optional[int] = None,
    ) -> dict:
        """Autoregressive sampling returning text plus per-token top-k microscope."""
        rng = np.random.RandomState(seed if seed is not None else int(time.time() * 1000) & 0x7FFFFFFF)
        ids = tokenizer.encode(prompt) or [ord(" ")]
        prompt_len = len(ids)
        max_tokens = int(np.clip(max_tokens, 1, 240))
        temperature = float(np.clip(temperature, 0.01, 2.5))
        top_k = int(np.clip(top_k, 1, self.cfg.vocab_size))
        top_p = float(np.clip(top_p, 0.1, 1.0))

        steps_meta = []
        for _ in range(max_tokens):
            ctx = ids[-self.cfg.max_seq_len:]
            arr = np.array([ctx], dtype=np.int64)
            logits = self.forward(arr, return_cache=False, collect_diag=False)[0, -1].astype(np.float64)

            # Mild repetition penalty on recent window
            if repetition_penalty > 1.0:
                for prev_id in set(ids[-32:]):
                    if logits[prev_id] > 0:
                        logits[prev_id] /= repetition_penalty
                    else:
                        logits[prev_id] *= repetition_penalty

            scaled = logits / temperature
            probs = _softmax(scaled, axis=-1)
            ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))

            # Top-k + top-p filtering
            order = np.argsort(probs)[::-1]
            k_ids = order[:top_k]
            k_probs = probs[k_ids]
            cdf = np.cumsum(k_probs)
            cutoff = int(np.searchsorted(cdf, top_p)) + 1
            k_ids = k_ids[:max(1, cutoff)]
            k_probs = k_probs[:max(1, cutoff)]
            k_probs = k_probs / (k_probs.sum() + 1e-12)

            if temperature <= 0.02:
                chosen = int(k_ids[0])
            else:
                chosen = int(rng.choice(k_ids, p=k_probs))

            top8 = order[:8]
            steps_meta.append({
                "token_id": chosen,
                "label": tokenizer.token_label(chosen),
                "prob": safe_float(probs[chosen], ndigits=4),
                "entropy": safe_float(ent, ndigits=3),
                "top_k": [
                    {"token_id": int(t), "label": tokenizer.token_label(int(t)), "prob": safe_float(probs[t], ndigits=4)}
                    for t in top8
                ],
            })
            ids.append(chosen)

        return {
            "prompt": prompt,
            "text": tokenizer.decode(ids[prompt_len:]),
            "full_text": tokenizer.decode(ids),
            "tokens": steps_meta,
            "n_generated": len(steps_meta),
        }

    def inspect(self, tokenizer: ByteTokenizer, text: str, max_tokens: int = 40, top_k: int = 3) -> dict:
        """Return causal attention matrices [L][H][S][S], Logit Lens [L][S], and loss."""
        ids = tokenizer.encode(text)
        if len(ids) < 2:
            ids = tokenizer.encode("The cortex computes.")
        ids = ids[:min(max_tokens, self.cfg.max_seq_len)]
        arr = np.array([ids], dtype=np.int64)
        logits = self.forward(arr, return_cache=False, collect_diag=True)[0]  # [S, V]
        diag = self.last_diag
        labels = [tokenizer.token_label(i) for i in ids]

        # Sequence cross-entropy loss
        probs_all = _softmax(logits[:-1].astype(np.float64), axis=-1)
        tgt = np.array(ids[1:], dtype=np.int64)
        tok_losses = -np.log(np.clip(probs_all[np.arange(len(tgt)), tgt], 1e-12, 1.0))
        mean_loss = float(tok_losses.mean())

        # Logit lens: project each layer's hidden state through final RMSNorm + LM head
        w_head = self.params["lm_head.weight"]
        nf_w = self.params["norm_f.weight"]
        logit_lens = []
        for li, hs in enumerate(diag["hidden_states"]):
            xn, _, _ = _rmsnorm_fwd(hs.astype(self.dtype), nf_w, self.cfg.rms_eps)
            l_logits = (xn @ w_head).astype(np.float64)
            l_probs = _softmax(l_logits, axis=-1)
            row = []
            for s in range(len(ids)):
                p_row = l_probs[s]
                top_idx = np.argsort(p_row)[::-1][:top_k]
                ent = float(-np.sum(p_row * np.log(np.clip(p_row, 1e-12, 1.0))))
                row.append({
                    "top": tokenizer.token_label(int(top_idx[0])),
                    "prob": safe_float(p_row[top_idx[0]], ndigits=3),
                    "entropy": safe_float(ent, ndigits=2),
                    "candidates": [
                        {"label": tokenizer.token_label(int(k)), "prob": safe_float(p_row[k], ndigits=3)}
                        for k in top_idx
                    ],
                })
            logit_lens.append(row)

        attn_rounded = [
            np.round(a, 4).tolist() for a in diag["attn_weights"]
        ]
        # Exact Linear CKA across layers
        nl = self.cfg.n_layers
        cka_mat = [[1.0 if i == j else 0.0 for j in range(nl)] for i in range(nl)]
        for i in range(nl):
            for j in range(i + 1, nl):
                v = linear_cka(diag["hidden_states"][i], diag["hidden_states"][j])
                cka_mat[i][j] = cka_mat[j][i] = safe_float(v, ndigits=4)

        return {
            "text": tokenizer.decode(ids),
            "tokens": labels,
            "n_layers": nl,
            "n_heads": self.cfg.n_heads,
            "loss": safe_float(mean_loss, ndigits=4),
            "perplexity": safe_float(math.exp(min(mean_loss, 20.0)), ndigits=3),
            "token_losses": [0.0] + [safe_float(v, ndigits=3) for v in tok_losses],
            "attention": attn_rounded,
            "logit_lens": logit_lens,
            "cka_matrix": cka_mat,
            "layer_norms": [safe_float(v, ndigits=3) for v in diag["layer_activation_norms"]],
            "ablation_mask": [[int(v > 0.5) for v in row] for row in self.ablation_mask],
        }

    def compute_loss_landscape(
        self,
        input_ids: np.ndarray,
        targets: np.ndarray,
        grid_size: int = 11,
        radius: float = 0.28,
        seed: int = 42,
    ) -> dict:
        """Compute filter-normalized 2D loss surface L(theta + a*d1 + b*d2)."""
        grid_size = int(np.clip(grid_size, 5, 19))
        if grid_size % 2 == 0:
            grid_size += 1
        rng = np.random.RandomState(seed)
        keys = [k for k in self.params if self.is_trainable(k)]
        if not keys:
            keys = list(self.params.keys())

        d1, d2 = {}, {}
        for k in keys:
            w = self.params[k]
            r1 = rng.randn(*w.shape).astype(self.dtype)
            r2 = rng.randn(*w.shape).astype(self.dtype)
            if w.ndim == 2:
                # Filter-wise normalization along output columns (Li et al., 2018)
                wn = np.linalg.norm(w, axis=0, keepdims=True) + 1e-6
                r1 = r1 / (np.linalg.norm(r1, axis=0, keepdims=True) + 1e-6) * wn
                r2 = r2 / (np.linalg.norm(r2, axis=0, keepdims=True) + 1e-6) * wn
            else:
                wn = float(np.linalg.norm(w)) + 1e-6
                r1 = r1 / (float(np.linalg.norm(r1)) + 1e-6) * wn
                r2 = r2 / (float(np.linalg.norm(r2)) + 1e-6) * wn
            d1[k], d2[k] = r1, r2

        coords = np.linspace(-radius, radius, grid_size)
        z = np.zeros((grid_size, grid_size), dtype=np.float32)
        B, T = targets.shape
        b_idx = np.arange(B)[:, None]
        t_idx = np.arange(T)[None, :]
        orig = {k: self.params[k].copy() for k in keys}

        try:
            for ix, a in enumerate(coords):
                for iy, b in enumerate(coords):
                    for k in keys:
                        self.params[k] = orig[k] + a * d1[k] + b * d2[k]
                    logits = self.forward(input_ids, return_cache=False, collect_diag=False)
                    probs = _softmax(logits.astype(np.float64), axis=-1)
                    pt = np.clip(probs[b_idx, t_idx, targets], 1e-12, 1.0)
                    z[ix, iy] = float(-np.log(pt).mean())
        finally:
            for k in keys:
                self.params[k] = orig[k]

        center = grid_size // 2
        return {
            "grid_size": grid_size,
            "radius": safe_float(radius),
            "coords": [safe_float(v, ndigits=4) for v in coords],
            "z": [[safe_float(v, ndigits=4) for v in row] for row in z],
            "center_loss": safe_float(z[center, center], ndigits=4),
            "min_loss": safe_float(z.min(), ndigits=4),
            "max_loss": safe_float(z.max(), ndigits=4),
            "preset": self.cfg.name,
        }

    def export_checkpoint_b64(self) -> dict:
        buf = io.BytesIO()
        np.savez_compressed(buf, **{k: v.astype(np.float32) for k, v in self.params.items()})
        return {
            "preset": self.cfg.name,
            "lora_only": self.lora_only,
            "n_layers": self.cfg.n_layers,
            "d_model": self.cfg.d_model,
            "n_heads": self.cfg.n_heads,
            "d_ff": self.cfg.d_ff,
            "lora_rank": self.cfg.lora_rank,
            "weights_npz_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "bytes": buf.tell(),
        }

    def load_checkpoint_b64(self, payload: dict) -> None:
        b64 = payload.get("weights_npz_b64")
        if not isinstance(b64, str) or not b64:
            raise ValueError("Missing weights_npz_b64.")
        if len(b64) > MAX_CHECKPOINT_B64_BYTES:
            raise ValueError(f"Checkpoint payload exceeds {MAX_CHECKPOINT_B64_BYTES // (1024 * 1024)} MiB limit.")
        raw = base64.b64decode(b64, validate=True)
        validate_npz_bytes(raw)
        with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
            missing = [k for k in self.params if k not in npz.files]
            if missing:
                raise ValueError(f"Checkpoint missing tensors: {missing[:5]}")
            for k in self.params:
                arr = npz[k]
                if arr.shape != self.params[k].shape:
                    raise ValueError(f"Shape mismatch for {k}: expected {self.params[k].shape}, got {arr.shape}")
            for k in self.params:
                self.params[k] = npz[k].astype(self.dtype).copy()
        self.zero_grad()


# ---------------------------------------------------------------------------
# Prioritized Replay Buffer (NumPy)
# ---------------------------------------------------------------------------

class NumpyReplayBuffer:
    def __init__(self, capacity: int = 512):
        self.capacity = capacity
        self._buf: deque[Tuple[np.ndarray, float]] = deque(maxlen=capacity)

    def push(self, chunk: np.ndarray, loss_est: float = 1.0) -> None:
        self._buf.append((chunk.copy(), float(loss_est)))

    def sample_prioritized(self, k: int, rng: np.random.RandomState) -> List[np.ndarray]:
        if not self._buf:
            return []
        items = list(self._buf)
        k = min(k, len(items))
        weights = np.array([max(0.05, it[1]) ** 1.3 for it in items], dtype=np.float64)
        weights /= weights.sum()
        idx = rng.choice(len(items), size=k, replace=False, p=weights)
        return [items[int(i)][0] for i in idx]

    def __len__(self) -> int:
        return len(self._buf)


# ---------------------------------------------------------------------------
# NumpyTrainer — Full drop-in training engine with 48 real AI metrics
# ---------------------------------------------------------------------------

@dataclass
class TrainState:
    step: int = 0
    total_loss: float = 0.0
    running: bool = False
    paused: bool = False


class NumpyTrainer:
    """Real pure-NumPy Transformer trainer implementing the full Neural-Sim interface."""

    backend_name: str = "numpy-transformer"

    def __init__(self, config: Optional[dict] = None, preset: Optional[str] = None):
        self.config = config or {}
        rt_cfg = self.config.get("runtime", {})
        self.train_cfg = dict(self.config.get("training", {}))
        self.tokenizer = ByteTokenizer()

        preset_key = (preset or rt_cfg.get("default_preset", "micro")).lower()
        if preset_key not in MODEL_PRESETS:
            preset_key = "micro"
        self.preset_name = preset_key
        self._lora_only = bool(self.train_cfg.get("lora_only", False))
        self._seed = 1337
        self._rng = np.random.RandomState(2026)

        self.state = TrainState()
        self._inference_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self.on_metrics: Optional[Callable] = None
        self.bio_gains_provider: Optional[Callable[[], Dict[str, float]]] = None

        self._init_hyperparams()
        self._build_model(self.preset_name)

    def _init_hyperparams(self) -> None:
        tc = self.train_cfg
        self._base_lr = float(tc.get("learning_rate", 0.003))
        self._effective_lr = self._base_lr
        self._weight_decay = float(tc.get("weight_decay", 0.01))
        betas = tc.get("optimizer_betas", [0.9, 0.99])
        self._beta1 = float(betas[0])
        self._beta2 = float(betas[1])
        self._grad_clip_norm = float(tc.get("gradient_clip_norm", 1.0))
        self._warmup_steps = int(tc.get("warmup_steps", 15))
        self._dropout = float(tc.get("dropout", 0.0))
        self.temperature = 0.75
        self._ewc_lambda = float(tc.get("ewc_lambda", 0.25))
        self._sam_rho = float(tc.get("sam_rho", 0.04))
        self._distill_alpha = float(tc.get("distill_alpha", 0.08))
        self._replay_ratio = float(tc.get("replay_ratio", 0.25))
        self._llrd_factor = float(tc.get("llrd_factor", 0.92))
        self._grad_noise_sigma = float(tc.get("grad_noise_sigma", 0.002))
        self._meta_lr = float(tc.get("meta_lr", 0.0005))
        self._max_seq_len = int(tc.get("max_seq_length", 64))
        self._batch_size = int(tc.get("batch_size", 2))
        self._step_delay_s = float(tc.get("step_delay_ms", 45)) / 1000.0
        self._pruning_threshold = float(tc.get("pruning_threshold", 0.05))
        self._sgdr_t0 = 60
        self._sgdr_tmult = 2
        self._ema_decay = 0.992

    def _build_model(self, preset_key: str) -> None:
        self.preset_name = preset_key
        cfg = MODEL_PRESETS[preset_key]
        self.model = MicroTransformerLM(cfg, seed=self._seed, lora_only=self._lora_only)
        self._init_embedding = self.model.params["embed_tokens.weight"].copy()
        self._ema_params = {k: v.copy() for k, v in self.model.params.items()}
        self._opt_m = {k: np.zeros_like(v) for k, v in self.model.params.items()}
        self._opt_v = {k: np.zeros_like(v) for k, v in self.model.params.items()}
        self._opt_t = 0
        self._fisher: Dict[str, np.ndarray] = {}
        self._ewc_star: Dict[str, np.ndarray] = {}
        self._replay_buf = NumpyReplayBuffer(capacity=512)
        self._loss_history: List[float] = []
        self._grad_norm_history: List[float] = []
        self._clip_history: List[float] = []
        self._prev_grad_vec: Optional[np.ndarray] = None
        self._prev_weight_norms: Optional[List[float]] = None
        self._prev_loss_by_text: Optional[Tuple[np.ndarray, float]] = None
        self._forgetting_score = 0.0
        self._perplexity = float(cfg.vocab_size)
        self._sam_sharpness = 0.0
        self._distill_loss = 0.0
        self._replay_loss = 0.0
        self._ewc_loss = 0.0
        self._meta_loss = 0.0
        self._pcgrad_conflicts = 0
        self._token_imp_mean = 1.0
        self._last_chunk: Optional[np.ndarray] = None
        self._val_chunks: List[np.ndarray] = []
        self._val_loss: Optional[float] = None
        self._cached_svd: Dict[str, Any] = {
            "eff_rank": float(cfg.lora_rank),
            "eff_rank_norm": 1.0,
            "spectral_radius": 0.5,
            "lora_util": 1.0,
            "rank_ratios": [1.0] * cfg.n_layers,
        }
        self._cached_cka_mat = [[1.0 if i == j else 0.5 for j in range(cfg.n_layers)] for i in range(cfg.n_layers)]
        self.state = TrainState()

    def reset(self, preset: Optional[str] = None) -> dict:
        key = (preset or self.preset_name).lower()
        if key not in MODEL_PRESETS:
            raise ValueError(f"Unknown preset '{key}'. Valid: {list(MODEL_PRESETS.keys())}")
        self.stop()
        self._build_model(key)
        return self.get_state()

    def set_lora_only(self, lora_only: bool) -> dict:
        self._lora_only = bool(lora_only)
        self.model.lora_only = self._lora_only
        return self.get_state()

    def set_ablation(self, layer: int, head: int, ablated: bool) -> list:
        c = self.model.cfg
        if not (0 <= layer < c.n_layers and 0 <= head < c.n_heads):
            raise ValueError(f"Invalid head ({layer}, {head}) for {c.n_layers}L×{c.n_heads}H model.")
        self.model.ablation_mask[layer, head] = 0.0 if ablated else 1.0
        return [[int(v > 0.5) for v in row] for row in self.model.ablation_mask]

    def clear_ablations(self) -> list:
        self.model.ablation_mask.fill(1.0)
        return [[int(v > 0.5) for v in row] for row in self.model.ablation_mask]

    def _chunk_text(self, text: str) -> List[np.ndarray]:
        ids = self.tokenizer.encode(text)
        if len(ids) < 6:
            return []
        seq = min(self._max_seq_len + 1, max(8, len(ids)))
        stride = max(8, (seq - 1) // 2)
        arr = np.array(ids, dtype=np.int64)
        chunks = []
        for start in range(0, len(arr) - 5, stride):
            ch = arr[start:start + seq]
            if len(ch) >= 6:
                chunks.append(ch)
            if start + seq >= len(arr):
                break
        return chunks

    def _make_batch(self, chunks: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        min_len = min(len(c) for c in chunks)
        min_len = max(6, min(min_len, self._max_seq_len + 1))
        mat = np.stack([c[:min_len] for c in chunks], axis=0)
        return mat[:, :-1], mat[:, 1:]

    def snapshot_ewc(self, text: Optional[str] = None, n_samples: int = 4) -> dict:
        """Compute diagonal Fisher information & store anchor weights for EWC."""
        chunks: List[np.ndarray] = []
        if text:
            chunks = self._chunk_text(text)
        if not chunks and len(self._replay_buf) > 0:
            chunks = self._replay_buf.sample_prioritized(n_samples, self._rng)
        if not chunks and self._last_chunk is not None:
            chunks = [self._last_chunk]
        if not chunks:
            return {"status": "no_data", "fisher_params": 0}

        self._fisher = {k: np.zeros_like(v) for k, v in self.model.params.items() if self.model.is_trainable(k)}
        self._ewc_star = {k: v.copy() for k, v in self.model.params.items() if self.model.is_trainable(k)}
        used = chunks[:min(n_samples, len(chunks))]
        baseline_losses = []
        for ch in used:
            x, y = ch[None, :-1], ch[None, 1:]
            loss, *_ = self.model.loss_and_grad(x, y)
            baseline_losses.append(loss)
            for k in self._fisher:
                self._fisher[k] += (self.model.grads[k] ** 2) / len(used)
        self.model.zero_grad()
        self._prev_loss_by_text = (used[0].copy(), float(np.mean(baseline_losses)))
        self._forgetting_score = 0.0
        return {
            "status": "ok",
            "fisher_params": sum(f.size for f in self._fisher.values()),
            "baseline_loss": safe_float(float(np.mean(baseline_losses)), ndigits=4),
        }

    def _scheduled_lr(self, step: int) -> float:
        if step < self._warmup_steps:
            return self._base_lr * ((step + 1) / max(1, self._warmup_steps))
        # SGDR cosine annealing with warm restarts
        t_cur = step - self._warmup_steps
        t_i = self._sgdr_t0
        while t_cur >= t_i:
            t_cur -= t_i
            t_i *= self._sgdr_tmult
        eta_min = self._base_lr * 0.05
        return eta_min + 0.5 * (self._base_lr - eta_min) * (1.0 + math.cos(math.pi * t_cur / max(1, t_i)))

    def _layer_lr_scale(self, name: str) -> float:
        parts = name.split(".")
        if len(parts) >= 2 and parts[0] == "layers" and parts[1].isdigit():
            idx = int(parts[1])
            depth_from_top = (self.model.cfg.n_layers - 1) - idx
            return self._llrd_factor ** depth_from_top
        return 1.0

    # -----------------------------------------------------------------------
    # Single training step (SAM + PCGrad + Replay + EWC + EMA KD + Bio gate)
    # -----------------------------------------------------------------------

    def train_step_chunks(self, batch_chunks: List[np.ndarray]) -> dict:
        t0 = time.perf_counter()
        self.state.step += 1
        step = self.state.step
        self._last_chunk = batch_chunks[0]
        x, y = self._make_batch(batch_chunks)
        n_tokens = int(y.size)

        gains = {"lr_mult": 1.0, "noise_mult": 1.0, "sam_mult": 1.0, "ewc_mult": 1.0}
        if self.bio_gains_provider is not None:
            try:
                gains.update(self.bio_gains_provider() or {})
            except Exception:
                pass

        eff_sam_rho = float(np.clip(self._sam_rho * gains["sam_mult"], 0.0, 0.35))
        eff_ewc_lambda = float(np.clip(self._ewc_lambda * gains["ewc_mult"], 0.0, 20.0))
        eff_noise = float(np.clip(self._grad_noise_sigma * gains["noise_mult"], 0.0, 0.1))

        # Optional EMA teacher forward for online distillation
        teacher_logits = None
        if self._distill_alpha > 0.0 and step > 2:
            teacher_logits = self.model.forward(
                x, return_cache=False, collect_diag=False, params_override=self._ema_params
            )

        # ---- 1. Forward + backward at current weights ----
        # Share a single deterministic dropout mask across the base & SAM passes
        # so SAM measures true weight-space sharpness rather than mask noise.
        drop_p = float(self._dropout) if self._dropout > 0.0 else 0.0
        drop_seed = int(self._rng.randint(0, 2**31 - 1)) if drop_p > 0.0 else 0
        ce_loss, kl_loss, logits, acc, ppl_var, (g_norms, flow_dirs, head_imp) = self.model.loss_and_grad(
            x, y,
            teacher_logits=teacher_logits,
            distill_alpha=self._distill_alpha,
            collect_diag=True,
            collect_head_imp=True,
            dropout_p=drop_p,
            dropout_rng=np.random.RandomState(drop_seed) if drop_p > 0.0 else None,
        )
        diag = self.model.last_diag
        self._distill_loss = kl_loss
        trainable_keys = [k for k in self.model.params if self.model.is_trainable(k)]
        g_task = {k: self.model.grads[k].copy() for k in trainable_keys}

        # ---- 2. SAM two-step perturbation (preserving perturbed gradients!) ----
        if eff_sam_rho > 0.0:
            gn2 = sum(float(np.sum(g_task[k] * g_task[k])) for k in trainable_keys)
            gn = math.sqrt(gn2) + 1e-12
            scale = eff_sam_rho / gn
            for k in trainable_keys:
                self.model.params[k] += scale * g_task[k]
            try:
                sharp_loss, *_ = self.model.loss_and_grad(
                    x, y,
                    collect_diag=False,
                    dropout_p=drop_p,
                    dropout_rng=np.random.RandomState(drop_seed) if drop_p > 0.0 else None,
                )
                g_primary = {k: self.model.grads[k].copy() for k in trainable_keys}
                self._sam_sharpness = abs(sharp_loss - ce_loss)
            finally:
                for k in trainable_keys:
                    self.model.params[k] -= scale * g_task[k]
        else:
            g_primary = g_task
            self._sam_sharpness = 0.0

        # ---- 3. Prioritized replay + PCGrad gradient surgery ----
        conflicts = 0
        self._replay_loss = 0.0
        if len(self._replay_buf) >= 2 and self._replay_ratio > 0.0 and (step % 2 == 0):
            r_chunks = self._replay_buf.sample_prioritized(min(self._batch_size, 2), self._rng)
            rx, ry = self._make_batch(r_chunks)
            r_loss, *_ = self.model.loss_and_grad(rx, ry, collect_diag=False)
            self._replay_loss = r_loss
            rr = float(np.clip(self._replay_ratio, 0.0, 0.85))
            g_final: Dict[str, np.ndarray] = {}
            for k in trainable_keys:
                gp = g_primary[k]
                gr = self.model.grads[k]
                dot = float(np.sum(gp * gr))
                if dot < 0.0:
                    conflicts += 1
                    gr_n2 = float(np.sum(gr * gr)) + 1e-10
                    gp = gp - (dot / gr_n2) * gr
                g_final[k] = (1.0 - rr) * gp + rr * gr
        else:
            g_final = g_primary
        self._pcgrad_conflicts = conflicts

        # ---- 4. EWC regularization penalty & gradient ----
        ewc_loss = 0.0
        if self._fisher and eff_ewc_lambda > 0.0:
            for k in trainable_keys:
                if k in self._fisher:
                    diff = self.model.params[k] - self._ewc_star[k]
                    ewc_loss += 0.5 * eff_ewc_lambda * float(np.sum(self._fisher[k] * diff * diff))
                    g_final[k] += eff_ewc_lambda * self._fisher[k] * diff
        self._ewc_loss = ewc_loss

        # ---- 5. Global gradient clipping + optional noise injection ----
        raw_norm = math.sqrt(sum(float(np.sum(g_final[k] * g_final[k])) for k in trainable_keys))
        clip_triggered = raw_norm > self._grad_clip_norm
        clip_scale = (self._grad_clip_norm / (raw_norm + 1e-12)) if clip_triggered else 1.0

        # ---- 6. AdamW update with LLRD + SGDR + bio LR multiplier ----
        self._opt_t += 1
        sched_lr = self._scheduled_lr(step - 1) * gains["lr_mult"]
        self._effective_lr = sched_lr
        b1, b2 = self._beta1, self._beta2
        bc1 = 1.0 - (b1 ** self._opt_t)
        bc2 = 1.0 - (b2 ** self._opt_t)
        eps = 1e-8
        mom_vels = []

        for k in trainable_keys:
            g = g_final[k] * clip_scale
            if eff_noise > 0.0:
                g = g + self._rng.randn(*g.shape).astype(self.model.dtype) * eff_noise
            m = self._opt_m[k] = b1 * self._opt_m[k] + (1.0 - b1) * g
            v = self._opt_v[k] = b2 * self._opt_v[k] + (1.0 - b2) * (g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            lr_k = sched_lr * self._layer_lr_scale(k)
            p = self.model.params[k]
            if self._weight_decay > 0.0 and p.ndim >= 2:
                p *= (1.0 - lr_k * self._weight_decay)
            p -= lr_k * (m_hat / (np.sqrt(v_hat) + eps))
            mom_vels.append(float(np.linalg.norm(m_hat) / math.sqrt(max(1, m_hat.size))))

        # ---- 7. Update EMA teacher shadow weights ----
        decay = self._ema_decay
        for k in self.model.params:
            self._ema_params[k] = decay * self._ema_params[k] + (1.0 - decay) * self.model.params[k]

        # ---- 8. Replay buffer insertion ----
        for ch in batch_chunks:
            self._replay_buf.push(ch, loss_est=ce_loss)

        # ---- 9. Evaluate catastrophic forgetting every 10 steps if anchored ----
        if self._prev_loss_by_text is not None and (step % 10 == 0):
            anch_ch, base_l = self._prev_loss_by_text
            ax, ay = anch_ch[None, :-1], anch_ch[None, 1:]
            a_logits = self.model.forward(ax, return_cache=False, collect_diag=False)
            ap = _softmax(a_logits.astype(np.float64), axis=-1)
            apt = np.clip(ap[0, np.arange(ay.shape[1]), ay[0]], 1e-12, 1.0)
            curr_l = float(-np.log(apt).mean())
            self._forgetting_score = float(np.clip((curr_l - base_l) / max(base_l, 0.2), 0.0, 2.0))

        # ---- 9b. Evaluate held-out validation chunk(s) when split is active ----
        if self._val_chunks and (step == 1 or step % 10 == 0):
            vc = self._val_chunks[(step // 10) % len(self._val_chunks)]
            vx, vy = vc[None, :-1], vc[None, 1:]
            v_logits = self.model.forward(vx, return_cache=False, collect_diag=False, dropout_p=0.0)
            vp = _softmax(v_logits.astype(np.float64), axis=-1)
            vpt = np.clip(vp[0, np.arange(vy.shape[1]), vy[0]], 1e-12, 1.0)
            self._val_loss = float(-np.log(vpt).mean())

        self.state.total_loss = ce_loss
        self._perplexity = math.exp(min(ce_loss, 20.0))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # ---- 10. Compile all 48+ real AI metrics ----
        self._last_correct = (np.argmax(logits, axis=-1) == y).ravel().astype(np.float64)
        metrics = self._compile_metrics(
            step=step, ce_loss=ce_loss, acc=acc, ppl_var=ppl_var, logits=logits,
            raw_norm=raw_norm, clip_triggered=clip_triggered, g_norms=g_norms,
            flow_dirs=flow_dirs, head_imp=head_imp, g_final=g_final, diag=diag,
            mom_vel=float(np.mean(mom_vels)) if mom_vels else 0.0,
            elapsed_ms=elapsed_ms, n_tokens=n_tokens,
        )
        return ai_to_dict(metrics)

    def _compile_metrics(
        self, *, step: int, ce_loss: float, acc: float, ppl_var: float, logits: np.ndarray,
        raw_norm: float, clip_triggered: bool, g_norms: List[float], flow_dirs: List[float],
        head_imp: List[List[float]], g_final: Dict[str, np.ndarray], diag: dict,
        mom_vel: float, elapsed_ms: float, n_tokens: int,
    ) -> AIMetrics:
        c = self.model.cfg
        m = AIMetrics(step=step, loss=safe_float(ce_loss), accuracy=safe_float(acc))

        self._loss_history.append(ce_loss)
        if len(self._loss_history) > 120:
            self._loss_history = self._loss_history[-120:]
        self._grad_norm_history.append(raw_norm)
        if len(self._grad_norm_history) > 120:
            self._grad_norm_history = self._grad_norm_history[-120:]
        self._clip_history.append(1.0 if clip_triggered else 0.0)
        if len(self._clip_history) > 120:
            self._clip_history = self._clip_history[-120:]

        # Weight norms, Fisher diagonal, synaptic tags per layer
        w_norms, fisher_means, tag_means, lora_sparsities = [], [], [], []
        hess_samples = []
        for i in range(c.n_layers):
            pref = f"layers.{i}."
            l_ws, l_fs, l_ts = [], [], []
            for k, p in self.model.params.items():
                if k.startswith(pref):
                    l_ws.append(float(np.linalg.norm(p) / math.sqrt(max(1, p.size))))
                    if k in g_final:
                        gv = g_final[k]
                        l_fs.append(float(np.mean(gv * gv)))
                        l_ts.append(float(np.mean(np.abs(gv * p))))
                        if "lora_" in k:
                            hess_samples.append(float(np.sum(gv * gv)))
                    if "lora_" in k:
                        lora_sparsities.append(float((np.abs(p) < self._pruning_threshold).mean()))
            w_norms.append(safe_float(np.mean(l_ws)) if l_ws else 0.0)
            fisher_means.append(safe_float(np.mean(l_fs)) if l_fs else 0.0)
            tag_means.append(safe_float(np.mean(l_ts)) if l_ts else 0.0)

        m.weight_norms = w_norms
        m.connectivity = safe_float(np.mean(w_norms)) if w_norms else 0.0
        m.loss_curve = safe_float(ce_loss)
        m.error_delta = safe_float(ce_loss - self._loss_history[-2]) if len(self._loss_history) >= 2 else 0.0
        m.layer_activation_norms = [safe_float(v, ndigits=4) for v in diag["layer_activation_norms"]]
        m.mutual_info = safe_float(np.mean(m.layer_activation_norms)) if m.layer_activation_norms else 0.0
        m.gradient_norms = [safe_float(v, ndigits=5) for v in g_norms]

        # PCA of hidden states (layer-pooled token representations)
        hs_list = diag["hidden_states"]
        if hs_list:
            mat = hs_list[-1]  # [T, D]
            if mat.shape[0] >= 3:
                mc = mat - mat.mean(axis=0, keepdims=True)
                try:
                    u, s, _ = np.linalg.svd(mc, full_matrices=False)
                    coords = u[:, :2] * s[:2]
                    m.latent_x = [safe_float(v, ndigits=3) for v in coords[:24, 0]]
                    m.latent_y = [safe_float(v, ndigits=3) for v in coords[:24, 1]] if coords.shape[1] > 1 else [0.0] * len(m.latent_x)
                    m.latent_labels = [int(i % 3) for i in range(len(m.latent_x))]
                except Exception:
                    pass

        m.activation_survival = [safe_float(v, ndigits=4) for v in diag["activation_survival"]]
        all_ent = [safe_float(e, ndigits=4) for row in diag["attention_entropies"] for e in row]
        m.attention_entropy = all_ent
        m.mean_attention_entropy = safe_float(np.mean(all_ent)) if all_ent else 0.0
        m.loss_sharpness = safe_float(np.var(self._loss_history[-20:])) if len(self._loss_history) >= 5 else 0.0
        m.ln_means = [safe_float(s[0], ndigits=4) for s in diag["layernorm_stats"]]
        m.ln_vars = [safe_float(s[1], ndigits=5) for s in diag["layernorm_stats"]]

        probs = _softmax(logits.astype(np.float64), axis=-1)
        ent_tok = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=-1)
        max_ent = math.log(c.vocab_size)
        m.prediction_entropy = safe_float(ent_tok.mean(), ndigits=4)
        m.confidence = safe_float(max(0.0, 1.0 - float(ent_tok.mean()) / max_ent), ndigits=4)
        # Real 10-bin Expected Calibration Error (ECE) across all tokens in the batch
        confs = probs.max(axis=-1).ravel()
        corr = getattr(self, "_last_correct", None)
        if corr is not None and corr.size == confs.size:
            ece = 0.0
            n_tok = float(confs.size)
            for b in range(10):
                lo, hi = b * 0.1, (b + 1) * 0.1
                mask = (confs >= lo) & (confs <= hi if b == 9 else confs < hi)
                cnt = int(mask.sum())
                if cnt > 0:
                    ece += (cnt / n_tok) * abs(float(corr[mask].mean()) - float(confs[mask].mean()))
            m.prediction_calibration = safe_float(max(0.0, 1.0 - ece), ndigits=4)
        else:
            max_p = float(confs.mean()) if confs.size else 0.0
            m.prediction_calibration = safe_float(max(0.0, 1.0 - abs(max_p - acc)), ndigits=4)

        m.momentum_velocity = safe_float(mom_vel, ndigits=6)
        m.effective_lr = safe_float(self._effective_lr, ndigits=7)
        m.weight_sparsity = [safe_float(v, ndigits=4) for v in lora_sparsities[:16]]
        m.mean_sparsity = safe_float(np.mean(lora_sparsities)) if lora_sparsities else 0.0
        m.residual_ratios = [safe_float(v, ndigits=4) for v in diag["residual_ratios"]]

        emb_now = self.model.params["embed_tokens.weight"].ravel()
        emb_ini = self._init_embedding.ravel()
        denom = float(np.linalg.norm(emb_now) * np.linalg.norm(emb_ini)) + 1e-10
        m.embedding_drift = safe_float(1.0 - float(np.dot(emb_now, emb_ini)) / denom, ndigits=6)

        if diag["attn_weights"]:
            last_a = diag["attn_weights"][-1]  # [H, T, T]
            pm = last_a.mean(axis=(0, 1))
            m.context_mass = [safe_float(v, ndigits=4) for v in pm[:32]]
            half = len(pm) // 2
            m.effective_context_ratio = safe_float(float(pm[half:].sum()), ndigits=4)

        m.raw_grad_norm = safe_float(raw_norm, ndigits=5)
        m.clip_triggered = bool(clip_triggered)
        m.clip_rate = safe_float(np.mean(self._clip_history[-50:]), ndigits=4)
        m.forgetting_score = safe_float(self._forgetting_score, ndigits=4)

        # Throttled exact SVD metrics & exact Linear CKA matrix (every 5 steps)
        if step % 5 == 1 or step == 1:
            rank_ratios, lora_utils = [], []
            max_sv = 0.0
            eff_r, eff_rn = float(c.lora_rank), 1.0
            for i in range(c.n_layers):
                wq = self.model.params[f"layers.{i}.attn.q_proj.weight"]
                sv = np.linalg.svd(wq.astype(np.float32), compute_uv=False)
                sn = sv / (sv.sum() + 1e-10)
                er = math.exp(-float((sn * np.log(sn + 1e-10)).sum()))
                rank_ratios.append(safe_float(er / max(1, min(wq.shape)), ndigits=4))
                max_sv = max(max_sv, float(sv[0]))
                la = self.model.params[f"layers.{i}.attn.q_proj.lora_A"]
                sva = np.linalg.svd(la.astype(np.float32), compute_uv=False)
                sna = sva / (sva.sum() + 1e-10)
                era = math.exp(-float((sna * np.log(sna + 1e-10)).sum()))
                if i == 0:
                    eff_r, eff_rn = era, era / max(1, min(la.shape))
                lora_utils.append(float((sva > sva[0] * 0.05).mean()))
            self._cached_svd = {
                "eff_rank": safe_float(eff_r, ndigits=3),
                "eff_rank_norm": safe_float(eff_rn, ndigits=4),
                "spectral_radius": safe_float(max_sv, ndigits=4),
                "lora_util": safe_float(np.mean(lora_utils), ndigits=4) if lora_utils else 0.0,
                "rank_ratios": rank_ratios,
            }
            nl = c.n_layers
            cmat = [[1.0 if i == j else 0.0 for j in range(nl)] for i in range(nl)]
            for i in range(nl):
                for j in range(i + 1, nl):
                    cv = linear_cka(hs_list[i], hs_list[j])
                    cmat[i][j] = cmat[j][i] = safe_float(cv, ndigits=4)
            self._cached_cka_mat = cmat

        m.effective_rank = self._cached_svd["eff_rank"]
        m.effective_rank_normalized = self._cached_svd["eff_rank_norm"]
        m.spectral_radius = self._cached_svd["spectral_radius"]
        m.lora_rank_utilization = self._cached_svd["lora_util"]
        m.rank_ratios = list(self._cached_svd["rank_ratios"])
        m.cka_matrix = self._cached_cka_mat
        m.cka_values = [cmat_row for cmat_row in (
            self._cached_cka_mat[i][i + 1] for i in range(c.n_layers - 1)
        )] if c.n_layers >= 2 else []
        m.mean_cka = safe_float(np.mean(m.cka_values), ndigits=4) if m.cka_values else 1.0

        if len(self._grad_norm_history) >= 5:
            win = self._grad_norm_history[-20:]
            m.gradient_snr = safe_float(np.mean(win) / (np.std(win) + 1e-8), ndigits=4)

        if all_ent:
            tot_e = sum(abs(e) for e in all_ent) + 1e-10
            loads = [abs(e) / tot_e for e in all_ent]
            m.expert_load = [safe_float(v, ndigits=4) for v in loads]
            m.expert_entropy = safe_float(-sum(p * math.log(p + 1e-10) for p in loads), ndigits=4)
            m.attention_head_entropy = m.expert_entropy
            m.dead_head_fraction = safe_float(sum(1 for e in all_ent if abs(e) < 0.05) / len(all_ent), ndigits=4)

        m.perplexity = safe_float(self._perplexity, ndigits=3)

        gvec = np.array(g_norms, dtype=np.float32)
        if self._prev_grad_vec is not None and gvec.size == self._prev_grad_vec.size and gvec.size > 0:
            dn = float(np.linalg.norm(gvec) * np.linalg.norm(self._prev_grad_vec)) + 1e-10
            m.gradient_direction_coherence = safe_float(np.clip(np.dot(gvec, self._prev_grad_vec) / dn, -1.0, 1.0), ndigits=4)
        self._prev_grad_vec = gvec.copy()

        if self._prev_weight_norms is not None and len(w_norms) == len(self._prev_weight_norms):
            m.weight_update_velocity_mean = safe_float(
                np.mean([abs(a - b) for a, b in zip(w_norms, self._prev_weight_norms)]), ndigits=6
            )
        self._prev_weight_norms = list(w_norms)

        m.fisher_diagonal_mean = fisher_means
        m.synaptic_tag_mean = tag_means
        m.gradient_flow_direction = [safe_float(v, ndigits=4) for v in flow_dirs]
        m.fisher_weighted_loss = safe_float(ce_loss * (1.0 + (float(np.mean(fisher_means)) if fisher_means else 0.0)), ndigits=4)

        m.activation_histograms = diag["activation_histograms"]
        kurts = []
        for hs in hs_list:
            flat = hs.ravel()
            std = float(flat.std())
            if std > 1e-6:
                kurts.append(float(np.mean(((flat - flat.mean()) / std) ** 4)))
        m.activation_kurtosis_mean = safe_float(np.mean(kurts), 3.0, ndigits=3) if kurts else 3.0

        m.hessian_trace_estimate = safe_float(float(np.sum(hess_samples)) if hess_samples else raw_norm ** 2, ndigits=4)
        m.layer_saturation_mean = safe_float(np.mean(diag["saturation_fractions"]), ndigits=4)
        m.feature_redundancy_mean = safe_float(np.mean(diag["feature_correlation_mean"]), ndigits=4)
        m.token_perplexity_variance = safe_float(min(ppl_var, 1e4), ndigits=3)
        m.curriculum_difficulty = safe_float(
            ce_loss / (float(np.mean(self._loss_history[-10:])) + 1e-8), 1.0, ndigits=3
        ) if len(self._loss_history) >= 5 else 1.0

        if len(self._loss_history) >= 5:
            ys = np.array(self._loss_history[-20:], dtype=np.float64)
            xs = np.arange(len(ys), dtype=np.float64)
            m.adaptation_speed = safe_float(-np.polyfit(xs, ys, 1)[0], ndigits=5)

        m.knowledge_retention = safe_float(max(0.0, 1.0 - m.forgetting_score), ndigits=4)
        _, n_tr = self.model.param_count()
        m.parameter_efficiency = safe_float(max(0.5, m.effective_rank) / (n_tr / 1e5 + 1e-6), ndigits=4)
        if self._val_loss is not None:
            m.generalization_gap_estimate = safe_float(float(np.clip(self._val_loss - ce_loss, -2.0, 10.0)), ndigits=4)
        else:
            m.generalization_gap_estimate = safe_float(min(2.0, m.loss_sharpness + self._sam_sharpness * 4.0), ndigits=4)
        m.sam_sharpness = safe_float(self._sam_sharpness, ndigits=5)
        m.meta_gradient_alignment = safe_float(m.gradient_direction_coherence * (1.0 - min(1.0, self._pcgrad_conflicts / 8.0)), ndigits=4)
        m.replay_benefit = safe_float(
            max(0.0, 1.0 - self._replay_loss / (ce_loss + 1e-8)) if self._replay_loss > 0 and ce_loss > 0 else 0.0,
            ndigits=4,
        )
        m.distillation_agreement = safe_float(1.0 / (1.0 + max(0.0, self._distill_loss)), ndigits=4)
        m.cross_layer_information_flow = m.mean_cka
        m.head_importance = [[safe_float(v, ndigits=5) for v in row] for row in head_imp]
        m.distill_loss = safe_float(self._distill_loss, ndigits=4)
        m.replay_loss = safe_float(self._replay_loss, ndigits=4)
        m.ewc_loss = safe_float(self._ewc_loss, ndigits=4)
        m.pcgrad_conflicts = int(self._pcgrad_conflicts)
        m.step_time_ms = safe_float(elapsed_ms, ndigits=2)
        m.tokens_per_sec = safe_float(n_tokens / max(elapsed_ms / 1000.0, 1e-4), ndigits=1)
        return m

    # -----------------------------------------------------------------------
    # Async training loop, sleep consolidation, inference, params
    # -----------------------------------------------------------------------

    async def train_on_text(self, text: str, num_steps: Optional[int] = None) -> None:
        all_chunks = self._chunk_text(text)
        if not all_chunks:
            return
        # Hold out ~10% (at least 1 chunk) for real validation loss when the corpus has >= 6 chunks.
        if len(all_chunks) >= 6:
            n_val = max(1, min(8, len(all_chunks) // 10))
            chunks = all_chunks[:-n_val]
            self._val_chunks = all_chunks[-n_val:]
        else:
            chunks = all_chunks
            self._val_chunks = []
        self._val_loss = None
        self.state.running = True
        self.state.paused = False
        self._stop_event.clear()
        self._pause_event.set()

        for ch in chunks[:min(24, len(chunks))]:
            self._replay_buf.push(ch, loss_est=max(1.0, self.state.total_loss or 4.0))

        max_steps = int(num_steps or self.train_cfg.get("max_steps", 250))
        max_steps = int(np.clip(max_steps, 1, 5000))
        loop = asyncio.get_running_loop()
        ptr = 0
        try:
            for _ in range(max_steps):
                if self._stop_event.is_set():
                    break
                await self._pause_event.wait()
                if self._stop_event.is_set():
                    break

                bsz = min(self._batch_size, len(chunks))
                batch = [chunks[(ptr + j) % len(chunks)] for j in range(bsz)]
                ptr = (ptr + bsz) % len(chunks)

                async with self._inference_lock:
                    ai_metrics = await loop.run_in_executor(None, self.train_step_chunks, batch)

                if self.on_metrics is not None:
                    await self.on_metrics(ai_metrics, self.state.step)

                if self._step_delay_s > 0:
                    await asyncio.sleep(self._step_delay_s)
        finally:
            self.state.running = False

    async def sleep_consolidate(self, steps: int = 8) -> dict:
        """Offline replay consolidation on highest-loss stored memories with elevated EWC."""
        if len(self._replay_buf) < 1:
            return {"steps": 0, "note": "Replay buffer empty — train on some text first."}
        old_lr, old_ewc, old_dist = self._base_lr, self._ewc_lambda, self._distill_alpha
        self._base_lr = old_lr * 0.45
        self._ewc_lambda = max(old_ewc, 0.6) * 2.0
        self._distill_alpha = max(old_dist, 0.25)
        ran = 0
        last_loss = self.state.total_loss
        loop = asyncio.get_running_loop()
        try:
            for _ in range(int(np.clip(steps, 1, 40))):
                batch = self._replay_buf.sample_prioritized(min(self._batch_size, 2), self._rng)
                async with self._inference_lock:
                    m = await loop.run_in_executor(None, self.train_step_chunks, batch)
                last_loss = m["loss"]
                ran += 1
                if self.on_metrics is not None:
                    await self.on_metrics(m, self.state.step)
                await asyncio.sleep(0.03)
        finally:
            self._base_lr, self._ewc_lambda, self._distill_alpha = old_lr, old_ewc, old_dist
        return {"steps": ran, "loss": safe_float(last_loss, ndigits=4)}

    async def infer(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: Optional[float] = None,
        top_k: int = 24,
        top_p: float = 0.92,
    ) -> dict:
        temp = self.temperature if temperature is None else temperature
        loop = asyncio.get_running_loop()
        async with self._inference_lock:
            return await loop.run_in_executor(
                None,
                lambda: self.model.generate(
                    self.tokenizer, prompt, max_tokens=max_tokens, temperature=temp, top_k=top_k, top_p=top_p
                ),
            )

    async def inspect_prompt(self, text: str, max_tokens: int = 40) -> dict:
        loop = asyncio.get_running_loop()
        async with self._inference_lock:
            return await loop.run_in_executor(
                None, lambda: self.model.inspect(self.tokenizer, text, max_tokens=max_tokens)
            )

    async def compute_landscape(self, text: Optional[str] = None, grid_size: int = 11, radius: float = 0.28) -> dict:
        chunk = None
        if text:
            chs = self._chunk_text(text)
            if chs:
                chunk = chs[0]
        if chunk is None:
            chunk = self._last_chunk
        if chunk is None:
            from corpora import CORPORA
            chunk = self._chunk_text(CORPORA["neuro_ai"]["text"])[0]
        x, y = chunk[None, :-1], chunk[None, 1:]
        loop = asyncio.get_running_loop()
        async with self._inference_lock:
            return await loop.run_in_executor(
                None, lambda: self.model.compute_loss_landscape(x, y, grid_size=grid_size, radius=radius)
            )

    UNSUPPORTED_PARAMS = ("meta_lr",)

    def prune_lora(self, threshold: Optional[float] = None) -> dict:
        """Apply real magnitude pruning (zeroing |w| < threshold) across all LoRA adapters."""
        thresh = float(self._pruning_threshold if threshold is None else threshold)
        thresh = float(np.clip(thresh, 0.0, 1.0))
        pruned = 0
        total = 0
        for k, p in self.model.params.items():
            if "lora_" in k:
                mask = np.abs(p) < thresh
                pruned += int(mask.sum())
                total += int(p.size)
                p[mask] = 0.0
                if k in self._ema_params:
                    self._ema_params[k][mask] = 0.0
        self._pruning_threshold = thresh
        return {
            "status": "ok",
            "threshold": round(thresh, 5),
            "pruned": pruned,
            "total": total,
            "sparsity": round(pruned / max(1, total), 4),
        }

    def update_param(self, name: str, value: float) -> bool:
        """Apply a hyperparameter update. Returns False if unsupported or non-finite."""
        v = float(value)
        if not math.isfinite(v):
            return False
        if name == "learning_rate":
            self._base_lr = float(np.clip(v, 1e-6, 0.1))
        elif name == "weight_decay":
            self._weight_decay = float(np.clip(v, 0.0, 0.5))
        elif name == "gradient_clip_norm":
            self._grad_clip_norm = float(np.clip(v, 0.05, 50.0))
        elif name == "ewc_lambda":
            self._ewc_lambda = float(np.clip(v, 0.0, 100.0))
        elif name == "dropout":
            self._dropout = float(np.clip(v, 0.0, 0.8))
        elif name == "temperature":
            self.temperature = float(np.clip(v, 0.01, 2.5))
        elif name in ("beta1", "momentum"):
            self._beta1 = float(np.clip(v, 0.1, 0.999))
        elif name == "beta2":
            self._beta2 = float(np.clip(v, 0.5, 0.99999))
        elif name == "sam_rho":
            self._sam_rho = float(np.clip(v, 0.0, 0.5))
        elif name == "distill_alpha":
            self._distill_alpha = float(np.clip(v, 0.0, 2.0))
        elif name == "replay_ratio":
            self._replay_ratio = float(np.clip(v, 0.0, 0.9))
        elif name == "llrd_factor":
            self._llrd_factor = float(np.clip(v, 0.4, 1.0))
        elif name == "grad_noise_sigma":
            self._grad_noise_sigma = float(np.clip(v, 0.0, 0.2))
        elif name == "pruning_threshold":
            self._pruning_threshold = float(np.clip(v, 0.0, 1.0))
        elif name == "step_delay_ms":
            self._step_delay_s = float(np.clip(v, 0.0, 1000.0)) / 1000.0
        elif name == "meta_lr":
            # MAML outer meta-learning is only implemented in the PyTorch backend (trainer.py).
            return False
        else:
            return False
        return True

    def pause(self) -> None:
        self.state.paused = True
        self._pause_event.clear()

    def resume(self) -> None:
        self.state.paused = False
        self._pause_event.set()

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.set()

    def get_state(self) -> dict:
        c = self.model.cfg
        total_p, train_p = self.model.param_count()
        return {
            "backend": self.backend_name,
            "preset": self.preset_name,
            "presets": list(MODEL_PRESETS.keys()),
            "architecture": {
                "n_layers": c.n_layers,
                "d_model": c.d_model,
                "n_heads": c.n_heads,
                "d_ff": c.d_ff,
                "lora_rank": c.lora_rank,
                "vocab_size": c.vocab_size,
                "total_params": total_p,
                "trainable_params": train_p,
            },
            "lora_only": self._lora_only,
            "ewc_anchored": bool(self._fisher),
            "ablation_mask": [[int(v > 0.5) for v in row] for row in self.model.ablation_mask],
            "step": self.state.step,
            "loss": safe_float(self.state.total_loss, ndigits=5),
            "running": self.state.running,
            "paused": self.state.paused,
            "learning_rate": safe_float(self._base_lr, ndigits=7),
            "effective_lr": safe_float(self._effective_lr, ndigits=7),
            "weight_decay": safe_float(self._weight_decay, ndigits=5),
            "gradient_clip_norm": safe_float(self._grad_clip_norm, ndigits=4),
            "ewc_lambda": safe_float(self._ewc_lambda, ndigits=4),
            "dropout": safe_float(self._dropout, ndigits=4),
            "temperature": safe_float(self.temperature, ndigits=4),
            "beta1": safe_float(self._beta1, ndigits=4),
            "beta2": safe_float(self._beta2, ndigits=5),
            "sam_rho": safe_float(self._sam_rho, ndigits=4),
            "distill_alpha": safe_float(self._distill_alpha, ndigits=4),
            "replay_ratio": safe_float(self._replay_ratio, ndigits=4),
            "llrd_factor": safe_float(self._llrd_factor, ndigits=4),
            "grad_noise_sigma": safe_float(self._grad_noise_sigma, ndigits=5),
            "pruning_threshold": safe_float(self._pruning_threshold, ndigits=4),
            "unsupported_params": list(self.UNSUPPORTED_PARAMS),
            "perplexity": safe_float(self._perplexity, ndigits=3),
            "val_loss": safe_float(self._val_loss, ndigits=5) if self._val_loss is not None else None,
            "val_split_active": bool(self._val_chunks),
            "forgetting_score": safe_float(self._forgetting_score, ndigits=4),
            "sam_sharpness": safe_float(self._sam_sharpness, ndigits=5),
            "distill_loss": safe_float(self._distill_loss, ndigits=4),
            "replay_loss": safe_float(self._replay_loss, ndigits=4),
            "ewc_loss": safe_float(self._ewc_loss, ndigits=4),
            "replay_buffer_size": len(self._replay_buf),
            "step_delay_ms": round(self._step_delay_s * 1000.0, 1),
        }
