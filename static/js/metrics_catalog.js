// Complete catalog of all 48 AI metrics, 31+ Bio metrics, and 6 Bridge metrics.

const fmt = {
  f2: (v) => (Number.isFinite(v) ? v.toFixed(2) : "—"),
  f3: (v) => (Number.isFinite(v) ? v.toFixed(3) : "—"),
  f4: (v) => (Number.isFinite(v) ? v.toFixed(4) : "—"),
  sci: (v) => (Number.isFinite(v) ? (Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(2) : v.toFixed(5)) : "—"),
  pct: (v) => (Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : "—"),
  hz: (v) => (Number.isFinite(v) ? `${v.toFixed(1)} Hz` : "—"),
  int: (v) => (Number.isFinite(v) ? `${Math.round(v)}` : "—"),
  arrMean: (arr) => (Array.isArray(arr) && arr.length ? arr.reduce((a, b) => a + (Number(b) || 0), 0) / arr.length : NaN),
};

export function extractScalar(obj, key) {
  if (!obj) return NaN;
  const parts = key.split(".");
  let cur = obj;
  for (const p of parts) {
    if (cur == null) return NaN;
    cur = cur[p];
  }
  if (typeof cur === "boolean") return cur ? 1 : 0;
  if (Array.isArray(cur)) {
    const flat = cur.flat(Infinity).map(Number).filter(Number.isFinite);
    return flat.length ? flat.reduce((a, b) => a + b, 0) / flat.length : NaN;
  }
  const n = Number(cur);
  return Number.isFinite(n) ? n : NaN;
}

export const METRIC_CATEGORIES = [
  { id: "all", label: "All Metrics" },
  { id: "paired", label: "Core 24 Paired" },
  { id: "learning", label: "Learning & Loss" },
  { id: "gradients", label: "Gradients & Curvature" },
  { id: "attention", label: "Attention & Heads" },
  { id: "weights", label: "Weights & Rank" },
  { id: "memory", label: "Memory & Forgetting" },
  { id: "bio", label: "Bio Electrophysiology" },
  { id: "bridge", label: "Coupling & Bridge" },
];

export const METRICS_CATALOG = [
  // ── Core 24 Paired (AI vs Bio) ────────────────────────────────
  { id: "p01", label: "Connectivity / Synaptic Wt", cat: "paired", cats: ["paired", "weights"], src: "ai", key: "connectivity", pairKey: "synaptic_weight", pairLabel: "Bio Wt", format: fmt.f4, desc: "Mean normalized Transformer layer weight vs. mean excitatory cortical synapse weight." },
  { id: "p02", label: "Learning Loss / Bio Mastery", cat: "paired", cats: ["paired", "learning"], src: "ai", key: "loss", pairKey: "mastery", pairLabel: "Mastery", format: fmt.f3, desc: "Cross-entropy training loss vs. firing-rate organization (mastery) in the spiking cortex." },
  { id: "p03", label: "Error Delta / Pred. Error δ", cat: "paired", cats: ["paired", "learning"], src: "ai", key: "error_delta", pairKey: "delta", pairLabel: "Bio δ", format: fmt.f4, desc: "Step-to-step loss change vs. cortical firing-rate deviation from homeostatic target." },
  { id: "p04", label: "Activation Norm / Sparsity", cat: "paired", cats: ["paired", "learning"], src: "ai", key: "mutual_info", pairKey: "sparsity", pairLabel: "Sparsity", format: fmt.f3, desc: "Mean hidden activation RMS norm (not Shannon MI; key kept for API compatibility) vs. silent cortical neuron fraction." },
  { id: "p05", label: "Gradient Norm / Dendritic", cat: "paired", cats: ["paired", "gradients"], src: "ai", key: "gradient_norms", pairKey: "dendritic_signal", pairLabel: "Dendritic", format: fmt.f4, desc: "Mean per-layer backward gradient norm vs. cortical group dendritic firing rate." },
  { id: "p06", label: "Activation Survival / Active", cat: "paired", cats: ["paired", "learning"], src: "ai", key: "activation_survival", pairKey: "active_fraction", pairLabel: "Active", format: fmt.pct, desc: "Fraction of active SwiGLU units vs. instantaneous spiking neuron fraction." },
  { id: "p07", label: "Attention Entropy / Focus", cat: "paired", cats: ["paired", "attention"], src: "ai", key: "mean_attention_entropy", pairKey: "attention_focus", pairLabel: "Focus", format: fmt.f3, desc: "Mean causal attention distribution entropy vs. cholinergic selective attention focus." },
  { id: "p08", label: "Weight Norms / Homeostasis", cat: "paired", cats: ["paired", "weights"], src: "ai", key: "weight_norms", pairKey: "homeostatic_norms", pairLabel: "Homeo", format: fmt.f4, desc: "Mean layer RMS weight norm vs. homeostatically scaled column weight norms." },
  { id: "p09", label: "Loss Variance / Attractor Var", cat: "paired", cats: ["paired", "gradients"], src: "ai", key: "loss_sharpness", pairKey: "attractor_variance", pairLabel: "Attractor", format: fmt.f4, desc: "Rolling 20-step loss variance vs. spiking population attractor count variance." },
  { id: "p10", label: "RMSNorm Mean / Firing Rate", cat: "paired", cats: ["paired", "bio"], src: "ai", key: "ln_means", pairKey: "mean_firing_rate", pairLabel: "Hz", format: fmt.f3, desc: "Transformer RMSNorm scale mean vs. mean cortical firing rate (Hz)." },
  { id: "p11", label: "Confidence / Certainty", cat: "paired", cats: ["paired", "learning"], src: "ai", key: "confidence", pairKey: "certainty", pairLabel: "Certainty", format: fmt.pct, desc: "1 − normalized next-token entropy vs. cortical rate-stability certainty." },
  { id: "p12", label: "Momentum / Habit Strength", cat: "paired", cats: ["paired", "learning"], src: "ai", key: "momentum_velocity", pairKey: "habit_strength", pairLabel: "Habit", format: fmt.sci, desc: "AdamW first-moment (m̂) velocity vs. accumulated bio habit strength." },
  { id: "p13", label: "Effective LR / Plasticity", cat: "paired", cats: ["paired", "learning"], src: "ai", key: "effective_lr", pairKey: "plasticity", pairLabel: "Plasticity", format: fmt.sci, desc: "SGDR + warmup + bio-gated learning rate vs. neuromodulated STDP plasticity." },
  { id: "p14", label: "LoRA Sparsity / Synapse Dens.", cat: "paired", cats: ["paired", "weights"], src: "ai", key: "mean_sparsity", pairKey: "synapse_density", pairLabel: "Density", format: fmt.pct, desc: "Near-zero LoRA weight fraction vs. active excitatory cortical synapse density." },
  { id: "p15", label: "Residual Ratio / Bypass", cat: "paired", cats: ["paired", "weights"], src: "ai", key: "residual_ratios", pairKey: "bypass_ratios", pairLabel: "Bypass", format: fmt.pct, desc: "Skip-connection share of residual stream vs. direct cortical pathway ratio." },
  { id: "p16", label: "Embedding Drift / Stability", cat: "paired", cats: ["paired", "memory"], src: "ai", key: "embedding_drift", pairKey: "cortical_stability", pairLabel: "Stability", format: fmt.f4, desc: "Cosine distance of embeddings from init vs. cortical weight cosine stability." },
  { id: "p17", label: "Context Recency / WM Profile", cat: "paired", cats: ["paired", "attention"], src: "ai", key: "effective_context_ratio", pairKey: "wm_profile", pairLabel: "WM", format: fmt.pct, desc: "Share of attention mass on recent half of context vs. primacy-recency WM trace." },
  { id: "p18", label: "Grad Clip Rate / Pain Rate", cat: "paired", cats: ["paired", "gradients"], src: "ai", key: "clip_rate", pairKey: "pain_rate", pairLabel: "Pain", format: fmt.pct, desc: "Fraction of clipped gradient steps vs. extreme bio prediction-error events." },
  { id: "p19", label: "Forgetting / Bio Retention", cat: "paired", cats: ["paired", "memory"], src: "ai", key: "forgetting_score", pairKey: "memory_retention", pairLabel: "Retention", format: fmt.pct, desc: "Loss increase on EWC-anchored task vs. bio firing-pattern autocorrelation." },
  { id: "p20", label: "Effective Rank / Diversity", cat: "paired", cats: ["paired", "weights"], src: "ai", key: "effective_rank_normalized", pairKey: "population_diversity", pairLabel: "Diversity", format: fmt.pct, desc: "Normalized spectral entropy rank of LoRA/Q weights vs. neuron firing entropy." },
  { id: "p21", label: "Gradient SNR / Noise Benefit", cat: "paired", cats: ["paired", "gradients"], src: "ai", key: "gradient_snr", pairKey: "noise_benefit", pairLabel: "SR", format: fmt.f3, desc: "Mean/std ratio of recent gradient norms vs. stochastic resonance optimality." },
  { id: "p22", label: "Linear CKA / Column Diff", cat: "paired", cats: ["paired", "weights"], src: "ai", key: "mean_cka", pairKey: "column_differentiation", pairLabel: "Col Diff", format: fmt.f3, desc: "Exact centered Linear CKA across adjacent layers vs. cortical column differentiation." },
  { id: "p23", label: "Head Entropy Balance", cat: "paired", cats: ["paired", "attention"], src: "ai", key: "expert_entropy", pairKey: "specialisation_entropy", pairLabel: "Spec H", format: fmt.f3, desc: "Entropy of normalized attention-head entropies (dense Transformer, not MoE) vs. cortical lobe specialization entropy." },
  { id: "p24", label: "Latent Spread / Place Cells", cat: "paired", cats: ["paired", "attention"], src: "ai", key: "latent_x", pairKey: "place_x", pairLabel: "Place", format: fmt.f3, desc: "Top PCA coordinate mean of final-layer hidden states vs. place-cell ensemble centroid." },

  // ── Extended 24 AI Metrics (25..48) ───────────────────────────
  { id: "a25", label: "Perplexity", cat: "learning", cats: ["learning"], src: "ai", key: "perplexity", format: fmt.f2, desc: "exp(cross-entropy loss). Starts near 256 (uniform byte vocab) and drops sharply as structure is learned." },
  { id: "a26", label: "Next-Token Accuracy", cat: "learning", cats: ["learning"], src: "ai", key: "accuracy", format: fmt.pct, desc: "Exact top-1 byte prediction accuracy on the current batch." },
  { id: "a27", label: "Calibration (1 − ECE)", cat: "learning", cats: ["learning"], src: "ai", key: "prediction_calibration", format: fmt.pct, desc: "1 − 10-bin Expected Calibration Error (ECE) computed over all tokens in the current batch." },
  { id: "a28", label: "Prediction Entropy", cat: "learning", cats: ["learning"], src: "ai", key: "prediction_entropy", format: fmt.f3, desc: "Mean Shannon entropy of output softmax distribution (nats; max ln 256 ≈ 5.55)." },
  { id: "a29", label: "Attention Head Entropy", cat: "attention", cats: ["attention"], src: "ai", key: "attention_head_entropy", format: fmt.f3, desc: "Shannon entropy across all attention heads measuring diversity of head specialization." },
  { id: "a30", label: "Dead Head Fraction", cat: "attention", cats: ["attention"], src: "ai", key: "dead_head_fraction", format: fmt.pct, desc: "Fraction of attention heads with near-zero entropy (< 0.05)." },
  { id: "a31", label: "Grad Direction Coherence", cat: "gradients", cats: ["gradients"], src: "ai", key: "gradient_direction_coherence", format: fmt.f3, desc: "Cosine similarity of consecutive layer-gradient norm vectors." },
  { id: "a32", label: "Raw Gradient Norm", cat: "gradients", cats: ["gradients"], src: "ai", key: "raw_grad_norm", format: fmt.f4, desc: "Global L2 norm of gradients prior to clipping." },
  { id: "a33", label: "Weight Update Velocity", cat: "weights", cats: ["weights"], src: "ai", key: "weight_update_velocity_mean", format: fmt.sci, desc: "Mean per-step change in layer RMS weight norms." },
  { id: "a34", label: "Fisher-Weighted Loss", cat: "memory", cats: ["memory", "gradients"], src: "ai", key: "fisher_weighted_loss", format: fmt.f3, desc: "Cross-entropy loss weighted by mean diagonal Fisher information." },
  { id: "a35", label: "Activation Kurtosis", cat: "weights", cats: ["weights"], src: "ai", key: "activation_kurtosis_mean", format: fmt.f2, desc: "Fourth standardized moment of hidden activations (3.0 = Gaussian; higher = heavy tails/sparse)." },
  { id: "a36", label: "Spectral Radius (σ_max)", cat: "weights", cats: ["weights"], src: "ai", key: "spectral_radius", format: fmt.f3, desc: "Largest singular value across query projection matrices." },
  { id: "a37", label: "Empirical Fisher Trace", cat: "gradients", cats: ["gradients"], src: "ai", key: "hessian_trace_estimate", format: fmt.f3, desc: "Sum of squared LoRA adapter gradients (empirical Fisher proxy, not Hutchinson Hessian-vector trace)." },
  { id: "a38", label: "Layer Saturation", cat: "weights", cats: ["weights"], src: "ai", key: "layer_saturation_mean", format: fmt.pct, desc: "Fraction of activations above 85% of their layer peak magnitude." },
  { id: "a39", label: "Feature Redundancy", cat: "weights", cats: ["weights"], src: "ai", key: "feature_redundancy_mean", format: fmt.f3, desc: "Mean absolute pairwise correlation across sampled hidden channels." },
  { id: "a40", label: "Token PPL Variance", cat: "learning", cats: ["learning"], src: "ai", key: "token_perplexity_variance", format: fmt.f2, desc: "Variance of per-token perplexity inside the batch (high = mixed easy/hard tokens)." },
  { id: "a41", label: "Curriculum Difficulty", cat: "learning", cats: ["learning"], src: "ai", key: "curriculum_difficulty", format: fmt.f3, desc: "Current batch loss divided by rolling 10-step mean loss." },
  { id: "a42", label: "Adaptation Speed", cat: "learning", cats: ["learning"], src: "ai", key: "adaptation_speed", format: fmt.f4, desc: "Negative linear-regression slope of the last 20 loss values (positive = faster learning)." },
  { id: "a43", label: "Knowledge Retention", cat: "memory", cats: ["memory"], src: "ai", key: "knowledge_retention", format: fmt.pct, desc: "1 − forgetting score relative to the EWC-anchored baseline task." },
  { id: "a44", label: "Parameter Efficiency", cat: "weights", cats: ["weights"], src: "ai", key: "parameter_efficiency", format: fmt.f3, desc: "Effective rank per 100K trainable parameters." },
  { id: "a45", label: "Gen. Gap (Val − Train)", cat: "gradients", cats: ["gradients", "learning"], src: "ai", key: "generalization_gap_estimate", format: fmt.f3, desc: "Held-out validation loss minus train loss when >= 6 chunks exist; otherwise a loss-variance + SAM flatness proxy." },
  { id: "a46", label: "SAM Sharpness", cat: "gradients", cats: ["gradients"], src: "ai", key: "sam_sharpness", format: fmt.f4, desc: "|L(θ + ρ·g/‖g‖) − L(θ)| measured directly by Sharpness-Aware Minimization." },
  { id: "a47", label: "Meta-Grad Alignment", cat: "gradients", cats: ["gradients"], src: "ai", key: "meta_gradient_alignment", format: fmt.f3, desc: "Gradient direction coherence discounted by PCGrad task-vs-replay conflicts." },
  { id: "a48", label: "Replay Benefit", cat: "memory", cats: ["memory"], src: "ai", key: "replay_benefit", format: fmt.pct, desc: "Relative advantage of prioritized experience replay loss vs. current batch loss." },
  { id: "a49", label: "Distillation Agreement", cat: "memory", cats: ["memory"], src: "ai", key: "distillation_agreement", format: fmt.pct, desc: "1 / (1 + KL(student ‖ EMA teacher))." },
  { id: "a50", label: "LoRA Rank Utilization", cat: "weights", cats: ["weights"], src: "ai", key: "lora_rank_utilization", format: fmt.pct, desc: "Fraction of LoRA singular values exceeding 5% of the top singular value." },
  { id: "a51", label: "Cross-Layer Info Flow", cat: "attention", cats: ["attention", "weights"], src: "ai", key: "cross_layer_information_flow", format: fmt.f3, desc: "Mean adjacent-layer representational continuity (Linear CKA)." },
  { id: "a52", label: "PCGrad Conflicts", cat: "memory", cats: ["memory", "gradients"], src: "ai", key: "pcgrad_conflicts", format: fmt.int, desc: "Number of parameter tensors where task and replay gradients had negative dot product and were projected." },
  { id: "a53", label: "EWC Penalty Loss", cat: "memory", cats: ["memory"], src: "ai", key: "ewc_loss", format: fmt.f4, desc: "Quadratic Fisher-weighted penalty resisting drift from the anchored task." },
  { id: "a54", label: "Step Latency (ms)", cat: "learning", cats: ["learning"], src: "ai", key: "step_time_ms", format: fmt.f2, desc: "Wall-clock milliseconds per real Transformer step (incl. SAM, replay & diagnostics)." },

  // ── Bio Electrophysiology & Neuromodulation ───────────────────
  { id: "b01", label: "Mean Firing Rate", cat: "bio", cats: ["bio"], src: "bio", key: "mean_firing_rate", format: fmt.hz, desc: "EMA cortical firing rate across all 1,000 neurons (healthy baseline ~8–18 Hz)." },
  { id: "b02", label: "Criticality Ratio (σ)", cat: "bio", cats: ["bio"], src: "bio", key: "criticality_sigma", format: fmt.f3, desc: "Neural avalanche branching ratio. σ ≈ 1.0 marks the critical edge of chaos." },
  { id: "b03", label: "Lempel-Ziv Complexity", cat: "bio", cats: ["bio"], src: "bio", key: "lzc_complexity", format: fmt.f3, desc: "Normalized LZ76 algorithmic complexity of cortical spike dynamics (drops in NREM sleep)." },
  { id: "b04", label: "Theta-Gamma PAC", cat: "bio", cats: ["bio"], src: "bio", key: "theta_gamma_pac", format: fmt.f3, desc: "Mean-vector-length cross-frequency coupling between 4–8 Hz phase and 30–80 Hz amplitude." },
  { id: "b05", label: "E/I Current Ratio", cat: "bio", cats: ["bio"], src: "bio", key: "ei_ratio", format: fmt.f2, desc: "Ratio of excitatory AMPA to inhibitory GABA_A mean synaptic current." },
  { id: "b06", label: "Apical Pred. Error (L5)", cat: "bio", cats: ["bio"], src: "bio", key: "apical_error", format: fmt.f3, desc: "Mean |top-down apical − bottom-up basal| mismatch across Layer 5 pyramidal cells." },
  { id: "b07", label: "Thalamic Drive", cat: "bio", cats: ["bio"], src: "bio", key: "thalamic_input", format: fmt.f2, desc: "Aggregate thalamocortical oscillatory pacemaker drive." },
  { id: "b08", label: "Consolidation Score", cat: "bio", cats: ["bio", "memory"], src: "bio", key: "consolidation_score", format: fmt.pct, desc: "Accumulated slow-wave NREM synaptic consolidation progress." },
  { id: "b09", label: "Delta Power (0.5–4 Hz)", cat: "bio", cats: ["bio"], src: "bio", key: "oscillation_bands.delta", format: fmt.pct, desc: "Relative Hann-windowed PSD power in the delta band (deep sleep / consolidation)." },
  { id: "b10", label: "Theta Power (4–8 Hz)", cat: "bio", cats: ["bio"], src: "bio", key: "oscillation_bands.theta", format: fmt.pct, desc: "Relative PSD power in the theta band (memory indexing / REM creativity)." },
  { id: "b11", label: "Alpha Power (8–13 Hz)", cat: "bio", cats: ["bio"], src: "bio", key: "oscillation_bands.alpha", format: fmt.pct, desc: "Relative PSD power in the alpha band (relaxed idling / inhibitory gating)." },
  { id: "b12", label: "Beta Power (13–30 Hz)", cat: "bio", cats: ["bio"], src: "bio", key: "oscillation_bands.beta", format: fmt.pct, desc: "Relative PSD power in the beta band (top-down control / focused processing)." },
  { id: "b13", label: "Gamma Power (30–80 Hz)", cat: "bio", cats: ["bio"], src: "bio", key: "oscillation_bands.gamma", format: fmt.pct, desc: "Relative PSD power in the gamma band (fast local binding / flow)." },
  { id: "b14", label: "Dopamine (DA)", cat: "bio", cats: ["bio", "bridge"], src: "bio", key: "dopamine", format: fmt.pct, desc: "Gates tri-factor STDP eligibility traces; driven by prediction-error & AI loss drops." },
  { id: "b15", label: "Acetylcholine (ACh)", cat: "bio", cats: ["bio", "bridge"], src: "bio", key: "acetylcholine", format: fmt.pct, desc: "Sharpens STDP temporal window and boosts cortical signal-to-noise precision." },
  { id: "b16", label: "Norepinephrine (NE)", cat: "bio", cats: ["bio", "bridge"], src: "bio", key: "norepinephrine", format: fmt.pct, desc: "Global arousal & exploration gain; driven by firing surges and AI gradient norm." },
  { id: "b17", label: "Serotonin (5-HT)", cat: "bio", cats: ["bio", "bridge"], src: "bio", key: "serotonin", format: fmt.pct, desc: "Homeostatic stability and entropy modulation." },
  { id: "b18", label: "Synaptogenesis Count", cat: "bio", cats: ["bio", "memory"], src: "bio", key: "synaptogenesis_count", format: fmt.int, desc: "Cumulative new excitatory synapses sprouted between co-active cortical neurons." },
  { id: "b19", label: "Pruned Synapses", cat: "bio", cats: ["bio", "memory"], src: "bio", key: "pruned_count", format: fmt.int, desc: "Cumulative ultra-weak excitatory synapses pruned by structural plasticity." },

  // ── Bridge & Coupling ─────────────────────────────────────────
  { id: "c01", label: "Symbiosis Coherence", cat: "bridge", cats: ["bridge"], src: "bridge", key: "coherence", format: fmt.pct, desc: "Composite cross-brain synchrony combining representational, predictive, and lag alignment." },
  { id: "c02", label: "Representational Align.", cat: "bridge", cats: ["bridge"], src: "bridge", key: "representational_alignment", format: fmt.pct, desc: "Cosine alignment between cortical lobe firing profile and Transformer layer activation depth." },
  { id: "c03", label: "Predictive Alignment", cat: "bridge", cats: ["bridge"], src: "bridge", key: "predictive_alignment", format: fmt.pct, desc: "Coupling between Transformer loss trajectory and L5 apical prediction error." },
  { id: "c04", label: "Transfer AI → Bio", cat: "bridge", cats: ["bridge"], src: "bridge", key: "transfer_ai_to_bio", format: fmt.f3, desc: "Lag-1 correlation from AI gradient norm to subsequent cortical firing rate." },
  { id: "c05", label: "Transfer Bio → AI", cat: "bridge", cats: ["bridge"], src: "bridge", key: "transfer_bio_to_ai", format: fmt.f3, desc: "Lag-1 correlation from cortical firing rate to subsequent AI loss change." },
  { id: "c06", label: "Bio→AI LR Multiplier", cat: "bridge", cats: ["bridge"], src: "bridge", key: "lr_multiplier", format: fmt.f3, desc: "Real-time plasticity gate scaling Transformer learning rate from dopamine & criticality." },
];

export const HYPERPARAM_SPECS = [
  { key: "learning_rate", label: "Learning Rate", min: 0.0001, max: 0.02, step: 0.0001, log: true, fmt: (v) => v.toExponential(2) },
  { key: "weight_decay", label: "Weight Decay", min: 0.0, max: 0.15, step: 0.002, fmt: (v) => v.toFixed(3) },
  { key: "dropout", label: "Residual Dropout", min: 0.0, max: 0.4, step: 0.02, fmt: (v) => v.toFixed(2) },
  { key: "gradient_clip_norm", label: "Grad Clip Norm", min: 0.2, max: 5.0, step: 0.1, fmt: (v) => v.toFixed(2) },
  { key: "sam_rho", label: "SAM Rho (ρ)", min: 0.0, max: 0.25, step: 0.005, fmt: (v) => v.toFixed(3) },
  { key: "ewc_lambda", label: "EWC Lambda (λ)", min: 0.0, max: 10.0, step: 0.05, fmt: (v) => v.toFixed(2) },
  { key: "distill_alpha", label: "EMA Distill (α)", min: 0.0, max: 0.8, step: 0.02, fmt: (v) => v.toFixed(2) },
  { key: "replay_ratio", label: "Replay Ratio", min: 0.0, max: 0.85, step: 0.05, fmt: (v) => v.toFixed(2) },
  { key: "llrd_factor", label: "LLRD Decay", min: 0.6, max: 1.0, step: 0.01, fmt: (v) => v.toFixed(2) },
  { key: "grad_noise_sigma", label: "Grad Noise (σ)", min: 0.0, max: 0.05, step: 0.001, fmt: (v) => v.toFixed(3) },
  { key: "beta1", label: "Adam Beta1", min: 0.5, max: 0.99, step: 0.01, fmt: (v) => v.toFixed(2) },
  { key: "beta2", label: "Adam Beta2", min: 0.85, max: 0.9999, step: 0.005, fmt: (v) => v.toFixed(4) },
  { key: "temperature", label: "Gen Temp", min: 0.1, max: 2.0, step: 0.05, fmt: (v) => v.toFixed(2) },
];
