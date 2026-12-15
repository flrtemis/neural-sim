"""
bio_model.py — Biophysical 1,090-neuron Izhikevich spiking cortex with cortical
columns, laminar microcircuitry, AMPA/NMDA/GABA conductances (Jahr-Stevens Mg2+
block), axonal conduction delays, tri-factor dopamine-gated STDP, Dale's law,
synaptogenesis, 4 neuromodulators, EEG/PSD spectral analysis, criticality (sigma),
theta-gamma PAC, Lempel-Ziv complexity, TMS stimulation, virtual lesions,
neuropharmacology presets, and sleep-wake consolidation.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from metrics import BioMetrics, safe_float

# ---------------------------------------------------------------------------
# Cortical architecture constants (1,090 neurons total)
# ---------------------------------------------------------------------------

N_COLUMNS = 10
NEURONS_PER_COLUMN = 100
N_CORTICAL = N_COLUMNS * NEURONS_PER_COLUMN  # 1,000 (800 exc + 200 inh)
N_THALAMUS = 40                              # 28 TC relay exc + 12 TRN inh
N_THAL_EXC = 28
N_CEREBELLUM = 50                            # 40 granule exc + 10 Purkinje inh
N_CEREB_EXC = 40
N_TOTAL = N_CORTICAL + N_THALAMUS + N_CEREBELLUM  # 1,090

# Canonical 6-layer laminar layout within each 100-neuron column:
# (start, end, n_exc, exc_type, inh_type) -> exact 80 exc + 20 inh per column
LAYER_SPEC = {
    "L1":  (0,   6,  0,  None,       "VIP"),   # 6 inh
    "L23": (6,  30, 20,  "RS",       "SST"),   # 20 exc + 4 inh
    "L4":  (30, 50, 16,  "stellate", "PV"),    # 16 exc + 4 inh
    "L5":  (50, 80, 26,  "IB",       "SST"),   # 26 exc + 4 inh
    "L6":  (80, 100, 18, "RS",       "PV"),    # 18 exc + 2 inh
}

LAYER_LAYOUT = {
    "L1":  (0,   6,   "inhibitory"),
    "L23": (6,   30,  "regular"),
    "L4":  (30,  50,  "stellate"),
    "L5":  (50,  80,  "bursting"),
    "L6":  (80,  100, "regular"),
}

LOBE_MAP = {
    0: "frontal",    1: "frontal",
    2: "parietal",   3: "temporal",
    4: "occipital",
    5: "frontal",    6: "parietal",
    7: "temporal",   8: "occipital",
    9: "limbic",
}

ALL_LOBES = ("frontal", "parietal", "temporal", "occipital", "limbic", "thalamus", "cerebellum")

# ---------------------------------------------------------------------------
# Neuropharmacology & brain-state presets
# ---------------------------------------------------------------------------

BIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "awake": {
        "label": "Awake Baseline",
        "description": "Balanced E/I cortex with healthy alpha-beta rhythm and moderate criticality.",
        "clamps": {"dopamine": None, "acetylcholine": None, "norepinephrine": None, "serotonin": None},
        "receptors": {"ampa": 1.0, "nmda": 1.0, "gaba": 1.0},
        "rhythms": {"delta": 1.8, "theta": 1.6, "alpha": 3.4, "beta": 1.4, "gamma": 0.9},
        "tonic_drive": 3.8,
        "noise_base": 2.4,
    },
    "nrem_sleep": {
        "label": "Deep NREM Sleep",
        "description": "Slow-wave delta oscillations (1-2 Hz), low ACh/NE, heightened synaptic consolidation.",
        "clamps": {"dopamine": 0.30, "acetylcholine": 0.12, "norepinephrine": 0.10, "serotonin": 0.65},
        "receptors": {"ampa": 0.78, "nmda": 0.85, "gaba": 1.45},
        "rhythms": {"delta": 7.8, "theta": 1.0, "alpha": 0.7, "beta": 0.2, "gamma": 0.1},
        "tonic_drive": 2.2,
        "noise_base": 1.4,
    },
    "rem_creative": {
        "label": "REM / Creative",
        "description": "High acetylcholine, silenced norepinephrine, strong theta-gamma cross-frequency coupling.",
        "clamps": {"dopamine": 0.72, "acetylcholine": 0.88, "norepinephrine": 0.12, "serotonin": 0.25},
        "receptors": {"ampa": 1.08, "nmda": 1.18, "gaba": 0.92},
        "rhythms": {"delta": 0.8, "theta": 6.0, "alpha": 1.1, "beta": 1.0, "gamma": 3.4},
        "tonic_drive": 4.0,
        "noise_base": 3.2,
    },
    "gamma_flow": {
        "label": "Gamma Flow",
        "description": "Elevated dopamine and precision beta-gamma synchrony for rapid learning & integration.",
        "clamps": {"dopamine": 0.85, "acetylcholine": 0.72, "norepinephrine": 0.58, "serotonin": 0.62},
        "receptors": {"ampa": 1.15, "nmda": 1.22, "gaba": 1.02},
        "rhythms": {"delta": 0.4, "theta": 2.2, "alpha": 1.4, "beta": 3.2, "gamma": 5.2},
        "tonic_drive": 4.4,
        "noise_base": 2.0,
    },
    "cholinergic_focus": {
        "label": "Cholinergic Focus",
        "description": "High ACh sharpens STDP window and boosts sensory L4 feedforward fidelity.",
        "clamps": {"dopamine": 0.60, "acetylcholine": 0.92, "norepinephrine": 0.50, "serotonin": 0.58},
        "receptors": {"ampa": 1.10, "nmda": 1.10, "gaba": 1.12},
        "rhythms": {"delta": 0.5, "theta": 1.5, "alpha": 2.4, "beta": 4.6, "gamma": 2.8},
        "tonic_drive": 4.1,
        "noise_base": 1.6,
    },
    "psychedelic": {
        "label": "High-Entropy (5-HT2A)",
        "description": "Elevated serotonergic/NMDA gain increases LZC complexity, desynchronizes alpha, broadens exploration.",
        "clamps": {"dopamine": 0.68, "acetylcholine": 0.66, "norepinephrine": 0.55, "serotonin": 0.96},
        "receptors": {"ampa": 1.12, "nmda": 1.38, "gaba": 0.86},
        "rhythms": {"delta": 1.4, "theta": 3.8, "alpha": 0.5, "beta": 2.2, "gamma": 3.8},
        "tonic_drive": 4.1,
        "noise_base": 4.6,
    },
    "gaba_block": {
        "label": "GABA Block (Disinhibited)",
        "description": "Reduced GABA_A inhibition (bicuculline-like) pushes network into supercritical bursting.",
        "clamps": {"dopamine": None, "acetylcholine": None, "norepinephrine": 0.85, "serotonin": 0.30},
        "receptors": {"ampa": 1.35, "nmda": 1.25, "gaba": 0.25},
        "rhythms": {"delta": 1.0, "theta": 2.0, "alpha": 1.0, "beta": 3.5, "gamma": 4.5},
        "tonic_drive": 5.2,
        "noise_base": 2.8,
    },
}


# ---------------------------------------------------------------------------
# Anatomical 3D positions (MNI-inspired ovoid cortex with gyral folding)
# ---------------------------------------------------------------------------

def _generate_brain_positions(rng: np.random.RandomState) -> np.ndarray:
    """Generate anatomically-inspired 3D coordinates [N_TOTAL, 3] normalized to ~[-1, 1]."""
    positions = np.zeros((N_TOTAL, 3), dtype=np.float32)

    # (x_sign, x_mag, y_sup, z_ant)
    col_anchors = {
        0: (-0.34,  0.14,  0.54),  # L frontal
        1: (-0.28,  0.34,  0.28),  # L prefrontal/motor
        2: (-0.36,  0.38, -0.22),  # L parietal
        3: (-0.56, -0.10, -0.02),  # L temporal
        4: (-0.26,  0.04, -0.68),  # L occipital
        5: ( 0.32,  0.22,  0.46),  # R frontal
        6: ( 0.36,  0.38, -0.20),  # R parietal
        7: ( 0.56, -0.10, -0.02),  # R temporal
        8: ( 0.26,  0.04, -0.68),  # R occipital
        9: ( 0.14,  0.12, -0.02),  # Limbic / cingulate (medial)
    }

    layer_radial = {"L1": 1.00, "L23": 0.94, "L4": 0.88, "L5": 0.82, "L6": 0.76}

    for col in range(N_COLUMNS):
        ax, ay, az = col_anchors[col]
        base = col * NEURONS_PER_COLUMN
        for local_idx in range(NEURONS_PER_COLUMN):
            lname = "L23"
            for name, (lo, hi, *_) in LAYER_SPEC.items():
                if lo <= local_idx < hi:
                    lname = name
                    break
            u = rng.uniform(0.0, 2.0 * math.pi)
            v = rng.uniform(-1.0, 1.0)
            r = (rng.uniform(0.0, 1.0) ** 0.5) * 0.16
            sx = math.sqrt(max(0.0, 1.0 - v * v)) * math.cos(u)
            sy = v
            sz = math.sqrt(max(0.0, 1.0 - v * v)) * math.sin(u)
            p = np.array([ax + sx * r, ay + sy * r * 0.85, az + sz * r * 1.15], dtype=np.float32)
            # Subtle gyral folding displacement
            fold = (
                0.04 * math.sin(p[0] * 11.0 + p[2] * 9.0)
                + 0.025 * math.cos(p[1] * 14.0 - p[0] * 8.0)
                + 0.015 * math.sin(p[2] * 19.0 + p[1] * 13.0)
            )
            p *= layer_radial[lname] * (1.0 + fold)
            positions[base + local_idx] = p

    # Thalamus (deep medial core)
    thal_base = N_CORTICAL
    for i in range(N_THALAMUS):
        side = -1.0 if i % 2 == 0 else 1.0
        positions[thal_base + i] = np.array([
            side * rng.uniform(0.04, 0.16),
            rng.uniform(-0.08, 0.08),
            rng.uniform(-0.14, 0.08),
        ], dtype=np.float32)

    # Cerebellum (posterior-inferior foliated pair)
    cereb_base = N_CORTICAL + N_THALAMUS
    for i in range(N_CEREBELLUM):
        side = -1.0 if i % 2 == 0 else 1.0
        positions[cereb_base + i] = np.array([
            side * rng.uniform(0.08, 0.34),
            rng.uniform(-0.46, -0.24),
            rng.uniform(-0.72, -0.34),
        ], dtype=np.float32)

    return positions


# ---------------------------------------------------------------------------
# Lempel-Ziv complexity (LZ76 normalized)
# ---------------------------------------------------------------------------

def _lempel_ziv_complexity(bits: np.ndarray) -> float:
    """Compute normalized LZ76 complexity of a 1D binary sequence."""
    n = len(bits)
    if n < 16:
        return 0.5
    s = "".join("1" if b else "0" for b in bits)
    i, k, l = 0, 1, 1
    c = 1
    k_max = 1
    while True:
        if i + k <= n and l + k <= n and s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    norm = n / max(math.log2(n), 1.0)
    return safe_float(min(1.2, c / max(norm, 1.0)))


# ---------------------------------------------------------------------------
# IzhikevichNetwork — vectorized biophysical spiking cortex
# ---------------------------------------------------------------------------

class IzhikevichNetwork:
    """Vectorized 1,090-neuron biophysical Izhikevich spiking neural network."""

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        bio_cfg = self.config.get("bio", {})
        self.dt = float(bio_cfg.get("dt", 0.5))  # substep ms
        self._substeps = max(1, int(round(1.0 / max(self.dt, 0.1))))
        self.step_ms = self.dt * self._substeps  # 1.0 ms per simulate_step

        self.n_cortical = N_CORTICAL
        self.n_thalamus = N_THALAMUS
        self.n_cerebellum = N_CEREBELLUM
        self.n = N_TOTAL

        self.tau_plus = float(bio_cfg.get("stdp_tau_plus", 20.0))
        self.tau_minus = float(bio_cfg.get("stdp_tau_minus", 20.0))
        self.a_plus = float(bio_cfg.get("stdp_a_plus", 0.004))
        self.a_minus = float(bio_cfg.get("stdp_a_minus", 0.0042))
        self.target_rate = float(bio_cfg.get("target_firing_rate", 8.0))  # Hz
        self.homeo_tau = float(bio_cfg.get("homeostatic_tau", 200.0))
        self.prune_threshold = float(bio_cfg.get("pruning_threshold", 0.008))
        self.prune_start = int(bio_cfg.get("pruning_start_step", 80))
        self.synaptogenesis_rate = int(bio_cfg.get("synaptogenesis_rate", 4))
        self.psd_window = int(bio_cfg.get("psd_window_ms", 2048))
        self._seed = int(bio_cfg.get("seed", 42))

        self.reset(warmup=False)

    # -----------------------------------------------------------------------
    # Reset & initialization
    # -----------------------------------------------------------------------

    def reset(self, warmup: bool = False) -> None:
        rng = np.random.RandomState(self._seed)
        self._rng = np.random.RandomState(self._seed + 7)

        self.a = np.zeros(self.n, dtype=np.float32)
        self.b = np.zeros(self.n, dtype=np.float32)
        self.c = np.zeros(self.n, dtype=np.float32)
        self.d = np.zeros(self.n, dtype=np.float32)
        self.is_exc = np.zeros(self.n, dtype=bool)
        self.layer_names: List[str] = [""] * self.n
        self.lobe_names: List[str] = [""] * self.n
        self.column_ids = np.full(self.n, -1, dtype=np.int32)

        for col in range(N_COLUMNS):
            lobe = LOBE_MAP[col]
            base = col * NEURONS_PER_COLUMN
            for lname, (lo, hi, n_exc_l, exc_type, inh_type) in LAYER_SPEC.items():
                for offset in range(hi - lo):
                    ni = base + lo + offset
                    self.layer_names[ni] = lname
                    self.lobe_names[ni] = lobe
                    self.column_ids[ni] = col
                    if offset < n_exc_l:
                        self.is_exc[ni] = True
                        re = rng.rand()
                        if exc_type == "IB":
                            self.a[ni] = 0.02
                            self.b[ni] = 0.20
                            self.c[ni] = -56.0 + 4.0 * re
                            self.d[ni] = 4.0
                        elif exc_type == "stellate":
                            self.a[ni] = 0.02
                            self.b[ni] = 0.22
                            self.c[ni] = -65.0 + 8.0 * (re ** 2)
                            self.d[ni] = 6.0 - 2.0 * (re ** 2)
                        else:  # RS
                            self.a[ni] = 0.02
                            self.b[ni] = 0.20
                            self.c[ni] = -65.0 + 12.0 * (re ** 2)
                            self.d[ni] = 8.0 - 4.0 * (re ** 2)
                    else:
                        self.is_exc[ni] = False
                        ri = rng.rand()
                        if inh_type == "PV":
                            self.a[ni] = 0.10
                            self.b[ni] = 0.20
                            self.c[ni] = -65.0
                            self.d[ni] = 2.0
                        elif inh_type == "SST":
                            self.a[ni] = 0.02 + 0.03 * ri
                            self.b[ni] = 0.25
                            self.c[ni] = -65.0
                            self.d[ni] = 2.0
                        else:  # VIP / neurogliaform
                            self.a[ni] = 0.05 + 0.05 * ri
                            self.b[ni] = 0.22
                            self.c[ni] = -65.0
                            self.d[ni] = 2.0

        # Thalamus (TC excitatory + TRN inhibitory)
        t0 = N_CORTICAL
        for i in range(N_THALAMUS):
            ni = t0 + i
            self.layer_names[ni] = "THAL"
            self.lobe_names[ni] = "thalamus"
            if i < N_THAL_EXC:
                self.is_exc[ni] = True
                self.a[ni], self.b[ni], self.c[ni], self.d[ni] = 0.02, 0.25, -65.0, 2.0
            else:
                self.is_exc[ni] = False
                self.a[ni], self.b[ni], self.c[ni], self.d[ni] = 0.10, 0.20, -65.0, 2.0

        # Cerebellum (granule exc + Purkinje inh)
        c0 = N_CORTICAL + N_THALAMUS
        for i in range(N_CEREBELLUM):
            ni = c0 + i
            self.layer_names[ni] = "CEREB"
            self.lobe_names[ni] = "cerebellum"
            if i < N_CEREB_EXC:
                self.is_exc[ni] = True
                self.a[ni], self.b[ni], self.c[ni], self.d[ni] = 0.03, 0.20, -65.0, 6.0
            else:
                self.is_exc[ni] = False
                self.a[ni], self.b[ni], self.c[ni], self.d[ni] = 0.08, 0.25, -60.0, 2.0

        self.exc_mask_cortical = self.is_exc[:N_CORTICAL]
        self.inh_mask_cortical = ~self.exc_mask_cortical
        self.n_exc = int(self.exc_mask_cortical.sum())  # 800
        self.n_inh = int(self.inh_mask_cortical.sum())  # 200

        # Precompute fast index masks for lobes and layers
        self._lobe_masks: Dict[str, np.ndarray] = {
            lobe: np.array([ln == lobe for ln in self.lobe_names], dtype=bool)
            for lobe in ALL_LOBES
        }
        self._layer_masks: Dict[str, np.ndarray] = {
            lname: np.array([ly == lname for ly in self.layer_names], dtype=bool)
            for lname in ("L1", "L23", "L4", "L5", "L6", "THAL", "CEREB")
        }
        self._col_slices = [slice(c * NEURONS_PER_COLUMN, (c + 1) * NEURONS_PER_COLUMN) for c in range(N_COLUMNS)]

        # Membrane potential & recovery state
        self.v = (-65.0 + rng.randn(self.n) * 4.0).astype(np.float32)
        self.u = (self.b * self.v).astype(np.float32)

        # Geometry & weights
        self._positions = _generate_brain_positions(rng)
        self._init_weights(rng)
        self._initial_W_cortical = self.W_cortical.copy()

        # Column-to-column axonal conduction delays (1..8 ms)
        self._max_delay = 8
        self._col_delays = self._compute_column_delays()
        # Ring buffer storing cortical spikes (1 row per ms), overwritten every step
        self._delay_ring_len = self._max_delay + 2
        self._spike_ring = np.zeros((self._delay_ring_len, N_CORTICAL), dtype=np.float32)
        self._ring_ptr = 0

        # Cortical synaptic conductances (all positive; reversal potentials carry sign!)
        self._g_ampa = np.zeros(N_CORTICAL, dtype=np.float32)
        self._g_nmda = np.zeros(N_CORTICAL, dtype=np.float32)
        self._g_gaba = np.zeros(N_CORTICAL, dtype=np.float32)

        # Pre/post STDP traces + cortical eligibility trace matrix (float32)
        self.stdp_trace_pre = np.zeros(N_CORTICAL, dtype=np.float32)
        self.stdp_trace_post = np.zeros(N_CORTICAL, dtype=np.float32)
        self._eligibility = np.zeros((N_CORTICAL, N_CORTICAL), dtype=np.float32)

        # Apical vs basal dendritic currents for all cortical neurons (read out on L5)
        self._apical_input = np.zeros(N_CORTICAL, dtype=np.float32)
        self._basal_input = np.zeros(N_CORTICAL, dtype=np.float32)

        # Spikes & rate tracking (EMA tau ~ 100 ms -> firing_rates in spikes/ms)
        self.spikes = np.zeros(self.n, dtype=bool)
        self.spike_times = np.full(self.n, -1000.0, dtype=np.float32)
        self.firing_rates = np.full(self.n, self.target_rate / 1000.0, dtype=np.float32)
        self._rate_alpha = 1.0 - math.exp(-self.step_ms / 120.0)

        # LFP / EEG buffers (1 ms/sample)
        self._lfp_ring = np.zeros(self.psd_window, dtype=np.float32)
        self._lfp_ptr = 0
        self._lfp_filled = 0
        self._col_lfp_ring = np.zeros((256, N_COLUMNS), dtype=np.float32)
        self._col_lfp_ptr = 0
        self._col_lfp_filled = 0
        self._col_lfp_smooth = np.zeros(N_COLUMNS, dtype=np.float32)

        # History & homeostasis
        self.step = 0
        self._spike_count_window: List[int] = []
        self._rate_history: List[np.ndarray] = []
        self._pain_events: List[float] = []
        self._branching_ratios: List[float] = []
        self._prev_spike_count = 0
        self._attention_focus = 0.42
        self._habit_strength = 0.15
        self._consolidation_score = 0.0
        self._brain_state = "resting"
        self._synaptogenesis_count = 0
        self._pruned_count = 0
        self._last_psd_freqs: List[float] = []
        self._last_psd_power: List[float] = []
        self._last_bands = {"delta": 0.15, "theta": 0.15, "alpha": 0.35, "beta": 0.22, "gamma": 0.13}
        self._last_pac = 0.08
        self._last_lzc = 0.62
        self._last_sync = [[1.0 if i == j else 0.2 for j in range(N_COLUMNS)] for i in range(N_COLUMNS)]
        self._spike_arcs_buf: List[dict] = []

        # Place cells (3 spatial ensembles)
        self._place_positions = rng.randn(30, 2) * 1.4
        self._place_labels = np.array([0] * 10 + [1] * 10 + [2] * 10)

        # 4 Neuromodulators + optional pharmacological clamps
        self._dopamine = 0.50
        self._acetylcholine = 0.50
        self._norepinephrine = 0.35
        self._serotonin = 0.55
        self._clamps: Dict[str, Optional[float]] = {
            "dopamine": None, "acetylcholine": None, "norepinephrine": None, "serotonin": None
        }

        # Receptor gains & oscillatory preset parameters
        self._receptors = {"ampa": 1.0, "nmda": 1.0, "gaba": 1.0}
        self._rhythms = dict(BIO_PRESETS["awake"]["rhythms"])
        self._tonic_drive = float(BIO_PRESETS["awake"]["tonic_drive"])
        self._noise_base = float(BIO_PRESETS["awake"]["noise_base"])
        self._preset_name = "awake"
        self._pre_sleep_preset = "awake"
        self._sleep_remaining = 0

        # Active perturbations
        self._lesioned_lobes: set[str] = set()
        self._stimuli: List[Dict[str, Any]] = []
        self._external_mod: Dict[str, float] = {
            "dopamine": 0.0, "acetylcholine": 0.0, "norepinephrine": 0.0, "serotonin": 0.0
        }

        if warmup:
            self.warmup(180)

    def warmup(self, steps: int = 180) -> None:
        """Advance quietly to populate firing rates and LFP spectral buffers."""
        for _ in range(steps):
            self.simulate_step(compute_full_metrics=False)

    def _init_weights(self, rng: np.random.RandomState) -> None:
        """Initialize sparse, Dale's-law-compliant canonical cortical & subcortical weights."""
        n = N_CORTICAL
        W = np.zeros((n, n), dtype=np.float32)

        # Within-column structured laminar connectivity
        for col in range(N_COLUMNS):
            s = col * NEURONS_PER_COLUMN
            e = s + NEURONS_PER_COLUMN
            conn = rng.rand(NEURONS_PER_COLUMN, NEURONS_PER_COLUMN) < 0.28
            mag = rng.rand(NEURONS_PER_COLUMN, NEURONS_PER_COLUMN).astype(np.float32)
            # Canonical feedforward boost: L4 -> L2/3 -> L5 -> L6
            mag[30:50, 6:30] *= 1.5
            mag[6:30, 50:80] *= 1.4
            mag[50:80, 80:100] *= 1.2
            mag[80:100, 30:50] *= 0.8
            # Sign by pre-synaptic neuron type (Dale's law)
            exc_col = self.exc_mask_cortical[s:e]
            block = np.zeros((NEURONS_PER_COLUMN, NEURONS_PER_COLUMN), dtype=np.float32)
            block[exc_col] = mag[exc_col] * 0.22
            block[~exc_col] = -mag[~exc_col] * 0.65
            block[~conn] = 0.0
            W[s:e, s:e] = block

        # Long-range inter-column excitatory projections (mostly L2/3 and L5 -> L4/L2/3)
        for ca in range(N_COLUMNS):
            sa = ca * NEURONS_PER_COLUMN
            for cb in range(N_COLUMNS):
                if ca == cb:
                    continue
                sb = cb * NEURONS_PER_COLUMN
                conn = rng.rand(NEURONS_PER_COLUMN, NEURONS_PER_COLUMN) < 0.04
                # Only excitatory neurons form long-range corticocortical axons
                conn[~self.exc_mask_cortical[sa:sa + NEURONS_PER_COLUMN]] = False
                # Slightly stronger homologous / adjacent column connections
                same_lobe = 1.6 if LOBE_MAP[ca] == LOBE_MAP[cb] else 1.0
                block = rng.rand(NEURONS_PER_COLUMN, NEURONS_PER_COLUMN).astype(np.float32) * 0.14 * same_lobe
                block[~conn] = 0.0
                W[sa:sa + NEURONS_PER_COLUMN, sb:sb + NEURONS_PER_COLUMN] = block

        np.fill_diagonal(W, 0.0)
        self.W_cortical = W
        # Thalamo-cortical (TC -> L4 & L2/3)
        self.W_thal_cortex = (rng.rand(N_THAL_EXC, N_CORTICAL).astype(np.float32) * 0.12)
        for col in range(N_COLUMNS):
            s = col * NEURONS_PER_COLUMN
            self.W_thal_cortex[:, s + 30:s + 50] *= 2.2
        # Cerebello-cortical (weak modulatory)
        self.W_cereb_cortex = (rng.rand(N_CEREB_EXC, N_CORTICAL).astype(np.float32) * 0.04)

    def _compute_column_delays(self) -> np.ndarray:
        """Compute integer axonal conduction delays (1..max_delay ms) between columns."""
        delays = np.ones((N_COLUMNS, N_COLUMNS), dtype=np.int32)
        centers = np.array([
            self._positions[self._col_slices[c]].mean(axis=0) for c in range(N_COLUMNS)
        ])
        for i in range(N_COLUMNS):
            for j in range(N_COLUMNS):
                if i == j:
                    delays[i, j] = 1
                else:
                    dist = float(np.linalg.norm(centers[i] - centers[j]))
                    d_ms = int(round(1.0 + dist * 4.5))
                    delays[i, j] = max(1, min(self._max_delay, d_ms))
        return delays

    # -----------------------------------------------------------------------
    # Interactive interventions (TMS, lesions, pharmacology, sleep)
    # -----------------------------------------------------------------------

    def stimulate(
        self,
        target: str = "frontal",
        amplitude: float = 18.0,
        duration_steps: int = 25,
        frequency_hz: float = 0.0,
        layer: str = "all",
    ) -> dict:
        """Schedule a TMS / optogenetic current pulse or rhythmic train."""
        target = target.lower()
        if target != "all" and target not in ALL_LOBES:
            raise ValueError(f"Unknown brain region '{target}'. Valid: {('all',) + ALL_LOBES}")
        amplitude = float(np.clip(amplitude, -40.0, 60.0))
        duration_steps = int(np.clip(duration_steps, 1, 500))
        frequency_hz = float(np.clip(frequency_hz, 0.0, 120.0))
        layer_key = layer.upper() if layer.lower() != "all" else "ALL"
        if layer_key == "L2/3":
            layer_key = "L23"
        if layer_key != "ALL" and layer_key not in self._layer_masks:
            raise ValueError(f"Unknown layer '{layer}'.")

        stim = {
            "id": f"stim-{self.step}-{len(self._stimuli)}",
            "target": target,
            "layer": layer_key,
            "amplitude": amplitude,
            "frequency_hz": frequency_hz,
            "remaining": duration_steps,
            "total": duration_steps,
        }
        self._stimuli.append(stim)
        return dict(stim)

    def set_lesion(self, lobe: str, lesioned: bool) -> List[str]:
        """Silence (virtual TTX/muscimol lesion) or restore an anatomical region."""
        lobe = lobe.lower()
        if lobe == "all" and not lesioned:
            self._lesioned_lobes.clear()
            return []
        if lobe not in ALL_LOBES:
            raise ValueError(f"Unknown brain region '{lobe}'. Valid: {ALL_LOBES}")
        if lesioned:
            self._lesioned_lobes.add(lobe)
        else:
            self._lesioned_lobes.discard(lobe)
        return sorted(self._lesioned_lobes)

    def apply_preset(self, name: str) -> dict:
        """Apply a named neuropharmacology / brain-state preset."""
        key = name.lower()
        if key not in BIO_PRESETS:
            raise ValueError(f"Unknown preset '{name}'. Valid: {list(BIO_PRESETS.keys())}")
        p = BIO_PRESETS[key]
        self._preset_name = key
        self._clamps = dict(p["clamps"])
        for nm, val in self._clamps.items():
            if val is not None:
                setattr(self, f"_{nm}", float(val))
        self._receptors = {k: float(v) for k, v in p["receptors"].items()}
        self._rhythms = {k: float(v) for k, v in p["rhythms"].items()}
        self._tonic_drive = float(p["tonic_drive"])
        self._noise_base = float(p["noise_base"])
        return self.get_state()

    def set_pharmacology(self, modulator: str, value: Optional[float], locked: bool = True) -> dict:
        """Boost, suppress, clamp, or release a neuromodulator."""
        mod = modulator.lower()
        if mod not in self._clamps:
            raise ValueError(f"Unknown neuromodulator '{modulator}'. Valid: {list(self._clamps.keys())}")
        if value is None or not locked:
            self._clamps[mod] = None
            if value is not None:
                setattr(self, f"_{mod}", float(np.clip(value, 0.0, 1.0)))
        else:
            v = float(np.clip(value, 0.0, 1.0))
            self._clamps[mod] = v
            setattr(self, f"_{mod}", v)
        return self.get_state()

    def set_receptor_gains(self, ampa: Optional[float] = None, nmda: Optional[float] = None, gaba: Optional[float] = None) -> dict:
        if ampa is not None:
            self._receptors["ampa"] = float(np.clip(ampa, 0.0, 3.0))
        if nmda is not None:
            self._receptors["nmda"] = float(np.clip(nmda, 0.0, 3.0))
        if gaba is not None:
            self._receptors["gaba"] = float(np.clip(gaba, 0.0, 3.0))
        return dict(self._receptors)

    def trigger_sleep_cycle(self, duration_steps: int = 80) -> dict:
        """Enter a NREM slow-wave consolidation cycle that automatically wakes back up."""
        duration_steps = int(np.clip(duration_steps, 10, 1000))
        if self._sleep_remaining <= 0:
            self._pre_sleep_preset = self._preset_name if self._preset_name != "nrem_sleep" else "awake"
        self._sleep_remaining = duration_steps
        self.apply_preset("nrem_sleep")
        return {"sleep_remaining": self._sleep_remaining, "return_preset": self._pre_sleep_preset}

    def set_external_modulation(
        self,
        dopamine: float = 0.0,
        acetylcholine: float = 0.0,
        norepinephrine: float = 0.0,
        serotonin: float = 0.0,
    ) -> None:
        """Apply additive neuromodulatory drive from the AI <-> Bio bridge."""
        self._external_mod["dopamine"] = float(np.clip(dopamine, -0.5, 0.5))
        self._external_mod["acetylcholine"] = float(np.clip(acetylcholine, -0.5, 0.5))
        self._external_mod["norepinephrine"] = float(np.clip(norepinephrine, -0.5, 0.5))
        self._external_mod["serotonin"] = float(np.clip(serotonin, -0.5, 0.5))

    def encode_lobe_drive(self, lobe_strengths: Dict[str, float]) -> np.ndarray:
        """Convert normalized per-lobe intensities (0..1) into sensory input currents."""
        current = np.zeros(self.n, dtype=np.float32)
        for lobe, amp in lobe_strengths.items():
            mask = self._lobe_masks.get(lobe)
            if mask is not None and amp > 0:
                current[mask] += float(np.clip(amp, 0.0, 2.0)) * 5.0
        return current

    # -----------------------------------------------------------------------
    # Core simulation step (1.0 ms biophysical time)
    # -----------------------------------------------------------------------

    def simulate_step(
        self,
        external_current: Optional[np.ndarray] = None,
        compute_full_metrics: bool = True,
    ) -> Optional[BioMetrics]:
        t_start = time.perf_counter()
        self.step += 1
        t_s = (self.step * self.step_ms) / 1000.0

        # Auto-wake from sleep consolidation cycle
        if self._sleep_remaining > 0:
            self._sleep_remaining -= 1
            if self._sleep_remaining == 0:
                self.apply_preset(self._pre_sleep_preset)

        I = np.full(self.n, self._tonic_drive, dtype=np.float32)
        if external_current is not None:
            k = min(len(external_current), self.n)
            I[:k] += np.asarray(external_current[:k], dtype=np.float32)

        # ---- Thalamic & oscillatory drive ----
        r = self._rhythms
        w_delta = 0.5 * (1.0 + math.sin(2.0 * math.pi * 1.8 * t_s))
        w_theta = 0.5 * (1.0 + math.sin(2.0 * math.pi * 6.0 * t_s))
        w_alpha = 0.5 * (1.0 + math.sin(2.0 * math.pi * 10.2 * t_s))
        w_beta = 0.5 * (1.0 + math.sin(2.0 * math.pi * 20.0 * t_s))
        w_gamma = 0.5 * (1.0 + math.sin(2.0 * math.pi * 42.0 * t_s))
        # Theta-gamma nesting modulation (gamma amplitude boosted on theta trough/peak)
        theta_gate = 0.65 + 0.70 * w_theta

        # Thalamus gets muted if lesioned
        thal_intact = "thalamus" not in self._lesioned_lobes
        thal_level = (
            r["delta"] * w_delta
            + r["theta"] * w_theta
            + r["alpha"] * w_alpha
            + r["beta"] * w_beta
            + r["gamma"] * w_gamma * theta_gate
        )
        if thal_intact:
            t0 = N_CORTICAL
            I[t0:t0 + N_THAL_EXC] += r["alpha"] * w_alpha * 1.4 + r["delta"] * w_delta * 1.0 + 1.5
            I[t0 + N_THAL_EXC:t0 + N_THALAMUS] += 2.0 + r["alpha"] * (1.0 - w_alpha) * 1.2
            # TC relay spikes drive cortex
            tc_spikes = self.spikes[t0:t0 + N_THAL_EXC].astype(np.float32)
            if tc_spikes.any():
                I[:N_CORTICAL] += (self.W_thal_cortex.T @ tc_spikes) * 1.8
            # Laminar-targeted thalamocortical rhythms
            I[:N_CORTICAL] += (
                r["delta"] * (w_delta - 0.5) * 1.15
                + r["theta"] * (w_theta - 0.5) * 1.05
                + r["alpha"] * (w_alpha - 0.5) * 1.15
                + r["beta"] * (w_beta - 0.5) * 0.90
                + r["gamma"] * (w_gamma - 0.5) * theta_gate * 0.85
            )
            # NREM sharp-wave ripples during sleep replay
            if self._sleep_remaining > 0 and w_delta > 0.82 and (self.step % 7 == 0):
                I[self._layer_masks["L4"]] += 6.5

        # Cerebellar tonic + granule feedback
        if "cerebellum" not in self._lesioned_lobes:
            c0 = N_CORTICAL + N_THALAMUS
            I[c0:] += 2.0 + self._rng.randn(N_CEREBELLUM).astype(np.float32) * 2.0
            cb_spikes = self.spikes[c0:c0 + N_CEREB_EXC].astype(np.float32)
            if cb_spikes.any():
                I[:N_CORTICAL] += (self.W_cereb_cortex.T @ cb_spikes) * 0.8

        # ---- Active TMS / optogenetic stimuli ----
        next_stimuli = []
        for stim in self._stimuli:
            if stim["remaining"] <= 0:
                continue
            amp = stim["amplitude"]
            if stim["frequency_hz"] > 0:
                elapsed = stim["total"] - stim["remaining"]
                amp *= 0.5 * (1.0 + math.sin(2.0 * math.pi * stim["frequency_hz"] * elapsed / 1000.0))
            mask = np.ones(self.n, dtype=bool) if stim["target"] == "all" else self._lobe_masks[stim["target"]]
            if stim["layer"] != "ALL":
                mask = mask & self._layer_masks[stim["layer"]]
            I[mask] += amp
            stim["remaining"] -= 1
            if stim["remaining"] > 0:
                next_stimuli.append(stim)
        self._stimuli = next_stimuli

        # ---- Delayed corticocortical spike arrival (zero stale bits!) ----
        arrived_exc = np.zeros(N_CORTICAL, dtype=np.float32)
        arrived_inh = np.zeros(N_CORTICAL, dtype=np.float32)
        for ca in range(N_COLUMNS):
            sa = self._col_slices[ca]
            exc_a = self.exc_mask_cortical[sa]
            for cb in range(N_COLUMNS):
                d = int(self._col_delays[ca, cb])
                slot = (self._ring_ptr - d) % self._delay_ring_len
                s_col = self._spike_ring[slot, sa]
                if not s_col.any():
                    continue
                sb = self._col_slices[cb]
                W_block = self.W_cortical[sa, sb]
                s_e = s_col[exc_a]
                if s_e.any():
                    arrived_exc[sb] += s_e @ W_block[exc_a]
                if ca == cb:
                    s_i = s_col[~exc_a]
                    if s_i.any():
                        arrived_inh[sb] += s_i @ (-W_block[~exc_a])

        # ---- AMPA / NMDA / GABA_A conductances ----
        self._g_ampa *= math.exp(-self.step_ms / 3.0)
        self._g_nmda *= math.exp(-self.step_ms / 80.0)
        self._g_gaba *= math.exp(-self.step_ms / 8.0)

        self._g_ampa += arrived_exc * (0.28 * self._receptors["ampa"])
        self._g_nmda += arrived_exc * (0.045 * self._receptors["nmda"])
        self._g_gaba += arrived_inh * (0.48 * self._receptors["gaba"])
        np.clip(self._g_ampa, 0.0, 6.0, out=self._g_ampa)
        np.clip(self._g_nmda, 0.0, 3.0, out=self._g_nmda)
        np.clip(self._g_gaba, 0.0, 8.0, out=self._g_gaba)

        vc = np.clip(self.v[:N_CORTICAL], -90.0, 40.0)
        # Jahr-Stevens Mg2+ voltage-dependent NMDA block ([Mg2+] = 1.0 mM)
        mg_block = 1.0 / (1.0 + (1.0 / 3.57) * np.exp(-0.062 * vc))
        i_ampa = self._g_ampa * (0.0 - vc) * 0.09
        i_nmda = self._g_nmda * mg_block * (0.0 - vc) * 0.04
        i_gaba = self._g_gaba * (-70.0 - vc) * 0.22
        I[:N_CORTICAL] += i_ampa + i_nmda + i_gaba

        # ---- L5 apical vs basal predictive coding (all 10 columns) ----
        for col in range(N_COLUMNS):
            base = col * NEURONS_PER_COLUMN
            nb = ((col + 1) % N_COLUMNS) * NEURONS_PER_COLUMN
            l4_rate = float(self.firing_rates[base + 30:base + 50].mean()) * 1000.0
            l23_fb = float(self.firing_rates[nb + 6:nb + 30].mean()) * 1000.0
            self._basal_input[base + 50:base + 80] = l4_rate
            self._apical_input[base + 50:base + 80] = l23_fb
            I[base + 50:base + 80] += np.clip((l23_fb - l4_rate) * 0.12, -2.5, 2.5)

        # ---- Stochastic background noise modulated by norepinephrine & serotonin ----
        noise_scale = self._noise_base * (0.7 + 0.65 * self._norepinephrine + 0.25 * self._serotonin)
        # Acetylcholine improves cortical signal-to-noise ratio slightly
        noise_scale *= (1.12 - 0.22 * self._acetylcholine)
        I[:N_CORTICAL] += self._rng.randn(N_CORTICAL).astype(np.float32) * noise_scale

        # ---- Virtual lesions clamp voltage & silence output ----
        lesion_mask = np.zeros(self.n, dtype=bool)
        for lobe in self._lesioned_lobes:
            lesion_mask |= self._lobe_masks[lobe]
        if lesion_mask.any():
            I[lesion_mask] = 0.0
            self.v[lesion_mask] = -72.0

        # ---- Izhikevich integration (2 × 0.5 ms substeps = 1 ms) ----
        fired = np.zeros(self.n, dtype=bool)
        for _ in range(self._substeps):
            v_clamped = np.clip(self.v, -110.0, 35.0)
            dv = (0.04 * v_clamped * v_clamped + 5.0 * v_clamped + 140.0 - self.u + I) * self.dt
            du = (self.a * (self.b * v_clamped - self.u)) * self.dt
            self.v = np.clip(self.v + dv, -110.0, 45.0)
            self.u = np.clip(self.u + du, -50.0, 120.0)
            if lesion_mask.any():
                self.v[lesion_mask] = -72.0
            sp = self.v >= 30.0
            if sp.any():
                fired |= sp
                self.v[sp] = self.c[sp]
                self.u[sp] += self.d[sp]

        self.spikes = fired
        if fired.any():
            self.spike_times[fired] = float(self.step)

        # Record cortical spikes into delay ring and advance pointer
        cortical_fired = fired[:N_CORTICAL]
        self._spike_ring[self._ring_ptr] = cortical_fired.astype(np.float32)
        self._ring_ptr = (self._ring_ptr + 1) % self._delay_ring_len

        # Update firing rates (EMA in spikes/ms)
        self.firing_rates += self._rate_alpha * (fired.astype(np.float32) - self.firing_rates)

        # ---- Criticality branching ratio sigma ----
        n_fired = int(cortical_fired.sum())
        if self._prev_spike_count > 0:
            self._branching_ratios.append(min(3.5, n_fired / self._prev_spike_count))
            if len(self._branching_ratios) > 200:
                self._branching_ratios = self._branching_ratios[-200:]
        self._prev_spike_count = n_fired

        self._spike_count_window.append(n_fired)
        if len(self._spike_count_window) > 256:
            self._spike_count_window = self._spike_count_window[-256:]

        # ---- Update LFP / EEG ring buffers ----
        # Proxy LFP combines synaptic current dipole + instantaneous population activity
        lfp_val = float(
            (self._g_ampa.mean() + self._g_nmda.mean() * 0.5 - self._g_gaba.mean() * 0.4) * 2.0
            + (n_fired / N_CORTICAL) * 4.0
        )
        if thal_intact:
            lfp_val += 0.35 * (
                r["delta"] * (w_delta - 0.5) * 0.16
                + r["theta"] * (w_theta - 0.5) * 0.14
                + r["alpha"] * (w_alpha - 0.5) * 0.14
                + r["beta"] * (w_beta - 0.5) * 0.11
                + r["gamma"] * (w_gamma - 0.5) * theta_gate * 0.10
            )
        self._lfp_ring[self._lfp_ptr] = lfp_val
        self._lfp_ptr = (self._lfp_ptr + 1) % self.psd_window
        self._lfp_filled = min(self.psd_window, self._lfp_filled + 1)

        col_lfp = np.empty(N_COLUMNS, dtype=np.float32)
        for col in range(N_COLUMNS):
            sl = self._col_slices[col]
            raw = float(self._g_ampa[sl].mean() - 0.35 * self._g_gaba[sl].mean() + 0.04 * cortical_fired[sl].sum())
            self._col_lfp_smooth[col] = 0.72 * self._col_lfp_smooth[col] + 0.28 * raw
            col_lfp[col] = self._col_lfp_smooth[col]
        self._col_lfp_ring[self._col_lfp_ptr] = col_lfp
        self._col_lfp_ptr = (self._col_lfp_ptr + 1) % self._col_lfp_ring.shape[0]
        self._col_lfp_filled = min(self._col_lfp_ring.shape[0], self._col_lfp_filled + 1)

        # ---- Neuromodulators, STDP (tri-factor), homeostasis, structural plasticity ----
        self._update_neuromodulators(cortical_fired)
        self._update_stdp(cortical_fired)
        if self.step % 5 == 0:
            self._homeostatic_scale()
        if self.step > self.prune_start and self.step % 20 == 0:
            self._structural_plasticity(cortical_fired)

        self._update_spike_arcs(cortical_fired)

        if not compute_full_metrics:
            return None

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return self._compute_metrics(cortical_fired, I, thal_level, i_ampa, i_gaba, elapsed_ms)

    # -----------------------------------------------------------------------
    # Neuromodulators & plasticity (strict Dale's Law)
    # -----------------------------------------------------------------------

    def _update_neuromodulators(self, cortical_fired: np.ndarray) -> None:
        expected = self.target_rate / 1000.0
        actual = float(cortical_fired.mean())
        delta = actual - expected

        if self._clamps["dopamine"] is None:
            da_target = 0.5 + 0.35 * math.tanh(delta * 40.0) + self._external_mod["dopamine"]
            self._dopamine = float(np.clip(0.92 * self._dopamine + 0.08 * da_target, 0.05, 1.0))
        if self._clamps["acetylcholine"] is None:
            novelty = abs(delta) * 30.0
            ach_target = 0.45 + 0.25 * math.tanh(novelty) + self._external_mod["acetylcholine"]
            self._acetylcholine = float(np.clip(0.94 * self._acetylcholine + 0.06 * ach_target, 0.05, 1.0))
        if self._clamps["norepinephrine"] is None:
            arousal = actual / max(expected * 2.5, 1e-4)
            ne_target = 0.28 + 0.35 * math.tanh(arousal - 0.5) + self._external_mod["norepinephrine"]
            self._norepinephrine = float(np.clip(0.93 * self._norepinephrine + 0.07 * ne_target, 0.05, 1.0))
        if self._clamps["serotonin"] is None:
            stability = 1.0 - min(1.0, abs(delta) * 50.0)
            ht_target = 0.40 + 0.25 * stability + self._external_mod["serotonin"]
            self._serotonin = float(np.clip(0.96 * self._serotonin + 0.04 * ht_target, 0.05, 1.0))

    def _update_stdp(self, cortical_fired: np.ndarray) -> None:
        """Tri-factor dopamine-gated STDP with eligibility traces and strict Dale's law."""
        ach_sharp = 0.65 + 0.7 * self._acetylcholine
        tau_p = self.tau_plus / ach_sharp
        tau_m = self.tau_minus / ach_sharp

        self.stdp_trace_pre *= math.exp(-self.step_ms / tau_p)
        self.stdp_trace_post *= math.exp(-self.step_ms / tau_m)
        fired_f = cortical_fired.astype(np.float32)
        self.stdp_trace_pre += fired_f * self.a_plus
        self.stdp_trace_post += fired_f * self.a_minus

        # Decay eligibility traces
        self._eligibility *= math.exp(-self.step_ms / 150.0)

        # Accumulate Hebbian pair coincidences only on excitatory presynaptic neurons
        fired_idx = np.flatnonzero(cortical_fired)
        if fired_idx.size > 0:
            da_gate = 0.3 + 1.4 * self._dopamine
            sleep_boost = 1.8 if self._sleep_remaining > 0 else 1.0
            lr = 0.08 * da_gate * sleep_boost
            exc_pre = self.exc_mask_cortical
            # Sample up to 32 active spikes per step for bounded latency
            sample = fired_idx[:32]
            for post in sample:
                col_s = (int(post) // NEURONS_PER_COLUMN) * NEURONS_PER_COLUMN
                col_e = col_s + NEURONS_PER_COLUMN
                mask_e = exc_pre[col_s:col_e]
                dw = self.stdp_trace_pre[col_s:col_e][mask_e] * lr
                self._eligibility[col_s:col_e, post][mask_e] += dw
            for pre in sample:
                if not exc_pre[pre]:
                    continue
                col_s = (int(pre) // NEURONS_PER_COLUMN) * NEURONS_PER_COLUMN
                col_e = col_s + NEURONS_PER_COLUMN
                self._eligibility[pre, col_s:col_e] -= self.stdp_trace_post[col_s:col_e] * (lr * 0.95)

            # Apply gated weight update every 4 ms to existing synapses, preserving Dale's law
            if self.step % 4 == 0:
                delta_da = (self._dopamine - 0.35) * 0.5
                present = self.W_cortical[exc_pre] > 0.0
                if present.any():
                    updated = self.W_cortical[exc_pre] + self._eligibility[exc_pre] * delta_da * present
                    self.W_cortical[exc_pre] = np.clip(updated, 0.0, 0.85)
                # Ensure inhibitory weights stay strictly <= 0 (Dale's law)
                self.W_cortical[self.inh_mask_cortical] = np.clip(
                    self.W_cortical[self.inh_mask_cortical], -1.8, 0.0
                )
                np.fill_diagonal(self.W_cortical, 0.0)

    def _homeostatic_scale(self) -> None:
        """Multiplicative synaptic scaling per column to hold target firing rate."""
        target = self.target_rate / 1000.0
        for col in range(N_COLUMNS):
            sl = self._col_slices[col]
            if LOBE_MAP[col] in self._lesioned_lobes:
                continue
            mean_rate = float(self.firing_rates[sl].mean())
            if mean_rate > 1e-6:
                ratio = float(np.clip((target / mean_rate) ** 0.03, 0.992, 1.008))
                exc_rows = self.exc_mask_cortical[sl]
                block = self.W_cortical[sl]
                block[exc_rows] = np.clip(block[exc_rows] * ratio, 0.0, 0.85)

    def _structural_plasticity(self, cortical_fired: np.ndarray) -> None:
        """Prune ultra-weak synapses and sprout new weak Hebbian excitatory synapses."""
        exc_rows = self.exc_mask_cortical
        weak = (self.W_cortical[exc_rows] > 0.0) & (self.W_cortical[exc_rows] < self.prune_threshold)
        n_pruned = int(weak.sum())
        if n_pruned > 0:
            self.W_cortical[exc_rows] = np.where(weak, 0.0, self.W_cortical[exc_rows])
            self._pruned_count += n_pruned

        # Synaptogenesis: connect co-active excitatory neurons that lack a synapse
        active_exc = np.flatnonzero(cortical_fired & exc_rows)
        if active_exc.size >= 2 and self.synaptogenesis_rate > 0:
            sprouted = 0
            for _ in range(self.synaptogenesis_rate):
                i = int(active_exc[self._rng.randint(0, active_exc.size)])
                j = int(active_exc[self._rng.randint(0, active_exc.size)])
                if i != j and self.W_cortical[i, j] == 0.0:
                    self.W_cortical[i, j] = 0.035
                    sprouted += 1
            self._synaptogenesis_count += sprouted

    def _update_spike_arcs(self, cortical_fired: np.ndarray) -> None:
        idx = np.flatnonzero(cortical_fired)
        if idx.size < 2:
            return
        sample = idx[:8]
        for k in range(len(sample) - 1):
            pre, post = int(sample[k]), int(sample[k + 1])
            w = float(self.W_cortical[pre, post])
            if abs(w) > 0.04:
                self._spike_arcs_buf.append({
                    "from": self._positions[pre].tolist(),
                    "to": self._positions[post].tolist(),
                    "weight": w,
                    "step": self.step,
                })
        if len(self._spike_arcs_buf) > 24:
            self._spike_arcs_buf = self._spike_arcs_buf[-24:]

    # -----------------------------------------------------------------------
    # Spectral analysis (0.49 Hz resolution), PAC, LZC, Synchrony
    # -----------------------------------------------------------------------

    def _get_ordered_lfp(self) -> np.ndarray:
        if self._lfp_filled < self.psd_window:
            return self._lfp_ring[:self._lfp_filled].copy()
        return np.roll(self._lfp_ring, -self._lfp_ptr).copy()

    def _update_spectral_metrics(self) -> None:
        sig = self._get_ordered_lfp().astype(np.float64)
        if sig.size < 64:
            return
        sig -= sig.mean()
        window = np.hanning(sig.size)
        sig_w = sig * window
        n_fft = self.psd_window  # zero-pad up to 2048 -> 0.488 Hz bin width
        spec = np.fft.rfft(sig_w, n=n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=self.step_ms / 1000.0)
        power = (np.abs(spec) ** 2) / max(float(np.sum(window ** 2)), 1e-12)

        def bp(lo: float, hi: float) -> float:
            m = (freqs >= lo) & (freqs < hi)
            return float(power[m].sum()) if m.any() else 0.0

        raw_bands = {
            "delta": bp(0.5, 4.0),
            "theta": bp(4.0, 8.0),
            "alpha": bp(8.0, 13.0),
            "beta": bp(13.0, 30.0),
            "gamma": bp(30.0, 80.0),
        }
        total = sum(raw_bands.values()) + 1e-12
        self._last_bands = {k: safe_float(v / total) for k, v in raw_bands.items()}

        # Downsampled PSD (0..80 Hz, 80 bins at 1 Hz) for UI chart
        out_f, out_p = [], []
        for hz in range(1, 81):
            m = (freqs >= hz - 0.5) & (freqs < hz + 0.5)
            out_f.append(float(hz))
            out_p.append(safe_float(power[m].mean() if m.any() else 0.0))
        self._last_psd_freqs = out_f
        self._last_psd_power = out_p

        # Theta-Gamma Phase-Amplitude Coupling (mean vector length proxy via FFT bandpass)
        if sig.size >= 256:
            theta_spec = spec.copy()
            theta_spec[(freqs < 4.0) | (freqs >= 8.0)] = 0.0
            gamma_spec = spec.copy()
            gamma_spec[(freqs < 30.0) | (freqs >= 80.0)] = 0.0
            # Analytic signal via doubling positive frequencies
            n_full = n_fft
            theta_a = np.fft.ifft(theta_spec * 2.0, n=n_full)[:sig.size]
            gamma_a = np.fft.ifft(gamma_spec * 2.0, n=n_full)[:sig.size]
            amp_g = np.abs(gamma_a)
            denom = float(amp_g.sum()) + 1e-12
            if denom > 1e-9:
                phase_t = np.angle(theta_a)
                mvl = abs(complex(np.sum(amp_g * np.exp(1j * phase_t)))) / denom
                self._last_pac = safe_float(min(1.0, mvl * 2.0))

        # Lempel-Ziv complexity on median-binarized recent spike-count trace
        if len(self._spike_count_window) >= 64:
            arr = np.array(self._spike_count_window[-200:], dtype=np.float32)
            bits = arr > np.median(arr)
            self._last_lzc = _lempel_ziv_complexity(bits)

        # 10x10 functional synchrony matrix (Pearson correlation of column LFP history)
        if self._col_lfp_filled >= 32:
            if self._col_lfp_filled < self._col_lfp_ring.shape[0]:
                mat = self._col_lfp_ring[:self._col_lfp_filled]
            else:
                mat = np.roll(self._col_lfp_ring, -self._col_lfp_ptr, axis=0)
            mat_c = mat - mat.mean(axis=0, keepdims=True)
            norms = np.linalg.norm(mat_c, axis=0, keepdims=True)
            safe_norms = np.where(norms > 1e-8, norms, 1.0)
            corr = (mat_c.T @ mat_c) / (safe_norms.T @ safe_norms)
            corr = np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0)
            corr = np.clip((corr + 1.0) * 0.5, 0.0, 1.0)
            np.fill_diagonal(corr, 1.0)
            self._last_sync = [[safe_float(v, ndigits=3) for v in row] for row in corr]

    def _detect_brain_state(self, bands: dict) -> str:
        if self._sleep_remaining > 0 or (bands["delta"] > 0.34 and self._acetylcholine < 0.35):
            return "consolidating"
        if self._receptors["gaba"] < 0.45 and float(self.firing_rates[:N_CORTICAL].mean()) * 1000.0 > 35.0:
            return "hyperexcitable"
        if bands["gamma"] + bands["beta"] > 0.52 and self._norepinephrine > 0.4:
            return "active"
        if bands["theta"] > 0.24 and bands["gamma"] > 0.16:
            return "creative"
        if bands["alpha"] > 0.26:
            return "resting"
        return "active" if float(self.firing_rates[:N_CORTICAL].mean()) * 1000.0 > 12.0 else "resting"

    # -----------------------------------------------------------------------
    # Metrics compilation
    # -----------------------------------------------------------------------

    def _compute_metrics(
        self,
        cortical_fired: np.ndarray,
        currents: np.ndarray,
        thal_level: float,
        i_ampa: np.ndarray,
        i_gaba: np.ndarray,
        elapsed_ms: float,
    ) -> BioMetrics:
        m = BioMetrics(step=self.step)
        if self.step % 4 == 0 or not self._last_psd_freqs:
            self._update_spectral_metrics()

        exc_W = self.W_cortical[self.exc_mask_cortical]
        pos_mask = exc_W > 0
        m.synaptic_weight = safe_float(exc_W[pos_mask].mean()) if pos_mask.any() else 0.0

        rates_hz = self.firing_rates[:N_CORTICAL] * 1000.0
        exc_rates_hz = rates_hz[self.exc_mask_cortical]
        r_mean = float(exc_rates_hz.mean())
        r_std = float(exc_rates_hz.std())
        m.mean_firing_rate = safe_float(rates_hz.mean())
        m.mastery = safe_float(min(1.0, (r_mean / (r_std + 1e-4)) * 0.35)) if r_mean > 0 else 0.0

        expected_rate = self.target_rate / 1000.0
        actual_rate = float(cortical_fired.mean())
        m.delta = safe_float(actual_rate - expected_rate)
        m.dopamine = safe_float(self._dopamine)
        m.acetylcholine = safe_float(self._acetylcholine)
        m.norepinephrine = safe_float(self._norepinephrine)
        m.serotonin = safe_float(self._serotonin)
        m.sparsity = safe_float(1.0 - actual_rate)
        m.active_fraction = safe_float(actual_rate)
        m.spike_count = int(cortical_fired.sum())

        n_groups = 6
        g_size = N_CORTICAL // n_groups
        m.dendritic_signal = [safe_float(rates_hz[g * g_size:(g + 1) * g_size].mean()) for g in range(n_groups)]
        m.homeostatic_norms = [
            safe_float(np.linalg.norm(self.W_cortical[g * g_size:(g + 1) * g_size]) / math.sqrt(g_size))
            for g in range(n_groups)
        ]
        m.bypass_ratios = [
            safe_float(float(np.abs(self.W_cortical[g * g_size:(g + 1) * g_size]).mean()) /
                       (float(np.abs(self.W_cortical[g * g_size:(g + 1) * g_size]).mean()) + 0.05))
            for g in range(n_groups)
        ]

        # Place cells drift toward cluster centroid
        for label in range(3):
            mk = self._place_labels == label
            center = self._place_positions[mk].mean(axis=0)
            self._place_positions[mk] += 0.008 * (center - self._place_positions[mk])
            self._place_positions[mk] += self._rng.randn(int(mk.sum()), 2) * 0.015
        m.place_x = [safe_float(v, ndigits=3) for v in self._place_positions[:, 0]]
        m.place_y = [safe_float(v, ndigits=3) for v in self._place_positions[:, 1]]
        m.place_labels = self._place_labels.tolist()

        self._attention_focus = float(np.clip(0.95 * self._attention_focus + 0.05 * self._acetylcholine, 0.05, 0.98))
        m.attention_focus = safe_float(self._attention_focus)
        m.attractor_variance = safe_float(np.var(self._spike_count_window[-24:])) if len(self._spike_count_window) >= 5 else 0.0
        cv = r_std / max(r_mean, 1e-4)
        m.certainty = safe_float(np.clip(1.0 / (1.0 + cv), 0.05, 0.95))
        self._habit_strength = float(np.clip(self._habit_strength + 0.0015 * abs(m.delta), 0.0, 1.0))
        m.habit_strength = safe_float(self._habit_strength)
        m.plasticity = safe_float(np.clip(0.2 + 0.8 * self._acetylcholine * (0.5 + self._dopamine), 0.1, 1.0))
        m.synapse_density = safe_float(pos_mask.sum() / max(1, exc_W.size))

        # Cortical stability (cosine similarity vs initial excitatory weights, throttled)
        if self.step % 10 == 0 or not hasattr(self, "_cached_stability"):
            w_now = self.W_cortical[self.exc_mask_cortical].ravel()
            w_ini = self._initial_W_cortical[self.exc_mask_cortical].ravel()
            denom = float(np.linalg.norm(w_now) * np.linalg.norm(w_ini)) + 1e-10
            self._cached_stability = safe_float(np.clip(float(np.dot(w_now, w_ini)) / denom, 0.0, 1.0))
        m.cortical_stability = self._cached_stability

        # Working memory primacy-recency profile modulated by recent spikes
        pos_idx = np.arange(7, dtype=np.float32)
        base_wm = 0.5 * (np.exp(-0.3 * pos_idx) + np.exp(-0.3 * (6.0 - pos_idx)))
        if len(self._spike_count_window) >= 7:
            recent = np.array(self._spike_count_window[-7:], dtype=np.float32)
            recent = recent / (recent.max() + 1.0)
            m.wm_profile = [safe_float(v, ndigits=3) for v in (0.65 * base_wm + 0.35 * recent)]
        else:
            m.wm_profile = [safe_float(v, ndigits=3) for v in base_wm]

        pain = 1.0 if abs(m.delta) > 0.03 else 0.0
        m.pain_triggered = pain
        self._pain_events.append(pain)
        if len(self._pain_events) > 100:
            self._pain_events = self._pain_events[-100:]
        m.pain_rate = safe_float(np.mean(self._pain_events[-50:]))

        if len(self._rate_history) >= 2:
            old_r = self._rate_history[0]
            if np.std(old_r) > 1e-6 and np.std(exc_rates_hz) > 1e-6:
                corr = float(np.corrcoef(old_r, exc_rates_hz)[0, 1])
                m.memory_retention = safe_float(np.clip(corr, 0.0, 1.0))
            else:
                m.memory_retention = 0.5
        else:
            m.memory_retention = 1.0
        if self.step % 25 == 0:
            self._rate_history.append(exc_rates_hz.copy())
            if len(self._rate_history) > 12:
                self._rate_history = self._rate_history[-12:]

        rf = self.firing_rates[:N_CORTICAL] + 1e-8
        rn = rf / rf.sum()
        m.population_diversity = safe_float(-float((rn * np.log(rn)).sum()) / math.log(N_CORTICAL))

        noise_lvl = float(np.std(currents[:N_CORTICAL]))
        m.noise_benefit = safe_float(np.clip(1.0 - abs(noise_lvl - 4.0) / 5.0, 0.0, 1.0))

        diffs = []
        for c in range(N_COLUMNS - 1):
            r1 = self.firing_rates[self._col_slices[c]]
            r2 = self.firing_rates[self._col_slices[c + 1]]
            cs = float(np.dot(r1, r2)) / (float(np.linalg.norm(r1) * np.linalg.norm(r2)) + 1e-10)
            diffs.append(1.0 - abs(cs))
        m.column_differentiation = safe_float(np.mean(diffs))

        lobe_rates = {}
        for lobe in ALL_LOBES:
            lobe_rates[lobe] = safe_float(float(self.firing_rates[self._lobe_masks[lobe]].mean()) * 1000.0, ndigits=2)
        m.lobe_rates = lobe_rates

        spec_vals = [lobe_rates[k] + 0.1 for k in ("frontal", "parietal", "temporal", "occipital")]
        s_tot = sum(spec_vals)
        m.specialisation = [safe_float(v / s_tot, ndigits=3) for v in spec_vals]
        m.specialisation_entropy = safe_float(-sum(p * math.log(p + 1e-10) for p in m.specialisation))

        # Compact normalized neuron activities (250 subsampled cortical neurons for smooth 3D viz)
        max_r = float(self.firing_rates[:N_CORTICAL].max()) + 1e-5
        norm_act = np.clip(self.firing_rates[:N_CORTICAL] / max_r, 0.0, 1.0)
        norm_act[cortical_fired] = 1.0
        m.neuron_activities = [safe_float(v, ndigits=2) for v in norm_act[::4]]

        fired_idx = np.flatnonzero(cortical_fired)
        m.spike_raster_ids = [int(i) for i in np.flatnonzero(self.spikes)[:180]]
        pairs = []
        if fired_idx.size > 1:
            sub = fired_idx[:10]
            for i in sub:
                for j in sub:
                    if i != j and abs(self.W_cortical[i, j]) > 0.08:
                        pairs.append([int(i), int(j), safe_float(abs(self.W_cortical[i, j]), ndigits=2)])
                        if len(pairs) >= 18:
                            break
                if len(pairs) >= 18:
                    break
        m.spike_pairs = pairs

        m.oscillation_bands = dict(self._last_bands)
        self._brain_state = self._detect_brain_state(self._last_bands)
        m.brain_state = self._brain_state
        m.thalamic_input = safe_float(thal_level, ndigits=3)
        m.neuromodulator_levels = {
            "dopamine": m.dopamine,
            "acetylcholine": m.acetylcholine,
            "norepinephrine": m.norepinephrine,
            "serotonin": m.serotonin,
        }
        m.column_sync = self._last_sync

        l5_mask = self._layer_masks["L5"][:N_CORTICAL]
        m.apical_error = safe_float(np.abs(self._apical_input[l5_mask] - self._basal_input[l5_mask]).mean(), ndigits=3)
        cons_drive = self._last_bands.get("delta", 0.0) * (1.8 if self._sleep_remaining > 0 else 1.0)
        self._consolidation_score = float(np.clip(0.96 * self._consolidation_score + 0.04 * cons_drive, 0.0, 1.0))
        m.consolidation_score = safe_float(self._consolidation_score, ndigits=3)

        m.lzc_complexity = safe_float(self._last_lzc, ndigits=3)
        m.criticality_sigma = safe_float(np.mean(self._branching_ratios[-80:]) if self._branching_ratios else 1.0, ndigits=3)
        m.theta_gamma_pac = safe_float(self._last_pac, ndigits=3)
        e_curr = float(np.abs(i_ampa).mean()) + 1e-6
        i_curr = float(np.abs(i_gaba).mean()) + 1e-6
        m.ei_ratio = safe_float(np.clip(e_curr / i_curr, 0.05, 10.0), ndigits=3)

        m.eeg_channels = [safe_float(v, ndigits=3) for v in self._col_lfp_smooth]
        m.psd_freqs = self._last_psd_freqs
        m.psd_power = self._last_psd_power
        m.laminar_rates = {
            ly: safe_float(float(self.firing_rates[mk].mean()) * 1000.0, ndigits=2)
            for ly, mk in self._layer_masks.items()
        }
        m.lesioned_lobes = sorted(self._lesioned_lobes)
        m.active_stimuli = [
            {"target": s["target"], "layer": s["layer"], "amplitude": s["amplitude"], "remaining": s["remaining"]}
            for s in self._stimuli
        ]
        m.synaptogenesis_count = int(self._synaptogenesis_count)
        m.pruned_count = int(self._pruned_count)
        m.preset_name = self._preset_name
        m.sleep_remaining = int(self._sleep_remaining)
        m.sim_time_ms = float(self.step * self.step_ms)
        m.step_time_ms = safe_float(elapsed_ms, ndigits=2)
        m.receptor_gains = dict(self._receptors)
        m.spike_arcs = list(self._spike_arcs_buf[-10:])
        # Keep WS frames lean; full 1,090 coordinates are served via /api/bio/positions
        m.brain_positions = []
        return m

    # -----------------------------------------------------------------------
    # Public helpers
    # -----------------------------------------------------------------------

    def get_state(self) -> dict:
        return {
            "step": self.step,
            "n_neurons": self.n,
            "n_exc": self.n_exc,
            "n_inh": self.n_inh,
            "preset_name": self._preset_name,
            "brain_state": self._brain_state,
            "sleep_remaining": self._sleep_remaining,
            "lesioned_lobes": sorted(self._lesioned_lobes),
            "neuromodulators": {
                "dopamine": safe_float(self._dopamine, ndigits=3),
                "acetylcholine": safe_float(self._acetylcholine, ndigits=3),
                "norepinephrine": safe_float(self._norepinephrine, ndigits=3),
                "serotonin": safe_float(self._serotonin, ndigits=3),
            },
            "clamps": dict(self._clamps),
            "receptor_gains": dict(self._receptors),
            "presets": {k: {"label": v["label"], "description": v["description"]} for k, v in BIO_PRESETS.items()},
        }

    def get_brain_positions(self) -> list:
        """Return 3D positions & metadata for all 1,090 neurons."""
        out = []
        for i in range(self.n):
            p = self._positions[i]
            out.append({
                "id": i,
                "x": safe_float(p[0], ndigits=3),
                "y": safe_float(p[1], ndigits=3),
                "z": safe_float(p[2], ndigits=3),
                "lobe": self.lobe_names[i],
                "layer": self.layer_names[i],
                "exc": bool(self.is_exc[i]),
                "active": bool(self.spikes[i]),
            })
        return out

    def get_spike_arcs(self) -> list:
        return list(self._spike_arcs_buf)

    def encode_text_to_current(self, token_ids: list, embedding_dim: int = 100) -> np.ndarray:
        """Rate-code token IDs into L4/L2-3 cortical sensory currents."""
        current = np.zeros(self.n, dtype=np.float32)
        if not token_ids:
            return current
        for pos, tid in enumerate(token_ids[:32]):
            col = (int(tid) + pos) % N_COLUMNS
            base = col * NEURONS_PER_COLUMN + 30  # sensory input into L4
            span = 12
            phase = (int(tid) * 0.37)
            for j in range(span):
                idx = base + ((int(tid) + j) % 20)
                current[idx] += 2.6 * (0.6 + 0.4 * math.sin(phase + j * 0.5))
        np.clip(current, 0.0, 14.0, out=current)
        return current
