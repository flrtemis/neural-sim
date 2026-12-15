"""
corpora.py — Curated built-in training corpora and sample datasets for live
Transformer training, continual-learning benchmarks, and cognitive dataset analysis.
"""

from __future__ import annotations

from typing import Dict

CORPORA: Dict[str, Dict[str, str]] = {
    "neuro_ai": {
        "title": "Neuroscience & AI Primer",
        "category": "science",
        "description": "Concise passages on cortical columns, spiking dynamics, attention, and plasticity.",
        "text": (
            "The mammalian neocortex organizes roughly six laminar layers into repeating vertical columns. "
            "Layer four receives feedforward sensory input from the thalamus, projects upward to layers two and three "
            "for lateral integration, and passes abstract representations down to layer five pyramidal neurons. "
            "Layer five neurons integrate bottom-up basal currents with top-down apical feedback from higher areas, "
            "computing a local prediction error whenever expectation diverges from sensory reality.\n\n"
            "Excitatory synapses release glutamate onto fast AMPA receptors and voltage-gated NMDA receptors. "
            "Magnesium ions block the NMDA channel at hyperpolarized potentials and expel when the postsynaptic "
            "membrane depolarizes, creating a biophysical coincidence detector for Hebbian learning. "
            "Inhibitory interneurons release GABA to sharpen timing, balance excitation, and sculpt gamma oscillations.\n\n"
            "Spike-timing-dependent plasticity adjusts synaptic efficacy according to the relative millisecond arrival "
            "of presynaptic and postsynaptic spikes. Neuromodulators gate this local rule: dopamine encodes reward "
            "prediction error, acetylcholine heightens sensory precision and plasticity sharpness, norepinephrine "
            "signals surprise and global arousal, and serotonin stabilizes long-horizon homeostatic balance.\n\n"
            "Transformer networks process sequences through stacked residual blocks combining multi-head self-attention "
            "and gated feedforward layers. Rotary position embeddings encode relative token distances directly inside "
            "query and key inner products. Low-rank adaptation updates compact factor matrices so a pretrained mind "
            "can specialize rapidly while elastic weight consolidation and experience replay protect prior memory.\n\n"
            "When a biological spiking network sits near criticality, its avalanche branching ratio hovers near one. "
            "Too little excitation yields silent subcritical decay; too much produces epileptic supercritical storms. "
            "At the critical edge, information propagates across the whole cortex with maximal dynamic range and "
            "theta-gamma cross-frequency coupling binds nested items inside active working memory.\n"
        ),
    },
    "shakespeare": {
        "title": "Shakespeare Soliloquies & Sonnets",
        "category": "literature",
        "description": "Classic rhythmic verse ideal for inspecting next-token structure and attention.",
        "text": (
            "Shall I compare thee to a summer's day?\n"
            "Thou art more lovely and more temperate:\n"
            "Rough winds do shake the darling buds of May,\n"
            "And summer's lease hath all too short a date:\n"
            "Sometime too hot the eye of heaven shines,\n"
            "And often is his gold complexion dimm'd;\n"
            "And every fair from fair sometime declines,\n"
            "By chance or nature's changing course untrimm'd;\n"
            "But thy eternal summer shall not fade,\n"
            "Nor lose possession of that fair thou owest;\n"
            "Nor shall Death brag thou wander'st in his shade,\n"
            "When in eternal lines to time thou growest:\n"
            "So long as men can breathe or eyes can see,\n"
            "So long lives this, and this gives life to thee.\n\n"
            "To be, or not to be, that is the question:\n"
            "Whether 'tis nobler in the mind to suffer\n"
            "The slings and arrows of outrageous fortune,\n"
            "Or to take arms against a sea of troubles,\n"
            "And by opposing end them. To die, to sleep;\n"
            "No more; and by a sleep to say we end\n"
            "The heart-ache and the thousand natural shocks\n"
            "That flesh is heir to: 'tis a consummation\n"
            "Devoutly to be wish'd. To die, to sleep;\n"
            "To sleep, perchance to dream: ay, there's the rub!\n\n"
            "All the world's a stage, and all the men and women merely players;\n"
            "They have their exits and their entrances,\n"
            "And one man in his time plays many parts.\n"
            "We are such stuff as dreams are made on,\n"
            "And our little life is rounded with a sleep.\n"
        ),
    },
    "python_code": {
        "title": "Python Algorithms & Code",
        "category": "code",
        "description": "Clean syntactic Python snippets highlighting indentation and bracket attention heads.",
        "text": (
            "def binary_search(items, target):\n"
            "    lo, hi = 0, len(items) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if items[mid] == target:\n"
            "            return mid\n"
            "        if items[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n\n"
            "def fibonacci(n):\n"
            "    a, b = 0, 1\n"
            "    result = []\n"
            "    for _ in range(n):\n"
            "        result.append(a)\n"
            "        a, b = b, a + b\n"
            "    return result\n\n"
            "def cosine_similarity(u, v):\n"
            "    dot = sum(x * y for x, y in zip(u, v))\n"
            "    nu = sum(x * x for x in u) ** 0.5\n"
            "    nv = sum(y * y for y in v) ** 0.5\n"
            "    return dot / (nu * nv) if nu > 0 and nv > 0 else 0.0\n\n"
            "def softmax(logits):\n"
            "    peak = max(logits)\n"
            "    exps = [pow(2.718281828, x - peak) for x in logits]\n"
            "    total = sum(exps)\n"
            "    return [e / total for e in exps]\n"
        ),
    },
    "pattern_grammar": {
        "title": "Structured Patterns & Arithmetic",
        "category": "reasoning",
        "description": "Regular symbolic sequences that produce fast loss convergence and crisp induction heads.",
        "text": (
            "alpha -> beta -> gamma -> delta -> alpha\n"
            "alpha -> beta -> gamma -> delta -> alpha\n"
            "signal: low -> wave: delta (2 Hz) -> state: sleep\n"
            "signal: mid -> wave: alpha (10 Hz) -> state: rest\n"
            "signal: high -> wave: gamma (40 Hz) -> state: flow\n"
            "sum(1, 2) = 3 | sum(2, 3) = 5 | sum(3, 4) = 7 | sum(4, 5) = 9\n"
            "sum(1, 3) = 4 | sum(2, 4) = 6 | sum(3, 5) = 8 | sum(4, 6) = 10\n"
            "sum(1, 4) = 5 | sum(2, 5) = 7 | sum(3, 6) = 9 | sum(5, 5) = 10\n"
            "pair(A, B) => B, A | pair(B, C) => C, B | pair(C, D) => D, C\n"
            "pair(X, Y) => Y, X | pair(Y, Z) => Z, Y | pair(M, N) => N, M\n"
            "alpha -> beta -> gamma -> delta -> alpha\n"
            "signal: low -> wave: delta (2 Hz) -> state: sleep\n"
            "signal: mid -> wave: alpha (10 Hz) -> state: rest\n"
            "signal: high -> wave: gamma (40 Hz) -> state: flow\n"
            "sum(1, 2) = 3 | sum(2, 3) = 5 | sum(3, 4) = 7 | sum(4, 5) = 9\n"
            "pair(A, B) => B, A | pair(B, C) => C, B | pair(C, D) => D, C\n"
        ),
    },
    "task_a_continual": {
        "title": "Continual Task A (Astronomy)",
        "category": "benchmark",
        "description": "Train Task A, snapshot EWC Fisher weights, then switch to Task B to measure forgetting.",
        "text": (
            "Orbit report: Mercury completes one solar orbit in eighty-eight days near intense radiation. "
            "Venus hides beneath thick sulfuric clouds spinning slowly in retrograde motion. "
            "Earth sustains liquid oceans shielded by a dipole magnetosphere and nitrogen atmosphere. "
            "Mars preserves ancient riverbeds across rust-colored basalt plains and polar water ice.\n"
            "Jupiter anchors the outer system with banded methane storms and four Galilean moons. "
            "Saturn gleams inside icy concentric rings sculpted by tiny shepherd satellites. "
            "Uranus tilts almost sideways on its axis while Neptune drives supersonic azure winds.\n"
            "Orbit report: Mercury, Venus, Earth, Mars form the rocky inner planets. "
            "Jupiter, Saturn, Uranus, Neptune form the giant outer worlds.\n"
        ),
    },
    "task_b_continual": {
        "title": "Continual Task B (Oceanography)",
        "category": "benchmark",
        "description": "Second domain for testing catastrophic forgetting vs. EWC + PCGrad + Replay protection.",
        "text": (
            "Depth log: The sunlit epipelagic zone nourishes drifting phytoplankton and coral reefs. "
            "Beneath two hundred meters lies the twilight mesopelagic zone where lanternfish migrate nightly. "
            "The midnight bathypelagic realm stays completely dark, cold, and pressurized above one hundred bars.\n"
            "Abyssal plains stretch across tectonic basins punctuated by glowing hydrothermal vents. "
            "Chemosynthetic microbes convert hydrogen sulfide into energy feeding giant crimson tube worms. "
            "Thermohaline currents circulate dense saline water around the globe across centuries.\n"
            "Depth log: sunlit zone, twilight zone, midnight zone, abyssal plain, hadal trench.\n"
        ),
    },
    "philosophy": {
        "title": "Philosophy of Mind & Logic",
        "category": "humanities",
        "description": "Reflective prose on perception, symbols, models, and understanding.",
        "text": (
            "Every map trades completeness for clarity. A model that predicts a world compresses regularities "
            "until noise falls away and structure stands in relief. Yet compressing a melody is not identical "
            "to feeling the sorrow of a minor chord, just as plotting atmospheric pressure is not feeling rain.\n\n"
            "To understand a symbol is to connect it reliably to perception, inference, and consequence. "
            "When two minds converse, neither transmits raw sensation; each emits structured perturbations "
            "that nudge the other's internal state toward a resonant interpretation.\n\n"
            "Doubt is the immune system of inquiry. A hypothesis earns trust not when it sounds grand, "
            "but when it risks falsification under crisp measurement and survives intact.\n"
        ),
    },
}

SAMPLE_DATASETS: Dict[str, Dict[str, str]] = {
    "eeg_sleep_study.csv": {
        "filename": "eeg_sleep_study.csv",
        "content_type": "text/csv",
        "description": "Multi-channel EEG band power, complexity, and vigilance scores across 18 epochs.",
        "content": (
            "epoch,stage,delta_hz,theta_hz,alpha_hz,beta_hz,gamma_hz,lzc,sigma,heart_rate,reaction_ms\n"
            "1,awake,0.08,0.12,0.42,0.26,0.12,0.68,0.99,68,245\n"
            "2,awake,0.07,0.11,0.40,0.29,0.13,0.71,1.01,70,238\n"
            "3,focus,0.05,0.10,0.21,0.38,0.26,0.79,1.03,74,205\n"
            "4,focus,0.04,0.12,0.18,0.36,0.30,0.82,1.02,75,198\n"
            "5,flow,0.05,0.18,0.19,0.28,0.30,0.84,1.00,72,190\n"
            "6,flow,0.04,0.19,0.17,0.27,0.33,0.85,1.01,71,188\n"
            "7,rest,0.12,0.16,0.48,0.16,0.08,0.61,0.97,64,270\n"
            "8,rest,0.15,0.19,0.45,0.14,0.07,0.58,0.96,62,285\n"
            "9,n1,0.24,0.34,0.24,0.12,0.06,0.52,0.94,59,390\n"
            "10,n2,0.39,0.28,0.18,0.11,0.04,0.44,0.91,56,520\n"
            "11,n3,0.62,0.18,0.09,0.07,0.04,0.31,0.85,53,780\n"
            "12,n3,0.68,0.15,0.08,0.06,0.03,0.29,0.83,52,810\n"
            "13,n3,0.64,0.17,0.09,0.06,0.04,0.32,0.86,53,760\n"
            "14,rem,0.14,0.41,0.13,0.12,0.20,0.74,0.99,66,440\n"
            "15,rem,0.12,0.44,0.11,0.11,0.22,0.76,1.01,67,430\n"
            "16,rem,0.13,0.39,0.14,0.13,0.21,0.73,1.00,65,450\n"
            "17,awake,0.09,0.14,0.41,0.24,0.12,0.66,0.98,66,252\n"
            "18,focus,0.05,0.11,0.20,0.35,0.29,0.80,1.02,73,202\n"
        ),
    },
    "neural_scaling.json": {
        "filename": "neural_scaling.json",
        "content_type": "application/json",
        "description": "Transformer training checkpoints comparing LoRA rank, SAM sharpness, and forgetting.",
        "content": (
            '[\n'
            '  {"run": "baseline", "step": 50, "params_k": 480, "lora_rank": 8, "loss": 3.42, "perplexity": 30.6, "sam_sharpness": 0.14, "forgetting": 0.02, "cka": 0.71},\n'
            '  {"run": "baseline", "step": 100, "params_k": 480, "lora_rank": 8, "loss": 2.18, "perplexity": 8.85, "sam_sharpness": 0.11, "forgetting": 0.09, "cka": 0.66},\n'
            '  {"run": "baseline", "step": 200, "params_k": 480, "lora_rank": 8, "loss": 1.34, "perplexity": 3.82, "sam_sharpness": 0.16, "forgetting": 0.24, "cka": 0.61},\n'
            '  {"run": "sam_ewc", "step": 50, "params_k": 480, "lora_rank": 8, "loss": 3.51, "perplexity": 33.4, "sam_sharpness": 0.06, "forgetting": 0.01, "cka": 0.74},\n'
            '  {"run": "sam_ewc", "step": 100, "params_k": 480, "lora_rank": 8, "loss": 2.09, "perplexity": 8.08, "sam_sharpness": 0.04, "forgetting": 0.03, "cka": 0.72},\n'
            '  {"run": "sam_ewc", "step": 200, "params_k": 480, "lora_rank": 8, "loss": 1.19, "perplexity": 3.29, "sam_sharpness": 0.03, "forgetting": 0.06, "cka": 0.70}\n'
            ']\n'
        ),
    },
}


def list_corpora() -> list[dict]:
    return [
        {
            "id": cid,
            "title": c["title"],
            "category": c["category"],
            "description": c["description"],
            "chars": len(c["text"]),
            "text": c["text"],
        }
        for cid, c in CORPORA.items()
    ]


def list_sample_datasets() -> list[dict]:
    return [
        {
            "filename": d["filename"],
            "content_type": d["content_type"],
            "description": d["description"],
            "bytes": len(d["content"].encode("utf-8")),
        }
        for d in SAMPLE_DATASETS.values()
    ]
