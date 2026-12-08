# EviGLOW

[![PyPI version](https://img.shields.io/pypi/v/eviglow.svg)](https://pypi.org/project/eviglow/)
[![Python versions](https://img.shields.io/pypi/pyversions/eviglow.svg)](https://pypi.org/project/eviglow/)
[![GitHub tag](https://img.shields.io/github/v/tag/wajdidhifli/EviGLOW.svg)](https://github.com/wajdidhifli/EviGLOW/tags)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/wajdidhifli/EviGLOW/blob/main/LICENSE)

**Interpretable additive drug–disease ranking with landmark-guided graph embeddings and closed-form kernel ridge evidence.**

EviGLOW pairs an additive graph evidence decoder (`EviGLOW-Base`) with a closed-form, availability-gated kernel ridge spectral correction. Every prediction decomposes additively into intercept, entity propensities, local analogues, neighborhood densities, three-edge relational paths, diffusion-landmark overlap, and a spectral increment whose underlying unclipped estimate splits linearly into signed drug and disease contributions.

## Installation

```bash
pip install eviglow
```

For local development from GitHub:

```bash
git clone https://github.com/wajdidhifli/EviGLOW.git
cd EviGLOW
pip install -e ".[dev]"
```

### Gensim BLAS preflight (macOS / Apple Silicon)

Some prebuilt `gensim==4.4.0` binaries (notably on macOS / Accelerate) suffer from a Cython BLAS ABI bug ([gensim#3665](https://github.com/piskvorky/gensim/issues/3665); a fix is proposed in [gensim#3668](https://github.com/piskvorky/gensim/pull/3668)) that silently maps dot products of `-1.0` to `0.0` during Word2Vec warm-start training. Before training, verify your Gensim backend:

```bash
python -m eviglow.gensim_check
```

If the preflight fails, either install a Gensim build incorporating PR #3668 or build the isolated project-local overlay using [`scripts/build_gensim_fix.py`](https://github.com/wajdidhifli/EviGLOW/blob/main/scripts/build_gensim_fix.py) from the GitHub repository (not bundled in the PyPI wheel; requires Cython, setuptools, and a local C compiler, and does not modify your global Python environment):

```bash
# If installed from PyPI rather than a git clone, fetch the helper script first:
# mkdir -p scripts && curl -fsSL https://raw.githubusercontent.com/wajdidhifli/EviGLOW/main/scripts/build_gensim_fix.py -o scripts/build_gensim_fix.py
pip install cython
python scripts/build_gensim_fix.py
PYTHONPATH=.deps/gensim_sdotfix:. python -m eviglow.gensim_check
```

Then prefix training/reproduction commands with `PYTHONPATH=.deps/gensim_sdotfix:.`.

## Quickstart

```python
import numpy as np
from eviglow import EviGLOW

# Y_train: binary (n_diseases, n_drugs) matrix of known training indications
# disease_sim: symmetric (n_diseases, n_diseases) similarity matrix in [0, 1]
# drug_sim: symmetric (n_drugs, n_drugs) similarity matrix in [0, 1]
model = EviGLOW(seed=2026).fit(Y_train, disease_sim, drug_sim)

# Predict ranking scores for all candidate pairs or a subset of (disease_idx, drug_idx) pairs
score_matrix = model.predict()

# Inspect the exact additive logit breakdown and signed spectral entity terms for pair (d, r)
explanation = model.explain_pair(
    disease_idx=0,
    drug_idx=1,
    disease_names=disease_names,
    drug_names=drug_names,
    top_k=5,
)
print("Final logit:", explanation["final_logit"])
print("Additive components:", explanation["logit_components"])
print("Top landmarks:", explanation["top_landmarks"])
print("Top positive spectral terms:", explanation["top_positive_spectral_terms"])
```

Set `w_cold_tail=0.0` in `EviGLOW(...)` to run the **no-cold-bonus** variant (`L0 + 2X + 2.5 t(X)`).

## Reproducing the Paper Benchmarks (Split A & Split B)

### Prerequisites
- Benchmark matrices (`Fdataset`, `Cdataset`, `LRSSL`) follow the single-similarity releases from [thng4165/Drug-Repurposing](https://github.com/thng4165/Drug-Repurposing) (pinned commit `0f974f01a6d4a4747e671635c4f0d66e054534b8`). Place the downloaded dataset files under `data/`.
- Extracting the `LRSSL` archive requires **`bsdtar`** (pre-installed on macOS; install `libarchive-tools` on Debian/Ubuntu).

### Step-by-step commands

1. **Split A (`seed=2026`) base decoder** (required for the Split A development table, the Split A $\lambda$ selection in `scripts/constant_cold_offset.py`, and Split A Fold 1 anchor recovery in `scripts/interpretability_masking.py`):
   ```bash
   python -m eviglow.decoder --dataset Fdataset
   python -m eviglow.decoder --dataset Cdataset
   python -m eviglow.decoder --dataset LRSSL
   ```
2. **Full 10-fold Split B (`seed=2027`) replication (`EviGLOW`, `EviGLOW-Base`, `OMC2`, spectral branch):**
   ```bash
   python -m eviglow.benchmark --dataset Fdataset --split-seed 2027
   python -m eviglow.benchmark --dataset Cdataset --split-seed 2027
   python -m eviglow.benchmark --dataset LRSSL --split-seed 2027
   ```
3. **Matched Split B `DRDM` and `BNNR` baselines (plus DRDM loss-exclusion sensitivity check):**
   ```bash
   python scripts/run_baselines.py --device cpu --threads 4
   python scripts/drdm_loss_sensitivity.py --device cpu --threads 4
   ```
4. **Split B ablations & interpretability checks:**
   ```bash
   python scripts/cold_bonus_ablation.py
   python scripts/constant_cold_offset.py
   python scripts/landmark_ablation.py
   python scripts/interpretability_masking.py
   ```

## Tests

```bash
pytest
```

## Citation

If you use EviGLOW in your research, please cite:

```bibtex
@misc{dhifli2026eviglow,
  author = {Dhifli, Wajdi and Assi, Ali and Karabadji, Nour Elislem and Elati, Mohamed},
  title  = {EviGLOW: Interpretable drug--disease ranking with landmark-guided graph embeddings and closed-form kernel ridge evidence},
  year   = {2026},
  url    = {https://github.com/wajdidhifli/EviGLOW}
}
```

## License

MIT License. See [LICENSE](LICENSE).
