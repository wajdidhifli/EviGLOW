# EviGLOW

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

Some prebuilt `gensim==4.4.0` binaries (notably on macOS / Accelerate) suffer from a Cython BLAS ABI bug ([gensim#3665](https://github.com/piskvorky/gensim/issues/3665), fixed upstream in [gensim#3668](https://github.com/piskvorky/gensim/pull/3668)) that silently maps negative dot products to zero during Word2Vec warm-start training. Before training, verify your Gensim backend:

```bash
python -m eviglow.gensim_check
```

If the preflight fails, either install a Gensim build containing PR #3668 or build the isolated project-local overlay (requires Cython, setuptools, and a local C compiler; does not modify your global Python environment):

```bash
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

1. **Split A (`seed=2026`) base decoder** (required for the Split A development table, the Split A $\lambda$ selection in `kbs_review_constant_bonus.py`, and Split A Fold 1 anchor recovery in `kbs_review_interpretability.py`):
   ```bash
   python -m eviglow.v5_calibrated --dataset Fdataset
   python -m eviglow.v5_calibrated --dataset Cdataset
   python -m eviglow.v5_calibrated --dataset LRSSL
   ```
2. **Full 10-fold Split B (`seed=2027`) replication (`EviGLOW`, `EviGLOW-Base`, `OMC2`, spectral branch):**
   ```bash
   python -m eviglow.v6_replication --dataset Fdataset --split-seed 2027
   python -m eviglow.v6_replication --dataset Cdataset --split-seed 2027
   python -m eviglow.v6_replication --dataset LRSSL --split-seed 2027
   ```
3. **Matched Split B `DRDM` and `BNNR` baselines (plus DRDM loss-exclusion sensitivity check):**
   ```bash
   python scripts/kbs_review_drdm_bnnr.py --device cpu --threads 4
   python scripts/kbs_review_drdm_excl_loss.py --device cpu --threads 4
   ```
4. **Split B ablations & interpretability checks:**
   ```bash
   python scripts/kbs_review_cold_bonus.py
   python scripts/kbs_review_constant_bonus.py
   python scripts/kbs_review_landmark_ablation.py
   python scripts/kbs_review_interpretability.py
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
