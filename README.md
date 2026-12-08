# EviGLOW

**Interpretable additive drug–disease ranking with landmark-guided graph embeddings and closed-form kernel ridge evidence.**

EviGLOW pairs an additive graph evidence decoder (`EviGLOW-Base`) with a closed-form, availability-gated kernel ridge spectral correction. Every prediction decomposes additively into intercept, entity propensities, local analogues, neighborhood densities, three-edge relational paths, diffusion-landmark overlap, and a spectral increment whose underlying unclipped estimate splits linearly into signed drug and disease contributions.

## Installation

```bash
pip install eviglow
```

For local development:

```bash
git clone https://github.com/wajdidhifli/EviGLOW.git
cd EviGLOW
pip install -e ".[dev]"
```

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

## Reproducing the Paper Benchmarks (Split B, `seed=2027`)

Benchmark matrices (`Fdataset`, `Cdataset`, `LRSSL`) follow the single-similarity releases from [thng4165/Drug-Repurposing](https://github.com/thng4165/Drug-Repurposing) (pinned commit `0f974f01a6d4a4747e671635c4f0d66e054534b8`). Place the dataset files under `data/`.

1. **Full 10-fold Split B replication (`EviGLOW`, `EviGLOW-Base`, `OMC2`, spectral branch):**
   ```bash
   python -m eviglow.v6_replication --dataset Fdataset --split-seed 2027
   python -m eviglow.v6_replication --dataset Cdataset --split-seed 2027
   python -m eviglow.v6_replication --dataset LRSSL --split-seed 2027
   ```
2. **Matched Split B `DRDM` and `BNNR` baselines (and DRDM loss-exclusion sensitivity check):**
   ```bash
   python scripts/kbs_review_drdm_bnnr.py --device cpu --threads 4
   python scripts/kbs_review_drdm_excl_loss.py --device cpu --threads 4
   ```
3. **Split B ablations & interpretability checks:**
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
@article{dhifli2026eviglow,
  author  = {Dhifli, Wajdi and Assi, Ali and Karabadji, Nour Elislem and Elati, Mohamed},
  title   = {EviGLOW: Interpretable drug--disease ranking with landmark-guided graph embeddings and closed-form kernel ridge evidence},
  journal = {Knowledge-Based Systems},
  year    = {2026},
  note    = {Submitted}
}
```

## License

MIT License. See [LICENSE](LICENSE).
