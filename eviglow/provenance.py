"""Dataset provenance verification, pinned benchmark loading, and split manifests."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io as scio
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

NGUYEN_REPO_URL = "https://github.com/thng4165/Drug-Repurposing"
NGUYEN_COMMIT_SHA = "0f974f01a6d4a4747e671635c4f0d66e054534b8"
NGUYEN_COMMIT_DATE = "2026-01-09T15:02:18Z"
RAW_BASE_URL = f"https://raw.githubusercontent.com/thng4165/Drug-Repurposing/{NGUYEN_COMMIT_SHA}/"
PINNED_CHEMINFO_REL_PATH = "CuratedDataset/oMat-MechDB/Pre_datasets/chemInfo_DrugBank.RData"
PINNED_CHEMINFO_SHA256 = "a4dd4a4351da65f2fbe94c3d2f861823e910830c69f3f33e0cf63cbc890d43f9"

PINNED_DATASETS: dict[str, dict[str, Any]] = {
    "Fdataset": {
        "rel_path": "Datasets/MatlabDataFiles/Fdataset.mat",
        "sha256": "898804861457e1f2c5b888164b422ce459b17aa2ab41f0122a746cfae29f30c7",
        "n_diseases": 313,
        "n_drugs": 593,
        "n_positives": 1933,
        "similarity_provenance": "Fdataset.mat single-similarity release: disease=disease_PhS (phenotype), drug=drug_ChemS (chemical structure); non-indication provenance verified against Datasets/DescriptionData.md and HGIMCdata/Fdataset_ms.mat.",
    },
    "Cdataset": {
        "rel_path": "Datasets/MatlabDataFiles/Cdataset.mat",
        "sha256": "0d7b7159057447844f3312f08945028cb2934e086e55ffb29fbe4630ed2e6dba",
        "n_diseases": 409,
        "n_drugs": 663,
        "n_positives": 2532,
        "similarity_provenance": "Cdataset.mat single-similarity release: disease=disease_PhS (phenotype), drug=drug_ChemS (chemical structure); 2,532 associations verified in both Cdataset.mat and Cdata_asso.RData (paper Table 1 misprints 2,352).",
    },
    "LRSSL": {
        "rel_path": "Datasets/MatlabDataFiles/LRSSL.mat",
        "sha256": "f782b176652c03ebebe3ac3a25137bf7ee6aa351a3deceae35f13a4ebf5cb451",
        "aux_archive_rel_path": "Codes/DRDM_main/dataset/LRSSL.7z",
        "aux_archive_sha256": "a877662c1c17c1120737ffeba24f8f3cccfd6dfb4a924bc2b5d3e556b1b00377",
        "n_diseases": 681,
        "n_drugs": 763,
        "n_positives": 3051,
        "similarity_provenance": "LRSSL.mat single-similarity release: disease=lrssl_simmat_dg.txt (MeSH disease similarity), drug=lrssl_simmat_dc_chemical.txt (chemical similarity); aligned headers verified against byte-identical LRSSL.mat in LRSSL.7z.",
    },
}

DEFAULT_MONDO_OBO = Path("/Users/wajdi.dhifli/Desktop/GitHub/BioHyperGLOW/ontology/mondo-v2026-11-03.obo")
PINNED_MONDO_SHA256 = "b5a3d848578694601dffb1c2866798d4f6f4b4a12c315030c4d4c62ffe4e7e22"


@dataclass(frozen=True)
class BenchmarkDataset:
    """Immutable verified container for a drug-disease benchmark dataset."""

    name: str
    didr: np.ndarray  # shape (n_diseases, n_drugs), uint8 {0, 1}
    disease_sim: np.ndarray  # shape (n_diseases, n_diseases), float64
    drug_sim: np.ndarray  # shape (n_drugs, n_drugs), float64
    disease_ids: list[str]
    disease_names: list[str]
    drug_ids: list[str]
    drug_names: list[str]
    provenance: dict[str, Any]

    @property
    def n_diseases(self) -> int:
        return int(self.didr.shape[0])

    @property
    def n_drugs(self) -> int:
        return int(self.didr.shape[1])


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_verified_download(rel_path: str, expected_sha256: str, dest_path: Path) -> Path:
    """Download an upstream file if missing and verify its exact SHA-256 hash."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        actual = file_sha256(dest_path)
        if actual == expected_sha256:
            return dest_path
        raise ValueError(f"Checksum mismatch on existing file {dest_path}: got {actual}, expected {expected_sha256}")

    url = RAW_BASE_URL + urllib.request.quote(rel_path)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=60) as resp:
        raw = resp.read()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Checksum mismatch on download {url}: got {actual}, expected {expected_sha256}")
    tmp_path.write_bytes(raw)
    tmp_path.replace(dest_path)
    return dest_path


def verify_mondo_obo(obo_path: Path = DEFAULT_MONDO_OBO, expected_sha256: str = PINNED_MONDO_SHA256) -> dict[str, Any]:
    """Verify the pinned MONDO OBO ontology file exists and matches its SHA-256 checksum."""
    if not obo_path.exists():
        raise FileNotFoundError(f"Pinned MONDO OBO file not found: {obo_path}")
    actual = file_sha256(obo_path)
    if actual != expected_sha256:
        raise ValueError(f"MONDO checksum mismatch for {obo_path}: got {actual}, expected {expected_sha256}")
    return {
        "path": str(obo_path),
        "bytes": int(obo_path.stat().st_size),
        "sha256": actual,
        "release": "v2026-11-03",
    }


def _extract_lrssl_headers(archive_path: Path, mat_didr: np.ndarray, mat_disease: np.ndarray, mat_drug: np.ndarray) -> tuple[list[str], list[str], list[str]]:
    """Extract and alignment-verify MeSH IDs and entity names from LRSSL.7z."""
    with tempfile.TemporaryDirectory(prefix="lrssl_hdr_") as tmpdir:
        subprocess.check_call(["bsdtar", "-xf", str(archive_path), "-C", tmpdir])
        root = Path(tmpdir) / "LRSSL"
        bundled_mat = scio.loadmat(root / "LRSSL.mat")
        if file_sha256(root / "LRSSL.mat") != PINNED_DATASETS["LRSSL"]["sha256"]:
            raise ValueError("Bundled LRSSL.mat inside LRSSL.7z does not match pinned LRSSL.mat SHA-256")
        dg = pd.read_csv(root / "lrssl_simmat_dg.txt", sep="\t", index_col=0)
        dgc = pd.read_csv(root / "lrssl_admat_dgc.txt", sep="\t", index_col=0)
        dc_chem = pd.read_csv(root / "lrssl_simmat_dc_chemical.txt", sep="\t", index_col=0)
        if np.max(np.abs(mat_disease - dg.to_numpy(dtype=np.float64))) > 1e-12:
            raise ValueError("LRSSL disease similarity matrix differs from lrssl_simmat_dg.txt")
        if np.max(np.abs(mat_didr.astype(np.float64) - dgc.to_numpy(dtype=np.float64).T)) > 0.0:
            raise ValueError("LRSSL didr matrix differs from transposed lrssl_admat_dgc.txt")
        if np.max(np.abs(mat_drug - dc_chem.to_numpy(dtype=np.float64))) > 1e-12:
            raise ValueError("LRSSL drug matrix differs from lrssl_simmat_dc_chemical.txt")
        if list(dc_chem.index) != list(dgc.index):
            raise ValueError("LRSSL drug index ordering mismatch between dc_chemical and dgc")
        del bundled_mat
        disease_ids = [str(x).strip() for x in dg.index]
        disease_names = [str(x).strip() for x in dgc.columns]
        drug_names = [str(x).strip() for x in dc_chem.index]
        return disease_ids, disease_names, drug_names


def load_benchmark_dataset(name: str, data_dir: Path, verify_mondo: bool = True) -> BenchmarkDataset:
    """Download (if needed), SHA-256 verify, and load a pinned Nguyen benchmark dataset."""
    if name not in PINNED_DATASETS:
        raise ValueError(f"Unsupported dataset {name!r}; expected one of {sorted(PINNED_DATASETS)}")
    spec = PINNED_DATASETS[name]
    raw_dir = data_dir / "raw" / NGUYEN_COMMIT_SHA
    mat_path = ensure_verified_download(spec["rel_path"], spec["sha256"], raw_dir / Path(spec["rel_path"]).name)
    mat = scio.loadmat(mat_path)

    didr = np.asarray(mat["didr"], dtype=np.uint8)
    disease_sim = np.asarray(mat["disease"], dtype=np.float64)
    drug_sim = np.asarray(mat["drug"], dtype=np.float64)

    if didr.shape != (spec["n_diseases"], spec["n_drugs"]):
        raise ValueError(f"{name} shape mismatch: got {didr.shape}")
    if int(didr.sum()) != spec["n_positives"]:
        raise ValueError(f"{name} positive count mismatch: got {int(didr.sum())}, expected {spec['n_positives']}")
    if not (np.isfinite(disease_sim).all() and np.isfinite(drug_sim).all()):
        raise ValueError(f"{name} contains non-finite similarity values")
    if np.max(np.abs(disease_sim - disease_sim.T)) > 1e-12 or np.max(np.abs(drug_sim - drug_sim.T)) > 1e-12:
        raise ValueError(f"{name} similarity matrices must be symmetric")

    aux_prov: dict[str, Any] = {}
    if name in ("Fdataset", "Cdataset"):
        disease_ids = [x.item() if isinstance(x, np.ndarray) else str(x) for x in mat["Wdname"].reshape(-1)]
        disease_ids = [str(x).strip() for x in disease_ids]
        drug_ids = [x.item() if isinstance(x, np.ndarray) else str(x) for x in mat["Wrname"].reshape(-1)]
        drug_ids = [str(x).strip() for x in drug_ids]
        disease_names = list(disease_ids)
        drug_names = list(drug_ids)
    else:
        arch_path = ensure_verified_download(
            spec["aux_archive_rel_path"],
            spec["aux_archive_sha256"],
            raw_dir / Path(spec["aux_archive_rel_path"]).name,
        )
        disease_ids, disease_names, drug_names = _extract_lrssl_headers(arch_path, didr, disease_sim, drug_sim)
        drug_ids = list(drug_names)
        aux_prov = {
            "aux_archive_rel_path": spec["aux_archive_rel_path"],
            "aux_archive_sha256": spec["aux_archive_sha256"],
            "aux_archive_local_path": str(arch_path),
        }

    prov: dict[str, Any] = {
        "dataset": name,
        "repo_url": NGUYEN_REPO_URL,
        "commit_sha": NGUYEN_COMMIT_SHA,
        "commit_date": NGUYEN_COMMIT_DATE,
        "source_rel_path": spec["rel_path"],
        "source_url": RAW_BASE_URL + spec["rel_path"],
        "local_path": str(mat_path),
        "sha256": spec["sha256"],
        "shape_diseases_x_drugs": [int(didr.shape[0]), int(didr.shape[1])],
        "positives": int(didr.sum()),
        "negatives": int(didr.size - didr.sum()),
        "similarity_provenance": spec["similarity_provenance"],
        "entity_order_preserved": True,
        "disease_id_sample_first5": disease_ids[:5],
        "drug_id_sample_first5": drug_ids[:5],
        **aux_prov,
    }
    if verify_mondo:
        prov["mondo"] = verify_mondo_obo()

    return BenchmarkDataset(
        name=name,
        didr=didr,
        disease_sim=disease_sim,
        drug_sim=drug_sim,
        disease_ids=disease_ids,
        disease_names=disease_names,
        drug_ids=drug_ids,
        drug_names=drug_names,
        provenance=prov,
    )


def build_table_a_splits(Y: np.ndarray, n_folds: int = 10, seed: int = 2026) -> dict[str, Any]:
    """Build deterministic stratified 10-fold full-matrix split matching Nguyen's all-entry partition.

    All 1s and 0s in `Y` (`n_diseases x n_drugs`) are flattened row-major and assigned to folds
    `0..n_folds-1` using `StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)`.
    """
    y_flat = Y.reshape(-1).astype(np.int64)
    indices = np.arange(y_flat.size, dtype=np.int64)
    fold_of_flat = np.full(y_flat.size, -1, dtype=np.int32)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold_idx, (_, test_idx) in enumerate(skf.split(indices, y_flat)):
        fold_of_flat[test_idx] = fold_idx
    if np.any(fold_of_flat < 0):
        raise RuntimeError("Some matrix entries were unassigned during 10-fold splitting")
    return {
        "protocol": "Table_A_full_candidate_10fold",
        "n_folds": int(n_folds),
        "seed": int(seed),
        "shape": [int(Y.shape[0]), int(Y.shape[1])],
        "fold_matrix": fold_of_flat.reshape(Y.shape),
    }


def extract_fold_pairs(Y: np.ndarray, fold_matrix: np.ndarray, test_fold: int) -> dict[str, np.ndarray]:
    """Extract non-overlapping (train_pairs, test_pairs) for one outer fold as (N, 2) row/col indices."""
    n_dis, n_drg = Y.shape
    rr, cc = np.meshgrid(np.arange(n_dis, dtype=np.int32), np.arange(n_drg, dtype=np.int32), indexing="ij")
    test_mask = fold_matrix == test_fold
    train_mask = ~test_mask
    if np.any(train_mask & test_mask):
        raise AssertionError("Train/test overlap detected")

    train_pairs = np.stack([rr[train_mask], cc[train_mask]], axis=1)
    train_labels = Y[train_mask].astype(np.int64)
    test_pairs = np.stack([rr[test_mask], cc[test_mask]], axis=1)
    test_labels = Y[test_mask].astype(np.int64)
    return {
        "train_pairs": train_pairs,
        "train_labels": train_labels,
        "test_pairs": test_pairs,
        "test_labels": test_labels,
        "train_mask": train_mask,
        "test_mask": test_mask,
    }


def stratified_holdout_split(pairs: np.ndarray, labels: np.ndarray, val_fraction: float = 0.20, seed: int = 2026) -> dict[str, np.ndarray]:
    """Split training pairs into strictly disjoint stratified Tune_Train and Tune_Val partitions."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(sss.split(pairs, labels))
    return {
        "tune_train_pairs": pairs[train_idx],
        "tune_train_labels": labels[train_idx],
        "tune_val_pairs": pairs[val_idx],
        "tune_val_labels": labels[val_idx],
    }


def stratified_kfold_pairs(pairs: np.ndarray, labels: np.ndarray, n_splits: int = 3, seed: int = 2026) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return list of `(train_idx, holdout_idx)` index arrays for stratified inner cross-fitting."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in skf.split(pairs, labels)]


def save_split_manifest(path: Path, dataset: BenchmarkDataset, split_info: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    """Persist immutable JSON + NPZ split manifest with fold counts and provenance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fold_mat = split_info["fold_matrix"]
    fold_summary = []
    for f in range(split_info["n_folds"]):
        mask = fold_mat == f
        fold_summary.append({
            "fold": int(f),
            "test_pairs": int(mask.sum()),
            "test_positives": int(dataset.didr[mask].sum()),
            "test_negatives": int(mask.sum() - dataset.didr[mask].sum()),
        })
    npz_path = path.with_suffix(".npz")
    np.savez_compressed(npz_path, fold_matrix=fold_mat, didr=dataset.didr)
    payload = {
        "dataset": dataset.provenance,
        "protocol": split_info["protocol"],
        "n_folds": split_info["n_folds"],
        "seed": split_info["seed"],
        "shape": split_info["shape"],
        "fold_matrix_npz": str(npz_path),
        "fold_matrix_sha256": file_sha256(npz_path),
        "fold_summary": fold_summary,
    }
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def resolve_drug_names_pinned(
    drug_ids: list[str],
    data_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve DrugBank IDs through pinned upstream `chemInfo_DrugBank.RData`.

    Returns `(records, summary)` keeping unresolved DrugBank IDs explicit (`drug_name=None`,
    `status="unresolved_explicit"`) alongside full source SHA-256 provenance.
    """
    raw_dir = data_dir / "raw" / NGUYEN_COMMIT_SHA
    rdata_path = ensure_verified_download(PINNED_CHEMINFO_REL_PATH, PINNED_CHEMINFO_SHA256, raw_dir / "chemInfo_DrugBank.RData")
    csv_path = raw_dir / "chemInfo_DrugBank_id_name.csv"

    if not csv_path.exists():
        rscript = shutil.which("Rscript")
        if rscript is None:
            raise RuntimeError("Rscript not found to extract pinned chemInfo_DrugBank.RData")
        r_expr = (
            f'load("{rdata_path}"); '
            'out <- data.frame('
            'DrugBankID=vapply(chemInfo_DrugBank$DrugBankID, function(x) paste(as.character(x), collapse=";"), character(1)), '
            'DrugName=vapply(chemInfo_DrugBank$DrugName, function(x) paste(as.character(x), collapse=";"), character(1)), '
            'stringsAsFactors=FALSE); '
            f'write.csv(unique(out), file="{csv_path}", row.names=FALSE)'
        )
        subprocess.run([rscript, "-e", r_expr], check=True)

    df = pd.read_csv(csv_path, dtype=str).dropna(subset=["DrugBankID", "DrugName"])
    id_to_names: dict[str, list[str]] = {}
    for db_id, name in zip(df["DrugBankID"].astype(str), df["DrugName"].astype(str)):
        k = db_id.strip()
        v = name.strip()
        if k and v:
            lst = id_to_names.setdefault(k, [])
            if v not in lst:
                lst.append(v)

    records: list[dict[str, Any]] = []
    n_resolved = 0
    n_ambiguous = 0
    n_unresolved = 0
    unresolved_ids: list[str] = []

    for idx, did in enumerate(drug_ids):
        cands = id_to_names.get(did, [])
        if len(cands) == 1:
            n_resolved += 1
            records.append({
                "drug_idx": int(idx),
                "drug_id": did,
                "drug_name": cands[0],
                "display_name": f"{cands[0]} ({did})",
                "status": "resolved_pinned_chemInfo_DrugBank",
                "candidate_names": cands,
            })
        elif len(cands) > 1:
            n_ambiguous += 1
            unresolved_ids.append(did)
            records.append({
                "drug_idx": int(idx),
                "drug_id": did,
                "drug_name": None,
                "display_name": f"Ambiguous {did}",
                "status": "ambiguous_explicit",
                "candidate_names": cands,
            })
        else:
            n_unresolved += 1
            unresolved_ids.append(did)
            records.append({
                "drug_idx": int(idx),
                "drug_id": did,
                "drug_name": None,
                "display_name": f"Unresolved {did}",
                "status": "unresolved_explicit",
                "candidate_names": [],
            })

    summary = {
        "total_drugs": int(len(drug_ids)),
        "resolved_unique": int(n_resolved),
        "ambiguous_explicit": int(n_ambiguous),
        "unresolved_explicit": int(n_unresolved),
        "unresolved_drug_ids": unresolved_ids,
        "source_rel_path": PINNED_CHEMINFO_REL_PATH,
        "source_url": RAW_BASE_URL + PINNED_CHEMINFO_REL_PATH,
        "source_rdata_sha256": PINNED_CHEMINFO_SHA256,
        "extracted_csv_path": str(csv_path),
        "extracted_csv_sha256": file_sha256(csv_path),
        "table_unique_ids": int(len(id_to_names)),
    }
    return records, summary


def collect_reproducibility_metadata(repo_root: Path) -> dict[str, Any]:
    """Capture package versions, PYTHONHASHSEED / Gensim determinism notes, and source file hashes."""
    import gensim
    import scipy
    import sklearn
    import torch

    code_hashes: dict[str, str] = {}
    for sub in ("eviglow", "tests"):
        d = repo_root / sub
        if d.exists():
            for p in sorted(d.glob("*.py")):
                code_hashes[str(p.relative_to(repo_root))] = file_sha256(p)

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "package_versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "gensim": gensim.__version__,
            "pandas": pd.__version__,
        },
        "randomness_settings": {
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "gensim_workers": 1,
            "reproducibility_caveat": (
                "Setting gensim workers=1 and seed ensures single-process deterministic execution only when "
                "PYTHONHASHSEED is also fixed at Python process startup; workers=1 + seed alone does not "
                "guarantee bitwise identity across independent processes if PYTHONHASHSEED is randomized."
            ),
        },
        "code_sha256": code_hashes,
    }
