"""MONDO OBO resolution, ontology-only Ward clustering, and matched group controls."""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

ORGANIZATIONAL_ROOTS = frozenset({
    "MONDO:0000001",
    "MONDO:0700096",
    "MONDO:7770006",
    "MONDO:7770007",
    "MONDO:7770008",
})

_BRACE_RE = re.compile(r"\{([^}]*)\}")


def _strip_obo_modifiers(raw: str) -> tuple[str, str]:
    """Return `(clean_identifier_or_value, raw_qualifier_string)` from an OBO line payload."""
    no_comment = raw.split("!", 1)[0].strip()
    qual = ""
    if "{" in no_comment:
        m = _BRACE_RE.search(no_comment)
        if m:
            qual = m.group(1).strip()
        clean = _BRACE_RE.sub("", no_comment).strip()
    else:
        clean = no_comment
    return clean, qual


def parse_mondo_obo(obo_path: Path) -> dict[str, Any]:
    """Parse active and obsolete MONDO terms with brace-safe `is_a` and raw `xref` provenance."""
    terms: dict[str, dict[str, Any]] = {}
    obsolete_terms: dict[str, dict[str, Any]] = {}
    parents: dict[str, list[str]] = defaultdict(list)

    by_xref: dict[str, dict[str, list[dict[str, str]]]] = {
        "OMIM": defaultdict(list),
        "MESH": defaultdict(list),
        "UMLS": defaultdict(list),
    }

    cur: dict[str, Any] | None = None

    def _finalize(entry: dict[str, Any] | None) -> None:
        if entry is None or not entry["id"] or not entry["id"].startswith("MONDO:"):
            return
        tid = entry["id"]
        if entry["obsolete"]:
            obsolete_terms[tid] = entry
            return
        terms[tid] = entry
        parents[tid].extend(entry["is_a"])
        for xr in entry["xrefs"]:
            prefix, sep, code = xr["id"].partition(":")
            if sep and prefix in by_xref:
                by_xref[prefix][code].append({
                    "mondo_id": tid,
                    "mondo_name": entry["name"] or "",
                    "raw_xref": xr["raw"],
                    "qualifier": xr["qualifier"],
                })

    with obo_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "[Term]":
                _finalize(cur)
                cur = {"id": None, "name": None, "obsolete": False, "is_a": [], "xrefs": []}
            elif line == "[Typedef]":
                _finalize(cur)
                cur = None
            elif line == "" and cur is not None:
                _finalize(cur)
                cur = None
            elif cur is not None:
                if line.startswith("id: "):
                    cur["id"] = line[4:].strip()
                elif line.startswith("name: "):
                    cur["name"] = line[6:].strip()
                elif line == "is_obsolete: true":
                    cur["obsolete"] = True
                elif line.startswith("is_a: "):
                    clean_p, _ = _strip_obo_modifiers(line[6:])
                    if clean_p.startswith("MONDO:"):
                        cur["is_a"].append(clean_p)
                elif line.startswith("xref: "):
                    raw_payload = line[6:].strip()
                    clean_xr, qual = _strip_obo_modifiers(raw_payload)
                    xr_id = clean_xr.split(" ", 1)[0].strip()
                    cur["xrefs"].append({"id": xr_id, "qualifier": qual, "raw": raw_payload})
    _finalize(cur)

    return {
        "terms": terms,
        "obsolete_terms": obsolete_terms,
        "parents": dict(parents),
        "by_xref": {k: dict(v) for k, v in by_xref.items()},
    }


def resolve_diseases_to_mondo(
    dataset_name: str,
    disease_ids: list[str],
    disease_names: list[str],
    obo_data: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Map benchmark diseases to unique active MONDO concepts per approved Decisions D1 & D2."""
    by_xref = obo_data["by_xref"]
    records: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    qual_counts: Counter[str] = Counter()

    for idx, (did, dname) in enumerate(zip(disease_ids, disease_names)):
        if dataset_name in ("Fdataset", "Cdataset"):
            namespace = "OMIM"
            query_code = did[1:] if did.startswith("D") else did
        elif dataset_name == "LRSSL":
            namespace = "MESH"
            query_code = did
        else:
            raise ValueError(f"Unsupported dataset {dataset_name!r} for MONDO resolution")

        hits = by_xref[namespace].get(query_code, [])
        # Deduplicate hits by active mondo_id if multiple equivalent xrefs exist on the same term
        by_mid: dict[str, list[dict[str, str]]] = defaultdict(list)
        for h in hits:
            by_mid[h["mondo_id"]].append(h)

        if len(by_mid) == 1:
            mid = next(iter(by_mid))
            hlist = by_mid[mid]
            quals = [h["qualifier"] for h in hlist if h["qualifier"]]
            raw_xrefs = [h["raw_xref"] for h in hlist]
            is_eq_obsolete = any("MONDO:equivalentObsolete" in q for q in quals)
            qual_flag = "MONDO:equivalentObsolete" if is_eq_obsolete else ("MONDO:equivalentTo" if any("MONDO:equivalentTo" in q for q in quals) else "other_active_xref")
            status = "mapped"
            status_counts[status] += 1
            qual_counts[qual_flag] += 1
            records.append({
                "disease_idx": idx,
                "disease_id": did,
                "disease_name": dname,
                "namespace": namespace,
                "query_code": query_code,
                "status": status,
                "mondo_id": mid,
                "mondo_name": hlist[0]["mondo_name"],
                "provenance_flag": qual_flag,
                "raw_xrefs": raw_xrefs,
                "raw_qualifiers": quals,
            })
        elif len(by_mid) > 1:
            status = "ambiguous_fallback"
            status_counts[status] += 1
            records.append({
                "disease_idx": idx,
                "disease_id": did,
                "disease_name": dname,
                "namespace": namespace,
                "query_code": query_code,
                "status": status,
                "mondo_id": None,
                "mondo_name": None,
                "provenance_flag": "ambiguous_multiple_active_mondo",
                "candidate_mondo_ids": sorted(by_mid.keys()),
                "raw_xrefs": [h["raw_xref"] for h in hits],
                "raw_qualifiers": [h["qualifier"] for h in hits if h["qualifier"]],
            })
        else:
            status = "unmapped_fallback"
            status_counts[status] += 1
            records.append({
                "disease_idx": idx,
                "disease_id": did,
                "disease_name": dname,
                "namespace": namespace,
                "query_code": query_code,
                "status": status,
                "mondo_id": None,
                "mondo_name": None,
                "provenance_flag": "no_active_xref_match",
                "raw_xrefs": [],
                "raw_qualifiers": [],
            })

    summary = {
        "dataset": dataset_name,
        "total_diseases": len(disease_ids),
        "mapped_diseases": int(status_counts["mapped"]),
        "unmapped_fallback_diseases": int(status_counts["unmapped_fallback"]),
        "ambiguous_fallback_diseases": int(status_counts["ambiguous_fallback"]),
        "unique_mapped_mondo_concepts": len({r["mondo_id"] for r in records if r["mondo_id"]}),
        "qualifier_breakdown": dict(qual_counts),
    }
    return records, summary


def collect_ancestors_inclusive(mondo_id: str, parents: dict[str, list[str]]) -> set[str]:
    """Return active ancestor closure of `mondo_id` (including `mondo_id` itself)."""
    seen = {mondo_id}
    queue = deque([mondo_id])
    while queue:
        u = queue.popleft()
        for p in parents.get(u, ()):
            if p not in seen:
                seen.add(p)
                queue.append(p)
    return seen


def build_ontology_ward_groups(
    records: list[dict[str, Any]],
    obo_data: dict[str, Any],
    n_clusters: int = 32,
) -> dict[str, Any]:
    """Cluster unique mapped MONDO concepts via Ward on L2-normalized sqrt-IDF ancestors.

    Ancestors include each concept itself and exclude `ORGANIZATIONAL_ROOTS`. Any concept
    with zero non-root ancestors is explicitly routed to `unmapped_fallback` (empty-vector guard).
    Unmapped diseases follow Rule U2: retained in nodes/walks/evaluation, excluded from target sets.
    """
    parents = obo_data["parents"]
    unique_concepts = sorted({r["mondo_id"] for r in records if r["status"] == "mapped" and r["mondo_id"]})

    concept_ancestors: dict[str, list[str]] = {}
    empty_vector_concepts: list[str] = []
    for mid in unique_concepts:
        anc = sorted(collect_ancestors_inclusive(mid, parents) - ORGANIZATIONAL_ROOTS)
        if not anc:
            empty_vector_concepts.append(mid)
        else:
            concept_ancestors[mid] = anc

    # Update records explicitly if any concept had empty non-root ancestor vector
    empty_set = set(empty_vector_concepts)
    effective_concepts = [m for m in unique_concepts if m not in empty_set]
    if len(effective_concepts) < n_clusters:
        raise ValueError(f"Only {len(effective_concepts)} valid MONDO concepts < n_clusters={n_clusters}")

    vocab = sorted({a for anc in concept_ancestors.values() for a in anc})
    vocab_idx = {a: j for j, a in enumerate(vocab)}
    rows, cols = [], []
    for i, mid in enumerate(effective_concepts):
        for a in concept_ancestors[mid]:
            rows.append(i)
            cols.append(vocab_idx[a])
    X = csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(len(effective_concepts), len(vocab)))
    df = np.asarray(X.sum(axis=0)).ravel()
    idf = np.log((len(effective_concepts) + 1.0) / (df + 1.0)) + 1.0
    X_tfidf = normalize(X.multiply(np.sqrt(idf)).toarray(), norm="l2", axis=1)

    Z_link = linkage(X_tfidf, method="ward")
    raw_labels = cut_tree(Z_link, n_clusters=n_clusters).ravel()

    concept_to_group = {mid: int(lbl) for mid, lbl in zip(effective_concepts, raw_labels)}
    # Relabel cleanly 0..K-1 in deterministic sorted appearance order
    unique_lbls = sorted(set(concept_to_group.values()))
    if len(unique_lbls) != n_clusters:
        raise RuntimeError(f"cut_tree produced {len(unique_lbls)} clusters instead of {n_clusters}")

    concept_groups: list[list[str]] = [[] for _ in range(n_clusters)]
    for mid, g in concept_to_group.items():
        concept_groups[g].append(mid)

    disease_groups: list[list[int]] = [[] for _ in range(n_clusters)]
    disease_to_group: list[int | None] = []
    mapped_disease_indices: list[int] = []
    unmapped_disease_indices: list[int] = []

    updated_records = []
    for r in records:
        rec = dict(r)
        if rec["status"] == "mapped" and rec["mondo_id"] in concept_to_group:
            g = concept_to_group[rec["mondo_id"]]
            rec["ontology_group"] = g
            disease_groups[g].append(rec["disease_idx"])
            disease_to_group.append(g)
            mapped_disease_indices.append(rec["disease_idx"])
        else:
            if rec["mondo_id"] in empty_set:
                rec["status"] = "unmapped_fallback"
                rec["provenance_flag"] = "empty_nonroot_ancestors_fallback"
            rec["ontology_group"] = None
            disease_to_group.append(None)
            unmapped_disease_indices.append(rec["disease_idx"])
        updated_records.append(rec)

    if any(len(g) == 0 for g in disease_groups):
        raise RuntimeError("Ontology grouping produced an empty benchmark-disease group")

    concept_sizes = sorted([len(g) for g in concept_groups], reverse=True)
    benchmark_sizes = sorted([len(g) for g in disease_groups], reverse=True)

    return {
        "n_clusters": int(n_clusters),
        "concept_to_group": concept_to_group,
        "concept_groups": concept_groups,
        "disease_groups": [np.asarray(g, dtype=np.int64) for g in disease_groups],
        "disease_to_group": disease_to_group,
        "mapped_disease_indices": np.asarray(mapped_disease_indices, dtype=np.int64),
        "unmapped_disease_indices": np.asarray(unmapped_disease_indices, dtype=np.int64),
        "empty_vector_concepts": empty_vector_concepts,
        "records": updated_records,
        "stats": {
            "unique_mondo_concepts_clustered": len(effective_concepts),
            "empty_ancestor_concepts": len(empty_vector_concepts),
            "mapped_benchmark_diseases": len(mapped_disease_indices),
            "unmapped_benchmark_diseases": len(unmapped_disease_indices),
            "concept_group_sizes_summary": {
                "min": int(min(concept_sizes)),
                "median": float(np.median(concept_sizes)),
                "max": int(max(concept_sizes)),
                "singletons": int(sum(1 for s in concept_sizes if s == 1)),
            },
            "benchmark_group_sizes_summary": {
                "min": int(min(benchmark_sizes)),
                "median": float(np.median(benchmark_sizes)),
                "max": int(max(benchmark_sizes)),
                "singletons": int(sum(1 for s in benchmark_sizes if s == 1)),
            },
        },
    }


def build_shuffled_ontology_groups(ontology_grouping: dict[str, Any], seed: int) -> dict[str, Any]:
    """Shuffle group assignments at unique MONDO-concept level, preserving concept sizes and unmapped set."""
    c2g = ontology_grouping["concept_to_group"]
    concepts = sorted(c2g.keys())
    original_labels = np.array([c2g[m] for m in concepts], dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm_labels = rng.permutation(original_labels)
    shuffled_c2g = {m: int(lbl) for m, lbl in zip(concepts, perm_labels)}

    k = int(ontology_grouping["n_clusters"])
    concept_groups: list[list[str]] = [[] for _ in range(k)]
    for m, g in shuffled_c2g.items():
        concept_groups[g].append(m)

    disease_groups: list[list[int]] = [[] for _ in range(k)]
    disease_to_group: list[int | None] = []
    for rec in ontology_grouping["records"]:
        mid = rec["mondo_id"]
        if rec["ontology_group"] is not None and mid in shuffled_c2g:
            g = shuffled_c2g[mid]
            disease_groups[g].append(rec["disease_idx"])
            disease_to_group.append(g)
        else:
            disease_to_group.append(None)

    if any(len(g) == 0 for g in disease_groups):
        raise RuntimeError("Shuffled concept-level grouping unexpectedly created an empty benchmark group")

    concept_sizes = sorted([len(g) for g in concept_groups], reverse=True)
    benchmark_sizes = sorted([len(g) for g in disease_groups], reverse=True)
    return {
        "n_clusters": k,
        "seed": int(seed),
        "concept_to_group": shuffled_c2g,
        "concept_groups": concept_groups,
        "disease_groups": [np.asarray(g, dtype=np.int64) for g in disease_groups],
        "disease_to_group": disease_to_group,
        "mapped_disease_indices": ontology_grouping["mapped_disease_indices"],
        "unmapped_disease_indices": ontology_grouping["unmapped_disease_indices"],
        "stats": {
            "concept_group_sizes_summary": {
                "min": int(min(concept_sizes)),
                "median": float(np.median(concept_sizes)),
                "max": int(max(concept_sizes)),
                "singletons": int(sum(1 for s in concept_sizes if s == 1)),
            },
            "benchmark_group_sizes_summary": {
                "min": int(min(benchmark_sizes)),
                "median": float(np.median(benchmark_sizes)),
                "max": int(max(benchmark_sizes)),
                "singletons": int(sum(1 for s in benchmark_sizes if s == 1)),
            },
        },
    }


def build_similarity_cluster_groups(
    disease_sim: np.ndarray,
    mapped_disease_indices: np.ndarray,
    n_clusters: int = 32,
) -> dict[str, Any]:
    """Cluster the same mapped benchmark diseases via Ward on L2-normalized disease similarity rows."""
    S = 0.5 * (disease_sim + disease_sim.T)
    S = np.clip(S, 0.0, 1.0)
    sub = S[np.ix_(mapped_disease_indices, mapped_disease_indices)].copy()
    # Guard zero-norm rows cleanly (unlikely since diag=1, kept explicit)
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    X = sub / norms
    Z_link = linkage(X, method="ward")
    raw_labels = cut_tree(Z_link, n_clusters=n_clusters).ravel()

    disease_groups: list[list[int]] = [[] for _ in range(n_clusters)]
    disease_to_group: list[int | None] = [None] * disease_sim.shape[0]
    for d_idx, lbl in zip(mapped_disease_indices.tolist(), raw_labels.tolist()):
        g = int(lbl)
        disease_groups[g].append(int(d_idx))
        disease_to_group[int(d_idx)] = g

    if any(len(g) == 0 for g in disease_groups):
        raise RuntimeError("Similarity-cluster grouping produced an empty group")

    benchmark_sizes = sorted([len(g) for g in disease_groups], reverse=True)
    return {
        "n_clusters": int(n_clusters),
        "disease_groups": [np.asarray(g, dtype=np.int64) for g in disease_groups],
        "disease_to_group": disease_to_group,
        "mapped_disease_indices": mapped_disease_indices,
        "stats": {
            "mapped_benchmark_diseases": int(len(mapped_disease_indices)),
            "benchmark_group_sizes_summary": {
                "min": int(min(benchmark_sizes)),
                "median": float(np.median(benchmark_sizes)),
                "max": int(max(benchmark_sizes)),
                "singletons": int(sum(1 for s in benchmark_sizes if s == 1)),
            },
        },
    }
