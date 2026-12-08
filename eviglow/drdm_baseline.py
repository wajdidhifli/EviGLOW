"""Pinned fold-isolated DRDM baseline from thng4165/Drug-Repurposing.

Pinned upstream commit:
    https://github.com/thng4165/Drug-Repurposing
    commit 0f974f01a6d4a4747e671635c4f0d66e054534b8
    files: Codes/DRDM_main/code/{model.py, loaderDR.py, mainDR.py}

Documented fold-isolation & PyTorch 2 compatibility fixes relative to upstream:
1. Fold-isolated `pos_weight`: Upstream `loaderDR.py` (lines 161-163) computed
   `pos_weight = (D*R - Y.sum()) / Y.sum()` on the full matrix including outer-test
   positives. Here `pos_weight` is computed strictly from the outer-training fold
   `(D*R - train_adj.sum()) / train_adj.sum()`, matching the exact 0/1 training batch
   label ratio without touching outer-test labels.
2. Zero outer-test peeking: Evaluation runs strictly once after the fixed 200 epochs
   (`model.eval()` with `torch.no_grad()`), matching upstream's final-epoch saving
   (`if epoch + 1 == args.epochs`) without per-epoch test-set evaluation.
3. PyTorch 2 compatibility: Replaced deprecated `torch.sparse.FloatTensor(...)` with
   `torch.sparse_coo_tensor(..., dtype=torch.float32)` and ensured label/index tensors
   are placed on `self.device`.
4. Exact upstream hyperparameters preserved: `epochs=200`, `batch_size=5120`, `lr=0.01`,
   `embedding_size=64`, `n_layers=2`, `weight_decay=1e-4`, `disease_TopK=4`, `drug_TopK=4`,
   `exp_coff=0.9`, `wd=0.6`, `wr=0.6`, `CyclicLR(base_lr=0.001, max_lr=0.01, step_size_up=20,
   mode="exp_range", gamma=0.995, cycle_momentum=False)`, `seed=10` (matching upstream trial 0:
   `setup_seed(i + 10)`).
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix, lil_matrix
from torch.optim.lr_scheduler import CyclicLR

DRDM_DEFAULTS: dict[str, Any] = {
    "epochs": 200,
    "batch_size": 5120,
    "lr": 0.01,
    "embedding_size": 64,
    "n_layers": 2,
    "weight_decay": 1e-4,
    "disease_TopK": 4,
    "drug_TopK": 4,
    "exp_coff": 0.9,
    "wd": 0.6,
    "wr": 0.6,
    "seed": 10,
}


def build_topk_sim_matrix(sim: np.ndarray, topk: int) -> np.ndarray:
    """Upstream `get_disease_sim_Matrix` / `get_drug_sim_Matrix` (exact row top-k, zero diagonal)."""
    n = sim.shape[0]
    out = np.zeros((n, n), dtype=np.float32)
    sim_f = np.asarray(sim, dtype=np.float64)
    k = min(int(topk), max(0, n - 1))
    for i in range(n):
        row = sim_f[i].copy()
        row[i] = -np.inf
        # Match upstream Python `sorted(..., reverse=True)` tie-breaking (stable descending)
        order = np.argsort(-row, kind="stable")[:k]
        out[i, order] = sim_f[i, order].astype(np.float32)
    return out


class DRDMModel(nn.Module):
    """Exact DRDM architecture from upstream `Codes/DRDM_main/code/model.py`."""

    def __init__(
        self,
        train_adj: np.ndarray,
        disease_adj: np.ndarray,
        drug_adj: np.ndarray,
        pos_weight: float,
        *,
        config: dict[str, Any],
        device: torch.device,
    ) -> None:
        super().__init__()
        self.interaction_matrix = coo_matrix(train_adj).astype(np.float32)
        self.disease_adj = disease_adj
        self.drug_adj = drug_adj
        self.device = device
        self.exp_coff = float(config["exp_coff"])
        self.n_diseases = int(self.interaction_matrix.shape[0])
        self.n_drugs = int(self.interaction_matrix.shape[1])
        self.Graph = self._get_sparse_graph()
        self.Graph2 = self._get_sparse_graph2()
        self.dropout = nn.Dropout(p=0.1, inplace=True)
        self.pos_weight = float(pos_weight)
        self.batch_size = int(config["batch_size"])
        self.latent_dim = int(config["embedding_size"])
        self.n_layers = int(config["n_layers"])
        self.disease_embedding = nn.Embedding(num_embeddings=self.n_diseases, embedding_dim=self.latent_dim)
        self.drug_embedding = nn.Embedding(num_embeddings=self.n_drugs, embedding_dim=self.latent_dim)
        self.wd = float(config["wd"])
        self.wr = float(config["wr"])

        self.gating_weightdb = nn.Parameter(torch.FloatTensor(1, self.latent_dim))
        nn.init.xavier_normal_(self.gating_weightdb.data)
        self.gating_weightd = nn.Parameter(torch.FloatTensor(self.latent_dim, self.latent_dim))
        nn.init.xavier_normal_(self.gating_weightd.data)
        self.gating_weightrb = nn.Parameter(torch.FloatTensor(1, self.latent_dim))
        nn.init.xavier_normal_(self.gating_weightrb.data)
        self.gating_weightr = nn.Parameter(torch.FloatTensor(self.latent_dim, self.latent_dim))
        nn.init.xavier_normal_(self.gating_weightr.data)

    def _convert_sp_mat_to_sp_tensor(self, X: sp.spmatrix) -> torch.Tensor:
        coo = X.tocoo().astype(np.float32)
        index = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
        data = torch.tensor(coo.data, dtype=torch.float32)
        return torch.sparse_coo_tensor(index, data, torch.Size(coo.shape), dtype=torch.float32)

    def _normalize_graph(self, adj_mat: sp.dok_matrix) -> torch.Tensor:
        rowsum = np.array(adj_mat.sum(axis=1))
        rowsum[rowsum == 0.0] = 1.0
        d_inv = np.power(rowsum, -0.5).flatten()
        d_inv[np.isinf(d_inv)] = 0.0
        d_mat = sp.diags(d_inv)
        norm_adj = d_mat.dot(adj_mat).dot(d_mat).tocsr()
        return self._convert_sp_mat_to_sp_tensor(norm_adj).coalesce().to(self.device)

    def _get_sparse_graph(self) -> torch.Tensor:
        n_tot = self.n_diseases + self.n_drugs
        adj_mat = sp.lil_matrix((n_tot, n_tot), dtype=np.float32)
        R = self.interaction_matrix.tolil()
        adj_mat[: self.n_diseases, self.n_diseases :] = R
        adj_mat[self.n_diseases :, : self.n_diseases] = R.T
        return self._normalize_graph(adj_mat.todok())

    def _get_sparse_graph2(self) -> torch.Tensor:
        n_tot = self.n_diseases + self.n_drugs
        adj_mat = sp.lil_matrix((n_tot, n_tot), dtype=np.float32)
        adj_mat[: self.n_diseases, : self.n_diseases] = lil_matrix(self.disease_adj)
        adj_mat[self.n_diseases :, self.n_diseases :] = lil_matrix(self.drug_adj)
        return self._normalize_graph(adj_mat.todok())

    def self_gatingd(self, em: torch.Tensor) -> torch.Tensor:
        return torch.multiply(em, torch.sigmoid(torch.matmul(em, self.gating_weightd) + self.gating_weightdb))

    def self_gatingr(self, em: torch.Tensor) -> torch.Tensor:
        return torch.multiply(em, torch.sigmoid(torch.matmul(em, self.gating_weightr) + self.gating_weightrb))

    def get_weighted_adj_emb(self, adj: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        indices = adj.indices()
        values = adj.values()
        if self.training:
            sign = torch.sign(emb)
            random_noise = F.normalize(torch.rand(emb.shape, device=self.device)) * 0.1
            emb = emb + sign * random_noise
        start_emb = emb[indices[0]].detach()
        end_emb = emb[indices[1]]
        cross_product = torch.mul(start_emb, end_emb).mean(dim=1)
        mat = (2.0 - 2.0 * cross_product) / self.exp_coff
        mat = mat * values
        new_indices = indices[0].unsqueeze(1).expand(end_emb.shape)
        weighted_emb = torch.mul(self.dropout(end_emb), mat.unsqueeze(1).expand(end_emb.shape))
        update_all_emb = torch.zeros(emb.shape, device=self.device)
        update_all_emb.scatter_add_(0, new_indices, weighted_emb)
        return update_all_emb

    def get_ego_embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        disease_embeddings = self.disease_embedding.weight
        drug_embeddings = self.drug_embedding.weight
        dd_embeddings = self.self_gatingd(disease_embeddings)
        rr_embeddings = self.self_gatingr(drug_embeddings)
        ego_embeddings = torch.cat([disease_embeddings, drug_embeddings], dim=0)
        ego_gating_embeddings = torch.cat([dd_embeddings, rr_embeddings], dim=0)
        return ego_embeddings, ego_gating_embeddings

    def ssl_loss(self, data1: torch.Tensor, data2: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        uniq = torch.unique(index)
        embeddings1 = data1[uniq]
        embeddings2 = data2[uniq]
        norm_embeddings1 = F.normalize(embeddings1, p=2, dim=1)
        norm_embeddings2 = F.normalize(embeddings2, p=2, dim=1)
        pos_score = torch.sum(torch.mul(norm_embeddings1, norm_embeddings2), dim=1)
        all_score = torch.mm(norm_embeddings1, norm_embeddings2.T)
        pos_score = torch.exp(pos_score / 0.05)
        all_score = torch.sum(torch.exp(all_score / 0.05), dim=1)
        return -torch.sum(torch.log(pos_score / all_score)) / float(len(uniq))

    def compute_fused_embeddings(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        all_embeddings, all_gating_embeddings = self.get_ego_embeddings()
        d_r_embeddings_list = [all_embeddings]
        dd_rr_embeddings_list = [all_gating_embeddings]
        all_emb = all_embeddings
        all_emb_gating = all_gating_embeddings
        for _ in range(self.n_layers):
            all_emb = self.get_weighted_adj_emb(self.Graph, all_emb)
            all_emb_gating = self.get_weighted_adj_emb(self.Graph2, all_emb_gating)
            d_r_embeddings_list.append(all_emb)
            dd_rr_embeddings_list.append(all_emb_gating)
        d_r_embeddings = torch.mean(torch.stack(d_r_embeddings_list, dim=1), dim=1)
        dd_rr_embeddings = torch.mean(torch.stack(dd_rr_embeddings_list, dim=1), dim=1)
        dr_dis, dr_drg = torch.split(d_r_embeddings, [self.n_diseases, self.n_drugs])
        sim_dis, sim_drg = torch.split(dd_rr_embeddings, [self.n_diseases, self.n_drugs])
        fuse_dis = self.wd * dr_dis + (1.0 - self.wd) * sim_dis
        fuse_drg = self.wr * dr_drg + (1.0 - self.wr) * sim_drg
        return dr_dis, dr_drg, sim_dis, sim_drg, fuse_dis, fuse_drg

    def forward_loss(self, diseases: torch.Tensor, drugs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dr_dis, dr_drg, sim_dis, sim_drg, fuse_dis, fuse_drg = self.compute_fused_embeddings()
        scores = torch.mul(fuse_dis[diseases], fuse_drg[drugs]).sum(dim=1)
        probs = torch.sigmoid(scores).clamp(1e-7, 1.0 - 1e-7)
        weight = self.pos_weight * labels + (1.0 - labels)
        bce_loss = F.binary_cross_entropy(input=probs, target=labels, weight=weight)
        ssl_d = self.ssl_loss(dr_dis, sim_dis, diseases)
        ssl_r = self.ssl_loss(dr_drg, sim_drg, drugs)
        return bce_loss + 0.3 * (0.05 * ssl_d + 0.05 * ssl_r)

    @torch.no_grad()
    def predict_pairs(self, test_pairs: np.ndarray) -> np.ndarray:
        self.eval()
        _, _, _, _, fuse_dis, fuse_drg = self.compute_fused_embeddings()
        d_t = torch.tensor(test_pairs[:, 0], dtype=torch.long, device=self.device)
        r_t = torch.tensor(test_pairs[:, 1], dtype=torch.long, device=self.device)
        scores = torch.mul(fuse_dis[d_t], fuse_drg[r_t]).sum(dim=1)
        return torch.sigmoid(scores).detach().cpu().numpy().astype(np.float64)


def run_drdm_fold(
    *,
    n_diseases: int,
    n_drugs: int,
    train_pos_pairs: np.ndarray,
    test_pairs: np.ndarray,
    disease_sim: np.ndarray,
    drug_sim: np.ndarray,
    config: dict[str, Any] | None = None,
    fold_seed: int = 10,
    device_str: str = "cpu",
    exclude_heldout_from_loss: bool = False,
    train_pairs: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train DRDM strictly on `train_pos_pairs` (outer-test entries masked to 0 BEFORE graph/feature construction).

    When `exclude_heldout_from_loss=True`, only `train_pairs` (outer-training positions) enter the BCE loss;
    graph construction, training-derived `pos_weight`, hyperparameters, seed, and epoch budget remain identical.
    """
    cfg = dict(DRDM_DEFAULTS)
    if config:
        cfg.update(config)

    # Deterministic seeding per fold
    random.seed(fold_seed)
    np.random.seed(fold_seed)
    torch.manual_seed(fold_seed)
    if device_str == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
        torch.mps.manual_seed(fold_seed)
    else:
        device = torch.device("cpu")

    # Mask outer-test entries to 0 strictly BEFORE constructing train_adj and sparse graphs
    train_adj = np.zeros((n_diseases, n_drugs), dtype=np.float32)
    if len(train_pos_pairs) > 0:
        train_adj[train_pos_pairs[:, 0], train_pos_pairs[:, 1]] = 1.0

    # Fold-isolated pos_weight (uses ONLY training positives, never outer-test labels)
    n_total = n_diseases * n_drugs
    n_train_pos = float(train_adj.sum())
    if n_train_pos <= 0:
        raise ValueError("DRDM fold has zero training positives")
    pos_weight = float((n_total - n_train_pos) / n_train_pos)

    disease_adj = build_topk_sim_matrix(disease_sim, int(cfg["disease_TopK"]))
    drug_adj = build_topk_sim_matrix(drug_sim, int(cfg["drug_TopK"]))

    model = DRDMModel(
        train_adj=train_adj,
        disease_adj=disease_adj,
        drug_adj=drug_adj,
        pos_weight=pos_weight,
        config=cfg,
        device=device,
    ).to(device)

    if exclude_heldout_from_loss:
        if train_pairs is None or len(train_pairs) == 0:
            raise ValueError("train_pairs must be provided when exclude_heldout_from_loss=True")
        # Sort row-major to match upstream BatchManager ordering while excluding held-out positions
        tp = np.asarray(train_pairs, dtype=np.int64)
        order = np.lexsort((tp[:, 1], tp[:, 0]))
        tp = tp[order]
        d_arr = tp[:, 0]
        r_arr = tp[:, 1]
        y_arr = train_adj[d_arr, r_arr]
        n_loss_entries = int(len(tp))
    else:
        # Upstream row-major D x R batches (outer-test entries labeled 0, identical to BatchManager("train"))
        d_grid, r_grid = np.meshgrid(
            np.arange(n_diseases, dtype=np.int64), np.arange(n_drugs, dtype=np.int64), indexing="ij"
        )
        d_arr = d_grid.ravel()
        r_arr = r_grid.ravel()
        y_arr = train_adj.ravel()
        n_loss_entries = int(n_total)

    d_all = torch.tensor(d_arr, dtype=torch.long, device=device)
    r_all = torch.tensor(r_arr, dtype=torch.long, device=device)
    y_all = torch.tensor(y_arr, dtype=torch.float32, device=device)

    bs = int(cfg["batch_size"])
    n_batches = int(math.ceil(n_loss_entries / bs))
    batch_slices = [(i * bs, min((i + 1) * bs, n_loss_entries)) for i in range(n_batches)]

    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    lr_scheduler = CyclicLR(
        optimizer,
        base_lr=0.1 * float(cfg["lr"]),
        max_lr=float(cfg["lr"]),
        step_size_up=20,
        mode="exp_range",
        gamma=0.995,
        cycle_momentum=False,
    )

    epochs = int(cfg["epochs"])
    loss_trace: list[float] = []
    batch_order = list(range(n_batches))
    for epoch in range(epochs):
        model.train()
        random.shuffle(batch_order)
        ep_loss = 0.0
        for b_idx in batch_order:
            s, e = batch_slices[b_idx]
            loss = model.forward_loss(d_all[s:e], r_all[s:e], y_all[s:e])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite DRDM loss at epoch {epoch + 1}: {loss.item()}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            ep_loss += float(loss.detach().item())
        if epoch in (0, 49, 99, 149, epochs - 1):
            loss_trace.append(ep_loss / n_batches)

    scores = model.predict_pairs(test_pairs)
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("Non-finite DRDM test predictions")

    meta = {
        "device": str(device),
        "fold_seed": int(fold_seed),
        "n_train_pos": int(n_train_pos),
        "pos_weight": pos_weight,
        "n_batches": n_batches,
        "epochs": epochs,
        "loss_checkpoints": loss_trace,
    }
    return scores, meta
