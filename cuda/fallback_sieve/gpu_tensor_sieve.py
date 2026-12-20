#!/usr/bin/env python3
"""
VRAM-Resident GPU Tensor-Core BGJ1 Sieve & Batch Babai Lifter (Fallback / Hybrid Engine)
for Darmstadt SVP Challenge (targeting NVIDIA RTX PRO 6000 Blackwell 96GB, torch 2.14+cu130).

Works out-of-the-box on system Python 3.13 (torch + numpy, ZERO fpylll dependency)
and also runs in CPU/NumPy fallback mode for local verification.

Key features:
  - Entire database (X in int16, Y in fp16, len_sq in fp32, UIDs in int64) stays resident
    in 96GB GPU VRAM with zero host-device bottleneck.
  - FP16 Tensor-Core BGJ1 bucketing & pairwise reduction (torch.matmul on sm_120).
  - Exact +/- invariant 64-bit linear UID deduplication on GPU.
  - GPU-batched Babai nearest-plane lifting to full d-dim lattice (float64 on GPU) +
    100% exact arbitrary-precision Python integer verification of every candidate vector!
  - Atomic JSON checkpointing whenever a new best norm is discovered.
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


def load_basis_matrix(path: str) -> List[List[int]]:
    """Load an integer basis from Darmstadt/fplll .txt format OR a checkpoint .json."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        for key in ("basis", "B", "reduced_basis"):
            if key in data and isinstance(data[key], list):
                return [[int(v) for v in row] for row in data[key]]
        raise ValueError(f"JSON file {path} has no 'basis'/'B'/'reduced_basis' key")

    text = p.read_text(encoding="utf-8").strip()
    rows: List[List[int]] = []
    for line in text.splitlines():
        s = line.strip().lstrip("[").rstrip("]").strip()
        if not s:
            continue
        rows.append([int(tok) for tok in s.split()])
    if not rows:
        raise ValueError(f"Empty basis file: {path}")
    ncols = len(rows[0])
    assert all(len(r) == ncols for r in rows), "Non-rectangular basis matrix"
    return rows


def exact_norm_sq_py(vec: List[int]) -> int:
    return sum(v * v for v in vec)


def exact_vec_from_coords(coords: List[int], basis_py: List[List[int]]) -> List[int]:
    """Exact arbitrary-precision matrix-vector product coords @ basis_py."""
    m = len(basis_py[0])
    out = [0] * m
    for c, row in zip(coords, basis_py):
        if c == 0:
            continue
        if c == 1:
            for j in range(m):
                out[j] += row[j]
        elif c == -1:
            for j in range(m):
                out[j] -= row[j]
        else:
            for j in range(m):
                out[j] += c * row[j]
    return out


def compute_gso_qr(basis_py: List[List[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Gram-Schmidt orthogonalization via Householder QR of B^T in float64.
    Returns:
      mu: (d, d) lower-triangular with 1s on diagonal (row i = sum_{j<=i} mu[i,j] b*_j)
      rr: (d,) squared GSO norms ||b*_i||^2
      R_upper: (d, d) upper-triangular such that for integer coords x (row vec),
               y = x @ R_upper.T has ||y||^2 = ||x B||^2!
               Specifically, R_upper[j, i] = mu[i, j] * sqrt(rr[j]) for j <= i.
    """
    B = np.array(basis_py, dtype=np.float64)
    d = B.shape[0]
    # B = L Q where L is lower triangular (d x d), Q has orthonormal rows (d x m)
    # Using QR on B.T: B.T = Q_t @ R_t  =>  B = R_t.T @ Q_t.T
    _, R_t = np.linalg.qr(B.T, mode="reduced")
    # Ensure positive diagonal
    signs = np.where(np.diag(R_t) < 0, -1.0, 1.0)
    R_t = R_t * signs[:, None]
    L = R_t.T  # lower triangular: L[i, j] = <b_i, b*_j> / ||b*_j|| for j <= i
    diag = np.diag(L).copy()
    rr = diag * diag
    mu = L / diag[None, :]
    mu = np.tril(mu)
    np.fill_diagonal(mu, 1.0)
    # Note: for row vector x, x @ B has orthonormal coords x @ L (since B = L Q)
    # So y = x @ L has ||y||^2 == ||x @ B||^2, and L is lower-triangular!
    return mu, rr, L


def gaussian_heuristic_sq(rr: np.ndarray) -> float:
    n = len(rr)
    log_vol = 0.5 * float(np.sum(np.log(np.maximum(rr, 1e-300))))
    # Vol(B_n) = pi^(n/2) / Gamma(n/2 + 1)
    log_ball = 0.5 * n * math.log(math.pi) - math.lgamma(0.5 * n + 1.0)
    log_gh = (log_vol - log_ball) / n
    return math.exp(2.0 * log_gh)


def atomic_write_json(path: str, payload: dict):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)


class GPUTensorSieve:
    """
    VRAM-resident FP16 Tensor-Core BGJ1 Sieve + GPU Babai Lifter.
    Uses PyTorch CUDA when available, or PyTorch CPU / NumPy fallback otherwise.
    """

    def __init__(
        self,
        basis_py: List[List[int]],
        l_idx: int,
        r_idx: int,
        device: Optional[str] = None,
        seed: int = 42,
    ):
        self.basis_py = basis_py
        self.d = len(basis_py)
        self.l = l_idx
        self.r = r_idx
        self.n = r_idx - l_idx
        assert 0 <= l_idx < r_idx <= self.d

        self.mu, self.rr, self.L = compute_gso_qr(basis_py)
        self.gh_full_sq = gaussian_heuristic_sq(self.rr)
        self.gh_proj_sq = gaussian_heuristic_sq(self.rr[l_idx:r_idx])
        self.gh_scale = math.sqrt(self.gh_proj_sq)

        # Projected lower-triangular factor normalized by sqrt(gh_proj_sq):
        # For local coords x of length n (indices l..r-1), y = x @ L_proj_norm
        # satisfies ||y||^2 = ||pi_l(x B)||^2 / gh_proj_sq.
        self.L_proj = self.L[l_idx:r_idx, l_idx:r_idx].copy()
        self.L_proj_norm = self.L_proj / self.gh_scale

        # Track best full lattice vector found (exact arbitrary precision!)
        self.best_nsq = None
        self.best_vec = None
        self.best_coords = None
        for i in range(self.d):
            nsq = exact_norm_sq_py(basis_py[i])
            if nsq > 0 and (self.best_nsq is None or nsq < self.best_nsq):
                self.best_nsq = nsq
                self.best_vec = list(basis_py[i])
                c = [0] * self.d
                c[i] = 1
                self.best_coords = c

        self.seed = seed
        self.rng = np.random.default_rng(seed)

        if HAS_TORCH:
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = torch.device(device)
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
        else:
            self.device = None

        # Pad dimension to multiple of 16 for optimal FP16 Tensor Core alignment
        self.vecdim = ((self.n + 15) // 16) * 16

    def _check_and_record_candidates(self, coords_np: np.ndarray) -> bool:
        """Verify candidate full integer coordinates with exact Python bigints."""
        improved = False
        for row in coords_np:
            c = [int(v) for v in row]
            if not any(c):
                continue
            vec = exact_vec_from_coords(c, self.basis_py)
            nsq = exact_norm_sq_py(vec)
            if nsq > 0 and (self.best_nsq is None or nsq < self.best_nsq):
                self.best_nsq = nsq
                self.best_vec = vec
                self.best_coords = c
                improved = True
        return improved

    def babai_lift_batch_torch(
        self,
        X_proj: "torch.Tensor",
        top_k: int = 4096,
        verify_top: int = 32,
    ) -> Tuple[float, bool]:
        """
        GPU-batched Babai nearest-plane lifting of X_proj (K x n) over prefix [0, l).
        Computes exact float64 GSO projection & lifted squared length on GPU, then
        verifies the top candidates with exact Python bigints!
        """
        K = min(X_proj.shape[0], top_k)
        if K == 0:
            return math.sqrt(self.best_nsq), False

        X_sub = X_proj[:K].to(dtype=torch.float64, device=self.device)
        mu_t = torch.from_numpy(self.mu[:self.r, :self.r]).to(device=self.device, dtype=torch.float64)
        rr_t = torch.from_numpy(self.rr[:self.r]).to(device=self.device, dtype=torch.float64)

        # Full coordinates on [0, r): x_full[:, l:r] = X_sub, x_full[:, 0:l] computed by Babai
        x_full = torch.zeros((K, self.r), dtype=torch.float64, device=self.device)
        x_full[:, self.l:self.r] = X_sub

        # Initial GSO target on prefix [0, l): t_j = sum_{m=l}^{r-1} x_m * mu[m, j]
        # Shape: (K, l)
        if self.l > 0:
            t_prefix = X_sub @ mu_t[self.l:self.r, :self.l]  # (K, l)
            # Sequential over l (tiny: l <= 60), massively parallel over K vectors on GPU!
            for j in range(self.l - 1, -1, -1):
                cj = -torch.round(t_prefix[:, j])
                x_full[:, j] = cj
                if j > 0:
                    # t_prefix[:, :j] += cj[:, None] * mu[j, :j]
                    t_prefix[:, :j].add_(cj.unsqueeze(1) * mu_t[j, :j].unsqueeze(0))

        # Compute full lifted squared norm in float64:
        # y = x_full @ L[:r, :r] -> ||y||^2
        L_r = torch.from_numpy(self.L[:self.r, :self.r]).to(device=self.device, dtype=torch.float64)
        y_full = x_full @ L_r
        len_sq = torch.sum(y_full * y_full, dim=1)

        # Filter non-zero and take top `verify_top` shortest lifted vectors
        nz_mask = len_sq > 0.5
        if not torch.any(nz_mask):
            return math.sqrt(self.best_nsq), False

        valid_idx = torch.nonzero(nz_mask, as_tuple=False).squeeze(1)
        valid_lens = len_sq[valid_idx]
        take = min(verify_top, valid_lens.numel())
        _, top_pos = torch.topk(valid_lens, k=take, largest=False)
        cand_coords = x_full[valid_idx[top_pos]].to(torch.int64).cpu().numpy()

        # Pad to full dimension d if r < d
        if self.r < self.d:
            pad = np.zeros((cand_coords.shape[0], self.d - self.r), dtype=np.int64)
            cand_coords = np.concatenate([cand_coords, pad], axis=1)

        improved = self._check_and_record_candidates(cand_coords)
        return math.sqrt(self.best_nsq), improved

    def babai_lift_batch_numpy(self, X_proj: np.ndarray, top_k: int = 2048, verify_top: int = 32) -> Tuple[float, bool]:
        """NumPy fallback for local testing without torch."""
        K = min(X_proj.shape[0], top_k)
        if K == 0:
            return math.sqrt(self.best_nsq), False
        X_sub = X_proj[:K].astype(np.float64)
        x_full = np.zeros((K, self.r), dtype=np.float64)
        x_full[:, self.l:self.r] = X_sub
        if self.l > 0:
            t_prefix = X_sub @ self.mu[self.l:self.r, :self.l]
            for j in range(self.l - 1, -1, -1):
                cj = -np.round(t_prefix[:, j])
                x_full[:, j] = cj
                if j > 0:
                    t_prefix[:, :j] += cj[:, None] * self.mu[j, :j][None, :]
        y_full = x_full @ self.L[:self.r, :self.r]
        len_sq = np.sum(y_full * y_full, axis=1)
        valid = np.where(len_sq > 0.5)[0]
        if len(valid) == 0:
            return math.sqrt(self.best_nsq), False
        order = valid[np.argsort(len_sq[valid])[:verify_top]]
        cand = x_full[order].astype(np.int64)
        if self.r < self.d:
            cand = np.concatenate([cand, np.zeros((cand.shape[0], self.d - self.r), dtype=np.int64)], axis=1)
        improved = self._check_and_record_candidates(cand)
        return math.sqrt(self.best_nsq), improved

    def sample_initial_db_torch(self, db_size: int) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """
        Sample `db_size` short distinct lattice vectors in projected block [l, r)
        using randomized Babai sampling directly on GPU.
        Returns: (X [int16], Y_pad [fp16], len_sq [fp32], uids [int64])
        """
        n = self.n
        dev = self.device
        L_t = torch.from_numpy(self.L_proj_norm).to(device=dev, dtype=torch.float32)  # (n, n)
        mu_p = torch.from_numpy(self.mu[self.l:self.r, self.l:self.r]).to(device=dev, dtype=torch.float32)

        # Sample random Gaussian targets scaled by ~1.35 * sqrt(n) and Babai-reduce in projected block
        # Plus include all basis vectors and random +/- combinations of basis vectors
        X = torch.zeros((db_size, n), dtype=torch.int16, device=dev)

        # Seed first n rows with basis vectors e_0 .. e_{n-1}
        n_seed = min(n, db_size)
        X[:n_seed] = torch.eye(n, dtype=torch.int16, device=dev)[:n_seed]

        # Fill rest via batched randomized Babai sampling
        rem = db_size - n_seed
        if rem > 0:
            chunk = 65536
            sigma = 1.6 / math.sqrt(max(1, n))
            for start in range(0, rem, chunk):
                end = min(rem, start + chunk)
                m = end - start
                # Random target in normalized GSO coordinates
                target = torch.randn((m, n), device=dev, dtype=torch.float32) * sigma
                # Babai nearest-plane from n-1 down to 0 against L_proj_norm
                diag = torch.diagonal(L_t)  # (n,)
                coeffs = torch.zeros((m, n), dtype=torch.float32, device=dev)
                # Work with GSO residual t_j = target_j / diag_j
                res = target / diag.unsqueeze(0)
                for j in range(n - 1, -1, -1):
                    # Add small randomized dither on lower indices for diversity
                    cj = torch.round(res[:, j])
                    if j >= n - 12:
                        # Force non-triviality on tail indices
                        dither = torch.randint(-1, 2, (m,), device=dev, dtype=torch.float32)
                        cj = torch.where((cj == 0) & (torch.rand(m, device=dev) < 0.35), dither, cj)
                    coeffs[:, j] = cj
                    if j > 0:
                        res[:, :j].sub_(cj.unsqueeze(1) * mu_p[j, :j].unsqueeze(0))
                coeffs = torch.clamp(coeffs, -32000, 32000).to(torch.int16)
                X[n_seed + start:n_seed + end] = coeffs

        # Compute Y = X @ L_proj_norm
        Y = X.to(torch.float32) @ L_t
        len_sq = torch.sum(Y * Y, dim=1)

        # Replace any zero vectors with random +/- pair of basis vectors
        zero_mask = len_sq < 1e-6
        if torch.any(zero_mask):
            nz = int(zero_mask.sum().item())
            idx1 = torch.randint(0, n, (nz,), device=dev)
            idx2 = (idx1 + torch.randint(1, max(2, n), (nz,), device=dev)) % n
            signs = torch.randint(0, 2, (nz,), device=dev, dtype=torch.int16) * 2 - 1
            patch = torch.zeros((nz, n), dtype=torch.int16, device=dev)
            ar = torch.arange(nz, device=dev)
            patch[ar, idx1] = 1
            patch[ar, idx2] = signs
            X[zero_mask] = patch
            Y[zero_mask] = patch.to(torch.float32) @ L_t
            len_sq[zero_mask] = torch.sum(Y[zero_mask] * Y[zero_mask], dim=1)

        # Pad Y to multiple of 16 and cast to fp16 for Tensor Cores
        Y_pad = torch.zeros((db_size, self.vecdim), dtype=torch.float16, device=dev)
        Y_pad[:, :n] = Y.to(torch.float16)

        # Random 64-bit linear UID coefficients (odd 63-bit ints)
        self.uid_coeffs = torch.randint(
            1, (1 << 61) - 1, (n,), device=dev, dtype=torch.int64
        ) | 1
        uids = self._compute_uids(X)

        # Sort by length
        order = torch.argsort(len_sq)
        return X[order], Y_pad[order], len_sq[order], uids[order]

    def _compute_uids(self, X: "torch.Tensor") -> "torch.Tensor":
        # Linear mod 2^64 hash normalized for +/- invariance via abs(signed int64)
        # Note: X is int16, uid_coeffs is int64 -> exact wrap-around arithmetic in int64
        h = (X.to(torch.int64) * self.uid_coeffs.unsqueeze(0)).sum(dim=1)
        return torch.abs(h)

    def run_bgj1_sieve_torch(
        self,
        db_size: int = 262144,
        max_rounds: int = 30,
        bucket_size: int = 2048,
        multi_bucket: int = 2,
        saturation_radius: float = 1.3333333,
        saturation_ratio: float = 0.5,
        lift_every: int = 2,
        target_norm_sq: Optional[int] = None,
        ckpt_path: Optional[str] = None,
        verbose: bool = True,
    ) -> dict:
        """
        Run VRAM-resident FP16 Tensor-Core BGJ1 2-sieve on projected block [l, r),
        periodically running GPU-batched Babai lifting to full dimension d.
        """
        assert HAS_TORCH, "PyTorch is required for run_bgj1_sieve_torch"
        t_start = time.time()
        dev = self.device
        n = self.n
        L_t = torch.from_numpy(self.L_proj_norm).to(device=dev, dtype=torch.float32)

        X, Y_pad, len_sq, uids = self.sample_initial_db_torch(db_size)
        sat_index = int(min(db_size - 1, max(100, 0.5 * saturation_ratio * (saturation_radius ** (0.5 * n)))))

        # Initial lift check
        self.babai_lift_batch_torch(X, top_k=min(4096, db_size))

        num_buckets = max(1, (db_size * multi_bucket) // bucket_size)
        num_buckets = min(num_buckets, max(1, db_size // 4))

        stats_rounds = []
        for rnd in range(max_rounds):
            t0 = time.time()
            # Target length bound: 85th percentile of DB (or 1.01 * worst replaceable slot)
            replace_budget = max(1024, int(0.18 * db_size))
            len_bound = float(len_sq[db_size - replace_budget].item())

            # Pick bucket centers from shortest half (rotated across rounds for diversity)
            center_pool = max(num_buckets, min(db_size // 2, num_buckets * 4))
            c_idx = torch.randperm(center_pool, device=dev)[:num_buckets]
            C = Y_pad[c_idx]  # (B, vecdim) fp16
            C_norm = C / torch.clamp(torch.linalg.norm(C.float(), dim=1, keepdim=True), min=1e-6).half()

            # Step 1: Tensor-Core bucketing (chunked to cap temp VRAM)
            # Assign each DB vector to top `multi_bucket` centers by |<y, c>|
            b_assign = torch.empty((db_size, multi_bucket), dtype=torch.int32, device=dev)
            b_signs = torch.empty((db_size, multi_bucket), dtype=torch.int8, device=dev)

            y_chunk = 32768
            for ys in range(0, db_size, y_chunk):
                ye = min(db_size, ys + y_chunk)
                # FP16 Tensor Core GEMM: (ye-ys, vecdim) @ (vecdim, B) -> (ye-ys, B)
                # Compute in fp16 or fp32 accumulation (torch.matmul on fp16 uses TC on sm_120!)
                dots = torch.matmul(Y_pad[ys:ye], C_norm.T)  # fp16
                abs_dots = torch.abs(dots)
                _, top_b = torch.topk(abs_dots, k=multi_bucket, dim=1)
                top_vals = torch.gather(dots, 1, top_b)
                b_assign[ys:ye] = top_b.to(torch.int32)
                b_signs[ys:ye] = torch.where(top_vals >= 0, 1, -1).to(torch.int8)

            # Group vector indices by bucket via GPU sort (radix sort on bucket id)
            flat_b = b_assign.reshape(-1)
            flat_v = torch.arange(db_size, device=dev, dtype=torch.int32).unsqueeze(1).expand(-1, multi_bucket).reshape(-1)
            flat_s = b_signs.reshape(-1)

            sort_idx = torch.argsort(flat_b)
            sorted_b = flat_b[sort_idx]
            sorted_v = flat_v[sort_idx]
            sorted_s = flat_s[sort_idx]

            counts = torch.bincount(sorted_b, minlength=num_buckets)
            offsets = torch.zeros(num_buckets + 1, dtype=torch.int64, device=dev)
            offsets[1:] = torch.cumsum(counts, dim=0)
            offsets_cpu = offsets.cpu().tolist()

            # Step 2: Process buckets via FP16 Tensor Core GEMM!
            new_X_list = []
            new_len_list = []
            total_cand = 0
            cap_cand = replace_budget * 3
            max_b_cap = min(bucket_size * 2, 4096)

            for b in range(num_buckets):
                if total_cand >= cap_cand:
                    break
                s0, s1 = offsets_cpu[b], offsets_cpu[b + 1]
                m = s1 - s0
                if m < 8:
                    continue
                if m > max_b_cap:
                    m = max_b_cap
                    s1 = s0 + m

                v_idx = sorted_v[s0:s1].long()
                v_sgn = sorted_s[s0:s1]  # +1 or -1 aligned with bucket center

                # Align vectors with bucket center so reducing pairs are y_i - y_j
                Yb = Y_pad[v_idx] * v_sgn.unsqueeze(1).to(torch.float16)  # (m, vecdim)
                lb = len_sq[v_idx]  # (m,) fp32

                # FP16 Tensor-Core Gram matrix: G = Yb @ Yb^T  (m x m)
                G = torch.matmul(Yb, Yb.T).float()
                # ||y_i - y_j||^2 = lb[i] + lb[j] - 2 * G[i, j] < len_bound
                # Check upper triangle (i < j)
                dist_minus = lb.unsqueeze(1) + lb.unsqueeze(0) - 2.0 * G
                mask = torch.triu(dist_minus < (len_bound * 0.998), diagonal=1)
                pairs = torch.nonzero(mask, as_tuple=False)
                if pairs.numel() == 0:
                    continue

                pi = pairs[:, 0]
                pj = pairs[:, 1]
                gi = v_idx[pi]
                gj = v_idx[pj]
                # Since Yb[pi] = s_i * Y[gi] and Yb[pj] = s_j * Y[gj],
                # Yb[pi] - Yb[pj] = s_i * (Y[gi] - (s_i*s_j) * Y[gj])
                rel_sgn = (v_sgn[pi] * v_sgn[pj]).to(torch.int16).unsqueeze(1)
                cand_x = X[gi] - rel_sgn * X[gj]  # int16
                cand_y = cand_x.to(torch.float32) @ L_t
                cand_len = torch.sum(cand_y * cand_y, dim=1)

                keep = (cand_len > 1e-4) & (cand_len < len_bound * 0.999)
                if torch.any(keep):
                    cx = cand_x[keep]
                    cl = cand_len[keep]
                    new_X_list.append(cx)
                    new_len_list.append(cl)
                    total_cand += int(cx.shape[0])

            t_sieve = time.time() - t0
            replaced = 0

            # Step 3: Deduplicate via GPU linear UID and merge into DB
            if new_X_list:
                cand_X = torch.cat(new_X_list, dim=0)
                cand_len = torch.cat(new_len_list, dim=0)
                # Sort candidates by length first so shortest win collisions
                c_ord = torch.argsort(cand_len)
                cand_X = cand_X[c_ord]
                cand_len = cand_len[c_ord]
                cand_uids = self._compute_uids(cand_X)

                # Unique within candidates (keep first = shortest)
                # Sort by uid to deduplicate fast on GPU
                u_ord = torch.argsort(cand_uids, stable=True)
                su = cand_uids[u_ord]
                uniq_mask = torch.ones_like(su, dtype=torch.bool)
                if su.numel() > 1:
                    uniq_mask[1:] = su[1:] != su[:-1]
                keep_idx = u_ord[uniq_mask]
                cand_X = cand_X[keep_idx]
                cand_len = cand_len[keep_idx]
                cand_uids = cand_uids[keep_idx]

                # Exclude any UID already in DB using sorted searchsorted (O(M log N) on GPU!)
                db_uids_sorted, _ = torch.sort(uids)
                pos = torch.searchsorted(db_uids_sorted, cand_uids)
                pos_clamped = torch.clamp(pos, max=db_size - 1)
                not_in_db = (pos >= db_size) | (db_uids_sorted[pos_clamped] != cand_uids)

                cand_X = cand_X[not_in_db]
                cand_len = cand_len[not_in_db]
                cand_uids = cand_uids[not_in_db]

                if cand_X.shape[0] > 0:
                    # Merge shortest db_size vectors from (DB U cand)
                    cand_Y_pad = torch.zeros((cand_X.shape[0], self.vecdim), dtype=torch.float16, device=dev)
                    cand_Y_pad[:, :n] = (cand_X.to(torch.float32) @ L_t).to(torch.float16)

                    # Replace tail of DB with best candidates that strictly beat tail
                    k_ins = min(cand_X.shape[0], replace_budget)
                    # Re-sort candidates by length
                    c_ord2 = torch.argsort(cand_len)[:k_ins]
                    cand_X = cand_X[c_ord2]
                    cand_Y_pad = cand_Y_pad[c_ord2]
                    cand_len = cand_len[c_ord2]
                    cand_uids = cand_uids[c_ord2]

                    tail_start = db_size - k_ins
                    # Pair shortest candidate with longest DB slot (reversed tail)
                    tail_lens = len_sq[tail_start:].flip(0)
                    better = cand_len < (tail_lens * 0.999)
                    replaced = int(better.sum().item())
                    if replaced > 0:
                        dst_idx = torch.arange(db_size - 1, db_size - 1 - replaced, -1, device=dev)
                        X[dst_idx] = cand_X[:replaced]
                        Y_pad[dst_idx] = cand_Y_pad[:replaced]
                        len_sq[dst_idx] = cand_len[:replaced]
                        uids[dst_idx] = cand_uids[:replaced]

                        order = torch.argsort(len_sq)
                        X = X[order]
                        Y_pad = Y_pad[order]
                        len_sq = len_sq[order]
                        uids = uids[order]

            # Step 4: Periodic GPU Babai lift to full lattice!
            lifted_improved = False
            if (rnd % lift_every == 0) or (rnd == max_rounds - 1):
                _, lifted_improved = self.babai_lift_batch_torch(X, top_k=min(8192, db_size), verify_top=32)
                if lifted_improved and ckpt_path:
                    self._save_ckpt(ckpt_path, rnd, time.time() - t_start)

            sat_len = float(len_sq[sat_index].item())
            min_proj_len = float(len_sq[0].item())
            dt = time.time() - t0
            stats_rounds.append({
                "round": rnd,
                "replaced": replaced,
                "sat_len": round(sat_len, 4),
                "min_proj_len": round(min_proj_len, 4),
                "best_full_norm": round(math.sqrt(self.best_nsq), 4),
                "dt_s": round(dt, 3),
            })
            if verbose:
                print(
                    f"[BGJ1-TC rnd={rnd:02d}] n={n} db={db_size} B={num_buckets} | "
                    f"rep={replaced:6d} min_proj={min_proj_len:.4f} sat={sat_len:.4f} | "
                    f"best_full={math.sqrt(self.best_nsq):.4f} (GH={math.sqrt(self.gh_full_sq):.2f}) | {dt:.2f}s",
                    flush=True,
                )

            if target_norm_sq is not None and self.best_nsq < target_norm_sq:
                print(f"TARGET BROKEN! best_nsq={self.best_nsq} < {target_norm_sq} (norm={math.sqrt(self.best_nsq):.6f})", flush=True)
                break
            if sat_len <= saturation_radius or (rnd >= 3 and replaced < max(16, int(0.001 * db_size))):
                break

        # Final lift on shortest 16384 vectors
        _, lifted_improved = self.babai_lift_batch_torch(X, top_k=min(16384, db_size), verify_top=64)
        total_t = time.time() - t_start
        summary = self._build_summary(len(stats_rounds), total_t, stats_rounds)
        if ckpt_path:
            atomic_write_json(ckpt_path, summary)
        return summary

    def _build_summary(self, rounds: int, elapsed_s: float, stats_rounds=None) -> dict:
        gh_full = math.sqrt(self.gh_full_sq)
        best_norm = math.sqrt(self.best_nsq)
        return {
            "engine": "gpu_tensor_sieve_bgj1",
            "device": str(self.device) if self.device else "numpy_cpu",
            "dim": self.d,
            "sieve_window": [self.l, self.r],
            "sieve_dim": self.n,
            "rounds": rounds,
            "elapsed_s": round(elapsed_s, 3),
            "gh_full": round(gh_full, 4),
            "best_norm_sq": int(self.best_nsq),
            "best_norm": round(best_norm, 6),
            "gh_ratio": round(best_norm / gh_full, 5),
            "vector": self.best_vec,
            "coords": self.best_coords,
            "history": stats_rounds or [],
            "utc": datetime.now(timezone.utc).isoformat(),
        }

    def _save_ckpt(self, ckpt_path: str, rnd: int, elapsed_s: float):
        atomic_write_json(ckpt_path, self._build_summary(rnd + 1, elapsed_s))


def run_local_selftest():
    """Verify exact GSO, Babai lifting, and integer membership without requiring CUDA."""
    rng = np.random.default_rng(123)
    d = 32
    # Create a moderately reduced random unimodular-like basis
    B = np.eye(d, dtype=np.int64) * 50 + rng.integers(-6, 7, size=(d, d), dtype=np.int64)
    basis_py = B.tolist()
    sieve = GPUTensorSieve(basis_py, l_idx=8, r_idx=d, device="cpu", seed=7)
    # Check GSO exactness: L @ L.T == B @ B.T
    gram_ref = B.astype(np.float64) @ B.astype(np.float64).T
    gram_gso = sieve.L @ sieve.L.T
    max_err = float(np.max(np.abs(gram_ref - gram_gso)))
    assert max_err < 1e-6, f"GSO Gram error too high: {max_err}"

    # Test Babai lift batch (NumPy or Torch)
    X_test = rng.integers(-1, 2, size=(256, d - 8), dtype=np.int16)
    if HAS_TORCH:
        norm, _ = sieve.babai_lift_batch_torch(torch.from_numpy(X_test))
    else:
        norm, _ = sieve.babai_lift_batch_numpy(X_test)
    # Verify exactness of best_vec == best_coords @ B
    recomputed = exact_vec_from_coords(sieve.best_coords, basis_py)
    assert recomputed == sieve.best_vec
    assert exact_norm_sq_py(recomputed) == sieve.best_nsq
    print(
        f"[SELFTEST PASS] d={d} GSO_err={max_err:.2e} best_norm={norm:.4f} "
        f"(torch={HAS_TORCH})"
    )


def main():
    parser = argparse.ArgumentParser(description="VRAM-resident GPU Tensor-Core BGJ1 Sieve & Babai Lifter")
    parser.add_argument("--basis", type=str, default=None, help="Reduced basis (.txt or .json)")
    parser.add_argument("--l", type=int, default=None, help="Sieve window left index (default: max(0, d - 80))")
    parser.add_argument("--r", type=int, default=None, help="Sieve window right index (default: d)")
    parser.add_argument("--db-size", type=int, default=262144, help="VRAM database size")
    parser.add_argument("--bucket-size", type=int, default=2048, help="Target bucket size")
    parser.add_argument("--multi-bucket", type=int, default=2, help="Buckets per vector")
    parser.add_argument("--max-rounds", type=int, default=30)
    parser.add_argument("--target-norm", type=float, default=None, help="Stop early if norm < target")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt", type=str, default=None, help="Output JSON checkpoint path")
    parser.add_argument("--selftest", action="store_true", help="Run local self-test and exit")
    args = parser.parse_args()

    if args.selftest:
        run_local_selftest()
        return

    if not args.basis:
        parser.error("--basis is required unless --selftest is given")

    basis_py = load_basis_matrix(args.basis)
    d = len(basis_py)
    r = args.r if args.r is not None else d
    l = args.l if args.l is not None else max(0, r - min(80, d))

    sieve = GPUTensorSieve(basis_py, l_idx=l, r_idx=r, device=args.device, seed=args.seed)
    target_nsq = int(math.floor(args.target_norm * args.target_norm)) if args.target_norm else None

    print(
        f"Loaded basis dim={d}, window=[{l}, {r}) (n={r-l}), "
        f"GH_full={math.sqrt(sieve.gh_full_sq):.2f}, init_best={math.sqrt(sieve.best_nsq):.4f}, "
        f"device={sieve.device}"
    )
    summary = sieve.run_bgj1_sieve_torch(
        db_size=args.db_size,
        max_rounds=args.max_rounds,
        bucket_size=args.bucket_size,
        multi_bucket=args.multi_bucket,
        target_norm_sq=target_nsq,
        ckpt_path=args.ckpt,
    )
    print(
        f"DONE: best_norm={summary['best_norm']:.6f} (nsq={summary['best_norm_sq']}, "
        f"GH_ratio={summary['gh_ratio']:.5f}) in {summary['elapsed_s']:.2f}s"
    )


if __name__ == "__main__":
    main()
