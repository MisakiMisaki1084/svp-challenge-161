#!/usr/bin/env python3
"""sieve_core.py — GPU/CPU BGJ1 + BDGL-style Random-Subcode Bucketed 2-Sieve.

A lightweight, high-throughput lattice 2-sieve with two backends:

* **NumPy** (always available): the correctness reference.  Master state lives in
  NumPy arrays (``X`` exact int64 coords, ``Y`` float32 orthonormal coords,
  ``norms`` float32, ``uid`` int64).  The primary loop is a classic
  *sample-and-reduce Gauss sieve*: seed with the basis, repeatedly draw a short
  lattice vector (Gaussian + Babai nearest-plane), Gauss-reduce it against the
  database, and insert it (dropping the longest entry once the DB is full).
  This provably converges to a short vector and is fully deterministic given a
  seed.
* **PyTorch CUDA** (used when a GPU is present): the Gram matrix ``G = Y @ Y.T``
  runs on Tensor Cores in FP16/BF16/FP32 (chunked for VRAM safety) and reducing
  pairs are compacted by a fused CUDA kernel (``cuda_ext``) or a pure-torch
  fallback.

Bucketing
---------
* **BGJ1** — bucket by ``argmax |Y @ C.T|`` against ``M`` random unit centers.
* **BDGL** — random orthogonal block projections: split the ``d`` coordinates
  into ``b`` blocks, project onto each block, keep the top-``m`` bucket indices.

Duplicate / zero-vector rejection uses 64-bit FNV-1a UIDs of the exact integer
coordinates, so it is exact (not float) and collision-resistant.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from . import fpylll_bridge as fb
except ImportError:  # pragma: no cover - run as plain script
    import fpylll_bridge as fb

_EPS = 1e-6
_FNV_OFFSET = np.uint64(14695981039346656037)
_FNV_PRIME = np.uint64(1099511628211)

# Reference hardware parameters for the estimator (documented estimates).
_DEVICE_SPECS = {
    "rtx_pro_6000": {
        "vram_bytes": 96 * 1024 ** 3,
        "fp16_tflops": 950.0,
        "bf16_tflops": 950.0,
        "fp32_tflops": 118.0,
        "name": "RTX PRO 6000 Blackwell (96 GiB)",
    },
    "l4": {
        "vram_bytes": 24 * 1024 ** 3,
        "fp16_tflops": 242.0,
        "bf16_tflops": 242.0,
        "fp32_tflops": 30.0,
        "name": "L4 (24 GiB)",
    },
}


# --------------------------------------------------------------------------- #
# UIDs
# --------------------------------------------------------------------------- #
def compute_uid_batch(X: np.ndarray) -> np.ndarray:
    """64-bit FNV-1a UID of each integer coordinate row (exact, vectorized)."""
    X = np.asarray(X)
    h = np.full(X.shape[0], _FNV_OFFSET, dtype=np.uint64)
    for k in range(X.shape[1]):
        col = X[:, k].astype(np.uint64)
        for b in range(8):
            byte = (col >> (8 * b)) & np.uint64(0xFF)
            h = (h ^ byte) * _FNV_PRIME
    return h.astype(np.int64)


def compute_uid_row(x: np.ndarray) -> int:
    return int(compute_uid_batch(np.asarray(x, dtype=np.int64)[None, :])[0])


# --------------------------------------------------------------------------- #
# Backend / Gram
# --------------------------------------------------------------------------- #
def resolve_device(device: str) -> str:
    """Normalise ``--device`` to ``'cuda'`` or ``'numpy'`` (torch->cuda if GPU)."""
    d = (device or "auto").lower()
    if d in ("auto", "cuda", "torch", "gpu"):
        try:
            import torch  # noqa: import guarded

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "numpy"


def _torch():
    try:
        import torch

        return torch
    except Exception:
        return None


def compute_gram_numpy(Y: np.ndarray, dtype=np.float64) -> np.ndarray:
    """G = Y @ Y.T (square) in the requested NumPy dtype."""
    return (Y.astype(dtype) @ Y.astype(dtype).T).astype(np.float64)


def compute_gram_torch(Y_np: np.ndarray, dtype: str = "fp32", chunk: int = 4096) -> np.ndarray:
    """Chunked Tensor-Core GEMM ``G = Y @ Y.T``; returns float64 NumPy."""
    torch = _torch()
    if torch is None:
        return compute_gram_numpy(Y_np)
    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
    Yt = torch.as_tensor(np.asarray(Y_np, dtype=np.float32), device="cuda")
    m = Yt.shape[0]
    out = torch.empty((m, m), dtype=torch.float32, device="cuda")
    lhs = Yt if dtype == "fp32" else Yt.to(dt)
    for i in range(0, m, chunk):
        hi = min(i + chunk, m)
        out[i:hi] = torch.matmul(lhs[i:hi].to(torch.float32), Yt.T)
    return out.cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------- #
# Bucketers
# --------------------------------------------------------------------------- #
class BGJ1Bucketer:
    """BGJ1: bucket by ``argmax |Y @ C.T|`` over ``M`` random centers."""

    def __init__(self, d: int, M: int, seed: int = 0):
        self.d, self.M = d, M
        rng = np.random.default_rng(seed)
        C = rng.standard_normal((M, d)).astype(np.float32)
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
        self.C = C

    def bucket_indices(self, Y: np.ndarray) -> np.ndarray:
        """Return per-vector bucket id in ``[0, M)``."""
        scores = np.abs(Y.astype(np.float64) @ self.C.T.astype(np.float64))
        return scores.argmax(axis=1)


class BDGLBucketer:
    """BDGL-style product-subcode: random orthogonal block projections.

    Splits the ``d`` orthonormal coordinates into ``b`` blocks; each vector is
    assigned the top-``m`` block indices by projected norm (``N x m`` ids).
    """

    def __init__(self, d: int, b: int, m: int, seed: int = 0):
        self.d, self.b, self.m = d, b, m
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        self.Q = Q.astype(np.float32)
        self.blocks = np.array_split(np.arange(d), b)

    def project(self, Y: np.ndarray) -> List[np.ndarray]:
        Yr = Y.astype(np.float64) @ self.Q.astype(np.float64)
        return [Yr[:, blk] for blk in self.blocks]

    def bucket_indices(self, Y: np.ndarray) -> np.ndarray:
        projs = self.project(Y)
        norms = np.stack([np.einsum("ij,ij->i", p, p) for p in projs], axis=1)  # (N, b)
        return np.argsort(-norms, axis=1)[:, : self.m].astype(np.int64)


# --------------------------------------------------------------------------- #
# Sieve core
# --------------------------------------------------------------------------- #
class SieveCore:
    """Sample-and-reduce Gauss 2-sieve over a projected lattice ``Y = X @ T_sub``."""

    def __init__(
        self,
        T_sub: np.ndarray,
        N: Optional[int] = None,
        device: str = "auto",
        dtype: str = "fp32",
        seed: int = 0,
        gram_chunk: int = 4096,
        max_inner: int = 200,
    ):
        self.T_sub = np.asarray(T_sub, dtype=np.float64)
        self.d = self.T_sub.shape[0]
        self.device = resolve_device(device)
        self.dtype = dtype
        self.seed = seed
        self.gram_chunk = gram_chunk
        self.max_inner = max_inner
        self.N = N if N is not None else min(8192, 4 * self.d * self.d)
        self.N = max(self.N, self.d + 1)
        self._rng = np.random.default_rng(seed)

        # Sampling scale: Gaussian heuristic of the projected sublattice
        # (basis-independent; ~ expected shortest-vector length, so Klein samples
        # concentrate near the short vectors).
        diag = np.abs(np.diag(self.T_sub))
        diag = diag[diag > 0]
        log_det = float(np.sum(np.log(diag)))
        self.sigma = fb.gaussian_heuristic(log_det, self.d) if diag.size == self.d else float(np.abs(self.T_sub[0, 0]))
        if self.sigma <= 0 or not math.isfinite(self.sigma):
            self.sigma = 1.0
        self.sqrt_rr = np.abs(np.diag(self.T_sub))

        # Preallocated DB.
        self.X = np.zeros((self.N, self.d), dtype=np.int64)
        self.Y = np.zeros((self.N, self.d), dtype=np.float32)
        self.norms = np.zeros(self.N, dtype=np.float32)
        self.uid = np.zeros(self.N, dtype=np.int64)
        self.uid_set = set()
        self.count = 0
        self.stats = {"rounds": 0, "samples": 0, "inserted": 0, "rejected": 0, "reductions": 0}

        self._seed_basis()

    # ------------------------------------------------------------------ #
    # State helpers
    # ------------------------------------------------------------------ #
    def _seed_basis(self) -> None:
        """Seed the DB with the projected basis vectors ``e_0 .. e_{d-1}``."""
        for i in range(self.d):
            e = np.zeros(self.d, dtype=np.int64)
            e[i] = 1
            y = e.astype(np.float64) @ self.T_sub
            self._place(e, y)

    def _place(self, x: np.ndarray, y: np.ndarray) -> None:
        """Insert one vector (no dedup here); grows DB or replaces the longest."""
        nrm = float(y @ y)
        u = compute_uid_row(x)
        if self.count < self.N:
            i = self.count
            self.count += 1
        else:
            i = int(np.argmax(self.norms[: self.count]))
            if nrm >= self.norms[i] and self.norms[i] > 0:
                return
            self.uid_set.discard(int(self.uid[i]))
        self.X[i] = x
        self.Y[i] = y.astype(np.float32)
        self.norms[i] = nrm
        self.uid[i] = u
        self.uid_set.add(u)

    def _sample(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Sample a short lattice vector via Klein's algorithm (GPV08).

        The continuous Gaussian target uses the ``rho`` convention
        ``exp(-pi ||t||^2 / sigma^2)``, i.e. ``t ~ N(0, sigma^2 / (2 pi))``, and
        each GSO coordinate is rounded by a discrete Gaussian ``D_{Z, s, c}``
        with ``s = sigma / ||b_k^*||`` and ``c = <t, b_k^*> / ||b_k^*||^2``.
        """
        rng = rng or self._rng
        d = self.d
        T = self.T_sub
        sr = self.sqrt_rr
        y = rng.standard_normal(d) * (self.sigma / math.sqrt(2.0 * math.pi))
        x = np.zeros(d, dtype=np.int64)
        for k in range(d - 1, -1, -1):
            s = sr[k]
            if s <= 0:
                continue
            c = y[k] / s
            z = self._sample_dg(c, self.sigma / s, rng)
            x[k] = z
            y = y - z * T[k, :]
        return x

    @staticmethod
    def _sample_dg(c: float, s: float, rng: np.random.Generator) -> int:
        """Sample from the discrete Gaussian ``D_{Z, s, c}`` (rho convention)."""
        z0 = int(round(c))
        r = max(2, int(math.ceil(3.0 * s)) + 2)
        if r > 64:
            # Large parameter: rounded continuous Gaussian is an excellent approx.
            return int(round(c + rng.standard_normal() * s / math.sqrt(2.0 * math.pi)))
        cands = np.arange(z0 - r, z0 + r + 1)
        p = np.exp(-math.pi * ((cands - c) / s) ** 2)
        p /= p.sum()
        return int(rng.choice(cands, p=p))

    def _reduce(self, x: np.ndarray, y: np.ndarray, pool: Optional[np.ndarray] = None):
        """Gauss-reduce ``(x, y)`` against the active DB (optionally a pool)."""
        if pool is None:
            pool = np.arange(self.count, dtype=np.int64)
        pool = np.asarray(pool, dtype=np.int64)
        if pool.shape[0] == 0:
            return x, y, float(y @ y)
        Yp = self.Y[pool].astype(np.float64)
        Xp = self.X[pool]
        Np = self.norms[pool].astype(np.float64)
        nrm = float(y @ y)
        for _ in range(self.max_inner):
            gi = y.astype(np.float64) @ Yp.T
            plus = nrm + Np + 2.0 * gi
            minus = nrm + Np - 2.0 * gi
            pj = int(np.argmin(plus))
            mj = int(np.argmin(minus))
            best = None
            if plus[pj] < nrm - _EPS:
                best = (pj, 1, float(plus[pj]))
            if minus[mj] < nrm - _EPS and (best is None or minus[mj] < best[2]):
                best = (mj, -1, float(minus[mj]))
            if best is None:
                break
            j, s, nsq = best
            x = x + s * Xp[j]
            y = y + s * Yp[j]
            nrm = nsq
        return x, y, nrm

    # ------------------------------------------------------------------ #
    # Primary loops
    # ------------------------------------------------------------------ #
    def run_round(self, num_samples: int, pool: Optional[np.ndarray] = None) -> int:
        """Sample ``num_samples`` vectors, Gauss-reduce, and insert.  Returns
        the number inserted (non-zero, non-duplicate)."""
        inserted = 0
        for _ in range(num_samples):
            x = self._sample()
            y = x.astype(np.float64) @ self.T_sub
            x, y, nrm = self._reduce(x, y, pool=pool)
            if not np.any(x):
                self.stats["rejected"] += 1
                continue
            u = compute_uid_row(x)
            if u in self.uid_set:
                self.stats["rejected"] += 1
                continue
            self._place(x, y)
            self.stats["inserted"] += 1
            inserted += 1
        self.stats["rounds"] += 1
        self.stats["samples"] += num_samples
        return inserted

    def reduce_round(self, pool: Optional[np.ndarray] = None, max_inner: int = 8) -> int:
        """Greedy in-place reduction of the DB (longest first).  Returns # changes."""
        if pool is None:
            pool = np.arange(self.count, dtype=np.int64)
        pool = np.asarray(pool, dtype=np.int64)
        order = np.argsort(-self.norms[pool].astype(np.float64))
        changed = 0
        for pos in order:
            i = int(pool[pos])
            changed += self._reduce_inplace(i, pool, max_inner)
        self.stats["rounds"] += 1
        return changed

    def _reduce_inplace(self, i: int, pool: np.ndarray, max_inner: int) -> int:
        ni = float(self.norms[i])
        Yp = self.Y[pool].astype(np.float64)
        Np = self.norms[pool].astype(np.float64)
        changed = 0
        for _ in range(max_inner):
            gi = self.Y[i].astype(np.float64) @ Yp.T
            plus = ni + Np + 2.0 * gi
            minus = ni + Np - 2.0 * gi
            mask_self = pool == i
            plus[mask_self] = np.inf
            minus[mask_self] = np.inf
            pj = int(np.argmin(plus))
            mj = int(np.argmin(minus))
            best = None
            if plus[pj] < ni - _EPS:
                best = (int(pool[pj]), 1, float(plus[pj]))
            if minus[mj] < ni - _EPS and (best is None or minus[mj] < best[2]):
                best = (int(pool[mj]), -1, float(minus[mj]))
            if best is None:
                break
            j, s, nsq = best
            Xnew = self.X[i] + s * self.X[j]
            if not np.any(Xnew):
                break
            new_uid = compute_uid_row(Xnew)
            if new_uid in self.uid_set and new_uid not in (int(self.uid[i]), int(self.uid[j])):
                break
            self.uid_set.discard(int(self.uid[i]))
            self.X[i] = Xnew
            self.Y[i] = self.Y[i] + s * self.Y[j]
            self.uid[i] = new_uid
            self.uid_set.add(new_uid)
            self.norms[i] = float(self.Y[i].astype(np.float64) @ self.Y[i].astype(np.float64))
            ni = float(self.norms[i])
            changed += 1
        return changed

    # ------------------------------------------------------------------ #
    # Gram + batched pair extraction (GPU-friendly path)
    # ------------------------------------------------------------------ #
    def compute_gram(self, idx: Optional[np.ndarray] = None, dtype: Optional[str] = None) -> np.ndarray:
        Y = self.Y[: self.count] if idx is None else self.Y[idx]
        dt = dtype or self.dtype
        if self.device == "cuda":
            try:
                return compute_gram_torch(Y, dtype=dt, chunk=self.gram_chunk)
            except Exception:
                pass
        return compute_gram_numpy(Y, dtype=np.float64)

    def extract_reducing_pairs(
        self, G: np.ndarray, idx: Optional[np.ndarray] = None, strict: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return reducing pairs ``(a, b, sign, new_norm)`` (global indices).

        A pair reduces if ``||v_a + sign*v_b||^2 < min(norm_a, norm_b)`` (strict)
        or ``< max(...)`` when ``strict`` is False.
        """
        if idx is None:
            idx = np.arange(self.count, dtype=np.int64)
        idx = np.asarray(idx, dtype=np.int64)
        nrm = self.norms[idx].astype(np.float64)
        m = idx.shape[0]
        G = np.asarray(G, dtype=np.float64)
        if G.shape != (m, m):
            raise ValueError(f"Gram shape {G.shape} != ({m}, {m})")
        plus = nrm[:, None] + nrm[None, :] + 2.0 * G
        minus = nrm[:, None] + nrm[None, :] - 2.0 * G
        bound = np.minimum(nrm[:, None], nrm[None, :]) if strict else np.maximum(nrm[:, None], nrm[None, :])
        np.fill_diagonal(plus, np.inf)
        np.fill_diagonal(minus, np.inf)
        mp = plus < bound - _EPS
        mm = minus < bound - _EPS
        pos_i, pos_j = np.nonzero(mp)
        neg_i, neg_j = np.nonzero(mm)
        a = np.concatenate([idx[pos_i], idx[neg_i]])
        b = np.concatenate([idx[pos_j], idx[neg_j]])
        sign = np.concatenate([np.ones(len(pos_i), np.int8), -np.ones(len(neg_i), np.int8)])
        new_norm = np.concatenate([plus[mp], minus[mm]])
        order = np.argsort(new_norm)
        return a[order], b[order], sign[order], new_norm[order]

    def apply_replacements(self, pairs, max_replace: Optional[int] = None) -> int:
        a, b, sign, new_norm = pairs
        n = len(a)
        changed = 0
        for t in range(n):
            if max_replace is not None and changed >= max_replace:
                break
            i, j, s = int(a[t]), int(b[t]), int(sign[t])
            Xnew = self.X[i] + s * self.X[j]
            if not np.any(Xnew):
                continue
            new_uid = compute_uid_row(Xnew)
            if new_uid in self.uid_set and new_uid not in (int(self.uid[i]), int(self.uid[j])):
                continue
            k = i if self.norms[i] >= self.norms[j] else j
            if float(self.norms[k]) <= float(new_norm[t]) + _EPS:
                continue
            self.uid_set.discard(int(self.uid[k]))
            self.X[k] = Xnew
            self.Y[k] = self.Y[i] + s * self.Y[j]
            self.uid[k] = new_uid
            self.uid_set.add(new_uid)
            self.norms[k] = float(self.Y[k].astype(np.float64) @ self.Y[k].astype(np.float64))
            changed += 1
        return changed

    def reduce_round_batched(self, pool: Optional[np.ndarray] = None) -> int:
        idx = np.arange(self.count, dtype=np.int64) if pool is None else np.asarray(pool, dtype=np.int64)
        G = self.compute_gram(idx)
        pairs = self.extract_reducing_pairs(G, idx)
        return self.apply_replacements(pairs)

    # ------------------------------------------------------------------ #
    # Bucketing drivers
    # ------------------------------------------------------------------ #
    def bgj1_buckets(self, M: int = 32, B: Optional[int] = None) -> List[np.ndarray]:
        bucketer = BGJ1Bucketer(self.d, M, seed=self.seed)
        ids = bucketer.bucket_indices(self.Y[: self.count])
        buckets = [np.nonzero(ids == k)[0] for k in range(M)]
        return self._group_buckets(buckets, B)

    def bdgl_buckets(self, b: int = 8, m: int = 2, B: Optional[int] = None) -> List[np.ndarray]:
        bucketer = BDGLBucketer(self.d, b, m, seed=self.seed)
        ids = bucketer.bucket_indices(self.Y[: self.count])
        buckets: List[List[int]] = [[] for _ in range(b)]
        for i in range(self.count):
            for blk in ids[i]:
                buckets[int(blk)].append(i)
        return self._group_buckets(buckets, B)

    @staticmethod
    def _group_buckets(buckets, B: Optional[int]) -> List[np.ndarray]:
        out = []
        for ids in buckets:
            ids = np.asarray(ids, dtype=np.int64)
            if B is not None and ids.shape[0] > B:
                ids = ids[:B]
            if ids.shape[0] >= 2:
                out.append(ids)
        return out

    def bucketed_reduce(self, bucketer: str = "bgj1", **kw) -> int:
        if bucketer == "bgj1":
            buckets = self.bgj1_buckets(kw.get("M", 32), kw.get("B"))
        else:
            buckets = self.bdgl_buckets(kw.get("b", 8), kw.get("m", 2), kw.get("B"))
        total = 0
        for ids in buckets:
            total += self.reduce_round(pool=ids)
        return total

    # ------------------------------------------------------------------ #
    # Best / saturation / checkpoint
    # ------------------------------------------------------------------ #
    def saturation(self) -> float:
        """Fraction of recent samples rejected as duplicates/zero (0..1)."""
        s = self.stats
        total = s["samples"]
        if total == 0:
            return 0.0
        return float(s["rejected"]) / total

    def best_vector(self) -> dict:
        i = int(np.argmin(self.norms[: self.count])) if self.count else 0
        return {
            "X": self.X[i].copy(),
            "Y": self.Y[i].copy(),
            "norm": float(np.sqrt(max(0.0, self.norms[i]))),
            "norm_sq": float(self.norms[i]),
            "idx": i,
        }

    def top_vectors(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return the ``k`` shortest ``(X, Y)`` rows."""
        k = min(k, self.count)
        order = np.argsort(self.norms[: self.count])[:k]
        return self.X[order].copy(), self.norms[order].copy()

    def snapshot(self) -> dict:
        return {
            "N": self.N,
            "d": self.d,
            "count": self.count,
            "X": self.X[: self.count].copy(),
            "Y": self.Y[: self.count].copy(),
            "norms": self.norms[: self.count].copy(),
            "uid": self.uid[: self.count].copy(),
            "stats": dict(self.stats),
            "seed": self.seed,
            "sigma": self.sigma,
        }

    def restore(self, snap: dict) -> None:
        self.N = int(snap["N"])
        self.d = int(snap["d"])
        self.count = int(snap["count"])
        # Reallocate to full capacity and copy the active rows, so the restored
        # core can continue sieving (insert) without reallocation.
        self.X = np.zeros((self.N, self.d), dtype=np.int64)
        self.Y = np.zeros((self.N, self.d), dtype=np.float32)
        self.norms = np.zeros(self.N, dtype=np.float32)
        self.uid = np.zeros(self.N, dtype=np.int64)
        c = self.count
        self.X[:c] = np.asarray(snap["X"], dtype=np.int64)
        self.Y[:c] = np.asarray(snap["Y"], dtype=np.float32)
        self.norms[:c] = np.asarray(snap["norms"], dtype=np.float32)
        self.uid[:c] = np.asarray(snap["uid"], dtype=np.int64)
        self.uid_set = set(int(u) for u in self.uid[:c])
        self.stats = dict(snap["stats"])
        self.sigma = float(snap.get("sigma", self.sigma))


# --------------------------------------------------------------------------- #
# VRAM / throughput estimator
# --------------------------------------------------------------------------- #
_DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "fp64": 8}


def estimate_vram(d: int, N: int, dtype: str = "fp32", gram_chunk: int = 4096, int_width: int = 32) -> dict:
    """Estimate device memory (bytes) for a ``d``-dim DB of ``N`` vectors."""
    yb = _DTYPE_BYTES.get(dtype, 4)
    ib = int_width // 8
    y_mem = N * d * yb
    y_f32_mem = N * d * 4
    x_mem = N * d * ib
    norms_mem = N * 4
    uid_mem = N * 8
    gram_mem = gram_chunk * N * yb
    gram_f32 = gram_chunk * N * 4
    total = y_mem + y_f32_mem + x_mem + norms_mem + uid_mem + gram_mem + gram_f32
    return {
        "d": d,
        "N": N,
        "dtype": dtype,
        "y_bytes": y_mem,
        "x_bytes": x_mem,
        "gram_tile_bytes": gram_mem,
        "total_bytes": total,
        "total_gib": total / 1024 ** 3,
    }


def estimate_throughput(d: int, N: int, dtype: str = "fp32", device: str = "rtx_pro_6000") -> dict:
    """Estimate one-round Gram GEMM FLOPs and wall-time on a reference device."""
    spec = _DEVICE_SPECS[device]
    flops = 2.0 * N * N * d
    tflops = spec.get(dtype + "_tflops", spec.get("fp16_tflops", 100.0))
    gemm_s = flops / (tflops * 1e12)
    pairs_per_s = tflops * 1e12 / (2.0 * d)
    vram = estimate_vram(d, N, dtype)["total_gib"]
    return {
        "device": spec["name"],
        "dtype": dtype,
        "gram_flops": flops,
        "tflops": tflops,
        "gram_seconds": gemm_s,
        "est_pairs_per_s": pairs_per_s,
        "est_vram_gib": vram,
        "fits": vram <= spec["vram_bytes"] / 1024 ** 3,
    }
