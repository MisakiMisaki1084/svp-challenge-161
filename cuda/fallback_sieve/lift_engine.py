#!/usr/bin/env python3
"""lift_engine.py — Batched Dim-4-Free Babai Nearest-Plane Lifter.

Lifts short sieve vectors (and candidate sums ``v_i ± v_j``) from the *active*
sublattice ``[l, r)`` down to ``[0, r)`` by greedily rounding the top ``l``
Gram-Schmidt coordinates with Babai's nearest-plane algorithm.

Math (see ``fpylll_bridge`` module docstring for conventions)
---------------------------------------------------------------
A sieve vector lives in the projected sublattice spanned by basis vectors
``b_l .. b_{r-1}``; its integer coordinates have support only in ``[l, r)``.
In orthonormal coordinates ``Y = X @ T`` the head coordinates ``Y[0:l]`` are a
*deterministic projection* of the vector onto ``q_0 .. q_{l-1}``.  Babai lifting
rounds each head coefficient ``c_k = Y[k]/sqrt(rr[k])`` to the nearest integer
``x_k = -round(c_k)`` (for ``k = l-1 .. 0``) and adds ``x_k`` to ``X[k]``.  Because
``T`` is lower-triangular, adding ``x_k`` only perturbs coordinates ``<= k``, so a
single descending pass yields the nearest-plane (Babai) lift to ``[0, r)``.

The class keeps the exact integer coordinates (Python/NumPy int64) as the source
of truth and never trusts floats for lattice membership: every lifted vector can
be reconstructed exactly as ``v = X @ B`` with big ints.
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


def _rint(x: np.ndarray) -> np.ndarray:
    """Round half away from zero -> int64 (deterministic across NumPy versions)."""
    return np.where(x >= 0.0, np.floor(x + 0.5), np.ceil(x - 0.5)).astype(np.int64)


def _resolve_backend(device: str) -> Tuple[object, str]:
    """Return ``(module, kind)`` where kind is 'numpy' or 'torch'."""
    if device in ("cuda", "torch"):
        try:
            import torch  # noqa: import guarded

            if torch.cuda.is_available():
                return torch, "torch"
        except Exception:
            pass
    return np, "numpy"


class BabaiLifter:
    """Babai nearest-plane lifter over a GSO snapshot."""

    def __init__(self, gso: dict, device: str = "numpy", int_dtype=np.int64):
        self.gso = gso
        self.n = gso["n"]
        self.T = np.asarray(gso["T"], dtype=np.float64)
        self.sqrt_rr = np.asarray(gso["sqrt_rr"], dtype=np.float64)
        self.B = gso["B"]
        self.device = device
        self.int_dtype = int_dtype
        # Global best tracking.
        self.best_norm_sq = None
        self.best_vec = None
        self.best_coeffs = None

    # ------------------------------------------------------------------ #
    # Core lift
    # ------------------------------------------------------------------ #
    def lift_batch(
        self, X_sub: np.ndarray, l: int, r: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Lift a batch of sublattice vectors to ``[0, r)``.

        ``X_sub`` is ``(N, d)`` int64 with ``d = r - l`` giving the integer
        coefficients in basis ``[l, r)``.  Returns ``(X_full, Y_full)`` both
        ``(N, n)``: ``X_full`` has support in ``[0, r)`` and ``Y_full`` are the
        orthonormal coordinates.
        """
        X_sub = np.asarray(X_sub, dtype=self.int_dtype)
        if X_sub.ndim == 1:
            X_sub = X_sub[None, :]
        N, d = X_sub.shape
        n = self.n
        assert d == r - l, f"X_sub dim {d} != r-l = {r - l}"

        X = np.zeros((N, n), dtype=self.int_dtype)
        X[:, l:r] = X_sub

        if self.device in ("cuda", "torch"):
            try:
                return self._lift_batch_torch(X, X_sub, l, r)
            except Exception:
                pass  # silent fallback to NumPy

        Y = X_sub.astype(np.float64) @ self.T[l:r, :]  # (N, n)
        for k in range(l - 1, -1, -1):
            sr = self.sqrt_rr[k]
            if sr <= 0.0:
                continue
            c = Y[:, k] / sr
            x = -_rint(c)
            if np.any(x != 0):
                X[:, k] += x
                Y += x[:, None].astype(np.float64) * self.T[k, :][None, :]
        return X, Y

    def _lift_batch_torch(self, X, X_sub, l, r):
        import torch

        T = torch.as_tensor(self.T, dtype=torch.float64, device="cuda")
        sr = torch.as_tensor(self.sqrt_rr, dtype=torch.float64, device="cuda")
        Xt = torch.as_tensor(X, dtype=torch.int64, device="cuda")
        Xs = torch.as_tensor(X_sub, dtype=torch.int64, device="cuda")
        Yt = torch.matmul(Xs.to(torch.float64), T[l:r, :])
        for k in range(l - 1, -1, -1):
            s = sr[k]
            if s.item() <= 0.0:
                continue
            c = Yt[:, k] / s
            x = -torch.where(c >= 0, torch.floor(c + 0.5), torch.ceil(c - 0.5)).to(torch.int64)
            if torch.any(x != 0):
                Xt[:, k] += x
                Yt += x[:, None].to(torch.float64) * T[k, :][None, :]
        return Xt.cpu().numpy(), Yt.cpu().numpy()

    # ------------------------------------------------------------------ #
    # Candidate sums v_i ± v_j
    # ------------------------------------------------------------------ #
    def lift_sums(
        self, X_i: np.ndarray, X_j: np.ndarray, l: int, r: int, signs=(1, -1)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Lift the candidate sums ``X_i + s * X_j`` for ``s in signs``.

        ``X_i`` / ``X_j`` are ``(N, d)`` sublattice coefficient batches.  Returns
        ``(X_full, Y_full)`` for the stacked sum batch ``(len(signs) * N, n)``.
        """
        X_i = np.asarray(X_i, dtype=self.int_dtype)
        X_j = np.asarray(X_j, dtype=self.int_dtype)
        sums = [X_i + s * X_j for s in signs]
        X_sub = np.concatenate(sums, axis=0)
        return self.lift_batch(X_sub, l, r)

    # ------------------------------------------------------------------ #
    # Exact evaluation + early stop
    # ------------------------------------------------------------------ #
    def evaluate(
        self,
        X_sub: np.ndarray,
        l: int,
        r: int,
        top_k: int = 16,
        target_norm_sq: Optional[int] = None,
    ) -> dict:
        """Lift a batch, rank by float norm, exact-evaluate the top candidates.

        Returns a dict with ``best_norm_sq``, ``best_vec``, ``best_coeffs``,
        ``results`` (exact, sorted) and ``early_stop`` (True iff a candidate is
        non-zero with ``norm_sq < target_norm_sq``).  Updates the global best.
        """
        X_sub = np.asarray(X_sub, dtype=self.int_dtype)
        if X_sub.ndim == 1:
            X_sub = X_sub[None, :]
        X_full, Y_full = self.lift_batch(X_sub, l, r)
        float_norms = np.einsum("ij,ij->i", Y_full, Y_full)
        k = min(top_k, X_full.shape[0])
        order = np.argsort(float_norms)[:k]

        results = []
        early_stop = False
        for idx in order:
            coeffs = [int(x) for x in X_full[idx]]
            vec = fb.exact_multiply(self.B, coeffs)
            nsq = fb.exact_norm_sq(vec)
            if nsq == 0:
                continue
            results.append((nsq, vec, coeffs))
            if self.best_norm_sq is None or nsq < self.best_norm_sq:
                self.best_norm_sq = nsq
                self.best_vec = vec
                self.best_coeffs = coeffs
            if target_norm_sq is not None and nsq < target_norm_sq:
                early_stop = True

        results.sort(key=lambda t: t[0])
        return {
            "best_norm_sq": self.best_norm_sq,
            "best_vec": self.best_vec,
            "best_coeffs": self.best_coeffs,
            "results": results,
            "early_stop": early_stop,
        }

    def projected_norm(self, X_sub: np.ndarray, l: int, r: int) -> np.ndarray:
        """Float projected squared norm ``sum_{j in [l, r)} Y[j]^2`` of a batch."""
        X_sub = np.asarray(X_sub, dtype=np.float64)
        if X_sub.ndim == 1:
            X_sub = X_sub[None, :]
        Y = X_sub @ self.T[l:r, l:r]
        return np.einsum("ij,ij->i", Y, Y)


def make_lifter(gso: dict, device: str = "numpy") -> BabaiLifter:
    return BabaiLifter(gso, device=device)
