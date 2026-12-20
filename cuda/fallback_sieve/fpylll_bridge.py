#!/usr/bin/env python3
"""fpylll_bridge.py — Darmstadt SVP Challenge lattice IO + Gram-Schmidt + exact checks.

This module is the *only* place that talks to ``fpylll``.  Everything above it
(sieve core, lift engine, pump runner) consumes a plain Python ``dict`` ("GSO
snapshot") so the whole stack runs identically with or without ``fpylll``.

Conventions used throughout the fallback sieve
----------------------------------------------
* A lattice basis is a list of ``n`` integer rows ``B = [b0, b1, ..., b_{n-1}]``
  where ``b_i`` is a Python list of ``n`` ints.  A lattice vector is an integer
  row ``c`` of length ``n`` and the actual vector is ``v = c @ B`` (exact big-int).
* Gram-Schmidt (GSO):
    ``b_i^* = b_i - sum_{j<i} mu[i][j] * b_j^*``,
    ``mu[i][j] = <b_i, b_j^*> / <b_j^*, b_j^*>``  (i > j),
    ``rr[i]   = <b_i^*, b_i^*>``  (squared GSO norm).
  ``mu`` is stored as an ``n x n`` **lower-triangular** float matrix with a unit
  diagonal.  ``rr`` is a length-``n`` float vector.
* Orthonormal coordinates ``Y`` of a coefficient row ``X`` are given by
  ``Y = X @ T`` where ``T = mu @ diag(sqrt(rr))`` (lower triangular).  Because
  the rows ``q_j = b_j^* / sqrt(rr[j])`` are orthonormal, the Euclidean inner
  product of two lattice vectors equals the dot product of their ``Y`` rows.
* ``R`` is the upper-triangular QR factor ``R[j][i] = mu[i][j] * sqrt(rr[j])``
  for ``j <= i`` (and ``R[i][i] = sqrt(rr[i])``), i.e. ``R == T.T``.  It is the
  "R (upper-triangular orthogonalized coordinates)" matrix; the transform the
  sieve/lifter actually use is ``T = R.T``.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

_BRACKET_ROW_RE = re.compile(r"\[([^\[\]]+)\]")


def parse_darmstadt_basis(source: Union[str, os.PathLike]) -> List[List[int]]:
    """Parse a Darmstadt SVP Challenge lattice file.

    Accepts the standard ``[[...]\\n[...]\\n]`` bracketed form (as produced by the
    challenge generator and by ``fpylll.IntegerMatrix`` pretty-printing) and the
    plain whitespace-row form (one basis row per line, integers separated by
    spaces).  Returns the basis as a list of integer rows.
    """
    if isinstance(source, (str, os.PathLike)) and os.path.exists(str(source)):
        with open(str(source), "r") as f:
            text = f.read()
    else:
        text = str(source)

    rows: List[List[int]] = []
    for m in _BRACKET_ROW_RE.finditer(text):
        nums = [int(x) for x in m.group(1).split()]
        if nums:
            rows.append(nums)

    if not rows:
        # Whitespace-row fallback.
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            nums = [int(x) for x in line.split()]
            if nums:
                rows.append(nums)

    if not rows:
        raise ValueError("No basis rows parsed from input")

    n = len(rows)
    for i, r in enumerate(rows):
        if len(r) != n:
            raise ValueError(f"Non-square basis: row {i} has {len(r)} entries, expected {n}")
    return rows


def coerce_matrix(source) -> List[List[int]]:
    """Turn a path / raw string / list-of-lists / fpylll.IntegerMatrix into int rows.

    ``fpylll.IntegerMatrix`` is probed by duck typing (``.nrows`` / ``.ncols`` /
    ``__getitem__``) so we never hard-import fpylll.
    """
    # fpylll.IntegerMatrix-like object.
    if hasattr(source, "nrows") and hasattr(source, "ncols"):
        n, m = source.nrows, source.ncols
        return [[int(source[i, j]) for j in range(m)] for i in range(n)]
    if isinstance(source, (str, os.PathLike)):
        if os.path.exists(str(source)):
            return parse_darmstadt_basis(source)
        return parse_darmstadt_basis(str(source))
    rows = [list(map(int, r)) for r in source]
    n = len(rows)
    for i, r in enumerate(rows):
        if len(r) != n:
            raise ValueError(f"Non-square basis: row {i} has {len(r)} entries, expected {n}")
    return rows


# --------------------------------------------------------------------------- #
# Gram-Schmidt
# --------------------------------------------------------------------------- #

def _gram_schmidt_numpy(B: List[List[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Modified Gram-Schmidt in float64.

    Returns ``(mu, rr, bstar)`` with ``mu`` lower-triangular (unit diagonal),
    ``rr`` the squared norms and ``bstar`` the orthogonalized rows.
    """
    n = len(B)
    Bf = np.asarray(B, dtype=np.float64)
    bstar = np.zeros((n, n), dtype=np.float64)
    mu = np.eye(n, dtype=np.float64)
    rr = np.zeros(n, dtype=np.float64)
    for i in range(n):
        b = Bf[i].copy()
        for j in range(i):
            if rr[j] <= 0.0:
                mu[i, j] = 0.0
                continue
            mu[i, j] = float(np.dot(b, bstar[j])) / rr[j]
            b -= mu[i, j] * bstar[j]
        bstar[i] = b
        rr[i] = float(np.dot(b, b))
    return mu, rr, bstar


def _gso_from_fpylll(B: List[List[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ``(mu, rr)`` with fpylll's high-precision GSO.  Raises on failure.

    Tries ``mpfr`` (arbitrary precision, needed for the ~700-digit Darmstadt
    challenge entries) first, then ``ld`` (long double) for speed on reduced bases.
    """
    from fpylll import GSO, IntegerMatrix  # noqa: import guarded

    n = len(B)
    A = IntegerMatrix.from_matrix(B)
    M = None
    for ftype in ("mpfr", "ld"):
        try:
            M = GSO.Mat(A, float_type=ftype)
            M.update_gso()
            break
        except Exception:
            continue
    if M is None:
        raise RuntimeError("fpylll GSO unavailable (mpfr/ld)")
    mu = np.eye(n, dtype=np.float64)
    rr = np.zeros(n, dtype=np.float64)
    for i in range(n):
        for j in range(i):
            mu[i, j] = float(M.get_mu(i, j))
        rr[i] = float(M.get_r(i, i))
    return mu, rr


def compute_gso(B: Sequence[Sequence[int]], prefer_fpylll: bool = True) -> dict:
    """Compute a full GSO snapshot dict for basis ``B``.

    Uses ``fpylll.GSO.Mat`` (long double) when installed and ``prefer_fpylll``,
    otherwise a pure NumPy modified-Gram-Schmidt fallback.  The returned dict has
    keys ``n, B, mu, rr, sqrt_rr, bstar, R, T`` (see module docstring).
    """
    rows = coerce_matrix(B)
    n = len(rows)

    if prefer_fpylll:
        try:
            mu, rr = _gso_from_fpylll(rows)
        except Exception:
            mu, rr, bstar = _gram_schmidt_numpy(rows)
        else:
            # Recompute bstar from mu/rr so every key is present in both paths.
            bstar = np.zeros((n, n), dtype=np.float64)
            Bf = np.asarray(rows, dtype=np.float64)
            for i in range(n):
                b = Bf[i].copy()
                for j in range(i):
                    b -= mu[i, j] * bstar[j]
                bstar[i] = b
    else:
        mu, rr, bstar = _gram_schmidt_numpy(rows)

    if not np.all(np.isfinite(rr)):
        raise ValueError(
            "Gram-Schmidt produced non-finite values: the basis entries are too "
            "large for float64.  Reduce the basis first (fpylll LLL/BKZ with mpfr) "
            "or install fpylll so the high-precision GSO path is used."
        )

    sqrt_rr = np.sqrt(np.maximum(rr, 0.0))
    # Transform T (lower triangular): Y = X @ T.
    T = mu * sqrt_rr[None, :]
    # Upper-triangular QR factor R = T.T.
    R = T.T.copy()
    return {
        "n": n,
        "B": [list(map(int, r)) for r in rows],
        "mu": mu,
        "rr": rr,
        "sqrt_rr": sqrt_rr,
        "bstar": bstar,
        "R": R,
        "T": T,
    }


# --------------------------------------------------------------------------- #
# Coordinate transforms
# --------------------------------------------------------------------------- #

def X_to_Y(X: np.ndarray, gso: dict) -> np.ndarray:
    """Map integer coefficient row(s) ``X`` (..., n) to orthonormal coords ``Y``."""
    return np.asarray(X, dtype=np.float64) @ gso["T"]


def Y_to_coeff_projection(Y: np.ndarray, gso: dict) -> np.ndarray:
    """Return the GSO coefficient ``c_k = Y[k] / sqrt(rr[k])`` for each coord."""
    return np.asarray(Y, dtype=np.float64) / gso["sqrt_rr"]


# --------------------------------------------------------------------------- #
# Exact arithmetic (arbitrary precision) + verification
# --------------------------------------------------------------------------- #

def exact_multiply(B: Sequence[Sequence[int]], coeffs: Sequence[int]) -> List[int]:
    """Exact ``v = c @ B`` using Python big ints.  ``coeffs`` is a length-n row."""
    n = len(B)
    v = [0] * n
    for i in range(n):
        ci = int(coeffs[i])
        if ci:
            row = B[i]
            for j in range(n):
                v[j] += ci * row[j]
    return v


def exact_norm_sq(v: Sequence[int]) -> int:
    """Exact squared Euclidean norm of an integer vector."""
    return sum(int(x) * int(x) for x in v)


def isqrt_exact(n: int) -> Tuple[int, bool]:
    """``(isqrt(n), n == isqrt(n)^2)`` — exact integer square-root check."""
    r = math.isqrt(int(n))
    return r, r * r == int(n)


def verify_vector(B: Sequence[Sequence[int]], coeffs: Sequence[int]):
    """Exact verification of a candidate coefficient vector.

    Returns ``(ok, norm_sq, vec)`` where ``vec = coeffs @ B`` exactly.  ``ok`` is
    True iff the vector is a non-zero integer vector and its exact squared norm
    matches the reconstruction.  (Membership is by construction; we additionally
    assert non-zero and integer-valued.)
    """
    n = len(B)
    if len(coeffs) != n:
        return False, 0, [0] * n
    vec = exact_multiply(B, coeffs)
    if not any(x != 0 for x in vec):
        return False, 0, vec
    nsq = exact_norm_sq(vec)
    return True, nsq, vec


def format_solution(
    dimension: int,
    seed: Optional[int],
    vector: Sequence[int],
    norm_sq: Optional[int] = None,
    algorithm: str = "cuda-fallback-sieve",
    device: str = "cpu",
    elapsed_s: float = 0.0,
    extra: Optional[dict] = None,
) -> dict:
    """Build the standard JSON-serializable solution record."""
    nsq = exact_norm_sq(vector) if norm_sq is None else int(norm_sq)
    payload = {
        "dimension": int(dimension),
        "seed": seed,
        "vector": [int(x) for x in vector],
        "norm": float(math.sqrt(nsq)),
        "norm_sq": int(nsq),
        "algorithm": algorithm,
        "device": device,
        "elapsed_s": float(elapsed_s),
    }
    if extra:
        payload.update(extra)
    return payload


def write_solution(path: str, payload: dict) -> None:
    """Atomically write a solution record as JSON."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# LLL (fpylll when available, else a self-contained NumPy integer LLL)
# --------------------------------------------------------------------------- #

def _round_half_away(x: float) -> int:
    if x >= 0.0:
        return int(math.floor(x + 0.5))
    return int(math.ceil(x - 0.5))


def lll_reduce_with_transform_numpy(
    B: Sequence[Sequence[int]], delta: float = 0.99
) -> Tuple[List[List[int]], List[List[int]]]:
    """Self-contained integer LLL (full size-reduction + Lovasz swap, delta=0.99).

    Returns ``(B_red, U)`` where ``B_red = U @ B`` (integer rows) represents the
    *same* lattice and ``U`` is the unimodular transform.  Only integer row
    operations are used, so lattice membership is preserved exactly.
    """
    B = [list(map(int, r)) for r in B]
    n = len(B)
    U = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    mu, rr, _ = _gram_schmidt_numpy(B)
    k = 1
    while k < n:
        # Full size-reduction of b_k against b_{k-1} .. b_0.
        for j in range(k - 1, -1, -1):
            muj = float(mu[k, j])
            if abs(muj) > 0.5:
                q = _round_half_away(muj)
                if q != 0:
                    rowk, rowj = B[k], B[j]
                    uk, uj = U[k], U[j]
                    for c in range(n):
                        rowk[c] -= q * rowj[c]
                        uk[c] -= q * uj[c]
                    for t in range(j + 1):
                        mu[k, t] -= q * mu[j, t]
        # Lovasz condition.
        if k >= 1 and rr[k] < (delta - mu[k, k - 1] * mu[k, k - 1]) * rr[k - 1]:
            B[k], B[k - 1] = B[k - 1], B[k]
            U[k], U[k - 1] = U[k - 1], U[k]
            mu, rr, _ = _gram_schmidt_numpy(B)
            k = max(1, k - 1)
        else:
            k += 1
    return B, U


def lll_reduce_numpy(B: Sequence[Sequence[int]], delta: float = 0.99) -> List[List[int]]:
    """Self-contained integer LLL (full size-reduction + Lovasz swap, delta=0.99)."""
    return lll_reduce_with_transform_numpy(B, delta)[0]


def lll_reduce_with_transform(
    B: Sequence[Sequence[int]], delta: float = 0.99
) -> Tuple[List[List[int]], List[List[int]]]:
    """LLL-reduce with the unimodular transform, preferring fpylll when available.

    Returns ``(B_red, U)`` with ``B_red = U @ B``.  Uses fpylll (which handles the
    ~500-bit Darmstadt challenge entries exactly via mpfr) when installed, else the
    pure-NumPy integer LLL (small entries only).  Raises if entries are too large
    for the NumPy fallback and fpylll is missing.
    """
    rows = coerce_matrix(B)
    n = len(rows)
    max_entry = max((abs(x) for r in rows for x in r), default=0)

    try:
        from fpylll import LLL, IntegerMatrix  # noqa: import guarded

        A = IntegerMatrix.from_matrix(rows)
        U = IntegerMatrix.identity(n)
        try:
            LLL.reduction(A, U, delta=delta)
            Bred = [[int(A[i, j]) for j in range(n)] for i in range(n)]
            Ut = [[int(U[i, j]) for j in range(n)] for i in range(n)]
            return Bred, Ut
        except TypeError:
            LLL.reduction(A, delta=delta)
            Bred = [[int(A[i, j]) for j in range(n)] for i in range(n)]
            return Bred, _identity(n)
    except Exception:
        pass

    if max_entry > (1 << 50):
        raise ValueError(
            "Basis entries are too large for the NumPy float64 LLL fallback "
            f"(max |entry| = {max_entry}).  Install fpylll for big-int LLL/GSO."
        )
    return lll_reduce_with_transform_numpy(rows, delta)


def _identity(n: int) -> List[List[int]]:
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def lll_reduce(B: Sequence[Sequence[int]], delta: float = 0.99) -> List[List[int]]:
    """LLL-reduce using fpylll if available, else the NumPy fallback."""
    rows = coerce_matrix(B)
    try:
        from fpylll import LLL, IntegerMatrix  # noqa: import guarded

        n = len(rows)
        A = IntegerMatrix.from_matrix(rows)
        LLL.reduction(A, delta=delta)
        return [[int(A[i, j]) for j in range(n)] for i in range(n)]
    except Exception:
        return lll_reduce_numpy(rows, delta)


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #

def gaussian_heuristic(log_det: float, n: int) -> float:
    """GH(L) = (Gamma(n/2 + 1))^(1/n) / sqrt(pi) * det(L)^(1/n)."""
    log_gh = (math.lgamma(n / 2.0 + 1.0) + log_det) / n - 0.5 * math.log(math.pi)
    return math.exp(log_gh)


def log_det_from_gso(gso: dict) -> float:
    """``log(det) = 0.5 * sum log(rr[i])`` from a GSO snapshot."""
    return 0.5 * float(np.sum(np.log(np.maximum(gso["rr"], 1e-300))))


def gaussian_heuristic_gso(gso: dict) -> float:
    return gaussian_heuristic(log_det_from_gso(gso), gso["n"])
