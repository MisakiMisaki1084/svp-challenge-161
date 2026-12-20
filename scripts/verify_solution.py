#!/usr/bin/env python3
"""Exact arbitrary-precision verification for Darmstadt SVP Challenge vectors.

Verifies without any floating-point rounding in membership, rounding, or target checks:
1. Basis matrix is non-empty, square (d x d), with exact Python int entries.
2. Candidate vector has exact dimension d, exact int coordinates (no bool/float), and is non-zero.
3. Exact lattice membership v = c * B (row-vector convention, Darmstadt standard):
   - O(d) exact congruence + reconstruction fast-path for canonical Darmstadt HNF bases (p > 0),
   - O(d^2) exact integer triangular solve for general triangular bases,
   - Exact Fraction Gaussian elimination fallback for arbitrary full-rank integer bases,
   - Always followed by explicit exact integer reconstruction sum_i c_i * B[i] == v.
4. 100% pure-integer exact squared norm `norm_sq = sum(x_i^2)`, exact integer-rounded norm
   via `math.isqrt`, exact rational target comparisons (`as_integer_ratio()`), and
   safe dynamic-precision Decimal display formatting.
"""

from __future__ import annotations

import argparse
import decimal
import json
import math
import re
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Exact reference for Darmstadt dim-161 baseline Hall of Fame entry id=45 (displayed as 3344)
HOF_DIM161_ID45_NORM_SQ = 11179576  # sqrt = 3343.5872951068587... (rounds to 3344)
HOF_DIM161_ROUNDED_CUTOFF_SQ = 11178992  # floor(3343.5^2) = 11178992 -> rounds to <= 3343


def _is_exact_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _json_loads_no_duplicate_keys(text: str, source: str) -> Any:
    def _hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {source}")
            out[k] = v
        return out

    return json.loads(text, object_pairs_hook=_hook)


def parse_basis_text(text: str, source: str = "<basis>") -> List[List[int]]:
    """Strictly parse Darmstadt SVP Challenge basis text ([[...]\n[...]\n])."""
    stripped = text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        raise ValueError(f"Malformed outer matrix brackets in {source}")
    inner = stripped[1:-1].strip()
    if not inner:
        raise ValueError(f"Empty matrix in {source}")

    rows: List[List[int]] = []
    pos = 0
    n_len = len(inner)
    while pos < n_len:
        while pos < n_len and inner[pos].isspace():
            pos += 1
        if pos >= n_len:
            break
        if inner[pos] != "[":
            raise ValueError(f"Unexpected content outside row brackets in {source}")
        end = inner.find("]", pos + 1)
        if end == -1:
            raise ValueError(f"Unclosed row bracket in {source}")
        row_body = inner[pos + 1 : end].strip()
        if "[" in row_body:
            raise ValueError(f"Nested bracket inside row in {source}")
        if not row_body:
            raise ValueError(f"Empty row bracket [] in {source}")
        tokens = row_body.split()
        row: List[int] = []
        for tok in tokens:
            if not re.fullmatch(r"[+-]?\d+", tok):
                raise ValueError(f"Non-integer basis entry in {source}")
            row.append(int(tok))
        rows.append(row)
        pos = end + 1

    if not rows:
        raise ValueError(f"No basis rows parsed from {source}")
    d = len(rows)
    for idx, row in enumerate(rows):
        if len(row) != d:
            raise ValueError(f"Non-square basis in {source}: row {idx} len={len(row)} != {d}")
    return rows


def parse_basis(path: Union[str, Path]) -> List[List[int]]:
    """Parse a Darmstadt SVP Challenge basis file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    return parse_basis_text(text, source=p.name)


def _validate_int_list(raw: Any, source: str) -> List[int]:
    if not isinstance(raw, list):
        raise ValueError(f"Expected list of integers from {source}")
    if not raw:
        raise ValueError(f"Empty vector from {source}")
    out: List[int] = []
    for i, val in enumerate(raw):
        if not _is_exact_int(val):
            raise ValueError(
                f"Coordinate {i} from {source} is not an exact integer ({type(val).__name__})"
            )
        out.append(val)
    return out


def parse_vector_text(text: str, source: str = "<vector>") -> List[int]:
    """Parse an integer vector from Darmstadt '[a b c]', JSON list/object, or whitespace text."""
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"Empty vector input from {source}")

    if stripped.startswith("{") or (stripped.startswith("[") and "," in stripped):
        try:
            obj = _json_loads_no_duplicate_keys(stripped, source)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            if "vector" not in obj:
                raise ValueError(f"JSON object from {source} has no 'vector' key")
            return _validate_int_list(obj["vector"], source)
        if isinstance(obj, list):
            return _validate_int_list(obj, source)

    inner = stripped
    if inner.startswith("[") or inner.endswith("]"):
        if not (inner.startswith("[") and inner.endswith("]")):
            raise ValueError(f"Unbalanced brackets in vector from {source}")
        inner = inner[1:-1].strip()
    if not inner:
        raise ValueError(f"Empty vector brackets from {source}")
    if "[" in inner or "]" in inner:
        raise ValueError(f"Unexpected nested brackets in vector from {source}")
    tokens = inner.split()
    if not tokens:
        raise ValueError(f"No vector entries parsed from {source}")
    out: List[int] = []
    for i, tok in enumerate(tokens):
        if not re.fullmatch(r"[+-]?\d+", tok):
            raise ValueError(f"Non-integer coordinate {i} from {source}")
        out.append(int(tok))
    return out


def parse_vector_file(path: Union[str, Path]) -> Tuple[List[int], Dict[str, Any]]:
    """Parse a vector file (raw Darmstadt vector text or JSON solution/checkpoint)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    meta: Dict[str, Any] = {}
    stripped = text.strip()
    if stripped.startswith("{"):
        obj = _json_loads_no_duplicate_keys(stripped, p.name)
        if not isinstance(obj, dict) or "vector" not in obj:
            raise ValueError(f"JSON file {p.name} does not contain a 'vector' field")
        vec = _validate_int_list(obj["vector"], p.name)
        meta = obj
        return vec, meta
    return parse_vector_text(text, p.name), meta


def _validate_integer_basis(B: Any) -> Tuple[bool, str]:
    if not isinstance(B, (list, tuple)) or len(B) == 0:
        return False, "basis must be a non-empty square sequence of integer rows"
    d = len(B)
    for i, row in enumerate(B):
        if not isinstance(row, (list, tuple)) or len(row) != d:
            return False, f"basis row {i} is not a sequence of length {d}"
        for j, val in enumerate(row):
            if not _is_exact_int(val):
                return False, f"basis entry ({i},{j}) is not an exact int ({type(val).__name__})"
    return True, "ok"


def is_darmstadt_hnf(B: Sequence[Sequence[int]]) -> bool:
    """Check if B is in canonical Darmstadt lower-triangular HNF:
    B[0] = [p, 0, ..., 0] with p > 0,
    B[i] = [b_i, 0, ..., 1 (at col i), ..., 0] with 0 <= b_i < p for i >= 1.
    """
    d = len(B)
    if d == 0:
        return False
    p = B[0][0]
    if not _is_exact_int(p) or p <= 0:
        return False
    if any(B[0][j] != 0 for j in range(1, d)):
        return False
    for i in range(1, d):
        row = B[i]
        if not (0 <= row[0] < p):
            return False
        if row[i] != 1:
            return False
        for j in range(1, d):
            if j != i and row[j] != 0:
                return False
    return True


def is_lower_triangular(B: Sequence[Sequence[int]]) -> bool:
    d = len(B)
    for i in range(d):
        if B[i][i] == 0:
            return False
        for j in range(i + 1, d):
            if B[i][j] != 0:
                return False
    return True


def is_upper_triangular(B: Sequence[Sequence[int]]) -> bool:
    d = len(B)
    for i in range(d):
        if B[i][i] == 0:
            return False
        for j in range(0, i):
            if B[i][j] != 0:
                return False
    return True


def _reconstruct_row_combination(B: Sequence[Sequence[int]], coeffs: Sequence[int]) -> List[int]:
    """Exact arbitrary-precision matrix-vector product c * B."""
    d = len(B)
    recon = [0] * d
    for i, ci in enumerate(coeffs):
        if ci == 0:
            continue
        row = B[i]
        for j in range(d):
            if row[j] != 0:
                recon[j] += ci * row[j]
    return recon


def solve_exact_membership(
    B: Sequence[Sequence[int]], vec: Sequence[int]
) -> Tuple[bool, str, Optional[List[int]], str]:
    """Check exact lattice membership v = c * B for c in Z^d.

    Returns (in_lattice, message, coeffs_or_none, method).
    """
    ok_b, b_msg = _validate_integer_basis(B)
    if not ok_b:
        return False, b_msg, None, "basis_check"

    d = len(B)
    if not isinstance(vec, (list, tuple)) or len(vec) != d:
        vlen = len(vec) if isinstance(vec, (list, tuple)) else -1
        return False, f"dimension mismatch: len(vec)={vlen} != basis dim={d}", None, "dim_check"
    for i, x in enumerate(vec):
        if not _is_exact_int(x):
            return False, f"coordinate {i} is not an exact int ({type(x).__name__})", None, "type_check"
    if not any(x != 0 for x in vec):
        return False, "zero vector is not a valid SVP solution", None, "nonzero_check"

    # 1. O(d) exact fast-path for canonical Darmstadt HNF (p > 0, 0 <= b_i < p)
    if is_darmstadt_hnf(B):
        p = B[0][0]
        s = sum(vec[i] * B[i][0] for i in range(1, d))
        rem = vec[0] - s
        if rem % p != 0:
            return (
                False,
                "Darmstadt HNF congruence failed: (v[0] - sum v[i]*b_i) mod p != 0",
                None,
                "darmstadt_hnf",
            )
        c0 = rem // p
        coeffs = [c0] + list(vec[1:])
        recon = _reconstruct_row_combination(B, coeffs)
        if recon != list(vec):
            return False, "exact reconstruction mismatch after Darmstadt HNF solve", None, "darmstadt_hnf"
        return True, "exact Darmstadt HNF lattice membership verified (c * B == v)", coeffs, "darmstadt_hnf"

    # 2. O(d^2) exact integer solve for general lower-triangular basis
    if is_lower_triangular(B):
        coeffs = [0] * d
        for j in range(d - 1, -1, -1):
            rhs = vec[j] - sum(coeffs[i] * B[i][j] for i in range(j + 1, d))
            diag = B[j][j]
            if rhs % diag != 0:
                return (
                    False,
                    f"lower-triangular divisibility failed at index {j}",
                    None,
                    "lower_triangular",
                )
            coeffs[j] = rhs // diag
        recon = _reconstruct_row_combination(B, coeffs)
        if recon != list(vec):
            return False, "exact reconstruction mismatch after lower-triangular solve", None, "lower_triangular"
        return True, "exact lower-triangular lattice membership verified (c * B == v)", coeffs, "lower_triangular"

    # 3. O(d^2) exact integer solve for general upper-triangular basis
    if is_upper_triangular(B):
        coeffs = [0] * d
        for j in range(d):
            rhs = vec[j] - sum(coeffs[i] * B[i][j] for i in range(j))
            diag = B[j][j]
            if rhs % diag != 0:
                return (
                    False,
                    f"upper-triangular divisibility failed at index {j}",
                    None,
                    "upper_triangular",
                )
            coeffs[j] = rhs // diag
        recon = _reconstruct_row_combination(B, coeffs)
        if recon != list(vec):
            return False, "exact reconstruction mismatch after upper-triangular solve", None, "upper_triangular"
        return True, "exact upper-triangular lattice membership verified (c * B == v)", coeffs, "upper_triangular"

    # 4. General exact rational Gaussian elimination on B^T c^T = v^T
    M: List[List[Fraction]] = [
        [Fraction(B[r][col]) for r in range(d)] + [Fraction(vec[col])] for col in range(d)
    ]
    for col in range(d):
        pivot = None
        for r in range(col, d):
            if M[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return False, f"singular basis matrix at column {col}", None, "exact_gauss"
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
        piv_val = M[col][col]
        for r in range(col + 1, d):
            factor = M[r][col]
            if factor == 0:
                continue
            ratio = factor / piv_val
            M[r][col] = Fraction(0)
            for k in range(col + 1, d + 1):
                M[r][k] -= ratio * M[col][k]

    sol_frac: List[Fraction] = [Fraction(0)] * d
    for r in range(d - 1, -1, -1):
        rhs = M[r][d]
        for k in range(r + 1, d):
            if M[r][k] != 0:
                rhs -= M[r][k] * sol_frac[k]
        val = rhs / M[r][r]
        if val.denominator != 1:
            return (
                False,
                f"non-integer lattice coordinate at index {r}",
                None,
                "exact_gauss",
            )
        sol_frac[r] = val

    coeffs = [x.numerator for x in sol_frac]
    recon = _reconstruct_row_combination(B, coeffs)
    if recon != list(vec):
        return False, "exact reconstruction mismatch after exact Gaussian solve", None, "exact_gauss"
    return True, "exact general Gaussian elimination lattice membership verified (c * B == v)", coeffs, "exact_gauss"


def exact_rounded_sqrt(norm_sq: int) -> int:
    """Exact nearest-integer rounding of sqrt(norm_sq) using pure Python integers.

    For any integer norm_sq >= 0, sqrt(norm_sq) is never an exact half-integer (m + 1/2),
    so there are zero tie-breaking ambiguities and zero Decimal overflow risks.
    """
    if not _is_exact_int(norm_sq) or norm_sq < 0:
        raise ValueError("norm_sq must be a non-negative exact integer")
    r = math.isqrt(norm_sq)
    return r + (1 if 4 * norm_sq >= (2 * r + 1) ** 2 else 0)


def _parse_positive_decimal(raw: Union[str, int, Decimal]) -> Decimal:
    if isinstance(raw, bool):
        raise ValueError("target_norm cannot be bool")
    try:
        dec = raw if isinstance(raw, Decimal) else Decimal(str(raw).strip())
    except decimal.InvalidOperation as exc:
        raise ValueError("target_norm is not a valid decimal number") from exc
    if not dec.is_finite() or dec <= 0:
        raise ValueError("target_norm must be finite and strictly positive")
    return dec


def _exact_lt_decimal_sq(norm_sq: int, bound: Decimal) -> bool:
    """Exact integer comparison: norm_sq < bound^2 (zero floating-point or Decimal rounding)."""
    num, den = bound.as_integer_ratio()
    return norm_sq * den * den < num * num


def _format_sqrt_display(norm_sq: int) -> Tuple[str, Optional[float]]:
    """Safe dynamic-precision display string for sqrt(norm_sq) (never used for pass/fail)."""
    prec = max(60, norm_sq.bit_length() // 2 + 30)
    ctx = decimal.Context(prec=prec)
    dec = ctx.sqrt(Decimal(norm_sq))
    s = f"{dec:.15f}"
    try:
        flt: Optional[float] = float(dec)
        if not math.isfinite(flt):
            flt = None
    except OverflowError:
        flt = None
    return s, flt


def compute_log_det_exact(B: Sequence[Sequence[int]]) -> Optional[float]:
    """Compute log(|det(B)|) for Darmstadt HNF or triangular bases."""
    d = len(B)
    if is_darmstadt_hnf(B):
        return math.log(B[0][0])
    if is_lower_triangular(B) or is_upper_triangular(B):
        return sum(math.log(abs(B[i][i])) for i in range(d))
    return None


def gaussian_heuristic(log_det: float, d: int) -> float:
    """GH(L) = Gamma(d/2 + 1)^(1/d) / sqrt(pi) * det(L)^(1/d) (float display estimate)."""
    log_gh = (math.lgamma(d / 2.0 + 1.0) + log_det) / d - 0.5 * math.log(math.pi)
    return math.exp(log_gh)


def verify_basis_and_vector(
    B: Sequence[Sequence[int]],
    vec: Sequence[int],
    basis_label: str = "<matrix>",
    target_norm: Optional[Union[str, int, Decimal]] = "3344",
    target_norm_sq: Optional[int] = None,
) -> Dict[str, Any]:
    """Core exact verification against an already-parsed integer basis matrix."""
    t_dec: Optional[Decimal] = None
    if target_norm is not None:
        t_dec = _parse_positive_decimal(target_norm)

    t_sq_int: Optional[int] = None
    if target_norm_sq is not None:
        if not _is_exact_int(target_norm_sq) or target_norm_sq <= 0:
            raise ValueError("target_norm_sq must be a positive exact integer")
        t_sq_int = target_norm_sq

    in_lattice, msg, coeffs, method = solve_exact_membership(B, vec)
    d = len(B) if isinstance(B, (list, tuple)) else 0
    vlen = len(vec) if isinstance(vec, (list, tuple)) else 0

    result: Dict[str, Any] = {
        "basis_path": basis_label,
        "dimension": d,
        "vector_len": vlen,
        "valid_lattice_vector": in_lattice,
        "method": method,
        "message": msg,
        "norm_sq": None,
        "norm_rounded": None,
        "norm_display_15dp": None,
        "norm_exact": None,  # legacy alias for norm_display_15dp
        "norm_float": None,
        "gh": None,
        "gh_ratio": None,
        "within_1_05_gh": None,
        "target_norm": str(t_dec) if t_dec is not None else None,
        "target_norm_sq": t_sq_int,
        "beats_target_norm": False,
        "beats_target_rounded": False,
        "beats_target_norm_sq": False if t_sq_int is not None else None,
        "hof_161_id45_norm_sq": HOF_DIM161_ID45_NORM_SQ if d == 161 else None,
        "beats_hof_161_exact": False if d == 161 else None,
        "beats_hof_161_rounded": False if d == 161 else None,
    }

    if isinstance(vec, (list, tuple)) and len(vec) == d and d > 0 and all(_is_exact_int(x) for x in vec):
        # 1. Pure arbitrary-precision integer comparisons FIRST (never depend on float/Decimal)
        norm_sq = sum(x * x for x in vec)
        norm_rounded = exact_rounded_sqrt(norm_sq)
        result["norm_sq"] = norm_sq
        result["norm_rounded"] = norm_rounded

        if t_dec is not None:
            result["beats_target_norm"] = in_lattice and _exact_lt_decimal_sq(norm_sq, t_dec)
            t_round_cut = t_dec - Decimal("0.5")
            result["beats_target_rounded"] = (
                in_lattice and t_round_cut > 0 and _exact_lt_decimal_sq(norm_sq, t_round_cut)
            )

        if t_sq_int is not None:
            result["beats_target_norm_sq"] = in_lattice and (norm_sq < t_sq_int)

        if d == 161:
            result["beats_hof_161_exact"] = in_lattice and (norm_sq < HOF_DIM161_ID45_NORM_SQ)
            result["beats_hof_161_rounded"] = in_lattice and (norm_sq <= HOF_DIM161_ROUNDED_CUTOFF_SQ)

        if coeffs is not None:
            result["coeff_c0_bits"] = coeffs[0].bit_length()

        # 2. Optional display fields AFTER exact integer verdicts
        norm_disp, norm_flt = _format_sqrt_display(norm_sq)
        result["norm_display_15dp"] = norm_disp
        result["norm_exact"] = norm_disp
        result["norm_float"] = norm_flt

        ok_b, _ = _validate_integer_basis(B)
        log_det = compute_log_det_exact(B) if ok_b else None
        if log_det is not None and norm_flt is not None:
            gh = gaussian_heuristic(log_det, d)
            result["gh"] = round(gh, 6)
            result["gh_ratio"] = round(norm_flt / gh, 6)
            result["within_1_05_gh"] = norm_flt < 1.05 * gh

    return result


def verify_solution(
    basis_path: Union[str, Path],
    vec: Sequence[int],
    target_norm: Optional[Union[str, int, Decimal]] = "3344",
    target_norm_sq: Optional[int] = None,
) -> Dict[str, Any]:
    """Full exact verification of candidate vector against a Darmstadt basis file."""
    B = parse_basis(basis_path)
    return verify_basis_and_vector(
        B=B,
        vec=vec,
        basis_label=str(basis_path),
        target_norm=target_norm,
        target_norm_sq=target_norm_sq,
    )


def passes_target_policy(
    ver: Dict[str, Any],
    require_rounded: bool = False,
) -> Tuple[bool, str]:
    """Shared target-approval policy used by both verify_solution.py CLI and submit_hof.py."""
    if not ver.get("valid_lattice_vector"):
        return False, "not a valid lattice vector"
    if ver.get("target_norm") is not None and not ver.get("beats_target_norm"):
        return False, f"norm does not beat target_norm < {ver['target_norm']}"
    if require_rounded and ver.get("target_norm") is not None and not ver.get("beats_target_rounded"):
        return False, f"rounded norm does not strictly beat {ver['target_norm']} (requires < target - 0.5)"
    if ver.get("target_norm_sq") is not None and not ver.get("beats_target_norm_sq"):
        return False, f"norm_sq does not beat target_norm_sq < {ver['target_norm_sq']}"
    if ver.get("dimension") == 161:
        if not ver.get("beats_hof_161_exact"):
            return False, f"dim-161 norm_sq does not beat HoF id=45 (< {HOF_DIM161_ID45_NORM_SQ})"
        if require_rounded and not ver.get("beats_hof_161_rounded"):
            return False, f"dim-161 norm_sq does not beat HoF id=45 rounded display (<= {HOF_DIM161_ROUNDED_CUTOFF_SQ})"
    return True, "target policy passed"


def infer_basis_path(meta: Dict[str, Any], repo_root: Path) -> Optional[Path]:
    dim = meta.get("dimension")
    seed = meta.get("seed")
    if not _is_exact_int(dim) or not _is_exact_int(seed) or dim <= 0 or seed < 0:
        return None
    cand = repo_root / "data" / f"svpchallengedim{dim}seed{seed}.txt"
    return cand if cand.is_file() else None


def run_self_tests(repo_root: Path) -> bool:
    """Comprehensive unit tests against synthetic edge cases and local fixtures if present."""
    print("=== verify_solution.py self-test ===")
    ok_all = True

    def check(cond: bool, label: str) -> None:
        nonlocal ok_all
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {label}")
        if not cond:
            ok_all = False

    # 1. Synthetic strict HNF, negative p, float basis, huge 1610-bit coordinates, bad targets
    B_hnf = [[17, 0, 0], [5, 1, 0], [11, 0, 1]]
    v_ok = [17 * (-2) + 5 * 3 + 11 * (-4), 3, -4]
    r_ok = verify_basis_and_vector(B_hnf, v_ok, target_norm="100")
    check(r_ok["valid_lattice_vector"] is True and r_ok["method"] == "darmstadt_hnf", "synthetic canonical HNF accepted")

    # Negative p must NOT be labeled darmstadt_hnf, but still valid lower_triangular
    B_neg_p = [[-17, 0, 0], [5, 1, 0], [11, 0, 1]]
    r_neg = verify_basis_and_vector(B_neg_p, v_ok, target_norm="100")
    check(r_neg["valid_lattice_vector"] is True and r_neg["method"] == "lower_triangular", "negative p uses lower_triangular, not darmstadt_hnf")

    # Float basis entry must be rejected
    B_flt = [[17.0, 0, 0], [5, 1, 0], [11, 0, 1]]
    r_flt_b = verify_basis_and_vector(B_flt, v_ok, target_norm="100")  # type: ignore[arg-type]
    check(r_flt_b["valid_lattice_vector"] is False and r_flt_b["method"] == "basis_check", "float basis rejected")

    # Huge 1610-bit coordinate vector must NOT crash Decimal quantize
    big_p = 2**1609 + 15
    B_big = [[big_p, 0], [12345, 1]]
    r_big = verify_basis_and_vector(B_big, [big_p, 0], target_norm="3344")
    check(
        r_big["valid_lattice_vector"] is True and r_big["norm_rounded"] == big_p and r_big["beats_target_norm"] is False,
        "1610-bit coordinate norm_rounded exact without Decimal overflow",
    )

    # Boundary precision tests for 3343.5^2 = 11178992.25
    check(exact_rounded_sqrt(11178992) == 3343, "exact_rounded_sqrt(11178992) == 3343")
    check(exact_rounded_sqrt(11178993) == 3344, "exact_rounded_sqrt(11178993) == 3344")
    check(exact_rounded_sqrt(11179576) == 3344, "exact_rounded_sqrt(11179576) == 3344")

    # Invalid targets rejected
    for bad_t in ("-3344", "0", "Infinity", "NaN"):
        raised = False
        try:
            verify_basis_and_vector(B_hnf, v_ok, target_norm=bad_t)
        except ValueError:
            raised = True
        check(raised, f"invalid target_norm={bad_t!r} rejected")

    raised_bool_sq = False
    try:
        verify_basis_and_vector(B_hnf, v_ok, target_norm="100", target_norm_sq=True)  # type: ignore[arg-type]
    except ValueError:
        raised_bool_sq = True
    check(raised_bool_sq, "bool target_norm_sq rejected")

    # Malformed basis & duplicate JSON keys rejected
    for bad_basis in ("[[1 0]\n[]\n[0 1]]", "garbage [[1 0]\n[0 1]]"):
        raised = False
        try:
            parse_basis_text(bad_basis)
        except ValueError:
            raised = True
        check(raised, f"malformed basis rejected ({bad_basis[:18]!r})")

    raised_dup = False
    try:
        parse_vector_text('{"vector": [1, 2], "vector": [3, 4]}')
    except ValueError:
        raised_dup = True
    check(raised_dup, "duplicate JSON 'vector' key rejected")

    raised_null = False
    try:
        parse_vector_text('{"vector": null}')
    except ValueError:
        raised_null = True
    check(raised_null, "JSON vector:null cleanly raises ValueError")

    # General non-triangular basis test (exercises exact_gauss path)
    B_gen = [[2, 3, 5], [7, 11, 13], [17, 19, 23]]
    c_true = [3, -2, 5]
    v_true = _reconstruct_row_combination(B_gen, c_true)
    ok_g, _, c_got, meth_g = solve_exact_membership(B_gen, v_true)
    check(ok_g and c_got == c_true and meth_g == "exact_gauss", "general non-triangular exact_gauss accepts valid vector")
    ok_g2, _, _, _ = solve_exact_membership(B_gen, [v_true[0] + 1, v_true[1], v_true[2]])
    check(not ok_g2, "general non-triangular exact_gauss rejects non-lattice vector")

    # 2. Optional local Darmstadt fixtures (if present in data/ & colab/checkpoints/)
    b161 = repo_root / "data" / "svpchallengedim161seed0.txt"
    v161_path = repo_root / "data" / "hof_dim161_seed0_id45.txt"
    if b161.is_file() and v161_path.is_file():
        v161, _ = parse_vector_file(v161_path)
        res = verify_solution(b161, v161, target_norm="3344", target_norm_sq=HOF_DIM161_ID45_NORM_SQ)
        check(res["valid_lattice_vector"] is True, "dim-161 HoF id=45 is exact lattice vector")
        check(res["norm_sq"] == 11179576, f"dim-161 HoF id=45 norm_sq == 11179576 (got {res['norm_sq']})")
        check(res["norm_rounded"] == 3344, f"dim-161 HoF id=45 rounded norm == 3344 (got {res['norm_rounded']})")
        check(res["beats_hof_161_exact"] is False, "dim-161 HoF id=45 does NOT strictly beat itself")
        check(res["beats_hof_161_rounded"] is False, "dim-161 HoF id=45 does NOT beat rounded <=3343")

        v161_bad = list(v161)
        v161_bad[0] += 1
        check(verify_solution(b161, v161_bad)["valid_lattice_vector"] is False, "perturbed dim-161 vector rejected")
        check(verify_solution(b161, [0] * 161)["valid_lattice_vector"] is False, "zero vector rejected")
        check(verify_solution(b161, v161[:-1])["valid_lattice_vector"] is False, "wrong-dim vector rejected")

    b100 = repo_root / "data" / "svpchallengedim100seed0.txt"
    ckpt100 = repo_root / "colab" / "checkpoints" / "smoke_dim100_ckpt.json"
    if b100.is_file() and ckpt100.is_file():
        v100, meta100 = parse_vector_file(ckpt100)
        res100 = verify_solution(b100, v100, target_norm="3700")
        check(res100["valid_lattice_vector"] is True, "dim-100 smoke checkpoint is exact lattice vector")
        check(res100["norm_sq"] == meta100["best_norm_sq"], "dim-100 smoke norm_sq matches checkpoint")

    print(f"=== self-test result: {'ALL PASSED' if ok_all else 'FAILED'} ===")
    return ok_all


def main() -> int:
    ap = argparse.ArgumentParser(
        description="100% exact arbitrary-precision verifier for Darmstadt SVP Challenge vectors."
    )
    ap.add_argument("--basis", help="Path to Darmstadt basis file (e.g. data/svpchallengedim161seed0.txt)")
    ap.add_argument("--vector", help="Inline vector string, e.g. '[1 -2 3 ...]'")
    ap.add_argument("--vector-file", help="Path to vector file (Darmstadt format or JSON)")
    ap.add_argument("--solution", help="Path to solution.json / checkpoint JSON")
    ap.add_argument(
        "--target-norm",
        default="3344",
        help="Target Euclidean norm upper bound (exact rational comparison; default: 3344)",
    )
    ap.add_argument(
        "--target-norm-sq",
        type=int,
        default=None,
        help="Optional exact squared-norm upper bound (e.g. 11179576 or 11178992)",
    )
    ap.add_argument(
        "--require-target",
        action="store_true",
        help="Exit non-zero unless vector BOTH is in lattice AND beats exact target norm / norm_sq",
    )
    ap.add_argument(
        "--require-rounded-target",
        action="store_true",
        help="Exit non-zero unless vector ALSO beats rounded integer display (< target - 0.5)",
    )
    ap.add_argument("--json", action="store_true", help="Output result as JSON")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests and exit")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent

    if args.self_test:
        return 0 if run_self_tests(repo_root) else 1

    try:
        meta: Dict[str, Any] = {}
        if args.solution:
            vec, meta = parse_vector_file(args.solution)
        elif args.vector_file:
            vec, meta = parse_vector_file(args.vector_file)
        elif args.vector:
            vec = parse_vector_text(args.vector, "--vector")
        else:
            ap.error("Provide one of --solution, --vector-file, --vector, or --self-test")

        basis_path = Path(args.basis) if args.basis else infer_basis_path(meta, repo_root)
        if basis_path is None:
            ap.error("--basis is required when it cannot be inferred from --solution metadata")

        res = verify_solution(
            basis_path=basis_path,
            vec=vec,
            target_norm=args.target_norm,
            target_norm_sq=args.target_norm_sq,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        err_obj = {
            "valid_lattice_vector": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        if args.json:
            print(json.dumps(err_obj, indent=2))
        else:
            print(f"ERROR [{err_obj['error_type']}]: {err_obj['error']}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Basis      : {res['basis_path']} (dim={res['dimension']})")
        print(f"Membership : {'VALID' if res['valid_lattice_vector'] else 'INVALID'} [{res['method']}] - {res['message']}")
        if res.get("norm_sq") is not None:
            print(f"Norm^2     : {res['norm_sq']} (exact comparison field)")
            print(f"Norm (15dp): {res['norm_display_15dp']} (exact rounded: {res['norm_rounded']})")
            if res.get("gh") is not None:
                print(f"GH (est)   : {res['gh']} | GH ratio: {res['gh_ratio']} (<1.05 GH: {res['within_1_05_gh']})")
            if res.get("target_norm") is not None:
                print(
                    f"Target <{res['target_norm']} : exact={res['beats_target_norm']} "
                    f"| rounded<{res['target_norm']}={res['beats_target_rounded']}"
                )
            if res.get("target_norm_sq") is not None:
                print(f"Target^2 <{res['target_norm_sq']}: {res['beats_target_norm_sq']}")
            if res.get("dimension") == 161:
                print(
                    f"HoF-161 id=45 (norm_sq={HOF_DIM161_ID45_NORM_SQ}, ~3343.587): "
                    f"beats_exact={res['beats_hof_161_exact']} | beats_rounded(<3343.5, <=11178992)={res['beats_hof_161_rounded']}"
                )

    if not res["valid_lattice_vector"]:
        return 1
    if args.require_target or args.require_rounded_target:
        passed, _ = passes_target_policy(res, require_rounded=args.require_rounded_target)
        if not passed:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
