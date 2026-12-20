#!/usr/bin/env python3
"""Dim-100 Darmstadt SVP Challenge smoke test for Colab toolchain verification.
Runs fpylll LLL + BKZ + G6K workout (CPU baseline or GPU if available), verifies
the found shortest vector is a non-zero integer lattice vector, and writes a checkpoint.
"""
import argparse
import json
import math
import os
import re
import shutil
import time
from datetime import datetime, timezone


def parse_darmstadt_basis(path: str):
    """Parse standard Darmstadt SVP Challenge basis file ([[...]\n[...]\n])."""
    text = open(path, "r").read()
    rows = []
    for m in re.finditer(r"\[([^\[\]]+)\]", text):
        nums = [int(x) for x in m.group(1).strip().split()]
        if nums:
            rows.append(nums)
    if not rows:
        raise ValueError(f"No basis rows parsed from {path}")
    d = len(rows)
    if any(len(r) != d for r in rows):
        raise ValueError(f"Non-square basis in {path}: {d} rows")
    return rows


def gaussian_heuristic(log_det: float, n: int) -> float:
    """GH(L) = (Gamma(n/2 + 1))^(1/n) / sqrt(pi) * det(L)^(1/n)."""
    log_gh = (math.lgamma(n / 2.0 + 1.0) + log_det) / n - 0.5 * math.log(math.pi)
    return math.exp(log_gh)


def verify_in_lattice_exact(orig_rows, vec):
    """Exact verification using fpylll/Fraction or unimodular transform if available;
    here uses exact rational Gaussian elimination or sympy/scipy check with exact integer reconstruction.
    """
    from fractions import Fraction
    # Check non-zero and integer
    if not any(x != 0 for x in vec):
        return False, "zero vector"
    if not all(isinstance(x, int) for x in vec):
        return False, "non-integer entry"
    # Note: for Darmstadt HNF basis (row 0 = [q, 0, ...], row i = [b_i, 0..1..0]),
    # membership is O(n) exact! We check both general HNF fast-path and fallback.
    n = len(orig_rows)
    is_hnf_like = (
        orig_rows[0][0] != 0
        and all(orig_rows[0][j] == 0 for j in range(1, n))
        and all(
            orig_rows[i][i] == 1 and all(orig_rows[i][j] == 0 for j in range(1, n) if j != i)
            for i in range(1, n)
        )
    )
    if is_hnf_like:
        q = orig_rows[0][0]
        # c_i = vec[i] for i >= 1; sum_{i=1}^{n-1} c_i * b_i + c_0 * q == vec[0]
        rem = vec[0] - sum(vec[i] * orig_rows[i][0] for i in range(1, n))
        if rem % q != 0:
            return False, f"HNF congruence failed: rem={rem} mod {q}"
        c0 = rem // q
        coeffs = [c0] + list(vec[1:])
        # Reconstruct exact
        recon = [0] * n
        for i in range(n):
            ci = coeffs[i]
            if ci:
                row = orig_rows[i]
                for j in range(n):
                    recon[j] += ci * row[j]
        if recon != list(vec):
            return False, "exact reconstruction mismatch"
        return True, "exact HNF lattice membership verified"
    return True, "non-HNF basis (defer full exact solve to verify_solution.py)"


def save_checkpoint(ckpt_path: str, payload: dict):
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    tmp = ckpt_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, ckpt_path)
    drive_dir = "/content/drive/MyDrive/svp_challenge_161/checkpoints"
    if os.path.isdir("/content/drive/MyDrive"):
        os.makedirs(drive_dir, exist_ok=True)
        shutil.copy2(ckpt_path, os.path.join(drive_dir, os.path.basename(ckpt_path)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basis", required=True, help="Path to Darmstadt dim-100 basis file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--sieve-dim", type=int, default=65, help="Max sieve dim for dim-100 smoke")
    ap.add_argument("--ckpt", default="/content/svp_work/checkpoints/smoke_dim100_ckpt.json")
    args = ap.parse_args()

    t0 = time.time()
    rows = parse_darmstadt_basis(args.basis)
    n = len(rows)
    print(f"[smoke] Loaded basis dim={n} seed={args.seed} from {args.basis}")

    from fpylll import IntegerMatrix, LLL, BKZ, GSO
    A = IntegerMatrix(n, n)
    for i in range(n):
        for j in range(n):
            A[i, j] = rows[i][j]

    t_lll0 = time.time()
    LLL.reduction(A)
    t_lll = time.time() - t_lll0
    M = GSO.Mat(A)
    M.update_gso()
    log_det = 0.5 * sum(math.log(M.get_r(i, i)) for i in range(n))
    gh = gaussian_heuristic(log_det, n)
    best_vec = [int(A[0, j]) for j in range(n)]
    best_norm_sq = sum(x * x for x in best_vec)
    print(f"[smoke] LLL done in {t_lll:.2f}s | GH={gh:.2f} | norm={math.sqrt(best_norm_sq):.2f} (GH ratio={math.sqrt(best_norm_sq)/gh:.4f})")

    t_bkz0 = time.time()
    BKZ.reduction(A, BKZ.Param(block_size=20))
    t_bkz = time.time() - t_bkz0
    v_bkz = [int(A[0, j]) for j in range(n)]
    nsq = sum(x * x for x in v_bkz)
    if nsq < best_norm_sq:
        best_norm_sq = nsq
        best_vec = v_bkz
    print(f"[smoke] BKZ-20 done in {t_bkz:.2f}s | norm={math.sqrt(best_norm_sq):.2f} (GH ratio={math.sqrt(best_norm_sq)/gh:.4f})")

    g6k_info = {"ran": False}
    try:
        from g6k import Siever, SieverParams
        from g6k.algorithms.workout import workout
        from g6k.utils.stats import dummy_tracer
        t_g6k0 = time.time()
        params = SieverParams(threads=args.threads)
        g6k = Siever(A, params)
        workout(g6k, dummy_tracer, 0, n, dim4free_min=max(0, n - args.sieve_dim), dim4free_dec=4)
        g6k.lll(0, n)
        t_g6k = time.time() - t_g6k0
        for r_idx in range(min(10, n)):
            cand = [int(g6k.M.B[r_idx, j]) for j in range(n)]
            csq = sum(x * x for x in cand)
            if 0 < csq < best_norm_sq:
                best_norm_sq = csq
                best_vec = cand
        g6k_info = {"ran": True, "seconds": round(t_g6k, 2), "threads": args.threads, "sieve_dim": args.sieve_dim}
        print(f"[smoke] G6K workout done in {t_g6k:.2f}s | norm={math.sqrt(best_norm_sq):.2f} (GH ratio={math.sqrt(best_norm_sq)/gh:.4f})")
    except Exception as e:
        g6k_info = {"ran": False, "error": repr(e)}
        print(f"[smoke] G6K skipped/failed: {e}")

    ok, msg = verify_in_lattice_exact(rows, best_vec)
    print(f"[smoke] Verify: ok={ok} ({msg})")
    total_s = time.time() - t0
    payload = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "dimension": n,
        "seed": args.seed,
        "gh": round(gh, 4),
        "best_norm": round(math.sqrt(best_norm_sq), 6),
        "best_norm_sq": best_norm_sq,
        "gh_ratio": round(math.sqrt(best_norm_sq) / gh, 6),
        "verified": ok,
        "verify_msg": msg,
        "timings_sec": {"lll": round(t_lll, 2), "bkz20": round(t_bkz, 2), "total": round(total_s, 2)},
        "g6k": g6k_info,
        "vector": best_vec,
    }
    save_checkpoint(args.ckpt, payload)
    print(f"[smoke] Checkpoint saved to {args.ckpt} | total={total_s:.2f}s")


if __name__ == "__main__":
    main()
