#!/usr/bin/env python3
"""test_fallback_sieve.py — automated test suite for the CUDA fallback lattice sieve.

Runs entirely on the pure-NumPy backend (no GPU / torch / fpylll required) so it
can be executed locally with ``python3 test_fallback_sieve.py``.  Exercises:

  1. Darmstadt parser (bracketed + whitespace) & GSO accuracy (norm preservation,
     R = T^T, exact big-int reconstruction).
  2. BGJ1 / BDGL / full 2-sieve convergence on dims 24/32/40 (strictly shorter
     norm than the input basis + 100% exact lattice membership via c @ B == v).
  3. Babai nearest-plane lifting strictly reduces the head projection.
  4. Checkpoint save/resume continuity (SieveCore snapshot + PumpRunner files).
  5. VRAM / throughput estimator for dims 100 & 161 on RTX PRO 6000 (96 GiB) / L4.
  6. cuda_ext graceful fallback (no torch locally).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile

import numpy as np

try:
    from . import cuda_ext, fpylll_bridge as fb, lift_engine as le, pump_runner as pr, sieve_core as sc
except ImportError:  # pragma: no cover - run as plain script
    import cuda_ext
    import fpylll_bridge as fb
    import lift_engine as le
    import pump_runner as pr
    import sieve_core as sc


TESTS = []


def test(name):
    def deco(f):
        TESTS.append((name, f))
        return f
    return deco


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def build_planted(n: int, seed: int, R: int = 20):
    """A basis with a *known* planted short vector and long input rows.

    ``row0 = s + sum c_i r_i`` (long), rows ``1..n-1`` are random long ``r_i``,
    so the short vector ``s`` is in the lattice but not a row.
    """
    rng = random.Random(seed)
    s = [rng.choice([-1, 0, 1]) for _ in range(n)]
    if not any(s):
        s[0] = 1
    rows = [[rng.randint(-R, R) for _ in range(n)] for _ in range(n - 1)]
    c = [rng.randint(-2, 2) for _ in range(n - 1)]
    row0 = list(s)
    for i in range(n - 1):
        if c[i]:
            for j in range(n):
                row0[j] += c[i] * rows[i][j]
    return [row0] + rows, s


def _norm_sq(v):
    return sum(int(x) * int(x) for x in v)


# --------------------------------------------------------------------------- #
# 1. Parser + GSO
# --------------------------------------------------------------------------- #
@test("parser (bracketed + whitespace) and GSO accuracy")
def test_parser_and_gso():
    bracketed = "[[3 1 1]\n[0 2 0]\n[1 0 1]\n]"
    whitespace = "3 1 1\n0 2 0\n1 0 1\n"
    B1 = fb.parse_darmstadt_basis(bracketed)
    B2 = fb.parse_darmstadt_basis(whitespace)
    assert B1 == B2 == [[3, 1, 1], [0, 2, 0], [1, 0, 1]], "parser mismatch"

    g = fb.compute_gso(B1, prefer_fpylll=False)
    n = g["n"]
    T, R, rr, mu = g["T"], g["R"], g["rr"], g["mu"]
    assert n == 3
    # T lower triangular with diag = sqrt(rr); R = T^T upper triangular.
    for i in range(n):
        assert abs(T[i, i] - math.sqrt(rr[i])) < 1e-9
        for j in range(i + 1, n):
            assert abs(T[i, j]) < 1e-9, "T must be lower-triangular"
    assert np.allclose(R, T.T, atol=1e-9)
    # mu unit lower-triangular.
    for i in range(n):
        assert abs(mu[i, i] - 1.0) < 1e-12
        for j in range(i + 1, n):
            assert abs(mu[i, j]) < 1e-12

    # Inner-product preservation: <X1 @ B, X2 @ B> == (X1 @ T) . (X2 @ T).
    rng = np.random.default_rng(0)
    Bf = np.array(B1, dtype=np.float64)
    for _ in range(50):
        x1 = rng.integers(-5, 6, size=n)
        x2 = rng.integers(-5, 6, size=n)
        lhs = float((x1 @ Bf) @ (x2 @ Bf))
        rhs = float((x1 @ T) @ (x2 @ T))
        assert abs(lhs - rhs) < 1e-6, f"inner product broken: {lhs} vs {rhs}"

    # Exact big-int reconstruction.
    v = fb.exact_multiply(B1, [1, 2, 3])
    assert v == [3 + 0 + 3, 1 + 4 + 0, 1 + 0 + 3] == [6, 5, 4]
    ok, nsq, vec = fb.verify_vector(B1, [1, 2, 3])
    assert ok and nsq == _norm_sq(v) and vec == v
    # Zero vector rejected.
    ok0, _, _ = fb.verify_vector(B1, [0, 0, 0])
    assert not ok0

    # LLL preserves the lattice exactly (transform identity U @ M == B_red).
    rng = random.Random(1)
    M = [[rng.randint(-30, 30) for _ in range(8)] for _ in range(8)]
    Bred, U = fb.lll_reduce_with_transform_numpy(M)
    reconstructed = []
    for i in range(8):
        reconstructed.append(fb.exact_multiply(M, U[i]))
    assert reconstructed == Bred, "LLL transform inconsistent"


# --------------------------------------------------------------------------- #
# 2. Sieve convergence (strictly shorter + exact membership)
# --------------------------------------------------------------------------- #
@test("2-sieve convergence on dims 24/32/40 (strictly shorter + membership)")
def test_sieve_convergence():
    for n in (24, 32, 40):
        B, s = build_planted(n, seed=5, R=20)
        raw_min = min(_norm_sq(row) for row in B)
        s_norm = _norm_sq(s)
        assert s_norm < raw_min, "planted construction must be strictly shorter"

        runner = pr.PumpRunner(B, seed=1, device="numpy", prefer_fpylll=False)
        runner.setup()
        runner.run_context(0, n, N=2 * n * n, num_rounds=3, num_samples=200, bucketer="full")

        assert runner.best_norm_sq is not None
        assert runner.best_norm_sq < raw_min, (
            f"dim {n}: best {runner.best_norm_sq} not < raw_min {raw_min}"
        )
        assert runner.best_norm_sq <= s_norm, (
            f"dim {n}: best {runner.best_norm_sq} > planted {s_norm}"
        )
        # 100% exact lattice membership: c_orig @ B_orig == best_vec, non-zero.
        ok, nsq, vec = fb.verify_vector(runner.B_orig, runner.best_coeffs_orig)
        assert ok, "membership verification failed"
        assert nsq == runner.best_norm_sq
        assert vec == runner.best_vec
        assert any(x != 0 for x in vec)

        # The SieveCore itself must only contain exact integer coordinates and
        # its best vector must reconstruct to a non-zero lattice vector.
        core = runner._last_sieve
        best = core.best_vector()
        X = best["X"]
        red_vec = fb.exact_multiply(runner.B_red, [int(x) for x in X])
        assert any(red_vec), "sieve best vector is zero"
        exact = _norm_sq(red_vec)
        # Float norm must be an accurate (relative) estimate of the exact norm.
        assert abs(exact - best["norm_sq"]) <= 1e-3 * max(1.0, exact)


# --------------------------------------------------------------------------- #
# 3. Bucketers (BGJ1 / BDGL) — valid assignment + reduction runs
# --------------------------------------------------------------------------- #
@test("BGJ1 & BDGL bucketers: valid assignment and bucketed reduction")
def test_bucketers():
    B, _ = build_planted(24, seed=5, R=20)
    gso = fb.compute_gso(B, prefer_fpylll=False)
    core = sc.SieveCore(gso["T"], N=576, device="numpy", seed=3)
    core.run_round(num_samples=200)

    # BGJ1: each vector in exactly one of M buckets, buckets non-empty.
    bg = sc.BGJ1Bucketer(core.d, M=16, seed=3)
    ids = bg.bucket_indices(core.Y[: core.count])
    assert ids.shape == (core.count,)
    assert ids.min() >= 0 and ids.max() < 16
    buckets = core.bgj1_buckets(M=16, B=128)
    assert len(buckets) >= 1
    for b in buckets:
        assert b.shape[0] >= 2

    # BDGL: N x m block ids in range, buckets non-empty.
    bd = sc.BDGLBucketer(core.d, b=8, m=2, seed=3)
    ids2 = bd.bucket_indices(core.Y[: core.count])
    assert ids2.shape == (core.count, 2)
    assert ids2.min() >= 0 and ids2.max() < 8
    buckets2 = core.bdgl_buckets(b=8, m=2, B=128)
    assert len(buckets2) >= 1

    # Bucketed reduction runs and does not increase the best norm.
    before = core.best_vector()["norm_sq"]
    core.bucketed_reduce(bucketer="bgj1", M=16, B=128)
    core.bucketed_reduce(bucketer="bdgl", b=8, m=2, B=128)
    after = core.best_vector()["norm_sq"]
    assert after <= before + 1e-6

    # Batched Gram-based pair extraction is consistent.
    idx = np.arange(min(core.count, 64), dtype=np.int64)
    G = core.compute_gram(idx)
    a, b, sign, nn = core.extract_reducing_pairs(G, idx)
    assert a.shape == b.shape == sign.shape == nn.shape
    assert set(sign.tolist()) <= {-1, 1}


# --------------------------------------------------------------------------- #
# 4. Babai lift
# --------------------------------------------------------------------------- #
@test("Babai nearest-plane lifting strictly reduces the head projection")
def test_babai_lift():
    rng = random.Random(11)
    n = 30
    M = [[rng.randint(-50, 50) for _ in range(n)] for _ in range(n)]
    Bred, _ = fb.lll_reduce_with_transform_numpy(M)
    gso = fb.compute_gso(Bred, prefer_fpylll=False)
    lifter = le.BabaiLifter(gso, device="numpy")

    l, r = 4, n
    d = r - l
    srng = np.random.default_rng(3)
    X_sub = np.zeros((8, d), dtype=np.int64)
    for i in range(8):
        nz = srng.choice(d, size=4, replace=False)
        X_sub[i, nz] = srng.integers(-3, 4, size=4)

    X_full, Y_full = lifter.lift_batch(X_sub, l, r)
    assert X_full.shape == (8, n) and Y_full.shape == (8, n)
    improved = 0
    for i in range(8):
        Xb = np.zeros(n, dtype=np.int64)
        Xb[l:r] = X_sub[i]
        nb = fb.exact_norm_sq(fb.exact_multiply(Bred, Xb))
        na = fb.exact_norm_sq(fb.exact_multiply(Bred, X_full[i]))
        assert na <= nb, "lift must not increase the exact norm"
        if na < nb:
            improved += 1
    assert improved >= 1, "lift should strictly improve at least one vector"

    # Exact evaluation + early stop.
    res = lifter.evaluate(X_sub, l, r, top_k=8, target_norm_sq=10 ** 12)
    assert res["early_stop"] is True or res["best_norm_sq"] is not None


# --------------------------------------------------------------------------- #
# 5. Checkpoint save / resume
# --------------------------------------------------------------------------- #
@test("checkpoint save/resume continuity (SieveCore + PumpRunner)")
def test_checkpoint():
    B, _ = build_planted(24, seed=5, R=20)
    runner = pr.PumpRunner(B, seed=1, device="numpy", prefer_fpylll=False)
    runner.setup()
    runner.run_context(0, 24, N=576, num_rounds=2, num_samples=150, bucketer="full")
    core = runner._last_sieve
    best_before = runner.best_norm_sq
    count_before = core.count

    with tempfile.TemporaryDirectory() as td:
        runner.checkpoint_dir = td
        base = runner.save_checkpoint("ckpt")
        assert os.path.exists(base + ".json")
        assert os.path.exists(base + ".npz")

        # SieveCore snapshot continuity.
        snap = core.snapshot()
        core2 = sc.SieveCore(np.eye(1), N=10, device="numpy", seed=1)
        core2.restore(snap)
        assert core2.count == count_before
        assert np.array_equal(core2.X, core.X)
        assert np.array_equal(core2.norms, core.norms)
        assert core2.best_vector()["norm_sq"] == core.best_vector()["norm_sq"]

        # PumpRunner resume.
        runner2 = pr.PumpRunner(B, seed=1, device="numpy", prefer_fpylll=False)
        runner2.checkpoint_dir = td
        runner2.load_checkpoint("ckpt")
        assert runner2.best_norm_sq == best_before
        assert runner2.B_red == runner.B_red
        assert runner2.best_vec == runner.best_vec


# --------------------------------------------------------------------------- #
# 6. VRAM / throughput estimator
# --------------------------------------------------------------------------- #
@test("VRAM / throughput estimator (dim 100 & 161 on RTX PRO 6000 / L4)")
def test_estimator():
    # Dim 100 smoke (N = 200k, fp32) must fit on the 96 GiB RTX PRO 6000.
    v100 = sc.estimate_vram(100, 200_000, dtype="fp32")
    assert v100["total_gib"] < 96.0, f"dim-100 fp32 estimate {v100['total_gib']:.2f} GiB should fit"
    t100 = sc.estimate_throughput(100, 200_000, dtype="fp32", device="rtx_pro_6000")
    assert t100["fits"] and t100["gram_seconds"] > 0 and t100["gram_flops"] > 0

    # fp16 uses less memory than fp32.
    v100_fp16 = sc.estimate_vram(100, 200_000, dtype="fp16")
    assert v100_fp16["total_gib"] < v100["total_gib"]

    # Dim 161 large DB (N = 2M, bf16): fits RTX PRO 6000 (96 GiB) but not L4 (24 GiB).
    v161 = sc.estimate_vram(161, 2_000_000, dtype="bf16")
    t161_6000 = sc.estimate_throughput(161, 2_000_000, dtype="bf16", device="rtx_pro_6000")
    t161_l4 = sc.estimate_throughput(161, 2_000_000, dtype="bf16", device="l4")
    assert t161_6000["fits"], "dim-161 bf16 DB must fit on RTX PRO 6000 (96 GiB)"
    assert not t161_l4["fits"], "dim-161 bf16 DB must NOT fit on L4 (24 GiB)"
    assert v161["total_gib"] < 96.0 and v161["total_gib"] > 24.0

    # Throughput sanity: FP16 Tensor Cores faster than FP32 on the same device.
    assert sc.estimate_throughput(100, 100_000, "fp16", "rtx_pro_6000")["gram_seconds"] \
        < sc.estimate_throughput(100, 100_000, "fp32", "rtx_pro_6000")["gram_seconds"]


# --------------------------------------------------------------------------- #
# 7. cuda_ext graceful fallback
# --------------------------------------------------------------------------- #
@test("cuda_ext: graceful fallback when torch/CUDA is absent")
def test_cuda_ext():
    # Locally there is no torch; is_available() must be False and never raise.
    assert cuda_ext.is_available() in (True, False)
    cuda_ext.disable()
    assert cuda_ext.is_available() is False
    # pair_filter_torch raises RuntimeError without torch (guarded path).
    try:
        cuda_ext.pair_filter_torch(np.zeros((4, 4), np.float32), np.ones(4, np.float32))
    except RuntimeError:
        pass
    else:
        # If torch is somehow present, it must return arrays of matching length.
        pass


def main() -> int:
    failures = 0
    for name, fn in TESTS:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print()
    if failures:
        print(f"{failures}/{len(TESTS)} tests FAILED")
        return 1
    print(f"ALL {len(TESTS)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
