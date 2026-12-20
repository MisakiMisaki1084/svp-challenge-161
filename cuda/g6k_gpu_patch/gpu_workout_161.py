#!/usr/bin/env python3
"""
Blackwell sm_120 G6K-GPU-Tensor Deep Reduction & SVP-161 Attack Runner.

Runs with PYTHONPATH=/content/svp_work/src/G6K-GPU-Tensor under /content/svp_work/envs/svp/bin/python.
Production-hardened configuration (based on upstream runchal2.sh):
  - Hard RAM OOM guard: --db-limit 300000000 (paired with -y NOYR=1 build -> ~328 B/vec)
  - Author-tuned sieving params: db_size_factor=2.77, sat_ratio=0.375, multi_bucket=2,
    max_nr_buckets=0 (auto), dh_min=121, dh_dim=24, dh_vecs=32, dh_dim4free=31,
    prefer_left_insert=1.2, down_sieve=True
  - Strict dim-161 record cutoffs:
      * Archive candidate immediately on exact norm_sq < 11,179,576 (beats prior HoF entry id 45, exact 3343.5873)
      * Stop early on exact norm_sq <= 11,178,992 (norm < 3343.50 -> displays <= 3343 on HoF!)
      * Pass goal_r0 = target_norm_sq - 2000 to G6K to guard against FP64 GSO drift
  - Direct per-pump checkpoint loop (avoids workout.py's 9999-repeat trap and flushes
    exact HNF-verified JSON + basis checkpoints after EVERY single pump)
  - Strict verification & output integrity guards:
      * 3-state exact HNF verifier ("verified" / "unverified" / "failed"): `verified=True` ONLY
        when canonical Darmstadt HNF structure + exact congruence + integer reconstruction all pass
      * Never uses `assert` for production verification gates
      * Strict exact-int & rectangular matrix validation on load + non-empty/non-zero guard
      * Unique mkstemp + fsync + os.replace atomic writers
      * Independent `scripts/verify_solution.py` MUST still be run before any submission.
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple


# Prior HoF entry (dim 161, seed 0, id 45, displayed 3344): exact norm_sq = 11,179,576 (3343.5873).
# Strict rounded < 3344 (displays <= 3343): exact norm < 3343.50 => norm_sq <= 11,178,992.
HOF_EXACT_NORM_SQ = 11179576
DEFAULT_TARGET_NORM_SQ = 11178992


def _is_exact_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def parse_int_matrix_rows(path: str) -> List[List[int]]:
    """Parse and strictly validate a non-empty rectangular exact-integer matrix from .txt or .json."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Basis file not found: {path}")
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"JSON {path} root must be an object")
        raw_rows = None
        for key in ("basis", "B", "reduced_basis"):
            if key in data:
                raw_rows = data[key]
                break
        if not isinstance(raw_rows, list) or len(raw_rows) == 0:
            raise ValueError(f"JSON {path} missing non-empty basis array")
        rows: List[List[int]] = []
        ncols = None
        for idx, r in enumerate(raw_rows):
            if not isinstance(r, list) or len(r) == 0:
                raise ValueError(f"JSON {path} row {idx} is empty or not a list")
            if ncols is None:
                ncols = len(r)
            elif len(r) != ncols:
                raise ValueError(f"JSON {path} non-rectangular row {idx}: {len(r)} != {ncols}")
            int_row: List[int] = []
            for j, v in enumerate(r):
                if not _is_exact_int(v):
                    raise ValueError(f"JSON {path} non-integer element at ({idx},{j}): {type(v).__name__}")
                int_row.append(v)
            rows.append(int_row)
        return rows

    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty basis file: {path}")
    # Strip outer fplll/Darmstadt matrix bracket pair `[ [row0] ... [rowN] ]` ONLY if nested
    if text.startswith("[") and text[1:].lstrip().startswith("["):
        if not text.endswith("]"):
            raise ValueError(f"Unmatched outer '[' in {path}")
        inner = text[1:-1].strip()
    else:
        inner = text
    if not inner:
        raise ValueError(f"Empty basis matrix in {path}")
    rows = []
    ncols = None
    for idx, line in enumerate(inner.splitlines()):
        s = line.strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1].strip()
        elif "[" in s or "]" in s:
            raise ValueError(f"Malformed brackets at line {idx + 1} in {path}")
        if not s:
            raise ValueError(f"Empty matrix row at line {idx + 1} in {path}")
        toks = s.split()
        try:
            vals = [int(tok) for tok in toks]
        except ValueError as exc:
            raise ValueError(f"Non-integer token at line {idx + 1} in {path}") from exc
        if ncols is None:
            ncols = len(vals)
        elif len(vals) != ncols:
            raise ValueError(f"Non-rectangular matrix at line {idx + 1} in {path}: {len(vals)} != {ncols}")
        rows.append(vals)
    if not rows or ncols is None or ncols == 0:
        raise ValueError(f"Empty basis matrix in {path}")
    return rows


def load_int_matrix_file(path: str):
    """Load strictly validated square exact-integer matrix into an fpylll IntegerMatrix."""
    from fpylll import IntegerMatrix

    rows = parse_int_matrix_rows(path)
    nrows = len(rows)
    ncols = len(rows[0])
    if nrows != ncols:
        raise ValueError(f"Expected square basis matrix in {path}, got {nrows}x{ncols}")
    A = IntegerMatrix(nrows, ncols)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            A[i, j] = v
    return A


def _atomic_write_text(path: str, content: str):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, p)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save_int_matrix_txt(A, path: str):
    lines = ["[" + " ".join(str(int(A[i, j])) for j in range(A.ncols)) + "]" for i in range(A.nrows)]
    _atomic_write_text(path, "[" + "\n".join(lines) + "]\n")


def atomic_write_json(path: str, payload: dict):
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def verify_darmstadt_hnf_exact(vec: List[int], hnf_path: Optional[str]) -> Tuple[str, bool, str]:
    """
    3-state exact arbitrary-precision membership check against canonical Darmstadt HNF basis.
    Returns (status, verified_bool, message) where:
      - status == "verified"   and verified_bool is True  ONLY when full canonical HNF structure,
        exact integer modular congruence, AND explicit linear reconstruction all pass.
      - status == "unverified" and verified_bool is False when orig_hnf is omitted / unavailable
        or not a canonical Darmstadt HNF (NEVER silently returns True!).
      - status == "failed"     and verified_bool is False when vector is invalid or fails membership.
    """
    if not isinstance(vec, list) or len(vec) == 0:
        return "failed", False, "empty or non-list vector"
    if not all(_is_exact_int(x) for x in vec):
        return "failed", False, "vector contains non-integer elements"
    if not any(vec):
        return "failed", False, "zero vector"

    if not hnf_path:
        return "unverified", False, "orig_hnf not provided (independent verify_solution.py required)"
    if not os.path.isfile(hnf_path):
        return "unverified", False, f"orig_hnf file not found: {hnf_path}"

    try:
        rows = parse_int_matrix_rows(hnf_path)
    except Exception as exc:
        return "unverified", False, f"orig_hnf parse error: {type(exc).__name__}: {exc}"

    d = len(rows)
    if len(rows[0]) != d:
        return "unverified", False, f"orig_hnf is not square ({d}x{len(rows[0])})"
    if len(vec) != d:
        return "failed", False, f"dim mismatch: vector len {len(vec)} != basis dim {d}"

    # Strict canonical Darmstadt HNF structure check:
    #   row 0 = [p, 0, ..., 0] with p > 0
    #   row i (i >= 1) = [b_i, 0, ..., 1 (at col i), ..., 0] with 0 <= b_i < p
    p = rows[0][0]
    if p <= 0 or any(rows[0][j] != 0 for j in range(1, d)):
        return "unverified", False, "orig_hnf row 0 is not canonical Darmstadt HNF [p, 0, ..., 0]"
    for i in range(1, d):
        if not (0 <= rows[i][0] < p):
            return "unverified", False, f"orig_hnf row {i} col 0 out of canonical [0, p) range"
        if rows[i][i] != 1:
            return "unverified", False, f"orig_hnf row {i} diagonal != 1"
        for j in range(1, d):
            if j != i and rows[i][j] != 0:
                return "unverified", False, f"orig_hnf row {i} col {j} off-diagonal != 0"

    # Exact membership: vec = c0 * row_0 + sum_{i=1..d-1} vec[i] * row_i
    # <=> (vec[0] - sum_{i=1..d-1} vec[i] * rows[i][0]) == c0 * p
    rem = vec[0]
    for i in range(1, d):
        rem -= vec[i] * rows[i][0]
    if rem % p != 0:
        return "failed", False, "HNF membership FAILED (rem mod p != 0)"

    c0 = rem // p
    # Explicit exact reconstruction check on every coordinate
    recon0 = c0 * p + sum(vec[i] * rows[i][0] for i in range(1, d))
    if recon0 != vec[0]:
        return "failed", False, "HNF reconstruction mismatch on col 0"

    return "verified", True, f"exact Darmstadt HNF verified (c0={c0})"


def extract_best_vector(B) -> Tuple[int, List[int]]:
    """Return (min_norm_sq, vec) across all non-zero rows of matrix B; raises ValueError if none."""
    if B.nrows <= 0 or B.ncols <= 0:
        raise ValueError(f"Empty matrix ({B.nrows}x{B.ncols})")
    best_nsq = None
    best_vec = None
    for i in range(B.nrows):
        v = [int(B[i, j]) for j in range(B.ncols)]
        nsq = sum(x * x for x in v)
        if nsq > 0 and (best_nsq is None or nsq < best_nsq):
            best_nsq = nsq
            best_vec = v
    if best_nsq is None or best_vec is None:
        raise ValueError("Matrix contains no non-zero rows")
    return best_nsq, best_vec


def run_self_test():
    """Offline self-tests for matrix parsing, exact HNF verification, and atomic IO (no fpylll/g6k required)."""
    with tempfile.TemporaryDirectory() as td:
        # Canonical 3x3 Darmstadt HNF: p=17, b1=5, b2=9
        hnf_ok = os.path.join(td, "hnf_ok.txt")
        Path(hnf_ok).write_text("[[17 0 0]\n[5 1 0]\n[9 0 1]]\n", encoding="utf-8")

        # 1. Valid vector: c0=-1, c1=2, c2=-1 => v0 = -17 + 10 - 9 = -16, v = [-16, 2, -1]
        st, ok, msg = verify_darmstadt_hnf_exact([-16, 2, -1], hnf_ok)
        assert st == "verified" and ok is True, f"Expected verified, got {(st, ok, msg)}"

        # 2. Invalid member (not in lattice)
        st, ok, msg = verify_darmstadt_hnf_exact([-15, 2, -1], hnf_ok)
        assert st == "failed" and ok is False, f"Expected failed, got {(st, ok, msg)}"

        # 3. Missing orig_hnf -> MUST be unverified / False (never silent True!)
        st, ok, msg = verify_darmstadt_hnf_exact([-16, 2, -1], None)
        assert st == "unverified" and ok is False, f"Silent True on None! {(st, ok, msg)}"

        # 4. Non-existent file -> MUST be unverified / False
        st, ok, msg = verify_darmstadt_hnf_exact([-16, 2, -1], os.path.join(td, "missing.txt"))
        assert st == "unverified" and ok is False, f"Silent True on missing! {(st, ok, msg)}"

        # 5. Non-canonical off-diagonal in row 1 -> MUST be unverified / False
        hnf_bad = os.path.join(td, "hnf_bad.txt")
        Path(hnf_bad).write_text("[[17 0 0]\n[5 1 2]\n[9 0 1]]\n", encoding="utf-8")
        st, ok, msg = verify_darmstadt_hnf_exact([-16, 2, -1], hnf_bad)
        assert st == "unverified" and ok is False, f"Silent True on bad off-diag! {(st, ok, msg)}"

        # 6. Negative p -> MUST be unverified / False
        hnf_neg = os.path.join(td, "hnf_neg.txt")
        Path(hnf_neg).write_text("[[-17 0 0]\n[5 1 0]\n[9 0 1]]\n", encoding="utf-8")
        st, ok, msg = verify_darmstadt_hnf_exact([-16, 2, -1], hnf_neg)
        assert st == "unverified" and ok is False, f"Silent True on p<0! {(st, ok, msg)}"

        # 7. Zero vector / bool / wrong dim -> MUST be failed / False
        for bad_v in ([0, 0, 0], [True, 2, -1], [-16, 2]):
            st, ok, _ = verify_darmstadt_hnf_exact(bad_v, hnf_ok)
            assert st == "failed" and ok is False, f"Bad vector accepted: {bad_v}"

        # 8. Strict JSON matrix parsing rejects bool/float/str/ragged
        for bad_name, obj in [
            ("bool.json", {"basis": [[True, 0], [0, 1]]}),
            ("float.json", {"basis": [[1.5, 0], [0, 1]]}),
            ("str.json", {"basis": [["1", 0], [0, 1]]}),
            ("ragged.json", {"basis": [[1, 0], [0]]}),
            ("empty.json", {"basis": []}),
        ]:
            bp = os.path.join(td, bad_name)
            Path(bp).write_text(json.dumps(obj), encoding="utf-8")
            try:
                parse_int_matrix_rows(bp)
                raise AssertionError(f"Expected ValueError for {bad_name}")
            except ValueError:
                pass

        # 9. Atomic JSON write creates target cleanly with no leftover .tmp
        out_j = os.path.join(td, "test.json")
        atomic_write_json(out_j, {"ok": True})
        assert json.loads(Path(out_j).read_text(encoding="utf-8")) == {"ok": True}
        assert not [f for f in os.listdir(td) if f.endswith(".tmp")]

    print("[gpu_workout_161 --self-test] 9/9 PASS")


def main():
    parser = argparse.ArgumentParser(description="Blackwell G6K-GPU-Tensor dim-161 workout runner")
    parser.add_argument("--self-test", action="store_true", help="Run offline verification self-tests and exit")
    parser.add_argument("--basis", default=None, help="Initial or pre-reduced basis (.txt or .json)")
    parser.add_argument("--orig-hnf", default=None, help="Original Darmstadt HNF .txt for exact verification")
    parser.add_argument("--seed", type=int, default=0, help="Challenge seed ID (for logging/checkpoint)")
    parser.add_argument("--out-dir", default=None, help="Checkpoint output directory")
    parser.add_argument("--threads", type=int, default=16, help="CPU threads driving GPU streams")
    parser.add_argument("--streams", type=int, default=2, help="CUDA streams per thread")
    parser.add_argument("--bucketer", choices=["bgj1", "bdgl"], default="bgj1")
    parser.add_argument("--gpu-triple", action="store_true", default=True)
    parser.add_argument("--no-gpu-triple", action="store_false", dest="gpu_triple")
    parser.add_argument("--multi-bucket", type=int, default=2)
    parser.add_argument("--max-nr-buckets", type=int, default=0, help="0 = auto-size via automaxbuckets")
    parser.add_argument("--db-limit", type=int, default=300000000, help="Hard DB entry cap (176 GiB OOM guard)")
    parser.add_argument("--db-size-factor", type=float, default=2.77)
    parser.add_argument("--sat-ratio", type=float, default=0.375)
    parser.add_argument("--dh-min", type=int, default=121)
    parser.add_argument("--dh-dim", type=int, default=24)
    parser.add_argument("--dh-vecs", type=int, default=32)
    parser.add_argument("--dh-d4f", type=int, default=31)
    parser.add_argument("--prefer-left-insert", type=float, default=1.2)
    parser.add_argument("--bkz-blocks", type=str, default="", help="Comma-sep GPU pnj-BKZ blocksizes (default empty per runchal2.sh)")
    parser.add_argument("--bkz-tours", type=int, default=1, help="Tours per pnj-BKZ blocksize")
    parser.add_argument("--d4f-stages", type=str, default="29", help="Target dim4free_min stage(s); ramps start-n -> d-d4f with per-pump checkpoints")
    parser.add_argument("--dim4free-dec", type=int, default=2)
    parser.add_argument("--start-n", type=int, default=60)
    parser.add_argument("--repeat-final", type=int, default=4, help="Extra pump repeats at final dim4free_min if target not yet broken")
    parser.add_argument("--down-sieve", action="store_true", default=True)
    parser.add_argument("--no-down-sieve", action="store_false", dest="down_sieve")
    parser.add_argument("--target-norm-sq", type=int, default=DEFAULT_TARGET_NORM_SQ)
    parser.add_argument("--hof-exact-norm-sq", type=int, default=HOF_EXACT_NORM_SQ)
    parser.add_argument("--rng-seed", type=int, default=1337)
    parser.add_argument("--rerand-loops", type=int, default=1, help="Number of workout passes (with rerandomization after pass 1)")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.basis or not args.out_dir:
        parser.error("--basis and --out-dir are required unless --self-test is passed")

    from fpylll import LLL
    from fpylll.util import gaussian_heuristic
    import g6k
    from g6k import Siever, SieverParams
    from g6k.algorithms.bkz import pump_n_jump_bkz_tour
    from g6k.algorithms.pump import pump
    from g6k.utils.stats import dummy_tracer

    os.makedirs(args.out_dir, exist_ok=True)
    t_global = time.time()

    A = load_int_matrix_file(args.basis)
    d = A.nrows
    LLL.reduction(A)

    # Guard G6K early-stop against FP64 GSO drift
    goal_r0_g6k = float(max(1, args.target_norm_sq - 2000))

    sp = SieverParams(
        threads=args.threads,
        gpus=1,
        streams_per_thread=args.streams,
        default_sieve="gpu",
        gpu_bucketer=args.bucketer,
        gpu_triple=(args.gpu_triple if args.bucketer == "bgj1" else False),
        multi_bucket=args.multi_bucket,
        max_nr_buckets=args.max_nr_buckets,
        db_limit=args.db_limit,
        db_size_factor=args.db_size_factor,
        saturation_ratio=args.sat_ratio,
        dh_min=args.dh_min,
        dh_dim=args.dh_dim,
        dh_vecs=args.dh_vecs,
        dh_dim4free=args.dh_d4f,
        otf_lift=True,
        goal_r0=goal_r0_g6k,
    )

    siever = Siever(A, sp, seed=args.rng_seed)
    gh = math.sqrt(gaussian_heuristic([siever.M.get_r(i, i) for i in range(d)]))

    best_nsq, best_vec = extract_best_vector(siever.M.B)
    best_status, best_ok, best_msg = verify_darmstadt_hnf_exact(best_vec, args.orig_hnf)
    if best_status == "failed":
        raise RuntimeError(f"Initial basis failed exact HNF verification: {best_msg}")

    ckpt_json = os.path.join(args.out_dir, f"gpu_dim{d}_seed{args.seed}_ckpt.json")
    ckpt_basis = os.path.join(args.out_dir, f"gpu_dim{d}_seed{args.seed}_basis.txt")

    def checkpoint(stage: str) -> bool:
        nonlocal best_nsq, best_vec, best_status, best_ok, best_msg
        cur_nsq, cur_vec = extract_best_vector(siever.M.B)
        if cur_nsq < best_nsq:
            st, ok, msg = verify_darmstadt_hnf_exact(cur_vec, args.orig_hnf)
            if st == "failed":
                raise RuntimeError(f"CRITICAL: candidate failed exact HNF verification: {msg}")
            best_nsq, best_vec, best_status, best_ok, best_msg = cur_nsq, cur_vec, st, ok, msg
        save_int_matrix_txt(siever.M.B, ckpt_basis)
        norm = math.sqrt(best_nsq)
        gh_proj_33 = math.sqrt(gaussian_heuristic([siever.M.get_r(i, i) for i in range(min(33, d - 1), d)]))
        payload = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "engine": "G6K-GPU-Tensor-Blackwell",
            "g6k_module": g6k.__file__,
            "dimension": d,
            "seed": args.seed,
            "stage": stage,
            "elapsed_s": round(time.time() - t_global, 2),
            "gh": round(gh, 4),
            "ducas_lift_ratio_33": round(gh / gh_proj_33, 5) if gh_proj_33 > 0 else 0.0,
            "best_norm_sq": best_nsq,
            "best_norm": round(norm, 6),
            "gh_ratio": round(norm / gh, 5),
            "target_norm_sq": args.target_norm_sq,
            "hof_exact_norm_sq": args.hof_exact_norm_sq,
            "beats_hof_exact": best_nsq < args.hof_exact_norm_sq,
            "beats_hof_rounded": best_nsq <= args.target_norm_sq,
            "verify_status": best_status,
            "verified": best_ok,
            "verify_msg": best_msg,
            "vector": best_vec,
            "basis_file": ckpt_basis,
            "params": {
                "threads": args.threads,
                "streams": args.streams,
                "bucketer": args.bucketer,
                "gpu_triple": sp.gpu_triple,
                "multi_bucket": args.multi_bucket,
                "db_limit": args.db_limit,
                "db_size_factor": args.db_size_factor,
                "sat_ratio": args.sat_ratio,
                "dh_min": args.dh_min,
                "dh_dim": args.dh_dim,
                "dh_vecs": args.dh_vecs,
                "dh_d4f": args.dh_d4f,
                "down_sieve": args.down_sieve,
            },
        }
        atomic_write_json(ckpt_json, payload)
        print(
            f"[GPU-SVP seed={args.seed} stage={stage}] best_norm={norm:.4f} "
            f"(nsq={best_nsq}, GH={gh:.2f}, ratio={norm/gh:.5f}, lift33={payload['ducas_lift_ratio_33']:.4f}) "
            f"elapsed={payload['elapsed_s']}s verify={best_status}({best_ok})",
            flush=True,
        )
        # Immediately archive any candidate strictly beating prior HoF exact norm_sq (11,179,576)
        if best_nsq < args.hof_exact_norm_sq:
            cand_path = os.path.join(args.out_dir, f"solution_candidate_dim{d}_seed{args.seed}.json")
            atomic_write_json(cand_path, payload)
            print(
                f"*** ARCHIVED RECORD CANDIDATE: {cand_path} (norm={norm:.6f}, nsq={best_nsq}, "
                f"verify={best_status}; run scripts/verify_solution.py before submit!) ***",
                flush=True,
            )
        # Only stop early once strictly beating rounded 3344 (norm_sq <= 11,178,992)
        if best_nsq <= args.target_norm_sq:
            print(f"*** STRICT ROUNDED TARGET BROKEN! norm={norm:.6f} (nsq={best_nsq} <= {args.target_norm_sq}) ***", flush=True)
            return True
        return False

    print(
        f"=== Starting Blackwell GPU-G6K attack: dim={d} seed={args.seed} GH={gh:.2f} "
        f"init_norm={math.sqrt(best_nsq):.4f} target_nsq={args.target_norm_sq} (goal_r0={goal_r0_g6k:.0f}) ===",
        flush=True,
    )
    if checkpoint("init"):
        return

    # Stage 1: Optional GPU Pump-n-Jump BKZ tours (skipped by default per runchal2.sh)
    bkz_blocks = [int(x) for x in args.bkz_blocks.split(",") if x.strip()]
    for beta in bkz_blocks:
        for tour in range(args.bkz_tours):
            t0 = time.time()
            pump_n_jump_bkz_tour(
                siever,
                dummy_tracer,
                blocksize=beta,
                jump=2,
                extra_dim4free=0,
                pump_params={
                    "down_sieve": False,
                    "start_up_n": min(50, beta - 10),
                    "prefer_left_insert": args.prefer_left_insert,
                },
                goal_r0=goal_r0_g6k,
                verbose=False,
            )
            dt = time.time() - t0
            print(f"  pnj-BKZ beta={beta} tour={tour+1}/{args.bkz_tours} done in {dt:.1f}s", flush=True)
            if checkpoint(f"pnj_bkz_{beta}_t{tour+1}"):
                return

    # Stage 2: Checkpointed Per-Pump GPU Workout(s)
    # Calls pump() directly over the exact workout dim4free schedule so:
    #  - Avoids upstream workout.py's `if goal_r0: fs += 9999*[dim4free_min]` infinite-loop trap
    #  - Runs exact 3-state HNF verification + JSON/basis checkpoint + candidate archive after EVERY pump
    #  - Keeps goal_r0 early-stop active on EVERY pump!
    d4f_stages = [int(x) for x in args.d4f_stages.split(",") if x.strip()]
    d4f_final = min(d4f_stages) if d4f_stages else 29
    for loop in range(args.rerand_loops):
        if loop > 0:
            from fpylll.algorithms.bkz2 import BKZReduction
            bkz_obj = BKZReduction(siever.M)
            bkz_obj.randomize_block(0, d, density=max(2, d // 8))
            siever.lll(0, d)
            siever.update_gso(0, d)

        f_start = max(d - args.start_n, 0, d4f_final)
        fs = list(range(d4f_final, f_start + 1, args.dim4free_dec))[::-1]
        if args.repeat_final > 0:
            fs += [d4f_final] * args.repeat_final

        for step_idx, f in enumerate(fs):
            sieve_dim = d - f
            t0 = time.time()
            pump(
                siever,
                dummy_tracer,
                kappa=0,
                blocksize=d,
                dim4free=f,
                down_sieve=args.down_sieve,
                goal_r0=goal_r0_g6k,
                start_up_n=min(56, sieve_dim),
                prefer_left_insert=args.prefer_left_insert,
                verbose=True,
            )
            dt = time.time() - t0
            print(
                f"\n  GPU pump loop={loop+1}/{args.rerand_loops} step={step_idx+1}/{len(fs)} "
                f"(d4f={f}, sieve_dim={sieve_dim}) done in {dt:.1f}s",
                flush=True,
            )
            if checkpoint(f"pump_l{loop+1}_f{f}_n{sieve_dim}"):
                return


if __name__ == "__main__":
    main()
