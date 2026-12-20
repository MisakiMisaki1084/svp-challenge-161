#!/usr/bin/env python3
"""Deep progressive BKZ + CPU G6K workout / pump-and-sieve pipeline for Darmstadt SVP Challenge.

Designed for Colab G4's 48-core AMD EPYC 9B45 (176 GiB RAM, AVX-512) with:
- Seamless resume from pre-reduced basis checkpoints (from `seed_scan.py`, `colab/prereduce_161.py`,
  or a previous preempted `bkz_pipeline.py` run).
- Progressive stages:
  1. Optional fpylll LLL + BKZ-2.0 (`--bkz-blocks 40,50,55,60`) with pruning strategies.
  2. Optional CPU G6K progressive `pump_n_jump_bkz_tour` (`--g6k-bkz-tours 65:2,70:2,75:2,80:2`).
  3. Optional CPU G6K progressive `workout` (`--workout-dim4free 48,44,40,36,32`) with full
     multi-threaded sieving (`--threads 48`, `saturation_ratio`, `db_size_factor`).
  4. Optional unimodular randomization + re-workout rounds (`--rerandomize-rounds`) if plateaued.
- Atomic basis + JSON checkpointing after EVERY single stage/tour (and optional Google Drive mirror).
- Exact arbitrary-precision verification via `verify_solution.verify_solution()` against the
  ORIGINAL Darmstadt HNF basis file on every improvement, automatically exporting
  `solution_candidate_dim{d}_seed{s}.json` the instant the record is broken.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_lattice
import verify_solution


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_darmstadt_basis(path: Path, rows: Sequence[Sequence[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write("[")
        last = len(rows) - 1
        for idx, row in enumerate(rows):
            line = "[" + " ".join(str(int(x)) for x in row) + "]"
            f.write(line + ("\n" if idx < last else ""))
        f.write("]\n")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Dict[str, Any], mirror_drive: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    if mirror_drive and os.path.isdir("/content/drive/MyDrive"):
        drive_dir = Path("/content/drive/MyDrive/svp_challenge_161/checkpoints")
        drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, drive_dir / path.name)


def matrix_to_rows(A: Any, n: int) -> List[List[int]]:
    return [[int(A[i, j]) for j in range(n)] for i in range(n)]


def shortest_row(A: Any, n: int) -> Tuple[List[int], int]:
    best_vec = [int(A[0, j]) for j in range(n)]
    best_sq = sum(x * x for x in best_vec)
    for r in range(1, n):
        v = [int(A[r, j]) for j in range(n)]
        sq = sum(x * x for x in v)
        if 0 < sq < best_sq:
            best_sq = sq
            best_vec = v
    return best_vec, best_sq


def make_gso(A: Any) -> Any:
    from fpylll import GSO

    for ftype in ("ld", "dd", "mpfr", "double"):
        try:
            M = GSO.Mat(A, float_type=ftype)
            M.update_gso()
            return M
        except Exception:
            continue
    M = GSO.Mat(A)
    M.update_gso()
    return M


def gso_slope(M: Any, n: int) -> float:
    lo = min(10, n // 4)
    hi = max(lo + 2, n - 10)
    xs = list(range(lo, hi))
    ys = [0.5 * math.log(max(M.get_r(i, i), 1e-30)) for i in xs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def parse_bkz_tours(spec: str) -> List[Tuple[int, int]]:
    """Parse '65:2,70:2,75:3' into [(65, 2), (70, 2), (75, 3)]."""
    out: List[Tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            b_s, t_s = part.split(":", 1)
            out.append((int(b_s), int(t_s)))
        else:
            out.append((int(part), 1))
    return out


def parse_int_list(spec: str) -> List[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def unimodular_randomize_basis(A: Any, n: int, rng_seed: int, swaps: int = 3) -> None:
    """Apply random unimodular row operations (det = +-1) to escape local BKZ/workout basins."""
    rng = random.Random(rng_seed)
    # Apply small unimodular shears among middle/tail rows while preserving lattice exactly
    for _ in range(swaps * n):
        i = rng.randrange(0, n)
        j = rng.randrange(0, n)
        if i == j:
            continue
        sign = rng.choice((-1, 1))
        for col in range(n):
            A[i, col] = int(A[i, col]) + sign * int(A[j, col])
    from fpylll import LLL

    LLL.reduction(A)


class PipelineState:
    def __init__(
        self,
        dim: int,
        seed: int,
        orig_basis_path: Path,
        ckpt_dir: Path,
        target_norm: str,
        target_norm_sq: Optional[int],
    ) -> None:
        self.dim = dim
        self.seed = seed
        self.orig_basis_path = orig_basis_path
        self.ckpt_dir = ckpt_dir
        self.target_norm = target_norm
        self.target_norm_sq = target_norm_sq
        self.ckpt_json = ckpt_dir / f"pipeline_dim{dim}_seed{seed}.json"
        self.latest_basis = ckpt_dir / f"pipeline_dim{dim}_seed{seed}_latest_basis.txt"
        self.best_json = ckpt_dir / f"best_dim{dim}_seed{seed}.json"
        self.candidate_json = ckpt_dir / f"solution_candidate_dim{dim}_seed{seed}.json"
        self.completed_stages: List[str] = []
        self.history: List[Dict[str, Any]] = []
        self.best_ver: Optional[Dict[str, Any]] = None
        self.best_vec: Optional[List[int]] = None
        self.best_sq: int = 10**30
        self.t_start = time.time()

    def load_if_exists(self) -> bool:
        if not self.ckpt_json.is_file():
            return False
        try:
            data = json.loads(self.ckpt_json.read_text(encoding="utf-8"))
            self.completed_stages = list(data.get("completed_stages", []))
            self.history = list(data.get("history", []))
            if data.get("best_vector") and data.get("best_norm_sq"):
                self.best_vec = [int(x) for x in data["best_vector"]]
                self.best_sq = int(data["best_norm_sq"])
                self.best_ver = data.get("best_verification")
            return True
        except Exception as exc:
            print(f"[pipeline] WARNING: failed to load checkpoint {self.ckpt_json}: {exc}", flush=True)
            return False

    def check_and_record(
        self,
        stage_id: str,
        A: Any,
        elapsed_sec: float,
        extra_candidates: Optional[Sequence[Sequence[int]]] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Verify shortest candidate against original HNF basis, save basis & JSON atomically.

        Returns True if record target was strictly beaten!
        """
        cand_vec, cand_sq = shortest_row(A, self.dim)
        if extra_candidates:
            for ev in extra_candidates:
                if len(ev) == self.dim:
                    esq = sum(int(x) * int(x) for x in ev)
                    if 0 < esq < cand_sq:
                        cand_sq = esq
                        cand_vec = [int(x) for x in ev]

        improved = cand_sq < self.best_sq
        ver = verify_solution.verify_solution(
            self.orig_basis_path,
            cand_vec,
            target_norm=self.target_norm,
            target_norm_sq=self.target_norm_sq,
        )
        if not ver["valid_lattice_vector"]:
            raise RuntimeError(
                f"CRITICAL: candidate vector at stage {stage_id} FAILED exact HNF verification: {ver['message']}"
            )

        if improved:
            self.best_sq = ver["norm_sq"]
            self.best_vec = cand_vec
            self.best_ver = ver

        M = make_gso(A)
        slope = round(gso_slope(M, self.dim), 6)
        r0 = round(math.sqrt(max(M.get_r(0, 0), 0.0)), 4)

        entry = {
            "utc": utc_now(),
            "stage": stage_id,
            "stage_sec": round(elapsed_sec, 2),
            "total_elapsed_sec": round(time.time() - self.t_start, 2),
            "stage_norm": round(ver["norm_float"], 6),
            "stage_norm_sq": ver["norm_sq"],
            "best_norm": round(self.best_ver["norm_float"], 6) if self.best_ver else round(ver["norm_float"], 6),
            "best_norm_sq": self.best_sq,
            "gh": ver.get("gh"),
            "gh_ratio": self.best_ver.get("gh_ratio") if self.best_ver else ver.get("gh_ratio"),
            "r0": r0,
            "gso_slope": slope,
            "improved": improved,
            **(extra_meta or {}),
        }
        self.history.append(entry)
        if stage_id not in self.completed_stages:
            self.completed_stages.append(stage_id)

        # Save basis atomically
        rows = matrix_to_rows(A, self.dim)
        write_darmstadt_basis(self.latest_basis, rows)
        stage_basis = self.ckpt_dir / f"basis_dim{self.dim}_seed{self.seed}_{stage_id}.txt"
        write_darmstadt_basis(stage_basis, rows)

        # Save pipeline state atomically
        ckpt_payload = {
            "utc": utc_now(),
            "dimension": self.dim,
            "seed": self.seed,
            "orig_basis_path": str(self.orig_basis_path),
            "latest_basis_path": str(self.latest_basis),
            "completed_stages": self.completed_stages,
            "best_norm": self.best_ver["norm_float"] if self.best_ver else None,
            "best_norm_exact": self.best_ver["norm_exact"] if self.best_ver else None,
            "best_norm_sq": self.best_sq,
            "best_norm_rounded": self.best_ver["norm_rounded"] if self.best_ver else None,
            "gh": self.best_ver.get("gh") if self.best_ver else None,
            "gh_ratio": self.best_ver.get("gh_ratio") if self.best_ver else None,
            "best_verification": self.best_ver,
            "best_vector": self.best_vec,
            "history": self.history,
        }
        atomic_write_json(self.ckpt_json, ckpt_payload, mirror_drive=True)

        if improved and self.best_ver is not None:
            best_payload = {
                "utc": utc_now(),
                "dimension": self.dim,
                "seed": self.seed,
                "stage": stage_id,
                "norm": self.best_ver["norm_float"],
                "norm_exact": self.best_ver["norm_exact"],
                "norm_sq": self.best_ver["norm_sq"],
                "norm_rounded": self.best_ver["norm_rounded"],
                "gh": self.best_ver.get("gh"),
                "gh_ratio": self.best_ver.get("gh_ratio"),
                "verified": True,
                "orig_basis_path": str(self.orig_basis_path),
                "vector": self.best_vec,
            }
            atomic_write_json(self.best_json, best_payload, mirror_drive=True)

        beat_exact = bool(
            self.best_ver
            and (
                (self.dim == 161 and self.best_ver.get("beats_hof_161_exact"))
                or (self.dim != 161 and self.best_ver.get("beats_target_norm"))
            )
        )
        beat_rounded = bool(
            self.best_ver
            and (
                (self.dim == 161 and self.best_ver.get("beats_hof_161_rounded"))
                or (self.dim != 161 and self.best_ver.get("beats_target_rounded"))
            )
        )
        if beat_exact and self.best_ver is not None:
            cand_payload = {
                "utc": utc_now(),
                "dimension": self.dim,
                "seed": self.seed,
                "stage": stage_id,
                "norm": self.best_ver["norm_float"],
                "norm_exact": self.best_ver["norm_exact"],
                "norm_sq": self.best_ver["norm_sq"],
                "norm_rounded": self.best_ver["norm_rounded"],
                "beats_hof_161_exact": beat_exact,
                "beats_hof_161_rounded": beat_rounded,
                "gh": self.best_ver.get("gh"),
                "gh_ratio": self.best_ver.get("gh_ratio"),
                "algorithm": ["sieving", "BKZ"],
                "verified": True,
                "orig_basis_path": str(self.orig_basis_path),
                "vector": self.best_vec,
            }
            atomic_write_json(self.candidate_json, cand_payload, mirror_drive=True)

        tag = " [NEW BEST]" if improved else ""
        if beat_rounded:
            tag += " *** RECORD BROKEN (ROUNDED <= 3343)! ***"
        elif beat_exact:
            tag += " *** STRICT EXACT RECORD BEATEN (< 11179576, continuing for <= 11178992) ***"
        print(
            f"[{utc_now()}] stage={stage_id:<18s} | {elapsed_sec:7.1f}s | "
            f"stage_norm={ver['norm_float']:.4f} | best={entry['best_norm']:.4f} "
            f"(sq={self.best_sq}, GH={entry['gh_ratio']:.5f}) | slope={slope:.5f}{tag}",
            flush=True,
        )
        return beat_rounded


def build_stage_plan(args: argparse.Namespace) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    for beta in parse_int_list(args.bkz_blocks):
        plan.append({"kind": "bkz", "id": f"bkz{beta}", "beta": beta, "max_loops": args.bkz_max_loops})
    for beta, tours in parse_bkz_tours(args.g6k_bkz_tours):
        for t in range(1, tours + 1):
            plan.append({"kind": "g6k_bkz", "id": f"g6k_bkz{beta}_t{t}", "beta": beta, "tour": t})
    for d4f in parse_int_list(args.workout_dim4free):
        plan.append({"kind": "workout", "id": f"workout_d4f{d4f}", "dim4free_min": d4f})
    for r in range(1, args.rerandomize_rounds + 1):
        plan.append({"kind": "rerand_workout", "id": f"rerand{r}_d4f{args.rerandomize_dim4free}", "round": r, "dim4free_min": args.rerandomize_dim4free})
    return plan


def main() -> int:
    repo_root = SCRIPT_DIR.parent
    ap = argparse.ArgumentParser(
        description="Deep progressive BKZ + CPU G6K workout pipeline with atomic checkpointing."
    )
    ap.add_argument("--dim", type=int, default=161)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--orig-basis", default=None, help="Original Darmstadt HNF basis path (auto-inferred from data/ if omitted)")
    ap.add_argument("--init-basis", default=None, help="Optional pre-reduced starting basis path")
    ap.add_argument("--data-dir", default=str(repo_root / "data"))
    ap.add_argument("--ckpt-dir", default=str(repo_root / "colab" / "checkpoints" / "bkz_pipeline"))
    ap.add_argument("--auto-fetch", action="store_true", help="Fetch original basis via generate_lattice.py if missing")
    ap.add_argument("--bkz-blocks", default="40,50,55,60", help="fpylll BKZ-2.0 progressive block sizes (empty to skip)")
    ap.add_argument("--bkz-max-loops", type=int, default=10)
    ap.add_argument("--strategy-file", default=None, help="Optional fplll strategy JSON")
    ap.add_argument(
        "--g6k-bkz-tours",
        default="",
        help="CPU G6K pump_n_jump_bkz_tour schedule, e.g. '65:2,70:2,75:2,80:2'",
    )
    ap.add_argument(
        "--extra-dim4free",
        type=int,
        default=12,
        help="extra_dim4free for G6K pump_n_jump_bkz_tour (default: 12)",
    )
    ap.add_argument(
        "--workout-dim4free",
        default="",
        help="CPU G6K workout dim4free_min sequence, e.g. '60,54,48,44,40' (sieve_dim = dim - d4f)",
    )
    ap.add_argument("--dim4free-dec", type=int, default=2, help="workout dim4free decrement per pump (default: 2)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 16, help="G6K threads (default: all CPUs)")
    ap.add_argument("--db-size-factor", type=float, default=2.77, help="G6K db_size_factor (default: 2.77)")
    ap.add_argument("--saturation-ratio", type=float, default=0.375, help="G6K saturation_ratio (default: 0.375)")
    ap.add_argument("--db-limit", type=int, default=300_000_000, help="Hard DB size cap for OOM safety (default: 300M)")
    ap.add_argument("--gpus", type=int, default=0, help="Number of GPUs for G6K-GPU-Tensor (0 = CPU G6K)")
    ap.add_argument("--gpu-bucketer", default="bdgl", help="G6K-GPU-Tensor gpu_bucketer (default: bdgl)")
    ap.add_argument("--multi-bucket", type=int, default=2, help="G6K-GPU-Tensor multi_bucket (default: 2)")
    ap.add_argument("--dh-min", type=int, default=121, help="G6K-GPU-Tensor dual-hash min dim (default: 121)")
    ap.add_argument("--dh-dim", type=int, default=24, help="G6K-GPU-Tensor dual-hash dim (default: 24)")
    ap.add_argument("--dh-vecs", type=int, default=32, help="G6K-GPU-Tensor dual-hash vecs (default: 32)")
    ap.add_argument("--dh-d4f", type=int, default=31, help="G6K-GPU-Tensor dual-hash d4f (default: 31)")
    ap.add_argument("--rerandomize-rounds", type=int, default=0, help="Extra unimodular re-randomization workout rounds")
    ap.add_argument("--rerandomize-dim4free", type=int, default=42)
    ap.add_argument("--target-norm", default="3344")
    ap.add_argument(
        "--target-norm-sq",
        type=int,
        default=verify_solution.HOF_DIM161_ROUNDED_CUTOFF_SQ,
        help="Victory stop squared-norm cutoff (default 11178992 -> norm < 3343.50, rounded <= 3343)",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from checkpoint & skip completed stages")
    ap.add_argument("--stop-on-record", action="store_true", default=True, help="Stop immediately once record is broken")
    ap.add_argument("--plan-only", action="store_true", help="Print resolved execution plan and exit (dry run)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.orig_basis:
        orig_basis_path = Path(args.orig_basis)
    else:
        orig_basis_path = data_dir / generate_lattice.basis_filename(args.dim, args.seed)
        if not orig_basis_path.is_file() and args.auto_fetch:
            generate_lattice.ensure_basis(args.dim, args.seed, data_dir, backend="auto")

    if not orig_basis_path.is_file():
        print(f"[pipeline] ERROR: original basis not found: {orig_basis_path}", file=sys.stderr)
        return 1

    plan = build_stage_plan(args)
    state = PipelineState(
        dim=args.dim,
        seed=args.seed,
        orig_basis_path=orig_basis_path,
        ckpt_dir=ckpt_dir,
        target_norm=args.target_norm,
        target_norm_sq=args.target_norm_sq if args.dim == 161 else None,
    )
    resumed = args.resume and state.load_if_exists()

    if args.plan_only:
        print(f"=== bkz_pipeline.py plan (dim={args.dim}, seed={args.seed}) ===")
        print(f"  orig_basis : {orig_basis_path}")
        print(f"  init_basis : {args.init_basis or (state.latest_basis if resumed and state.latest_basis.is_file() else orig_basis_path)}")
        print(f"  ckpt_dir   : {ckpt_dir}")
        print(f"  threads    : {args.threads}")
        print(f"  resumed    : {resumed} (completed={state.completed_stages})")
        print(f"  stages ({len(plan)}):")
        for st in plan:
            skip = " [SKIP-DONE]" if (resumed and st["id"] in state.completed_stages) else ""
            print(f"    - {st}{skip}")
        return 0

    from fpylll import BKZ, FPLLL, IntegerMatrix, LLL

    # Choose starting basis: resume latest > explicit --init-basis > orig_basis
    if resumed and state.latest_basis.is_file():
        load_basis = state.latest_basis
        need_initial_lll = False
    elif args.init_basis and Path(args.init_basis).is_file():
        load_basis = Path(args.init_basis)
        need_initial_lll = False
    else:
        load_basis = orig_basis_path
        need_initial_lll = True

    print(
        f"[{utc_now()}] [pipeline] START dim={args.dim} seed={args.seed} "
        f"load={load_basis} orig={orig_basis_path} threads={args.threads} stages={len(plan)}",
        flush=True,
    )

    rows = verify_solution.parse_basis(load_basis)
    n = len(rows)
    if n != args.dim:
        raise ValueError(f"Loaded basis dim {n} != expected {args.dim}")

    A = IntegerMatrix(n, n)
    for i in range(n):
        for j in range(n):
            A[i, j] = rows[i][j]

    if need_initial_lll and ("lll" not in state.completed_stages or not resumed):
        t0 = time.time()
        FPLLL.set_threads(1)
        LLL.reduction(A)
        if state.check_and_record("lll", A, time.time() - t0) and args.stop_on_record:
            print(f"[{utc_now()}] [pipeline] Record beaten after LLL! Stopping.", flush=True)
            return 0
    elif not state.history:
        # Record initial pre-reduced state so best_norm is tracked immediately
        if state.check_and_record("init_loaded", A, 0.0) and args.stop_on_record:
            print(f"[{utc_now()}] [pipeline] Initial basis already beats record! Stopping.", flush=True)
            return 0

    g6k_instance = None
    prev_workout_d4f: Optional[int] = None
    # Guard FP64 GSO drift: subtract 2000 from squared-norm cutoff for G6K's goal_r0
    goal_r0_val = float(max(1, (args.target_norm_sq or verify_solution.HOF_DIM161_ROUNDED_CUTOFF_SQ) - 2000))

    def get_g6k():
        nonlocal g6k_instance
        from g6k import Siever, SieverParams

        sp_kwargs: Dict[str, Any] = {
            "threads": args.threads,
            "db_size_factor": args.db_size_factor,
            "saturation_ratio": args.saturation_ratio,
        }
        if args.gpus > 0:
            sp_kwargs.update(
                {
                    "gpus": args.gpus,
                    "gpu_bucketer": args.gpu_bucketer,
                    "multi_bucket": args.multi_bucket,
                    "max_nr_buckets": 0,
                    "db_limit": args.db_limit,
                    "dh_min": args.dh_min,
                    "dh_dim": args.dh_dim,
                    "dh_vecs": args.dh_vecs,
                    "dh_d4f": args.dh_d4f,
                }
            )
        try:
            params = SieverParams(**sp_kwargs)
        except TypeError:
            # Filter to keys supported by the installed g6k SieverParams
            base_params = SieverParams()
            filtered = {k: v for k, v in sp_kwargs.items() if k in base_params}
            params = SieverParams(**filtered)
        g6k_instance = Siever(A, params)
        return g6k_instance

    def run_workout_stage(g6k_obj: Any, d4f: int, stage_id: str, start_n_val: int) -> None:
        import inspect
        from g6k.algorithms.workout import workout
        from g6k.utils.stats import dummy_tracer

        sig_params = set(inspect.signature(workout).parameters.keys())
        wk_kwargs: Dict[str, Any] = {
            "dim4free_min": d4f,
            "dim4free_dec": args.dim4free_dec,
            "pump_params": {"down_sieve": True, "prefer_left_insert": 1.2},
        }
        if "start_n" in sig_params:
            wk_kwargs["start_n"] = start_n_val
        if "goal_r0" in sig_params:
            wk_kwargs["goal_r0"] = goal_r0_val
        if "save_prefix" in sig_params:
            wk_kwargs["save_prefix"] = str(ckpt_dir / f"pump_dim{args.dim}_seed{args.seed}_{stage_id}")
        # Positional (g6k, tracer, kappa=0, blocksize=n) works in both CPU g6k and G6K-GPU-Tensor
        workout(g6k_obj, dummy_tracer, 0, n, **wk_kwargs)

    for st in plan:
        sid = st["id"]
        if resumed and sid in state.completed_stages:
            if st["kind"] == "workout":
                prev_workout_d4f = int(st["dim4free_min"])
            print(f"[{utc_now()}] [pipeline] Skipping completed stage: {sid}", flush=True)
            continue

        t0 = time.time()
        extra_cands: List[List[int]] = []

        if st["kind"] == "bkz":
            FPLLL.set_threads(1)
            beta = int(st["beta"])
            kwargs: Dict[str, Any] = {"max_loops": int(st["max_loops"])}
            if args.strategy_file and os.path.isfile(args.strategy_file):
                kwargs["strategies"] = args.strategy_file
            try:
                param = BKZ.EasyParam(beta, **kwargs)
            except Exception:
                param = BKZ.Param(
                    block_size=beta,
                    flags=BKZ.AUTO_ABORT | BKZ.MAX_LOOPS | BKZ.GH_BND,
                    max_loops=int(st["max_loops"]),
                )
            BKZ.reduction(A, param)
            g6k_instance = None  # invalidate cached g6k wrapper after fpylll mutation

        elif st["kind"] == "g6k_bkz":
            from g6k.algorithms.bkz import pump_n_jump_bkz_tour
            from g6k.utils.stats import dummy_tracer

            g6k = g6k_instance or get_g6k()
            beta = int(st["beta"])
            pump_n_jump_bkz_tour(
                g6k,
                dummy_tracer,
                blocksize=beta,
                extra_dim4free=args.extra_dim4free,
                pump_params={"down_sieve": True, "prefer_left_insert": 1.2},
            )
            g6k.lll(0, n)
            # Sync reduced basis back into A
            for i in range(n):
                for j in range(n):
                    A[i, j] = int(g6k.M.B[i, j])

        elif st["kind"] == "workout":
            g6k = g6k_instance or get_g6k()
            d4f = int(st["dim4free_min"])
            start_n_val = 50 if prev_workout_d4f is None else max(50, n - prev_workout_d4f - 2)
            run_workout_stage(g6k, d4f, sid, start_n_val)
            prev_workout_d4f = d4f
            g6k.lll(0, n)
            for i in range(n):
                for j in range(n):
                    A[i, j] = int(g6k.M.B[i, j])

        elif st["kind"] == "rerand_workout":
            rnd_seed = args.seed * 10007 + int(st["round"]) * 997
            unimodular_randomize_basis(A, n, rng_seed=rnd_seed, swaps=2)
            g6k_instance = None
            g6k = get_g6k()
            d4f = int(st["dim4free_min"])
            run_workout_stage(g6k, d4f, sid, 50)
            g6k.lll(0, n)
            for i in range(n):
                for j in range(n):
                    A[i, j] = int(g6k.M.B[i, j])

        beat = state.check_and_record(
            sid,
            A,
            time.time() - t0,
            extra_candidates=extra_cands,
            extra_meta={"stage_spec": st},
        )
        if beat and args.stop_on_record:
            print(
                f"[{utc_now()}] [pipeline] RECORD BROKEN at stage={sid}! "
                f"Candidate saved to {state.candidate_json}",
                flush=True,
            )
            return 0

    print(
        f"[{utc_now()}] [pipeline] ALL STAGES COMPLETE | best_norm_sq={state.best_sq} "
        f"| ckpt={state.ckpt_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
