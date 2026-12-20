#!/usr/bin/env python3
"""Multi-process seed screening & progressive BKZ pre-reduction pipeline for Colab G4 (48-core EPYC).

Key features:
- Instant Phase-0 Gaussian Heuristic (GH) / determinant pre-screening across arbitrary seed ranges
  (Darmstadt primes vary by ~2x in [2^(10d-1), 2^(10d)), giving up to ~1.9x higher target vector
  density for low-GH seeds vs seed 0!).
- Auto-generates missing seeds on demand via `generate_lattice.ensure_basis()`.
- Seamlessly resumes from existing reduced bases (including `colab/prereduce_161.py` outputs)
  while ALWAYS verifying candidate vectors against the original Darmstadt HNF basis using
  `verify_solution.verify_solution()`.
- Multi-process `ProcessPoolExecutor` saturating 48-core AMD EPYC 9B45 (with single-threaded
  fplll/OMP per worker to avoid oversubscription).
- Atomic JSON + reduced-basis checkpointing after every completed seed/stage, live flushed logs,
  optional Google Drive mirror, and automatic best-vector / record-breaker saving.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_lattice
import verify_solution


def write_darmstadt_basis(path: Path, rows: Sequence[Sequence[int]]) -> None:
    """Atomically write an integer basis matrix in standard Darmstadt [[...]] format."""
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


def parse_seed_spec(spec: str) -> List[int]:
    seeds: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return sorted(set(seeds))


def fast_gh_info(basis_path: Path, dim: int) -> Tuple[int, float, float]:
    """Read determinant p=B[0][0] from first line of a Darmstadt HNF basis in O(1) time."""
    with basis_path.open("r", encoding="utf-8") as f:
        first_line = f.readline()
    m = re.search(r"\[\[\s*(\d+)", first_line)
    if not m:
        rows = verify_solution.parse_basis(basis_path)
        p = abs(rows[0][0])
    else:
        p = int(m.group(1))
    log_det = math.log(p)
    gh = verify_solution.gaussian_heuristic(log_det, dim)
    p_ratio = p / (2 ** (10 * dim - 1))
    return p, gh, p_ratio


def _find_existing_reduced_basis(
    seed: int, dim: int, basis_dirs: Sequence[Path]
) -> Tuple[Optional[Path], int]:
    """Look for highest-beta reduced basis file for (dim, seed) across candidate directories."""
    best_path: Optional[Path] = None
    best_beta = -1
    patterns = [
        re.compile(rf"basis_(?:dim)?{dim}_seed{seed}_bkz(\d+)\.txt$"),
        re.compile(rf"basis_{dim}_seed{seed}_bkz(\d+)\.txt$"),
        re.compile(rf"basis_(?:dim)?{dim}_seed{seed}_lll\.txt$"),
    ]
    for bdir in basis_dirs:
        if not bdir.is_dir():
            continue
        for entry in bdir.iterdir():
            if not entry.is_file():
                continue
            name = entry.name
            m = patterns[0].match(name) or patterns[1].match(name)
            if m:
                beta = int(m.group(1))
                if beta > best_beta:
                    best_beta = beta
                    best_path = entry
            elif patterns[2].match(name) and best_beta < 0:
                best_beta = 0
                best_path = entry
    return best_path, best_beta


def _gso_profile_metrics(M: Any, n: int) -> Dict[str, float]:
    """Compute GSA slope, r0, and tail-60 log-volume from fpylll GSO.Mat."""
    lo = min(10, n // 4)
    hi = max(lo + 2, n - 10)
    xs = list(range(lo, hi))
    ys = [0.5 * math.log(max(M.get_r(i, i), 1e-30)) for i in xs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den if den > 0 else 0.0
    r0 = math.sqrt(max(M.get_r(0, 0), 0.0))
    tail_k = min(60, n)
    tail_logvol = sum(0.5 * math.log(max(M.get_r(i, i), 1e-30)) for i in range(n - tail_k, n))
    return {
        "r0": round(r0, 4),
        "gso_slope": round(slope, 6),
        "tail60_logvol": round(tail_logvol, 4),
    }


def _make_gso(A: Any) -> Any:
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


def _run_bkz_block(A: Any, beta: int, max_loops: int, strategy_file: Optional[str]) -> None:
    from fpylll import BKZ

    kwargs: Dict[str, Any] = {"max_loops": max_loops}
    if strategy_file and os.path.isfile(strategy_file):
        kwargs["strategies"] = strategy_file
    try:
        param = BKZ.EasyParam(beta, **kwargs)
    except Exception:
        param = BKZ.Param(
            block_size=beta,
            flags=BKZ.AUTO_ABORT | BKZ.MAX_LOOPS | BKZ.GH_BND,
            max_loops=max_loops,
        )
    BKZ.reduction(A, param)


def _scan_one_seed_worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Worker executed in its own process (single-threaded fplll/OMP)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    seed = int(cfg["seed"])
    dim = int(cfg["dim"])
    orig_basis_path = Path(cfg["orig_basis_path"])
    out_basis_dir = Path(cfg["out_basis_dir"])
    resume_dirs = [Path(p) for p in cfg.get("resume_dirs", [])]
    blocks: List[int] = [int(b) for b in cfg["blocks"]]
    max_loops = int(cfg["max_loops"])
    strategy_file = cfg.get("strategy_file")
    target_norm = str(cfg["target_norm"])
    target_norm_sq = cfg.get("target_norm_sq")
    ckpt_dir = Path(cfg["ckpt_dir"])

    t0 = time.time()

    from fpylll import FPLLL, IntegerMatrix, LLL

    FPLLL.set_threads(1)

    p, gh, p_ratio = fast_gh_info(orig_basis_path, dim)

    # Check if we can resume from an already-reduced basis
    init_path, done_beta = _find_existing_reduced_basis(seed, dim, resume_dirs)
    load_path = init_path if init_path is not None else orig_basis_path
    rows = verify_solution.parse_basis(load_path)
    n = len(rows)
    if n != dim:
        raise ValueError(f"Basis dim {n} != expected {dim} in {load_path}")

    A = IntegerMatrix(n, n)
    for i in range(n):
        for j in range(n):
            A[i, j] = rows[i][j]

    stages: List[Dict[str, Any]] = []
    if init_path is None:
        t_lll0 = time.time()
        LLL.reduction(A)
        t_lll = time.time() - t_lll0
        M = _make_gso(A)
        best_vec, best_sq = _shortest_row(A, n)
        prof = _gso_profile_metrics(M, n)
        stages.append(
            {
                "stage": "lll",
                "sec": round(t_lll, 2),
                "norm": round(math.sqrt(best_sq), 4),
                "norm_sq": best_sq,
                "gh_ratio": round(math.sqrt(best_sq) / gh, 5),
                **prof,
            }
        )
        done_beta = 0
        # Save LLL basis so even early preemption preserves progress
        lll_path = out_basis_dir / f"basis_dim{dim}_seed{seed}_lll.txt"
        write_darmstadt_basis(lll_path, [[int(A[i, j]) for j in range(n)] for i in range(n)])
    else:
        M = _make_gso(A)
        best_vec, best_sq = _shortest_row(A, n)
        prof = _gso_profile_metrics(M, n)
        stages.append(
            {
                "stage": f"resume_bkz{done_beta}" if done_beta > 0 else "resume_lll",
                "sec": 0.0,
                "norm": round(math.sqrt(best_sq), 4),
                "norm_sq": best_sq,
                "gh_ratio": round(math.sqrt(best_sq) / gh, 5),
                **prof,
            }
        )

    last_basis_path = init_path or (out_basis_dir / f"basis_dim{dim}_seed{seed}_lll.txt")

    for beta in blocks:
        if beta <= done_beta:
            continue
        tb0 = time.time()
        _run_bkz_block(A, beta, max_loops, strategy_file)
        tb = time.time() - tb0
        M = _make_gso(A)
        cand_vec, cand_sq = _shortest_row(A, n)
        if cand_sq < best_sq:
            best_sq = cand_sq
            best_vec = cand_vec
        prof = _gso_profile_metrics(M, n)
        stages.append(
            {
                "stage": f"bkz{beta}",
                "sec": round(tb, 2),
                "norm": round(math.sqrt(best_sq), 4),
                "norm_sq": best_sq,
                "gh_ratio": round(math.sqrt(best_sq) / gh, 5),
                **prof,
            }
        )
        done_beta = beta
        last_basis_path = out_basis_dir / f"basis_dim{dim}_seed{seed}_bkz{beta}.txt"
        write_darmstadt_basis(last_basis_path, [[int(A[i, j]) for j in range(n)] for i in range(n)])

    # Exact verification against ORIGINAL Darmstadt HNF basis
    ver = verify_solution.verify_solution(
        orig_basis_path,
        best_vec,
        target_norm=target_norm,
        target_norm_sq=target_norm_sq,
    )

    last_stage = stages[-1]
    result: Dict[str, Any] = {
        "seed": seed,
        "dimension": n,
        "gh": round(gh, 6),
        "p_ratio_min": round(p_ratio, 6),
        "best_norm": ver["norm_float"],
        "best_norm_exact": ver["norm_exact"],
        "best_norm_sq": ver["norm_sq"],
        "best_norm_rounded": ver["norm_rounded"],
        "gh_ratio": ver.get("gh_ratio", round(math.sqrt(best_sq) / gh, 6)),
        "r0": last_stage["r0"],
        "gso_slope": last_stage["gso_slope"],
        "tail60_logvol": last_stage["tail60_logvol"],
        "max_beta": done_beta,
        "verified": ver["valid_lattice_vector"],
        "verify_msg": ver["message"],
        "beats_target_norm": ver.get("beats_target_norm", False),
        "beats_target_norm_sq": ver.get("beats_target_norm_sq", False),
        "beats_hof_161_exact": ver.get("beats_hof_161_exact", False),
        "basis_file": str(last_basis_path),
        "orig_basis_file": str(orig_basis_path),
        "total_sec": round(time.time() - t0, 2),
        "stages": stages,
        "vector": best_vec,
        "utc": datetime.now(timezone.utc).isoformat(),
    }

    # Atomic per-seed checkpoint
    seed_ckpt = ckpt_dir / f"seed_{seed}_dim{dim}.json"
    atomic_write_json(seed_ckpt, result, mirror_drive=False)
    return result


def _shortest_row(A: Any, n: int) -> Tuple[List[int], int]:
    best_vec = [int(A[0, j]) for j in range(n)]
    best_sq = sum(x * x for x in best_vec)
    for r in range(1, n):
        v = [int(A[r, j]) for j in range(n)]
        sq = sum(x * x for x in v)
        if 0 < sq < best_sq:
            best_sq = sq
            best_vec = v
    return best_vec, best_sq


def save_scan_summary(
    summary_path: Path,
    best_path: Path,
    ckpt_dir: Path,
    results: Dict[int, Dict[str, Any]],
    meta: Dict[str, Any],
) -> None:
    valid = [r for r in results.values() if r.get("verified") and r.get("best_norm_sq")]
    ranked_norm = sorted(valid, key=lambda r: (r["best_norm_sq"], r["gh"]))
    # Composite promotion score: combine GH (intrinsic density advantage) + achieved norm
    ranked_promote = sorted(
        valid,
        key=lambda r: (
            0.65 * (r["gh"] / 3200.0) + 0.35 * (r["best_norm"] / 3500.0)
        ),
    )

    best_overall = None
    if ranked_norm:
        top = ranked_norm[0]
        best_overall = {
            "utc": top["utc"],
            "dimension": top["dimension"],
            "seed": top["seed"],
            "gh": top["gh"],
            "best_norm": top["best_norm"],
            "best_norm_exact": top["best_norm_exact"],
            "best_norm_sq": top["best_norm_sq"],
            "best_norm_rounded": top["best_norm_rounded"],
            "gh_ratio": top["gh_ratio"],
            "verified": top["verified"],
            "beats_target_norm": top["beats_target_norm"],
            "beats_hof_161_exact": top.get("beats_hof_161_exact", False),
            "basis_file": top["basis_file"],
            "orig_basis_file": top["orig_basis_file"],
            "vector": top["vector"],
        }
        atomic_write_json(best_path, best_overall, mirror_drive=True)

        # If record broken, write dedicated candidate file immediately!
        if top.get("beats_hof_161_exact") or (
            top["dimension"] != 161 and top.get("beats_target_norm")
        ):
            cand_path = (
                ckpt_dir / f"solution_candidate_dim{top['dimension']}_seed{top['seed']}.json"
            )
            atomic_write_json(cand_path, best_overall, mirror_drive=True)

    payload = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "meta": meta,
        "completed": len(valid),
        "best_overall": best_overall,
        "ranking_by_norm": [
            {
                "seed": r["seed"],
                "best_norm": round(r["best_norm"], 4),
                "best_norm_sq": r["best_norm_sq"],
                "gh": r["gh"],
                "gh_ratio": r["gh_ratio"],
                "max_beta": r["max_beta"],
                "gso_slope": r["gso_slope"],
                "total_sec": r["total_sec"],
                "basis_file": r["basis_file"],
            }
            for r in ranked_norm
        ],
        "ranking_for_deep_dive": [
            {
                "seed": r["seed"],
                "gh": r["gh"],
                "p_ratio_min": r["p_ratio_min"],
                "best_norm": round(r["best_norm"], 4),
                "gh_ratio": r["gh_ratio"],
                "max_beta": r["max_beta"],
                "basis_file": r["basis_file"],
            }
            for r in ranked_promote
        ],
        "seeds": {str(k): v for k, v in sorted(results.items())},
    }
    atomic_write_json(summary_path, payload, mirror_drive=True)


def main() -> int:
    repo_root = SCRIPT_DIR.parent
    ap = argparse.ArgumentParser(
        description="48-core parallel seed screening & progressive BKZ pipeline for Darmstadt SVP Challenge."
    )
    ap.add_argument("--dim", type=int, default=161)
    ap.add_argument("--seeds", default="0-19", help="Seed list/ranges, e.g. '0-19' or '0-99'")
    ap.add_argument("--data-dir", default=str(repo_root / "data"))
    ap.add_argument("--ckpt-dir", default=str(repo_root / "colab" / "checkpoints" / "seed_scan"))
    ap.add_argument(
        "--resume-basis-dir",
        action="append",
        default=[],
        help="Additional directory containing pre-reduced bases to resume from (repeatable)",
    )
    ap.add_argument("--blocks", default="20,30,40", help="Progressive BKZ block sizes, e.g. '20,30,40,50'")
    ap.add_argument("--max-loops", type=int, default=8, help="Max BKZ loops per block size")
    ap.add_argument("--workers", type=int, default=max(1, min(24, (os.cpu_count() or 8))))
    ap.add_argument("--strategy-file", default=None, help="Optional fplll BKZ-2.0 strategy JSON")
    ap.add_argument("--target-norm", default="3344")
    ap.add_argument(
        "--target-norm-sq",
        type=int,
        default=verify_solution.HOF_DIM161_ID45_NORM_SQ,
        help="Strict squared-norm target (default 11179576 for dim 161 HoF baseline id=45)",
    )
    ap.add_argument(
        "--top-gh",
        type=int,
        default=None,
        help="Phase-0 filter: only run BKZ on the K lowest-GH seeds (highest lattice point density)",
    )
    ap.add_argument(
        "--auto-fetch",
        action="store_true",
        help="Automatically fetch missing seeds from Darmstadt official generator.php",
    )
    ap.add_argument("--gh-only", action="store_true", help="Only run Phase-0 GH ranking and exit")
    ap.add_argument("--resume", action="store_true", help="Skip seeds already finished at >= max(blocks)")
    args = ap.parse_args()

    seeds = parse_seed_spec(args.seeds)
    blocks = [int(x) for x in args.blocks.split(",") if x.strip()]
    max_req_beta = max(blocks) if blocks else 0

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_basis_dir = ckpt_dir / f"bases_dim{args.dim}"
    summary_path = ckpt_dir / f"scan_summary_dim{args.dim}.json"
    best_path = ckpt_dir / f"best_dim{args.dim}.json"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_basis_dir.mkdir(parents=True, exist_ok=True)

    # Phase 0: Ensure bases exist & rank by GH (O(1) per seed)
    gh_table: List[Dict[str, Any]] = []
    for s in seeds:
        bpath = data_dir / generate_lattice.basis_filename(args.dim, s)
        if not bpath.is_file():
            if args.auto_fetch:
                info = generate_lattice.ensure_basis(args.dim, s, data_dir, backend="auto")
                bpath = Path(str(info["path"]))
            else:
                print(f"[seed_scan] WARNING: missing basis {bpath} (pass --auto-fetch to download)", flush=True)
                continue
        p, gh, p_ratio = fast_gh_info(bpath, args.dim)
        gh_table.append(
            {
                "seed": s,
                "gh": round(gh, 6),
                "p_ratio_min": round(p_ratio, 6),
                "orig_basis_path": str(bpath),
            }
        )

    gh_table.sort(key=lambda r: r["gh"])
    print(f"[seed_scan] Phase-0 GH ranking ({len(gh_table)} seeds available, dim={args.dim}):", flush=True)
    for row in gh_table[: min(15, len(gh_table))]:
        print(
            f"  seed={row['seed']:4d}  GH={row['gh']:9.4f}  p/2^{10*args.dim-1}={row['p_ratio_min']:.4f}",
            flush=True,
        )

    if args.gh_only:
        gh_out = ckpt_dir / f"gh_ranking_dim{args.dim}.json"
        atomic_write_json(gh_out, {"dim": args.dim, "ranked": gh_table}, mirror_drive=False)
        print(f"[seed_scan] GH ranking saved to {gh_out}", flush=True)
        return 0

    selected = gh_table[: args.top_gh] if args.top_gh else gh_table
    if not selected:
        print("[seed_scan] ERROR: no seeds available to scan.", file=sys.stderr)
        return 1

    # Load existing per-seed checkpoints for resume safety
    results: Dict[int, Dict[str, Any]] = {}
    if summary_path.is_file():
        try:
            old = json.loads(summary_path.read_text(encoding="utf-8"))
            for k, v in old.get("seeds", {}).items():
                if v.get("verified"):
                    results[int(k)] = v
        except Exception:
            pass

    resume_dirs = [out_basis_dir] + [Path(d) for d in args.resume_basis_dir]
    todo_rows = []
    for row in selected:
        s = int(row["seed"])
        if args.resume and s in results and int(results[s].get("max_beta", -1)) >= max_req_beta:
            continue
        todo_rows.append(row)

    meta = {
        "dim": args.dim,
        "seeds_selected": [r["seed"] for r in selected],
        "blocks": blocks,
        "max_loops": args.max_loops,
        "workers": args.workers,
        "target_norm": args.target_norm,
        "target_norm_sq": args.target_norm_sq if args.dim == 161 else None,
    }
    print(
        f"[seed_scan] Launching {len(todo_rows)} seeds (skipped={len(selected)-len(todo_rows)}) "
        f"| blocks={blocks} | max_loops={args.max_loops} | workers={args.workers}",
        flush=True,
    )

    if not todo_rows:
        save_scan_summary(summary_path, best_path, ckpt_dir, results, meta)
        print(f"[seed_scan] Nothing to do (all selected seeds already >= BKZ-{max_req_beta}).", flush=True)
        return 0

    t_all = time.time()
    max_workers = max(1, min(args.workers, len(todo_rows)))
    best_sq_seen = min(
        (int(r["best_norm_sq"]) for r in results.values() if r.get("verified") and r.get("best_norm_sq")),
        default=10**30,
    )

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = {}
        for row in todo_rows:
            cfg = {
                "seed": row["seed"],
                "dim": args.dim,
                "orig_basis_path": row["orig_basis_path"],
                "out_basis_dir": str(out_basis_dir),
                "resume_dirs": [str(d) for d in resume_dirs],
                "blocks": blocks,
                "max_loops": args.max_loops,
                "strategy_file": args.strategy_file,
                "target_norm": args.target_norm,
                "target_norm_sq": args.target_norm_sq if args.dim == 161 else None,
                "ckpt_dir": str(ckpt_dir),
            }
            futs[ex.submit(_scan_one_seed_worker, cfg)] = int(row["seed"])

        done_cnt = 0
        for fut in as_completed(futs):
            s = futs[fut]
            done_cnt += 1
            try:
                res = fut.result()
            except Exception as exc:
                res = {"seed": s, "verified": False, "error": repr(exc)}
            results[s] = res

            if res.get("verified"):
                tag = ""
                if res["best_norm_sq"] < best_sq_seen:
                    best_sq_seen = res["best_norm_sq"]
                    tag = " [NEW BEST]"
                if res.get("beats_hof_161_exact") or (
                    args.dim != 161 and res.get("beats_target_norm")
                ):
                    tag += " *** RECORD BROKEN ***"
                print(
                    f"[seed_scan] ({done_cnt}/{len(todo_rows)}) seed={s:4d} DONE in {res['total_sec']:6.1f}s | "
                    f"norm={res['best_norm']:.4f} (sq={res['best_norm_sq']}, GH={res['gh']:.2f}, "
                    f"ratio={res['gh_ratio']:.5f}) | slope={res['gso_slope']:.5f}{tag}",
                    flush=True,
                )
            else:
                print(
                    f"[seed_scan] ({done_cnt}/{len(todo_rows)}) seed={s:4d} ERROR: {res.get('error') or res.get('verify_msg')}",
                    flush=True,
                )
            save_scan_summary(summary_path, best_path, ckpt_dir, results, meta)

    print(
        f"[seed_scan] FINISHED {len(todo_rows)} seeds in {time.time() - t_all:.1f}s | "
        f"summary={summary_path} | best={best_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
