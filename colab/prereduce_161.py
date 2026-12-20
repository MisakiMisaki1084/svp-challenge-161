#!/usr/bin/env python3
"""Parallel CPU pre-reduction (LLL + progressive BKZ) for Darmstadt dim-161 seeds on Colab G4.

Runs across multiple parallel processes (default 20 jobs on 48-core EPYC, leaving 28 cores
free for concurrent CUDA/C++ builds), verifies exact HNF lattice membership of every best
vector, writes reduced bases in standard Darmstadt [[...]] format, and atomically updates
a summary JSON checkpoint after every completed seed.
"""
import argparse
import json
import math
import os
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone


def parse_darmstadt_basis(path: str):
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


def write_darmstadt_basis(path: str, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("[")
        for idx, r in enumerate(rows):
            line = "[" + " ".join(str(x) for x in r) + "]"
            if idx < len(rows) - 1:
                f.write(line + "\n")
            else:
                f.write(line)
        f.write("]\n")
    os.replace(tmp, path)


def gaussian_heuristic(log_det: float, n: int) -> float:
    log_gh = (math.lgamma(n / 2.0 + 1.0) + log_det) / n - 0.5 * math.log(math.pi)
    return math.exp(log_gh)


def verify_hnf_membership(orig_rows, vec):
    if not any(x != 0 for x in vec):
        return False, "zero vector"
    if not all(isinstance(x, int) for x in vec):
        return False, "non-integer"
    n = len(orig_rows)
    q = orig_rows[0][0]
    if q == 0 or any(orig_rows[0][j] != 0 for j in range(1, n)):
        return False, "row 0 not HNF"
    rem = vec[0] - sum(vec[i] * orig_rows[i][0] for i in range(1, n))
    if rem % q != 0:
        return False, f"HNF congruence failed: rem={rem} mod {q}"
    c0 = rem // q
    coeffs = [c0] + list(vec[1:])
    recon = [0] * n
    for i in range(n):
        ci = coeffs[i]
        if ci:
            row = orig_rows[i]
            for j in range(n):
                recon[j] += ci * row[j]
    if recon != list(vec):
        return False, "exact reconstruction mismatch"
    return True, "exact HNF verified"


def gso_slope(M, n: int, start: int = 10, end_trim: int = 10):
    """Linear regression slope of log(||b_i*||) over middle indices (more negative = less reduced)."""
    lo = min(start, n // 4)
    hi = max(lo + 2, n - end_trim)
    xs = list(range(lo, hi))
    ys = [0.5 * math.log(max(M.get_r(i, i), 1e-30)) for i in xs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def run_one_seed(seed: int, data_dir: str, out_dir: str, blocks: list[int], max_loops: int):
    t0 = time.time()
    basis_path = os.path.join(data_dir, f"svpchallengedim161seed{seed}.txt")
    if not os.path.exists(basis_path):
        return {"seed": seed, "error": f"missing {basis_path}"}

    rows = parse_darmstadt_basis(basis_path)
    n = len(rows)

    from fpylll import IntegerMatrix, LLL, BKZ, GSO, FPLLL
    FPLLL.set_threads(1)

    A = IntegerMatrix(n, n)
    for i in range(n):
        for j in range(n):
            A[i, j] = rows[i][j]

    t_lll0 = time.time()
    LLL.reduction(A)
    t_lll = time.time() - t_lll0

    M = GSO.Mat(A, float_type="ld")
    M.update_gso()
    log_det = 0.5 * sum(math.log(M.get_r(i, i)) for i in range(n))
    gh = gaussian_heuristic(log_det, n)

    best_vec = [int(A[0, j]) for j in range(n)]
    best_sq = sum(x * x for x in best_vec)

    stages = [{
        "stage": "lll",
        "sec": round(t_lll, 2),
        "norm": round(math.sqrt(best_sq), 4),
        "gh_ratio": round(math.sqrt(best_sq) / gh, 5),
        "slope": round(gso_slope(M, n), 6),
    }]

    for b in blocks:
        tb0 = time.time()
        try:
            param = BKZ.EasyParam(b, max_loops=max_loops)
        except Exception:
            param = BKZ.Param(
                block_size=b,
                strategies=BKZ.DEFAULT_STRATEGY,
                flags=BKZ.AUTO_ABORT | BKZ.MAX_LOOPS | BKZ.GH_BND,
                max_loops=max_loops,
            )
        BKZ.reduction(A, param)
        tb = time.time() - tb0
        M = GSO.Mat(A, float_type="ld")
        M.update_gso()
        # Check top 10 rows for shortest vector
        for r_idx in range(min(10, n)):
            cand = [int(A[r_idx, j]) for j in range(n)]
            csq = sum(x * x for x in cand)
            if 0 < csq < best_sq:
                best_sq = csq
                best_vec = cand
        stages.append({
            "stage": f"bkz{b}",
            "sec": round(tb, 2),
            "norm": round(math.sqrt(best_sq), 4),
            "gh_ratio": round(math.sqrt(best_sq) / gh, 5),
            "slope": round(gso_slope(M, n), 6),
        })

    ok, vmsg = verify_hnf_membership(rows, best_vec)
    final_tag = f"bkz{blocks[-1]}" if blocks else "lll"
    out_basis = os.path.join(out_dir, f"basis_161_seed{seed}_{final_tag}.txt")
    red_rows = [[int(A[i, j]) for j in range(n)] for i in range(n)]
    write_darmstadt_basis(out_basis, red_rows)

    # Also compute tail-70 GH ratio / log-r tail profile for seed ranking
    r_head0 = math.sqrt(M.get_r(0, 0))
    r_tail = [0.5 * math.log(max(M.get_r(i, i), 1e-30)) for i in range(n - 60, n)]
    tail60_logvol = sum(r_tail)

    return {
        "seed": seed,
        "dimension": n,
        "gh": round(gh, 4),
        "best_norm": round(math.sqrt(best_sq), 6),
        "best_norm_sq": best_sq,
        "gh_ratio": round(math.sqrt(best_sq) / gh, 6),
        "r0": round(r_head0, 4),
        "gso_slope": stages[-1]["slope"],
        "tail60_logvol": round(tail60_logvol, 4),
        "verified": ok,
        "verify_msg": vmsg,
        "basis_file": os.path.basename(out_basis),
        "total_sec": round(time.time() - t0, 2),
        "stages": stages,
        "vector": best_vec,
        "utc": datetime.now(timezone.utc).isoformat(),
    }


def parse_seeds(spec: str):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def save_summary(path: str, results: dict, meta: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ranked = sorted(
        [r for r in results.values() if "best_norm" in r],
        key=lambda x: x["best_norm_sq"],
    )
    payload = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "meta": meta,
        "completed": len(ranked),
        "best_overall": {
            "seed": ranked[0]["seed"],
            "best_norm": ranked[0]["best_norm"],
            "best_norm_sq": ranked[0]["best_norm_sq"],
            "gh_ratio": ranked[0]["gh_ratio"],
            "verified": ranked[0]["verified"],
            "vector": ranked[0]["vector"],
        } if ranked else None,
        "ranking": [
            {
                "seed": r["seed"],
                "best_norm": r["best_norm"],
                "gh_ratio": r["gh_ratio"],
                "gso_slope": r["gso_slope"],
                "total_sec": r["total_sec"],
                "verified": r["verified"],
                "basis_file": r["basis_file"],
            }
            for r in ranked
        ],
        "seeds": {str(k): v for k, v in sorted(results.items())},
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)
    drive_dir = "/content/drive/MyDrive/svp_challenge_161/checkpoints"
    if os.path.isdir("/content/drive/MyDrive"):
        os.makedirs(drive_dir, exist_ok=True)
        shutil.copy2(path, os.path.join(drive_dir, os.path.basename(path)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--data-dir", default="/content/svp_work/data")
    ap.add_argument("--out-dir", default="/content/svp_work/checkpoints/bases_161")
    ap.add_argument("--summary", default="/content/svp_work/checkpoints/prereduce_161_summary.json")
    ap.add_argument("--blocks", default="20,30,40")
    ap.add_argument("--max-loops", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=20)
    args = ap.parse_args()

    seeds = parse_seeds(args.seeds)
    blocks = [int(x) for x in args.blocks.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    results = {}
    if os.path.exists(args.summary):
        try:
            old = json.load(open(args.summary))
            for k, v in old.get("seeds", {}).items():
                if v.get("verified") and os.path.exists(os.path.join(args.out_dir, v.get("basis_file", ""))):
                    results[int(k)] = v
        except Exception:
            pass

    todo = [s for s in seeds if s not in results]
    meta = {
        "seeds": seeds,
        "blocks": blocks,
        "max_loops": args.max_loops,
        "jobs": args.jobs,
    }
    print(f"[prereduce] Starting seeds={todo} (cached={len(results)}) blocks={blocks} jobs={args.jobs}", flush=True)
    t_all = time.time()

    with ProcessPoolExecutor(min(args.jobs, max(1, len(todo)))) as ex:
        futs = {
            ex.submit(run_one_seed, s, args.data_dir, args.out_dir, blocks, args.max_loops): s
            for s in todo
        }
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"seed": s, "error": repr(e)}
            results[s] = res
            if "best_norm" in res:
                print(
                    f"[prereduce] seed={s:2d} DONE in {res['total_sec']:6.1f}s | "
                    f"norm={res['best_norm']:.2f} (GH={res['gh_ratio']:.4f}) | "
                    f"slope={res['gso_slope']:.5f} | ok={res['verified']}",
                    flush=True,
                )
            else:
                print(f"[prereduce] seed={s:2d} ERROR: {res.get('error')}", flush=True)
            save_summary(args.summary, results, meta)

    print(f"[prereduce] ALL DONE in {time.time() - t_all:.1f}s | summary={args.summary}", flush=True)


if __name__ == "__main__":
    main()
