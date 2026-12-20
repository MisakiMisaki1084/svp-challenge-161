#!/usr/bin/env python3
"""run_sieve.py — CLI for the CUDA fallback lattice sieve (Plan B / hybrid).

Example (Colab G4, dim-100 smoke):
    python3 run_sieve.py --lattice data/svpchallengedim100seed0.txt \
        --sieve-dim 100 --lift-from 0 --target-norm 3000 --time-limit 120

Example (dim-161):
    python3 run_sieve.py --lattice data/svpchallengedim161seed0.txt \
        --sieve-dim 144 --lift-from 17 --bucketer bdgl --dtype bf16 \
        --target-norm 3344 --time-limit 28800 --checkpoint-dir /content/svp_work/ckpt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

try:
    from . import cuda_ext
    from . import pump_runner as pr
except ImportError:  # pragma: no cover - run as plain script
    import cuda_ext
    import pump_runner as pr


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="CUDA fallback lattice sieve")
    ap.add_argument("--lattice", required=True, help="Path to Darmstadt SVP Challenge lattice file")
    ap.add_argument("--target-norm", type=float, default=None, help="Early-stop target Euclidean norm")
    ap.add_argument("--sieve-dim", type=int, default=None, help="Active sieve dimension (default: full dim)")
    ap.add_argument("--lift-from", type=int, default=None, help="Head length l; sieve [l, r)")
    ap.add_argument("--bucketer", choices=["full", "bgj1", "bdgl"], default="full")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu", "numpy"], default="auto")
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp32")
    ap.add_argument("--num-rounds", type=int, default=8)
    ap.add_argument("--num-samples", type=int, default=300)
    ap.add_argument("--num-contexts", type=int, default=1, help="Number of [l, r) contexts to run")
    ap.add_argument("--N", type=int, default=None, help="DB size (auto if unset)")
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--time-limit", type=float, default=None, help="Wall-clock budget (seconds)")
    ap.add_argument("--no-cuda-ext", action="store_true", help="Disable fused CUDA extension")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.no_cuda_ext:
        cuda_ext.disable()

    if args.verbose:
        print(f"[run_sieve] lattice={args.lattice} device={args.device} dtype={args.dtype} "
              f"bucketer={args.bucketer}", file=sys.stderr)

    device = "numpy" if args.device in ("cpu", "numpy") else "auto"
    runner = pr.PumpRunner(
        args.lattice,
        seed=args.seed,
        device=device,
        dtype=args.dtype,
        target_norm=args.target_norm,
        checkpoint_dir=args.checkpoint_dir,
    )
    t0 = time.time()
    runner.setup()
    n = runner.n

    sieve_dim = args.sieve_dim if args.sieve_dim is not None else n
    if args.lift_from is not None:
        l = max(0, args.lift_from)
    else:
        l = max(0, n - sieve_dim)
    r = min(n, l + sieve_dim)
    if r - l <= 0:
        r = n
        l = max(0, n - sieve_dim)

    if args.verbose:
        gh = pr.fb.gaussian_heuristic_gso(runner.gso)
        print(f"[run_sieve] dim={n} context=[{l}, {r}) gh={gh:.2f}", file=sys.stderr)

    # Progressive loop with a soft time budget.
    for context in range(1, args.num_contexts + 1):
        if args.time_limit is not None and (time.time() - t0) >= args.time_limit:
            break
        res = runner.run_context(
            l,
            r,
            N=args.N,
            num_rounds=args.num_rounds,
            num_samples=args.num_samples,
            bucketer=args.bucketer,
            lift_top=64,
            M=32,
            B=None,
            b=8,
            m=2,
        )
        if args.verbose and res["best_vec"] is not None:
            print(f"[run_sieve] ctx={context} best_norm_sq={res['best_norm_sq']} "
                  f"norm={res['best_norm_sq'] ** 0.5:.4f}", file=sys.stderr)
        if res["early_stop"]:
            break
        if args.checkpoint_dir:
            runner.save_checkpoint(f"ctx{context}")

    # Final report + solution.
    runner.save_checkpoint("final") if args.checkpoint_dir else None
    record = pr.format_solution_record(runner, algorithm=f"cuda-fallback-sieve-{args.bucketer}")
    if args.verbose:
        print(f"[run_sieve] done elapsed={time.time() - t0:.2f}s", file=sys.stderr)

    if args.checkpoint_dir:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        out_path = os.path.join(args.checkpoint_dir, "solution.json")
        with open(out_path, "w") as f:
            json.dump(record, f, indent=2)
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
