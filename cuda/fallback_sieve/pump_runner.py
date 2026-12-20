#!/usr/bin/env python3
"""pump_runner.py — progressive context / pump-like runner for the fallback sieve.

Orchestrates the full Plan-B pipeline:

    load basis -> reduce (LLL, exact transform tracked) -> GSO ->
    sieve a projected sublattice ``[l, r)`` -> Babai-lift to ``[0, r)`` ->
    exact-evaluate -> (optional basis insertion) -> checkpoint save/load.

Checkpoints are split across two files for Colab anti-eviction:
* ``<name>.json``  — metadata + big-int data (basis, transform, best vector) that
  would overflow fixed-width integer arrays;
* ``<name>.npz``   — float/int arrays (GSO, sieve DB snapshot) for exact resume.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from . import fpylll_bridge as fb
    from . import lift_engine as le
    from . import sieve_core as sc
except ImportError:  # pragma: no cover - run as plain script
    import fpylll_bridge as fb
    import lift_engine as le
    import sieve_core as sc


def _identity(n: int) -> List[List[int]]:
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


class PumpRunner:
    def __init__(
        self,
        B,
        seed: int = 0,
        device: str = "auto",
        dtype: str = "fp32",
        target_norm: Optional[float] = None,
        checkpoint_dir: Optional[str] = None,
        prefer_fpylll: bool = True,
    ):
        self.B_orig = fb.coerce_matrix(B)
        self.n = len(self.B_orig)
        self.seed = seed
        self.device = device
        self.dtype = dtype
        self.target_norm_sq = None if target_norm is None else target_norm * target_norm
        self.checkpoint_dir = checkpoint_dir
        self.prefer_fpylll = prefer_fpylll

        self.B_red = None
        self.U = None
        self.gso = None
        self.lifter = None
        self.best_norm_sq = None
        self.best_vec = None
        self.best_coeffs = None       # in the current reduced basis
        self.best_coeffs_orig = None  # in the original basis
        self.elapsed_s = 0.0
        self.history: List[dict] = []
        self._last_sieve = None

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def setup(self, reduced_B: Optional[Sequence[Sequence[int]]] = None,
              transform_U: Optional[Sequence[Sequence[int]]] = None) -> "PumpRunner":
        """Reduce the basis (LLL) and build GSO + lifter.  Returns self."""
        if reduced_B is None:
            self.B_red, self.U = fb.lll_reduce_with_transform(self.B_orig)
        else:
            self.B_red = [list(map(int, r)) for r in reduced_B]
            self.U = [list(map(int, r)) for r in transform_U] if transform_U is not None else _identity(self.n)
        self.gso = fb.compute_gso(self.B_red, prefer_fpylll=self.prefer_fpylll)
        self.lifter = le.BabaiLifter(self.gso, device=self.device)
        # Initial best = first reduced basis vector.
        v0 = list(self.B_red[0])
        e0 = [1] + [0] * (self.n - 1)
        self._consider(fb.exact_norm_sq(v0), v0, e0)
        return self

    def _map_to_orig(self, c_red: Sequence[int]) -> List[int]:
        return fb.exact_multiply(self.U, c_red)

    def _consider(self, nsq: int, vec: Sequence[int], c_red: Sequence[int]) -> bool:
        if nsq == 0:
            return False
        if self.best_norm_sq is None or nsq < self.best_norm_sq:
            self.best_norm_sq = nsq
            self.best_vec = [int(x) for x in vec]
            self.best_coeffs = [int(x) for x in c_red]
            self.best_coeffs_orig = self._map_to_orig(c_red)
            return True
        return False

    # ------------------------------------------------------------------ #
    # Sieve + lift one context
    # ------------------------------------------------------------------ #
    def run_context(
        self,
        l: int,
        r: int,
        N: Optional[int] = None,
        num_rounds: int = 8,
        num_samples: int = 300,
        bucketer: str = "full",
        max_inner: int = 8,
        lift_top: int = 16,
        **bucket_kw,
    ) -> dict:
        """Sieve the projected sublattice ``[l, r)``, lift, exact-evaluate.

        Each round samples ``num_samples`` short vectors (Klein), Gauss-reduces
        them against the DB and inserts them; a greedy DB polish is applied each
        round (full or bucketed).  Returns a dict with the ``SieveCore``, the lift
        result and the current global best, plus ``early_stop``.
        """
        t0 = time.time()
        d = r - l
        T_sub = self.gso["T"][l:r, l:r]
        sieve = sc.SieveCore(T_sub, N=N, device=self.device, dtype=self.dtype, seed=self.seed)
        for _ in range(num_rounds):
            sieve.run_round(num_samples=num_samples)
            if bucketer == "full":
                sieve.reduce_round(max_inner=max_inner)
            else:
                sieve.bucketed_reduce(bucketer=bucketer, **bucket_kw)
        # Lift the top candidates.
        top = np.argsort(sieve.norms[: sieve.count].astype(np.float64))[: max(1, lift_top)]
        X_sub = sieve.X[top]
        lift_res = self.lifter.evaluate(X_sub, l, r, top_k=lift_top, target_norm_sq=self.target_norm_sq)
        # Pull the exact best out of the lift result and register it.
        for nsq, vec, c_red in lift_res.get("results", []):
            self._consider(nsq, vec, c_red)
        self.elapsed_s += time.time() - t0
        self._last_sieve = sieve
        self.history.append({
            "l": l, "r": r, "rounds": num_rounds, "bucketer": bucketer,
            "best_norm_sq": self.best_norm_sq,
            "best_norm": None if self.best_norm_sq is None else math.sqrt(self.best_norm_sq),
        })
        return {
            "sieve": sieve,
            "lift_result": lift_res,
            "best_norm_sq": self.best_norm_sq,
            "best_vec": self.best_vec,
            "early_stop": self.best_norm_sq is not None
            and self.target_norm_sq is not None
            and self.best_norm_sq < self.target_norm_sq,
        }

    # ------------------------------------------------------------------ #
    # Progressive loop + early stop
    # ------------------------------------------------------------------ #
    def run(
        self,
        l: int,
        r: int,
        num_rounds: int = 20,
        bucketer: str = "full",
        num_contexts: int = 1,
        extend_left_step: int = 1,
        **kwargs,
    ) -> dict:
        """Run ``num_contexts`` contexts starting at ``[l, r)``, extending left."""
        final = None
        for c in range(num_contexts):
            cl = max(0, l - c * extend_left_step)
            cr = r
            if cr - cl <= 0:
                break
            final = self.run_context(cl, cr, num_rounds=num_rounds, bucketer=bucketer, **kwargs)
            if final["early_stop"]:
                break
        return final or {}

    # ------------------------------------------------------------------ #
    # Optional basis insertion (append short vector + LLL + drop zero rows)
    # ------------------------------------------------------------------ #
    def insert_vector(self, vec: Sequence[int], max_rows: Optional[int] = None) -> None:
        """Insert a short lattice vector into the reduced basis.

        The vector is appended to the basis, the ``(n+1) x n`` system is
        LLL-reduced, and zero rows are dropped, yielding a new full-rank basis of
        the same lattice with the short vector pushed toward the front.  Exact:
        only integer row operations are used.
        """
        n = self.n
        ext = [list(map(int, r)) for r in self.B_red] + [[int(x) for x in vec]]
        red = fb.lll_reduce_numpy(ext)
        red = [r for r in red if any(x != 0 for x in r)]
        red = red[:n] if max_rows is None else red[:max_rows]
        while len(red) < n:
            red.append([0] * n)  # defensive (should not happen)
        self.B_red = red
        self.U = _identity(n)  # transform chain reset; membership stays exact via B_red
        self.gso = fb.compute_gso(self.B_red, prefer_fpylll=self.prefer_fpylll)
        self.lifter = le.BabaiLifter(self.gso, device=self.device)

    # ------------------------------------------------------------------ #
    # Checkpoint save / load
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, name: str = "checkpoint") -> str:
        """Save ``<dir>/<name>.json`` + ``<dir>/<name>.npz``.  Returns the base path."""
        base = name
        if self.checkpoint_dir:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            base = os.path.join(self.checkpoint_dir, os.path.basename(name))

        meta = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "dimension": self.n,
            "seed": self.seed,
            "device": self.device,
            "dtype": self.dtype,
            "target_norm_sq": self.target_norm_sq,
            "best_norm_sq": self.best_norm_sq,
            "best_norm": None if self.best_norm_sq is None else math.sqrt(self.best_norm_sq),
            "elapsed_s": self.elapsed_s,
            "B_orig": self.B_orig,
            "B_red": self.B_red,
            "U": self.U,
            "best_vec": self.best_vec,
            "best_coeffs": self.best_coeffs,
            "best_coeffs_orig": self.best_coeffs_orig,
            "history": self.history,
        }
        tmp = base + ".json.tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp, base + ".json")

        arrays = {}
        if self.gso is not None:
            arrays["mu"] = self.gso["mu"]
            arrays["rr"] = self.gso["rr"]
            arrays["T"] = self.gso["T"]
        if self._last_sieve is not None:
            snap = self._last_sieve.snapshot()
            arrays["sieve_X"] = snap["X"]
            arrays["sieve_Y"] = snap["Y"]
            arrays["sieve_norms"] = snap["norms"]
            arrays["sieve_uid"] = snap["uid"]
        np.savez(base + ".npz", **arrays)
        return base

    def load_checkpoint(self, name: str = "checkpoint") -> "PumpRunner":
        """Restore from ``<name>.json`` + ``<name>.npz``.  Returns self."""
        base = name
        if self.checkpoint_dir and not os.path.exists(base + ".json"):
            base = os.path.join(self.checkpoint_dir, os.path.basename(name))
        with open(base + ".json", "r") as f:
            meta = json.load(f)
        self.n = int(meta["dimension"])
        self.seed = int(meta["seed"])
        self.B_orig = [list(map(int, r)) for r in meta["B_orig"]]
        self.B_red = [list(map(int, r)) for r in meta["B_red"]]
        self.U = [list(map(int, r)) for r in meta["U"]]
        self.best_norm_sq = meta["best_norm_sq"]
        self.best_vec = meta["best_vec"]
        self.best_coeffs = meta["best_coeffs"]
        self.best_coeffs_orig = meta["best_coeffs_orig"]
        self.elapsed_s = float(meta.get("elapsed_s", 0.0))
        self.history = meta.get("history", [])
        self.target_norm_sq = meta.get("target_norm_sq")
        self.gso = fb.compute_gso(self.B_red, prefer_fpylll=self.prefer_fpylll)
        self.lifter = le.BabaiLifter(self.gso, device=self.device)
        return self


def format_solution_record(runner: PumpRunner, algorithm: str = "cuda-fallback-sieve") -> dict:
    """Build the standard JSON solution record from a runner's best state."""
    return fb.format_solution(
        dimension=runner.n,
        seed=runner.seed,
        vector=runner.best_vec,
        norm_sq=runner.best_norm_sq,
        algorithm=algorithm,
        device="cuda" if runner.device == "cuda" else "cpu",
        elapsed_s=runner.elapsed_s,
    )
