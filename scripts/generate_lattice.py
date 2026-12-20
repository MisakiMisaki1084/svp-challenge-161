#!/usr/bin/env python3
"""Reproducible Darmstadt SVP Challenge basis generator.

Matches the official Darmstadt SVP Challenge generator (`data/generator.zip`,
which requires NTL <= 9.3 due to the NTL 9.4 PRNG change) using:
  - `online` backend: official Darmstadt server `generator.php` (runs exact NTL <= 9.3),
  - `binary` backend: optional locally compiled `generate_random` binary linked against NTL <= 9.3,
  - `auto` backend (default): uses valid local cache if present, else `binary` if supplied, else `online`.

Every generated basis is validated for exact Darmstadt HNF structure and written via a unique
atomic temporary file with fsync.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import verify_solution

GENERATOR_URL = "https://www.latticechallenge.org/svp-challenge/generator.php"
USER_AGENT = "svp-challenge-161-generator/1.1"
MAX_BASIS_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap


def _parse_and_validate_hnf_text(text: str, dim: int) -> Tuple[int, float, List[List[int]]]:
    """Validate canonical Darmstadt HNF basis text and return (p=B[0][0], GH, rows)."""
    if dim <= 0:
        raise ValueError(f"Dimension must be positive, got {dim}")
    rows = verify_solution.parse_basis_text(text, source=f"dim={dim}")
    if len(rows) != dim:
        raise ValueError(f"Expected {dim} rows, parsed {len(rows)}")
    if not verify_solution.is_darmstadt_hnf(rows):
        raise ValueError("Matrix is not in canonical Darmstadt HNF (p > 0, 0 <= b_i < p, diag 1)")
    p = rows[0][0]
    expected_bits = 10 * dim
    if not (expected_bits - 4 <= p.bit_length() <= expected_bits + 2):
        raise ValueError(
            f"Unexpected bit length for p: {p.bit_length()} (expected ~{expected_bits})"
        )

    log_det = math.log(p)
    log_gh = (math.lgamma(dim / 2.0 + 1.0) + log_det) / dim - 0.5 * math.log(math.pi)
    gh = math.exp(log_gh)
    return p, gh, rows


def _encode_multipart(fields: Dict[str, str]) -> Tuple[bytes, str]:
    boundary = "----SVPChallengeGenBoundary7MA4YWxkTrZu0gW"
    parts: List[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Create a unique temp file in target.parent, fsync, and atomically replace target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def fetch_online_basis(dim: int, seed: int, timeout: float = 30.0, retries: int = 4) -> bytes:
    """Fetch exact official basis bytes from Darmstadt generator.php with bounded reads & retry policy."""
    if dim <= 0 or seed < 0:
        raise ValueError(f"Invalid dim={dim} or seed={seed}")
    body, content_type = _encode_multipart(
        {"dimension": str(dim), "seed": str(seed), "sent": "true"}
    )
    last_err: Optional[str] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                GENERATOR_URL,
                data=body,
                headers={"Content-Type": content_type, "User-Agent": USER_AGENT},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                if status != 200:
                    raise RuntimeError(f"HTTP status {status}")
                raw = resp.read(MAX_BASIS_BYTES + 1)
            if len(raw) > MAX_BASIS_BYTES:
                raise RuntimeError("Response exceeded maximum allowed basis size")
            text = raw.decode("utf-8", errors="replace")
            if "<html" in text.lower() or "[[" not in text:
                raise RuntimeError("Unexpected non-basis HTML/text response from online generator")
            _parse_and_validate_hnf_text(text, dim)
            return raw
        except urllib.error.HTTPError as exc:
            code = exc.code
            last_err = f"HTTPError {code}"
            if 400 <= code < 500 and code != 429:
                raise RuntimeError(f"Permanent HTTP {code} fetching dim={dim} seed={seed}") from None
            if attempt + 1 < retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else (1.0 * (2 ** attempt))
                time.sleep(min(wait_s, 30.0) + random.uniform(0.05, 0.35))
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < retries:
                time.sleep(1.0 * (2 ** attempt) + random.uniform(0.05, 0.35))
    raise RuntimeError(f"Failed to fetch dim={dim} seed={seed} from online generator ({last_err})")


def run_binary_generator(binary_path: Union[str, Path], dim: int, seed: int) -> bytes:
    """Run locally compiled Darmstadt generate_random (must be linked against NTL <= 9.3)."""
    if dim <= 0 or seed < 0:
        raise ValueError(f"Invalid dim={dim} or seed={seed}")
    bin_p = Path(binary_path)
    if not bin_p.is_file():
        raise FileNotFoundError(f"Generator binary not found: {bin_p.name}")
    proc = subprocess.run(
        [str(bin_p), "--dim", str(dim), "--seed", str(seed)],
        capture_output=True,
        check=True,
        timeout=60,
    )
    if len(proc.stdout) > MAX_BASIS_BYTES:
        raise RuntimeError("Generator output exceeded maximum allowed basis size")
    text = proc.stdout.decode("utf-8")
    _parse_and_validate_hnf_text(text, dim)
    return proc.stdout


def basis_filename(dim: int, seed: int) -> str:
    return f"svpchallengedim{dim}seed{seed}.txt"


def ensure_basis(
    dim: int,
    seed: int,
    out_dir: Union[str, Path],
    backend: str = "auto",
    binary_path: Optional[Union[str, Path]] = None,
    force: bool = False,
    timeout: float = 30.0,
) -> Dict[str, object]:
    """Ensure Darmstadt basis file exists, is valid, and return metadata dict."""
    if dim <= 0 or seed < 0:
        raise ValueError(f"Invalid dim={dim} or seed={seed}")
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / basis_filename(dim, seed)

    source = "cache"
    if out_path.is_file() and not force:
        # Single atomic read: parse & hash from exact same byte buffer
        raw = out_path.read_bytes()
        text = raw.decode("utf-8")
        p, gh, _ = _parse_and_validate_hnf_text(text, dim)
        sha = hashlib.sha256(raw).hexdigest()
    else:
        chosen = backend
        if chosen == "auto":
            chosen = "binary" if (binary_path and Path(binary_path).is_file()) else "online"
        if chosen == "binary":
            if not binary_path:
                raise ValueError("--binary-path is required when --backend binary")
            raw = run_binary_generator(binary_path, dim, seed)
            source = "binary"
        elif chosen == "online":
            raw = fetch_online_basis(dim, seed, timeout=timeout)
            source = "online"
        else:
            raise ValueError(f"Unknown backend: {backend}")

        text = raw.decode("utf-8")
        p, gh, _ = _parse_and_validate_hnf_text(text, dim)
        sha = hashlib.sha256(raw).hexdigest()
        _atomic_write_bytes(out_path, raw)

    return {
        "dim": dim,
        "seed": seed,
        "path": str(out_path),
        "source": source,
        "sha256": sha,
        "p_bits": p.bit_length(),
        "p_ratio_min": round(p / (2 ** (10 * dim - 1)), 6),
        "gh": round(gh, 6),
    }


def verify_official_instance(
    dim: int, seed: int, local_basis_path: Union[str, Path], timeout: float = 30.0
) -> Tuple[bool, str, List[List[int]]]:
    """Bind a local basis file to the live official Darmstadt (dim, seed) instance.

    Fetches official bytes from generator.php and checks exact parsed matrix & SHA-256 match.
    Returns (matches, message, official_basis_rows).
    """
    official_raw = fetch_online_basis(dim, seed, timeout=timeout)
    _, _, official_rows = _parse_and_validate_hnf_text(official_raw.decode("utf-8"), dim)

    local_raw = Path(local_basis_path).read_bytes()
    local_rows = verify_solution.parse_basis_text(local_raw.decode("utf-8"), source=Path(local_basis_path).name)

    if local_rows != official_rows:
        return False, f"local basis matrix does NOT match official Darmstadt dim={dim} seed={seed}", official_rows

    byte_eq = hashlib.sha256(local_raw).hexdigest() == hashlib.sha256(official_raw).hexdigest()
    msg = (
        f"exact official Darmstadt instance verified (dim={dim}, seed={seed}, byte_exact={byte_eq})"
    )
    return True, msg, official_rows


def verify_against_references(
    data_dir: Path, backend: str = "online", binary_path: Optional[str] = None
) -> bool:
    """Verify generator output byte-for-byte & matrix-exact against reference files."""
    refs = [
        (160, 0, data_dir / "svpchallengedim160seed0.txt"),
        (161, 0, data_dir / "svpchallengedim161seed0.txt"),
    ]
    print(f"=== generate_lattice.py verification (backend={backend}) ===")
    ok_all = True
    for dim, seed, ref_path in refs:
        if not ref_path.is_file():
            print(f"  [FAIL] Missing reference file: {ref_path.name}")
            ok_all = False
            continue
        ref_bytes = ref_path.read_bytes()
        if backend == "binary":
            gen_bytes = run_binary_generator(binary_path or "", dim, seed)
        else:
            gen_bytes = fetch_online_basis(dim, seed)

        byte_exact = gen_bytes == ref_bytes
        _, _, ref_rows = _parse_and_validate_hnf_text(ref_bytes.decode("utf-8"), dim)
        _, gen_gh, gen_rows = _parse_and_validate_hnf_text(gen_bytes.decode("utf-8"), dim)
        mat_exact = ref_rows == gen_rows
        ref_sha = hashlib.sha256(ref_bytes).hexdigest()[:16]
        gen_sha = hashlib.sha256(gen_bytes).hexdigest()[:16]
        status = "PASS" if (byte_exact and mat_exact) else "FAIL"
        print(
            f"  [{status}] dim={dim} seed={seed}: byte_exact={byte_exact} mat_exact={mat_exact} "
            f"sha={gen_sha} (ref={ref_sha}) GH={gen_gh:.4f}"
        )
        if not (byte_exact and mat_exact):
            ok_all = False
    print(f"=== verification result: {'ALL PASSED' if ok_all else 'FAILED'} ===")
    return ok_all


def parse_seed_list(args: argparse.Namespace) -> List[int]:
    seeds: List[int] = []
    if args.seed is not None:
        seeds.append(args.seed)
    if args.seeds:
        for part in args.seeds.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                seeds.extend(range(int(a), int(b) + 1))
            else:
                seeds.append(int(part))
    if args.seed_start is not None and args.seed_end is not None:
        seeds.extend(range(args.seed_start, args.seed_end + 1))
    seen = set()
    uniq = []
    for s in seeds:
        if s < 0:
            raise ValueError(f"Seed must be non-negative, got {s}")
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def main() -> int:
    repo_root = SCRIPT_DIR.parent
    ap = argparse.ArgumentParser(
        description="Generate/fetch exact Darmstadt SVP Challenge bases with HNF validation & GH ranking."
    )
    ap.add_argument("--dim", type=int, default=161, help="Lattice dimension (default: 161)")
    ap.add_argument("--seed", type=int, default=None, help="Single seed to generate")
    ap.add_argument("--seeds", type=str, default=None, help="Comma/range list, e.g. '0,1,2,10-19'")
    ap.add_argument("--seed-start", type=int, default=None, help="Start seed (inclusive)")
    ap.add_argument("--seed-end", type=int, default=None, help="End seed (inclusive)")
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(repo_root / "data"),
        help="Output directory for basis files (default: data/)",
    )
    ap.add_argument(
        "--backend",
        choices=["auto", "online", "binary"],
        default="auto",
        help="Generation backend (default: auto)",
    )
    ap.add_argument(
        "--binary-path",
        type=str,
        default=None,
        help="Path to locally compiled generate_random binary (requires NTL <= 9.3)",
    )
    ap.add_argument("--force", action="store_true", help="Regenerate even if cached file exists")
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel workers for batch fetching (capped politely at 6 for online)",
    )
    ap.add_argument("--rank-gh", action="store_true", help="Print seeds sorted by lowest Gaussian Heuristic")
    ap.add_argument("--json-out", type=str, default=None, help="Optional JSON manifest output path")
    ap.add_argument("--verify", action="store_true", help="Verify exact match against dim 160 & 161 seed 0")
    args = ap.parse_args()

    if args.dim <= 0:
        ap.error(f"--dim must be a positive integer, got {args.dim}")

    out_dir = Path(args.out_dir)

    if args.verify:
        b = "binary" if args.backend == "binary" else "online"
        ok = verify_against_references(out_dir, backend=b, binary_path=args.binary_path)
        return 0 if ok else 1

    try:
        seeds = parse_seed_list(args)
    except ValueError as exc:
        ap.error(str(exc))
    if not seeds:
        ap.error("Specify --seed, --seeds, --seed-start/--seed-end, or --verify")

    workers = max(1, min(args.workers, 6 if args.backend in ("auto", "online") else 32))
    results: List[Dict[str, object]] = []
    t0 = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        fut_map = {
            ex.submit(
                ensure_basis,
                args.dim,
                s,
                out_dir,
                args.backend,
                args.binary_path,
                args.force,
            ): s
            for s in seeds
        }
        for fut in concurrent.futures.as_completed(fut_map):
            results.append(fut.result())

    results.sort(key=lambda r: int(r["seed"]))  # type: ignore[arg-type]
    elapsed = time.time() - t0
    print(f"[generate_lattice] dim={args.dim} count={len(results)} elapsed={elapsed:.2f}s")

    if args.rank_gh:
        ranked = sorted(results, key=lambda r: float(r["gh"]))  # type: ignore[arg-type]
        print("Top seeds by lowest GH (higher lattice density inside fixed radius):")
        for r in ranked[: min(20, len(ranked))]:
            print(
                f"  seed={int(r['seed']):4d}  GH={float(r['gh']):9.4f}  "
                f"p/2^{10*args.dim-1}={float(r['p_ratio_min']):.4f}  src={r['source']}"
            )
    else:
        for r in results[:10]:
            print(
                f"  seed={int(r['seed']):4d}  GH={float(r['gh']):9.4f}  "
                f"src={r['source']}  sha={str(r['sha256'])[:12]}"
            )
        if len(results) > 10:
            print(f"  ... ({len(results) - 10} more)")

    if args.json_out:
        out_j = Path(args.json_out)
        _atomic_write_bytes(out_j, json.dumps(results, indent=2).encode("utf-8"))
        print(f"[generate_lattice] Manifest written to {out_j}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
