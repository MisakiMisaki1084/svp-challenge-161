#!/usr/bin/env python3
"""Colab runtime hardware, CUDA, toolchain, and Google Drive probe script."""
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def run_cmd(cmd):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        return (r.stdout or "").strip(), (r.stderr or "").strip(), r.returncode
    except Exception as e:
        return "", str(e), -1


def main():
    print(f"=== COLAB PROBE UTC: {datetime.now(timezone.utc).isoformat()} ===")
    print(f"Python: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"CPU count: {os.cpu_count()}")

    cmds = [
        ("nvidia-smi", "nvidia-smi"),
        ("nvidia-smi query", "nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free,driver_version --format=csv"),
        ("nvcc", "which nvcc && nvcc --version"),
        ("cuda dirs", "ls -d /usr/local/cuda* 2>/dev/null || true"),
        ("gcc/g++", "gcc --version | head -n 1; g++ --version | head -n 1; cmake --version | head -n 1"),
        ("cpu/mem", "lscpu | grep -E 'Model name|CPU\\(s\\)|Thread|Core|Socket|Flags' | head -n 10; free -h"),
        ("disk", "df -h / /content"),
        ("sys libs", "dpkg -l | grep -E 'libgmp|libmpfr|libqd|libfplll|libopenblas|liblapack|cython' || true"),
        ("gdrive check", "ls -la /content /content/drive /content/drive/MyDrive 2>&1 || true"),
    ]
    for label, cmd in cmds:
        out, err, rc = run_cmd(cmd)
        print(f"\n--- {label} (rc={rc}) ---")
        if out:
            print(out)
        if err:
            print(f"[stderr] {err}")

    print("\n--- Python packages ---")
    for pkg in ["torch", "cupy", "numpy", "scipy", "Cython", "cysignals", "fpylll", "g6k", "google.colab"]:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            extra = ""
            if pkg == "torch":
                avail = mod.cuda.is_available()
                extra = f" cuda_avail={avail} torch_cuda={mod.version.cuda}"
                if avail:
                    extra += f" dev={mod.cuda.get_device_name(0)} cap={mod.cuda.get_device_capability(0)}"
            print(f"  {pkg}: {ver}{extra}")
        except Exception as e:
            print(f"  {pkg}: MISSING ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
