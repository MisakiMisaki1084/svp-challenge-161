#!/usr/bin/env python3
"""cuda_ext.py — lazy JIT loader for the fused pair-filter CUDA kernel.

Compiles ``kernels/pair_filter.cu`` once via ``torch.utils.cpp_extension.load``
(or CuPy ``RawModule`` / ``RawKernel``) and caches the module.  Every code path
*automatically and silently* falls back to a pure PyTorch implementation when:

* ``torch`` / ``cupy`` is missing,
* CUDA is unavailable,
* the driver/runtime is too old for the arch flags,
* compilation fails for any reason, or
* ``CUDA_EXT_ENABLED=0`` / ``--no-cuda-ext`` is set.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CU_FILE = os.path.join(_HERE, "kernels", "pair_filter.cu")

_state = {
    "compiled": None,      # None = not tried, False = failed, True = ok
    "module": None,
    "disabled": os.environ.get("CUDA_EXT_ENABLED", "1").lower() in ("0", "false", "no"),
}


def _torch():
    try:
        import torch

        return torch
    except Exception:
        return None


def _cupy():
    try:
        import cupy

        return cupy
    except Exception:
        return None


def _arch_flags(torch) -> list:
    """Return nvcc arch flags for the current device (sm_75 .. sm_120)."""
    try:
        major, minor = torch.cuda.get_device_capability(0)
        return [f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"]
    except Exception:
        return []


def _try_compile():
    """Attempt to compile the fused kernel; returns the callable or None."""
    if _state["disabled"]:
        _state["compiled"] = False
        return None

    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        _state["compiled"] = False
        return None

    flags = _arch_flags(torch)
    try:
        from torch.utils.cpp_extension import load

        module = load(
            name="pair_filter_ext",
            sources=[_CU_FILE],
            extra_cuda_cflags=flags + ["-O3", "--std=c++17"],
            verbose=False,
        )
        _state["module"] = module
        _state["compiled"] = True
        return module.pair_filter
    except Exception:
        _state["compiled"] = False
        _state["module"] = None
        return None


def is_available() -> bool:
    """True iff the fused CUDA kernel has compiled and is usable."""
    if _state["compiled"] is not None:
        return _state["compiled"]
    _try_compile()
    return bool(_state["compiled"])


def disable() -> None:
    _state["disabled"] = True
    _state["compiled"] = False
    _state["module"] = None


def enable() -> None:
    _state["disabled"] = False
    _state["compiled"] = None
    _state["module"] = None


def pair_filter_torch(G, norms, eps: float = 1e-6, max_out: Optional[int] = None):
    """Pure-PyTorch fallback: compact reducing pairs, tiled to bound memory.

    Returns ``(a, b, sign)`` as CPU int64/ int8 arrays of length <= ``max_out``.
    """
    torch = _torch()
    if torch is None:
        raise RuntimeError("torch unavailable")
    n = G.shape[0]
    if max_out is None:
        max_out = max(1, n * n)
    Gf = G.contiguous()
    nr = norms.contiguous()
    minv = torch.min(nr[:, None], nr[None, :]) - eps
    tile = 1024
    a_l, b_l, s_l = [], [], []
    for r0 in range(0, n, tile):
        r1 = min(r0 + tile, n)
        plus = nr[r0:r1, None] + nr[None, :] + 2.0 * Gf[r0:r1]
        minus = nr[r0:r1, None] + nr[None, :] - 2.0 * Gf[r0:r1]
        mp = plus < minv[r0:r1]
        mm = minus < minv[r0:r1]
        # zero the diagonal within this tile band
        diag = torch.arange(r0, r1, device=nr.device)
        mp[diag - r0, diag] = False
        mm[diag - r0, diag] = False
        pi, pj = torch.nonzero(mp, as_tuple=True)
        mi, mj = torch.nonzero(mm, as_tuple=True)
        if pi.numel():
            a_l.append(pi + r0)
            b_l.append(pj)
            s_l.append(torch.ones_like(pi))
        if mi.numel():
            a_l.append(mi + r0)
            b_l.append(mj)
            s_l.append(-torch.ones_like(mi))
    if not a_l:
        return (
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
            np.zeros(0, np.int8),
        )
    a = torch.cat(a_l).cpu().numpy().astype(np.int64)
    b = torch.cat(b_l).cpu().numpy().astype(np.int64)
    s = torch.cat(s_l).cpu().numpy().astype(np.int8)
    if a.shape[0] > max_out:
        order = np.arange(a.shape[0])[:max_out]
        a, b, s = a[order], b[order], s[order]
    return a, b, s


def extract_reducing_pairs(G, norms, eps: float = 1e-6, max_out: Optional[int] = None):
    """Top-level API: fused kernel if available, else pure-torch fallback.

    ``G`` / ``norms`` may be torch CUDA tensors or NumPy arrays.  Returns
    ``(a, b, sign)`` NumPy arrays of reducing pairs (global indices).
    """
    torch = _torch()
    if torch is None:
        raise RuntimeError("torch unavailable")

    if not torch.is_tensor(G):
        G = torch.as_tensor(G, dtype=torch.float32, device="cuda")
        norms = torch.as_tensor(norms, dtype=torch.float32, device="cuda")
    G = G.to(torch.float32)
    norms = norms.to(torch.float32)
    n = G.shape[0]

    fn = _try_compile() if _state["compiled"] is None else (_state["module"].pair_filter if _state["compiled"] else None)
    if fn is not None:
        try:
            cap = max_out if max_out is not None else max(1, n * n)
            counter = torch.zeros(1, dtype=torch.int32, device="cuda")
            out = fn(G, norms, float(eps), int(cap), counter)
            cnt = int(counter.item())
            cnt = min(cnt, out.shape[0])
            tup = out[:cnt].cpu().numpy().astype(np.uint64)
            i = (tup >> 32).astype(np.int64)
            j = ((tup >> 1) & 0x7FFFFFFF).astype(np.int64)
            sign = ((tup & 1) * 2 - 1).astype(np.int8)
            return i, j, sign
        except Exception:
            pass
    return pair_filter_torch(G, norms, eps=eps, max_out=max_out)
