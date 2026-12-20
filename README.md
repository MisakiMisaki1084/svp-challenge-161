# svp-challenge-161

GPU-accelerated lattice sieving solver and exact verification suite for the [TU Darmstadt SVP Challenge](https://www.latticechallenge.org/svp-challenge/) in **dimension 161**, achieving **Rank 1 (Position 45, `id=45`)** on the official Hall of Fame with Euclidean norm **3304** (exact `3303.734251`, `seed 32`, Gaussian Heuristic ratio `1.03512`) on a single **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GB GDDR7).

---

## Hall of Fame Result Summary

| Metric | Value |
|---|---|
| **Hall of Fame Entry** | **Rank 1 — Position `45` (`id=45`)** (`2026-12-20`, algorithm `Sieving,BKZ`) |
| **Instance & Determinant** | Dimension `161`, `seed 32` ($\det(\Lambda) = p \approx 1.002465 \times 2^{1609}$, $\text{GH} = 3191.632227$) |
| **Exact Squared Norm $\|v\|_2^2$** | `10,914,660` (`c0 = 446` in canonical Darmstadt HNF) |
| **Exact Euclidean Norm $\|v\|_2$** | `3303.734250813766649` (displayed as **`3304`**; **`1.035124x GH`**) |
| **Previous Dimension-161 Record** | `3344` (`seed 0`, $\|v\|_2^2 = 11,179,576$, $\|v\|_2 = 3343.5873$, `1.04345x GH`, now Position `46`) |
| **Hardware & Wall Time** | 1x NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB VRAM) + 48-core AMD EPYC 9B45 (176 GiB RAM); `6h 39m 21s` (`82.20` G4 units) to record |
| **Solution Artifact** | [`solution.json`](solution.json) (verified 161-dimensional integer lattice vector, exact $\|v\|_2^2 = 10,914,660$; also archived at [`solution.php?id=45`](https://www.latticechallenge.org/svp-challenge/solution.php?id=45)) |

### One-Command Independent Verification (Pure Python Standard Library)
```bash
python3 scripts/generate_lattice.py --dim 161 --seed 32 --out-dir data/ && \
python3 scripts/verify_solution.py --basis data/svpchallengedim161seed32.txt --solution solution.json --require-rounded-target
```

---

## Key Technical Highlights

Full mathematical derivations, kernel benchmarks, the `seed 32` convergence trajectory, and the chronological run log are consolidated in [`docs/REPORT.md`](docs/REPORT.md):

- **Blackwell `sm_120` Port & `NOYR=1` Layout (`cuda/g6k_gpu_patch/`)**: Ports `G6K-GPU-Tensor` to CUDA 13.0 (`sm_120`), C++17, Python 3.10, and 64-bit `size_t` device indexing, achieving **838.1 TFLOPS** FP16 (`PTX mma.sync`) and **240–306 Psflops** sieving throughput while `-y` (`NOYR=1 POPCOUNT=0`, `MAX_SIEVING_DIM=144`) cuts host RAM by **4.1x** (`423 B/vec`).
- **Low-Determinant Seed Selection (`scripts/seed_scan.py`)**: Selecting `seed 32` ($p / 2^{1609} = 1.0025$, $\text{GH} = 3191.63$) over `seed 0` ($\text{GH} = 3204.34$) boosts expected lattice vector density inside radius `3343.5` by **1.90x** (~3.5 fewer sieving dimensions required).
- **3-Sieve (`bgj1 + gpu_triple`) Dominance**: Controlled testing at $d = 120\text{--}124$ showed `bgj1 + gpu_triple` (`multi_bucket = 2`) finishes **1.6x–3.0x faster** end-to-end than 2-block `bdgl` (`55.5 min` at $d=124$ vs `71.7 min` at $d=122$ without triple reductions).
- **Zero-Cost `dh_dim = 28` Dual-Hash Upgrade**: Exploiting `MAX_LIFT = 32` in `cublasSgemm`, expanding `dh_dim: 24 -> 28` (`dh_vecs = 32`, `dh_d4f = 33`) adds **0.00%** GPU GEMM cost, halves false-positive OTF lifts (`401.4M -> 194.9M/iter`), and broke `3344` on the first $d = 128$ ($f = 33$) pump.

---

## Quick Build & Run Guide

```bash
# 1. Bootstrap Linux + CUDA 13.0 environment and compile G6K-GPU-Tensor for sm_120 (NOYR=1)
bash colab/setup_toolchain.sh
bash cuda/g6k_gpu_patch/apply_and_build.sh \
    --src-dir /content/svp_work/src/G6K-GPU-Tensor --arch 120 --max-dim 144 --gpuvecnum 131072 --noyr --jobs 32

# 2. Fetch official Darmstadt bases, rank low-GH seeds, and run progressive BKZ-20..50 pre-reduction
python3 scripts/generate_lattice.py --dim 161 --seeds 0-99 --out-dir data/
python3 scripts/seed_scan.py --dim 161 --seeds 0-99 --data-dir data/ --top-gh 16
python3 colab/prereduce_161.py --seeds 32 --data-dir data/ --out-dir colab/checkpoints/

# 3. Launch checkpointed GPU workout (BGJ1 + 3-sieve, dh_dim=28, dh_vecs=32, dh_d4f=33, db_limit=300M)
bash colab/run_gpu_seed32_bgj1_128.sh

# 4. Run offline test suites (verifier, GPU workout driver, submission parser, and standalone fallback 2-sieve)
python3 scripts/verify_solution.py --self-test
python3 cuda/g6k_gpu_patch/gpu_workout_161.py --self-test
python3 scripts/submit_hof.py --self-test
python3 cuda/fallback_sieve/test_fallback_sieve.py
```

---

## Repository Structure

```text
svp-challenge-161/
├── README.md                              # Result overview, verification, and quick-start guide
├── LICENSE                                # MIT License
├── solution.json                          # Verified dim-161 seed-32 record vector (norm_sq = 10,914,660)
├── docs/
│   └── REPORT.md                          # Mathematical analysis, GPU benchmarks, and experiment log
├── cuda/
│   ├── g6k_gpu_patch/                     # Blackwell sm_120 + Py3 + NOYR=1 patch & workout driver
│   │   ├── patch_g6k_blackwell.py         # Idempotent source patcher for G6K-GPU-Tensor
│   │   ├── blackwell_sm120.patch          # Unified diff against upstream G6K-GPU-Tensor
│   │   ├── apply_and_build.sh             # Build wrapper (-f -y -m 144 --gpuvecnum 131072)
│   │   ├── test_wmma_layout.cu            # sm_120 WMMA vs PTX mma.sync TFLOPS microbenchmark
│   │   ├── smoke_gpu_sieve.py             # Dimension-100/116 GPU sieving & HNF check
│   │   └── gpu_workout_161.py             # Per-pump checkpointed dim-161 GPU workout driver
│   └── fallback_sieve/                    # Standalone PyTorch/CUDA sm_120 & NumPy 2-sieve package
│       ├── fpylll_bridge.py               # Darmstadt parser, GSO, and exact big-int reconstruction
│       ├── sieve_core.py                  # Gauss / BGJ1 / BDGL 2-sieve & VRAM estimator
│       ├── lift_engine.py                 # Batched dim4free Babai nearest-plane lifter
│       ├── kernels/pair_filter.cu         # Fused CUDA C++17 warp-ballot pair extraction kernel
│       ├── run_sieve.py                   # CLI runner with automatic checkpoint resume
│       └── test_fallback_sieve.py         # Offline test suite (7/7 tests, no GPU required)
├── scripts/
│   ├── generate_lattice.py                # Official Darmstadt HNF fetcher & NTL-compatible generator
│   ├── seed_scan.py                       # Determinant/GH filter & multi-process BKZ seed scanner
│   ├── bkz_pipeline.py                    # Progressive CPU fpylll/G6K BKZ reduction pipeline
│   ├── verify_solution.py                 # Pure-integer exact HNF membership & norm verifier
│   └── submit_hof.py                      # Official form-bound Hall of Fame submission utility
└── colab/
    ├── setup_toolchain.sh                 # Environment bootstrap for Linux + CUDA 13.0
    ├── prereduce_161.py                   # Multi-seed BKZ-50 pre-reduction script
    ├── smoke_dim100.py                    # End-to-end dim-100 toolchain validation
    ├── run_gpu_seed32*.sh                 # Reproducible GPU sieving launch scripts for seed 32
    ├── run_gpu_seed20*.sh                 # Standby GPU sieving scripts for seed 20
    ├── bootstrap_defend_g4.sh             # Cold-start build + resume wrapper
    ├── colab_client.py                    # Remote execution & checkpoint sync helper
    ├── bg_runner.py                       # Detached background process manager
    ├── probe_env.py                       # GPU/CPU/RAM hardware capability probe
    └── runtime_ledger.json                # Compute runtime & unit accounting ledger
```

---

## Acknowledgments

- **[G6K-GPU-Tensor](https://github.com/WvanWoerden/G6K-GPU-Tensor)** — Wessel van Woerden, Léo Ducas, and Marc Stevens (*"Lattice Sieving on GPUs"*, SAC 2021) for the Tensor-Core GPU sieving engine, BGJ1/3-sieve and BDGL bucketing kernels, and dual-hash on-the-fly lifting framework.
- **[G6K (General Sieve Kernel)](https://github.com/fplll/g6k)** — Martin R. Albrecht, Léo Ducas, Gottfried Herold, Elena Kirshanova, Eamonn W. Postlethwaite, and Marc Stevens (*"The General Sieve Kernel and New Records in Lattice Reduction"*, EUROCRYPT 2019).
- **[fplll](https://github.com/fplll/fplll) & [fpylll](https://github.com/fplll/fpylll)** — The FPLLL development team for floating-point LLL, progressive BKZ reduction, and dual enumeration primitives.
- **[TU Darmstadt SVP Challenge](https://www.latticechallenge.org/svp-challenge/)** — Michael Schneider, Johannes Buchmann, Richard Lindner, and maintainers at TU Darmstadt for hosting the SVP Challenge instances, official lattice generator, and Hall of Fame.
- **Core Arithmetic & GPU Infrastructure** — GMP, MPFR, NTL (Victor Shoup), NVIDIA CUDA / cuBLAS, CuPy, PyTorch, and conda-forge (`micromamba`) for arbitrary-precision arithmetic and reproducible Linux/CUDA builds.

---

## License

Released under the [MIT License](LICENSE).
