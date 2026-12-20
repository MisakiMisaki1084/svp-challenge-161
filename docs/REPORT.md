# Technical Report & Experiment Log — Dimension 161 (`seed 32`, Norm `3304`)

This report consolidates the mathematical formulation, GPU kernel engineering, empirical sieving benchmarks, and chronological run log for our dimension-161 [TU Darmstadt SVP Challenge](https://www.latticechallenge.org/svp-challenge/) solution ([`../solution.json`](../solution.json) and [`solution.php?id=45`](https://www.latticechallenge.org/svp-challenge/solution.php?id=45): `seed 32`, $\|v\|_2^2 = 10,914,660$, $\|v\|_2 = 3303.734250813766649$, displayed **`3304`** at Rank 1 / Position 45, `id=45`, Gaussian Heuristic ratio **`1.035124`**; intermediate reduced basis matrices are omitted from version control).

---

## 1. Darmstadt HNF Verification & Determinant-Aware Seed Selection

### 1.1 Canonical HNF Structure & Exact $O(n)$ Congruence Check
An official Darmstadt SVP Challenge lattice $\Lambda \subset \mathbb{Z}^n$ ($n = 161$, `bit = 10`) is generated in row-vector Hermite Normal Form with row $0$ equal to $(p, 0, \dots, 0)$ and row $i \ge 1$ equal to $(b_i, 0, \dots, 1, \dots, 0)$ ($1$ at column $i$, $0 \le b_i < p$), where $p = \det(\Lambda)$ is a $1610$-bit prime in $[2^{1609}, 2^{1610})$ produced under legacy NTL $\le 9.3$ `SetSeed`/`RandomBnd`.

For any non-zero integer vector $v = (v_0, \dots, v_{n-1}) \in \mathbb{Z}^n$, $v = c B$ forces $c_i = v_i$ for all $1 \le i \le n-1$, reducing exact lattice membership to a single arbitrary-precision congruence:

$$v_0 - \sum_{i=1}^{n-1} v_i b_i \equiv 0 \pmod{p}, \qquad c_0 = \frac{v_0 - \sum_{i=1}^{n-1} v_i b_i}{p} \in \mathbb{Z}.$$

`scripts/verify_solution.py` evaluates this congruence and reconstructs $c B = v$ purely in Python big integers (zero floating-point arithmetic), confirming `c0 = 446` and $\|v\|_2^2 = 10,914,660$ on `solution.json` against a live byte-exact fetch of `(dim=161, seed=32)` from `generator.php`.

### 1.2 Exact Integer Rounding Cutoff
Because an integer squared norm $N = \|v\|_2^2 \in \mathbb{Z}_{\ge 0}$ never satisfies $\sqrt{N} = m + 1/2$, nearest-integer display rounding $R = \lfloor \|v\|_2 + 1/2 \rfloor$ is tie-free, and strictly beating displayed integer $R$ ($\|v\|_2 < R - 1/2$) is equivalent to:

$$\|v\|_2^2 \le \left\lfloor \frac{(2R - 1)^2}{4} \right\rfloor.$$

For the prior dimension-161 record (`seed 0`, displayed `3344`, exact $\|v_{\text{prev}}\|_2^2 = 11,179,576$, $\|v_{\text{prev}}\|_2 = 3343.5873$), testing $\|v\|_2^2 < 3344^2 = 11,182,336$ would falsely pass non-record vectors in $[3343.5873, 3344.0)$. The exact integer cutoff for displayed $\le 3343$ is $\|v\|_2^2 \le \mathbf{11,178,992}$ (and $\le \mathbf{10,913,112}$ to beat displayed `3304`).

### 1.3 Low-Determinant Seed Density Advantage
The Gaussian Heuristic $\text{GH}(\Lambda) = \Gamma(n/2 + 1)^{1/n} \pi^{-1/2} p^{1/n}$ varies across $[3191.583, 3205.354]$ for $p \in [2^{1609}, 2^{1610})$, while expected antipodal pairs inside radius $R$ scale inversely with $p$: $\mathbb{E}[M(R)] = \frac{1}{2}(R / \text{GH}(\Lambda))^{161} \propto R^{161} / p$. Because the Hall of Fame ranks entries by Euclidean norm rather than GH ratio, screening `seed 0..99` (`scripts/seed_scan.py`) yields a **1.90x** target-ball density advantage over `seed 0`:

| Seed | $p / 2^{1609}$ | $\text{GH}(\Lambda)$ | Required GH Ratio ($\le 3343$) | Density in $B(0, 3343.5)$ vs `seed 0` |
|---:|---:|---:|---:|---:|
| `0` *(prior record)* | `1.9007` | `3204.3401` | `1.04342` | `1.00x` |
| `11` *(best in `0..19`)* | `1.1637` | `3194.5905` | `1.04661` | `1.63x` |
| `57` | `1.0315` | `3192.1670` | `1.04741` | `1.84x` |
| `25` | `1.0131` | `3191.8016` | `1.04753` | `1.88x` |
| `20` | `1.0120` | `3191.7785` | `1.04753` | `1.88x` |
| **`32` *(selected)*** | **`1.0025`** | **`3191.6322`** | **`1.04758`** | **`1.90x`** |

---

## 2. Blackwell `sm_120` Engineering & Algorithmic Benchmarks

### 2.1 Tensor-Core Port, 64-Bit Indexing & `NOYR=1` Memory Scaling
1. **Blackwell `sm_120` PTX MMA**: `cuda/g6k_gpu_patch/test_wmma_layout.cu` verified `< 1e-3` max inner-product error across `VECDIM = 64, 96, 128, 160` on NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 188 SMs, 97,887 MiB GDDR7, 600 W TDP, CUDA 13.0), reaching **`838.1 TFLOPS`** FP16 with `PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (vs `825.2 TFLOPS` for `nvcuda::wmma`).
2. **64-Bit Offsets & Python 3.10**: `patch_g6k_blackwell.py` promotes `ROWS_PER_BLOCK * VECDIM * idx` and `A_yr + VECDIM * res` pointer arithmetic to `size_t` (preventing 32-bit signed overflow above `128M` database entries), fixes GNU Make comma splitting in `-Wl,-rpath`, and ports the Cython/Python layer to Python 3.10.
3. **`NOYR=1` Host RAM Reduction (`4.1x`)**: `G6K-GPU-Tensor` sizes the database as $N_{\text{db}}(d) = \min(\text{db\_limit}, 2.77 \cdot (4/3)^{d/2})$. Building with `-f -y -m 144 --gpuvecnum 131072` (`NOYR=1 POPCOUNT=0`, `MAX_SIEVING_DIM=144`) removes host GSO-normalized `yr` arrays and simhash popcount storage, reducing total host footprint from `~1.74 KB/vec` to **`423.1 B/vec`**. For $d \in [129, 134]$, `VECDIM = 160` zero-masks columns $\ge d$ in `dev_mu_R`, `dev_mu_L`, and `dev_uid_coeffs` while `E_receive_data` writes back only `extend_left <= 4` coordinates:

| Sieve Dim $d$ | `dim4free` $f$ | Database $N_{\text{db}}(d)$ | Host Process RSS (`176 GiB` total) | GPU VRAM (`97.9 GiB` total) |
|---:|---:|---:|---:|---:|
| `120` | `41` | `86.86 M` | **`34.2 GiB`** *(measured, `423.1 B/vec`)* | **`16.1 GiB`** *(measured)* |
| `124` | `37` | `154.4 M` | **`62.3 GiB`** *(measured w/ `205.9M` pre-reserved)* | **`16.1 GiB`** *(measured)* |
| `126` | `35` | `205.9 M` | **`78.3 GiB`** *(measured)* | **`16.1 GiB`** *(measured)* |
| `128` | `33` | `274.5 M` | `~104–108 GiB` *(projected)* | `~16.5 GiB` |
| `130..134` | `31..27` | `300.0 M` *(capped)* | `~118–121 GiB` (`>50 GiB` free headroom) | `~17–19 GiB` |

### 2.2 Controlled Comparison: `bgj1 + gpu_triple` (3-Sieve) vs 2-Block `bdgl` (2-Sieve)
Asymptotically, 3-sieve requires $(27/16)^{d/4} \approx 2^{0.1887 d}$ vectors vs 2-sieve's $(4/3)^{d/2} \approx 2^{0.2075 d}$ (retaining a `3.46x–4.46x` database surplus under `db_limit = 300M` at $d = 130..132$). On `seed 32`, crossing `n = 119` (`nr_buckets = 8,978 > 8,192`) activated 2-block `bdgl` and cut per-iteration bucketing from `3.55s` to `0.42s`, **but** disabling `Q3` triple reductions (`gpu_triple = False`) increased iterations-to-saturation by `2.6x–3.3x`:

| Sub-Step | `bgj1 + gpu_triple` (`d=120`) | 2-Block `bdgl` (`d=122`, no triples) | End-to-End Speedup |
|---|---:|---:|---:|
| `up 118` | `23 iters / 69.5s` | `42 iters / 205.7s` | **`2.96x` faster** |
| `up 119` | `24 iters / 82.9s` | `62 iters / 125.5s` | **`1.51x` faster** |
| `up 120` | `27 iters / 106.2s` | `65 iters / 185.6s` | **`1.75x` faster** |
| `down 119` | `37 iters / 104.1s` | `108 iters / 166.6s` | **`1.60x` faster** |

Restoring `bgj1 + gpu_triple` (`multi_bucket = 2` within the compiled power-of-two domain `{1, 2, 4, 8, 16}`) completed **`d = 124` (`154.4M` DB) in `55.5 min`**, `16.2 min` faster than smaller **`d = 122` (`115.8M` DB, `71.7 min`)** under `bdgl`.

### 2.3 Zero-Extra-GEMM Dual-Hash Expansion (`dh_dim = 28`, `MAX_LIFT = 32`) & Standalone Fallback
- **Tight-Frame Dual-Hash**: Both dual-hash `cublasSgemm` calls in `GPUStreamGeneral.cu` hardcode width `MAX_LIFT = 32`. Raising `dh_dim` from `24` to **`28`** (`dh_vecs = 32`, `dh_d4f = 33`, retaining $r = 32 - 28 = 4$ redundant rows for greedy Gram conditioning $\bar{\kappa} \approx 6.16$ and avoiding the $r \le 1$ condition spike at $k \in \{31, 32\}$) incurred **0.00% extra GPU GEMM cost**, boosted GPU-filtered lift variance at $d = 128$ from `61.6%` to **`77.3%`**, and cut measured `Ql` false positives at $n = 126$ by **`2.06x`** (`401.4M -> 194.9M/iter`, lifting throughput from `227.6` to **`242.1 Psflops`** at `600.29 W` full TDP).
- **`scoring_goal_r0` Ratchet Rule**: In `g6k/algorithms/pump.py`, `scoring_goal_r0` inserts an `index 0` OTF lift during pump-up only when `nlen < goal_r0`; setting `goal_r0` far below the next integer threshold risks losing valid pump-up records to `i >= 1` insertions at pump-down under `scoring_down` (`prefer_left_insert = 1.2`). Iterative deepening scripts (`colab/run_gpu_seed32_defend_*.sh`) therefore ratchet `target_norm_sq = ((2 * cur_round - 1)**2) // 4` (`goal_r0 = target_norm_sq - 2000`).
- **Standalone PyTorch/CUDA Fallback (`cuda/fallback_sieve/`)**: Provides an independent `sm_120`-compatible 2-sieve (Gauss / BGJ1 / BDGL) with batched `dim4free` Babai lifting (`lift_engine.py`), fused warp-ballot CUDA pair filtering (`kernels/pair_filter.cu`), pure-NumPy reference fallback, and exact big-integer verification (`test_fallback_sieve.py`: 7/7 offline tests passing):
  ```bash
  python3 cuda/fallback_sieve/run_sieve.py \
      --lattice data/basis_161_bkz_reduced.txt --sieve-dim 144 --lift-from 17 \
      --bucketer bdgl --device auto --dtype bf16 --N 200000 --checkpoint-dir /content/svp_work/ckpt
  ```

---

## 3. Experiment Timeline, Convergence Trajectory & Compute Ledger

### 3.1 Chronological Timeline (`2026-12-20 UTC`)
- **`01:36 – 02:07 UTC` (Toolchain, Smoke Tests & Seed Scan)**: Provisioned `runtimes/svp161-g4-1` (`RTX PRO 6000 Blackwell` + 48-core EPYC 9B45). Verified `PTX_MMA` at `838.1 TFLOPS` and dim-100 GPU/CPU smoke tests (`norm = 2571.33`, `1.0125x GH`). Screened top-16 low-GH dim-161 seeds through `BKZ-20..50` (`36.2s` on 16 cores) and selected **`seed 32`** (`GH = 3191.6322`). Bypassed `workout.py`'s `9,999`-repeat `goal_r0` loop via per-pump checkpointing in `gpu_workout_161.py`.
- **`02:07 – 03:54 UTC` (Continuous Ramp `d = 60 -> 120`)**: Progressive GPU workout reached `306.08 Psflops` peak throughput, driving `seed 32` down to `3884.6434` (`1.21713x GH`) at `d = 120` (`34.2 GiB` RSS, `16.1 GiB` VRAM).
- **`03:54 – 06:02 UTC` (`bdgl` `d = 122` vs `bgj1+triple` `d = 124`)**: Completed `d = 122` on 2-block `bdgl` (`3661.5601` in `71.7m`), identified the `2.6x–3.3x` iteration penalty without triple reductions, switched back to `bgj1 + gpu_triple`, and completed `d = 124` (`3620.3485`) in `55.5m`.
- **`06:02 – 08:17 UTC` (`d = 126`, `dh_dim = 28` Upgrade & World Record at `d = 128`)**: Completed `d = 126` (`3497.1995` in `80.4m`). Hot-switched to `dh_dim = 28` (`>2x` `Ql` reduction); at `08:10:21Z`, the first `d = 128` (`f = 33`) pump hit **`norm_sq = 10,914,660` (`norm = 3303.734251`, `1.035124x GH`)** in `46.4m`. Triple-verified, deleted `svp161-g4-1` (`08:16:15Z`, `82.20` units), submitted to `submission.php`, and confirmed **Rank 1 — Position `45` (`id=45`, `3304`, `seed 32`)** live on `halloffame.php` at `08:17:28Z`.
- **`08:20 – 09:57 UTC` (Follow-Up Deepening Tests & Clean Shutdown)**: Tested ratcheting `d = 130` startup on `svp161-g4-defend` (`9.01` units, reclaimed at `09:04Z`) and `svp161-g4-defend3` (`9.03` units, reaching `130: up 125` at `232 Psflops`); concluded at `09:56:20Z` keeping `3304` as the sole Hall of Fame submission (`100.24` total units, zero active runtimes).

### 3.2 `seed 32` Full Norm Convergence Table

| Stage / Sieve Dim | Bucketer / Engine | Pump Time | Exact $\|v\|_2^2$ | Euclidean Norm $\|v\|_2$ | GH Ratio | Gap to `3343.5` |
|---|---|---:|---:|---:|---:|---:|
| `BKZ-50` | `fpylll` (CPU) | `35.5s` | `50,674,423` | `7118.5970` | `2.23039` | `+3775.10` |
| `d = 68` | `bgj1 + gpu_triple` | `34.1s` | `44,879,707` | `6699.2318` | `2.09900` | `+3355.73` |
| `d = 92` | `bgj1 + gpu_triple` | `69.0s` | `34,218,050` | `5849.6196` | `1.83280` | `+2506.12` |
| `d = 100` | `bgj1 + gpu_triple` | `107.5s` | `29,250,539` | `5408.3767` | `1.69455` | `+2064.88` |
| `d = 106` | `bgj1 + gpu_triple` | `186.1s` | `25,468,765` | `5046.6588` | `1.58122` | `+1703.16` |
| `d = 108` | `bgj1 + gpu_triple` | `235.0s` | `21,983,822` | `4688.6909` | `1.46906` | `+1345.19` |
| `d = 110` | `bgj1 + gpu_triple` | `300.8s` | `20,465,943` | `4523.9300` | `1.41743` | `+1180.43` |
| `d = 112` | `bgj1 + gpu_triple` | `392.1s` | `18,685,011` | `4322.6162` | `1.35436` | `+979.12` |
| `d = 114` | `bgj1 + gpu_triple` | `526.6s` | `15,824,553` | `3978.0087` | `1.24639` | `+634.51` |
| `d = 118` | `bgj1 + gpu_triple` | `978.1s` | `15,090,678` | `3884.6722` | `1.21714` | `+541.17` |
| `d = 120` | `bgj1 + gpu_triple` | `1386.6s` | `15,090,454` | `3884.6434` | `1.21713` | `+541.14` |
| `d = 122` | `bdgl` (2-block) | `4303.8s` | `13,407,022` | `3661.5601` | `1.14724` | `+318.06` |
| `d = 124` | `bgj1 + gpu_triple` | `3332.1s` | `13,106,923` | `3620.3485` | `1.13433` | `+276.85` |
| `d = 126` | `bgj1 + gpu_triple` | `4822.1s` | `12,230,404` | `3497.1995` | `1.09574` | `+153.70` |
| **`d = 128`** | **`bgj1 + gpu_triple` (`dh_dim=28`)** | **`2781.2s`** | **`10,914,660`** | **`3303.7343`** | **`1.03512`** | **`-39.77` (record)** |

### 3.3 Weibull $\lambda_1(\Lambda)$ Reference Interval & Compute Runtime Ledger
Under the antipodal Poisson heuristic $F(R) = 1 - \exp(-\frac{1}{2}(R/\text{GH})^{161})$ on `seed 32` ($\text{GH} = 3191.6322$), true $\lambda_1(\Lambda)$ has **median `3198.114`** (`1.00203x GH`), **mode `3205.279`**, **mean `3194.032 ± 25.330`**, and **95% interval `[3133.040, 3231.496]`** (with `128.2`, `40.6`, `9.25`, and `2.08` expected pairs below `3303.5`, `3280`, `3250`, and `3220`), exhibiting a sharp diminishing-returns knee beyond $d^* = 132$ (`12–21` norm/h across $d = 130..132$ vs `4.8` norm/h at $d = 134$ and `1.2` norm/h at $d = 136$).

| Runtime (`colab/runtime_ledger.json`) | Spec & Region | Lifecycle (`2026-12-20 UTC`) | Uptime | Final State | Compute Units (`12.35 u/h`) |
|---|---|---|---|---|---:|
| `runtimes/svp161-g4-1` *(record run)* | `us-east5` G4 (`RTX PRO 6000`) | `01:36:54 -> 08:16:15` | `6h 39m 21s` (`23,961s`) | `deleted` | `82.20` |
| `runtimes/svp161-g4-defend` | `us-east5` G4 (`RTX PRO 6000`) | `08:20:44 -> 09:04:30` | `43m 46s` (`2,626s`) | `evicted` | `9.01` |
| `runtimes/svp161-g4-defend3` | `us-west4` G4 (`RTX PRO 6000`) | `09:12:27 -> 09:56:20` | `43m 53s` (`2,633s`) | `deleted` | `9.03` |
| **Total** | **0 active runtimes** | `01:36:54 -> 09:56:20` | **`8h 07m 00s`** | **All terminated** | **`100.24`** |
