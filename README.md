# Mutational connectivity determines cooperation when memory and information use evolve

Code and precomputed outputs for studying the joint evolution of memory length, information channels, and behavioural rules in the noisy repeated donation game.

## Overview

A genotype $g = (s, p, r)$ specifies own-move memory length $s$, partner-move memory length $p$, and a deterministic lookup table $r$ with $2^{s+p}$ entries over realized moves. In the code, $(s, p, r)$ are stored as `(a, b, rule)`, where `rule` is an unsigned 64-bit integer whose bit `idx` gives the intended action (`1` = cooperate, `0` = defect) at history index $\sum_{i=1}^{s} o_i 2^{i-1} + \sum_{j=1}^{p} q_j 2^{s+j-1}$.

The package covers three parts of the analysis:
1. Statewise Markov decision process (MDP) equilibrium census across 197,690 rules ($s+p \le 4$, $s,p \le 3$; 196,096 irreducible) on a $7 \times 7$ grid of error rates $\varepsilon$ and benefit-to-cost ratios $b/c$, single-channel scans of $(0,4)$ and $(4,0)$, exact rational arithmetic certificates for all 406 full-cooperation partner instances, and cognitive cost thresholds $\kappa^*$.
2. Exact small-mutation-limit stationary distributions (Grassmann-Taksar-Heyman state reduction), probability fluxes, and transition-path statistics on the complete three-bit universe U3 (1,082 rules, $s+p \le 3$) under five mutation kernels (`L`, `LR`, `GL`, `A`, `U`), three cost models (`bits`, `active`, `table`), fixed strategy sets, parameter perturbations, and discounted games ($\delta < 1$).
3. Analytical predictions for neutral architecture drift, rejection-free kinetic Monte Carlo (KMC) chains up to memory cap $K = 6$ ($s,p \le 3$), and finite-mutation individual-based simulations ($\mu \in \{10^{-4}, 10^{-3}, 10^{-2}\}$).

## Requirements

Install Python 3.12 or newer and the scientific Python dependencies:

```bash
pip install -r requirements.txt
```

Reference computations for the paper were tested with Python 3.12, NumPy 2.5, SciPy 1.18, Numba 0.67, pandas 3.0, and Matplotlib 3.11 on CPU-only worker processes (`OMP_NUM_THREADS=1`). `code/unthrottle.py` disables Windows EcoQoS power throttling for worker processes and is a no-op on Linux and macOS.

## Repository Structure

| Path | Contents and manuscript mapping |
|---|---|
| `code/core2.py` | Genotype encoding, joint-history Markov chain ($4^d$ states), Grassmann-Taksar-Heyman solver, limit-of-means and discounted payoffs, statewise Bellman policy iteration, mutation operators, log-sum-exp fixation probabilities. |
| `code/run_census2.py` | Exhaustive equilibrium census ($s+p \le 4$, $s,p \le 3$) and single-channel $(0,4)$, $(4,0)$ scans (Fig. 2A-B, Table S2). |
| `code/run_cert.py` | Exact `fractions.Fraction` equilibrium certificates for all 406 partner instances and costly thresholds $\kappa^*$ (Fig. 2C, Tables S3-S4). |
| `code/run_u3v2.py` | Exact U3 analyses via tasks `coop`, `main`, `univ`, `fixed`, `neutral`, `flux`, `robust`, `discount`, `modeller` (Fig. 3, Fig. 4A/C, Figs. S1-S4, S6, S8, Tables S5-S7). |
| `code/run_kmc2.py`, `code/kmc2_configs.json` | Rejection-free KMC for caps $K = 3$ to $6$ across 268 chain configurations and stored random seeds (Fig. 4A-B/D, Fig. S5, Table S8). |
| `code/run_ibs2.py` | Finite-mutation individual-based simulations across 96 runs (Fig. S7). |
| `code/make_numbers2.py` | Computes all manuscript summary numbers (`tables/numbers.json`, `tables/summary.txt`), numerical verification checks, and supplementary tables (`tables/TableS1_neutral.csv` to `TableS8_kmc.csv`, including Proposition 2 predictions in Table S1). |
| `code/make_figs2.py` | Generates main figures (`Fig1` to `Fig4`) and supplementary figures (`FigS1` to `FigS8`) in PDF and 300-dpi PNG formats under `figs/`. |
| `results/` | Precomputed outputs: `census/` (49 grid `.npz` files, `certificates.json`, `kappa_star.json`), `u3/` (exact U3 summaries, stationary distributions `phis_e*.npz`, and baseline cooperation matrix `C_e0.01_d1.0_i0.npy`), `kmc/` (268 chain JSONs), `ibs/` (96 run JSONs). |
| `tables/`, `figs/` | Generated CSV/JSON numerical summaries and figure files. |

## Reproducing Results

All commands below assume the working directory is the repository root.

### Quick reproduction from stored outputs

To regenerate all summary metrics, numerical checks, Tables S1-S8, Figs. 1-4, and Figs. S1-S8 from the precomputed files stored in `results/` (`results/census/*.npz`, `certificates.json`, `kappa_star.json`, `results/u3/*.json`, `results/u3/C_e0.01_d1.0_i0.npy`, `results/kmc/*.json`, and `results/ibs/*.json`):

```bash
python code/make_numbers2.py results tables
python code/make_figs2.py results figs
```

Both scripts finish in under one minute on a desktop CPU (including Numba JIT compilation and the $10^7$-round Monte Carlo payoff check inside `make_numbers2.py`). Specific figures can also be rendered individually, for example `python code/make_figs2.py results figs Fig1 Fig3`.

### Full computation from scratch

Scripts skip output files that already exist; write to a fresh directory (for example `results_scratch/`) when recomputing from scratch. All stochastic computations use fixed deterministic seeds: KMC seeds (`50000` to `50267`) are stored in `code/kmc2_configs.json`, IBS seeds are `7000 + job_index`, and the Monte Carlo verification checks in `make_numbers2.py` use seeds `3`, `7`, `11` to `16`, and `100` to `102`.

1. **Equilibrium census and exact rational certificates** (~35-45 min for all 49 settings on a multi-core CPU; ~1 min for `run_cert.py`):
   ```bash
   python code/run_census2.py results_scratch/census
   python code/run_cert.py results_scratch/census
   ```
   To run a quick single-setting check at the baseline ($\varepsilon = 0.01$, $b/c = 5$, indices `2` and `5`, ~5 s):
   ```bash
   python code/run_census2.py results_scratch/census_check 2 5
   python code/run_cert.py results_scratch/census_check
   ```

2. **Exact U3 small-mutation-limit tasks** (`neutral` and `fixed` take <5 s; `coop` takes ~1 min per error rate; `modeller` ~2 min; `flux` ~7 min; `discount` ~35 min; `univ` ~50 min; `main` ~22 min per error rate; `robust` ~2.3 h on one process):
   ```bash
   for i in 0 1 2 3; do python code/run_u3v2.py coop results_scratch/u3 $i; done
   for i in 0 1 2 3; do python code/run_u3v2.py main results_scratch/u3 $i; done
   for task in neutral fixed modeller flux univ discount robust; do
       python code/run_u3v2.py $task results_scratch/u3
   done
   ```

3. **Rejection-free kinetic Monte Carlo** (268 chains; ~7 s per $K=3$ chain up to ~15-30 min per $K=6$ chain; shard across `NWORKERS` processes with worker index `0 .. NWORKERS-1`):
   ```bash
   # Single K=3 baseline chain check (config index 244 of 268, ~10 s):
   python code/run_kmc2.py code/kmc2_configs.json 244 268 results_scratch/kmc

   # Full 268-chain suite on 1 worker (or launch workers 0..N-1 in parallel):
   python code/run_kmc2.py code/kmc2_configs.json 0 1 results_scratch/kmc
   ```

4. **Individual-based simulations** (96 runs; ~1 min per $3 \times 10^8$-step run at $\mu = 10^{-2}$ up to ~15-35 min per $4 \times 10^9$-step run at $\mu = 10^{-4}$):
   ```bash
   # Quick smoke check with 500,000 updates on job 0 (~3 s):
   python code/run_ibs2.py 0 96 results_scratch/ibs results/u3/C_e0.01_d1.0_i0.npy 500000

   # Full 96-run suite (or shard across NWORKERS processes):
   python code/run_ibs2.py 0 1 results_scratch/ibs results_scratch/u3/C_e0.01_d1.0_i0.npy
   ```

Code is released under the MIT License and precomputed outputs under CC BY 4.0.
