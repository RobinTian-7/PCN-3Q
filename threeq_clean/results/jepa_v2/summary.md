# JEPA-style anti-collapse for 3Q (v2)

Code: `threeq_clean/jepa.py`. Experiments: `threeq_clean/experiments/run_jepa_v2.py`. Tests: `threeq_clean/tests/test_jepa_v2.py`. All runs were on CPU (Apple M5 Pro, PyTorch 2.15). `run_jepa_v2.py tables` prints the tables below from the `summary.json` files.

## Short answer

The JEPA variant is **not a better anti-collapse method than VICReg**.

- **Deep Two-Moons (the hard collapse case):** it ties VICReg exactly at 89.2 %. Without VICReg's variance/covariance (V/C) term it collapses like the baseline.
- **MNIST 784-500-10:** it is within noise of a VICReg tuned with the same budget (+0.07 points). The ablations show that the latent prediction is not what helps there.
- **Where it is slightly ahead:** deep MNIST (+0.49 points, 3 seeds) and the rescue test (+2.8 points, but the gain comes from 2 of 5 seeds). It costs 1.4–1.5× VICReg's compute.
- **The largest improvement found is for VICReg itself:** with reg_lr 0.001 instead of PR #1's 0.003, its late-epoch decline on MNIST disappears (85.53 ± 0.12 % final test, 5 seeds).

## Design

VICReg as published has three terms: Variance, Invariance (two views must agree) and Covariance. PR #1's `VICRegHook` implements only V and C. JEPA builds on the invariance term: it predicts one view's latent representation from the other's, through a predictor, against targets from an EMA copy of the encoder with stop-gradient.

The `jepa` method adds those parts and keeps PR #1's V and C:

1. **Two views in one relaxation.**
   - A batch x of B rows is relaxed as [x ; aug(x)], i.e. 2B rows, with the label clamped for both.
   - Rows do not interact during 3Q relaxation, so this is the same as two relaxations side by side. The V/C batch statistics see both views, row i pairs with row i+B, and there is still a single clamped phase (no free phase, no phase subtraction).
   - aug is random pixel masking with probability p on MNIST, and Gaussian noise with std 0.1 on Two-Moons.
   - The weight update averages over the 2B rows.
2. **EMA target encoder with stop-gradient.** Each row's target is a feed-forward sweep of the *other* view through an exponential moving average of the forward weights, with no relaxation and no label:
   - t⁽⁰⁾ = x_other, t⁽ˡ⁾ = relu(W̄_f⁽ˡ⁻¹⁾ t⁽ˡ⁻¹⁾).
   - After each step, W̄_f ← τ W̄_f + (1 − τ) W_f, with τ = 0.99.
3. **Predictor.** Each hidden layer has a linear predictor P⁽ˡ⁾ (D×D, initialised to I).
   - It is trained by a normalised delta rule: ΔP = η_P (t − Px)ᵀx / (2B(mean‖x‖² + ε)), with η_P = 0.05.
   - The signal on the relaxed state is the local gradient s_pred = −∂/∂x [½‖Px − t‖²] = −Pᵀ(Px − t).
4. **Statistics term.** s_VC is PR #1's `VICRegHook` signal, unchanged.

The post-synaptic signal s⁽ˡ⁾ = s_pred + s_VC, clamped to ±5, goes through the existing `reg_fn` path: ΔW_f⁽ˡ⁻¹⁾ += reg_lr · mean_rows(s⁽ˡ⁾ x⁽ˡ⁻¹⁾ᵀ). Each term depends only on layer l's own state, predictor and target, so nothing crosses layers. `predict()` is the parent method: free inference on one clean view.

**Also implemented: `SIGRegHook`**, LeJEPA's sketched isotropic Gaussian regulariser, as a drop-in replacement for V/C. It computes the Epps–Pulley statistic of the hidden pre-activations u⁽ˡ⁾/σ along M = 64 random directions and takes the gradient with local autograd. It targets N(0, σ²I) on u rather than a floor on relu(u), so it pushes on units that are dead on every sample, where VICReg's gradient is exactly zero (unit-tested). Runs: `sigreg` and `jepa_sigreg`.

**Ablations:**

- `jepa_no_pred`: two views + V/C, i.e. augmentation only.
- `jepa_no_ema`: the target is the stop-gradient relaxed state of the other view (SimSiam-style).
- `jepa_no_predictor`: P fixed to I.
- `jepa_no_vicreg`: two views + predictor + EMA target, with no V/C term.

## Protocol

**Deep Two-Moons**

- PR #1 Exp 1 collapse config: 2-16-8-2, mean updates, init scale 0.35, lr_ff = lr_fb = 0.05, 25 steps, batch 16, 60 epochs. Seeds 0, 1, 2, 3, 42.
- VICReg and lateral use PR #1's Exp 1 settings. The JEPA arms reuse VICReg's settings for their V/C term (reg_lr 0.05) and fixed JEPA settings (noise 0.1, τ 0.99, η_P 0.05).
- There is no validation split, so nothing was tuned for the JEPA arms. A pilot with noise 0.05 / 0.1 / 0.2 gave 89.0 / 89.2 / 88.6 %.
- The SIGReg setting (centred, σ 0.5, reg_lr 0.05) was picked from a 9-config pilot scored on this test split, so its numbers are optimistic.

**Rescue**

- Baseline for 60 epochs (all 5 seeds end with 100 % dead units), then 60 more epochs with the method. The batch order is the same as in the first 60 epochs.

**MNIST**

- PR #1's official 3Q settings: lr_ff 0.005, lr_fb 0.001, decay 0.95/epoch, x_lr 0.6, 20 steps, batch 20, 50k/10k/10k split.
- Tuning used validation accuracy only: seed 0, 15 epochs, chosen by final-epoch validation accuracy.
- **Equal budget: 8 configs each** for VICReg and for `jepa`.
  - Shared axes: reg_lr ∈ {0.001, 0.003} × reg_lr schedule ∈ {constant, decays like the weight lr}.
  - Method axis for VICReg: target_std ∈ {0.15, 0.25}.
  - Method axis for `jepa`: mask p ∈ {0.1, 0.25}. Its V/C term keeps target_std 0.25 and lam_cov 0.1.
- Baseline learning rates were not tuned for any method. The ablations use `jepa`'s selected config.
- Deep MNIST (784-500-256-10, 12 epochs) reuses the configs selected on 784-500-10, without separate tuning.

**Diagnostics** are taken on the test set after free inference: dead = units that are zero on every test sample; zero = fraction of zero activations; var = mean per-unit variance across samples; angle = angle between W_f and W_bᵀ, averaged over hidden pairs l ≥ 1.

## Results

### Deep Two-Moons 2-16-8-2, 60 epochs (test accuracy on 100 test points)

| method | test acc % (mean ± sd) | per seed (0,1,2,3,42) | dead % | hidden var |
|---|---|---|---|---|
| baseline | 54.2 ± 7.8 | 49, 67, 56, 48, 51 | 100 | 2.97e-19 |
| vicreg | 89.2 ± 2.3 | 90, 88, 86, 90, 92 | 0 | 5.89e-02 |
| lateral | 50.2 ± 0.4 | 50, 50, 50, 50, 51 | 59 | 9.39e-08 |
| sigreg | 82.6 ± 6.2 | 85, 76, 77, 84, 91 | 0 | 1.71e-01 |
| **jepa** | 89.2 ± 3.7 | 92, 89, 83, 90, 92 | 0 | 5.92e-02 |
| jepa_no_pred | 89.4 ± 2.4 | 91, 88, 86, 90, 92 | 0 | 5.90e-02 |
| jepa_no_ema | 89.4 ± 2.4 | 91, 88, 86, 90, 92 | 0 | 5.71e-02 |
| jepa_no_predictor | 90.2 ± 2.2 | 91, 89, 87, 92, 92 | 0 | 6.77e-02 |
| jepa_no_vicreg | 52.4 ± 11.1 | 67, 59, 53, 42, 41 | 2 | 5.82e-11 |
| jepa_sigreg | 85.0 ± 7.1 | 86, 81, 75, 92, 91 | 0 | 1.58e-01 |

`jepa_no_ema` gives the same accuracies as `jepa_no_pred`, but its weights differ by up to 0.03. Its prediction loss stays below 2e-3, because two noisy views of a 2-D point relax to almost the same state.

### Rescue: 60 epochs of baseline (54.2 % test, 100 % dead), then 60 epochs with the method

| method for epochs 61-120 | test acc % (mean ± sd) | per seed (0,1,2,3,42) | dead % |
|---|---|---|---|
| vicreg | 84.2 ± 4.6 | 89, 89, 83, 79, 81 | 0 |
| sigreg | 74.8 ± 15.5 | 77, 66, 53, 90, 88 | 0 |
| **jepa** | 87.0 ± 3.9 | 89, 88, 83, 83, 92 | 0 |
| jepa_no_vicreg | 53.4 ± 9.4 | 50, 70, 50, 47, 50 | 100 |
| jepa_no_pred | 85.4 ± 5.2 | 91, 89, 87, 79, 81 | 0 |

Per seed, `jepa` minus `vicreg` is 0, −1, 0, +4, +11.

### MNIST tuning (validation only, seed 0, 15 epochs)

| config | method | reg_lr | reg decays with lr | target_std | mask p | final val % | best val % (epoch) |
|---|---|---|---|---|---|---|---|
| cfg7 **selected** | jepa | 0.001 | True | 0.25 | 0.25 | 84.73 | 85.20 (8) |
| cfg6 | jepa | 0.001 | True | 0.25 | 0.1 | 84.71 | 85.06 (8) |
| cfg3 | jepa | 0.001 | False | 0.25 | 0.25 | 84.61 | 85.33 (8) |
| cfg2 | jepa | 0.001 | False | 0.25 | 0.1 | 84.46 | 85.28 (5) |
| cfg15 | jepa | 0.003 | True | 0.25 | 0.25 | 83.67 | 84.87 (5) |
| cfg14 | jepa | 0.003 | True | 0.25 | 0.1 | 83.54 | 84.50 (5) |
| cfg11 | jepa | 0.003 | False | 0.25 | 0.25 | 82.60 | 84.50 (5) |
| cfg10 | jepa | 0.003 | False | 0.25 | 0.1 | 82.06 | 84.08 (5) |
| cfg5 **selected** | vicreg | 0.001 | True | 0.25 | - | 84.36 | 85.04 (5) |
| cfg1 | vicreg | 0.001 | False | 0.25 | - | 84.33 | 85.01 (5) |
| cfg12 | vicreg | 0.003 | True | 0.15 | - | 84.13 | 85.08 (5) |
| cfg0 | vicreg | 0.001 | False | 0.15 | - | 83.96 | 84.57 (5) |
| cfg4 | vicreg | 0.001 | True | 0.15 | - | 83.93 | 84.55 (5) |
| cfg13 | vicreg | 0.003 | True | 0.25 | - | 83.82 | 85.01 (6) |
| cfg8 | vicreg | 0.003 | False | 0.15 | - | 83.35 | 85.04 (5) |
| cfg9 (PR #1 setting) | vicreg | 0.003 | False | 0.25 | - | 82.85 | 84.83 (5) |

### MNIST 784-500-10, 15 epochs, seeds 0-4 (ablations: seeds 0-2)

| method | final test % | test % at best-val epoch | final train % | dead % | zero % | hidden var | W_f/W_b angle ° |
|---|---|---|---|---|---|---|---|
| baseline | 82.82 ± 0.15 | 82.94 ± 0.11 | 82.31 ± 0.14 | 0.0 | 8.6 | 3.93e-04 | 58.8 |
| vicreg (tuned) | 85.53 ± 0.12 | 85.63 ± 0.31 | 84.97 ± 0.10 | 0.0 | 25.9 | 4.23e-02 | 82.7 |
| **jepa** (tuned) | 85.60 ± 0.13 | 85.90 ± 0.30 | 85.06 ± 0.18 | 0.0 | 25.8 | 5.34e-02 | 82.5 |
| jepa_no_vicreg | 84.47 ± 0.24 | 84.58 ± 0.16 | 83.67 ± 0.23 | 0.0 | 4.5 | 3.67e-04 | 58.0 |
| jepa_no_pred (seeds 0-2) | 85.70 ± 0.08 | 85.87 ± 0.11 | 85.03 ± 0.12 | 0.0 | 25.7 | 5.31e-02 | 82.5 |
| jepa_no_ema (seeds 0-2) | 85.74 ± 0.03 | 85.98 ± 0.09 | 85.08 ± 0.11 | 0.0 | 26.1 | 5.30e-02 | 82.6 |
| jepa_no_predictor (seeds 0-2) | 85.34 ± 0.24 | 85.78 ± 0.17 | 84.76 ± 0.16 | 0.0 | 20.8 | 5.70e-02 | 82.9 |

Per seed, `jepa` minus `vicreg`: final test +0.16, −0.01, −0.02, +0.10, +0.10 (mean +0.07 ± 0.08); test at the best-validation epoch +0.28, +0.09, +0.28, +0.32, +0.38 (mean +0.27 ± 0.11).

### MNIST 784-500-256-10, 12 epochs, seeds 0-2 (configs transferred from 784-500-10)

| method | final test % | test % at best-val epoch | final train % | dead % | zero % | hidden var | W_f/W_b angle ° |
|---|---|---|---|---|---|---|---|
| baseline | 65.27 ± 2.31 | 65.27 ± 2.31 | 64.73 ± 2.19 | 0.0 | 7.9 | 2.69e-04 | 70.1 |
| vicreg | 83.88 ± 0.72 | 83.99 ± 0.65 | 83.25 ± 0.69 | 0.0 | 18.8 | 4.74e-02 | 83.6 |
| **jepa** | 84.36 ± 0.43 | 84.37 ± 0.44 | 83.67 ± 0.49 | 0.0 | 18.9 | 6.07e-02 | 83.0 |
| jepa_no_vicreg | 76.32 ± 2.22 | 76.32 ± 2.22 | 75.48 ± 2.07 | 0.0 | 4.2 | 2.31e-04 | 70.0 |

Per seed, `jepa` minus `vicreg` at the final epoch: +0.32, +0.83, +0.31 (mean +0.49 ± 0.30).

### Follow-up: Hidden-only gating (`use_gating=True, gate_output=False`) on MNIST, seeds 0-2

Motivated by `threeq/run_mnist_compare.py` (where gating hidden layers while keeping the output layer ungated added +4.3 points on 784-500-10, whereas gating the output layer collapsed one-hot classification), we added `gate_output` to `ThreeQNetwork` and evaluated the v2 tuned `vicreg` (`cfg5`) and `jepa` (`cfg7`) configs under hidden-only gating, with `gate_reg_signal=False` (default) vs `gate_reg_signal=True`.

**Single hidden layer (`784-500-10`, 15 epochs, seeds 0-2):**

| gating setup | method | final test % | test % at best-val | final train % | dead % | zero % | hidden var | W_f/W_b angle ° |
|---|---|---|---|---|---|---|---|---|
| hidden-only, `gate_reg_signal=False` | baseline | 87.35 ± 0.76 | 87.33 ± 0.77 | 86.79 ± 0.31 | 0.0 | 76.7 | 5.79e-04 | 63.4 |
| hidden-only, `gate_reg_signal=False` | vicreg | 20.29 ± 0.71 | 38.58 ± 1.33 | 21.33 ± 0.63 | 0.0 | 99.6 | 1.68e-03 | 80.0 |
| hidden-only, `gate_reg_signal=False` | jepa | 21.94 ± 0.69 | 43.03 ± 1.74 | 23.15 ± 0.78 | 0.0 | 99.5 | 2.38e-03 | 79.1 |
| hidden-only, `gate_reg_signal=True` | **vicreg** | **91.53 ± 0.01** | 91.52 ± 0.02 | 91.29 ± 0.07 | 0.0 | 51.3 | 4.74e-02 | 80.6 |
| hidden-only, `gate_reg_signal=True` | **jepa** | **91.59 ± 0.04** | 91.58 ± 0.04 | 91.30 ± 0.10 | 0.0 | 51.8 | 5.98e-02 | 80.2 |

**Double hidden layer (`784-500-256-10`, 12 epochs, seeds 0-2):**

| gating setup | method | final test % | test % at best-val | final train % | dead % | zero % | hidden var | W_f/W_b angle ° |
|---|---|---|---|---|---|---|---|---|
| hidden-only, `gate_reg_signal=False` | baseline | 11.24 ± 1.59 | 12.30 ± 2.23 | 11.71 ± 1.66 | 0.1 | 95.7 | 9.76e-07 | 76.8 |
| hidden-only, `gate_reg_signal=False` | vicreg | 30.59 ± 0.77 | 39.68 ± 3.02 | 31.21 ± 0.79 | 0.0 | 91.2 | 2.29e-02 | 82.7 |
| hidden-only, `gate_reg_signal=False` | jepa | 32.34 ± 0.61 | 42.88 ± 2.33 | 32.99 ± 0.68 | 0.0 | 90.6 | 3.03e-02 | 82.8 |
| hidden-only, `gate_reg_signal=True` | **vicreg** | **87.15 ± 0.10** | 87.19 ± 0.16 | 86.79 ± 0.23 | 0.0 | 31.5 | 4.87e-02 | 83.5 |
| hidden-only, `gate_reg_signal=True` | **jepa** | **87.71 ± 0.41** | 87.73 ± 0.38 | 87.26 ± 0.22 | 0.0 | 31.2 | 6.27e-02 | 82.8 |

**Why `gate_reg_signal` flips accuracy from 20–32 % to 87–91.6 %:**
When hidden layers are gated (`use_gating=True`), 3Q zeroes its prediction-error update `e_f * f'(x)` whenever `x_b = 0`, removing the restoring force that pushes negative pre-activations back toward zero. With `gate_reg_signal=False`, VICReg's variance signal `+(z_b - mean(z)) / std` sends `-mean(z)/std < 0` on all zero-activation rows unopposed; on non-negative MNIST inputs, this monotonically drives `W_f` negative, blowing up `clamped_energy` to 234–565 and pushing zero-activation sparsity to 91–99.6 %. Setting `gate_reg_signal=True` stops this negative-weight runaway (`clamped_energy` returns to 0.12–0.21, sparsity settles at 51 % single / 31 % deep), combining hidden-layer ReLU feature specialization with VICReg/JEPA variance preservation for +6.0 points on single-layer MNIST (91.59 % vs 85.60 %) and +3.35 points on deep MNIST (87.71 % vs 84.36 %, still rising at epoch 12).

### Compute (ms per training step, batch 20, 2 threads, quiet machine)

| network | baseline | vicreg | jepa_no_pred | jepa |
|---|---|---|---|---|
| 784-500-10 | 0.70 | 1.23 (1.75×) | 1.60 (2.27×) | 1.85 (2.63×) |
| 784-500-256-10 | 1.70 | 2.56 (1.51×) | 3.20 (1.88×) | 3.57 (2.10×) |

## Assessment

- **Anti-collapse comes from the batch-statistics term.** With V/C removed, the JEPA parts (two views, predictor, EMA target) do not prevent the deep Two-Moons collapse (52.4 %), and units stay dead in the rescue test. With V/C, every JEPA ablation lands at 89–90 %, the same as VICReg alone.
- **On MNIST 784-500-10 it is a tie.** `jepa` against an equally tuned VICReg is +0.07 ± 0.08 at the final epoch. The ablations show the latent prediction is not what drives the remaining difference: two views + V/C without prediction scores 85.70, and without the EMA target 85.74, both at least as good as the full method (85.58 on the same 3 seeds); only fixing P = I hurts (85.34). Most of the small edge looks like the input-masking augmentation.
- **Where it is ahead, the evidence is thin.** Deep MNIST: +0.49, positive on all 3 seeds, but the configs were not tuned for that network and no ablation was run there, so the gain cannot be attributed to prediction versus augmentation. Rescue: +2.8 on average, driven by 2 of 5 seeds.
- **The prediction term alone does something real.** Without a variance target it gains +1.65 points over baseline on MNIST and +11 on deep MNIST. It is weaker than V/C, though, and does not handle the Two-Moons collapse.
- **SIGReg (LeJEPA) was worse than VICReg wherever it was run**, despite its optimistic selection on the Two-Moons test split. Likely reasons: the hidden states of 2-D data cannot reach an isotropic N(0, σ²I), and batches of 16–20 are small for the Epps–Pulley statistic. A 5-epoch MNIST pilot (validation 79.5 % against 79.7 % baseline) did not justify full MNIST runs.
- **The most useful finding is about VICReg's setting.** PR #1's late-epoch decline of VICReg on MNIST (85.9 % at epoch 3, falling to 83.6 % at epoch 15) is caused by reg_lr 0.003. With reg_lr 0.001, validation accuracy stays flat and final test is 85.53 ± 0.12 % over 5 seeds. Decaying reg_lr with the weight lr changes little at 0.001 (validation 84.36 vs 84.33); at 0.003 it recovers part of the decline (83.82 vs 82.85).
- **Not run:** lateral on MNIST; SIGReg on MNIST beyond the pilot; ablations on deep MNIST; more than 3 seeds on deep MNIST.

## Reproduce (repo root; about 30 min of wall time with 8 workers)

```bash
.venv/bin/python -m pytest threeq_clean/tests
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py moons           # < 1 min
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py rescue          # < 1 min
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py mnist-tune --workers 6 --threads 3   # ~9 min
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py mnist --methods baseline vicreg jepa jepa_no_vicreg --seeds 0 1 2 3 4 --workers 8 --threads 2   # ~7 min
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py mnist --out-name mnist-ablations --methods jepa_no_pred jepa_no_ema jepa_no_predictor --seeds 0 1 2 --workers 8 --threads 2   # ~5 min
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py mnist-deep --methods baseline vicreg jepa jepa_no_vicreg --seeds 0 1 2 --workers 8 --threads 2   # ~6 min
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py mnist --hidden-gating --out-name mnist-hidden-gate --methods baseline vicreg jepa --seeds 0 1 2 --workers 9 --threads 2
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py mnist-deep --hidden-gating --out-name mnist-deep-hidden-gate --methods baseline vicreg jepa --seeds 0 1 2 --workers 9 --threads 2
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py mnist --hidden-gating --gate-reg-signal --out-name mnist-hidden-gate-reg-gated --methods vicreg jepa --seeds 0 1 2 --workers 6 --threads 2
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py mnist-deep --hidden-gating --gate-reg-signal --out-name mnist-deep-hidden-gate-reg-gated --methods vicreg jepa --seeds 0 1 2 --workers 6 --threads 1
.venv/bin/python threeq_clean/experiments/run_jepa_v2.py tables
```

Each MNIST run saves its own `<tag>_<method>_s<seed>.json`, and a rerun skips any run whose JSON already exists; delete those files to recompute. `mnist` and `mnist-deep` read the selected configs from `mnist-tune/summary.json`.
