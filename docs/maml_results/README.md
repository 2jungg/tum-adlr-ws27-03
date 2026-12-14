# MAML Experiment Results

Summary of 2nd-order MAML experiments across `MLP`, `SIREN`, and `Co-SDF (SLL)` on 2-DoF planar arm C-space scenes (`1,000` train / `50` val / `50` eval, `5,000` samples/scene, `boundary_ratio=0.5`, `seed=42`).

---

## 1. Latest Results (200 Epochs, `vmap`, Best Val Checkpoint)

All three models were trained for `200 epochs` (`meta_batch_size=16`, `inner_loops=5`, `outer_lr=1e-4`, `context_size=512`, `target_size=1024`, `max_grad_norm=10.0`) and evaluated over 50 unseen eval scenes (`random` = random init + same SGD `inner_lr`, `random_adam` = random init + Adam `lr=5e-4`).

| Model | Method | Step 1 (Sp / Acc) | Step 5 (Sp / Acc / FNR) | Step 20 (Sp / Acc / FNR) | Best Val Epoch | Train Time (T4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MLP** (`inner_lr=0.1`) | **`maml`** | **0.745 / 0.891** | **0.798 / 0.923 / 0.238** | **0.801 / 0.929 / 0.198** | 200 (`0.5129`) | 31.8 min |
| MLP | `random` | 0.233 / 0.752 | 0.579 / 0.755 / 0.809 | 0.698 / 0.779 / 0.784 | — | — |
| MLP | `random_adam` | 0.414 / 0.780 | 0.562 / 0.797 / 0.734 | 0.643 / 0.816 / 0.624 | — | — |
| **SIREN** (`inner_lr=1e-3`, inner clip `10`) | **`maml`** | **0.493 / 0.805** | **0.792 / 0.930 / 0.244** | **0.779 / 0.933 / 0.179** | 5 (`0.5480`) | 62.1 min |
| SIREN | `random` | 0.084 / 0.743 | 0.341 / 0.764 / 0.821 | 0.645 / 0.894 / 0.433 | — | — |
| SIREN | `random_adam` | 0.082 / 0.745 | 0.621 / 0.890 / 0.468 | 0.672 / 0.914 / 0.317 | — | — |
| **Co-SDF** (`inner_lr=5e-3`) | **`maml`** | **0.742 / 0.839** | **0.881 / 0.825 / 0.307** | **0.907** / 0.859 / 0.314 | 175 (`2.0702`) | 299.8 min |
| Co-SDF | `random` | 0.484 / 0.756 | 0.719 / 0.756 / 0.538 | 0.777 / 0.748 / 0.357 | — | — |
| Co-SDF | `random_adam` | 0.175 / 0.629 | 0.696 / 0.801 / 0.374 | 0.871 / **0.903** / **0.216** | — | — |

### Plots

#### MLP
![MLP convergence](mlp/convergence.png)
![MLP overview](mlp/overview.png)

#### SIREN
![SIREN convergence](siren/convergence.png)
![SIREN overview](siren/overview.png)

#### Co-SDF (SLL)
![Co-SDF convergence](cosdf/convergence.png)
![Co-SDF overview](cosdf/overview.png)

---

## 2. Iteration & Ablation Log

| Run | What Was Tested | Key Settings | Main Results / Takeaways |
| :--- | :--- | :--- | :--- |
| **Run 1** | Initial sequential MAML baseline (`for` loop over tasks) | `outer_loops=5000`, `meta_batch_size=8`, `inner hinge=1.0`, `outer hinge=1→10→100`, `cosdf inner_lr=0.1` | `MLP` succeeded (`step 5: 0.809 / 0.918`, 45 min). `SIREN` diverged to `NaN` at step 348. `Co-SDF` finished in 3h 44m (`step 5: 0.727 / 0.796`, strong negative init bias `fpr=1.0` at step 0–1). |
| **Run 2** | `torch.vmap` parallelization + `val.pt` best checkpoint + `random_adam` baseline | Same loss setup + `vmap`, `meta_batch_size=16`, `siren inner_lr=1e-3` (+ `inner_max_grad_norm=10.0`) | **3.3×–4.1× speedup** (`MLP`: 11 min, `Co-SDF`: 67 min). `SIREN` stabilized (`step 5: 0.802 / 0.928`). Revealed `random_adam` beating `Co-SDF MAML` on accuracy (`0.843` vs `0.792`). |
| **Run 3** | Align `Co-SDF` inner, outer, and eval `hinge_weight` + lower `inner_lr` | `adapt(..., epoch=outer_step)`, `eval epoch=5000` (`hinge=100`), `cosdf inner_lr=5e-3` | Fixed `Co-SDF` negative init bias (`step 0 acc 0.282 → 0.718`). `Co-SDF` jumped to `step 5: 0.800 / 0.806`, `step 20: 0.875 / 0.858`, beating `random_adam` at step 1–5. |
| **Run 4** | Ablation: `Co-SDF` eval-only step schedule (`epoch = step + 1`) | Re-evaluated Run 3 checkpoint with `hinge = 1→10→100` over eval steps `1..20` | Confirmed train/eval mismatch breaks early steps (`0.005 × 1.0` too small; `step 1–5` flat at `acc 0.718` until jumping at `step 10` when `hinge=100` activates). |
| **Run 5** | Ablation: `Co-SDF` smaller `inner_lr` (`0.001`) | Same as Run 3, `cosdf inner_lr=1e-3` | Reduced `random` oscillation, but too conservative for 5-step MAML (`step 5: 0.764 / 0.792`, `eikonal 0.94`, output range shrunk to `[-0.02, 0.07]`). Kept `5e-3`. |
| **Run 6** | Epoch-based meta-training (`200 epochs`), matching `fit_fields` | `epochs=200` (~12,600 outer steps), `hinge_weight_steps` at epoch `1 / 5 / 10`, `val` evaluated at final epoch | **Best overall results.** Proper 10-epoch warmup (~570 steps) smoothed `Co-SDF` free space and boosted `Co-SDF` to **`step 3: 0.856 / 0.868`, `step 5: 0.881 / 0.825`, `step 20: 0.907`** (`eikonal 0.668`). `MLP` reached `step 5: 0.798 / 0.923`; `SIREN` best val at epoch 5 (`step 5: 0.792 / 0.930`). |

---

## 3. Planned Next Experiments
- **Meta-SGD (`learn_inner_lr`):** Per-parameter learnable inner learning rates to remove `Co-SDF`'s step 3→5 accuracy dip and close the step-20 accuracy gap against `random_adam`.
- **Inner-step hinge scheduling:** Apply `hinge_weight_steps` directly inside the `k` inner steps rather than only across outer epochs.
