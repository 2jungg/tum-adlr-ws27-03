# Meta-Learning Design & Tuning Notes

Notes on open issues and hyperparameter tuning ideas to revisit after core pipeline stabilization.

## 1. SIREN + MAML Divergence (`non-finite loss`)
- **Observed issue:** `SIREN` (`omega=30.0`, 4 layers × 256) diverged to `NaN` around outer step 348 with `inner_lr=0.01`, `first_order=False`, `eikonal_weight=0.1`.
- **Root causes:**
  - `omega=30.0` amplifies spatial and higher-order derivatives ($\omega^2, \omega^3$ scaling in Eikonal + 2nd-order MAML; step-1 outer grad norm was ~1,785 for MAML vs ~78 for FOMAML).
  - Weight scales differ sharply across layers (`U(-0.25, 0.25)` in layer 1 vs `U(-0.005, 0.005)` in hidden layers), so a single scalar `inner_lr=0.01` is larger than hidden weight magnitudes.
  - `max_grad_norm` only clips the outer gradient, not inner updates inside `adapt()`.
- **Things to try:**
  - Confirm `configs/meta_siren.yaml` has lowered `inner_lr` (`1e-3` or `5e-4`) after running `write_default_configs.py`.
  - Add differentiable gradient clipping inside `adapt()` (`inner_max_grad_norm`).
  - Test smaller `omega` (`10.0`–`15.0`) since 2-DoF C-space SDF is smoother than natural images and `phi(q)` spans `[-1.5, 1.5]`.
  - Compare `first_order=True` (FOMAML) and Meta-SGD (per-parameter `alpha`).

## 2. Co-SDF (`SLL` + `HKR` + `Eikonal`) Inner / Outer Hyperparameters
- **Observed issue (5,000 outer steps):**
  - Strong Spearman correlation (`0.727` at step 5, `0.812` at step 20 vs random `0.514` / `0.714`),
  - but `step 0~1` had `fpr=1.000` (`accuracy=0.282`), high `fnr` (`0.477` at step 5), and `eikonal` stayed near `0.86`.
- **Root causes & things to try:**
  - **Inner vs. outer `hinge_weight` mismatch:** `adapt()` uses `epoch=1` (`hinge_weight=1.0`), whereas outer loss uses `hinge_weight=100.0` from step 10 onward. Try matching `hinge_weight` (e.g., `10.0` or `100.0` in both inner and outer).
  - **Class imbalance in `kr_term`:** Global batch mean weights free space (~72%) ~2.5× more than collision (~28%), driving up `fnr`. Try per-class balanced KR mean or 50:50 context sampling.
  - **Heterogeneous parameter scales in `SLL`:** `LipschitzLayer.weight`, `bias`, `q` and `NormalizedLinear.weight`, `bias` benefit strongly from **Meta-SGD** (per-parameter `alpha`).
  - **Network depth for few-shot MAML:** Test shallower `SLL` (`hidden_layer_count=4..6`) for faster and easier 5-step adaptation on 2-DoF.
  - **Outer LR schedule:** Consider `CosineAnnealingLR` to reduce late-stage outer loss oscillation.

## 3. Additional Evaluation Ideas
- Test adaptation on uniform (non-boundary) context samples (`data/scenes_no_boundary`) to measure realism without oracle bisection samples.
- Track `FNR` (safety-critical collision misses) alongside `spearman` and `accuracy`.
