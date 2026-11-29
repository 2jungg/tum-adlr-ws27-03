# TODO list

## Generating Scenes and Data
- [ ] Create a single exemplary 2-DoF scene

## Adapting the Co-SDF Architecture
- [ ] Create a simple MLP training loop

## Meta-learning
- [ ] Parallelize meta-batch execution with `torch.vmap` to reduce training time
- [ ] Implement validation loop (`val.pt`) and best checkpoint saving
- [ ] Fix SIREN + MAML divergence (`inner_lr` / inner gradient clipping)
- [ ] Extend MAML to Meta-SGD (per-parameter inner learning rates) and evaluate on Co-SDF

## Benchmarking & Evaluating
- [ ] Compare MAML, FOMAML, and Meta-SGD across MLP, SIREN, and Co-SDF