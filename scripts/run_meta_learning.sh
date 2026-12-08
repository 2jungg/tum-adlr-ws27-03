{
  uv run python -u scripts/write_default_configs.py
  if [[ ! -f data/scenes/train.pt || ! -f data/scenes/val.pt || ! -f data/scenes/eval.pt ]]; then
    uv run python -u scripts/build_dataset.py
  fi

  for name in mlp siren cosdf cosdf_no_inner_eikonal; do
    echo "=== $name ==="
    if uv run python -u scripts/meta_train.py --config "configs/meta_${name}.yaml" --device cuda; then
      uv run python -u scripts/meta_eval.py \
        --checkpoint "checkpoints/meta_${name}.pt" \
        --device cuda \
        --steps 20 \
        --save-dir "plots/meta_eval_${name}" \
        --no-show || echo "eval failed: $name"
    else
      echo "train failed: $name"
    fi
  done
} 2>&1 | tee run_meta_all.log; tar -czf results.tar.gz checkpoints plots run_meta_all.log 2>/dev/null; sudo shutdown -h now