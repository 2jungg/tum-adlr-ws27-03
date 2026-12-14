{
  uv run python -u scripts/write_default_configs.py
  if [[ ! -f data/scenes/train.pt || ! -f data/scenes/val.pt || ! -f data/scenes/eval.pt ]]; then
    uv run python -u scripts/build_dataset.py
  fi

  trained=()
  for name in cosdf cosdf_joint cosdf_no_inner_eikonal cosdf_fomaml; do
    echo "=== $name ==="
    if uv run python -u scripts/meta_train.py --config "configs/meta_${name}.yaml" --device cuda; then
      trained+=("checkpoints/meta_${name}.pt")
      uv run python -u scripts/meta_eval.py \
        --checkpoints "checkpoints/meta_${name}.pt" \
        --device cuda \
        --steps 20 \
        --save-dir "plots/meta_eval_${name}" \
        --no-show || echo "eval failed: $name"
    else
      echo "train failed: $name"
    fi
  done

  echo "=== comparison ==="
  uv run python -u scripts/meta_eval.py \
    --checkpoints "${trained[@]}" \
    --device cuda \
    --steps 20 \
    --save-dir plots/meta_eval_comparison \
    --no-show || echo "comparison failed"
} 2>&1 | tee run_meta_all.log; tar -czf results.tar.gz checkpoints plots run_meta_all.log 2>/dev/null; sudo shutdown -h now