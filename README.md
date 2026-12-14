# tum-adlr-ws27-03

## Installation

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create the venv and install everything (uv also fetches the pinned Python):

```bash
uv sync --extra cpu   # or --extra gpu (CUDA, needs NVIDIA driver >= 580)
```

## Usage

```bash
uv run python <script>.py   # run in the venv
uv add <package>            # add a dependency (--dev for dev tools)
```

Always pass `--extra cpu` or `--extra gpu` to `uv sync`, otherwise it removes torch.

## Scripts

- `scripts/visualize_scene.py`: creates diagrams for the workspace and C-space of a single scene
- `scripts/build_dataset.py`: generates the dataset (format: docs/dataset.md)
- `scripts/fit_fields.py`: trains and compares neural fields on a single scene
- `scripts/meta_train.py`: meta-learning or joint training across scenes, saves a checkpoint
- `scripts/meta_eval.py`: compares one or more checkpoints on the eval scenes
- `scripts/run_meta_learning.sh`: the full run on the GCE VM; shuts the machine down at the end
- `scripts/write_default_configs.py`: utility script to keep the predefined yaml configs in sync with the defaults in the dataclasses
