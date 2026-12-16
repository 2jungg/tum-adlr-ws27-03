"""Render per-scene workspace+GT and 3xN (method x step) adaptation grids for eval scenes."""

import argparse
import copy
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import Tensor
from torch.func import functional_call

from metacosdf.fields import NeuralField, embedding_size, evaluate_on_grid
from metacosdf.losses import LossConfig, field_loss
from metacosdf.meta_training import MetaTrainingConfig, adapt
from metacosdf.metrics import field_metrics
from metacosdf.modules import ModuleConfig
from metacosdf.robot import PlanarArm
from metacosdf.scene_generator.scene import Scene
from metacosdf.training import TrainingConfig
from metacosdf.visualization import (
    SceneVisualizationConfig,
    plot_cspace,
    plot_workspace,
    save_figures,
)

ROOT = Path(__file__).parent.parent


def _evaluate_params_on_grid(
    field: NeuralField, params: dict[str, Tensor], device: str
) -> Tensor:
    def _forward(q: Tensor) -> Tensor:
        return functional_call(field, params, (q,))

    return evaluate_on_grid(_forward, device=device)


def _sgd_grids_at_steps(
    field: NeuralField,
    q_ctx: Tensor,
    y_ctx: Tensor,
    loss_config: LossConfig,
    plot_steps: list[int],
    inner_lr: float,
    epoch: int | None,
    inner_max_grad_norm: float | None,
    device: str,
) -> dict[int, Tensor]:
    params = {
        name: param.detach().clone().requires_grad_(True)
        for name, param in field.named_parameters()
    }
    wanted = set(plot_steps)
    max_step = max(plot_steps)
    grids: dict[int, Tensor] = {}

    for step in range(max_step + 1):
        if step in wanted:
            grids[step] = _evaluate_params_on_grid(field, params, device)
        if step < max_step:
            params = adapt(
                field,
                params,
                q_ctx,
                y_ctx,
                loss_config,
                inner_loops=1,
                inner_lr=inner_lr,
                epoch=step + 1 if epoch is None else epoch,
                create_graph=False,
                inner_max_grad_norm=inner_max_grad_norm,
            )
    return grids


def _adam_grids_at_steps(
    field: NeuralField,
    q_ctx: Tensor,
    y_ctx: Tensor,
    loss_config: LossConfig,
    plot_steps: list[int],
    adam_lr: float,
    epoch: int | None,
    device: str,
) -> dict[int, Tensor]:
    model = copy.deepcopy(field).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=adam_lr)
    wanted = set(plot_steps)
    max_step = max(plot_steps)
    grids: dict[int, Tensor] = {}

    for step in range(max_step + 1):
        if step in wanted:
            grids[step] = evaluate_on_grid(model, device=device)
        if step < max_step:
            step_epoch = step + 1 if epoch is None else epoch
            loss, _ = field_loss(model, q_ctx, y_ctx, loss_config, epoch=step_epoch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return grids


def _plot_workspace_and_gt(
    scene: Scene, ground_truth: Tensor, vis_config: SceneVisualizationConfig
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
    plot_workspace(
        scene,
        ax=axes[0],
        title="workspace and the arm's reach (dashed)",
        config=vis_config,
    )
    plot_cspace(
        ground_truth,
        ax=axes[1],
        title="ground-truth C-space SDF [rad]",
        config=vis_config,
    )
    fig.tight_layout()
    return fig


def _plot_steps_grid(
    method_grids: dict[str, dict[int, Tensor]],
    plot_steps: list[int],
    ground_truth: Tensor,
    vis_config: SceneVisualizationConfig,
) -> plt.Figure:
    methods = list(method_grids)
    n_rows, n_cols = len(methods), len(plot_steps)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.6 * n_cols, 4.2 * n_rows), squeeze=False
    )
    for row, method in enumerate(methods):
        for col, step in enumerate(plot_steps):
            pred = method_grids[method][step]
            metrics = field_metrics(pred, ground_truth)
            title = (
                f"{method} step {step} "
                f"(Sp {metrics['spearman']:.3f}, Acc {metrics['accuracy']:.3f})"
            )
            plot_cspace(
                pred,
                ax=axes[row, col],
                boundary=ground_truth,
                title=title,
                config=vis_config,
            )
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "results" / "results_6" / "checkpoints" / "meta_cosdf.pt",
        help="path to a checkpoint saved by scripts/meta_train.py",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "scenes" / "eval.pt",
        help="path to the eval dataset split (must contain scene metadata)",
    )
    parser.add_argument(
        "--plot-steps",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10, 20],
        help="adaptation steps to show as columns in the 3xN grid",
    )
    parser.add_argument(
        "--scene-indices",
        type=int,
        nargs="+",
        default=None,
        help="optional subset of scene indices to render (default: all scenes in --dataset)",
    )
    parser.add_argument(
        "--adam-lr",
        type=float,
        default=TrainingConfig().learning_rate,
        help="learning rate for the random_adam baseline",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed for context sampling")
    parser.add_argument(
        "--device", default="cpu", help='device to evaluate on, "cpu" or "cuda"'
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="output directory (default: plots/visualize_meta_steps/<ckpt_stem>)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="save plots without calling plt.show()",
    )
    args = parser.parse_args()

    save_dir = args.save_dir or (ROOT / "plots" / Path(__file__).stem / args.checkpoint.stem)
    plot_steps = sorted(set(args.plot_steps))

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    ckpt_cfg = ckpt["config"]
    robot = PlanarArm.from_dict(ckpt_cfg["robot"])
    module_config = ModuleConfig.from_dict(ckpt_cfg[ModuleConfig.key()])
    loss_config = LossConfig.from_dict(ckpt_cfg[LossConfig.key()])
    meta_config = MetaTrainingConfig.from_dict(ckpt_cfg[MetaTrainingConfig.key()])

    meta_field = NeuralField(robot, module_config.create_module(embedding_size(robot)))
    meta_field.load_state_dict(ckpt["state_dict"])
    meta_field.to(args.device)

    torch.manual_seed(args.seed)
    random_field = NeuralField(robot, module_config.create_module(embedding_size(robot)))
    random_field.to(args.device)

    vis_config = SceneVisualizationConfig.from_yaml(
        ROOT / "configs" / "scene_visualization.yaml"
    )
    scenes = torch.load(args.dataset)["scenes"]
    target_indices = (
        list(range(len(scenes))) if args.scene_indices is None else args.scene_indices
    )
    rng = torch.Generator().manual_seed(args.seed)

    last_figs: list[plt.Figure] = []
    for idx, entry in enumerate(scenes):
        q, y = entry["train_q"].to(args.device), entry["train_y"].to(args.device)
        ctx_idx = torch.randperm(len(q), generator=rng)[: meta_config.context_size].to(
            args.device
        )
        if idx not in target_indices:
            continue

        scene = Scene.from_dict(entry["metadata"])
        ground_truth = scene.cspace_sdf()
        q_ctx, y_ctx = q[ctx_idx], y[ctx_idx]
        eval_epoch = None if meta_config.schedule_inner_step else meta_config.epochs

        method_grids = {
            "maml": _sgd_grids_at_steps(
                meta_field,
                q_ctx,
                y_ctx,
                loss_config,
                plot_steps,
                meta_config.inner_lr,
                eval_epoch,
                meta_config.inner_max_grad_norm,
                args.device,
            ),
            "random": _sgd_grids_at_steps(
                random_field,
                q_ctx,
                y_ctx,
                loss_config,
                plot_steps,
                meta_config.inner_lr,
                eval_epoch,
                meta_config.inner_max_grad_norm,
                args.device,
            ),
            "random_adam": _adam_grids_at_steps(
                random_field,
                q_ctx,
                y_ctx,
                loss_config,
                plot_steps,
                args.adam_lr,
                eval_epoch,
                args.device,
            ),
        }

        gt_fig = _plot_workspace_and_gt(scene, ground_truth, vis_config)
        grid_fig = _plot_steps_grid(method_grids, plot_steps, ground_truth, vis_config)
        save_figures(
            {f"scene_{idx:02d}_gt": gt_fig, f"scene_{idx:02d}_steps": grid_fig},
            save_dir,
        )
        if len(target_indices) > 1 or args.no_show:
            plt.close(gt_fig)
            plt.close(grid_fig)
        else:
            last_figs = [gt_fig, grid_fig]
        print(f"Saved scene {idx:02d} -> {save_dir}")

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if last_figs and not args.no_show and has_display:
        plt.show()
