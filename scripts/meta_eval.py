"""Evaluate a meta-trained initialization on unseen eval scenes step by step."""

import argparse
import copy
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
from metacosdf.visualization import SceneVisualizationConfig, plot_overview, save_figures

ROOT = Path(__file__).parent.parent


def _evaluate_params_on_grid(
    field: NeuralField, params: dict[str, Tensor], device: str
) -> Tensor:
    def _forward(q: Tensor) -> Tensor:
        return functional_call(field, params, (q,))

    return evaluate_on_grid(_forward, device=device)


def _adapt_sgd_trajectory(
    field: NeuralField,
    q_ctx: Tensor,
    y_ctx: Tensor,
    ground_truth: Tensor,
    loss_config: LossConfig,
    steps: int,
    inner_lr: float,
    device: str,
    epoch: int | None = 1,
    inner_max_grad_norm: float | None = None,
) -> tuple[list[dict[str, float]], dict[int, Tensor]]:
    params = {
        name: param.detach().clone().requires_grad_(True)
        for name, param in field.named_parameters()
    }
    per_step: list[dict[str, float]] = []
    grids: dict[int, Tensor] = {}
    elapsed = 0.0

    for step in range(steps + 1):
        pred = _evaluate_params_on_grid(field, params, device)
        metrics = {**field_metrics(pred, ground_truth), "seconds": elapsed}
        per_step.append(metrics)
        grids[step] = pred
        if step < steps:
            start = time.perf_counter()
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
            elapsed += time.perf_counter() - start
    return per_step, grids


def _adapt_adam_trajectory(
    field: NeuralField,
    q_ctx: Tensor,
    y_ctx: Tensor,
    ground_truth: Tensor,
    loss_config: LossConfig,
    steps: int,
    adam_lr: float,
    device: str,
    epoch: int | None = 1,
) -> tuple[list[dict[str, float]], dict[int, Tensor]]:
    model = copy.deepcopy(field).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=adam_lr)
    per_step: list[dict[str, float]] = []
    grids: dict[int, Tensor] = {}
    elapsed = 0.0

    for step in range(steps + 1):
        pred = evaluate_on_grid(model, device=device)
        metrics = {**field_metrics(pred, ground_truth), "seconds": elapsed}
        per_step.append(metrics)
        grids[step] = pred
        if step < steps:
            start = time.perf_counter()
            step_epoch = step + 1 if epoch is None else epoch
            loss, _ = field_loss(model, q_ctx, y_ctx, loss_config, epoch=step_epoch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            elapsed += time.perf_counter() - start
    return per_step, grids


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "meta_mlp.pt",
        help="path to a checkpoint saved by scripts/meta_train.py",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "scenes" / "eval.pt",
        help="path to the eval dataset split (must contain scene metadata)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=20,
        help="number of adaptation steps to evaluate",
    )
    parser.add_argument(
        "--adam-lr",
        type=float,
        default=TrainingConfig().learning_rate,
        help="learning rate for the random_adam baseline",
    )
    parser.add_argument(
        "--scene-index",
        type=int,
        default=0,
        help="index of the eval scene to render in overview.png",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed for context sampling")
    parser.add_argument(
        "--device", default="cpu", help='device to evaluate on, "cpu" or "cuda"'
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=ROOT / "plots" / Path(__file__).stem,
        help="directory where evaluation plots are saved",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="save plots without calling plt.show()",
    )
    args = parser.parse_args()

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

    scenes = torch.load(args.dataset)["scenes"]
    rng = torch.Generator().manual_seed(args.seed)

    methods = ("maml", "random", "random_adam")
    results: dict[str, list[list[dict[str, float]]]] = {name: [] for name in methods}
    overview_scene: Scene | None = None
    overview_gt: Tensor | None = None
    overview_grids: dict[str, dict[int, Tensor]] = {}

    for idx, entry in enumerate(scenes):
        scene = Scene.from_dict(entry["metadata"])
        ground_truth = scene.cspace_sdf()
        q, y = entry["train_q"].to(args.device), entry["train_y"].to(args.device)
        ctx_idx = torch.randperm(len(q), generator=rng)[: meta_config.context_size].to(
            args.device
        )
        q_ctx, y_ctx = q[ctx_idx], y[ctx_idx]

        eval_epoch = None if meta_config.schedule_inner_step else meta_config.epochs
        runs = {
            "maml": _adapt_sgd_trajectory(
                meta_field,
                q_ctx,
                y_ctx,
                ground_truth,
                loss_config,
                args.steps,
                meta_config.inner_lr,
                args.device,
                epoch=eval_epoch,
                inner_max_grad_norm=meta_config.inner_max_grad_norm,
            ),
            "random": _adapt_sgd_trajectory(
                random_field,
                q_ctx,
                y_ctx,
                ground_truth,
                loss_config,
                args.steps,
                meta_config.inner_lr,
                args.device,
                epoch=eval_epoch,
                inner_max_grad_norm=meta_config.inner_max_grad_norm,
            ),
            "random_adam": _adapt_adam_trajectory(
                random_field,
                q_ctx,
                y_ctx,
                ground_truth,
                loss_config,
                args.steps,
                args.adam_lr,
                args.device,
                epoch=eval_epoch,
            ),
        }
        for name, (traj, grids) in runs.items():
            results[name].append(traj)
            if idx == args.scene_index:
                overview_scene = scene
                overview_gt = ground_truth
                overview_grids[name] = grids

    report_steps = sorted(
        {0, 1, 3, meta_config.inner_loops, args.steps} & set(range(args.steps + 1))
    )
    print(
        f"Evaluated {len(scenes)} scenes "
        f"({args.checkpoint.stem}, context={meta_config.context_size}, adam_lr={args.adam_lr})"
    )
    print(
        f"{'method':12s} {'step':>5s} {'spearman':>10s} {'accuracy':>10s} "
        f"{'fnr':>10s} {'fpr':>10s} {'ms':>8s}"
    )
    mean_curves: dict[str, dict[str, list[float]]] = {}
    for name, trajs in results.items():
        mean_curves[name] = {
            key: [
                float(np.mean([traj[step][key] for traj in trajs]))
                for step in range(args.steps + 1)
            ]
            for key in ("spearman", "accuracy", "fnr", "fpr", "seconds")
        }
        for step in report_steps:
            c = mean_curves[name]
            print(
                f"{name:12s} {step:5d} "
                f"{c['spearman'][step]:10.3f} {c['accuracy'][step]:10.3f} "
                f"{c['fnr'][step]:10.3f} {c['fpr'][step]:10.3f} "
                f"{c['seconds'][step] * 1000:8.1f}"
            )

    steps_axis = list(range(args.steps + 1))
    convergence, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for ax, metric_name in zip(axes, ("spearman", "accuracy"), strict=True):
        for name in methods:
            ax.plot(
                steps_axis,
                mean_curves[name][metric_name],
                marker="o",
                markersize=3,
                label=name,
            )
        ax.axvline(
            meta_config.inner_loops,
            color="gray",
            linestyle="--",
            linewidth=1,
            label=f"train k={meta_config.inner_loops}",
        )
        ax.set(
            title=f"Mean {metric_name} ({len(scenes)} eval scenes)",
            xlabel="adaptation step",
            ylabel=metric_name,
        )
        ax.legend()
    convergence.tight_layout()

    figures: dict[str, plt.Figure] = {"convergence": convergence}
    if overview_scene is not None and overview_gt is not None:
        vis_config = SceneVisualizationConfig.from_yaml(
            ROOT / "configs" / "scene_visualization.yaml"
        )
        k = min(meta_config.inner_loops, args.steps)
        fields_to_plot = {
            f"{name} step {step} "
            f"(Sp {results[name][args.scene_index][step]['spearman']:.3f})": (
                overview_grids[name][step]
            )
            for name, step in (
                ("maml", 0),
                ("maml", 1),
                ("maml", k),
                ("random", k),
                ("random_adam", k),
            )
        }
        figures["overview"] = plot_overview(
            overview_scene, overview_gt, fields=fields_to_plot, config=vis_config
        )

    save_figures(figures, args.save_dir)
    print(f"Saved plots to {args.save_dir}")
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if not args.no_show and has_display:
        plt.show()
