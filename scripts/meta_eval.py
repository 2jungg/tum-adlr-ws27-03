"""Evaluate a meta-trained initialization on unseen eval scenes step by step.

Compare one or several initializations on the same context labels.
Save:
(convergence.png, overview.png, results.json)
"""

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor
from torch.func import functional_call

from metacosdf.adaptation import AdaptationConfig, adapt
from metacosdf.fields import NeuralField, embedding_size, evaluate_on_grid
from metacosdf.losses import LossConfig
from metacosdf.metrics import field_metrics
from metacosdf.modules import ModuleConfig
from metacosdf.robot import PlanarArm
from metacosdf.scene_generator.scene import Scene
from metacosdf.training import TrainingConfig
from metacosdf.visualization import SceneVisualizationConfig, plot_overview, save_figures

ROOT = Path(__file__).parent.parent


def _load_checkpoint(path: Path, device: str) -> tuple[NeuralField, dict[str, Any]]:
    """checkpoint from scripts/meta_train.py -> field with the best weights + the config dict"""
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint["config"]
    robot = PlanarArm.from_dict(config["robot"])
    module_config = ModuleConfig.from_dict(config[ModuleConfig.key()])
    field = NeuralField(robot, module_config.create_module(embedding_size(robot)))
    field.load_state_dict(checkpoint["state_dict"])
    return field.to(device), config


def _evaluate_params_on_grid(
    field: NeuralField, params: dict[str, Tensor], device: str
) -> Tensor:
    def _forward(q: Tensor) -> Tensor:
        return functional_call(field, params, (q,))

    return evaluate_on_grid(_forward, device=device, dof=field.robot.dof)


def _adapt_sgd_trajectory(
    field: NeuralField,
    q_ctx: Tensor,
    y_ctx: Tensor,
    ground_truth: Tensor,
    loss_config: LossConfig,
    steps: int,
    learning_rate: float,
    device: str,
    epoch: int = 1,
    max_grad_norm: float | None = None,
) -> tuple[list[dict[str, float]], dict[int, Tensor]]:
    field_loss = loss_config.make_loss_fn()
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
                [(q_ctx, y_ctx)],
                field_loss,
                epoch=epoch,
                learning_rate=learning_rate,
                max_grad_norm=max_grad_norm,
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
    epoch: int = 1,
) -> tuple[list[dict[str, float]], dict[int, Tensor]]:
    model = copy.deepcopy(field).to(device)
    field_loss = loss_config.make_loss_fn()
    optimizer = torch.optim.Adam(model.parameters(), lr=adam_lr)
    per_step: list[dict[str, float]] = []
    grids: dict[int, Tensor] = {}
    elapsed = 0.0

    for step in range(steps + 1):
        pred = evaluate_on_grid(model, device=device, dof=field.robot.dof)
        metrics = {**field_metrics(pred, ground_truth), "seconds": elapsed}
        per_step.append(metrics)
        grids[step] = pred
        if step < steps:
            start = time.perf_counter()
            loss, _ = field_loss(model, q_ctx, y_ctx, epoch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            elapsed += time.perf_counter() - start
    return per_step, grids


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        default=[ROOT / "checkpoints" / "meta_mlp.pt"],
        help="one or more paths to checkpoints saved by scripts/meta_train.py, sharing the "
        "same robot, module, loss and adaptation configs; the curves are named after the files",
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

    names = [path.stem for path in args.checkpoints]
    if len(set(names)) < len(names):
        parser.error(f"the checkpoints need different file names, got {names}")
    meta_fields: dict[str, NeuralField] = {}
    ckpt_cfgs: dict[str, dict[str, Any]] = {}
    for name, path in zip(names, args.checkpoints, strict=True):
        meta_fields[name], ckpt_cfgs[name] = _load_checkpoint(path, args.device)
    ckpt_cfg = ckpt_cfgs[names[0]]
    for name in names[1:]:
        for key in ("robot", ModuleConfig.key(), LossConfig.key(), AdaptationConfig.key()):
            if ckpt_cfgs[name][key] != ckpt_cfg[key]:
                parser.error(f"{name} and {names[0]} differ in their {key} config")

    robot = PlanarArm.from_dict(ckpt_cfg["robot"])
    module_config = ModuleConfig.from_dict(ckpt_cfg[ModuleConfig.key()])
    loss_config = LossConfig.from_dict(ckpt_cfg[LossConfig.key()])
    adaptation_config = AdaptationConfig.from_dict(ckpt_cfg[AdaptationConfig.key()])
    adaptation_loss_config = adaptation_config.loss or loss_config
    epochs = {
        name: TrainingConfig.from_dict(cfg[TrainingConfig.key()]).epochs
        for name, cfg in ckpt_cfgs.items()
    }

    torch.manual_seed(args.seed)
    random_field = NeuralField(robot, module_config.create_module(embedding_size(robot)))
    random_field.to(args.device)

    scenes = torch.load(args.dataset)["scenes"]
    rng = torch.Generator().manual_seed(args.seed)

    sgd_fields = {**meta_fields, "random": random_field}
    epochs["random"] = epochs["random_adam"] = epochs[names[0]]
    methods = (*sgd_fields, "random_adam")
    results: dict[str, list[list[dict[str, float]]]] = {name: [] for name in methods}
    overview_scene: Scene | None = None
    overview_gt: Tensor | None = None
    overview_grids: dict[str, dict[int, Tensor]] = {}

    for idx, entry in enumerate(scenes):
        scene = Scene.from_dict(entry["metadata"])
        ground_truth = scene.cspace_sdf()
        q, y = entry["train_q"].to(args.device), entry["train_y"].to(args.device)
        ctx_idx = torch.randperm(len(q), generator=rng)[: adaptation_config.context_size].to(
            args.device
        )
        q_ctx, y_ctx = q[ctx_idx], y[ctx_idx]

        runs = {
            name: _adapt_sgd_trajectory(
                field,
                q_ctx,
                y_ctx,
                ground_truth,
                adaptation_loss_config,
                args.steps,
                adaptation_config.learning_rate,
                args.device,
                epoch=epochs[name],
                max_grad_norm=adaptation_config.max_grad_norm,
            )
            for name, field in sgd_fields.items()
        }
        runs["random_adam"] = _adapt_adam_trajectory(
            random_field,
            q_ctx,
            y_ctx,
            ground_truth,
            adaptation_loss_config,
            args.steps,
            args.adam_lr,
            args.device,
            epoch=epochs["random_adam"],
        )
        for name, (traj, grids) in runs.items():
            results[name].append(traj)
            if idx == args.scene_index:
                overview_scene = scene
                overview_gt = ground_truth
                overview_grids[name] = grids

    report_steps = sorted(
        {0, 1, 3, adaptation_config.steps, args.steps} & set(range(args.steps + 1))
    )
    print(
        f"Evaluated {len(scenes)} scenes "
        f"({', '.join(names)}, context={adaptation_config.context_size}, "
        f"adam_lr={args.adam_lr})"
    )
    width = max(len(name) for name in methods)
    print(
        f"{'method':{width}s} {'step':>5s} {'spearman':>10s} {'accuracy':>10s} "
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
                f"{name:{width}s} {step:5d} "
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
            adaptation_config.steps,
            color="gray",
            linestyle="--",
            linewidth=1,
            label=f"validation k={adaptation_config.steps}",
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
        k = min(adaptation_config.steps, args.steps)
        fields_to_plot = {
            f"{name} step {step} "
            f"(Sp {results[name][args.scene_index][step]['spearman']:.3f})": (
                overview_grids[name][step]
            )
            for name, step in (
                *((name, step) for name in names for step in (0, k)),
                ("random", k),
                ("random_adam", k),
            )
        }
        figures["overview"] = plot_overview(
            overview_scene, overview_gt, fields=fields_to_plot, config=vis_config
        )

    save_figures(figures, args.save_dir)
    with open(args.save_dir / "results.json", "w") as f:
        json.dump(
            {
                "checkpoints": {
                    name: str(path) for name, path in zip(names, args.checkpoints, strict=True)
                },
                "dataset": str(args.dataset),
                "seed": args.seed,
                "adam_lr": args.adam_lr,
                AdaptationConfig.key(): adaptation_config.to_dict(),
                # method -> scene -> adaptation step -> metrics
                "results": results,
            },
            f,
        )
    print(f"Saved plots and results to {args.save_dir}")
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if not args.no_show and has_display:
        plt.show()
