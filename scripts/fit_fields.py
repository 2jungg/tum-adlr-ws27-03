"""Fit configured fields to a scene and compare their output, metrics and training curves."""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

from metacosdf.fields import NeuralField, embedding_size, evaluate_on_grid
from metacosdf.losses import LossConfig
from metacosdf.metrics import field_metrics
from metacosdf.modules import ModuleConfig
from metacosdf.scene_generator.scene import SamplingConfig, Scene
from metacosdf.training import TrainingConfig, train
from metacosdf.visualization import (
    SceneVisualizationConfig,
    plot_overview,
    plot_samples,
    save_figures,
)

ROOT = Path(__file__).parent.parent
DEFAULT_CONFIGS = [
    ROOT / "configs" / name
    for name in ("fit_mlp_no_eikonal.yaml", "fit_mlp.yaml", "fit_siren.yaml", "fit_cosdf.yaml")
]
# C-space grid resolution for the number of joints
GRID_RESOLUTIONS = {2: 256, 3: 64}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=DEFAULT_CONFIGS,
        help="one or more paths to config files defining the fields' hyperparameters",
    )
    scene_source = parser.add_mutually_exclusive_group()
    scene_source.add_argument(
        "--scene",
        type=Path,
        default=ROOT / "configs" / "cluttered_scene.yaml",
        help="path to a config file defining the scene to learn the representation for",
    )
    scene_source.add_argument(
        "--dataset",
        type=Path,
        help="path to a dataset file defining the training dataset with scene information",
    )
    parser.add_argument(
        "--scene-index",
        type=int,
        default=0,
        help="the index of the scene to be learned in the dataset, "
        "applicable when --dataset is used",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="the random seed for the data sampling and weight initialization",
    )
    parser.add_argument("--device", default="cpu", help='device to train on, "cpu" or "cuda"')
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=ROOT / "plots" / Path(__file__).stem,
        help="path to the directory where outputs should be saved",
    )
    args = parser.parse_args()

    # Derive the seeds independently
    data_seed, init_seed, batch_order_seed = (
        np.random.SeedSequence(args.seed).generate_state(3).tolist()
    )
    torch.manual_seed(data_seed)
    if args.dataset is None:
        scene = Scene.from_yaml(args.scene)
        q, labels = scene.sample_configurations(SamplingConfig())
    else:
        entry = torch.load(args.dataset)["scenes"][args.scene_index]
        scene = Scene.from_dict(entry["metadata"])
        q, labels = entry["train_q"], entry["train_y"]
    print(f"{len(q)} samples, {(labels < 0).float().mean():.1%} in collision")
    resolution = GRID_RESOLUTIONS[scene.robot.dof]
    ground_truth = scene.cspace_sdf(resolution)
    visualization_config = SceneVisualizationConfig.from_yaml(
        ROOT / "configs" / "scene_visualization.yaml"
    )

    predictions: dict[str, Tensor] = {}
    histories: dict[str, list[dict[str, float]]] = {}
    metrics: dict[str, dict[str, float]] = {}
    for path in args.configs:
        name = path.stem
        module_config = ModuleConfig.from_yaml(path)
        loss_config = LossConfig.from_yaml(path)
        training_config = TrainingConfig.from_yaml(path)
        print(f"\n{name}: {module_config}, {loss_config}")
        # reseeded so that a field's initialization does not depend on the configs before it
        torch.manual_seed(init_seed)
        network = module_config.create_module(embedding_size(scene.robot))
        field = NeuralField(scene.robot, network)
        start = time.perf_counter()
        histories[name] = train(
            field,
            q,
            labels,
            loss_config,
            training_config,
            seed=batch_order_seed,
            device=args.device,
        )
        seconds = time.perf_counter() - start
        predictions[name] = evaluate_on_grid(
            field, resolution, device=args.device, dof=scene.robot.dof
        )
        metrics[name] = {**field_metrics(predictions[name], ground_truth), "seconds": seconds}

    columns = list(next(iter(metrics.values())))
    print("\n" + " " * 20 + "".join(f"{column:>10s}" for column in columns))
    for name, values in metrics.items():
        print(f"{name:20s}" + "".join(f"{values[column]:10.3f}" for column in columns))

    show_cspace = scene.robot.dof == 2
    figures: dict[str, plt.Figure] = {}
    if show_cspace:
        figures["overview"] = plot_overview(
            scene,
            ground_truth,
            fields={
                f"{name}, Spearman {metrics[name]['spearman']:.3f}": prediction
                for name, prediction in predictions.items()
            },
            config=visualization_config,
        )
    n_data_panels = 1 if show_cspace else 0
    n_panels = n_data_panels + len(histories)
    training, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.6), squeeze=False)
    if show_cspace:
        plot_samples(
            q,
            labels,
            ax=axes[0, 0],
            ground_truth=ground_truth,
            title="training data",
            config=visualization_config,
        )
    for ax, (name, history) in zip(axes[0, n_data_panels:], histories.items(), strict=True):
        epochs = range(1, len(history) + 1)
        for term in history[0]:
            ax.plot(epochs, [epoch_terms[term] for epoch_terms in history], label=term)
        ax.set(title=name, xlabel="epoch", ylabel="mean over the epoch")
        ax.legend()
    training.tight_layout()
    figures["training"] = training
    save_figures(figures, args.save_dir)
    plt.show()
