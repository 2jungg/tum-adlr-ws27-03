"""Visualize the scene, its workspace and C-space SDFs."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from metacosdf.scene_generator.generator import SceneGeneratorConfig, create_random_scene
from metacosdf.scene_generator.scene import SamplingConfig, Scene, cspace_grid
from metacosdf.visualization import (
    SceneVisualizationConfig,
    plot_cspace,
    plot_samples,
    plot_workspace,
    save_figures,
)

ROOT = Path(__file__).parent.parent
# C-space ground truth grid resolution for the number of joints
GRID_RESOLUTIONS = {2: 256, 3: 64}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    scene_source = parser.add_mutually_exclusive_group()
    scene_source.add_argument(
        "--scene",
        type=Path,
        default=ROOT / "configs" / "default_scene.yaml",
        help="path to the scene to be visualized",
    )
    scene_source.add_argument(
        "--random",
        action="store_true",
        help="visualize a randomly generated scene instead of --scene",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="the random seed for the scene generation, the poses and the data sampling",
    )
    parser.add_argument(
        "--bisection-steps",
        type=int,
        default=SamplingConfig().bisection_steps,
        help="define the number of bisection steps used",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=ROOT / "plots" / Path(__file__).stem,
        help="path to a directory to save the diagrams",
    )
    args = parser.parse_args()

    # Derive the seeds independently
    scene_seed, pose_seed, sample_seed = (
        np.random.SeedSequence(args.seed).generate_state(3).tolist()
    )
    if args.random:
        scene = create_random_scene(SceneGeneratorConfig(), np.random.default_rng(scene_seed))
    else:
        scene = Scene.from_yaml(args.scene)
    print(scene.obstacle)
    config = SceneVisualizationConfig.from_yaml(ROOT / "configs" / "scene_visualization.yaml")

    resolution = GRID_RESOLUTIONS[scene.robot.dof]
    grid = cspace_grid(resolution, dof=scene.robot.dof)  # (res, ..., res, n)
    ground_truth = scene.cspace_sdf(resolution)  # (res, ..., res), radians
    print(f"{(ground_truth < 0).float().mean():.1%} of the C-space in collision")

    # Illustrate the correspondence between workspace and C-space with example poses
    # Two poses are sampled to be in collision and two to be free
    torch.manual_seed(pose_seed)
    candidates = torch.rand(1000, scene.robot.dof) * math.tau  # (1000, n)
    candidate_labels = scene.collision_labels(candidates)  # (1000,)
    poses = torch.cat(
        [candidates[candidate_labels > 0][:2], candidates[candidate_labels < 0][:2]]
    )  # (4, n)

    torch.manual_seed(sample_seed)
    q_samples, y_samples = scene.sample_configurations(
        SamplingConfig(bisection_steps=args.bisection_steps)
    )

    fig, axes = plt.subplots(2, 3, figsize=(5.2 * 3, 4.6 * 2))
    plot_workspace(
        scene,
        ax=axes[0, 0],
        qs=poses,
        title="workspace, poses and the arm's reach (dashed)",
        config=config,
    )
    plot_workspace(
        scene,
        ax=axes[0, 1],
        qs=poses,
        show_sdf=True,
        title="workspace SDF, iso-lines every 0.5",
        config=config,
    )
    if scene.robot.dof == 2:
        # C-space: the ground-truth SDF and the two fields it is built from
        # All three share the same zero level set, so every solid black line must lie
        # on the dashed ground-truth boundary
        plot_cspace(
            ground_truth,
            ax=axes[0, 2],
            qs=poses,
            title="ground-truth C-space SDF [rad]",
            config=config,
        )
        plot_cspace(
            scene.collision_labels(grid),
            ax=axes[1, 0],
            boundary=ground_truth,
            qs=poses,
            title="collision labels y(q)",
            config=config,
        )
        plot_cspace(
            scene.clearance(grid),
            ax=axes[1, 1],
            boundary=ground_truth,
            qs=poses,
            title="clearance c(q) [workspace units]",
            config=config,
        )
        plot_samples(
            q_samples, y_samples, ax=axes[1, 2], ground_truth=ground_truth, config=config
        )
    else:
        for ax in [axes[0, 2], *axes[1]]:
            ax.axis("off")
    fig.tight_layout()
    save_figures({"scene": fig}, args.save_dir)
    plt.show()
