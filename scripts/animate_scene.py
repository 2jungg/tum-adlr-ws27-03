"""Creates gifs visualising the correspondence between the workspace and
the C-space."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from contourpy import contour_generator
from matplotlib.animation import FFMpegWriter
from scipy.interpolate import CubicSpline
from torch import Tensor

from metacosdf.scene_generator.scene import Scene, cspace_grid
from metacosdf.visualization import SceneVisualizationConfig, animate_path

ROOT = Path(__file__).parent.parent
GRID_RESOLUTION = 256
# step size between two frames in rad
STEP = 0.03
FRAMES_PER_SECOND = 25


def _closed_path(waypoints: np.ndarray) -> Tensor:
    """Generate a closed loop path."""
    points = np.concatenate([waypoints, waypoints[:1]])  # (W+1, 2)
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()  # (W,)
    curve = CubicSpline(np.append(0.0, distances), points, bc_type="periodic")
    # constant speed
    dense = curve(np.linspace(0.0, distances[-1], 5000))  # (5000, 2)
    lengths = np.append(0.0, np.linalg.norm(np.diff(dense, axis=0), axis=1).cumsum())  # (5000,)
    n_frames = round(lengths[-1] / STEP)
    frame_lengths = np.linspace(0.0, lengths[-1], n_frames, endpoint=False)  # (T,)
    q = np.stack([np.interp(frame_lengths, lengths, dense[:, k]) for k in range(2)], axis=-1)
    return torch.from_numpy(q).float()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=ROOT / "plots" / Path(__file__).stem,
        help="TODO",
    )
    args = parser.parse_args()

    scene = Scene.from_yaml(ROOT / "configs" / "cspace_demo_scene.yaml")
    config = SceneVisualizationConfig.from_yaml(ROOT / "configs" / "scene_visualization.yaml")
    ground_truth = scene.cspace_sdf(GRID_RESOLUTION)  # (res, res), radians

    # one full rotation of a joint, closed loop on a torus
    turn = torch.linspace(0.0, math.tau, round(math.tau / STEP) + 1)[:-1]  # (T,)

    # waypoints around the far ball, q2 < 0 crosses the seam
    around_far_ball = np.array(
        [
            (1.35, 1.6),
            (1.55, 0.9),
            (1.9, 0.0),
            (2.25, -0.75),
            (2.75, -1.6),
            (3.25, -1.55),
            (3.2, -0.7),
            (2.8, 0.3),
            (2.2, 1.4),
            (1.75, 1.85),
        ]
    )

    # waypoints into the inside of the horseshoe, then the same way back
    into_horseshoe = np.array(
        [(0.2, -0.6), (0.18, 0.6), (0.27, 1.3), (0.48, 1.4), (0.72, 1.0), (0.98, 0.56)]
    )
    into_horseshoe = np.concatenate([into_horseshoe, into_horseshoe[-2:0:-1]])

    # ball outline, where the arm almost touches it; q2 in [-pi, pi)
    grid = cspace_grid(GRID_RESOLUTION, dof=2) - torch.tensor([0.0, math.pi])  # (res, res, 2)
    contours = contour_generator(x=grid[:, 0, 0], y=grid[0, :, 1], z=scene.clearance(grid).T)
    outlines = [np.asarray(line) for line in contours.lines(0.03)]  # (L, 2) each
    far_ball_outline = min(
        outlines, key=lambda line: np.linalg.norm(line.mean(axis=0) - (2.3, 0.0))
    )

    paths = {
        "joint_1_only": torch.stack([turn, torch.full_like(turn, 0.8)], dim=-1),
        "joint_2_only": torch.stack([torch.full_like(turn, 4.37), turn], dim=-1),
        "around_far_ball": _closed_path(around_far_ball),
        "into_horseshoe": _closed_path(into_horseshoe),
        "straight_through": torch.stack([turn, turn - 1.2], dim=-1),
        "along_far_ball": _closed_path(far_ball_outline[:-1]),
    }

    args.save_dir.mkdir(parents=True, exist_ok=True)
    for name, qs in paths.items():
        in_collision = (scene.collision_labels(qs) < 0).float().mean()
        print(f"{name}: {len(qs)} frames, {in_collision:.0%} in collision")
        animation = animate_path(
            scene,
            ground_truth,
            qs,
            show_joint_angles=name in ("joint_1_only", "joint_2_only"),
            config=config,
        )
        animation.save(
            args.save_dir / f"{name}.gif", writer=FFMpegWriter(fps=FRAMES_PER_SECOND), dpi=150
        )
        plt.close("all")
    print(f"animations saved in {args.save_dir}")
