"""Write config files into the config directory, corresponding to the default values of the
config dataclasses and configs for example scenes. Run each time the default values in the
dataclasses change, or a new predefined scene is defined. Overwrites the yaml files, so manual
edits are lost."""

import math
from dataclasses import replace
from pathlib import Path

from metacosdf.adaptation import AdaptationConfig
from metacosdf.config_utils import save_config
from metacosdf.dataset import DatasetConfig
from metacosdf.losses import HKRConfig, LossConfig, MSEConfig
from metacosdf.meta_training import MAMLConfig, MetaLearningConfig
from metacosdf.modules import MLPConfig, ModuleConfig, SIRENConfig, SLLConfig
from metacosdf.robot import PlanarArm
from metacosdf.scene_generator.obstacles import Arc, Box, Circle, Composition, Polygon
from metacosdf.scene_generator.scene import Scene
from metacosdf.training import TrainingConfig
from metacosdf.visualization import SceneVisualizationConfig

if __name__ == "__main__":
    configs_dir = Path(__file__).parent.parent / "configs"

    default_arm = PlanarArm()
    default_circle = Composition(
        elements=(
            # 0.95 from the base: link 1 can hit it
            # -> a full-height vertical band in C-space
            Circle(center=(1.2, 0.5), radius=0.35),
            # 1.16 from the base: only link 2 can reach it
            # -> a curved blob in C-space
            Box(center=(-1.2, 1.1), half_size=(0.3, 0.4), angle=0.5),
        )
    )
    default_scene = Scene(obstacle=default_circle, robot=default_arm)
    default_scene.to_yaml(configs_dir / "default_scene.yaml")

    # all four obstacle types, 58% of the C-space in collision. The arm can reach into the
    # horseshoe and into the bracket's slot -> narrow corridors and isolated free islands
    cluttered_obstacles = Composition(
        elements=(
            # a horseshoe whose opening faces the base
            Arc(
                center=(-0.9, 0.9), radius=0.55, thickness=0.08, aperture=2.2, angle=math.pi / 4
            ),
            # a U-shaped bracket, its slot open towards the base
            Polygon(
                vertices=(
                    (1.0, 0.35),
                    (1.75, 0.35),
                    (1.75, -0.75),
                    (1.0, -0.75),
                    (1.0, -0.47),
                    (1.5, -0.47),
                    (1.5, 0.07),
                    (1.0, 0.07),
                )
            ),
            # 0.56 from the base: link 1 can hit it -> a full-height vertical band in C-space
            Circle(center=(-0.55, -0.5), radius=0.18),
            # at the edge of the reach: only the tip of link 2 gets there
            Box(center=(0.25, -1.65), half_size=(0.28, 0.12), angle=0.4),
        )
    )
    cluttered_scene = Scene(obstacle=cluttered_obstacles, robot=default_arm)
    cluttered_scene.to_yaml(configs_dir / "cluttered_scene.yaml")

    # Define a scene with a 3-dof arm with the same reach 2
    cluttered_scene_3dof = Scene(
        obstacle=cluttered_obstacles, robot=PlanarArm(link_lengths=(2 / 3, 2 / 3, 2 / 3))
    )
    cluttered_scene_3dof.to_yaml(configs_dir / "cluttered_scene_3dof.yaml")

    # the scene for scripts/animate_scene.py
    cspace_demo_obstacles = Composition(
        elements=(
            # near ball
            Circle(center=(-0.2, -0.56), radius=0.15),
            # far ball
            Circle(center=(-1.24, 1.37), radius=0.18),
            # horseshoe
            Arc(center=(0.51, 1.57), radius=0.48, thickness=0.06, aperture=1.9, angle=0.47),
        )
    )
    cspace_demo_scene = Scene(obstacle=cspace_demo_obstacles, robot=default_arm)
    cspace_demo_scene.to_yaml(configs_dir / "cspace_demo_scene.yaml")

    SceneVisualizationConfig().to_yaml(configs_dir / "scene_visualization.yaml")
    DatasetConfig().to_yaml(configs_dir / "dataset.yaml")

    fits = {
        "fit_mlp_no_eikonal.yaml": (
            MLPConfig(),
            MSEConfig(eikonal_weight=0.0),
            TrainingConfig(),
        ),
        "fit_mlp.yaml": (MLPConfig(), MSEConfig(), TrainingConfig()),
        # MSE + Eikonal as in Co-SDF; lr 1e-4 as in SIREN's code (see SIRENConfig.omega)
        "fit_siren.yaml": (SIRENConfig(), MSEConfig(), TrainingConfig(learning_rate=1e-4)),
        "fit_cosdf.yaml": (SLLConfig(), HKRConfig(), TrainingConfig()),
    }
    for file_name, (module_config, loss_config, training_config) in fits.items():
        save_config(
            {
                ModuleConfig.key(): module_config.to_dict(),
                LossConfig.key(): loss_config.to_dict(),
                TrainingConfig.key(): training_config.to_dict(),
            },
            configs_dir / file_name,
        )

    # batch_size counts scenes here; the learning rate is from the MetaSDF paper
    meta_training = TrainingConfig(
        batch_size=16, learning_rate=1e-4, max_grad_norm=10.0, val_every=5
    )
    siren_adaptation = AdaptationConfig(learning_rate=1e-3, max_grad_norm=10.0)
    cosdf_adaptation = AdaptationConfig(learning_rate=5e-3)
    meta_fits = {
        "meta_mlp.yaml": (MLPConfig(), MSEConfig(), AdaptationConfig(), MAMLConfig()),
        "meta_siren.yaml": (
            SIRENConfig(),
            MSEConfig(),
            siren_adaptation,
            MAMLConfig(inner_loop=siren_adaptation),
        ),
        "meta_cosdf.yaml": (
            SLLConfig(),
            HKRConfig(),
            cosdf_adaptation,
            MAMLConfig(inner_loop=cosdf_adaptation),
        ),
        # only the inner loop drops the Eikonal term;
        # validation and test adaptation still keep it as the outer loop also does
        "meta_cosdf_no_inner_eikonal.yaml": (
            SLLConfig(),
            HKRConfig(),
            cosdf_adaptation,
            MAMLConfig(
                inner_loop=replace(cosdf_adaptation, loss=HKRConfig(eikonal_weight=0.0))
            ),
        ),
        # joint training, the pretrained baseline: no inner steps, but validation and
        # test adaptation same as for MAML
        "meta_cosdf_joint.yaml": (
            SLLConfig(),
            HKRConfig(),
            cosdf_adaptation,
            MAMLConfig(inner_loop=replace(cosdf_adaptation, steps=0)),
        ),
        "meta_cosdf_fomaml.yaml": (
            SLLConfig(),
            HKRConfig(),
            cosdf_adaptation,
            MAMLConfig(first_order=True, inner_loop=cosdf_adaptation),
        ),
    }
    for file_name, configs in meta_fits.items():
        module_config, loss_config, adaptation_config, meta_learning_config = configs
        save_config(
            {
                ModuleConfig.key(): module_config.to_dict(),
                LossConfig.key(): loss_config.to_dict(),
                TrainingConfig.key(): meta_training.to_dict(),
                AdaptationConfig.key(): adaptation_config.to_dict(),
                MetaLearningConfig.key(): meta_learning_config.to_dict(),
            },
            configs_dir / file_name,
        )
