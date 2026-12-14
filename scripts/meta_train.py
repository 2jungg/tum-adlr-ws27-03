"""Meta-train a neural field across scenes with meta-learning and save the learned
initialization."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from metacosdf.adaptation import AdaptationConfig
from metacosdf.fields import NeuralField, embedding_size
from metacosdf.losses import LossConfig
from metacosdf.meta_training import MetaLearningConfig, meta_train
from metacosdf.modules import ModuleConfig
from metacosdf.robot import PlanarArm
from metacosdf.training import TrainingConfig

ROOT = Path(__file__).parent.parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "meta_mlp.yaml",
        help="path to a config file defining module, loss, training, adaptation and "
        "meta_learning hyperparameters",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "scenes" / "train.pt",
        help="path to the training dataset split (e.g. data/scenes/train.pt)",
    )
    parser.add_argument(
        "--val-dataset",
        type=Path,
        default=ROOT / "data" / "scenes" / "val.pt",
        help="path to the validation dataset split for best-checkpoint selection",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for weight initialization and task/sample ordering",
    )
    parser.add_argument("--device", default="cpu", help='device to train on, "cpu" or "cuda"')
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=ROOT / "checkpoints",
        help="directory where the meta-trained checkpoint is saved",
    )
    args = parser.parse_args()

    init_seed, train_seed = np.random.SeedSequence(args.seed).generate_state(2).tolist()

    dataset = torch.load(args.dataset)
    robot = PlanarArm.from_dict(dataset["config"]["generator"]["robot"])
    scenes = dataset["scenes"]
    val_scenes = (
        torch.load(args.val_dataset)["scenes"]
        if args.val_dataset is not None and args.val_dataset.exists()
        else None
    )

    module_config = ModuleConfig.from_yaml(args.config)
    loss_config = LossConfig.from_yaml(args.config)
    training_config = TrainingConfig.from_yaml(args.config)
    adaptation_config = AdaptationConfig.from_yaml(args.config)
    meta_learning_config = MetaLearningConfig.from_yaml(args.config)
    val_info = f", {len(val_scenes)} val scenes" if val_scenes is not None else ""
    print(f"{args.config.stem}: {len(scenes)} train scenes{val_info}")
    print(f"  module: {module_config}")
    print(f"  loss: {loss_config}")
    print(f"  training: {training_config}")
    print(f"  adaptation: {adaptation_config}")
    print(f"  meta_learning: {meta_learning_config}")

    torch.manual_seed(init_seed)
    network = module_config.create_module(embedding_size(robot))
    field = NeuralField(robot, network)

    start = time.perf_counter()
    history, final_state = meta_train(
        field,
        scenes,
        loss_config,
        training_config,
        adaptation_config,
        meta_learning_config,
        seed=train_seed,
        device=args.device,
        val_scenes=val_scenes,
    )
    seconds = time.perf_counter() - start
    print(f"Finished in {seconds:.1f} s")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.save_dir / f"{args.config.stem}.pt"
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in field.state_dict().items()},
            "final_state_dict": final_state,
            "config": {
                "robot": robot.to_dict(),
                ModuleConfig.key(): module_config.to_dict(),
                LossConfig.key(): loss_config.to_dict(),
                TrainingConfig.key(): training_config.to_dict(),
                AdaptationConfig.key(): adaptation_config.to_dict(),
                MetaLearningConfig.key(): meta_learning_config.to_dict(),
            },
            "history": history,
            "seed": args.seed,
        },
        out_path,
    )
    print(f"Saved checkpoint to {out_path}")
