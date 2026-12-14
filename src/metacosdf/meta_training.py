from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn

from metacosdf.adaptation import AdaptationConfig, make_adapted_loss
from metacosdf.config_utils import Config
from metacosdf.losses import LossConfig
from metacosdf.training import GradientStepFn, TrainingConfig, run_epochs


class SceneSampler:
    """holds the scene labels, samples random labels for a batch of scenes

    Args:
        scenes: scene entries of a dataset file (train_q, train_y); every scene needs the
            same number of labels
        rng: used for sampling labels
        device: where the sampled labels are stored
    """

    def __init__(
        self, scenes: Sequence[dict[str, Any]], *, rng: torch.Generator, device: str = "cpu"
    ) -> None:
        # (S, N, n) - S scenes with N labels each
        self.q = torch.stack([scene["train_q"] for scene in scenes]).to(device)
        # (S, N)
        self.labels = torch.stack([scene["train_y"] for scene in scenes]).to(device)
        self.rng = rng

    def draw(self, scene_indices: Tensor, count: int) -> tuple[Tensor, Tensor]:
        """scene_indices: (B,) -> q (B, count, n); labels (B, count); no label twice"""
        available = self.labels.shape[1]
        if count > available:
            raise ValueError(f"{count} labels per scene requested, only {available} available")
        shuffles = [
            torch.randperm(available, generator=self.rng) for _ in range(len(scene_indices))
        ]
        picks = torch.stack([shuffle[:count] for shuffle in shuffles]).to(self.q.device)
        rows = scene_indices[:, None]
        return self.q[rows, picks], self.labels[rows, picks]


@dataclass
class MetaLearningConfig(Config, ABC):
    @abstractmethod
    def make_gradient_step(
        self, field: nn.Module, loss_config: LossConfig, sampler: SceneSampler
    ) -> GradientStepFn:
        pass


@dataclass
class MAMLConfig(MetaLearningConfig):
    # with inner loop steps = 0 this is the jointly pretrained baseline
    # with first order = True this is First-Order MAML (FOMAML)
    first_order: bool = False
    # separate from the test-time adaptation
    inner_loop: AdaptationConfig = field(default_factory=AdaptationConfig)

    def make_gradient_step(
        self, field: nn.Module, loss_config: LossConfig, sampler: SceneSampler
    ) -> GradientStepFn:
        adapted_loss = make_adapted_loss(
            field, loss_config, self.inner_loop, create_graph=not self.first_order
        )
        labels_per_scene = self.inner_loop.context_size + self.inner_loop.target_size

        def gradient_step(scene_indices: Tensor, epoch: int) -> dict[str, Tensor]:
            q, labels = sampler.draw(scene_indices, labels_per_scene)
            params = dict(field.named_parameters())
            losses, terms = adapted_loss(params, q, labels, epoch)
            total = losses.mean()
            total.backward()
            return {
                "total": total.detach(),
                **{name: values.mean() for name, values in terms.items()},
            }

        return gradient_step


def make_validation(
    field: nn.Module,
    loss_config: LossConfig,
    adaptation_config: AdaptationConfig,
    sampler: SceneSampler,
    *,
    batch_size: int,
    epoch: int,
) -> Callable[[], float]:
    """
    Factory for the validation function which returns the mean loss on target labels of the
    adapted field. The adaptation is for validation only and leaves the field unchanged

    Args:
        field: neural field architecture to be adapted
        loss_config: measures the final performance of the adapted field, also used for
            adaptation if adaptation_config.loss is None
        adaptation_config: adaptation config, meta-test-time adaptation
        sampler: samples the labels for the validation scenes, which are reused across all
            validation calls
        batch_size: size of the batch of scenes to use (only affects memory and speed)
        epoch: number of the last epoch of meta-training, the epoch count influences loss
            weight scheduling, so here it should stay fixed for validation, so that the values
            are comparable
    """
    count = adaptation_config.context_size + adaptation_config.target_size
    scene_indices = torch.arange(len(sampler.labels), device=sampler.labels.device)
    batches = [sampler.draw(batch, count) for batch in scene_indices.split(batch_size)]
    adapted_loss = make_adapted_loss(field, loss_config, adaptation_config, create_graph=False)

    def validate() -> float:
        params = {name: param.detach() for name, param in field.named_parameters()}
        losses = [adapted_loss(params, q, labels, epoch)[0] for q, labels in batches]
        return float(torch.cat(losses).mean())

    return validate


def meta_train(
    field: nn.Module,
    scenes: Sequence[dict[str, Any]],
    loss_config: LossConfig,
    training_config: TrainingConfig,
    adaptation_config: AdaptationConfig,
    meta_learning_config: MetaLearningConfig,
    *,
    seed: int,
    device: str = "cpu",
    val_scenes: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, float]], dict[str, Tensor]]:
    """Meta-train field with a meta-learning algorithm over scenes;
    returns per-epoch mean loss terms and the resulting weights after the last epoch.

    When val_scenes is provided and training_config.val_every > 0, evaluates periodically on
    fixed validation context/target splits (at the final epoch loss weights) and restores the
    best validation state into field.

    The adaptation config configures the validation adaptation. The inner loop adaptation is
    configured through the meta learning config
    """
    field.to(device)
    # one generator for both the scene order and the labels drawn per scene
    rng = torch.Generator().manual_seed(seed)
    sampler = SceneSampler(scenes, rng=rng, device=device)
    gradient_step = meta_learning_config.make_gradient_step(field, loss_config, sampler)
    validate = None
    if val_scenes and training_config.val_every > 0:
        val_rng = torch.Generator().manual_seed(seed + 1)
        validate = make_validation(
            field,
            loss_config,
            adaptation_config,
            SceneSampler(val_scenes, rng=val_rng, device=device),
            batch_size=training_config.batch_size,
            epoch=training_config.epochs,
        )
    return run_epochs(
        field,
        gradient_step,
        len(scenes),
        training_config,
        rng=rng,
        device=device,
        validate=validate,
    )
