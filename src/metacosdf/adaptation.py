"""Adaptation is the training on a single scene in the meta-learning setup."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.func import functional_call, grad, vmap

from metacosdf.config_utils import Config
from metacosdf.losses import LossConfig, LossFn


@dataclass
class AdaptationConfig(Config):
    """Adapt with several gradient descent steps. Used for the test-time adaptation and for
    MAML's inner loop adaptation."""

    # number of labels to adapt on, the inner "training" set
    context_size: int = 512
    # number of labels to measure the adapted field on, the inner "test" set
    target_size: int = 1024
    steps: int = 5
    # from MetaSDF
    learning_rate: float = 1e-1
    # None: no clipping
    max_grad_norm: float | None = None
    # None: use the same loss as the outer meta-learning loop
    loss: LossConfig | None = None


def adapt(
    field: nn.Module,
    params: Mapping[str, Tensor],
    batches: Iterable[tuple[Tensor, Tensor]],
    loss_fn: LossFn,
    *,
    epoch: int,
    learning_rate: float,
    max_grad_norm: float | None = None,
    create_graph: bool = False,
) -> dict[str, Tensor]:
    """plain SGD on parameters. The field is adapted functionally using the separately
    provided params.

    Args:
        field: neural field architecture to adapt
        params: initial parameter weights to adapt
        batches: (q, labels) for each step, their number is the number of steps
        loss_fn: adaptation loss, inner loss
        epoch: meta-learning outer loop epoch, used for loss term weights,
            such as the hinge schedule
        learning_rate: adaptation inner learning rate
        max_grad_norm: clips the gradient of every step, None: no clipping
        create_graph: True: full second-order MAML - outer loss differentiated through the
            adaptation steps
            False: FOMAML/test time - steps are treated as constant
    """

    def batch_loss(
        params: dict[str, Tensor], q: Tensor, labels: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        return loss_fn(lambda x: functional_call(field, params, (x,)), q, labels, epoch)

    adapted = dict(params)
    for q, labels in batches:
        grads, _ = grad(batch_loss, has_aux=True)(adapted, q, labels)
        if not create_graph:
            grads = {name: g.detach() for name, g in grads.items()}
        if max_grad_norm is not None:
            # used instead of nn.utils.clip_grad_norm_ because gradients are a dict
            # and the clipping has to stay differentiable
            norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(g) for g in grads.values()])
            )
            scale = (max_grad_norm / (norm + 1e-6)).clamp(max=1.0)
            grads = {name: g * scale for name, g in grads.items()}
        adapted = {name: p - learning_rate * grads[name] for name, p in adapted.items()}
    return adapted


def make_adapted_loss(
    field: nn.Module,
    loss_config: LossConfig,
    adaptation_config: AdaptationConfig,
    *,
    create_graph: bool,
) -> Callable[[Mapping[str, Tensor], Tensor, Tensor, int], tuple[Tensor, dict[str, Tensor]]]:
    """Loss after adaptation for a batch of scenes.

    Args:
        field: neural field architecture
        loss_config: config for the loss of the adapted field on the target labels
            (adaptation test-time - meta-learning step); also used for the adaptation itself
            (adaptation train-time) if adaptation_config.loss is None
        adaptation_config: config for the adaptation step - inner loop of meta-learning
        create_graph: True: full second-order MAML - outer loss differentiated through the
            adaptation steps
            False: FOMAML/test time - steps are treated as constant

    Returns:
        adapted_loss(params, q, labels, epoch) -> (losses, unweighted terms)
            params: the initial weights every scene in the batch starts from
            q (B, K, n), labels (B, K): B scenes, K = context_size + target_size, context first
            losses and each term: (B,), one value per scene
    """
    target_loss_fn = loss_config.make_loss_fn()
    context_loss_fn = (adaptation_config.loss or loss_config).make_loss_fn()

    def scene_loss(
        params: Mapping[str, Tensor], q: Tensor, labels: Tensor, epoch: int
    ) -> tuple[Tensor, dict[str, Tensor]]:
        sizes = [adaptation_config.context_size, adaptation_config.target_size]
        context_q, target_q = q.split(sizes)
        context_labels, target_labels = labels.split(sizes)
        adapted = adapt(
            field,
            params,
            [(context_q, context_labels)] * adaptation_config.steps,
            context_loss_fn,
            epoch=epoch,
            learning_rate=adaptation_config.learning_rate,
            max_grad_norm=adaptation_config.max_grad_norm,
            create_graph=create_graph,
        )
        return target_loss_fn(
            lambda x: functional_call(field, adapted, (x,)), target_q, target_labels, epoch
        )

    return vmap(scene_loss, in_dims=(None, 0, 0, None))
