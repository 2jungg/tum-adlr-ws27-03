import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from metacosdf.config_utils import Config
from metacosdf.losses import LossConfig

# (batch, epoch) -> terms to log
# Runs the backward pass itself - fills .grad of the field
type GradientStepFn = Callable[[Tensor, int], dict[str, Tensor]]


@dataclass
class TrainingConfig(Config):
    # Co-SDF, 2-DoF: Adam, learning rate 5e-4, batch 200, 200 epochs
    epochs: int = 200
    # number of labels in single-scene training, number of scenes in meta-learning
    batch_size: int = 200
    learning_rate: float = 5e-4
    # None: no clipping
    max_grad_norm: float | None = None
    # in epochs
    # 0: no validation
    val_every: int = 0
    # 0: no printing
    log_every: int = 10


def run_epochs(
    field: nn.Module,
    gradient_step: GradientStepFn,
    n_items: int,
    training_config: TrainingConfig,
    *,
    rng: torch.Generator,
    device: str = "cpu",
    validate: Callable[[], float] | None = None,
) -> tuple[list[dict[str, float]], dict[str, Tensor]]:
    """Shared training loop for all methods. Returns the per-term means for every epoch and the
    weights after the last epoch. The field gets the stored best state if validation is present.

    Args:
        field: trained neural field
        gradient_step: (batch, epoch) -> terms to log, should run the backward pass
        n_items: total number of batched items
        training_config: the training config
        rng: rng for shuffling batches
        device: device to train on
        validate: validation loss function, the field gets the stored best state in the end
    """
    optimizer = torch.optim.Adam(field.parameters(), lr=training_config.learning_rate)
    history: list[dict[str, float]] = []
    best_val = math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    for epoch in range(1, training_config.epochs + 1):
        permutation = torch.randperm(n_items, generator=rng).to(device)
        # summed on the device: an .item() per batch would make the CPU wait for the GPU
        sums: defaultdict[str, Tensor] = defaultdict(lambda: torch.zeros((), device=device))
        for batch in permutation.split(training_config.batch_size):
            optimizer.zero_grad()
            terms = gradient_step(batch, epoch)
            if training_config.max_grad_norm is not None:
                nn.utils.clip_grad_norm_(field.parameters(), training_config.max_grad_norm)
            optimizer.step()
            for name, value in terms.items():
                sums[name] += value * len(batch)
        # the only wait for the GPU in the epoch
        means = (torch.stack(list(sums.values())) / n_items).tolist()
        metrics = dict(zip(sums, means, strict=True))
        if not all(math.isfinite(mean) for mean in means):
            raise FloatingPointError(f"epoch {epoch}: non-finite loss {metrics}")
        is_val_epoch = training_config.val_every > 0 and (
            epoch % training_config.val_every == 0 or epoch == training_config.epochs
        )
        if validate is not None and is_val_epoch:
            metrics["val_total"] = validate()
            if metrics["val_total"] < best_val:
                best_val = metrics["val_total"]
                best_epoch = epoch
                best_state = _copy_state(field)
        history.append(metrics)
        if training_config.log_every and (
            epoch % training_config.log_every == 0 or "val_total" in metrics
        ):
            terms_text = ", ".join(f"{name} {value:.4f}" for name, value in metrics.items())
            print(f"epoch {epoch:4d}/{training_config.epochs}: {terms_text}")
    final_state = _copy_state(field)
    if best_state is not None:
        field.load_state_dict(best_state)
        if training_config.log_every:
            print(
                f"Restored best checkpoint from epoch {best_epoch} (val_total {best_val:.4f})"
            )
    return history, final_state


def _copy_state(field: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in field.state_dict().items()}


def train(
    field: nn.Module,
    q: Tensor,
    labels: Tensor,
    loss_config: LossConfig,
    training_config: TrainingConfig,
    *,
    seed: int,
    device: str = "cpu",
) -> list[dict[str, float]]:
    """q (N, n), labels (N,) -> per epoch, the means of the total loss and of every term

    Args:
        field: the field to be learned
        q: dataset of positions in configuration space
        labels: collision labels for the positions
        loss_config: configuration of the loss function
        training_config: configuration of the training hyperparameters
        seed: random seed for batch ordering
        device: device to use for training
    """
    field.to(device)
    q, labels = q.to(device), labels.to(device)
    field_loss = loss_config.make_loss_fn()

    def gradient_step(batch: Tensor, epoch: int) -> dict[str, Tensor]:
        total, terms = field_loss(field, q[batch], labels[batch], epoch)
        total.backward()
        return {"total": total.detach(), **terms}

    batch_order = torch.Generator().manual_seed(seed)
    history, _ = run_epochs(
        field, gradient_step, len(q), training_config, rng=batch_order, device=device
    )
    return history
