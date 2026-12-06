import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.func import functional_call, grad, vmap

from metacosdf.config_utils import Config
from metacosdf.losses import LossConfig, field_loss


@dataclass
class MetaTrainingConfig(Config):
    outer_loops: int = 5000
    inner_loops: int = 5
    meta_batch_size: int = 8
    # learning rates are from Meta-SDF paper
    outer_lr: float = 1e-4
    inner_lr: float = 1e-1

    context_size: int = 512
    target_size: int = 1024

    first_order: bool = False  # for FOMAML
    max_grad_norm: float | None = 10.0
    # 0: no printing
    log_every: int = 10


def adapt(
    field: nn.Module,
    params: Mapping[str, Tensor],
    q: Tensor,
    labels: Tensor,
    loss_config: LossConfig,
    inner_loops: int,
    inner_lr: float,
    *,
    create_graph: bool = False,
) -> dict[str, Tensor]:
    """Run inner-loop gradient steps from params on (q, labels) and return adapted params."""

    def _inner_loss(p: dict[str, Tensor]) -> Tensor:
        def _forward(x: Tensor) -> Tensor:
            return functional_call(field, p, (x,))

        # Fixed epoch=1 so the inner objective stays identical across outer steps and eval.
        loss, _ = field_loss(_forward, q, labels, loss_config, epoch=1)
        return loss

    cur_params: dict[str, Tensor] = dict(params)
    for _ in range(inner_loops):
        grads = grad(_inner_loss)(cur_params)
        if not create_graph:
            grads = {name: g.detach() for name, g in grads.items()}
        cur_params = {name: cur_params[name] - inner_lr * grads[name] for name in cur_params}
    return cur_params


def _sample_context_target(
    q: Tensor,
    labels: Tensor,
    context_size: int,
    target_size: int,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    needed = context_size + target_size
    if needed > len(q):
        raise ValueError(
            f"context_size + target_size ({needed}) exceeds scene samples ({len(q)})"
        )
    indices = torch.randperm(len(q), generator=generator)[:needed].to(q.device)
    ctx_idx, tgt_idx = indices[:context_size], indices[context_size:]
    return q[ctx_idx], labels[ctx_idx], q[tgt_idx], labels[tgt_idx]


def meta_train(
    field: nn.Module,
    scenes: Sequence[dict[str, Any]],
    loss_config: LossConfig,
    config: MetaTrainingConfig,
    *,
    seed: int,
    device: str = "cpu",
) -> list[dict[str, float]]:
    """Meta-train field with MAML over scenes; returns per-outer-step mean loss terms."""
    field.to(device)
    scene_data = [
        (entry["train_q"].to(device), entry["train_y"].to(device)) for entry in scenes
    ]
    optimizer = torch.optim.Adam(field.parameters(), lr=config.outer_lr)
    rng = torch.Generator().manual_seed(seed)
    history = []

    def _task_loss(
        params: Mapping[str, Tensor],
        q_ctx: Tensor,
        y_ctx: Tensor,
        q_tgt: Tensor,
        y_tgt: Tensor,
        outer_step: int,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        adapted_params = adapt(
            field,
            params,
            q_ctx,
            y_ctx,
            loss_config,
            config.inner_loops,
            config.inner_lr,
            create_graph=not config.first_order,
        )

        def _adapted_forward(x: Tensor) -> Tensor:
            return functional_call(field, adapted_params, (x,))

        return field_loss(_adapted_forward, q_tgt, y_tgt, loss_config, epoch=outer_step)

    batched_task_loss = vmap(_task_loss, in_dims=(None, 0, 0, 0, 0, None))

    for outer_step in range(1, config.outer_loops + 1):
        task_indices = torch.randperm(len(scene_data), generator=rng)[
            : config.meta_batch_size
        ].tolist()
        samples = [
            _sample_context_target(
                *scene_data[idx], config.context_size, config.target_size, rng
            )
            for idx in task_indices
        ]
        q_ctx_batch, y_ctx_batch, q_tgt_batch, y_tgt_batch = (
            torch.stack(tensors) for tensors in zip(*samples, strict=True)
        )
        base_params = dict(field.named_parameters())

        outer_losses, terms = batched_task_loss(
            base_params, q_ctx_batch, y_ctx_batch, q_tgt_batch, y_tgt_batch, outer_step
        )
        mean_outer_loss = outer_losses.mean()
        optimizer.zero_grad()
        mean_outer_loss.backward()
        if config.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(field.parameters(), config.max_grad_norm)
        optimizer.step()

        log_tensors = {"total": mean_outer_loss.detach()}
        for name, values in terms.items():
            log_tensors[name] = values.mean().detach()
        means = torch.stack(list(log_tensors.values())).tolist()
        history.append(dict(zip(log_tensors, means, strict=True)))
        if not math.isfinite(history[-1]["total"]):
            raise FloatingPointError(
                f"outer step {outer_step}: non-finite loss {history[-1]}"
            )
        if config.log_every and outer_step % config.log_every == 0:
            terms_text = ", ".join(
                f"{name} {value:.4f}" for name, value in history[-1].items()
            )
            print(f"outer {outer_step:4d}/{config.outer_loops}: {terms_text}")

    return history
