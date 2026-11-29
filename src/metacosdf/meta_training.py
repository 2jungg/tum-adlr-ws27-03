import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.func import functional_call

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
    cur_params: dict[str, Tensor] = dict(params)
    for _ in range(inner_loops):

        def _forward(x: Tensor, p: dict[str, Tensor] = cur_params) -> Tensor:
            return functional_call(field, p, (x,))

        # Fixed epoch=1 so the inner objective stays identical across outer steps and eval.
        inner_loss, _ = field_loss(_forward, q, labels, loss_config, epoch=1)
        grads = torch.autograd.grad(
            inner_loss,
            tuple(cur_params.values()),
            create_graph=create_graph,
        )
        cur_params = {
            name: param - inner_lr * grad
            for (name, param), grad in zip(cur_params.items(), grads, strict=True)
        }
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

    for outer_step in range(1, config.outer_loops + 1):
        task_indices = torch.randperm(len(scene_data), generator=rng)[
            : config.meta_batch_size
        ].tolist()
        base_params = dict(field.named_parameters())

        outer_losses: list[Tensor] = []
        sums: defaultdict[str, Tensor] = defaultdict(lambda: torch.zeros((), device=device))

        for task_idx in task_indices:
            q, labels = scene_data[task_idx]
            q_ctx, y_ctx, q_tgt, y_tgt = _sample_context_target(
                q, labels, config.context_size, config.target_size, rng
            )
            adapted_params = adapt(
                field,
                base_params,
                q_ctx,
                y_ctx,
                loss_config,
                config.inner_loops,
                config.inner_lr,
                create_graph=not config.first_order,
            )

            def _adapted_forward(x: Tensor, p: dict[str, Tensor] = adapted_params) -> Tensor:
                return functional_call(field, p, (x,))

            outer_loss, terms = field_loss(
                _adapted_forward, q_tgt, y_tgt, loss_config, epoch=outer_step
            )
            outer_losses.append(outer_loss)
            for name, value in {"total": outer_loss.detach(), **terms}.items():
                sums[name] += value

        mean_outer_loss = torch.stack(outer_losses).mean()
        optimizer.zero_grad()
        mean_outer_loss.backward()
        if config.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(field.parameters(), config.max_grad_norm)
        optimizer.step()

        means = (torch.stack(list(sums.values())) / len(task_indices)).tolist()
        history.append(dict(zip(sums, means, strict=True)))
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
