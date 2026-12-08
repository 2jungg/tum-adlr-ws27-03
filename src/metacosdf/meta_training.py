import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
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
    meta_batch_size: int = 16
    # learning rates are from Meta-SDF paper
    outer_lr: float = 1e-4
    inner_lr: float = 1e-1

    context_size: int = 512
    target_size: int = 1024

    first_order: bool = False  # for FOMAML
    max_grad_norm: float | None = 10.0
    inner_max_grad_norm: float | None = None
    # False: no Eikonal term in the inner loop; the outer loss keeps it
    inner_eikonal: bool = True
    # 0: no validation
    val_every: int = 100
    # 0: no printing
    log_every: int = 10

    def inner_loss_config(self, loss_config: LossConfig) -> LossConfig:
        """loss_config for the inner loop, without the Eikonal term unless inner_eikonal"""
        if self.inner_eikonal:
            return loss_config
        return replace(loss_config, eikonal_weight=0.0)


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
    inner_max_grad_norm: float | None = None,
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
        if inner_max_grad_norm is not None:
            total_norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(g) for g in grads.values()])
            )
            clip_coef = (inner_max_grad_norm / (total_norm + 1e-6)).clamp(max=1.0)
            grads = {name: g * clip_coef for name, g in grads.items()}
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


def _stack_samples(
    scene_data: Sequence[tuple[Tensor, Tensor]],
    indices: Sequence[int],
    context_size: int,
    target_size: int,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    samples = [
        _sample_context_target(*scene_data[idx], context_size, target_size, generator)
        for idx in indices
    ]
    q_ctx, y_ctx, q_tgt, y_tgt = (
        torch.stack(tensors) for tensors in zip(*samples, strict=True)
    )
    return q_ctx, y_ctx, q_tgt, y_tgt


def meta_train(
    field: nn.Module,
    scenes: Sequence[dict[str, Any]],
    loss_config: LossConfig,
    config: MetaTrainingConfig,
    *,
    seed: int,
    device: str = "cpu",
    val_scenes: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, float]]:
    """Meta-train field with MAML over scenes; returns per-outer-step mean loss terms.

    When val_scenes is provided and config.val_every > 0, evaluates periodically on fixed
    validation context/target splits and restores the best validation state into field.
    """
    field.to(device)
    scene_data = [
        (entry["train_q"].to(device), entry["train_y"].to(device)) for entry in scenes
    ]
    optimizer = torch.optim.Adam(field.parameters(), lr=config.outer_lr)
    rng = torch.Generator().manual_seed(seed)
    history: list[dict[str, float]] = []
    inner_loss_config = config.inner_loss_config(loss_config)

    def _make_batched_task_loss(create_graph: bool):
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
                inner_loss_config,
                config.inner_loops,
                config.inner_lr,
                create_graph=create_graph,
                inner_max_grad_norm=config.inner_max_grad_norm,
            )

            def _adapted_forward(x: Tensor) -> Tensor:
                return functional_call(field, adapted_params, (x,))

            return field_loss(_adapted_forward, q_tgt, y_tgt, loss_config, epoch=outer_step)

        return vmap(_task_loss, in_dims=(None, 0, 0, 0, 0, None))

    batched_train_loss = _make_batched_task_loss(create_graph=not config.first_order)

    val_batches: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    batched_val_loss = None
    best_val_loss = math.inf
    best_step = 0
    best_state_dict: dict[str, Tensor] | None = None
    if val_scenes and config.val_every > 0:
        val_data = [
            (entry["train_q"].to(device), entry["train_y"].to(device)) for entry in val_scenes
        ]
        val_rng = torch.Generator().manual_seed(seed + 1)
        for start in range(0, len(val_data), config.meta_batch_size):
            batch_idx = range(start, min(start + config.meta_batch_size, len(val_data)))
            val_batches.append(
                _stack_samples(
                    val_data, batch_idx, config.context_size, config.target_size, val_rng
                )
            )
        batched_val_loss = _make_batched_task_loss(create_graph=False)

    for outer_step in range(1, config.outer_loops + 1):
        task_indices = torch.randperm(len(scene_data), generator=rng)[
            : config.meta_batch_size
        ].tolist()
        q_ctx_batch, y_ctx_batch, q_tgt_batch, y_tgt_batch = _stack_samples(
            scene_data, task_indices, config.context_size, config.target_size, rng
        )
        base_params = dict(field.named_parameters())

        outer_losses, terms = batched_train_loss(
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
        step_metrics = dict(zip(log_tensors, means, strict=True))

        if not math.isfinite(step_metrics["total"]):
            raise FloatingPointError(
                f"outer step {outer_step}: non-finite loss {step_metrics}"
            )

        is_val_step = (
            batched_val_loss is not None
            and (outer_step % config.val_every == 0 or outer_step == config.outer_loops)
        )
        if is_val_step and batched_val_loss is not None:
            val_params = {
                name: param.detach() for name, param in field.named_parameters()
            }
            val_losses = [
                batched_val_loss(val_params, qc, yc, qt, yt, outer_step)[0].detach()
                for qc, yc, qt, yt in val_batches
            ]
            val_total = float(torch.cat(val_losses).mean().item())
            step_metrics["val_total"] = val_total
            if val_total < best_val_loss:
                best_val_loss = val_total
                best_step = outer_step
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in field.state_dict().items()
                }

        history.append(step_metrics)
        if (config.log_every and outer_step % config.log_every == 0) or is_val_step:
            terms_text = ", ".join(
                f"{name} {value:.4f}" for name, value in step_metrics.items()
            )
            print(f"outer {outer_step:4d}/{config.outer_loops}: {terms_text}")

    if best_state_dict is not None:
        field.load_state_dict(best_state_dict)
        print(
            f"Restored best checkpoint from outer step {best_step} "
            f"(val_total {best_val_loss:.4f})"
        )

    return history
