"""Field contract: q (B, n) in radians -> d (B,), positive in free space."""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from metacosdf.robot import PlanarArm
from metacosdf.scene_generator.scene import cspace_grid

type Field = Callable[[Tensor], Tensor]


def embed(robot: PlanarArm, q: Tensor) -> Tensor:
    """(..., n) -> (..., 2n): network input phi(q), the link centers (Co-SDF, Sec. III-C)"""
    return robot.embedding(q)


def embedding_size(robot: PlanarArm) -> int:
    return 2 * robot.dof


class NeuralField(nn.Module):
    """d(q) = network(phi(q))"""

    def __init__(self, robot: PlanarArm, network: nn.Module) -> None:
        super().__init__()
        self.robot = robot
        self.network = network

    def forward(self, q: Tensor) -> Tensor:
        """(..., n) -> (...)"""
        return self.network(embed(self.robot, q))


@torch.no_grad()
def evaluate_on_grid(
    field: Callable[[Tensor], Tensor],
    resolution: int = 256,
    device: str = "cpu",
    chunk_size: int = 16384,
    *,
    dof: int,
) -> Tensor:
    """(res, ..., res) values on cspace_grid(res, dof=n), always returned on the CPU"""
    q = cspace_grid(resolution, dof=dof).reshape(-1, dof).to(device)
    values = torch.cat([field(q_chunk) for q_chunk in q.split(chunk_size)])
    return values.reshape((resolution,) * dof).cpu()
