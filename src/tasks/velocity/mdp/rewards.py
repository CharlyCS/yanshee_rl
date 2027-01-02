"""Recompensas propias."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def track_yaw_rate(env: ManagerBasedRlEnv, std: float, command_name: str) -> torch.Tensor:
  """Premia girar a la velocidad ordenada (0 = ir recto).

  La versión de mjlab mezcla el giro con el balanceo del torso. En un robot tan
  pequeño el balanceo domina y la política aprendía a caminar en círculos. El
  balanceo ya se penaliza aparte con body_ang_vel.
  """
  command = env.command_manager.get_command(command_name)
  assert command is not None
  yaw_rate = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
  return torch.exp(-torch.square(command[:, 2] - yaw_rate) / std**2)
