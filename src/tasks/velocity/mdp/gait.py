"""Reloj de marcha: marca el ritmo con el que deben alternarse los pies.

Misma idea que en unitree_rl_mjlab (src/tasks/velocity/mdp).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _is_moving(env: ManagerBasedRlEnv, command_name: str, threshold: float) -> torch.Tensor:
  """True en los robots a los que se les pide moverse."""
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return torch.norm(command[:, :2], dim=1) + command[:, 2].abs() > threshold


def gait_phase(
  env: ManagerBasedRlEnv, period: float, command_name: str, command_threshold: float
) -> torch.Tensor:
  """Observación: fase del ciclo como (seno, coseno). Vale (0, 0) si debe estar quieto."""
  angle = 2 * torch.pi * env.episode_length_buf * env.step_dt / period
  phase = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)
  return phase * _is_moving(env, command_name, command_threshold).unsqueeze(1)


def feet_gait(
  env: ManagerBasedRlEnv,
  period: float,
  offset: tuple[float, float],
  stance_ratio: float,
  sensor_name: str,
  command_name: str,
  command_threshold: float,
) -> torch.Tensor:
  """Recompensa: fracción de pies que están apoyados (o en el aire) cuando les toca.

  offset=(0, 0.5) hace que un pie vaya medio ciclo por detrás del otro.
  stance_ratio es la parte del ciclo en la que cada pie debe estar en el suelo.
  """
  contact_time = env.scene[sensor_name].data.current_contact_time
  assert contact_time is not None
  cycle = (env.episode_length_buf * env.step_dt / period).unsqueeze(1)
  leg_phase = (cycle + torch.tensor(offset, device=env.device)) % 1.0
  should_be_down = leg_phase < stance_ratio
  reward = (should_be_down == (contact_time > 0)).float().mean(dim=1)
  return reward * _is_moving(env, command_name, command_threshold)
