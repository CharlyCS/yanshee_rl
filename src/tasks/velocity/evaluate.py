"""Evalúa una política sin ventana e imprime una tabla en la terminal.

Desde la carpeta yanshee_rl, con el entorno de conda yanshee_rl:

    python -m src.tasks.velocity.evaluate              # último entrenamiento
    python -m src.tasks.velocity.evaluate --hard       # con ruido y empujones
    python -m src.tasks.velocity.evaluate --checkpoint-file logs/.../model_400.pt
"""

import argparse
from dataclasses import asdict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import src.tasks.velocity.config  # noqa: F401  (registra la tarea)
from src.tasks.velocity.checkpoints import latest_checkpoint

TASK = "Ubitech-Yanshee-Flat"
SPEEDS = (0.0, 0.1, 0.2, 0.25)  # velocidades que se prueban [m/s]
WARMUP_S = 2.0  # segundos iniciales que no cuentan para las medias


def main() -> None:
  parser = argparse.ArgumentParser(description="Evalúa a Yanshee en la terminal")
  parser.add_argument("--checkpoint-file", default=None)
  parser.add_argument("--hard", action="store_true", help="con ruido en los sensores y empujones")
  parser.add_argument("--robots", type=int, default=32, help="robots por cada velocidad")
  parser.add_argument("--duration", type=float, default=10.0, help="segundos simulados")
  args = parser.parse_args()

  checkpoint = args.checkpoint_file or latest_checkpoint()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"

  cfg = load_env_cfg(TASK, play=not args.hard)
  cfg.scene.num_envs = args.robots * len(SPEEDS)
  cfg.episode_length_s = 1e9
  twist = cfg.commands["twist"]
  twist.resampling_time_range = (1e9, 1e9)  # la velocidad la fija este script
  twist.rel_standing_envs = 0.0

  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env)
  runner = load_runner_cls(TASK)(wrapped, asdict(load_rl_cfg(TASK)), None, device)
  runner.load(str(checkpoint), map_location=device)
  policy = runner.get_inference_policy(device=device)

  speed = torch.tensor(SPEEDS, device=device).repeat_interleave(args.robots)
  command = env.command_manager.get_term("twist").vel_command_b
  robot = env.scene["robot"]
  foot_scan = env.scene["foot_height_scan"]

  def set_command() -> None:
    command[:] = 0.0
    command[:, 0] = speed

  falls = torch.zeros(wrapped.num_envs, device=device)
  forward, yaw, height = [], [], []
  with torch.inference_mode():
    wrapped.reset()
    set_command()
    obs = wrapped.get_observations()
    for step in range(round(args.duration / env.step_dt)):
      obs, _, done, _ = wrapped.step(policy(obs))
      set_command()  # un reinicio por caída sortea otra velocidad
      falls += done
      if step * env.step_dt >= WARMUP_S:
        forward.append(robot.data.root_link_lin_vel_b[:, 0].clone())
        yaw.append(robot.data.root_link_ang_vel_b[:, 2].clone())
        height.append(foot_scan.data.heights.clone())

  forward, yaw = torch.stack(forward).mean(0), torch.stack(yaw).mean(0)
  peak = torch.stack(height).amax(0).mean(1) * 1000
  print(f"\nPolítica: {checkpoint}")
  print(f"{args.robots} robots por velocidad, {args.duration:g} s" + (", con ruido y empujones" if args.hard else ""))
  print(f"{'pedida m/s':>11} {'real m/s':>9} {'giro rad/s':>11} {'pie máx mm':>11} {'caídas':>7}")
  for value in SPEEDS:
    mask = speed == value
    print(f"{value:11.2f} {forward[mask].mean():9.3f} {yaw[mask].mean():11.3f} "
          f"{peak[mask].mean():11.0f} {int(falls[mask].sum()):7d}")
  env.close()


if __name__ == "__main__":
  main()
