from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  ubitech_yanshee_flat_env_cfg
)
from .rl_cfg import ubitech_yanshee_ppo_runner_cfg

register_mjlab_task(
  task_id="Ubitech-Yanshee-Flat",
  env_cfg=ubitech_yanshee_flat_env_cfg(),
  play_env_cfg=ubitech_yanshee_flat_env_cfg(play=True),
  rl_cfg=ubitech_yanshee_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
