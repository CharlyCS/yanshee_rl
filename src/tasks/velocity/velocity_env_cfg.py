"""Tarea base: seguir una velocidad ordenada, en terreno plano.

Define QUÉ se observa, se ordena, se premia y cuándo termina un episodio.
Los valores que dependen del robot se ajustan en config/env_cfgs.py.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import TerrainHeightSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from src.tasks.velocity import mdp

# Por debajo de esta velocidad ordenada [m/s] se considera que debe estar quieto.
MOVE_THRESHOLD = 0.05


def make_velocity_env_cfg() -> ManagerBasedRlEnvCfg:
  # Parámetros comunes de las recompensas que solo actúan al moverse.
  moving = {"command_name": "twist", "command_threshold": MOVE_THRESHOLD}
  feet = {"sensor_name": "feet_ground_contact"}

  # -- Observaciones ----------------------------------------------------------
  # Actor: solo lo que el robot real puede medir, con ruido.
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "twist"}
    ),
    "phase": ObservationTermCfg(
      func=mdp.gait_phase, params={"period": 0.5, **moving}
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.0, n_max=1.0)
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  # Crítico: solo se usa al entrenar, así que puede ver datos exactos del simulador.
  critic_terms = {
    **actor_terms,
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
    ),
    "foot_height": ObservationTermCfg(
      func=mdp.foot_height, params={"sensor_name": "foot_height_scan"}
    ),
    "foot_air_time": ObservationTermCfg(func=mdp.foot_air_time, params=dict(feet)),
    "foot_contact": ObservationTermCfg(func=mdp.foot_contact, params=dict(feet)),
    "foot_contact_forces": ObservationTermCfg(func=mdp.foot_contact_forces, params=dict(feet)),
  }

  # -- Acciones: ángulo objetivo = postura inicial + scale * acción ------------
  actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.25,
      use_default_offset=True,
    )
  }

  # -- Órdenes de velocidad ----------------------------------------------------
  commands = {
    "twist": UniformVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(3.0, 8.0),
      rel_standing_envs=0.1,  # el 10 % practica quedarse quieto
      heading_command=False,
      debug_vis=True,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(0.0, 1.0),  # Por robot.
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(0.0, 0.0),
      ),
    )
  }

  # -- Eventos: reinicios y variaciones aleatorias -----------------------------
  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.05, 0.05),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(4.0, 7.0),
      params={"velocity_range": {}},  # Por robot.
    ),
    "foot_friction": EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=()),  # Por robot.
        "operation": "abs",
        "ranges": (0.5, 1.2),
        "shared_random": True,  # la misma fricción en los dos pies
      },
    ),
    "encoder_bias": EventTermCfg(
      func=dr.encoder_bias,
      mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.015, 0.015)},
    ),
    "base_com": EventTermCfg(
      func=dr.body_com_offset,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Por robot.
        "operation": "add",
        "ranges": {},  # Por robot.
      },
    ),
  }

  # -- Recompensas (peso > 0) y penalizaciones (peso < 0) ----------------------
  rewards = {
    # Objetivo principal: ir a la velocidad ordenada sin girar.
    "track_linear_velocity": RewardTermCfg(
      func=mdp.track_linear_velocity,
      weight=3.0,
      params={"command_name": "twist", "std": 0.5},  # std por robot.
    ),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.track_yaw_rate,
      weight=1.0,
      params={"command_name": "twist", "std": 0.5},
    ),
    # Postura: torso vertical y articulaciones cerca de la postura inicial.
    "upright": RewardTermCfg(
      func=mdp.upright,
      weight=1.0,
      params={"std": math.sqrt(0.2), "asset_cfg": SceneEntityCfg("robot", body_names=())},
    ),
    "pose": RewardTermCfg(
      func=mdp.variable_posture,
      weight=1.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "command_name": "twist",
        "std_standing": {},  # Por robot.
        "std_walking": {},  # Por robot.
        "std_running": {},  # Por robot.
        "walking_threshold": MOVE_THRESHOLD,
        "running_threshold": 1.5,
      },
    ),
    # Marcha: alternar los pies, levantarlos y no arrastrarlos.
    "foot_gait": RewardTermCfg(
      func=mdp.feet_gait,
      weight=0.5,
      params={"period": 0.5, "offset": (0.0, 0.5), "stance_ratio": 0.56, **feet, **moving},
    ),
    "foot_clearance": RewardTermCfg(
      func=mdp.feet_clearance,
      weight=-2.0,
      params={
        "target_height": 0.1,  # Por robot.
        "height_sensor_name": "foot_height_scan",
        "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Por robot.
        **moving,
      },
    ),
    "foot_swing_height": RewardTermCfg(
      func=mdp.feet_swing_height,
      weight=-0.5,
      params={
        "target_height": 0.1,  # Por robot.
        "height_sensor_name": "foot_height_scan",
        **feet,
        **moving,
      },
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-0.25,
      params={"asset_cfg": SceneEntityCfg("robot", site_names=()), **feet, **moving},
    ),
    # Seguridad y suavidad.
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
    "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
    "joint_torques_l2": RewardTermCfg(func=mdp.joint_torques_l2, weight=-0.05),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
    "body_ang_vel": RewardTermCfg(
      func=mdp.body_angular_velocity_penalty,
      weight=-0.05,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=())},  # Por robot.
    ),
  }

  # -- Fin del episodio --------------------------------------------------------
  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)}
    ),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      sensors=(
        TerrainHeightSensorCfg(
          name="foot_height_scan",
          frame=(),  # Por robot.
          ray_alignment="yaw",
          max_distance=1.0,
          exclude_parent_body=True,
          include_geom_groups=(0,),  # solo el suelo
        ),
      ),
      num_envs=1,
      extent=1.0,
    ),
    observations={
      "actor": ObservationGroupCfg(terms=actor_terms, enable_corruption=True),
      "critic": ObservationGroupCfg(terms=critic_terms, enable_corruption=False),
    },
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    metrics={"mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc)},
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Por robot.
      distance=1.2,
      elevation=-10.0,
      azimuth=120.0,
    ),
    sim=SimulationCfg(
      njmax=100,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    decimation=4,  # física a 200 Hz, política a 50 Hz
    episode_length_s=20.0,
  )
