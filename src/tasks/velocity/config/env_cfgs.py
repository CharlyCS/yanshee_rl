"""Ajustes de la tarea de velocidad para Yanshee (37 cm, 2.2 kg)."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg

from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from .yanshee_constants import (
  BASE_BODY,
  FOOT_BODIES,
  FOOT_GEOMS,
  FOOT_SITES,
  get_yanshee_robot_cfg,
)

MAX_SPEED = 0.25  # velocidad máxima hacia delante [m/s]
GAIT_PERIOD = 0.5  # duración de un ciclo: un paso con cada pie [s]
SWING_HEIGHT = 0.02  # altura a la que debe levantar los pies [m]


def ubitech_yanshee_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Caminar recto en terreno plano. Con play=True, sin ruido ni empujones."""
  cfg = make_velocity_env_cfg()
  cfg.scene.entities = {"robot": get_yanshee_robot_cfg()}
  cfg.viewer.body_name = BASE_BODY

  # Sensores de los pies.
  foot_height = cfg.scene.sensors[0]
  foot_height.frame = tuple(ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES)
  foot_height.pattern = RingPatternCfg.single_ring(radius=0.02, num_samples=4)
  cfg.scene.sensors += (
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(mode="subtree", pattern=FOOT_BODIES, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=True,
    ),
  )

  # Órdenes: de momento, solo hacia delante. Yanshee no tiene giro de cadera,
  # así que girar y andar de lado se añadirán cuando esto funcione.
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = (0.0, MAX_SPEED)
  twist.viz.z_offset = 0.3

  # Variaciones, a la escala del robot.
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = (BASE_BODY,)
  cfg.events["base_com"].params["ranges"] = {axis: (-0.005, 0.005) for axis in range(3)}
  cfg.events["push_robot"].params["velocity_range"] = {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}

  # Marcha.
  cfg.observations["actor"].terms["phase"].params["period"] = GAIT_PERIOD
  cfg.observations["critic"].terms["phase"].params["period"] = GAIT_PERIOD
  cfg.rewards["foot_gait"].params["period"] = GAIT_PERIOD
  cfg.rewards["foot_clearance"].params["target_height"] = SWING_HEIGHT
  cfg.rewards["foot_swing_height"].params["target_height"] = SWING_HEIGHT
  for name in ("foot_clearance", "foot_slip"):
    cfg.rewards[name].params["asset_cfg"].site_names = FOOT_SITES

  # Tolerancia de velocidad [m/s]. Con 0.5 (valor del G1), quedarse quieto daría casi
  # toda la recompensa. Con 0.1, avanzar un poco no daba casi nada y el robot aprendía
  # a marcar el paso sin moverse del sitio.
  cfg.rewards["track_linear_velocity"].params["std"] = 0.15

  # Cuánto puede alejarse cada articulación de la postura inicial [rad]:
  # mucho en las piernas, poco en lo que solo debe acompañar.
  walking = {
    r".*_hip_pitch": 0.3,
    r".*_knee": 0.35,
    r".*_ankle_pitch": 0.25,
    r".*_hip_roll": 0.15,
    r".*_ankle_roll": 0.15,
    r".*_shoulder_pitch": 0.2,
    r".*_shoulder_roll": 0.1,
    r".*_elbow": 0.1,
    r"head_yaw": 0.05,
  }
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = walking
  cfg.rewards["pose"].params["std_running"] = walking  # no corre

  for name in ("upright", "body_ang_vel"):
    cfg.rewards[name].params["asset_cfg"].body_names = (BASE_BODY,)

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot")

  return cfg
