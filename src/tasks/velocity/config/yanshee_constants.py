"""Modelo de Yanshee para mjlab: geometría, postura inicial, motores y contactos."""

from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

YANSHEE_XML = Path(__file__).resolve().parents[3] / "assets/models/xmls/yanshee.xml"
assert YANSHEE_XML.exists(), f"No se encuentra {YANSHEE_XML}"

BASE_BODY = "base_link"
FOOT_BODIES = ("left_leg5_Link", "right_leg5_Link")
FOOT_SITES = ("left_foot", "right_foot")
FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")


def get_spec() -> mujoco.MjSpec:
  """Carga el XML y añade los puntos y sensores que usa la tarea."""
  spec = mujoco.MjSpec.from_file(str(YANSHEE_XML))

  # Un punto en el centro de cada suela, para medir la altura y velocidad del pie.
  for site, geom_name in zip(FOOT_SITES, FOOT_GEOMS, strict=True):
    geom = spec.geom(geom_name)
    down = np.zeros(3)
    mujoco.mju_rotVecQuat(down, np.array([0.0, 0.0, -geom.size[2]]), geom.quat)
    geom.parent.add_site(name=site, pos=geom.pos + down, quat=geom.quat)

  # Sensores con los nombres que espera mjlab.
  sensor, obj = mujoco.mjtSensor, mujoco.mjtObj
  spec.add_sensor(name="imu_ang_vel", type=sensor.mjSENS_GYRO, objtype=obj.mjOBJ_SITE, objname="imu")
  spec.add_sensor(name="imu_lin_vel", type=sensor.mjSENS_VELOCIMETER, objtype=obj.mjOBJ_SITE, objname="imu")
  return spec


# Postura inicial: rodillas flexionadas y brazos separados 0.2 rad del cuerpo. En 0
# los hombros estarían justo en su tope (rango 0 a 3.15). Las demás, a 0.
HOME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.283),
  joint_pos={
    r".*_hip_pitch": -0.3,
    r".*_knee": 0.6,
    r".*_ankle_pitch": -0.3,
    r"left_shoulder_roll": 0.2,
    r"right_shoulder_roll": -0.2,
    r"(head_yaw|.*_shoulder_pitch|.*_elbow|.*_hip_roll|.*_ankle_roll)": 0.0,
  },
  joint_vel={".*": 0.0},
)

# Solo chocan las suelas: con el suelo y entre ellas. Es mucho más rápido, y el
# episodio termina por inclinación antes de que el cuerpo llegue al suelo.
FEET_ONLY = CollisionCfg(
  geom_names_expr=(r".*_foot_collision",),
  condim=3,
  priority=1,
  friction=(1.0,),
)


def get_yanshee_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_spec,
    init_state=HOME,
    collisions=(FEET_ONLY,),
    articulation=EntityArticulationInfoCfg(
      # Motores PD definidos en yanshee.xml: kp=15, kv=0.5, par máximo 1 N·m.
      # Son valores ESTIMADOS; hay que medirlos antes de usar el robot real.
      actuators=(XmlActuatorCfg(target_names_expr=(".*",)),),
      soft_joint_pos_limit_factor=0.9,
    ),
  )
