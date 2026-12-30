"""Convierte el URDF de Yanshee en un modelo MuJoCo (MJCF) apto para simular.

Lee third/Yanshee_Fzarm (sin modificarlo) y genera:
    simulate/models/yanshee.xml   robot
    simulate/models/scene.xml     robot + suelo + luces + posturas iniciales

Uso:  python simulate/src/build_model.py
"""

import math
import re
from pathlib import Path

import mujoco
import numpy as np

SIMULATE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = SIMULATE_DIR / "models"
ROBOT_DIR = SIMULATE_DIR.parent / "third/Yanshee_Fzarm/src/yanshee"
URDF = ROBOT_DIR / "robots/yanshee.urdf"
MESH_DIR = ROBOT_DIR / "meshes"
MESH_DIR_REL = "../../third/Yanshee_Fzarm/src/yanshee/meshes"

# --- Parámetros ESTIMADOS: hay que medirlos en los servos reales -------------
KP = 15.0            # rigidez del servo [N·m/rad]
KV = 0.5             # amortiguamiento del servo [N·m·s/rad]
MAX_TORQUE = 1.0     # par máximo [N·m] (campo "effort" del URDF)
ARMATURE = 0.003     # inercia reflejada del motor [kg·m²]
FRICTIONLOSS = 0.03  # fricción seca [N·m]
FOOT_FRICTION = 1.0

# En el URDF, el cero de la cadera derecha está girado respecto a la izquierda:
# la rodilla queda en (0.049769, 0.0032671) en vez de (0.049876, 0).
RIGHT_HIP_OFFSET = math.atan2(0.0032671, 0.049769)

# Nombre en el URDF -> nombre descriptivo
JOINT_NAMES = {"head_joint": "head_yaw"}
for _side in ("left", "right"):
    JOINT_NAMES |= {
        f"{_side}_arm1_joint": f"{_side}_shoulder_pitch",
        f"{_side}_arm2_joint": f"{_side}_shoulder_roll",
        f"{_side}_arm3_joint": f"{_side}_elbow",
        f"{_side}_leg1_joint": f"{_side}_hip_roll",
        f"{_side}_leg2_joint": f"{_side}_hip_pitch",
        f"{_side}_leg3_joint": f"{_side}_knee",
        f"{_side}_leg4_joint": f"{_side}_ankle_pitch",
        f"{_side}_leg5_joint": f"{_side}_ankle_roll",
    }

# Posturas iniciales [rad]. Las articulaciones que no aparecen valen 0.
CROUCH = 0.3
KEYFRAMES = {
    "home": {
        f"{side}_{joint}": value
        for side in ("left", "right")
        for joint, value in (("hip_pitch", -CROUCH), ("knee", 2 * CROUCH), ("ankle_pitch", -CROUCH))
    },
    "zero": {},
}


def load_urdf() -> mujoco.MjSpec:
    text = URDF.read_text()
    # Bloques exclusivos de Gazebo/ROS.
    text = re.sub(r"<gazebo.*?</gazebo>", "", text, flags=re.S)
    text = re.sub(r"<transmission.*?</transmission>", "", text, flags=re.S)
    # El damping=5 del URDF bloquearía las articulaciones; se usa KV.
    text = re.sub(r"<dynamics.*?/>", "", text, flags=re.S)
    # Soltar el torso, que está anclado al mundo.
    text, n = re.subn(r'<link name="world"/>\s*<joint name="world_joint".*?</joint>', "", text, flags=re.S)
    assert n == 1, "no se encontró world_joint en el URDF"
    # Liberar las piernas, que están como "fixed".
    text, n = re.subn(r'(name="(?:left|right)_leg\d_joint"\s*type=)"fixed"', r'\1"revolute"', text)
    assert n == 10, f"se esperaban 10 articulaciones de pierna fijas, hay {n}"
    text = text.replace("package://yanshee/meshes/", "")
    compiler = f'<mujoco><compiler meshdir="{MESH_DIR}" discardvisual="true" fusestatic="false"/></mujoco>'
    text = re.sub(r'(<robot\s+name="yanshee">)', lambda m: m[1] + compiler, text)
    return mujoco.MjSpec.from_string(text)


def align_right_hip(spec: mujoco.MjSpec) -> None:
    """Lleva el cero de la cadera derecha a la vertical, como la izquierda."""
    half = RIGHT_HIP_OFFSET / 2
    thigh, shin = spec.body("right_leg2_Link"), spec.body("right_leg3_Link")
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, thigh.quat, np.array([math.cos(half), 0, 0, -math.sin(half)]))
    thigh.quat = quat.copy()
    mujoco.mju_mulQuat(quat, np.array([math.cos(half), 0, 0, math.sin(half)]), shin.quat)
    shin.quat = quat.copy()
    spec.joint("right_leg3_joint").axis = [0, 0, -1]  # quita una inclinación de 0.04°


def setup_joints(spec: mujoco.MjSpec) -> None:
    """Renombra y unifica signos: + es giro sobre +x (roll), +y (pitch) o +z (yaw)."""
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # En el orden del modelo, para que ctrl[i] corresponda a qpos[7 + i].
    for old in [model.joint(i).name for i in range(1, model.njnt)]:
        new = JOINT_NAMES[old]
        joint = spec.joint(old)
        axis = data.xaxis[model.joint(old).id]
        if axis[np.argmax(np.abs(axis))] < 0:
            joint.axis = -joint.axis
            joint.range = [-joint.range[1], -joint.range[0]]
        joint.name = new
        joint.armature = ARMATURE
        joint.frictionloss = FRICTIONLOSS
        joint.actfrcrange = [-MAX_TORQUE, MAX_TORQUE]
        joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE

        act = spec.add_actuator(name=new, target=new, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=KP, kv=KV)
        act.ctrlrange = joint.range
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-MAX_TORQUE, MAX_TORQUE]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE


def sole_box(model: mujoco.MjModel, data: mujoco.MjData, body: str):
    """Caja (pos, quat, semiejes) que cubre la suela, en el marco del pie."""
    bid = model.body(body).id
    gid = model.body_geomadr[bid]
    mid = model.geom_dataid[gid]
    adr, num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    verts = model.mesh_vert[adr : adr + num] @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
    bottom = verts[:, 2].min()
    sole = verts[verts[:, 2] < bottom + 0.003]
    lo, hi = sole.min(0), sole.max(0)
    lo[2], hi[2] = bottom, bottom + 0.01
    rot = data.xmat[bid].reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.T.flatten())
    return rot.T @ ((lo + hi) / 2 - data.xpos[bid]), quat, (hi - lo) / 2


def setup_geoms(spec: mujoco.MjSpec) -> None:
    """Separa malla visual (grupo 2) y colisión (grupo 3); suela = caja."""
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for body in spec.bodies[1:]:
        old = body.geoms[0]
        mesh, short = old.meshname, body.name.removesuffix("_Link").removesuffix("_link")
        foot = body.name.endswith("leg5_Link")
        box = sole_box(model, data, body.name) if foot else None
        spec.delete(old)
        dark = foot or body.name.startswith("head")
        body.add_geom(
            name=f"{short}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh,
            contype=0, conaffinity=0, group=2, mass=0,
            rgba=[0.2, 0.45, 0.8, 1] if dark else [0.88, 0.89, 0.92, 1],
        )
        if foot:
            pos, quat, size = box
            body.add_geom(
                name=f"{short.split('_')[0]}_foot_collision", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos, quat=quat, size=size, group=3, mass=0, priority=1,
                friction=[FOOT_FRICTION, 0.005, 0.0001], rgba=[0.9, 0.3, 0.3, 0.5],
            )
        else:
            body.add_geom(
                name=f"{short}_collision", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh,
                group=3, mass=0, rgba=[0.9, 0.3, 0.3, 0.5],
            )
    for mesh in spec.meshes:
        mesh.maxhullvert = 64


def setup_sensors(spec: mujoco.MjSpec) -> None:
    # La posición real de la IMU no está documentada: se supone en el origen del torso.
    spec.body("base_link").add_site(name="imu", pos=[0, 0, 0], size=[0.005] * 3, group=4)
    S = mujoco.mjtSensor
    for name, kind in (
        ("imu_gyro", S.mjSENS_GYRO),
        ("imu_accel", S.mjSENS_ACCELEROMETER),
        ("imu_quat", S.mjSENS_FRAMEQUAT),
        ("imu_linvel", S.mjSENS_VELOCIMETER),
    ):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")


def standing_qpos(model: mujoco.MjModel, pose: dict[str, float]) -> np.ndarray:
    """qpos con la postura dada y las suelas apoyadas en z=0."""
    data = mujoco.MjData(model)
    for name, value in pose.items():
        data.joint(name).qpos = value
    mujoco.mj_forward(model, data)
    lowest = math.inf
    for side in ("left", "right"):
        geom = model.geom(f"{side}_foot_collision")
        extent = np.abs(data.geom_xmat[geom.id].reshape(3, 3)[2]) @ geom.size
        lowest = min(lowest, data.geom_xpos[geom.id][2] - extent)
    data.qpos[2] -= lowest
    return data.qpos.copy()


def scene_xml(model: mujoco.MjModel) -> str:
    keys = []
    for name, pose in KEYFRAMES.items():
        qpos = standing_qpos(model, pose)
        fmt = lambda v: " ".join(f"{x:.6g}" for x in v)
        keys.append(f'    <key name="{name}" qpos="{fmt(qpos)}" ctrl="{fmt(qpos[7:])}"/>')
    return f"""<!-- Generado por simulate/src/build_model.py. No editar a mano. -->
<mujoco model="yanshee_scene">
  <include file="yanshee.xml"/>

  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <statistic center="0 0 0.2" extent="0.6"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="140" elevation="-15" offwidth="1280" offheight="960"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="grid" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" width="300" height="300"/>
    <material name="grid" texture="grid" texuniform="true" texrepeat="5 5" reflectance="0.1"/>
  </asset>

  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid"/>
  </worldbody>

  <keyframe>
{chr(10).join(keys)}
  </keyframe>
</mujoco>
"""


def main() -> None:
    spec = load_urdf()
    spec.modelname = "yanshee"
    spec.compiler.discardvisual = False  # solo se usó para leer una malla por pieza
    spec.body("base_link").add_freejoint(name="root")
    align_right_hip(spec)
    setup_joints(spec)
    setup_geoms(spec)
    setup_sensors(spec)
    model = spec.compile()

    MODELS_DIR.mkdir(exist_ok=True)
    xml = spec.to_xml().replace(str(MESH_DIR), MESH_DIR_REL)
    assert MESH_DIR_REL in xml, "no se pudo hacer relativa la ruta de las mallas"
    header = "<!-- Generado por simulate/src/build_model.py. No editar a mano. -->\n"
    (MODELS_DIR / "yanshee.xml").write_text(header + xml)
    (MODELS_DIR / "scene.xml").write_text(scene_xml(model))

    # Comprobar que lo escrito en disco carga.
    model = mujoco.MjModel.from_xml_path(str(MODELS_DIR / "scene.xml"))
    assert [model.actuator(i).name for i in range(model.nu)] == [
        model.joint(i).name for i in range(1, model.njnt)
    ], "actuadores y articulaciones en distinto orden"
    print(f"OK: {MODELS_DIR}/yanshee.xml y scene.xml")
    print(f"    {model.nu} actuadores, masa {model.body_mass.sum():.3f} kg")


if __name__ == "__main__":
    main()
