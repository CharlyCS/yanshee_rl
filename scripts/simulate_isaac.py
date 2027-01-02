"""Simula a Yanshee de pie en Isaac Sim.

Los 17 motores mantienen una postura fija. No hay RL: sirve para comprobar
que el modelo del robot funciona antes de entrenar.

Uso (con el entorno de conda env_isaaclab, desde la carpeta yanshee_rl):

    python scripts/simulate_isaac.py                         # con ventana
    python scripts/simulate_isaac.py --headless              # sin ventana, 10 s
    python scripts/simulate_isaac.py --headless --push 0.2   # con un empujón
"""

import argparse
import time
from pathlib import Path

from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# 1. Opciones y arranque de Isaac Sim
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Yanshee de pie en Isaac Sim")
parser.add_argument("--duration", type=float, default=None,
                    help="segundos a simular (por defecto: 10 sin ventana; con ventana, hasta cerrarla)")
parser.add_argument("--push", type=float, default=0.0,
                    help="empujón lateral a los 2 s, en m/s (por ejemplo 0.2)")
AppLauncher.add_app_launcher_args(parser)  # añade --headless, --device, etc.
args = parser.parse_args()

# Isaac Sim tiene que arrancar ANTES de importar torch y el resto de isaaclab.
app = AppLauncher(args).app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402

# -----------------------------------------------------------------------------
# 2. Parámetros
# -----------------------------------------------------------------------------
URDF = Path(__file__).resolve().parents[1] / "src/assets/models/urdf/yanshee.urdf"

PHYSICS_DT = 0.005  # paso de física: 200 Hz
DECIMATION = 4      # pasos de física por cada orden: 200 / 4 = 50 Hz, como en RL

# Valores ESTIMADOS: hay que medirlos en los servos reales.
STIFFNESS = 15.0    # P del control PD [N·m/rad]
DAMPING = 0.5       # D del control PD [N·m·s/rad]
MAX_TORQUE = 1.0    # par máximo [N·m]
MAX_SPEED = 5.0     # velocidad máxima [rad/s]
ARMATURE = 0.003    # inercia reflejada del motor [kg·m²]

# Postura inicial [rad]: rodillas algo flexionadas. Las demás articulaciones
# quedan a 0. La rodilla y el tobillo izquierdos llevan el signo contrario a los
# derechos porque sus ejes están invertidos en el URDF.
HOME = {
    "left_leg2_joint": -0.3, "right_leg2_joint": -0.3,  # cadera
    "left_leg3_joint": -0.6, "right_leg3_joint": 0.6,   # rodilla
    "left_leg4_joint": 0.3, "right_leg4_joint": -0.3,   # tobillo
}

# -----------------------------------------------------------------------------
# 3. Configuración del robot
# -----------------------------------------------------------------------------
YANSHEE_CFG = ArticulationCfg(
    prim_path="/World/Yanshee",
    # Convierte el URDF a USD en una carpeta temporal cada vez que se ejecuta,
    # así que los cambios en el URDF se aplican solos.
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(URDF),
        fix_base=False,  # torso libre: el robot puede caerse
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=STIFFNESS, damping=DAMPING
            ),
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # Las piezas del propio robot no chocan entre sí.
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    # Con HOME, las suelas quedan apoyadas si el torso está a 0.285 m.
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.285), joint_pos=HOME),
    # Control PD: par = STIFFNESS * (objetivo - ángulo) - DAMPING * velocidad
    actuators={
        "servos": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=STIFFNESS,
            damping=DAMPING,
            effort_limit_sim=MAX_TORQUE,
            velocity_limit_sim=MAX_SPEED,
            armature=ARMATURE,
        )
    },
)


def create_scene() -> Articulation:
    """Crea el suelo, la luz y el robot."""
    # Suelo: una caja fija, cuya cara superior está en z = 0.
    floor = sim_utils.CuboidCfg(
        size=(5.0, 5.0, 0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.2, 0.28)),
    )
    floor.func("/World/Floor", floor, translation=(0.0, 0.0, -0.05))

    light = sim_utils.DomeLightCfg(intensity=2000.0)
    light.func("/World/Light", light)

    return Articulation(YANSHEE_CFG)


def reset(robot: Articulation) -> None:
    """Coloca al robot en la postura inicial, sin velocidad."""
    robot.write_root_state_to_sim(robot.data.default_root_state)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    robot.reset()


def push(robot: Articulation, speed: float) -> None:
    """Da un empujón: suma velocidad lateral (eje y) al torso."""
    velocity = robot.data.root_vel_w.clone()
    velocity[:, 1] += speed
    robot.write_root_velocity_to_sim(velocity)


def main() -> None:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYSICS_DT, device=args.device))
    sim.set_camera_view(eye=(0.8, 0.5, 0.4), target=(0.0, 0.0, 0.2))

    robot = create_scene()
    sim.reset()  # inicia la física; antes de esto robot.data no existe
    reset(robot)

    has_window = sim.has_gui()
    duration = args.duration
    if duration is None:
        duration = float("inf") if has_window else 10.0

    control_dt = PHYSICS_DT * DECIMATION
    lowest_upright = 1.0
    step = 0
    print(f"[Yanshee] {robot.num_joints} articulaciones, {robot.data.default_mass.sum():.2f} kg", flush=True)

    # -------------------------------------------------------------------------
    # 4. Bucle de simulación: una vuelta = una orden a los motores (50 Hz)
    # -------------------------------------------------------------------------
    while app.is_running() and step * control_dt < duration:
        start = time.perf_counter()

        if args.push and step == round(2.0 / control_dt):
            push(robot, args.push)
            print(f"[Yanshee] empujón de {args.push} m/s", flush=True)

        # Objetivo de los motores. Con RL, aquí irían las acciones de la política.
        robot.set_joint_position_target(robot.data.default_joint_pos)

        for i in range(DECIMATION):
            robot.write_data_to_sim()
            # Dibuja solo en el último paso de física, para ahorrar GPU.
            sim.step(render=has_window and i == DECIMATION - 1)
            robot.update(PHYSICS_DT)

        # 1 = vertical, 0 = tumbado.
        upright = -robot.data.projected_gravity_b[0, 2].item()
        lowest_upright = min(lowest_upright, upright)
        step += 1

        if step % round(1.0 / control_dt) == 0:  # una vez por segundo
            height = robot.data.root_pos_w[0, 2].item()
            print(f"[Yanshee] t={step * control_dt:5.1f} s  altura={height:.3f} m  vertical={upright:.3f}", flush=True)

        # Con ventana, no ir más rápido que el tiempo real.
        if has_window:
            time.sleep(max(0.0, control_dt - (time.perf_counter() - start)))

    result = "SE CAYÓ" if lowest_upright < 0.7 else "EN PIE"
    print(f"[Yanshee] {result} (verticalidad mínima {lowest_upright:.3f})", flush=True)

    # Sin esto, Isaac Lab se queda esperando a que se pulse "play" y no se cierra.
    sim.clear_instance()


if __name__ == "__main__":
    main()
    app.close()
