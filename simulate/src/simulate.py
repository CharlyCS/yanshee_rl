"""Simula a Yanshee en MuJoCo.

    python simulate/src/simulate.py                       # de pie
    python simulate/src/simulate.py --motion squat        # sentadillas
    python simulate/src/simulate.py --motion manual       # mover cada servo a mano
    python simulate/src/simulate.py --headless            # sin ventana, imprime un resumen

Teclas en la ventana:  Espacio = pausa   R = reiniciar   P = empujón
"""

import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

SCENE = Path(__file__).resolve().parents[1] / "models/scene.xml"
CONTROL_HZ = 50  # frecuencia a la que se mandan órdenes, como hará la política de RL
PUSH_SPEED = 0.25  # velocidad lateral que añade un empujón [m/s]


def squat(t: float) -> dict[str, float]:
    bend = 0.3 * (1 - math.cos(2 * math.pi * 0.4 * t)) / 2
    return {
        f"{side}_{joint}": gain * bend
        for side in ("left", "right")
        for joint, gain in (("hip_pitch", -1), ("knee", 2), ("ankle_pitch", -1))
    }


def wave(t: float) -> dict[str, float]:
    raise_arm = min(t, 1.0)
    return {
        "right_shoulder_roll": -2.4 * raise_arm,
        "right_elbow": 0.5 * raise_arm * math.sin(2 * math.pi * t),
        "head_yaw": 0.3 * raise_arm * math.sin(math.pi * t),
    }

def wave_proto(t: float) -> dict[str, float]:
    raise_arm = min(t, 1.0)
    return {
        "right_shoulder_roll": -0.4 * raise_arm,
        "right_elbow": 0.5 * raise_arm * math.sin(2 * math.pi * t),
        "head_yaw": 0.3 * raise_arm * math.sin(math.pi * t),
    }


def sway(t: float) -> dict[str, float]:
    lean = 0.08 * math.sin(2 * math.pi * 0.4 * t)
    return {
        f"{side}_{joint}": gain * lean
        for side in ("left", "right")
        for joint, gain in (("hip_roll", 1), ("ankle_roll", -1))
    }


# Cada movimiento devuelve desplazamientos [rad] respecto a la postura "home".
MOTIONS = {"stand": lambda t: {}, "squat": squat, "wave": wave, "sway": sway, "wave_proto": wave_proto}


class Simulation:
    def __init__(self, motion: str):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.motion = MOTIONS.get(motion)  # None = manual
        self.home = self.model.key("home").ctrl.copy()
        self.decimation = round(1 / CONTROL_HZ / self.model.opt.timestep)
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)

    def push(self) -> None:
        self.data.qvel[1] += PUSH_SPEED

    def control_step(self) -> None:
        """Un ciclo de control: fija los objetivos y avanza la física."""
        if self.motion is not None:
            ctrl = self.home.copy()
            for name, offset in self.motion(self.data.time).items():
                ctrl[self.model.actuator(name).id] += offset
            low, high = self.model.actuator_ctrlrange.T
            self.data.ctrl[:] = np.clip(ctrl, low, high)
        mujoco.mj_step(self.model, self.data, self.decimation)

    @property
    def upright(self) -> float:
        """1 = vertical, 0 = tumbado."""
        return float(self.data.body("base_link").xmat[8])


def run_headless(sim: Simulation, duration: float) -> bool:
    peak, lowest = np.zeros(sim.model.nu), 1.0
    for _ in range(round(duration * CONTROL_HZ)):
        sim.control_step()
        peak = np.maximum(peak, np.abs(sim.data.actuator_force))
        lowest = min(lowest, sim.upright)
    fell = lowest < 0.7
    top = int(peak.argmax())
    print(f"{'SE CAYÓ' if fell else 'EN PIE'} tras {duration:g} s")
    print(f"  altura del torso   {sim.data.qpos[2]:.3f} m")
    print(f"  verticalidad mín.  {lowest:.3f}")
    print(f"  par máximo         {peak[top]:.2f} N·m ({sim.model.actuator(top).name})")
    return not fell


def run_viewer(sim: Simulation) -> None:
    pending: list[str] = []  # el callback corre en otro hilo: solo encola
    paused = False
    actions = {32: "pause", ord("R"): "reset", ord("P"): "push"}

    def on_key(key: int) -> None:
        if key in actions:
            pending.append(actions[key])

    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=on_key) as viewer:
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                while pending:
                    action = pending.pop(0)
                    if action == "pause":
                        paused = not paused
                    elif action == "reset":
                        sim.reset()
                    else:
                        sim.push()
                if not paused:
                    sim.control_step()
            viewer.sync()
            time.sleep(max(0.0, 1 / CONTROL_HZ - (time.perf_counter() - start)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulador de Yanshee en MuJoCo")
    parser.add_argument("--motion", choices=[*MOTIONS, "manual"], default="stand")
    parser.add_argument("--headless", action="store_true", help="sin ventana")
    parser.add_argument("--duration", type=float, default=10.0, help="segundos (solo con --headless)")
    args = parser.parse_args()

    sim = Simulation(args.motion)
    if args.headless:
        raise SystemExit(0 if run_headless(sim, args.duration) else 1)
    run_viewer(sim)


if __name__ == "__main__":
    main()
