"""Entrena a Yanshee con PPO.

Desde la carpeta yanshee_rl, con el entorno de conda yanshee_rl:

    python -m src.tasks.velocity.train Ubitech-Yanshee-Flat --env.scene.num-envs 2048

Los resultados se guardan en logs/rsl_rl/yanshee_velocity/.
"""

from mjlab.scripts.train import main

import src.tasks.velocity.config  # noqa: F401  (registra la tarea)

if __name__ == "__main__":
  main()
