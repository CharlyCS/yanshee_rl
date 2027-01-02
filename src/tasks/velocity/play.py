"""Muestra una política entrenada. Sin --checkpoint-file, usa el último entrenamiento.

Desde la carpeta yanshee_rl, con el entorno de conda yanshee_rl:

    python -m src.tasks.velocity.play Ubitech-Yanshee-Flat --num-envs 4
"""

import sys

from mjlab.scripts.play import main

import src.tasks.velocity.config  # noqa: F401  (registra la tarea)
from src.tasks.velocity.checkpoints import latest_checkpoint

if __name__ == "__main__":
  # --agent zero/random y --help no necesitan una política.
  if not any(a.startswith(("--checkpoint-file", "--agent", "--help", "-h")) for a in sys.argv[1:]):
    checkpoint = latest_checkpoint()
    print(f"[INFO] Política: {checkpoint}")
    sys.argv += ["--checkpoint-file", str(checkpoint)]
  main()
