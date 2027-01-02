"""Busca la última política entrenada."""

from pathlib import Path

LOGS = Path("logs/rsl_rl/yanshee_velocity")


def latest_checkpoint() -> Path:
  checkpoints = list(LOGS.glob("*/model_*.pt"))
  if not checkpoints:
    raise SystemExit(f"No hay entrenamientos en {LOGS.resolve()}. Ejecuta antes train.")
  return max(checkpoints, key=lambda path: path.stat().st_mtime)
