# Simulación de Yanshee en MuJoCo

Modelo de Yanshee con base flotante y sus 17 servos, listo para simular y como base para RL.

## Uso

```bash
conda activate yanshee_rl
python simulate/src/simulate.py
```

| Opción | Efecto |
|---|---|
| `--motion stand` | De pie (por defecto) |
| `--motion squat` | Sentadillas |
| `--motion wave` | Saluda con el brazo derecho |
| `--motion sway` | Balanceo lateral |
| `--motion manual` | Mover cada servo con los deslizadores del panel *Control* |
| `--headless --duration 20` | Sin ventana; imprime un resumen y devuelve error si se cae |

Teclas: `Espacio` pausa, `R` reinicia, `P` da un empujón.

Los movimientos son trayectorias fijas, sin equilibrio activo. Caminar requerirá una política de RL.

## Archivos

- `src/build_model.py`: genera `models/` a partir del URDF de `third/Yanshee_Fzarm`, sin modificarlo.
- `src/simulate.py`: simulador.
- `models/yanshee.xml`, `models/scene.xml`: generados. No editarlos a mano; cambiar `build_model.py` y ejecutar `python simulate/src/build_model.py`.

## Diferencias con el URDF original

- Torso libre (estaba anclado al mundo) y piernas móviles (estaban fijas).
- Gravedad de -9.81.
- Cero de la cadera derecha alineado con la izquierda (había 3,8° de diferencia).
- Signos unificados: positivo es giro sobre +x (roll), +y (pitch) o +z (yaw) en ambos lados. **Pueden no coincidir con los del robot real.**
- Suelas simplificadas a cajas; se añade una IMU.

## Valores estimados, pendientes de medir

Están al principio de `build_model.py`: par máximo (1 N·m), rigidez, amortiguamiento, inercia del motor y fricciones.
También faltan por confirmar los límites de las piernas (±1,58 rad en el URDF) y la posición de la IMU.
