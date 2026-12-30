# yanshee_rl

Aprendizaje por refuerzo (RL) para el robot humanoide Yanshee de UBTECH, simulado en MuJoCo.
El objetivo es entrenar políticas de locomoción y llevarlas al robot real, con un enfoque similar al de
[microduck_rl](https://github.com/pollen-robotics/microduck_rl).

## Estado actual

| Parte | Estado |
|---|---|
| Modelo de Yanshee en MuJoCo (17 servos, base flotante, IMU) | Hecho |
| Simulador con movimientos predefinidos y control manual | Hecho |
| Dependencias para entrenar (`requirements.txt`) | Hecho |
| Entorno de RL y entrenamiento | Pendiente |
| Medición de los servos reales | Pendiente |
| Exportación a ONNX y prueba en el robot | Pendiente |

El robot se mantiene de pie, hace sentadillas, saluda y se balancea con trayectorias fijas.
**Todavía no camina**: no hay ninguna política entrenada.

## Instalación

Requiere Python 3.12. Para entrenar hará falta una GPU NVIDIA con CUDA.

```bash
git clone https://github.com/CharlyCS/yanshee_rl.git
cd yanshee_rl
conda create -n yanshee_rl python=3.12
conda activate yanshee_rl
pip install -r requirements.txt
```

## Simular

```bash
python simulate/src/simulate.py                  # de pie
python simulate/src/simulate.py --motion squat   # sentadillas
python simulate/src/simulate.py --motion manual  # mover cada servo a mano
```

Más opciones y detalles del modelo en [simulate/README.md](simulate/README.md).

## Estructura

```
yanshee_rl/
├── requirements.txt        dependencias
├── simulate/               simulador y modelo de MuJoCo
└── third/Yanshee_Fzarm/    URDF y mallas originales
```

## Limitaciones conocidas

- El par, la rigidez y la fricción de los servos son estimaciones, no medidas.
- Los límites de giro de las piernas vienen del URDF y no están verificados en el robot.
- Los signos de giro del modelo pueden no coincidir con los del robot real.
- Las piernas no tienen giro de cadera (yaw), lo que dificultará girar al caminar.
- No se conoce la frecuencia de control que admite el robot real.

## Créditos

El URDF y las mallas proceden de [shaoyiwork/Yanshee_Fzarm](https://github.com/shaoyiwork/Yanshee_Fzarm).
Los cambios sobre el original se registran en [third/Yanshee_Fzarm/README.md](third/Yanshee_Fzarm/README.md).
