# yanshee_rl

Reinforcement learning (RL) for UBTECH's Yanshee humanoid robot, simulated in MuJoCo.
The goal is to train locomotion policies and deploy them on the real robot, following an approach similar to
[microduck_rl](https://github.com/pollen-robotics/microduck_rl).

## Current status

| Component | Status |
|---|---|
| Yanshee model in MuJoCo (17 servos, floating base, IMU) | Done |
| Simulator with predefined motions and manual control | Done |
| Training dependencies (`requirements.txt`) | Done |
| RL environment and training | To do |
| Measurements of the real servos | To do |
| ONNX export and tests on the robot | To do |

The robot can stand, squat, wave and sway by following fixed trajectories.
**It does not walk yet**: no policy has been trained.

## Installation

Requires Python 3.12. Training will also need an NVIDIA GPU with CUDA.

```bash
git clone https://github.com/CharlyCS/yanshee_rl.git
cd yanshee_rl
conda create -n yanshee_rl python=3.12
conda activate yanshee_rl
pip install -r requirements.txt
```

## Running the simulator

```bash
python simulate/src/simulate.py                  # stand
python simulate/src/simulate.py --motion squat   # squats
python simulate/src/simulate.py --motion manual  # move each servo by hand
```

See [simulate/README.md](simulate/README.md) (in Spanish) for more options and details about the model.

## Project structure

```
yanshee_rl/
├── requirements.txt        dependencies
├── simulate/               simulator and MuJoCo model
└── third/Yanshee_Fzarm/    original URDF and meshes
```

## Known limitations

- Servo torque, stiffness and friction are estimates, not measurements.
- The leg joint limits come from the URDF and have not been verified on the robot.
- Joint sign conventions in the model may differ from those of the real robot.
- The legs have no hip yaw joint, which will make turning while walking harder.
- The control rate supported by the real robot is unknown.

## Credits

The URDF and meshes come from [shaoyiwork/Yanshee_Fzarm](https://github.com/shaoyiwork/Yanshee_Fzarm).
Changes to the original are logged in [third/Yanshee_Fzarm/README.md](third/Yanshee_Fzarm/README.md) (in Spanish).
