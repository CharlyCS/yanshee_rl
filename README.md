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
| Corrected URDF, standing in Isaac Sim | Done |
| RL environment and PPO training (flat ground, forward walking) | Done |
| ONNX export of the policy | Done |
| Policy tested in Isaac Sim | To do |
| Measurements of the real servos | To do |
| Tests on the real robot | To do |

**Yanshee walks forward in simulation**, on flat ground and at up to 0.25 m/s. It has not been tested on the real robot.

![Yanshee running the trained walking policy in the MuJoCo viewer](img/walking_first_steps.png)

*Yanshee's first steps: the trained policy running in the MuJoCo viewer.*

Results of the best policy so far (32 robots per speed, 10 s each, no falls):

| Commanded speed | Actual speed | With sensor noise and pushes |
|---|---|---|
| 0 m/s | 0.000 m/s | 0.000 m/s |
| 0.10 m/s | 0.095 m/s | 0.097 m/s |
| 0.20 m/s | 0.202 m/s | 0.195 m/s |
| 0.25 m/s | 0.249 m/s | 0.243 m/s |

## Installation

Requires Python 3.12. Training also needs an NVIDIA GPU with CUDA.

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

## Training a walking policy

Run these commands from the repository root, with the `yanshee_rl` environment active.

```bash
# Train (about 0.85 s per iteration and 1 GB of GPU memory on an RTX 4050 Laptop)
python -m src.tasks.velocity.train Ubitech-Yanshee-Flat --env.scene.num-envs 2048

# Watch the latest policy in MuJoCo
python -m src.tasks.velocity.play Ubitech-Yanshee-Flat --num-envs 4 --viewer native

# Measure it in the terminal, without and with sensor noise and pushes
python -m src.tasks.velocity.evaluate
python -m src.tasks.velocity.evaluate --hard

# Plot the training curves
tensorboard --logdir logs/rsl_rl/yanshee_velocity
```

`play` and `evaluate` use the most recent checkpoint in `logs/`, so train first or pass `--checkpoint-file`.
Checkpoints are saved every 100 iterations, together with an ONNX export. The results above come from iteration 400.

### The algorithm

Training uses PPO (Proximal Policy Optimization) from RSL-RL, **without changes to the algorithm itself**.
What this project adapts is everything around it: the robot model, observations, rewards, randomization and
network size. Most reward functions come from mjlab, and the task layout and gait clock follow unitree_rl_mjlab.
The yaw-tracking reward and the evaluation script were written for Yanshee.

The policy reads 62 values (IMU, joints, commanded speed, gait clock and previous action) and outputs 17 joint
targets at 50 Hz. The full process, including the failed attempts, is described in
[docs/Algoritmo_PPO_Yanshee.docx](docs/Algoritmo_PPO_Yanshee.docx) (in Spanish).

## Isaac Sim

`scripts/simulate_isaac.py` loads the robot in Isaac Sim and holds a standing pose. It does not run the walking policy.
It needs a separate environment with Isaac Sim 5.1 and Isaac Lab 2.3.2 (Python 3.11), called `env_isaaclab` here:

```bash
conda activate env_isaaclab
python scripts/simulate_isaac.py                         # with a window
python scripts/simulate_isaac.py --headless --push 0.2   # no window, with a push
```

## Project structure

```
yanshee_rl/
├── requirements.txt        dependencies
├── docs/                   Word guides, in Spanish (setup, balance theory, algorithm)
├── img/                    images used in this README
├── scripts/                Isaac Sim script
├── simulate/               simulator with predefined motions
├── src/
│   ├── assets/models/      corrected URDF and MuJoCo model used for training
│   └── tasks/velocity/     walking task: train, play and evaluate
│       ├── config/         robot, task and PPO settings
│       └── mdp/            gait clock and yaw reward
└── third/Yanshee_Fzarm/    original URDF and meshes
```

## Known limitations

- The policy only walks forward on flat ground. It lifts its feet about 10 mm, half of the 20 mm target.
- Only the soles of the feet collide during training; contact between legs or arms is ignored.
- Servo torque, stiffness and friction are estimates, not measurements.
- The leg joint limits come from the URDF and have not been verified on the robot.
- Joint sign conventions in the model may differ from those of the real robot.
- The legs have no hip yaw joint, which makes turning while walking harder.
- The control rate supported by the real robot is unknown.

## Credits

The URDF and meshes come from [shaoyiwork/Yanshee_Fzarm](https://github.com/shaoyiwork/Yanshee_Fzarm).
Changes to the original are logged in [third/Yanshee_Fzarm/README.md](third/Yanshee_Fzarm/README.md) (in Spanish).

Training is built on:

- [RSL-RL](https://github.com/leggedrobotics/rsl_rl) (BSD-3-Clause): PPO implementation.
- [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0): RL environment and most reward functions, on top of MuJoCo-Warp.
- [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) (Apache-2.0): task layout, gait clock idea and starting parameters.
