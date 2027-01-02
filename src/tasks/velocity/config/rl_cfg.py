"""Configuración de PPO (RSL-RL) para Yanshee."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def ubitech_yanshee_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    # Actor: la política. Recibe observaciones y da 17 ángulos objetivo.
    actor=RslRlModelCfg(
      hidden_dims=(256, 128, 64),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,  # exploración inicial
        "std_type": "scalar",
      },
    ),
    # Crítico: estima cuánta recompensa se espera. Solo se usa al entrenar.
    critic=RslRlModelCfg(
      hidden_dims=(256, 128, 64),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      clip_param=0.2,  # límite de cambio de la política en cada actualización
      entropy_coef=0.01,  # premio por explorar
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",  # ajusta learning_rate para mantener desired_kl
      desired_kl=0.01,
      gamma=0.99,  # importancia de la recompensa futura
      lam=0.95,
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      max_grad_norm=1.0,
    ),
    experiment_name="yanshee_velocity",
    logger="tensorboard",  # local; "wandb" subiría los datos a la nube
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=1500,
  )
