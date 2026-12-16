from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

from unitree_vision_rl.algorithm.config import RslRlDistillationRunnerCfg
from unitree_vision_rl.algorithm.distillation import RslRlDistillationAlgorithmCfg

CNN_CFG = {
  "output_channels": [16, 32],
  "kernel_size": [3, 3],
  "stride": [2, 2],
  "padding": "none",
  "max_pool": True,
  "activation": "relu",
}


def unitree_go2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="go2_velocity",
    logger="wandb",
    wandb_project="unitree-go2-vision-rl",
    wandb_tags=("go2", "velocity"),
    upload_model=True,
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=10_000,
  )


# robust teacher. entropy_coef 0.005 collapsed exploration (robust-teacher-1 never left
# terrain level 0), so it stays at the default 0.01 until each robust change is tested
def unitree_go2_robust_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_go2_ppo_runner_cfg()
  cfg.wandb_tags = ("go2", "velocity", "robust")
  return cfg


def unitree_go2_student_runner_cfg() -> RslRlDistillationRunnerCfg:
  return RslRlDistillationRunnerCfg(
    student=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      cnn_cfg=CNN_CFG,
      class_name="CNNModel",
      # rollout noise only; distillation never trains std. ~teacher's final PPO std
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.5,
        "std_type": "scalar",
      },
    ),
    teacher=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    algorithm=RslRlDistillationAlgorithmCfg(
      num_learning_epochs=5,
      gradient_length=15,
      learning_rate=1.0e-3,
      max_grad_norm=1.0,
      loss_type="huber",  # or "mse"
      optimizer="adam",
    ),
    obs_groups={
      "student": ("student", "camera"),
      "teacher": ("teacher",),
    },
    experiment_name="go2_velocity-student",
    logger="wandb",
    wandb_project="unitree-go2-vision-rl",
    wandb_tags=("go2", "velocity", "student", "cnn"),
    upload_model=True,
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=10_000,
  )


# custom CNN/RNN Model
def unitree_go2_RNN_student_runner_cfg() -> RslRlDistillationRunnerCfg:
  return RslRlDistillationRunnerCfg(
    student=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      cnn_cfg=CNN_CFG,
      class_name="unitree_vision_rl.algorithm.models:CNNRNNModel",
      # rollout noise only; distillation never trains std. ~teacher's final PPO std
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.5,
        "std_type": "scalar",
      },
      rnn_type="lstm",
      rnn_hidden_dim=256,
      rnn_num_layers=1,
    ),
    teacher=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    algorithm=RslRlDistillationAlgorithmCfg(
      num_learning_epochs=5,
      gradient_length=15,
      learning_rate=1.0e-3,
      max_grad_norm=1.0,
      loss_type="huber",  # or "mse"
      optimizer="adam",
    ),
    obs_groups={
      "student": ("student", "camera"),
      "teacher": ("teacher",),
    },
    experiment_name="go2_velocity-student",
    logger="wandb",
    wandb_project="unitree-go2-vision-rl",
    wandb_tags=("go2", "velocity", "student", "cnn/rnn"),
    upload_model=True,
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=10_000,
  )


# stairs teacher
def unitree_go2_stairs_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_go2_ppo_runner_cfg()
  cfg.wandb_tags = ("go2", "velocity", "robust", "stairs")
  return cfg


# stairs students
def unitree_go2_stairs_student_runner_cfg() -> RslRlDistillationRunnerCfg:
  cfg = unitree_go2_student_runner_cfg()
  cfg.student.distribution_cfg["init_std"] = 0.2
  cfg.wandb_tags = ("go2", "velocity", "student", "cnn", "stairs")
  return cfg


def unitree_go2_RNN_stairs_student_runner_cfg() -> RslRlDistillationRunnerCfg:
  cfg = unitree_go2_RNN_student_runner_cfg()
  cfg.student.distribution_cfg["init_std"] = 0.2
  cfg.wandb_tags = ("go2", "velocity", "student", "cnn/rnn", "stairs")
  return cfg


# DeFM students: RNN robust D435 student (student-9), CNN -> frozen DeFM encoder
def unitree_go2_RNN_defm_student_runner_cfg(
  variant: str,
) -> RslRlDistillationRunnerCfg:
  cfg = unitree_go2_RNN_student_runner_cfg()
  cfg.student.class_name = "unitree_vision_rl.algorithm.models:DeFMFeatRNNModel"
  # cutoff and image shape must match the d435 DeFM env (export-time encoder)
  cfg.student.cnn_cfg = {
    "defm_variant": variant,
    "cutoff_distance": 2.0,
    "image_shape": (128, 224),
  }
  cfg.wandb_tags = ("go2", "velocity", "student", "defm", variant, "robust")
  return cfg


# DeFM cut after stage 3: spatial C4 map -> trainable head -> LSTM (student-12)
def unitree_go2_RNN_defm_spatial_student_runner_cfg(
  variant: str,
) -> RslRlDistillationRunnerCfg:
  cfg = unitree_go2_RNN_student_runner_cfg()
  cfg.student.class_name = "unitree_vision_rl.algorithm.models:DeFMSpatialRNNModel"
  cfg.student.cnn_cfg = {
    "defm_variant": variant,
    "cutoff_distance": 2.0,
    "image_shape": (128, 224),
    "head_channels": 32,
  }
  cfg.wandb_tags = ("go2", "velocity", "student", "defm", variant, "c4", "robust")
  return cfg
