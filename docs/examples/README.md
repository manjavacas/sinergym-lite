# Examples

This page lists ready-to-run examples: YAML configurations of `scripts/rl.py` with other
algorithms, environments, rewards, observations and time steps, configurations of
`scripts/rl_tuning.py`, and Python scripts that use the environments, wrappers, reward
functions and controllers directly. Run them from the repository root; results and
EnergyPlus files are written to `out/`.

**Contents**

- [Configurations of rl.py](#configurations-of-rlpy)
- [Configurations of rl_tuning.py](#configurations-of-rl_tuningpy)
- [Python scripts](#python-scripts)

## Configurations of rl.py

```bash
uv run python scripts/rl.py --config docs/examples/<file>.yaml
```

Keys left out take the values of [Reinforcement learning](../controllers/rl.md#configuration).

| File | Algorithm | Environment | What it shows |
|---|---|---|---|
| [sac_tuned.yaml](sac_tuned.yaml) | SAC | continuous | Tuned hyperparameters, floor surface temperatures in the observation: the reference agent of [RL control](../controllers/rl-control.md) |
| [ppo_tuned.yaml](ppo_tuned.yaml) | PPO | continuous | Tuned hyperparameters, gSDE exploration, 4 parallel training environments ([RL control](../controllers/rl-control.md)) |
| [sac_continuous.yaml](sac_continuous.yaml) | SAC | continuous | Off-policy agent with a `Box` action space and a larger network |
| [dqn_discrete.yaml](dqn_discrete.yaml) | DQN | discrete | `Discrete(672)` action space (`MultiDiscreteToDiscrete`) |
| [td3_discrete.yaml](td3_discrete.yaml) | TD3 | discrete | `Box` agent on the discrete environment (`MultiDiscreteToBox`), Gaussian action noise |
| [ppo_comfort_priority.yaml](ppo_comfort_priority.yaml) | PPO | discrete | `ComfortPriorityReward`, energy weight 0.3, comfort range [20, 22] °C |
| [ppo_random_setpoints.yaml](ppo_random_setpoints.yaml) | PPO | discrete | Random setpoints every 12 h on average, observed by the agent |
| [ppo_15min_control.yaml](ppo_15min_control.yaml) | PPO | discrete | One action every 15 minutes (4 simulation steps and 4 actions per hour) |
| [ppo_10min_simulation.yaml](ppo_10min_simulation.yaml) | PPO | discrete | 10-minute simulation step, each action held for 3 simulation steps |
| [recurrent_ppo.yaml](recurrent_ppo.yaml) | RecurrentPPO | discrete | LSTM policy with a reduced observation |
| [ppo_parallel.yaml](ppo_parallel.yaml) | PPO | discrete | 4 training environments simulated in parallel |
| [quick_test.yaml](quick_test.yaml) | PPO | discrete | 2-week episodes and short training to check a setup |

## Configurations of rl_tuning.py

```bash
uv run python scripts/rl_tuning.py --config docs/examples/tuning/<file>.yaml
```

Each file is a configuration of `rl.py` with a `tuning` section
([Hyperparameter tuning](../controllers/tuning.md)).

| File | Algorithm | Environment | What it shows |
|---|---|---|---|
| [quick_tune.yaml](tuning/quick_tune.yaml) | PPO | discrete | Short study to check a setup: 2-week episodes, 6 random trials without pruning (about 2 minutes) |
| [sac_continuous.yaml](tuning/sac_continuous.yaml) | SAC | continuous | Off-policy search space (batch size, `tau`, `train_freq`, `ent_coef`...), tuned on January with `MedianPruner` |
| [ppo_hyperband.yaml](tuning/ppo_hyperband.yaml) | PPO | discrete | 4 training environments per trial, `HyperbandPruner`, settings of the agent in the search space, `--workers 2` |
| [sac_season.yaml](tuning/sac_season.yaml) | SAC | continuous | Full heating seasons: 18 trials of 6 seasons, multivariate TPE, `MedianPruner`, `--workers 2` (hyperparameters of `sac_tuned.yaml`) |
| [ppo_season.yaml](tuning/ppo_season.yaml) | PPO | continuous | Full heating seasons: 16 trials of 32 seasons in 4 environments, gSDE in the search space (hyperparameters of `ppo_tuned.yaml`) |

## Python scripts

```bash
uv run python docs/examples/<file>.py
```

| File | What it shows |
|---|---|
| [environment.py](environment.py) | `gym.make` with another run period, simulation step, control step and weather noise; control loop with a fixed action and the reward terms of `info` |
| [weather_variability.py](weather_variability.py) | Default weather noise, settings drawn for an episode, custom settings, settings of one episode and noise on a weather file without an environment |
| [stacked_wrappers.py](stacked_wrappers.py) | `RandomSetpoints`, `ObservationFilter`, `DatetimeWrapper` and `MultiDiscreteToDiscrete` stacked on one environment |
| [custom_reward.py](custom_reward.py) | Reward class derived from `LinearReward` (time-of-use electricity price) passed to `make_env` |
| [controllers.py](controllers.py) | `RadiantRBC` with other parameters and a controller written as a function, evaluated on two seeds and saved for `plot_stats.py` |
| [train_sb3.py](train_sb3.py) | stable-baselines3 training without `rl.py`: wrappers, `VecNormalize`, PPO and a deterministic episode |
| [parallel_envs.py](parallel_envs.py) | 4 environments simulated in parallel (`SubprocVecEnv`) and PPO trained on them |
