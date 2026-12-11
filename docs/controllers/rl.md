# Reinforcement learning

This page describes how to train and evaluate reinforcement learning agents with
`scripts/rl.py`: the YAML configuration, the action spaces exposed to the agents and the
algorithms compatible with each environment, the observations of the agent, the training and
evaluation protocol, and the files written for each run.

**Contents**

- [Usage](#usage)
- [Configuration](#configuration)
- [Action spaces](#action-spaces)
- [Observations](#observations)
- [Training](#training)
- [Evaluation](#evaluation)
- [Outputs](#outputs)
- [Examples](#examples)

## Usage

[scripts/rl.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rl.py) trains
and evaluates any algorithm of [stable-baselines3](https://stable-baselines3.readthedocs.io/)
or [sb3-contrib](https://sb3-contrib.readthedocs.io/). Everything is set in a YAML file
(default
[scripts/config_rl.yaml](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/config_rl.yaml)):

```bash
uv run python scripts/rl.py --config scripts/config_rl.yaml
uv run python scripts/rl.py --evaluate out/results/ppo --model final
```

## Configuration

Keys left out take their default value; unknown keys raise an error.

| Key | Description | Default |
|---|---|---|
| `name` | Results folder `out/results/<name>/`; a suffix `-2`, `-3`... is added if it exists. | algorithm in lower case |
| `algorithm` | Class name in `stable_baselines3` or `sb3_contrib`. | required |
| `policy` | Policy name, e.g. `MlpPolicy` or `MlpLstmPolicy`. | `MlpPolicy` |
| `algorithm_kwargs` | Arguments of the algorithm class (see below). | `{}` |
| **`environment`** | **Environment used for training and evaluation** | |
| `id` | Registered environment (`...-discrete-v1` or `...-continuous-v1`). | `Eplus-hp_hf_heating_residential-stockholm-discrete-v1` |
| `runperiod` | `[D, M, Y, D, M, Y]`, or `null` for the heating season. | `null` |
| `simulation_steps_per_hour` | Simulation steps per hour, or `null` for the registered value (2). | `null` |
| `actions_per_hour` | Agent actions per hour, or `null` for the registered value (2). It must divide the simulation steps per hour. | `null` |
| `weather_noise` | Weather noise in the training episodes. | `true` |
| `random_setpoints` | `false`, `true` or the arguments of [`RandomSetpoints`](../environment/environments.md#random-setpoints). | `false` |
| `reward` | Reward class (`module:Class`), or `null` for the registered `LinearReward`. | `null` |
| `reward_kwargs` | Reward arguments that replace the registered ones. | `{}` |
| **`agent`** | **Spaces seen by the agent** | |
| `action_space` | `auto`, `multidiscrete`, `discrete` or `box` (see [Action spaces](#action-spaces)). | `auto` |
| `observation_variables` | List of observation variables, or `null` for all. | `null` |
| `datetime_encoding` | Encode `month`, `day_of_month` and `hour` as sine/cosine. | `true` |
| `normalize_observation` | Normalise the observations with running statistics (`VecNormalize`). | `true` |
| `normalize_reward` | Normalise the rewards during training (`VecNormalize`). | `true` |
| **`training`** | | |
| `episodes` | Training episodes, in total over all the environments. It must be a multiple of `n_envs`. | 30 |
| `n_envs` | Training environments simulated in parallel (see [Parallel environments](#parallel-environments)). | 1 |
| `seed` | Seed of the algorithm and of the training environments (`seed + i` for environment `i`). | 0 |
| `device` | Torch device. | `cpu` |
| **`evaluation`** | | |
| `every` | Training episodes between evaluations (0: only at the end). | 5 |
| `episodes` | Episodes per evaluation. | 3 |
| `seed` | Seed of the first evaluation episode; episode `i` uses `seed + i`. | 1000 |
| `weather_noise` | Weather noise in the evaluation episodes. | `true` |
| `deterministic` | Deterministic actions of the agent. | `true` |

`algorithm_kwargs` are passed to the algorithm, with these conversions:
`policy_kwargs.activation_fn` and `policy_kwargs.optimizer_class` are names in `torch.nn` and
`torch.optim` (e.g. `ReLU`, `Adam`), and `action_noise` is
`{type: NormalActionNoise | OrnsteinUhlenbeckActionNoise, sigma: 0.1}`.

Example: [quick_test.yaml](../examples/quick_test.yaml) (short episodes and training to check a
setup).

The values of the configuration can be tuned automatically with `scripts/rl_tuning.py`
([Hyperparameter tuning](tuning.md)).

## Action spaces

![Agent environment and training with periodic evaluation](../images/rl.svg)

The action space of the environment is exposed to the agent in the form the algorithm
supports. Every continuous space seen by the agent is a `Box` in [-1, 1], the range expected
by the stable-baselines3 policies: Gaussian policies (PPO, A2C) start with zero mean and unit
standard deviation and clip their actions to the bounds, and the policies of SAC, TD3, DDPG,
TQC and CrossQ squash their actions to [-1, 1] with `tanh`. Discrete spaces are indices.

| Environment | `agent.action_space` | Space of the agent | Wrapper |
|---|---|---|---|
| `discrete` | `multidiscrete` | `MultiDiscrete([2, 2, 2, 2, 2, 21])` | none |
| `discrete` | `discrete` | `Discrete(672)`, one action per combination | `MultiDiscreteToDiscrete` |
| `discrete` | `box` | `Box(-1, 1, (6,))`, each dimension split into equal intervals | `MultiDiscreteToBox` |
| `continuous` | `box` | `Box(-1, 1, (6,))`, scaled linearly to [0, 1] (valves, open when ≥ 0) and [25, 45] °C | `RescaleAction` |

With `auto`, the first space of the table supported by the algorithm is used. The selected
interface is written to `config.yaml`.

Compatibility of the algorithms with the environments (`auto` selects the interface):

| Algorithm | Library | `discrete-v1` | `continuous-v1` |
|---|---|---|---|
| PPO | stable-baselines3 | ✓ | ✓ |
| A2C | stable-baselines3 | ✓ | ✓ |
| DQN | stable-baselines3 | ✓ | ✗ |
| SAC | stable-baselines3 | ✓ | ✓ |
| TD3 | stable-baselines3 | ✓ | ✓ |
| DDPG | stable-baselines3 | ✓ | ✓ |
| TRPO | sb3-contrib | ✓ | ✓ |
| RecurrentPPO | sb3-contrib | ✓ | ✓ |
| ARS | sb3-contrib | ✓ | ✓ |
| QRDQN | sb3-contrib | ✓ | ✗ |
| TQC | sb3-contrib | ✓ | ✓ |
| CrossQ | sb3-contrib | ✓ | ✓ |
| MaskablePPO | sb3-contrib | ✗ | ✗ |

DQN and QRDQN only support discrete actions, and MaskablePPO requires action masks, which the
environments do not provide.

Examples: [sac_continuous.yaml](../examples/sac_continuous.yaml) (`box`),
[dqn_discrete.yaml](../examples/dqn_discrete.yaml) (`discrete`) and
[td3_discrete.yaml](../examples/td3_discrete.yaml) (`box` on the discrete environment).

## Observations

The agent observes the environment variables listed in `agent.observation_variables` (all 70
by default, see [Gymnasium envs](../environment/environments.md#observations)), in that order.
With random setpoints, `<zone>_air_temperature_setpoint` can be listed too. If `month`,
`day_of_month` or `hour` are observed and `agent.datetime_encoding` is true, they are
replaced by their sine and cosine. With `agent.normalize_observation`, `VecNormalize` normalises each observation
with running mean and standard deviation (clipped to ±10); the statistics are saved with the
agent (`vecnormalize.pkl`) and used, frozen, in the evaluations.

[scripts/config_rl.yaml](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/config_rl.yaml)
selects 22 variables, 25 values after the date encoding:

| Variables | Count |
|---|---|
| `month_cos`, `month_sin`, `day_cos`, `day_sin`, `hour_cos`, `hour_sin` (from `month`, `day_of_month`, `hour`) | 6 |
| `outdoor_temperature`, `outdoor_humidity`, `wind_speed`, `wind_direction`, `diffuse_solar_radiation`, `direct_solar_radiation` | 6 |
| `<zone>_air_temperature`, `<zone>_air_humidity` of the 5 controlled zones | 10 |
| `heat_pump_supply_temperature`, `buffer_tank_temperature`, `heat_pump_electricity_rate` | 3 |

With `environment.random_setpoints`, the heating setpoints
`<zone>_air_temperature_setpoint` can be added (commented out in the file).

Examples: [recurrent_ppo.yaml](../examples/recurrent_ppo.yaml) (reduced observation, LSTM
policy) and [ppo_random_setpoints.yaml](../examples/ppo_random_setpoints.yaml) (setpoints in
the observation).

## Training

One episode is one run period (by default the heating season, 10 176 control steps of 30
minutes). The training environment has weather noise (`environment.weather_noise`) and its
random generator is seeded with `training.seed` at the first reset; each episode continues
the sequence, so every training episode has a different weather.

### Parallel environments

With `training.n_envs` greater than 1, the agent is trained on a `SubprocVecEnv` of
stable-baselines3: each environment runs its own EnergyPlus simulation in a separate
process, so the episodes are simulated in parallel on several CPU cores.

- Environment `i` is named `<name>-train-<i>` (output folder) and seeded with
  `training.seed + i`, so the environments see different weather sequences.
- `training.episodes` is the total over all the environments: each one runs
  `episodes / n_envs` episodes. The episodes of all the environments end at the same step,
  and the agent is evaluated when the number of completed episodes reaches a multiple of
  `evaluation.every`.
- The algorithm collects one transition per environment and step. With on-policy
  algorithms (PPO, A2C), `n_steps` is per environment: a rollout has `n_steps * n_envs`
  transitions, so `n_steps` can be divided by `n_envs` to keep the rollout size.
- The environments have no progress bars; the completed episodes are logged.
- Each process uses one CPU core: `n_envs` should not exceed the available cores, leaving
  one for the agent and the evaluation environment.

On a 16-core CPU, the environments simulate about 480 steps per second with one
environment, 1 650 with 4 and 2 800 with 8 (random actions). The gradient updates of the
agent are not parallelised.

Example: [ppo_parallel.yaml](../examples/ppo_parallel.yaml).

## Evaluation

Every `evaluation.every` training episodes and at the end of the training, the agent is
evaluated on `evaluation.episodes` episodes of a separate environment:

- Episode `i` is reset with the seed `evaluation.seed + i`. The same seeds are used in every
  evaluation, so all evaluations see the same weather and setpoints and are comparable.
- The agent acts with its deterministic policy (`evaluation.deterministic`).
- Weather noise follows `evaluation.weather_noise`; random setpoints and the reward are those
  of `environment`. Without weather noise and random setpoints all episodes are equal, and
  one evaluation episode is enough.
- The metrics are averaged over the episodes; the agent with the highest mean reward is saved
  as `best_model.zip`.

`--evaluate RUN_DIR` evaluates a saved agent (`--model best` or `final`) with the same
settings.

## Outputs

`out/results/<name>/`:

| File | Content |
|---|---|
| `config.yaml` | Configuration of the run, with the defaults and the selected action interface |
| `model.zip`, `vecnormalize.pkl` | Agent and normalisation statistics at the end of the training |
| `best_model.zip`, `best_vecnormalize.pkl` | Agent with the highest mean evaluation reward |
| `progress.csv` | Training log of stable-baselines3 (with the `eval/` metrics) |
| `evaluations.csv` | Mean metrics of each evaluation, with `training_episodes` and `training_timesteps` |
| `episode.csv` | First evaluation episode of the best agent, one row per simulation step |
| `summary.json` | Mean metrics of the evaluation of the best agent (`episodes`, `seeds`, `reward_std`) |
| `episodes.csv` | Metrics of each episode of that evaluation |

The files are described in [Scripts and results](../scripts.md#outputs).

## Examples

| Example | Setting |
|---|---|
| [sac_tuned.yaml](../examples/sac_tuned.yaml), [ppo_tuned.yaml](../examples/ppo_tuned.yaml) | Tuned SAC and PPO on the continuous environment ([RL control](rl-control.md)) |
| [sac_continuous.yaml](../examples/sac_continuous.yaml) | SAC on the continuous environment |
| [dqn_discrete.yaml](../examples/dqn_discrete.yaml) | DQN with `Discrete(672)` actions |
| [td3_discrete.yaml](../examples/td3_discrete.yaml) | TD3 on the discrete environment, action noise |
| [ppo_comfort_priority.yaml](../examples/ppo_comfort_priority.yaml) | `ComfortPriorityReward` with other weights and comfort range |
| [ppo_random_setpoints.yaml](../examples/ppo_random_setpoints.yaml) | Random setpoints observed by the agent |
| [ppo_15min_control.yaml](../examples/ppo_15min_control.yaml) | One action every 15 minutes |
| [ppo_10min_simulation.yaml](../examples/ppo_10min_simulation.yaml) | 10-minute simulation step |
| [recurrent_ppo.yaml](../examples/recurrent_ppo.yaml) | LSTM policy, reduced observation |
| [ppo_parallel.yaml](../examples/ppo_parallel.yaml) | 4 training environments in parallel |
| [quick_test.yaml](../examples/quick_test.yaml) | Short run to check a setup |
| [train_sb3.py](../examples/train_sb3.py) | stable-baselines3 training in Python, without `rl.py` |

All examples are described in [Examples](../examples/README.md).
