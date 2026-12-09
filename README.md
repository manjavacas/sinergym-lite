# sinergym-lite

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![EnergyPlus 26.1](https://img.shields.io/badge/EnergyPlus-26.1.0-orange.svg)](https://energyplus.net/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-%E2%89%A51.2-0081A5.svg)](https://gymnasium.farama.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A residential building in Stockholm heated by hydronic floor heating and an air-to-water heat
pump, simulated with EnergyPlus and exposed as a [Gymnasium](https://gymnasium.farama.org/)
environment. An external controller sets the supply water temperature of the heat pump and opens or closes the valve of each floor heating circuit.

Derived from [Sinergym](https://github.com/ugr-sail/sinergym).

## Setup

Requirements: Linux x86_64, [uv](https://docs.astral.sh/uv/) and `curl`.

```bash
./setup_env.sh
```

The script can be run again at any time. It:

- Downloads **EnergyPlus 26.1.0** into `.energyplus/`.
- Creates the virtual environment `.venv` with **Python 3.12** (the version of the `libpython`
  bundled with EnergyPlus) and installs the package in editable mode with all the dependency
  groups: `dev` (pytest), `rl` (stable-baselines3, sb3-contrib and the CPU build of PyTorch) and
  `plots` (matplotlib). Skip a group with `uv sync --no-group <name>`.
- Writes `.venv/lib/python3.12/site-packages/energyplus.pth`, which makes `pyenergyplus`
  importable and sets `EPLUS_PATH`.

Nothing is installed outside the project folder (apart from `uv`'s cache and Python). After
deleting `.venv` or running `uv sync --reinstall`, run `./setup_env.sh` again.

## Quick start

```bash
uv run python scripts/rbc.py             # rule-based controller, one heating season
uv run python scripts/rand.py            # random actions, one heating season
uv run python scripts/rl.py              # train and evaluate the agent of scripts/config_rl.yaml
uv run python scripts/plot_results.py    # compare the results
uv run pytest                            # tests
```

Commands can also be run after `source .venv/bin/activate` without `uv run`.

| Script | Description |
|---|---|
| [rand.py](scripts/rand.py) | One episode with random actions. |
| [rbc.py](scripts/rbc.py) | One episode with the rule-based controller. |
| [rl.py](scripts/rl.py) | Trains and evaluates a stable-baselines3 or sb3-contrib agent defined in a YAML file. |
| [plot_results.py](scripts/plot_results.py) | Figures that compare runs or show one run in detail. |

`rand.py` and `rbc.py` accept `--name` (results folder), `--runperiod D,M,Y,D,M,Y`
(another period, e.g. `10,1,2023,16,1,2023` for one week) and `--env-id`. Use `--help` on any
script to list its options.

## Outputs

Everything is written to `out/`. Set the `SINERGYM_OUTPUT_DIR` environment variable to use another folder.

```
out/
├── results/<run>/              one folder per run
│   ├── episode.csv             one row per control step
│   ├── summary.json            metrics of the episode
│   └── ...                     agent files and training logs (rl.py)
├── plots/                      figures of plot_results.py
└── <environment>-res<N>/       EnergyPlus files of each environment instance
    └── episode-<i>/output/     eplusout.err, eplusout.csv, ... of the last episodes
```

- **episode.csv**: indexed by the date and time at the end of each step. Columns: the
  observation at the end of the step, the action applied during the step (valves 0/1 and supply
  setpoint in °C), `reward` and its terms (`energy_term`, `comfort_term`, `total_power_demand`,
  `total_temperature_violation`).
- **summary.json**: period, number of steps, electricity (HVAC, heat pump, circulation pump) and
  heat delivered [kWh], seasonal COP, zone temperatures [°C], time in the comfort range [%] per
  zone and with all zones at once, comfort violation [Kh] and cumulative reward.
- **EnergyPlus files**: the YAML option `max_ep_store` sets how many episodes are kept.

## Reinforcement learning

[rl.py](scripts/rl.py) works with any algorithm of
[stable-baselines3](https://stable-baselines3.readthedocs.io/) or
[sb3-contrib](https://sb3-contrib.readthedocs.io/). Everything is set in a YAML file
(default [scripts/config_rl.yaml](scripts/config_rl.yaml)):

```bash
uv run python scripts/rl.py --config scripts/config_rl.yaml
uv run python scripts/rl.py --evaluate out/results/ppo --model final
```

| Key | Description | Default |
|---|---|---|
| `name` | Results folder `out/results/<name>/`; a suffix `-2`, `-3`... is added if it exists. | algorithm in lower case |
| `algorithm` | Class name in `stable_baselines3` or `sb3_contrib`. | required |
| `policy` | Policy name, e.g. `MlpPolicy` or `MlpLstmPolicy`. | `MlpPolicy` |
| `algorithm_kwargs` | Arguments of the algorithm class (see below). | `{}` |
| `action_space` | Action space seen by the agent: `auto`, `multidiscrete`, `discrete` or `box`. | `auto` |
| `environment.train_id` | Training environment. | `Eplus-hp_hf_heating_residential-stockholm-discrete-v1` |
| `environment.eval_id` | Evaluation environment. | `train_id` |
| `environment.runperiod` | `[D, M, Y, D, M, Y]`, or `null` for the whole heating season. | `null` |
| `training.episodes` | Training episodes. | 30 |
| `training.eval_every` | Training episodes between evaluations (0: only at the end). | 5 |
| `training.seed` | Seed of the algorithm. | 0 |
| `training.device` | Torch device. | `cpu` |
| `training.normalize_observation` | Normalise observations with running statistics (`VecNormalize`). | `true` |
| `training.normalize_reward` | Normalise rewards during training. | `true` |

`algorithm_kwargs` are passed to the algorithm, with these conversions:
`policy_kwargs.activation_fn` and `policy_kwargs.optimizer_class` are names in `torch.nn` and
`torch.optim` (e.g. `ReLU`, `Adam`), and `action_noise` is
`{type: NormalActionNoise | OrnsteinUhlenbeckActionNoise, sigma: 0.1}`.

**Action spaces.** The environment has a `MultiDiscrete` action space. With `auto`, the agent
uses it directly if the algorithm supports it; otherwise it is exposed as a `Discrete` space
with one action per combination (672 actions, `MultiDiscreteToDiscrete`) or as a `Box` in
[-1, 1] where each dimension is split into equal intervals (`MultiDiscreteToBox`):

| Action space | Algorithms |
|---|---|
| `MultiDiscrete` | PPO, A2C, TRPO, RecurrentPPO |
| `Discrete` | DQN, QRDQN, ARS |
| `Box` | SAC, TD3, DDPG, TQC, CrossQ |

Example for SAC:

```yaml
name: sac
algorithm: SAC
algorithm_kwargs:
  buffer_size: 200000
  learning_starts: 1000
  batch_size: 256
training:
  episodes: 20
  eval_every: 5
```

**Training.** One episode is one heating season (10 176 steps of 30 minutes). The agent observes
the environment with the date variables encoded as sine/cosine (`DatetimeWrapper`). Every
`eval_every` episodes and at the end, the deterministic policy runs one episode in the evaluation
environment; the agent with the highest evaluation reward is kept as `best_model.zip`.

`out/results/<name>/` contains `config.yaml` (configuration, with the selected action space),
`model.zip` and `vecnormalize.pkl` (final agent), `best_model.zip` and `best_vecnormalize.pkl`
(best agent), `progress.csv` (stable-baselines3 log), `evaluations.csv` (metrics of each
evaluation), and `episode.csv` and `summary.json` (evaluation episode of the best agent).
`--evaluate` runs one episode with a saved agent and rewrites `episode.csv` and `summary.json`.

## Figures

```bash
uv run python scripts/plot_results.py                                  # all runs in out/results
uv run python scripts/plot_results.py rbc ppo sac --reference rbc      # selected runs
uv run python scripts/plot_results.py ppo --start 2023-01-10 --end 2023-01-16
```

| File (`out/plots/`) | Content |
|---|---|
| `comparison.png`, `comparison.csv` | HVAC electricity, comfort violation, time in the comfort range, cumulative reward, seasonal COP and electricity savings with respect to the reference run. |
| `timeseries.png` | Outdoor temperature, HVAC electricity, mean zone temperature and comfort violation per day (per hour for periods of up to 7 days). |
| `training.png` | Metrics of the evaluations made during training (runs of `rl.py`). |
| `detail_<run>.png` | Zone, outdoor and water temperatures, electric power and valve states per step (daily means for periods over 14 days). Created for every run; `--detail <run> ...` limits them to some runs and `--detail` alone skips them. |

The reference run (`--reference`, default `rbc`) is used for the savings. Totals are comparable
only between runs over the same period; the script warns when periods differ. `--show` opens
the figures.

## Environment

| | |
|---|---|
| Building | `hp_hf_heating_residential` (heat pump + hydronic floor heating, residential), [hp_hf_heating_residential.epJSON](sinergym/data/buildings/hp_hf_heating_residential.epJSON) |
| Ids | `Eplus-hp_hf_heating_residential-stockholm-discrete-v1`, `Eplus-hp_hf_heating_residential-stockholm-discrete-stochastic-v1` (noise on outdoor temperature and humidity) |
| Weather | Stockholm Arlanda (IWEC) |
| Episode | Heating season, 1 October 2022 - 30 April 2023 (both included), 30-minute steps (10 176 steps) |
| Configuration | [hp_hf_heating_residential.yaml](sinergym/data/default_configuration/hp_hf_heating_residential.yaml) |

**Building and system.** Two-storey house (kitchen, living room, 3 bedrooms, 3 bathrooms and an
unheated attic) with hydronic floor heating: 8 circuits on one water loop fed by an air-to-water
heat pump (`HeatPump:PlantLoop:EIR:Heating`).

**Actions** (`MultiDiscrete([2, 2, 2, 2, 2, 21])`), held during the whole step:

| Index | Name | Meaning |
|---|---|---|
| 0-4 | `living_valve`, `kitchen_valve`, `bed1_valve`, `bed2_valve`, `bed3_valve` | 0 = closed, 1 = open (full design flow through the circuit) |
| 5 | `supply_water_setpoint` | Heat pump supply water temperature: 25 + index (25-45 °C) |

The 3 bathroom circuits have a local room thermostat (20 °C). Their valves (`Bath Valve`,
`BathBed2 Valve`, `BathBed3 Valve`) can be added as actuators in the YAML file.

**Observations** (66 values): time (month, day, day of week, hour); outdoor temperature,
humidity, wind and solar radiation; per controlled zone: air, operative, floor surface and slab
(pipe plane) temperatures, humidity, occupancy, circuit flow, return temperature and heat
delivered; bathroom air temperatures; heat pump supply/return temperatures, flow, heat delivered,
electric power and part-load ratio; circulation pump power and total HVAC electric power
(`hvac_electricity_demand_rate`).

**Reward** (`LinearReward`): `-0.5 * 1e-3 * P_hvac[W] - 0.5 * sum(violations of [19, 21] °C)`
over the air temperature of the 5 controlled zones; 1 kW of electric power weighs the same as
1 °C of violation in one zone.

**Reference results** (one season):

| Controller | HVAC electricity | Heat delivered | Seasonal COP | Mean zone temp. | Time in [19, 21] °C (per zone) | Comfort violation | Reward |
|---|---|---|---|---|---|---|---|
| Rule-based (`rbc.py`) | 4 309 kWh | 17 278 kWh | 4.04 | 20.2 °C | 96.4 % | 1 642 Kh | -5 952 |
| Random (`rand.py`) | 6 387 kWh | 22 158 kWh | 3.49 | 24.2 °C | 5.5 % | 83 217 Kh | -89 604 |

The rule-based controller ([controllers.py](sinergym/utils/controllers.py)) opens each valve
below 19.75 °C and closes it above 20.25 °C, and sets the supply temperature with a heating
curve on the outdoor temperature (36 °C at -18 °C, 26 °C at 15 °C).

## Python API

```python
import gymnasium as gym
import sinergym
from sinergym.utils.controllers import RadiantRBC
from sinergym.utils.evaluation import make_env, run_episode, summarize

env = gym.make('Eplus-hp_hf_heating_residential-stockholm-discrete-v1',
               building_config={'runperiod': [10, 1, 2023, 16, 1, 2023], 'timesteps_per_hour': 2})
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()

# Helpers used by the scripts
env = make_env(runperiod=[10, 1, 2023, 16, 1, 2023])
data = run_episode(env, RadiantRBC(env).act)   # pandas DataFrame, one row per step
print(summarize(data))
env.close()
```

Observation and action names: `env.get_wrapper_attr('observation_variables')` and
`env.get_wrapper_attr('action_variables')`.

| Module | Content |
|---|---|
| [envs/eplus_env.py](sinergym/envs/eplus_env.py) | `EplusEnv`, the Gymnasium environment. |
| [simulators/eplus.py](sinergym/simulators/eplus.py) | EnergyPlus run in a background thread through the pyenergyplus API. |
| [config/modeling.py](sinergym/config/modeling.py) | Building model, weather files and episode folders. |
| [utils/rewards.py](sinergym/utils/rewards.py) | Reward functions. |
| [utils/wrappers.py](sinergym/utils/wrappers.py) | `DatetimeWrapper`, `DiscretizeEnv`, `MultiDiscreteToDiscrete`, `MultiDiscreteToBox`. |
| [utils/controllers.py](sinergym/utils/controllers.py) | Rule-based controller. |
| [utils/evaluation.py](sinergym/utils/evaluation.py) | Episodes, metrics and results files. |
| [utils/constants.py](sinergym/utils/constants.py) | Paths, log levels and the mapping of the discrete actions. |

## Model notes

- **Time step**: 30 minutes (`timesteps_per_hour: 2`), the same for the simulation and the
  agent. EnergyPlus splits the HVAC calculation into shorter sub-steps when zone temperatures
  change quickly; the HVAC values in the observation are those of the last sub-step. Over a
  season, their energy differs from the EnergyPlus step averages by less than 0.6 %, and the
  seasonal energy use is within 1 % of a 5-minute simulation. Pass
  `building_config={'timesteps_per_hour': N}` to `gym.make` to use another step.
- **Heat pump**: 12 kW and COP 4.5 at A7/W35 (about 8.2 kW at the -17.8 °C design temperature),
  modulation 25-100 % (it cycles below 25 %), monovalent (no backup heater). The performance
  curves (`Heat Pump CapFT`, `Heat Pump EIRFT` and `Heat Pump EIRfPLR` in the epJSON) are fitted
  to generic data of an inverter unit (EN 14511 integrated values, defrost included; fit error
  < 7 %):

  | COP | A-20 | A-15 | A-7 | A2 | A7 | A12 |
  |---|---|---|---|---|---|---|
  | W35 | 2.00 | 2.30 | 2.80 | 3.60 | 4.50 | 5.10 |
  | W45 | 1.65 | 1.85 | 2.25 | 2.85 | 3.50 | 3.95 |
  | W55 | 1.35 | 1.50 | 1.80 | 2.25 | 2.75 | 3.10 |

  Capacity relative to A7/W35 at W35: 0.65, 0.72, 0.84, 0.93, 1.00, 1.06 (x0.96 at W45, x0.92
  at W55). Part-load curve: best efficiency at 50-70 % load.
- **Water loop**: designed for 35/30 °C. A small permanent circulation (0.05 kg/s, zero load)
  keeps the loop water at the supply setpoint while circuits are closed, so that the loop can
  always restart (radiant systems do not accept water colder than the slab).
- **Ground**: monthly temperatures under the slab from ISO 13370 (4-14 °C).
- **Floor areas and volumes**: the zones use the net (interior) areas and volumes entered in the
  model, which differ from the geometry; EnergyPlus uses the entered values.
- **Windows**: frame and divider conductance 1.84 W/m²K (frame U about 1.4 W/m²K).
- **Infiltration**: constant, about 0.7 air changes per hour in the heated zones (includes the
  minimum ventilation).
- **Window opening**: when a zone is occupied and its air is at 27 °C or more, the occupants open
  the windows (`ZoneVentilation:DesignFlowRate`). Overheating is therefore penalised twice:
  comfort violation and heat lost through the windows.
- **EnergyPlus warnings**: a simulation ends with 28 warnings and no severe errors: fewer than 4
  time steps per hour; entered floor areas and volumes different from the geometry; zero design
  cooling load (heating-only system); ground temperatures outside 15-25 °C (a range meant for
  uncorrected default values); heat pump capacity (12 kW) different from the size EnergyPlus
  would choose from the loop design flow (about 10.6 kW), so that the unit covers the design
  heat load (about 7.6 kW) at -17.8 °C.

## Tests

```bash
uv run pytest
```

Short simulations (a few days) check the spaces, the valves and the supply temperature, the
rule-based controller, the action wrappers, the evaluation helpers, two environments in the
same process and an end-to-end run of `rl.py` and `plot_results.py`.

## License

This project is distributed under [MIT](LICENSE) license.
