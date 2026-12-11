# Scripts and results

This page describes the scripts of the repository (rule-based controller, random actions,
reinforcement learning agents, hyperparameter tuning and figures) and their options, the
folders and files they write, the figures, the reference results of the baseline controllers
over the heating season, and the test suite.

**Contents**

- [Scripts](#scripts)
- [Outputs](#outputs)
- [Figures](#figures)
- [Reference results](#reference-results)
- [Tests](#tests)

## Scripts

![Scripts, results folders and figures](images/workflow.svg)

| Script | Description |
|---|---|
| [rbc.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rbc.py) | Evaluates the [rule-based controller](controllers/rbc.md). |
| [rand.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rand.py) | Evaluates a policy with random actions. |
| [rl.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rl.py) | Trains and evaluates a stable-baselines3 or sb3-contrib agent defined in a YAML file ([Reinforcement learning](controllers/rl.md)). |
| [rl_tuning.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rl_tuning.py) | Tunes the hyperparameters of an `rl.py` agent with Optuna ([Hyperparameter tuning](controllers/tuning.md)). |
| [plot_results.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/plot_results.py) | Figures that compare runs or show one run in detail. |

`rbc.py` and `rand.py` follow the evaluation protocol of `rl.py`: one episode per seed
(`seed`, `seed + 1`, ...), with weather noise. Options:

| Option | Default | Meaning |
|---|---|---|
| `--name` | `rbc` / `random` | Results folder `out/results/<name>/` (overwritten) |
| `--env-id` | `...-discrete-v1` | Registered environment |
| `--runperiod D,M,Y,D,M,Y` | heating season | Another period, e.g. `10,1,2023,16,1,2023` for one week |
| `--episodes` | 3 | Episodes |
| `--seed` | 1000 | Seed of the first episode |
| `--no-weather-noise` | | Disable the weather noise |
| `--random-setpoints` | | Random comfort setpoints per zone ([Gymnasium envs](environment/environments.md#random-setpoints)) |
| `--simulation-steps-per-hour` | 2 | Simulation steps per hour |
| `--actions-per-hour` | 2 | Control steps per hour; it must divide the simulation steps per hour |

## Outputs

Everything is written to `out/`. Set the `SINERGYM_OUTPUT_DIR` environment variable to use
another folder. Running `./setup.sh` again on a set-up project deletes `out/`.

```
out/
├── results/<run>/              one folder per run
│   ├── episode.csv             first episode, one row per simulation step
│   ├── summary.json            metrics, mean over the episodes
│   ├── episodes.csv            metrics of each episode
│   └── ...                     agent files and training logs (rl.py)
├── tuning/<name>/              one folder per study of rl_tuning.py
│   ├── study.db, trials.csv    Optuna study and its trials
│   ├── best_config.yaml        rl.py configuration of the best trial
│   └── trial-<n>/              training run of each trial (files of rl.py)
├── plots/                      figures of plot_results.py
└── <environment>-res<N>/       EnergyPlus files of each environment instance
    └── episode-<i>/output/     eplusout.err, eplusout.eso, ... of the last episodes
```

**episode.csv** is indexed by the date and time at the end of each simulation step (30
minutes by default). Columns:

- the observation of the simulator at the end of the step (see
  [Gymnasium envs](environment/environments.md#observations));
- the actuator values applied during the step: valves 0/1 and supply setpoint in °C,
  constant within a control step;
- `reward` of the simulation step (the reward of a control step is the one of its last
  simulation step) and its terms `energy_term`, `comfort_term`, `total_power_demand` and
  `total_temperature_violation`;
- `<zone>_air_temperature_comfort_low` and `<zone>_air_temperature_comfort_high`: comfort
  range of the reward.

**summary.json** (one episode: values of the episode; several: mean over the episodes):

| Key | Meaning |
|---|---|
| `name` | Name of the run (folder name); `rl.py` adds `algorithm` and `model` (`best` or `final`) |
| `start`, `end`, `steps` | First and last date and number of simulation steps of the data |
| `simulation_step_s`, `control_step_s` | Simulation and control steps [s] |
| `hvac_electricity_kWh` | HVAC electricity (heat pump + pumps) |
| `heat_pump_electricity_kWh`, `pump_electricity_kWh` | Electricity of the heat pump and of the pumps (circulation and charging) |
| `heat_delivered_kWh` | Heat delivered by the heat pump |
| `seasonal_COP` | Heat delivered / heat pump electricity |
| `heat_pump_cycling_%`, `heat_pump_starts` | Time with the heat pump cycling below its minimum part-load ratio [%] and estimated compressor starts ([`compressor_starts`](api/sinergym_lite.utils.evaluation.md#compressor_starts)) |
| `zone_T_mean`, `zone_T_min`, `zone_T_max` | Air temperature of the 5 controlled zones [°C] |
| `comfort_%_per_zone` | Time in the comfort range, mean over the zones [%] |
| `comfort_%_all_zones` | Time with all zones in their comfort range [%] |
| `below_comfort_%` | Time below the comfort range, mean over the zones [%] |
| `violation_Kh` | Sum over zones and steps of the distance to the comfort range × step length [Kh] |
| `bathroom_T_min` | Lowest bathroom air temperature [°C] |
| `supply_T_mean_heat_pump_on` | Mean water temperature at the heat pump outlet while it runs [°C] |
| `reward` | Cumulative reward (sum over the control steps) |
| `episodes`, `seeds`, `reward_std` | Number of episodes, their seeds and the standard deviation of the reward |

**episodes.csv** has one row per episode, with its `seed` and the metrics of that episode.

**EnergyPlus files**: the YAML option `max_ep_store` sets how many episodes are kept.

## Figures

```bash
uv run python scripts/plot_results.py                                  # all runs in out/results
uv run python scripts/plot_results.py rbc ppo sac --reference rbc      # selected runs
uv run python scripts/plot_results.py ppo --start 2023-01-10 --end 2023-01-16
```

`rbc.py`, `rand.py` and `rl.py` end by printing the commands that plot their run: the run
alone, the run with the `rbc` run (when it exists) and all the runs.

| File (`out/plots/`) | Content |
|---|---|
| `comparison.png`, `comparison.csv` | HVAC electricity, comfort violation, time in the comfort range, cumulative reward, seasonal COP and electricity savings with respect to the reference run (metrics of `summary.json`). |
| `timeseries.png` | Outdoor temperature, HVAC electricity, mean zone temperature and comfort violation per day (per hour for periods of up to 7 days), from `episode.csv`. |
| `training.png` | Mean metrics of the evaluations made during training (runs of `rl.py`). |
| `detail_<run>.png` | Zone and outdoor temperatures, water temperatures (supply setpoint, heat pump outlet and mean buffer tank temperature), electric power and valve states per simulation step (daily means for periods over 14 days). With random setpoints, the centre of the comfort range of each zone is drawn as a dashed line. Created for every run; `--detail <run> ...` limits them to some runs and `--detail` alone skips them. |

The reference run (`--reference`, default `rbc`) is used for the savings. Totals are comparable
only between runs over the same period; the script warns when periods differ. `--show` opens
the figures.

## Reference results

Heating season, mean over 3 episodes with weather noise (seeds 1000-1002), comfort range of
the reward ([19, 21] °C or setpoint ± 1 °C):

| Controller | HVAC electricity | Heat delivered | Seasonal COP | Compressor starts (estimated) | Mean zone temp. | Time in comfort range (per zone) | Comfort violation | Reward |
|---|---|---|---|---|---|---|---|---|
| Rule-based (`rbc.py`) | 4 462 kWh | 17 458 kWh | 4.02 | 761 | 20.1 °C | 97.2 % | 374 Kh | -4 837 ± 54 |
| Rule-based, random setpoints (`rbc.py --random-setpoints`) | 4 567 kWh | 17 954 kWh | 4.03 | 860 | 20.6 °C | 91.6 % | 1 418 Kh | -5 985 ± 102 |
| Random actions (`rand.py`) | 6 611 kWh | 22 386 kWh | 3.45 | 2 311 | 24.5 °C | 4.5 % | 90 913 Kh | -97 524 ± 723 |

Without weather noise (one episode), the rule-based controller uses 4 427 kWh with 97.6 % of
the time in the comfort range, about 790 estimated compressor starts and a reward of -4 768.

## Tests

```bash
uv run pytest
```

Short simulations (one to three days) check the registered environments and their action
spaces, the simulation and control steps, the valves, the supply temperature and the buffer
tank, the weather variability in EnergyPlus and the seeds, random setpoints, the rule-based
controller, the evaluation helpers (including the estimate of the compressor starts) and two
environments in the same process. Unit tests cover the weather variability (settings, noise
and consistency of the weather file), the wrappers, the reward functions and the controller,
end-to-end tests run `rl.py` (training and evaluation with the `multidiscrete` and `box`
interfaces, parallel training environments), `rl_tuning.py` (search space, trials, results
files and continuation of a study) and `plot_results.py`, and the [example
configurations](examples/README.md) are checked against `rl.py` and `rl_tuning.py`.
The documentation tests check that the [API reference](api/README.md) matches the code
(regenerate it with `uv run python docs/api/generate.py`) and that the links between pages
are valid.
