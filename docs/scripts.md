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
| [plot_stats.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/plot_stats.py) | Figures that compare runs: metrics, time series and training curves. |
| [plot_control.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/plot_control.py) | Figures of one run: training curves and the control of the building over the heating season. |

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
├── plots/                      figures of plot_stats.py
│   └── <run>/                  figures of plot_control.py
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
uv run python scripts/plot_stats.py                                  # all runs in out/results
uv run python scripts/plot_stats.py rbc ppo sac --reference rbc      # selected runs
uv run python scripts/plot_stats.py out/tuning/<study>               # trials of a study
uv run python scripts/plot_stats.py ppo --start 2023-01-10 --end 2023-01-16
uv run python scripts/plot_control.py ppo                            # one run, whole episode
uv run python scripts/plot_control.py ppo --start 2023-01-15 --end 2023-01-21
```

`rbc.py`, `rand.py` and `rl.py` end by printing the commands that plot their run: the run in
detail (`plot_control.py`), the run with the `rbc` run (when it exists) and all the runs.
[RL control](controllers/rl-control.md) shows the figures of both scripts.

**plot_stats.py** compares up to 8 runs, given by name (folders of `--results-dir`, default
`out/results`), by folder, or by a folder of runs (all the runs it contains):

| File (`out/plots/`) | Content |
|---|---|
| `comparison.png`, `comparison.csv` | HVAC electricity, comfort violation, time in the comfort range, cumulative reward, seasonal COP and electricity savings with respect to the reference run (metrics of `summary.json`). |
| `timeseries.png` | Outdoor temperature, HVAC electricity and comfort violation (sum over the zones) per day (per hour for periods of up to 7 days), and distribution of the air temperature of the zones (every zone and step, with the time below and above the comfort range), from `episode.csv`. |
| `training.png` | Mean metrics of the evaluations made during training and mean reward of the training episodes (runs of `rl.py`). |

The reference run (`--reference`, default `rbc`) is used for the savings. Totals are comparable
only between runs over the same period; the script warns when periods differ. `--output`
changes the folder of the figures and `--show` opens them.

**plot_control.py** shows one run, given by name or folder, compared with a reference run
(`--reference`, default `rbc` when it exists; `--no-reference` draws none). The reference run
is drawn only if it covers the same period. The figures are written to `out/plots/<run>/`
(`--output` changes the folder) and `--show` opens them.

| File (`out/plots/<run>/`) | Content |
|---|---|
| `training.png` | Evaluations made during training (runs of `rl.py`): reward (mean and standard deviation over the evaluation episodes, with the evaluation of `best_model.zip` circled), HVAC electricity and comfort violation, with the reference run as a horizontal line, and the mean reward of the last 100 training episodes. |
| `episode.png` | `episode.csv` per day: air temperature of each zone in a grid (daily mean, and band from the daily minimum to the daily maximum, with the comfort range of the reward shaded, also with random setpoints, and the comfort violation and time below the range of the run and the reference run in the title); outdoor temperature; water temperatures (supply setpoint and mean buffer tank temperature); HVAC electricity; fraction of the day each valve is open. The reference run is drawn in grey in the supply setpoint and electricity panels. |

`episode.png` covers the whole episode (the heating season) unless `--start` or `--end` is
given; periods of up to 7 days are drawn per hour.

## Reference results

Heating season, mean over 3 episodes with weather noise (seeds 1000-1002), comfort range of
the reward ([19, 21] °C or setpoint ± 1 °C):

| Controller | HVAC electricity | Heat delivered | Seasonal COP | Compressor starts (estimated) | Mean zone temp. | Time in comfort range (per zone) | Comfort violation | Reward |
|---|---|---|---|---|---|---|---|---|
| Rule-based (`rbc.py`) | 4 474 kWh | 17 500 kWh | 4.01 | 767 | 20.1 °C | 97.4 % | 344 Kh | -4 818 ± 45 |
| Rule-based, random setpoints (`rbc.py --random-setpoints`) | 4 588 kWh | 18 083 kWh | 4.05 | 835 | 20.6 °C | 91.5 % | 1 335 Kh | -5 923 ± 103 |
| Random actions (`rand.py`) | 6 621 kWh | 22 429 kWh | 3.45 | 2 311 | 24.5 °C | 4.6 % | 90 528 Kh | -97 149 ± 690 |

Without weather noise (one episode), the rule-based controller uses 4 427 kWh with 97.6 % of
the time in the comfort range, 785 estimated compressor starts and a reward of -4 768.

On the continuous environment and the same seeds, the rule-based controller reaches -4 823,
the tuned SAC agent -4 784 and the tuned PPO agent -5 136
([RL control](controllers/rl-control.md)).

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
files and continuation of a study), `plot_stats.py` and `plot_control.py` (figures written,
with labels on both axes of every plot), and the [example
configurations](examples/README.md) are checked against `rl.py` and `rl_tuning.py`.
The documentation tests check that the [API reference](api/README.md) matches the code
(regenerate it with `uv run python docs/api/generate.py`) and that the links between pages
are valid.
