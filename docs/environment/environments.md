# Gymnasium envs

This page describes the registered environments: the building and its heating system, the
environment ids, the simulation and control steps, the weather variability and the seeds, the
action and observation spaces, the reward functions, the wrappers and the information
returned at every step. It ends with the Python API to create, configure and run an
environment.

**Contents**

- [Overview](#overview)
- [Environment ids](#environment-ids)
- [Simulation and control steps](#simulation-and-control-steps)
- [Weather variability](#weather-variability)
  - [Default noise](#default-noise)
  - [Consistency of the weather file](#consistency-of-the-weather-file)
  - [Settings](#settings)
  - [Usage examples](#usage-examples)
  - [Random generator and seeds](#random-generator-and-seeds)
- [Action spaces](#action-spaces)
- [Observations](#observations)
- [Reward functions](#reward-functions)
- [Wrappers](#wrappers)
  - [Random setpoints](#random-setpoints)
- [Step information](#step-information)
- [Python API](#python-api)

## Overview

![Test building: zones, floor heating circuits, buffer tank, heat pump and controller](../images/building.svg)

|---|---|
| Building | Two-storey house (kitchen, living room, 3 bedrooms, 3 bathrooms and an unheated attic), [hp_hf_heating_residential.epJSON](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/data/buildings/hp_hf_heating_residential.epJSON) |
| System | Hydronic floor heating: 8 circuits fed by an air-to-water heat pump (`HeatPump:PlantLoop:EIR:Heating`) through a 200 L buffer tank (`WaterHeater:Stratified`) |
| Weather | Stockholm Arlanda (IWEC), with Ornstein-Uhlenbeck noise on the outdoor temperature, humidity, solar radiation and wind |
| Episode | Heating season, 1 October 2022 - 30 April 2023 (both included) |
| Steps | Simulation and control step of 30 minutes (10 176 control steps per episode) |
| Configuration | [hp_hf_heating_residential.yaml](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/data/default_configuration/hp_hf_heating_residential.yaml) |

The agent controls the valves of the 5 main circuits (living room, kitchen and bedrooms
1-3) and the supply water temperature of the heat pump, which reaches the circuits through
the buffer tank. The 3 bathroom circuits have a local
room thermostat (20 °C); their valves (`Bath Valve`, `BathBed2 Valve`, `BathBed3 Valve`) can
be added as actuators in the YAML file. The building model is described in
[EnergyPlus model](energyplus-model.md).

## Environment ids

One environment is registered per action space:

| Id | Action space | Actions |
|---|---|---|
| `Eplus-hp_hf_heating_residential-stockholm-discrete-v1` | `MultiDiscrete([2, 2, 2, 2, 2, 21])` | Valves 0/1, supply temperature 25-45 °C in 1 °C steps |
| `Eplus-hp_hf_heating_residential-stockholm-continuous-v1` | `Box` (6 values) | Valves in [0, 1], rounded (open at ≥ 0.5); supply temperature in [25, 45] °C |

`sinergym_lite.ids()` returns the registered ids. The YAML file registers
`Eplus-<id_base>-<weather key>-<action space>-v1` for each weather file and each entry of
`action_spaces`, which names the action wrapper of the environment (`module:class`) and,
optionally, its keyword arguments:

```yaml
action_spaces:
  discrete:
    wrapper: sinergym_lite.utils.wrappers:DiscreteHeatingActions
    kwargs:
      supply_step: 1.0
```

## Simulation and control steps

![Simulation and control steps](../images/steps.svg)

| Setting | Default | Meaning |
|---|---|---|
| `building_config.timesteps_per_hour` | 2 | Simulation steps per hour: EnergyPlus time step and frequency of the observations. |
| `actions_per_hour` | 2 | Agent actions per hour. It must divide `timesteps_per_hour`. |

Each action is held during `timesteps_per_hour / actions_per_hour` simulation steps
(`simulation_steps_per_action`). `step` returns the observation and the reward of the last
simulation step, the state reached by the action; the observation and reward of every
simulation step are in `info['substeps']`.

`reset` simulates the first control step with the actuator values of the building model
(valves open, supply water at 35 °C) and returns its last observation, so an episode has
`timestep_per_episode - 1` transitions. The next `step` returns `truncated=True` without
simulating. Episodes start with the zones close to 20 °C, whatever the start date (see
[EnergyPlus model](energyplus-model.md#water-loops-and-circuits)).

| Property | Default value | Meaning |
|---|---|---|
| `step_size` | 1800 | Control step [s] |
| `simulation_step_size` | 1800 | Simulation step [s] |
| `simulation_steps_per_action` | 1 | Simulation steps per control step |
| `timestep_per_episode` | 10 176 | Control steps per episode |

`timesteps_per_hour` and `actions_per_hour` can be changed when the environment is created
(see [Python API](#python-api)).

Examples: [environment.py](../examples/environment.py) (15-minute simulation step, one action
per hour), [ppo_15min_control.yaml](../examples/ppo_15min_control.yaml) and
[ppo_10min_simulation.yaml](../examples/ppo_10min_simulation.yaml).

## Weather variability

At every reset, the environment writes a copy of the weather file with Ornstein-Uhlenbeck
noise on some of its columns, and EnergyPlus simulates the episode with it. Each episode
therefore has a different but plausible weather, which avoids policies that overfit one
weather year.

### Default noise

The weather variability is always applied by default: the registered environments add
the noise below at every reset, whether they are created with `gym.make`, with
`make_env` or by the scripts (`rbc.py`, `rand.py`, and the training and evaluation
episodes of `rl.py`). It is disabled only on request (see
[Usage examples](#usage-examples)).

Each noise has a stationary standard deviation σ and a correlation time τ:

| EPW column | Noise | σ | τ |
|---|---|---|---|
| Dry Bulb Temperature | Additive | 1 °C | 24 h |
| Relative Humidity | Additive | Sampled in [2, 5] % at every episode | 24 h |
| Direct Normal Radiation, Diffuse Horizontal Radiation | Multiplicative, same factor for both | 0.15 | 6 h |
| Wind Speed | Multiplicative | 0.2 | 10 h |
| Wind Direction | Additive, wrapped to [0, 360) | 20° | 12 h |

The correlation times are close to those of each variable in the weather file. The
settings are in the `weather_variability` section of
[hp_hf_heating_residential.yaml](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/data/default_configuration/hp_hf_heating_residential.yaml).

### Consistency of the weather file

Additive noise adds n to the values; multiplicative noise scales them by exp(n − σ²/2),
whose mean is exp(μ) (1 by default): night, overcast and calm hours keep their zero
values, and with the same factor for beam and diffuse radiation each hour keeps the
diffuse fraction of its solar radiation. The values stay inside the valid range of each
column, missing values of the weather file are kept, and the columns that depend on the
perturbed ones are updated:

- Solar radiation: unchanged while the sun is below the horizon. No hour becomes clearer
  than the clearest hour of the weather file at the same solar height, so clear hours can
  only become cloudier: over the heating season, the mean direct normal radiation is
  about 3 % lower than in the weather file. The global horizontal radiation changes by
  Δbeam · cos(zenith) + Δdiffuse.
- Dew point: follows the perturbed temperature and relative humidity, from which
  EnergyPlus computes the outdoor humidity ratio.
- Sky infrared radiation: scaled with the clear-sky emissivity and the fourth power of the
  air temperature, so that the sky temperature follows the air temperature.
- Wind direction: unchanged in calm hours.

EnergyPlus computes the daylight illuminance from the solar radiation, so the daylighting
controls of the building follow the perturbed radiation.

### Settings

`weather_variability` maps EPW columns to their noise settings, a list
`[sigma, mu, tau]` or `[sigma, mu, tau, [min, max]]` (additive noise) or a dict:

| Key | Default | Description |
|---|---|---|
| `sigma` | Required | Stationary standard deviation: in the units of the column (additive) or of the logarithm of the factor (multiplicative, 0.15 ≈ 15 %) |
| `tau` | Required | Correlation time [h], at least 1 |
| `mu` | 0 | Mean of the noise; multiplicative noise has a mean factor exp(mu) |
| `mode` | `additive` | `additive` or `multiplicative` |
| `range` | None | `[min, max]` clipping range, applied together with the valid range of the column |
| `group` | None | Name shared by columns whose noise uses the same random sequence; they must have the same `tau` |

sigma, mu and tau can be `[low, high]` ranges, sampled at every episode. The columns that
accept noise:

| EPW column | Modes | Valid range |
|---|---|---|
| Dry Bulb Temperature | Additive | [−70, 70] °C |
| Relative Humidity | Additive, multiplicative | [0, 100] % |
| Atmospheric Station Pressure | Additive, multiplicative | [31 000, 120 000] Pa |
| Horizontal Infrared Radiation Intensity | Additive, multiplicative | ≥ 0 W/m² |
| Direct Normal Radiation | Additive, multiplicative | ≥ 0 W/m² |
| Diffuse Horizontal Radiation | Additive, multiplicative | ≥ 0 W/m² |
| Wind Speed | Additive, multiplicative | [0, 40] m/s |
| Wind Direction | Additive, wrapped to [0, 360) (no `range`) | [0, 360) ° |

Dew Point Temperature and Global Horizontal Radiation are computed from the other columns
and do not accept noise. Invalid settings raise `ValueError` when the environment is
created or reset. The functions are documented in
[sinergym_lite.utils.weather](../api/sinergym_lite.utils.weather.md).

### Usage examples

Default noise, and the settings drawn for the episode:

```python
import gymnasium as gym
import sinergym_lite

env = gym.make('Eplus-hp_hf_heating_residential-stockholm-continuous-v1')
obs, info = env.reset(seed=0)   # noisy weather file in env.unwrapped.episode_dir
print(env.unwrapped.model.weather_variability_config)
```

No noise in any episode:

```python
env = gym.make('Eplus-hp_hf_heating_residential-stockholm-continuous-v1',
               weather_variability=None)

from sinergym_lite.utils.evaluation import make_env
env = make_env(weather_noise=False)
```

```bash
uv run python scripts/rbc.py --no-weather-noise   # also rand.py
```

In the configuration of `rl.py`, `weather_noise: false` in the `environment` (training)
or `evaluation` section.

Other settings for every episode (they replace the default ones as a whole):

```python
import math

env = gym.make(
    'Eplus-hp_hf_heating_residential-stockholm-continuous-v1',
    weather_variability={
        # sigma drawn in [1, 3] C at every episode, correlation time of two days
        'Dry Bulb Temperature': {'sigma': [1.0, 3.0], 'tau': 48.0},
        # Cloudier weather: one factor for beam and diffuse radiation, with mean 0.8
        'Direct Normal Radiation': {'sigma': 0.3, 'mu': math.log(0.8), 'tau': 6.0,
                                    'mode': 'multiplicative', 'group': 'solar'},
        'Diffuse Horizontal Radiation': {'sigma': 0.3, 'mu': math.log(0.8), 'tau': 6.0,
                                         'mode': 'multiplicative', 'group': 'solar'},
        # [sigma, mu, tau, [min, max]]: additive noise clipped to [0, 15] m/s
        'Wind Speed': [1.0, 0.0, 10.0, [0.0, 15.0]],
    },
)
```

The same settings in the YAML file of an environment:

```yaml
weather_variability:
  Dry Bulb Temperature: {sigma: [1.0, 3.0], tau: 48.0}
  Direct Normal Radiation: {sigma: 0.3, mu: -0.223, tau: 6.0, mode: multiplicative, group: solar}
  Diffuse Horizontal Radiation: {sigma: 0.3, mu: -0.223, tau: 6.0, mode: multiplicative, group: solar}
  Wind Speed: [1.0, 0.0, 10.0, [0.0, 15.0]]
```

Other settings, or no noise, for one episode; the next resets use the settings of the
environment again:

```python
obs, info = env.reset(options={'weather_variability': {'Wind Speed': [1.0, 0.0, 10.0]}})
obs, info = env.reset(options={'weather_variability': None})
```

Noise on a weather file without an environment, e.g. to study or reuse the perturbed
weather:

```python
import numpy as np
from epw.weather import Weather
from sinergym_lite.utils.weather import ornstein_uhlenbeck_process

weather = Weather()
weather.read('sinergym_lite/data/weather/SWE_Stockholm.Arlanda.024600_IWEC.epw')
settings = gym.spec('Eplus-hp_hf_heating_residential-stockholm-continuous-v1').kwargs[
    'weather_variability']
weather.dataframe = ornstein_uhlenbeck_process(weather.dataframe, settings,
                                               np.random.default_rng(0))
weather.write('out/stockholm_noisy.epw')
```

Complete script: [weather_variability.py](../examples/weather_variability.py) (change of
the outdoor conditions observed by the agent with each setting).

### Random generator and seeds

The environment has one random generator (`np_random`) for the weather noise and the
wrappers that use it (e.g. random setpoints):

- `reset(seed=s)` reseeds it: the same seed gives the same episode.
- `reset()` continues its sequence: consecutive episodes differ.
- `gym.make(env_id, seed=s)` seeds it at creation.

## Action spaces

The building has 6 actuators, applied during the whole control step:

| Index | Name | Values |
|---|---|---|
| 0-4 | `living_valve`, `kitchen_valve`, `bed1_valve`, `bed2_valve`, `bed3_valve` | 0 = closed, 1 = open (full design flow through the circuit) |
| 5 | `supply_water_setpoint` | Heat pump supply water temperature [°C], 25-45 |

![Action spaces and their mapping to the actuators](../images/actions.svg)

Each environment is wrapped by a Gymnasium action wrapper of
[wrappers.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/wrappers.py) that exposes one action space and maps its actions to the actuator
values. The wrappers read the number of valves and the supply temperature limits from the
action space of `EplusEnv`:

| Variant | Wrapper (arguments) | Action space | Mapping to the actuators |
|---|---|---|---|
| `discrete` | `DiscreteHeatingActions` (`supply_step=1.0`) | `MultiDiscrete([2, 2, 2, 2, 2, 21])` | Valves as they are; supply temperature `25 + i * supply_step` °C. |
| `continuous` | `ContinuousHeatingActions` (`valve_threshold=0.5`) | `Box(low=[0, 0, 0, 0, 0, 25], high=[1, 1, 1, 1, 1, 45])` | Valve values rounded: open when ≥ `valve_threshold`, closed otherwise; supply temperature clipped to [25, 45] °C. |

`info['action']` holds the actuator values applied to the building. The spaces exposed to an
RL algorithm (e.g. `Box` in [-1, 1]) are described in
[Reinforcement learning](../controllers/rl.md#action-spaces).

Examples: [sac_continuous.yaml](../examples/sac_continuous.yaml) (continuous environment),
[dqn_discrete.yaml](../examples/dqn_discrete.yaml) and
[td3_discrete.yaml](../examples/td3_discrete.yaml) (discrete environment).

## Observations

The observation is a `float32` array with 70 values, ordered as
`env.get_wrapper_attr('observation_variables')`. Each variable is the value at the end of the
simulation step (HVAC variables: last HVAC sub-step, see
[EnergyPlus model](energyplus-model.md#time-step)).

Zones: `living`, `kitchen`, `bed1`, `bed2`, `bed3` (agent-controlled circuits) and `bath`,
`bath2`, `bath3` (thermostat-controlled circuits).

| Variable | Count | Unit | Description | EnergyPlus output (key) |
|---|---|---|---|---|
| `month` | 1 | 1-12 | Month | API time function |
| `day_of_month` | 1 | 1-31 | Day of the month | API time function |
| `day_of_week` | 1 | 1-7 | Day of the week (1 = Sunday) | API time function |
| `hour` | 1 | 0-23 | Hour | API time function |
| `outdoor_temperature` | 1 | °C | Outdoor dry bulb temperature | Site Outdoor Air DryBulb Temperature |
| `outdoor_humidity` | 1 | % | Outdoor relative humidity | Site Outdoor Air Relative Humidity |
| `wind_speed` | 1 | m/s | Wind speed | Site Wind Speed |
| `wind_direction` | 1 | deg | Wind direction | Site Wind Direction |
| `diffuse_solar_radiation` | 1 | W/m² | Diffuse solar radiation | Site Diffuse Solar Radiation Rate per Area |
| `direct_solar_radiation` | 1 | W/m² | Direct solar radiation | Site Direct Solar Radiation Rate per Area |
| `<zone>_air_temperature` | 8 (all zones) | °C | Zone air temperature | Zone Air Temperature |
| `<zone>_operative_temperature` | 5 | °C | Zone operative temperature | Zone Operative Temperature |
| `<zone>_air_humidity` | 5 | % | Zone air relative humidity | Zone Air Relative Humidity |
| `<zone>_occupancy` | 5 | people | Occupants | Zone People Occupant Count |
| `<zone>_floor_temperature` | 5 | °C | Floor surface temperature (room side) | Surface Inside Face Temperature (main floor surface) |
| `<zone>_slab_temperature` | 5 | °C | Slab temperature at the pipe plane | Surface Internal Source Location Temperature |
| `<zone>_circuit_flow_rate` | 5 | kg/s | Water flow through the circuit | Zone Radiant HVAC Mass Flow Rate |
| `<zone>_circuit_return_temperature` | 5 | °C | Water temperature at the circuit outlet | Zone Radiant HVAC Outlet Temperature |
| `<zone>_circuit_heating_rate` | 5 | W | Heat delivered by the circuit | Zone Radiant HVAC Heating Rate |
| `heat_pump_supply_temperature` | 1 | °C | Water temperature at the heat pump outlet (controlled by the supply setpoint) | Heat Pump Load Side Outlet Temperature |
| `heat_pump_return_temperature` | 1 | °C | Water temperature at the heat pump inlet (bottom of the buffer tank) | Heat Pump Load Side Inlet Temperature |
| `heat_pump_flow_rate` | 1 | kg/s | Water flow through the heat pump | Heat Pump Load Side Mass Flow Rate |
| `heat_pump_heating_rate` | 1 | W | Heat delivered by the heat pump | Heat Pump Load Side Heat Transfer Rate |
| `heat_pump_electricity_rate` | 1 | W | Heat pump electric power | Heat Pump Electricity Rate |
| `heat_pump_part_load_ratio` | 1 | 0-1 | Heat pump part-load ratio | Heat Pump Part Load Ratio |
| `heat_pump_cycling_ratio` | 1 | 0-1 | Fraction of the step with the compressor on (below 1: on/off cycles under the minimum part-load ratio) | Heat Pump Cycling Ratio |
| `circulation_pump_electricity_rate` | 1 | W | Circulation pump (heating water loop) electric power | Pump Electricity Rate |
| `charging_pump_electricity_rate` | 1 | W | Charging pump (heat pump loop) electric power | Pump Electricity Rate |
| `buffer_tank_temperature` | 1 | °C | Mean water temperature of the buffer tank (state of charge) | Water Heater Tank Temperature |
| `buffer_tank_supply_temperature` | 1 | °C | Water temperature at the top outlet of the buffer tank (supply water of the circuits) | Water Heater Use Side Outlet Temperature |
| `hvac_electricity_demand_rate` | 1 | W | HVAC electric power (heat pump + pumps) | Facility Total HVAC Electricity Demand Rate |

With [random setpoints](#random-setpoints), 5 variables `<zone>_air_temperature_setpoint`
[°C] are appended. Variables are added or removed in the `variables` and `meters` sections
of the YAML file; [`ObservationFilter`](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/wrappers.py) selects some of them
for an agent and [`DatetimeWrapper`](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/wrappers.py) encodes `month`,
`day_of_month` and `hour` as sine/cosine.

## Reward functions

Both functions are in [rewards.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/rewards.py) and take the same arguments.
With `P` the HVAC electric power [W] and `C` the sum over the 5 controlled zones of the
distance of the air temperature to its comfort range [°C]:

| Class | Reward |
|---|---|
| `LinearReward` (registered) | `R = -W λE P - (1 - W) λT C` |
| `ComfortPriorityReward` | `R = -W λE P / sqrt(1 + C) - (1 - W) λT C` |

Registered arguments: `W = 0.5`, `λE = 1e-3`, `λT = 1` and comfort range [19, 21] °C. The
winter range applies in the heating season (1 October - 30 April) and the summer range from
`summer_start` (1 May) to `summer_final` (30 September). `ComfortPriorityReward` reduces the
energy penalty while comfort is violated, so comfort is recovered first; with all zones in
their range it equals `LinearReward`.

Scale of the terms: `λE = 1e-3` expresses P in kW, so 1 kW of electric power weighs the same
as 1 °C of violation in one zone. Over the heating season (30-minute steps, weather noise):

| Policy | P mean (max) | C mean | Energy term | Comfort term |
|---|---|---|---|---|
| Rule-based controller | 0.88 kW (3.7 kW) | 0.07 °C | 0.44 | 0.04 |
| Random actions | 1.30 kW (4.2 kW) | 17.9 °C | 0.65 | 8.9 |

Keeping the 5 zones 1 °C warmer costs about 0.05 kW of electricity (0.02 per step), whereas
1 °C below the range in the 5 zones costs 2.5 per step. The reward therefore favours keeping
every zone in its range and, within the range, the lowest consumption; switching the heating
off only pays when the violation it causes stays below `λE P` (e.g. 1.3 °C summed over the
zones at 1.3 kW).

The reward of a control step is the one of its last simulation step. The terms are added to
`info`: `energy_term`, `comfort_term`, `energy_penalty`, `comfort_penalty`,
`total_power_demand` (P), `total_temperature_violation` (C), `reward_weight` (W) and
`comfort_ranges` (`{temperature variable: (low, up)}`).

Another reward class or other arguments can be passed to `gym.make` (`reward`,
`reward_kwargs`) or set in the YAML file of [rl.py](../controllers/rl.md#configuration).

Examples: [custom_reward.py](../examples/custom_reward.py) (reward class derived from
`LinearReward`) and [ppo_comfort_priority.yaml](../examples/ppo_comfort_priority.yaml)
(`ComfortPriorityReward` with other arguments).

## Wrappers

[wrappers.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/wrappers.py) contains the wrappers of the environments
and of the agents:

| Wrapper | Type | Purpose | Applied by |
|---|---|---|---|
| `DiscreteHeatingActions`, `ContinuousHeatingActions` | action | Expose the action space of a variant (`discrete`, `continuous`) and map its actions to the actuator values ([Action spaces](#action-spaces)) | `gym.make` (registered ids) |
| `RandomSetpoints` | environment | Random comfort setpoints per zone ([below](#random-setpoints)) | `make_env(random_setpoints=...)`, `--random-setpoints` of the scripts, `environment.random_setpoints` of rl.py; disabled by default |
| `ObservationFilter` | observation | Keeps some observation variables, in a given order | `agent.observation_variables` of rl.py |
| `DatetimeWrapper` | observation | Replaces `month`, `day_of_month` and `hour` with their cosine and sine (`month_cos`, `month_sin`, `day_cos`, ...) | `agent.datetime_encoding` of rl.py |
| `MultiDiscreteToDiscrete` | action | `MultiDiscrete` → `Discrete(prod(nvec))`, one action per combination | `agent.action_space: discrete` of rl.py |
| `MultiDiscreteToBox` | action | `MultiDiscrete` → `Box` in [-1, 1], each dimension split into equal intervals | `agent.action_space: box` of rl.py (discrete environment) |

Each wrapper keeps `observation_variables` up to date, so wrappers can be stacked in any
order that respects their inputs (e.g. `DatetimeWrapper` after `ObservationFilter`).
[rl.py](../controllers/rl.md#action-spaces) also uses `RescaleAction` (Gymnasium) and
`Monitor` and `VecNormalize` (stable-baselines3).

```python
import gymnasium as gym
import sinergym_lite
from sinergym_lite.utils.wrappers import (DatetimeWrapper, MultiDiscreteToDiscrete,
                                          ObservationFilter, RandomSetpoints)

env = gym.make('Eplus-hp_hf_heating_residential-stockholm-discrete-v1')
env = RandomSetpoints(env, interval_hours=12)
env = ObservationFilter(env, ['month', 'hour', 'outdoor_temperature',
                              'living_air_temperature', 'living_air_temperature_setpoint'])
env = DatetimeWrapper(env)        # month_cos, month_sin, hour_cos, hour_sin, ...
env = MultiDiscreteToDiscrete(env)  # Discrete(672)
```

Example: [stacked_wrappers.py](../examples/stacked_wrappers.py).

### Random setpoints

[`RandomSetpoints`](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/wrappers.py) gives each controlled zone a comfort
setpoint that changes during the episode. It is disabled by default: without it, the comfort
range is the seasonal one of the reward.

| Argument | Default | Meaning |
|---|---|---|
| `setpoint_range` | (19, 22) | Lowest and highest setpoint [°C] |
| `resolution` | 0.5 | Setpoint step [°C] |
| `comfort_band` | 2.0 | Comfort range: `setpoint ± comfort_band / 2` |
| `interval_hours` | 24 | Mean (random) or fixed time between changes [h] |
| `random_interval` | true | true: each zone changes independently, with exponentially distributed times between changes; false: all zones change every `interval_hours` |
| `temperature_variables` | temperature variables of the reward | Variables with a setpoint |

Setpoints are drawn at every reset, a new setpoint always differs from the previous one, and
changes apply from the next control step. The comfort ranges of the reward follow the
setpoints, the setpoints are appended to the observation as
`<zone>_air_temperature_setpoint`, and `info['setpoints']` holds the setpoints used in the
reward of the step. The draws use the random generator of the environment, so they are
reproducible with `reset(seed=...)`. The [rule-based controller](../controllers/rbc.md) uses
these setpoints when they are observed.

Examples: [ppo_random_setpoints.yaml](../examples/ppo_random_setpoints.yaml) and
[stacked_wrappers.py](../examples/stacked_wrappers.py).

## Step information

The following information is provided by the `info` dictionary returned at each step:

| Key | Content |
|---|---|
| `month`, `day`, `hour`, `is_raining`, `time_elapsed(hours)` | Date and weather at the end of the step |
| `action` | Actuator values applied during the step |
| `timestep` | Control steps since reset |
| `simulation_timestep` | Simulation steps since the start of the episode |
| reward terms | See [Reward functions](#reward-functions); terms of the last simulation step |
| `substeps` | One dict per simulation step: `simulation_timestep`, `observation`, `reward` and the reward terms |
| `setpoints` | Setpoints of the step (with `RandomSetpoints`) |

## Python API

```python
import gymnasium as gym
import sinergym_lite
from sinergym_lite.utils.rewards import ComfortPriorityReward

env = gym.make(
    'Eplus-hp_hf_heating_residential-stockholm-continuous-v1',
    building_config={'runperiod': [10, 1, 2023, 16, 1, 2023], 'timesteps_per_hour': 4},
    actions_per_hour=4,               # one action every 15 minutes
    weather_variability=None,         # no weather noise
    reward=ComfortPriorityReward,
)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

Keyword arguments of `gym.make` replace the registered ones (`building_config` and
`reward_kwargs` as a whole).
[`make_env`](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/evaluation.py)
merges them with the registered values and can add random setpoints:

```python
from sinergym_lite.utils.controllers import RadiantRBC
from sinergym_lite.utils.evaluation import evaluate_policy, make_env, run_episode, summarize

env = make_env(
    'Eplus-hp_hf_heating_residential-stockholm-continuous-v1',
    runperiod=[10, 1, 2023, 16, 1, 2023],
    random_setpoints={'interval_hours': 12},
)
data = run_episode(env, RadiantRBC(env), seed=0)   # DataFrame, one row per simulation step
print(summarize(data))
datas, summary, table = evaluate_policy(env, RadiantRBC(env), seeds=[1000, 1001, 1002])
env.close()
```

### Parallel environments

Each environment runs its EnergyPlus simulation in a background thread of its process.
Several environments can be simulated in parallel, one per process, with the
`SubprocVecEnv` of stable-baselines3 (or `gymnasium.vector.AsyncVectorEnv`):

```python
from stable_baselines3.common.vec_env import SubprocVecEnv
from sinergym_lite.utils.evaluation import make_env

def make(index):
    return lambda: make_env(env_name=f'parallel-{index}', show_progress=False)

if __name__ == '__main__':  # the subprocesses import the main module
    venv = SubprocVecEnv([make(i) for i in range(4)])
```

- Each environment needs one CPU core; the throughput grows almost linearly with the
  number of environments up to the number of cores.
- `show_progress=False` disables the progress bar of the episodes, which the processes
  would draw on the same terminal.
- Each environment writes to its own folder `out/<env_name>-res<N>/`.
- Environments in the same process (`DummyVecEnv`) work, but they are simulated one after
  the other.

Training with parallel environments in rl.py: `training.n_envs` (see
[Reinforcement learning](../controllers/rl.md#parallel-environments)). Example:
[parallel_envs.py](../examples/parallel_envs.py).

### Modules

Modules of the package (classes, functions and their arguments in the
[API reference](../api/README.md)):

| Module | Content |
|---|---|
| [envs/eplus_env.py](../api/sinergym_lite.envs.eplus_env.md) | `EplusEnv`, the Gymnasium environment. |
| [simulators/eplus.py](../api/sinergym_lite.simulators.eplus.md) | EnergyPlus run in a background thread through the pyenergyplus API. |
| [config/modeling.py](../api/sinergym_lite.config.modeling.md) | Building model, weather files and episode folders. |
| [utils/weather.py](../api/sinergym_lite.utils.weather.md) | Weather variability: noise settings, Ornstein-Uhlenbeck noise and consistency of the weather file. |
| [utils/rewards.py](../api/sinergym_lite.utils.rewards.md) | `LinearReward`, `ComfortPriorityReward`. |
| [utils/wrappers.py](../api/sinergym_lite.utils.wrappers.md) | `RandomSetpoints`, `ObservationFilter`, `DatetimeWrapper`, `DiscreteHeatingActions`, `ContinuousHeatingActions`, `MultiDiscreteToDiscrete`, `MultiDiscreteToBox`. |
| [utils/controllers.py](../api/sinergym_lite.utils.controllers.md) | Rule-based controller `RadiantRBC`. |
| [utils/evaluation.py](../api/sinergym_lite.utils.evaluation.md) | Environment creation, episodes, metrics and results files. |
| [utils/constants.py](../api/sinergym_lite.utils.constants.md) | Paths and log levels. |

More examples: [environment.py](../examples/environment.py) (control loop),
[controllers.py](../examples/controllers.py) (custom controllers evaluated and saved) and
[train_sb3.py](../examples/train_sb3.py) (stable-baselines3 without `rl.py`); the full list is
in [Examples](../examples/README.md).
