# Rule-based controller

This page describes `RadiantRBC`, the rule-based controller used as the baseline of the
environments: its control rules for the valves and the supply water temperature, its
parameters, how to evaluate it with `scripts/rbc.py` or from Python, and how to evaluate
other controllers with the same protocol.

**Contents**

- [Control rules](#control-rules)
- [Parameters](#parameters)
- [Evaluation](#evaluation)
- [Custom controllers](#custom-controllers)

## Control rules

![Rule-based controller: valve thermostat and heating curve](../images/rbc.svg)

[controllers.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/controllers.py)
sets the 6 actuators of the environments at every control step:

- **Valves**: one thermostat with hysteresis per circuit (living room, kitchen and bedrooms
  1-3), on the air temperature of its zone. The valve opens when the temperature falls below
  `setpoint - deadband / 2` (19.75 °C) and closes when it rises above
  `setpoint + deadband / 2` (20.25 °C); in between, it keeps its state. The setpoint is
  20 °C, or the observation variable `<zone>_air_temperature_setpoint` with
  [random setpoints](../environment/environments.md#random-setpoints).
- **Supply water temperature**: heating curve, linear in the outdoor air temperature from
  36 °C at -18 °C to 26 °C at 15 °C, constant outside that range and clipped to [25, 45] °C.
  On the discrete environment it is rounded to the nearest index (1 °C steps).

The controller reads the variables by name (`observation_variables` of the environment), so
the observation must contain `outdoor_temperature` and `<zone>_air_temperature` of the 5
zones. It returns actions of the action space of the environment, `MultiDiscrete`
(`discrete-v1`) or `Box` (`continuous-v1`). The valve states are kept between steps;
`reset()` opens all valves.

## Parameters

| Argument | Default | Meaning |
|---|---|---|
| `env` | | Environment (it may be wrapped) |
| `zones` | `('living', 'kitchen', 'bed1', 'bed2', 'bed3')` | Zone prefixes, in the order of the valves of the action |
| `setpoint` | 20.0 | Air temperature setpoint [°C] of the zones without a setpoint variable |
| `deadband` | 0.5 | Hysteresis band of the thermostats [°C] |
| `heating_curve` | `((-18, 36), (15, 26))` | Two points (outdoor temperature [°C], supply temperature [°C]) |
| `supply_limits` | `(25, 45)` | Limits of the supply temperature [°C] |

## Evaluation

[scripts/rbc.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rbc.py)
evaluates the controller with the protocol of `rl.py`: one episode per seed (1000, 1001,
1002 by default) with weather noise. Its options and output files are described in
[Scripts and results](../scripts.md#scripts).

```bash
uv run python scripts/rbc.py                       # heating season, 3 episodes
uv run python scripts/rbc.py --random-setpoints    # random comfort setpoints per zone
uv run python scripts/rbc.py --runperiod 10,1,2023,16,1,2023 --episodes 1 --no-weather-noise
```

Over the heating season, the controller uses 4 462 kWh of HVAC electricity and keeps the
zones in the comfort range 97.2 % of the time (reward -4 837); the comparison with random
actions and with random setpoints is in
[Reference results](../scripts.md#reference-results).

From Python, with other parameters:

```python
import os

from sinergym_lite.utils.controllers import RadiantRBC
from sinergym_lite.utils.evaluation import RESULTS_DIR, evaluate_policy, make_env, save_run

env = make_env(
    'Eplus-hp_hf_heating_residential-stockholm-continuous-v1',
    runperiod=[10, 1, 2023, 16, 1, 2023],
)
rbc = RadiantRBC(env, setpoint=20.5, deadband=0.4, heating_curve=((-18, 38), (15, 27)))
datas, summary, episodes = evaluate_policy(env, rbc, seeds=[1000, 1001])
save_run(os.path.join(RESULTS_DIR, 'rbc-custom'), datas[0], summary, episodes)
env.close()
```

Or step by step:

```python
obs, info = env.reset(seed=0)
rbc.reset()
terminated = truncated = False
while not (terminated or truncated):
    obs, reward, terminated, truncated, info = env.step(rbc(obs))
```

## Custom controllers

`run_episode` and `evaluate_policy`
([evaluation.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/evaluation.py))
accept any callable that maps an observation to an action of the environment; its `reset`
method, if any, is called before each episode. Runs saved with `save_run` in
`out/results/<name>/` are compared with `plot_results.py`
([Figures](../scripts.md#figures)).

Example: [controllers.py](../examples/controllers.py) evaluates `RadiantRBC` with other
parameters and a controller written as a function (thermostats with a night setback), and
saves both runs for `plot_results.py`.
