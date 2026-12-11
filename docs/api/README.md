# API

This section is the reference of the code of sinergym-lite: one page per module of the
package and per script, with its constants, its public classes (constructor, methods
and properties) and its public functions, their signatures, arguments, return values
and exceptions. The pages are generated from the docstrings of the code:

```bash
uv run python docs/api/generate.py
```

**Contents**

- [Package](#package)
- [Scripts](#scripts)

## Package

| Module | Content |
|---|---|
| [sinergym_lite](sinergym_lite.md) | sinergym-lite: EnergyPlus building simulations as Gymnasium environments. |
| [sinergym_lite.config.modeling](sinergym_lite.config.modeling.md) | Building model, weather and output folder management for the sinergym-lite environments. |
| [sinergym_lite.envs.eplus_env](sinergym_lite.envs.eplus_env.md) | Gymnasium environment backed by an EnergyPlus simulation. |
| [sinergym_lite.simulators.eplus](sinergym_lite.simulators.eplus.md) | EnergyPlus simulator that runs an episode through the pyenergyplus API in a background thread. |
| [sinergym_lite.utils.common](sinergym_lite.utils.common.md) | Helper functions: dynamic imports, dates and YAML configuration parsing. |
| [sinergym_lite.utils.constants](sinergym_lite.utils.constants.md) | Package constants: paths, dates and logging. |
| [sinergym_lite.utils.controllers](sinergym_lite.utils.controllers.md) | Rule-based controllers for the hp_hf_heating_residential environments. |
| [sinergym_lite.utils.evaluation](sinergym_lite.utils.evaluation.md) | Run episodes of the hp_hf_heating_residential environments, compute metrics and save results. |
| [sinergym_lite.utils.logger](sinergym_lite.utils.logger.md) | Terminal output: coloured log messages, progress bars and console messages. |
| [sinergym_lite.utils.rewards](sinergym_lite.utils.rewards.md) | Reward functions. |
| [sinergym_lite.utils.weather](sinergym_lite.utils.weather.md) | Weather noise: Ornstein-Uhlenbeck perturbation of EPW weather data. |
| [sinergym_lite.utils.wrappers](sinergym_lite.utils.wrappers.md) | Gymnasium wrappers for the sinergym-lite environments. |

## Scripts

| Module | Content |
|---|---|
| [scripts/plot_control.py](scripts.plot_control.md) | Show one run in detail: training curves and the control of the building over the episode. |
| [scripts/plot_stats.py](scripts.plot_stats.md) | Compare the results of several runs: metrics, time series and training curves. |
| [scripts/rand.py](scripts.rand.md) | Evaluate a policy with random actions and save the results. |
| [scripts/rbc.py](scripts.rbc.md) | Evaluate the rule-based controller and save the results. |
| [scripts/rl.py](scripts.rl.md) | Train and evaluate a stable-baselines3 or sb3-contrib agent. |
| [scripts/rl_tuning.py](scripts.rl_tuning.md) | Tune the hyperparameters of an rl.py agent with Optuna. |
