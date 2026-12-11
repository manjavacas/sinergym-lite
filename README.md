<p align="center">
  <img src="docs/images/logo.png" alt="sinergym-lite" width="320">
</p>

<p align="center">
  <a href="https://github.com/manjavacas/sinergym-lite/tags"><img src="https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmanjavacas%2Fsinergym-lite%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=green" alt="Version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/downloads/release/python-3120/"><img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12"></a>
  <a href="https://energyplus.net/"><img src="https://img.shields.io/badge/EnergyPlus-26.1.0-orange.svg" alt="EnergyPlus 26.1"></a>
  <a href="https://gymnasium.farama.org/"><img src="https://img.shields.io/badge/Gymnasium-%E2%89%A51.2-0081A5.svg" alt="Gymnasium"></a>
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
</p>

sinergym-lite is a lightweight framework, derived from
[Sinergym](https://github.com/ugr-sail/sinergym), that runs [EnergyPlus](https://energyplus.net/)
building simulations and exposes them as [Gymnasium](https://gymnasium.farama.org/)
environments. It enables the development and evaluation of HVAC controllers, from rule-based control to
reinforcement learning agents.

- **Environments defined in YAML files**: building model, weather, observed variables,
  actuators, action spaces and reward function.
- **Stochastic episodes**: weather noise (enabled by default) and optional random comfort
  setpoints, reproducible with seeds.
- **Action spaces for every algorithm**: discrete and continuous variants of the same
  environment, exposed to each algorithm in the form it supports
  ([compatibility table](docs/controllers/rl.md#action-spaces)).
- **Tools**: evaluation helpers with metrics and results files, a training script for any
  stable-baselines3 or sb3-contrib algorithm configured in YAML, with environments simulated
  in parallel, periodic multi-seed evaluation, hyperparameter tuning with Optuna, and
  figures that compare runs or show the control of one run.

## Test environment

The repository includes a single building: a two-storey house in Stockholm heated by hydronic
floor heating, an air-to-water heat pump and a buffer tank. A controller sets the supply water
temperature of the heat pump and opens or closes the valves of the 5 main floor heating
circuits. See [Gymnasium envs](docs/environment/environments.md).

## Setup

Requirements: Linux x86_64, [uv](https://docs.astral.sh/uv/) and `curl`.

```bash
./setup.sh
```

The script downloads **EnergyPlus 26.1.0** into `.energyplus/` and creates the virtual
environment `.venv` with **Python 3.12** and the dependency groups `dev` (pytest), `rl`
(stable-baselines3, sb3-contrib and the CPU build of PyTorch) and `plots` (matplotlib).
Nothing is installed outside the project folder (apart from `uv`'s cache and Python).

Run on a project that is already set up, the script restores it to a fresh state: after a
confirmation, it deletes `.venv/`, `.energyplus/`, the outputs and results in `out/` and the
caches, and installs everything again. Source files are not modified.

```bash
./setup.sh -y                      # fresh install
./setup.sh -y --keep-energyplus    # fresh install without downloading EnergyPlus again
```

## Quick start

Different base scripts are included for different controllers and functionalities:

```bash
uv run python scripts/rbc.py               # rule-based controller, one heating season, 3 seeds
uv run python scripts/rand.py              # random actions
uv run python scripts/rl.py                # train and evaluate the agent of scripts/config_rl.yaml
uv run python scripts/rl_tuning.py         # tune its hyperparameters (config_rl_tuning.yaml)
uv run python scripts/plot_stats.py        # compare the results (out/plots)
uv run python scripts/plot_control.py ppo  # training and control of one run (out/plots/ppo)
```

Basic usage example:

```python
import gymnasium as gym
import sinergym_lite

env = gym.make('Eplus-hp_hf_heating_residential-stockholm-continuous-v1')
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

Results are written to `out/` by default.

## Documentation

Also published at <https://manjavacas.github.io/sinergym-lite/>.

- **[Environments](docs/environment/README.md)**
  - [Gymnasium envs](docs/environment/environments.md): environment ids, steps, weather
    variability and seeds, action spaces, observation variables, reward functions, wrappers,
    Python API.
  - [EnergyPlus model](docs/environment/energyplus-model.md): time step, heat pump, water loops,
    buffer tank and circuits, envelope and internal loads, EnergyPlus warnings.
- **[Controllers](docs/controllers/README.md)**
  - [Rule-based controller](docs/controllers/rbc.md): control rules of the valves and the supply
    temperature, parameters, evaluation, custom controllers.
  - [Reinforcement learning](docs/controllers/rl.md): configuration of `rl.py`, action spaces,
    compatible algorithms, observations, training and evaluation.
  - [Hyperparameter tuning](docs/controllers/tuning.md): search of the hyperparameters of an
    agent with Optuna, pruning and parallel trials.
  - [RL control](docs/controllers/rl-control.md): training and evaluation of the reference SAC
    and PPO agents, compared with the rule-based controller, and their figures.
- **[Scripts and results](docs/scripts.md)**: scripts and their options, output files, figures,
  reference results and tests.
- **[Examples](docs/examples/README.md)**: configurations of `rl.py` and Python scripts
  (algorithms, environment settings, rewards, wrappers, controllers).
- **[API](docs/api/README.md)**: reference of the modules of the package and of the scripts
  (classes, functions, arguments, return values and exceptions).

## Credits and license

sinergym-lite is distributed under the [MIT](LICENSE) license. It is derived from
[Sinergym](https://github.com/ugr-sail/sinergym) (MIT license), and its logo is based on the
Sinergym logo. If you use this project, please cite the Sinergym paper:

```bibtex
@article{campoy2025sinergym,
  title   = {Sinergym -- A virtual testbed for building energy optimization with
             Reinforcement Learning},
  author  = {Campoy-Nieves, Alejandro and Manjavacas, Antonio and Jim{\'e}nez-Raboso, Javier
             and Molina-Solana, Miguel and G{\'o}mez-Romero, Juan},
  journal = {Energy and Buildings},
  volume  = {327},
  pages   = {115075},
  year    = {2025},
  doi     = {10.1016/j.enbuild.2024.115075}
}
```
