<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.png">
    <img src="docs/images/logo.png" alt="sinergym-lite" width="320">
  </picture>
</p>

<p align="center">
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
environments, to develop and evaluate HVAC controllers, from rule-based controllers to
reinforcement learning agents.

- **Environments defined in YAML files**: building model, weather, observed variables,
  actuators, action spaces and reward function.
- **Simulation and control steps**: the agent can act less often than EnergyPlus simulates;
  the observations of every simulation step remain available.
- **Stochastic episodes**: weather noise (enabled by default) and optional random comfort
  setpoints, reproducible with seeds.
- **Action spaces for every algorithm**: discrete and continuous variants of the same
  environment, exposed to each algorithm in the form it supports
  ([compatibility table](docs/rl.md#action-spaces)).
- **Tools**: evaluation helpers with metrics and results files, a training script for any
  stable-baselines3 or sb3-contrib algorithm configured in YAML, periodic multi-seed
  evaluation and comparison figures.

## Test environment

The repository includes one building: a two-storey house in Stockholm heated by hydronic
floor heating and an air-to-water heat pump. A controller sets the supply water temperature of
the heat pump and opens or closes the valves of the 5 main floor heating circuits. See
[docs/environment.md](docs/environment.md).

## Setup

Requirements: Linux x86_64, [uv](https://docs.astral.sh/uv/) and `curl`.

```bash
./setup.sh
```

The script downloads **EnergyPlus 26.1.0** into `.energyplus/` and creates the virtual
environment `.venv` with **Python 3.12** and the dependency groups `dev` (pytest), `rl`
(stable-baselines3, sb3-contrib and the CPU build of PyTorch) and `plots` (matplotlib). It can
be run again at any time; nothing is installed outside the project folder (apart from `uv`'s
cache and Python). After deleting `.venv` or running `uv sync --reinstall`, run it again.

## Quick start

```bash
uv run python scripts/rbc.py             # rule-based controller, one heating season, 3 seeds
uv run python scripts/rand.py            # random actions
uv run python scripts/rl.py              # train and evaluate the agent of scripts/config_rl.yaml
uv run python scripts/plot_results.py    # compare the results (out/plots)
uv run pytest                            # tests
```

```python
import gymnasium as gym
import sinergym_lite

env = gym.make('Eplus-hp_hf_heating_residential-stockholm-continuous-v1')
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

Results are written to `out/` (`SINERGYM_OUTPUT_DIR` sets another folder).

## Documentation

Also published at <https://manjavacas.github.io/sinergym-lite/>.

| Document | Content |
|---|---|
| [Environment](docs/environment.md) | Environment ids, steps, weather noise and seeds, action spaces, observation variables, reward functions, wrappers, Python API. |
| [Reinforcement learning](docs/rl.md) | Configuration of `rl.py`, action spaces, compatible algorithms, observations, training and evaluation. |
| [Scripts and results](docs/scripts.md) | Scripts and their options, output files, figures, reference results and tests. |
| [Building model](docs/model.md) | Heat pump, water loop, envelope and simulation notes. |
| [Examples](docs/examples/README.md) | Configurations of `rl.py` (algorithms, environments, rewards, observations, steps) and Python scripts (environment settings, wrappers, custom reward, controllers, stable-baselines3). |

## Credits

Derived from [Sinergym](https://github.com/ugr-sail/sinergym) (MIT license); the logo is
based on the Sinergym logo. If you use this project, please cite the Sinergym paper:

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

## License

This project is distributed under [MIT](LICENSE) license.
