<p align="center">
  <img src="images/logo.png#gh-light-mode-only" alt="sinergym-lite" width="300">
  <img src="images/logo-dark.png#gh-dark-mode-only" alt="sinergym-lite" width="300">
</p>

# sinergym-lite

sinergym-lite is a lightweight version of [Sinergym](https://github.com/ugr-sail/sinergym). This framework allows the definition and execution of EnergyPlus building simulations as [Gymnasium](https://gymnasium.farama.org/) environments. The HVAC control test environment provided in sinergym-lite is a two-storey house in
Stockholm with floor heating fed by an air-to-water heat pump through a buffer tank; the
agent controls the valves of 5 floor heating circuits and the supply water temperature.

```bash
git clone https://github.com/manjavacas/sinergym-lite.git && cd sinergym-lite
./setup.sh                               # EnergyPlus, Python 3.12 and the dependencies
uv run python scripts/rbc.py             # rule-based controller, one heating season
uv run python scripts/rl.py              # train and evaluate an agent
```

- **[Environments](environment/README.md)**
  - [Gymnasium envs](environment/environments.md): environment ids, steps, weather
    variability and seeds, action spaces, observation variables, reward functions, wrappers,
    Python API.
  - [EnergyPlus model](environment/energyplus-model.md): time step, heat pump, water loops,
    buffer tank and circuits, envelope and internal loads, EnergyPlus warnings.
- **[Controllers](controllers/README.md)**
  - [Rule-based controller](controllers/rbc.md): control rules of the valves and the supply
    temperature, parameters, evaluation, custom controllers.
  - [Reinforcement learning](controllers/rl.md): configuration of `rl.py`, action spaces,
    compatible algorithms, observations, training and evaluation.
  - [Hyperparameter tuning](controllers/tuning.md): search of the hyperparameters of an
    agent with Optuna, pruning and parallel trials.
  - [RL control](controllers/rl-control.md): training and evaluation of the reference SAC
    and PPO agents, compared with the rule-based controller, and their figures.
- **[Scripts and results](scripts.md)**: scripts and their options, output files, figures,
  reference results and tests.
- **[Examples](examples/README.md)**: configurations of `rl.py` and Python scripts
  (algorithms, environment settings, rewards, wrappers, controllers).
- **[API](api/README.md)**: reference of the modules of the package and of the scripts
  (classes, functions, arguments, return values and exceptions).
