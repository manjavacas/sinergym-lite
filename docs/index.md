<p align="center">
  <img src="images/logo.png" alt="sinergym-lite" width="300">
</p>

# sinergym-lite

EnergyPlus building simulations as [Gymnasium](https://gymnasium.farama.org/) environments
for HVAC control with reinforcement learning. The test environment is a two-storey house in
Stockholm with floor heating fed by an air-to-water heat pump; the agent controls the valves
of 5 floor heating circuits and the supply water temperature.

```bash
git clone https://github.com/manjavacas/sinergym-lite.git && cd sinergym-lite
./setup.sh                               # EnergyPlus, Python 3.12 and the dependencies
uv run python scripts/rbc.py             # rule-based controller, one heating season
uv run python scripts/rl.py              # train and evaluate an agent
```

| Document | Content |
|---|---|
| [Environment](environment.md) | Environment ids, steps, weather noise and seeds, action spaces, observation variables, reward functions, wrappers, Python API. |
| [Reinforcement learning](rl.md) | Configuration of `rl.py`, action spaces, compatible algorithms, observations, training and evaluation. |
| [Scripts and results](scripts.md) | Scripts and their options, output files, figures, reference results and tests. |
| [Building model](model.md) | Heat pump, water loop, envelope and simulation notes. |
| [Examples](examples/README.md) | Configurations of `rl.py` and Python scripts: algorithms, environment settings, rewards, wrappers, controllers. |
