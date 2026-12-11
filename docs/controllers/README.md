# Controllers

This section describes the controllers evaluated on the environments: the rule-based
controller used as baseline and the reinforcement learning agents trained with
stable-baselines3 or sb3-contrib. Both follow the same evaluation protocol (one episode per
seed, with weather noise) and write the same results files, compared with
`scripts/plot_stats.py` and shown in detail with `scripts/plot_control.py`
([Scripts and results](../scripts.md#figures)).

| Page | Content |
|---|---|
| [Rule-based controller](rbc.md) | Control rules of the valves and the supply temperature, parameters, evaluation, custom controllers. |
| [Reinforcement learning](rl.md) | Configuration of `rl.py`, action spaces, compatible algorithms, observations, training and evaluation. |
| [Hyperparameter tuning](tuning.md) | Search of the hyperparameters of an `rl.py` agent with Optuna: search space, pruning, parallel trials. |
| [RL control](rl-control.md) | Training and evaluation of the reference SAC and PPO agents of the continuous environment, compared with the rule-based controller, with their figures. |
