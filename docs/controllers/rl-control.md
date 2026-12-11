# RL control

This page follows the training and the evaluation of the reference reinforcement learning
controllers of the continuous environment: a SAC agent
([sac_tuned.yaml](../examples/sac_tuned.yaml)), the best one, and a PPO agent
([ppo_tuned.yaml](../examples/ppo_tuned.yaml)). Both are compared with the
[rule-based controller](rbc.md) over the heating season, with the figures of
`scripts/plot_stats.py` (comparison of runs) and `scripts/plot_control.py` (one run in
detail).

**Contents**

- [Agents](#agents)
- [Training](#training)
- [Evaluation](#evaluation)
- [Control over the heating season](#control-over-the-heating-season)
- [Evaluation on other seeds](#evaluation-on-other-seeds)

## Agents

Both agents control `Eplus-hp_hf_heating_residential-stockholm-continuous-v1` through the
`box` interface (the 5 valves and the supply water temperature, rescaled to [-1, 1]), with
the default reward (`LinearReward`) and weather noise in training and evaluation
([Reinforcement learning](rl.md)).

| | SAC ([sac_tuned.yaml](../examples/sac_tuned.yaml)) | PPO ([ppo_tuned.yaml](../examples/ppo_tuned.yaml)) |
|---|---|---|
| Hyperparameters | learning rate 5.7e-4, batch 128, γ 0.99, τ 0.005, `ent_coef: auto_0.1`, network [128, 128], replay buffer 500 000, one gradient step per step | learning rate 2.1e-4, `n_steps` 1 024 per environment, batch 64, 5 epochs, γ 0.995, `ent_coef` 3.7e-4, gSDE (`sde_sample_freq: 16`), network [64, 64], `log_std_init: -0.5` |
| Observation | 22 variables of `scripts/config_rl.yaml` and the floor surface temperature of the 5 zones | 22 variables of `scripts/config_rl.yaml` |
| Training | 30 heating seasons, 1 environment, about 46 minutes | 120 heating seasons, 4 parallel environments, about 25 minutes |
| Evaluation during training | every 5 seasons, seeds 1000-1002 | every 12 seasons, seeds 1000-1002 |
| Hyperparameter study | [tuning/sac_season.yaml](../examples/tuning/sac_season.yaml): 18 trials of 6 seasons, 2 workers, about 1.5 hours | [tuning/ppo_season.yaml](../examples/tuning/ppo_season.yaml): 16 trials of 32 seasons, about 1.7 hours |

Times are those of an 8-core laptop.

- **Hyperparameters.** The studies ([Hyperparameter tuning](tuning.md)) train each trial
  over full heating seasons, with TPE (multivariate) after 6 random trials and
  `MedianPruner`. The value of a trial is the reward of one evaluation episode with seed 500,
  so the hyperparameters are not chosen on the evaluation seeds. SAC does not learn with
  γ = 0.998 in 6 seasons. The best PPO trials use gSDE, and shorter PPO trials (16 seasons)
  do not rank the hyperparameters reliably.
- **Floor temperatures.** The floor heating slabs store heat for hours, so the air
  temperature alone does not show the heat still to be released. With the floor surface
  temperatures, SAC reaches -4 773 and -5 052 on the [held-out seeds](#evaluation-on-other-seeds)
  with training seeds 1 and 2, against -5 178 and -5 164 without them. PPO with them learns
  faster but degrades after about 50 seasons.

## Training

```bash
uv run python scripts/rbc.py --name rbc-continuous \
    --env-id Eplus-hp_hf_heating_residential-stockholm-continuous-v1   # reference, seeds 1000-1002
uv run python scripts/rl.py --config docs/examples/sac_tuned.yaml       # out/results/sac-tuned
uv run python scripts/rl.py --config docs/examples/ppo_tuned.yaml       # out/results/ppo-tuned
uv run python scripts/plot_control.py sac-tuned --reference rbc-continuous
```

`plot_control.py` draws the evaluations made during the training of a run
(`out/plots/sac-tuned/training.png`), with the rule-based controller over the same seeds as
a horizontal line:

![Evaluations made during the training of SAC](../images/rl-control/sac-training.png)

The evaluation reward of SAC improves from -6 997 after 5 seasons to -4 784 after 30, above
the rule-based controller (-4 823). The last evaluation is the best one, saved as
`best_model.zip`. The electricity is below the one of the rule-based controller from the
first evaluation; the comfort violation decreases at every evaluation but stays above it. The
training reward is lower and lags behind: the policy is stochastic during training, and the
curve is the mean of the last 100 training episodes (here, all of them).

`plot_stats.py` compares the training of several runs (`out/plots/training.png`):

```bash
uv run python scripts/plot_stats.py rbc-continuous sac-tuned ppo-tuned --reference rbc-continuous
```

![Evaluations made during the training of SAC and PPO](../images/rl-control/training.png)

PPO starts much lower (-36 588 after 12 seasons, with a comfort violation over
30 000 Kh) and reaches a plateau at about -5 150 after 84 seasons; its best evaluation
(-5 136) is the one of season 96.

## Evaluation

At the end of the training, `rl.py` evaluates `best_model.zip` on seeds 1000-1002 and writes
`summary.json`; `rbc-continuous` uses the same seeds, so all the runs see the same weather.
The same `plot_stats.py` command writes `comparison.png` and `timeseries.png`:

| Controller | HVAC electricity | Savings | Seasonal COP | Supply temp. (heat pump on) | Compressor starts (estimated) | Mean zone temp. | Time in comfort range | Time below | Comfort violation | Reward |
|---|---|---|---|---|---|---|---|---|---|---|
| Rule-based (`rbc-continuous`) | 4 474 kWh | | 4.01 | 30.4 °C | 763 | 20.1 °C | 97.4 % | 0.0 % | 349 Kh | -4 823 ± 51 |
| SAC (`sac-tuned`) | 4 120 kWh | 7.9 % | 4.28 | 26.6 °C | 1 074 | 19.8 °C | 91.0 % | 6.7 % | 663 Kh | **-4 784** ± 66 |
| PPO (`ppo-tuned`) | 4 336 kWh | 3.1 % | 4.13 | 26.0 °C | 1 163 | 19.6 °C | 88.5 % | 8.9 % | 800 Kh | -5 136 ± 60 |

![Comparison of the rule-based controller, SAC and PPO](../images/rl-control/comparison.png)

The agents save electricity in two ways: a lower supply water temperature (26-27 °C instead
of 30 °C), which raises the COP of the heat pump, and zones closer to the lower bound of the
comfort range. The cost is time below 19 °C (6.7 % and 8.9 % of the time, mean over the
zones), which the rule-based controller avoids. SAC balances both terms of the reward slightly better than the rule-based
controller; PPO does not. Both start the compressor more often.

![Daily time series and air temperature distribution of the rule-based controller, SAC and PPO](../images/rl-control/timeseries.png)

`timeseries.png` shows the first evaluation episode (seed 1000). The daily electricity of
the agents is below the one of the rule-based controller over most of the season. Their
comfort violation is spread over the season, while the one of the rule-based controller is
zero from November to February and comes mostly from April (256 of 305 Kh): the last days
of April are warm (daily mean of 12-16 °C) and, without cooling, the zones overheat with
every controller. The bottom panel counts every zone and step: the rule-based controller
keeps the air temperature between 19 and 21 °C most of the time (0.0 % of the time below the
range, 2.5 % above), and the agents shift it towards the lower bound, below it 6.6 % (SAC)
and 8.6 % (PPO) of the time.

## Control over the heating season

```bash
uv run python scripts/plot_control.py sac-tuned --reference rbc-continuous
uv run python scripts/plot_control.py sac-tuned --reference rbc-continuous --start 2023-01-25 --end 2023-01-31
```

`plot_control.py` draws the first evaluation episode (seed 1000) per day
(`out/plots/sac-tuned/episode.png`); `--start` and `--end` select a shorter period, drawn per
hour when it spans up to 7 days. In each zone panel, the line is the mean air temperature of
SAC on each day and the blue band spans from its minimum to its maximum (the coldest and the
warmest half-hour of the day): a band that goes below the grey comfort range means that the
zone was below 19 °C for part of that day, even if the mean was inside the range. The title
gives the comfort violation and the time below the comfort range of the zone, with the
values of the rule-based controller on the second line; the supply setpoint and the
electricity of the rule-based controller are drawn in grey:

![SAC over the heating season](../images/rl-control/sac-episode.png)

SAC heats with colder water for longer. Its supply temperature is 25 °C in October and April
and 27-28 °C from December to February (monthly means), against 29-32 °C for the rule-based
controller; the buffer tank follows it. The valves of the kitchen and the bedrooms are open
70-88 % of the time and the one of the living room 53 %, against 31-37 % for the rule-based
controller. The electricity is lower in every month: 4 143 kWh over the episode, against
4 494 kWh.

The time below the comfort range falls mostly on two zones: the lowest temperature of the
living room drops below 19 °C on 126 of the 212 days (16.1 % of the time below the range)
and the one of bed1 on 83 days (10.8 %); the other zones are below the range less than 3 %
of the time. With the rule-based controller, only the living room drops below 19 °C, on 5
days. In the kitchen, SAC has less violation than the rule-based controller (73.5 against
112.8 Kh), which overheats it at the end of April: the week from 24 to 30 April accounts for
131 of the 581 Kh of SAC and 173 of the 305 Kh of the rule-based controller.

## Evaluation on other seeds

The best agent of a run is selected with the evaluations on seeds 1000-1002, so its results
on those seeds are optimistic. To evaluate it on other seeds, copy the run and change the
`evaluation` section of its `config.yaml` (`seed: 2000`, `episodes: 5`); `--evaluate`
rewrites the results of the copy:

```bash
cp -r out/results/sac-tuned out/results/sac-tuned-test        # same for ppo-tuned
uv run python scripts/rl.py --evaluate out/results/sac-tuned-test
uv run python scripts/rbc.py --name rbc-continuous-test --seed 2000 --episodes 5 \
    --env-id Eplus-hp_hf_heating_residential-stockholm-continuous-v1
uv run python scripts/plot_stats.py rbc-continuous-test sac-tuned-test ppo-tuned-test \
    --reference rbc-continuous-test
```

Seeds 2000-2004:

| Controller | HVAC electricity | Savings | Time in comfort range | Time below | Comfort violation | Reward | Reward minus rule-based, per seed |
|---|---|---|---|---|---|---|---|
| Rule-based (`rbc-continuous-test`) | 4 469 kWh | | 97.5 % | 0.0 % | 334 Kh | -4 803 ± 44 | |
| SAC (`sac-tuned-test`) | 4 115 kWh | 7.9 % | 91.0 % | 6.7 % | 658 Kh | **-4 773** ± 43 | +6 to +55 (better on 5 of 5) |
| PPO (`ppo-tuned-test`) | 4 335 kWh | 3.0 % | 88.4 % | 9.0 % | 832 Kh | -5 167 ± 65 | -440 to -318 |

SAC keeps its results on the held-out seeds and is better than the rule-based controller on
each of them. The result of one training run depends on its seed: the same configurations
trained with seed 2 reach -5 052 (SAC) and -5 242 (PPO) on these seeds.
