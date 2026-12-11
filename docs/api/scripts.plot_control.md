# scripts/plot_control.py

Show one run in detail: training curves and the control of the building over the episode.

Usage:

```text
uv run python scripts/plot_control.py ppo                          # whole episode
uv run python scripts/plot_control.py ppo --start 2023-01-15 --end 2023-01-21
uv run python scripts/plot_control.py ppo --reference rbc-continuous
uv run python scripts/plot_control.py out/tuning/<study>/trial-3 --no-reference
```

The run is given by name (folder of --results-dir) or by folder. The reference run (default:
rbc, if it exists) is drawn in grey when it covers the same period.

Figures (written to out/plots/&lt;run>/):

```text
training.png    evaluations made during training (runs of rl.py): reward per heating
                season (mean and standard deviation over the evaluation episodes, with
                the evaluation of the saved best_model and the mean training reward),
                HVAC electricity and comfort violation
episode.png     first evaluation episode (episode.csv), per day (per hour for periods
                of up to 7 days): air temperature of each zone (mean, and band from
                the minimum to the maximum; grid, with the comfort violation and the
                time below the comfort range of the run and the reference run in the
                titles), outdoor temperature, water temperatures (supply setpoint and
                buffer tank), HVAC electricity and fraction of the time each valve is
                open
```

episode.png covers the whole episode (the heating season) unless --start or --end is given.
scripts/plot_stats.py compares runs.

Source: [scripts/plot_control.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/plot_control.py)

**Contents**

- [Constants](#constants)
- [`aggregate`](#aggregate)
- [`find_reference`](#find_reference)
- [`plot_training`](#plot_training)
- [`plot_episode`](#plot_episode)
- [`main`](#main)

## Constants

| Name | Value | Description |
|---|---|---|
| `TRAINING_PANELS` |  | Panels of the training figure: (column of evaluations.csv or 'training', title, label of the values) |
| `GRID_COLUMNS`, `REFERENCE_COLOR` | `3`, `NEUTRAL` | Grid of the zone temperatures: zones in reading order, then the outdoor temperature |

## Functions

### `aggregate`

```python
def aggregate(run: Run, freq: str, start=None, end=None) -> Dict[str, pd.DataFrame]
```

Statistics of the episode data of a run per period.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `run` | `Run` | Run. |
| `freq` | `str` | pandas frequency (`'D'` or `'h'`). |
| `start` | `Optional[str]` | First date. Defaults to None (start of the data). |
| `end` | `Optional[str]` | Last date. Defaults to None (end of the data). |

**Returns** `Dict[str, pd.DataFrame]`: `mean`, `min`, `max` and `sum` of each column per period, indexed by the start of the period. The columns are those of `episode.csv` plus `electricity` [kWh], `<zone>_violation` [Kh], `<zone>_below` (1 for the steps below the comfort range), `<zone>_low` and `<zone>_high` (comfort range) [C].

### `find_reference`

```python
def find_reference(name: Optional[str], results_dir: str, run: Run) -> Optional[Run]
```

Reference run drawn with a run.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `name` | `Optional[str]` | Name or folder of the reference run; None for `rbc`, used only if it exists. |
| `results_dir` | `str` | Folder of the runs given by name. |
| `run` | `Run` | Run shown in detail. |

**Returns** `Optional[Run]`: Reference run, or None if it does not exist, is the same run or covers another period (with a warning when it was given explicitly).

### `plot_training`

```python
def plot_training(run: Run, reference: Optional[Run], output: str) -> bool
```

Write `training.png`: evaluations made during the training of an RL run.

The evaluation with the highest mean reward (the agent saved as `best_model`) is
circled, and the metric of the reference run is drawn as a horizontal line. Another
panel shows the mean reward of the last 100 training episodes (stochastic policy, other
weather), when stable-baselines3 logged it.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `run` | `Run` | Run of `rl.py`. |
| `reference` | `Optional[Run]` | Reference run, or None. |
| `output` | `str` | Folder of the figures. |

**Returns** `bool`: Whether the figure was written (False for runs without training logs).

### `plot_episode`

```python
def plot_episode(
    run: Run,
    reference: Optional[Run],
    output: str,
    start=None,
    end=None,
) -> str
```

Write `episode.png`: control of the building by a run over its whole episode.

The data is grouped per day (per hour for periods of up to 7 days). The panel of each
zone draws the mean air temperature of each day and a band from its minimum to its
maximum, so that the time spent outside the comfort range stays visible; the comfort
violation and the time below the range of the reference run are given in the title.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `run` | `Run` | Run. |
| `reference` | `Optional[Run]` | Reference run, drawn in grey in the supply setpoint and electricity panels and given in the titles of the zones, or None. |
| `output` | `str` | Folder of the figures. |
| `start` | `Optional[str]` | First date. Defaults to None (start of the episode). |
| `end` | `Optional[str]` | Last date. Defaults to None (end of the episode). |

**Returns** `str`: Path of the figure.

**Raises**

| Exception | Condition |
|---|---|
| `ValueError` | If the run has no data between `start` and `end`. |

### `main`

```python
def main() -> None
```

Read the command-line arguments and write the figures of a run.

**Raises**

| Exception | Condition |
|---|---|
| `SystemExit` | If the run is not found or has no data in the selected period. |
