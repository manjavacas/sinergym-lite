# scripts/plot_stats.py

Compare the results of several runs: metrics, time series and training curves.

Usage:

```text
uv run python scripts/plot_stats.py                              # all runs in out/results
uv run python scripts/plot_stats.py rbc ppo sac --reference rbc  # selected runs
uv run python scripts/plot_stats.py out/tuning/<study>           # runs in another folder
uv run python scripts/plot_stats.py rbc ppo --start 2023-01-10 --end 2023-01-16
```

Runs are given by name (folders of --results-dir), by folder, or by a folder of runs (all
the runs it contains).

Figures (written to out/plots/):

```text
comparison.png     energy, comfort, reward, COP and electricity savings of each run
                   with respect to the reference run (table: comparison.csv)
timeseries.png     outdoor temperature, HVAC electricity and comfort violation of each
                   run, per day (per hour for short periods), and the distribution of
                   the air temperature of the zones
training.png       evaluations made during the training of the RL runs
```

The time series are those of episode.csv (first evaluation episode); the metrics are those
of summary.json (mean over the evaluation episodes). Each run keeps its colour in all the
figures. Runs are compared only over the same period: a warning is printed when their
periods differ.

scripts/plot_control.py shows one run in detail with the style, the run data (Run) and the
figure helpers of this module.

Source: [scripts/plot_stats.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/plot_stats.py)

**Contents**

- [Constants](#constants)
- [`Run`](#run)
  - [`has_training`](#runhas_training)
  - [`period`](#runperiod)
  - [`training_reward`](#runtraining_reward)
  - [`window`](#runwindow)
  - [`violation`](#runviolation)
  - [`resample`](#runresample)
- [`run_folders`](#run_folders)
- [`fixed_comfort_range`](#fixed_comfort_range)
- [`format_dates`](#format_dates)
- [`legend_above`](#legend_above)
- [`legend_below`](#legend_below)
- [`line_handle`](#line_handle)
- [`find_runs`](#find_runs)
- [`plot_comparison`](#plot_comparison)
- [`plot_timeseries`](#plot_timeseries)
- [`plot_temperature_distribution`](#plot_temperature_distribution)
- [`plot_training`](#plot_training)
- [`main`](#main)

## Constants

| Name | Value | Description |
|---|---|---|
| `SERIES` |  | Categorical colours, assigned to runs (and zones) in this order |
| `SEQUENTIAL` |  | Sequential ramp (valve opening) |
| `METRICS` |  | Metrics of the comparison figure: (key, title, label of the values, number format) |
| `TRAINING_METRICS`, `TRAINING_CURVE` |  | Metrics of the training figure: (column of evaluations.csv or 'training', title, label of the values) |

## Classes

### `Run`

```python
class Run(run_dir: str, color: str = SERIES[0])
```

Results of one run: episode data, metrics and, for RL runs, training logs.

**Attributes**

| Name | Type | Description |
|---|---|---|
| `dir` | `str` | Folder of the run. |
| `name` | `str` | Name of the run (folder name). |
| `color` | `str` | Colour of the run in the figures. |
| `data` | `pd.DataFrame` | `episode.csv`, indexed by the date and time at the end of each simulation step. |
| `summary` | `dict` | `summary.json`. |
| `step_hours` | `float` | Simulation step [h]. |
| `evaluations` | `Optional[pd.DataFrame]` | `evaluations.csv` (runs of `rl.py`), or None if the run has no evaluations made during training. |
| `progress` | `Optional[pd.DataFrame]` | `progress.csv` (runs of `rl.py`). |

Read the files of a run.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `run_dir` | `str` | Folder of the run. |
| `color` | `str` | Colour of the run in the figures. Defaults to the first colour of `SERIES`. |

#### `Run.has_training`

```python
Run.has_training  # property -> bool
```

Whether the run has evaluations made during training (runs of `rl.py`).

**Returns** `bool`: True if `evaluations.csv` has at least one row.

#### `Run.period`

```python
def period() -> tuple
```

Period of the episode data.

**Returns** `tuple`: `start` and `end` of `summary.json` (text dates).

#### `Run.training_reward`

```python
def training_reward() -> Optional[pd.Series]
```

Mean reward of the last 100 training episodes, logged by stable-baselines3.

**Returns** `Optional[pd.Series]`: `rollout/ep_rew_mean` indexed by training episodes, or None if the run has no training logs.

#### `Run.window`

```python
def window(start=None, end=None) -> pd.DataFrame
```

Episode data of the simulation steps whose middle lies between two dates.

A step that ends at midnight belongs to the day before.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `start` | `Optional[str]` | First date. Defaults to None (start of the data). |
| `end` | `Optional[str]` | Last date, included. Defaults to None (end of the data). |

**Returns** `pd.DataFrame`: Rows of `data`, indexed by the end of each step.

#### `Run.violation`

```python
def violation() -> pd.DataFrame
```

Comfort violation of each zone and simulation step.

**Returns** `pd.DataFrame`: Distance to the comfort range of the reward × step length [Kh], one column per zone of `ZONES`.

#### `Run.resample`

```python
def resample(freq: str, start=None, end=None) -> pd.DataFrame
```

Outdoor temperature, HVAC electricity and comfort violation per period.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `freq` | `str` | pandas frequency (`'D'` or `'h'`). |
| `start` | `Optional[str]` | First date of the data. Defaults to None (first row). |
| `end` | `Optional[str]` | Last date of the data. Defaults to None (last row). |

**Returns** `pd.DataFrame`: Columns `outdoor` [C], `electricity` [kWh] and `violation` (sum over the zones) [Kh].

## Functions

### `run_folders`

```python
def run_folders(names: Sequence[str], results_dir: str = RESULTS_DIR) -> List[str]
```

Folders of runs given by name, by folder or by a folder of runs.

A name is looked up in `results_dir`; a folder without `summary.json` is replaced
by the run folders it contains, sorted by name. Folders without `episode.csv` and
`summary.json` are skipped with a warning.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `names` | `Sequence[str]` | Run names, run folders or folders of runs. |
| `results_dir` | `str` | Folder of the runs given by name. Defaults to `RESULTS_DIR`. |

**Returns** `List[str]`: Run folders.

### `fixed_comfort_range`

```python
def fixed_comfort_range(data: pd.DataFrame) -> Optional[tuple]
```

Comfort range of a run, if it is the same for all the zones and steps.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `data` | `pd.DataFrame` | Episode data. |

**Returns** `Optional[tuple]`: `(low, high)` [C], or None if the range changes.

### `format_dates`

```python
def format_dates(ax: plt.Axes) -> None
```

Set concise date labels on the x axis.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `ax` | `plt.Axes` | Axes with dates on the x axis. |

### `legend_above`

```python
def legend_above(
    fig: plt.Figure,
    handles: list,
    labels: List[str],
    y: float = 1.0,
) -> None
```

Add a figure legend above the axes.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `fig` | `plt.Figure` | Figure. |
| `handles` | `list` | Legend handles. |
| `labels` | `List[str]` | Labels of the handles. |
| `y` | `float` | Vertical position of the bottom of the legend, in figure coordinates. Defaults to 1.0 (above the axes). |

### `legend_below`

```python
def legend_below(fig: plt.Figure, handles: list, labels: List[str]) -> None
```

Add a figure legend below the axes.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `fig` | `plt.Figure` | Figure. |
| `handles` | `list` | Legend handles. |
| `labels` | `List[str]` | Labels of the handles. |

### `line_handle`

```python
def line_handle(color: str, **kwargs) -> plt.Line2D
```

Legend handle of a line.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `color` | `str` | Line colour. |
| `**kwargs` |  | Other `Line2D` arguments (`linestyle`, `marker`...). |

**Returns** `plt.Line2D`: Handle.

### `find_runs`

```python
def find_runs(names: List[str], results_dir: str, reference: str) -> List[str]
```

Run folders to compare.

At most `len(SERIES)` runs are returned.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `names` | `List[str]` | Run names (in `results_dir`), run folders or folders of runs (see `run_folders`). Empty: all the runs of `results_dir`, sorted by name with the reference first. |
| `results_dir` | `str` | Folder of the runs given by name. |
| `reference` | `str` | Name of the reference run. |

**Returns** `List[str]`: Run folders.

### `plot_comparison`

```python
def plot_comparison(runs: List[Run], reference: Run, output: str) -> None
```

Write `comparison.png` and `comparison.csv`: main metrics of each run.

The electricity savings are computed with respect to `reference`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `runs` | `List[Run]` | Runs. |
| `reference` | `Run` | Reference run of the savings. |
| `output` | `str` | Folder of the figures. |

### `plot_timeseries`

```python
def plot_timeseries(runs: List[Run], output: str, start=None, end=None) -> None
```

Write `timeseries.png`: outdoor temperature, electricity and comfort violation per day
(per hour for periods of up to 7 days), and the distribution of the zone temperatures.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `runs` | `List[Run]` | Runs; the outdoor temperature is the one of the first run. |
| `output` | `str` | Folder of the figures. |
| `start` | `Optional[str]` | First date. Defaults to None (start of the data). |
| `end` | `Optional[str]` | Last date. Defaults to None (end of the data). |

### `plot_temperature_distribution`

```python
def plot_temperature_distribution(
    ax: plt.Axes,
    runs: List[Run],
    start=None,
    end=None,
    bin_width: float = 0.25,
) -> None
```

Draw the distribution of the air temperature of the zones of each run.

Every zone and simulation step of the period counts once (no mean over the zones), so
the time each zone spends outside its comfort range is visible; the legend gives that
time below and above the range. With the same fixed comfort range in all the runs, the
x axis is the air temperature and the range is shaded; otherwise (random setpoints) it
is the distance to the centre of the range of each zone and step.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `ax` | `plt.Axes` | Axes. |
| `runs` | `List[Run]` | Runs. |
| `start` | `Optional[str]` | First date. Defaults to None (start of the data). |
| `end` | `Optional[str]` | Last date. Defaults to None (end of the data). |
| `bin_width` | `float` | Width of the bins [C]. Defaults to 0.25. |

### `plot_training`

```python
def plot_training(runs: List[Run], reference: Run, output: str) -> None
```

Write `training.png`: metrics of the evaluations made during training.

Only runs with `evaluations.csv` (runs of `rl.py`) are drawn; nothing is written if
there are none. The metric of the reference run is drawn as a horizontal line when it
is not an RL run and covers the same period.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `runs` | `List[Run]` | Runs. |
| `reference` | `Run` | Reference run. |
| `output` | `str` | Folder of the figures. |

### `main`

```python
def main() -> None
```

Read the command-line arguments and write the figures of the selected runs.

**Raises**

| Exception | Condition |
|---|---|
| `SystemExit` | If no run is found. |
