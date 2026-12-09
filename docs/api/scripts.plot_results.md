# scripts/plot_results.py

Plot and compare the results saved in out/results.

Usage:

```text
uv run python scripts/plot_results.py                    # all runs
uv run python scripts/plot_results.py rbc ppo random     # selected runs
uv run python scripts/plot_results.py rbc ppo --detail ppo --start 2023-01-10 --end 2023-01-17
```

Figures (written to out/plots/):

```text
comparison.png     energy, comfort, reward, COP and electricity savings of each run
                   with respect to the reference run (table: comparison.csv)
timeseries.png     outdoor temperature, HVAC electricity, mean zone temperature and
                   comfort violation of each run, per day (per hour for short periods)
training.png       evaluations made during the training of the RL runs
detail_<run>.png   zone and water temperatures, electric power and valve states of each
                   run, per simulation step (daily means for periods over 14 days)
```

The time series are those of episode.csv (first evaluation episode); the metrics are those
of summary.json (mean over the evaluation episodes).

Each run keeps its colour in all the figures. Runs are compared only over the same
period: a warning is printed when their periods differ.

Source: [scripts/plot_results.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/plot_results.py)

**Contents**

- [Constants](#constants)
- [`Run`](#run)
  - [`period`](#runperiod)
  - [`resample`](#runresample)
- [`find_runs`](#find_runs)
- [`fixed_comfort_range`](#fixed_comfort_range)
- [`format_dates`](#format_dates)
- [`legend_above`](#legend_above)
- [`plot_comparison`](#plot_comparison)
- [`plot_timeseries`](#plot_timeseries)
- [`plot_training`](#plot_training)
- [`plot_detail`](#plot_detail)
- [`main`](#main)

## Constants

| Name | Value | Description |
|---|---|---|
| `SERIES` |  | Categorical colours, assigned to runs (and zones) in this order |
| `SEQUENTIAL` |  | Sequential ramp (valve opening) |
| `METRICS` |  | Metrics of the comparison figure: (key, title, number format) |
| `TRAINING_METRICS` |  | Metrics of the evaluations during training: (column, title) |

## Classes

### `Run`

```python
class Run(run_dir: str, color: str)
```

Results of one run: episode data, metrics and, for RL runs, training logs.

Read the files of a run.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `run_dir` | `str` | Folder of the run. |
| `color` | `str` | Colour of the run in all the figures. |

#### `Run.period`

```python
def period() -> tuple
```

Period of the episode data.

**Returns** `tuple`: `start` and `end` of `summary.json` (text dates).

#### `Run.resample`

```python
def resample(freq: str, start=None, end=None) -> pd.DataFrame
```

Outdoor temperature, HVAC electricity, zone temperature and violation per period.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `freq` | `str` | pandas frequency (`'D'` or `'h'`). |
| `start` | `Optional[str]` | First date of the data. Defaults to None (first row). |
| `end` | `Optional[str]` | Last date of the data. Defaults to None (last row). |

**Returns** `pd.DataFrame`: Columns `outdoor`, `electricity` [kWh], `zone_T` [C] and `violation` [Kh].

## Functions

### `find_runs`

```python
def find_runs(names: List[str], results_dir: str, reference: Optional[str]) -> List[str]
```

Run folders to plot.

Folders without `episode.csv` and `summary.json` are skipped with a warning, and at
most `len(SERIES)` runs are returned.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `names` | `List[str]` | Run names (in `results_dir`) or folders. Empty: all the runs of `results_dir`, sorted by name with the reference first. |
| `results_dir` | `str` | Folder of the runs. |
| `reference` | `Optional[str]` | Reference run. |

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
def legend_above(fig: plt.Figure, runs: List[Run], y: float = 1.0) -> None
```

Add a figure legend with one entry per run.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `fig` | `plt.Figure` | Figure. |
| `runs` | `List[Run]` | Runs, in legend order. |
| `y` | `float` | Vertical position of the bottom of the legend, in figure coordinates. Defaults to 1.0 (above the axes). |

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

Write `timeseries.png`: outdoor temperature, electricity, zone temperature and
comfort violation per day (per hour for periods of up to 7 days).

**Arguments**

| Name | Type | Description |
|---|---|---|
| `runs` | `List[Run]` | Runs; the outdoor temperature is the one of the first run. |
| `output` | `str` | Folder of the figures. |
| `start` | `Optional[str]` | First date. Defaults to None (start of the data). |
| `end` | `Optional[str]` | Last date. Defaults to None (end of the data). |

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

### `plot_detail`

```python
def plot_detail(run: Run, output: str, start=None, end=None) -> None
```

Write `detail_<run>.png`: temperatures, electric power and valve states of a run.

Values per simulation step, or daily means for periods over 14 days.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `run` | `Run` | Run. |
| `output` | `str` | Folder of the figures. |
| `start` | `Optional[str]` | First date. Defaults to None (start of the data). |
| `end` | `Optional[str]` | Last date. Defaults to None (end of the data). |

### `main`

```python
def main() -> None
```

Read the command-line arguments and write the figures of the selected runs.

**Raises**

| Exception | Condition |
|---|---|
| `SystemExit` | If no run is found. |
