# scripts/rbc.py

Evaluate the rule-based controller and save the results.

The controller (`sinergym_lite.utils.controllers.RadiantRBC`) opens each valve 0.25 C below
the setpoint of its zone and closes it 0.25 C above (20 C, or the random setpoints with
`--random-setpoints`), and sets the supply water temperature with a heating curve on the
outdoor temperature. One episode is run per seed: `seed`, `seed + 1`, ...

Usage:

```text
uv run python scripts/rbc.py [--name rbc] [--env-id ID] [--runperiod D,M,Y,D,M,Y]
    [--episodes 3] [--seed 1000] [--no-weather-noise] [--random-setpoints]
    [--simulation-steps-per-hour N] [--actions-per-hour N]
```

Results: out/results/&lt;name>/episode.csv (first episode), summary.json (mean over the
episodes) and episodes.csv (metrics of each episode).

Source: [scripts/rbc.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rbc.py)

**Contents**

- [`main`](#main)

## Functions

### `main`

```python
def main() -> None
```

Read the command-line arguments, evaluate the rule-based controller and save the results.
