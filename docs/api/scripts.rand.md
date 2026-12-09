# scripts/rand.py

Evaluate a policy with random actions and save the results.

One episode is run per seed: `seed`, `seed + 1`, ... The actions are sampled from the
action space, seeded with `seed`.

Usage:

```text
uv run python scripts/rand.py [--name random] [--env-id ID] [--runperiod D,M,Y,D,M,Y]
    [--episodes 3] [--seed 1000] [--no-weather-noise] [--random-setpoints]
    [--simulation-steps-per-hour N] [--actions-per-hour N]
```

Results: out/results/&lt;name>/episode.csv (first episode), summary.json (mean over the
episodes) and episodes.csv (metrics of each episode).

Source: [scripts/rand.py](https://github.com/manjavacas/sinergym-lite/blob/main/scripts/rand.py)

**Contents**

- [`main`](#main)

## Functions

### `main`

```python
def main() -> None
```

Read the command-line arguments, evaluate random actions and save the results.
