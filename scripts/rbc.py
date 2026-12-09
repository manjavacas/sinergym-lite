"""Run one episode with the rule-based controller and save the results.

The controller (``sinergym.utils.controllers.RadiantRBC``) opens each valve below
19.75 C and closes it above 20.25 C, and sets the supply water temperature with a
heating curve on the outdoor temperature.

Usage:
    uv run python scripts/rbc.py [--name rbc] [--runperiod D,M,Y,D,M,Y]

Results: out/results/<name>/episode.csv and summary.json.
"""

import argparse
import os

import sinergym
from sinergym.utils.controllers import RadiantRBC
from sinergym.utils.evaluation import (
    ENV_ID,
    RESULTS_DIR,
    make_env,
    print_summaries,
    run_episode,
    save_run,
    summarize,
)


def main() -> None:
    parser = argparse.ArgumentParser(description='Run one episode with the rule-based controller.')
    parser.add_argument('--name', default='rbc', help='results folder name')
    parser.add_argument('--env-id', default=ENV_ID, choices=sinergym.ids())
    parser.add_argument('--runperiod', help='start and end dates: D,M,Y,D,M,Y')
    args = parser.parse_args()

    runperiod = [int(x) for x in args.runperiod.split(',')] if args.runperiod else None
    env = make_env(args.env_id, args.name, runperiod)
    controller = RadiantRBC(env)

    data = run_episode(env, controller.act)
    env.close()

    summary = summarize(data)
    run_dir = os.path.join(RESULTS_DIR, args.name)
    save_run(run_dir, data, summary)
    print_summaries([{'name': args.name, **summary}])
    print(f'Results saved in {run_dir}')


if __name__ == '__main__':
    main()
