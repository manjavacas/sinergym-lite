"""Run one episode with random actions and save the results.

Usage:
    uv run python scripts/random_policy.py [--name random] [--runperiod D,M,Y,D,M,Y] [--seed 0]

Results: out/results/<name>/episode.csv and summary.json.
"""

import argparse
import os

import sinergym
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
    parser = argparse.ArgumentParser(description='Run one episode with random actions.')
    parser.add_argument('--name', default='random', help='results folder name')
    parser.add_argument('--env-id', default=ENV_ID, choices=sinergym.ids())
    parser.add_argument('--runperiod', help='start and end dates: D,M,Y,D,M,Y')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    runperiod = [int(x) for x in args.runperiod.split(',')] if args.runperiod else None
    env = make_env(args.env_id, args.name, runperiod)
    env.action_space.seed(args.seed)

    data = run_episode(env, lambda obs: env.action_space.sample(), seed=args.seed)
    env.close()

    summary = summarize(data)
    run_dir = os.path.join(RESULTS_DIR, args.name)
    save_run(run_dir, data, summary)
    print_summaries([{'name': args.name, **summary}])
    print(f'Results saved in {run_dir}')


if __name__ == '__main__':
    main()
