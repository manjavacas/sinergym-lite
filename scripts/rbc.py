"""Evaluate the rule-based controller and save the results.

The controller (``sinergym_lite.utils.controllers.RadiantRBC``) opens each valve 0.25 C below
the setpoint of its zone and closes it 0.25 C above (20 C, or the random setpoints with
``--random-setpoints``), and sets the supply water temperature with a heating curve on the
outdoor temperature. One episode is run per seed: ``seed``, ``seed + 1``, ...

Usage:
    uv run python scripts/rbc.py [--name rbc] [--env-id ID] [--runperiod D,M,Y,D,M,Y]
        [--episodes 3] [--seed 1000] [--no-weather-noise] [--random-setpoints]
        [--simulation-steps-per-hour N] [--actions-per-hour N]

Results: out/results/<name>/episode.csv (first episode), summary.json (mean over the
episodes) and episodes.csv (metrics of each episode).
"""

import argparse
import os

import sinergym_lite
from sinergym_lite.utils.controllers import RadiantRBC
from sinergym_lite.utils.evaluation import (
    ENV_ID,
    EVAL_EPISODES,
    EVAL_SEED,
    RESULTS_DIR,
    describe_runperiod,
    describe_seeds,
    evaluate_policy,
    make_env,
    print_header,
    print_results,
    save_run,
)


def main() -> None:
    """Read the command-line arguments, evaluate the rule-based controller and save the results."""
    parser = argparse.ArgumentParser(description='Evaluate the rule-based controller.')
    parser.add_argument('--name', default='rbc', help='results folder name')
    parser.add_argument('--env-id', default=ENV_ID, choices=sinergym_lite.ids())
    parser.add_argument('--runperiod', help='start and end dates: D,M,Y,D,M,Y')
    parser.add_argument('--episodes', type=int, default=EVAL_EPISODES)
    parser.add_argument('--seed', type=int, default=EVAL_SEED, help='seed of the first episode')
    parser.add_argument('--no-weather-noise', action='store_true')
    parser.add_argument('--random-setpoints', action='store_true')
    parser.add_argument('--simulation-steps-per-hour', type=int,
                        help='simulation steps per hour (default: registered value)')
    parser.add_argument('--actions-per-hour', type=int,
                        help='control steps per hour; must divide the simulation steps per hour')
    args = parser.parse_args()

    runperiod = [int(x) for x in args.runperiod.split(',')] if args.runperiod else None
    seeds = [args.seed + i for i in range(args.episodes)]
    run_dir = os.path.join(RESULTS_DIR, args.name)
    print_header(f'Rule-based controller · {args.name}', {
        'environment': args.env_id,
        'run period': describe_runperiod(runperiod),
        'episodes': describe_seeds(seeds),
        'weather noise': 'off' if args.no_weather_noise else 'on',
        'random setpoints': 'on' if args.random_setpoints else 'off',
        'results': run_dir,
    })

    env = make_env(args.env_id, args.name, runperiod, weather_noise=not args.no_weather_noise,
                   simulation_steps_per_hour=args.simulation_steps_per_hour,
                   actions_per_hour=args.actions_per_hour, random_setpoints=args.random_setpoints)

    datas, summary, table = evaluate_policy(env, RadiantRBC(env), seeds)
    env.close()

    save_run(run_dir, datas[0], summary, table)
    print_results([{'name': args.name, **summary}], run_dir)


if __name__ == '__main__':
    main()
