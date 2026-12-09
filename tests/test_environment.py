"""Tests of the hp_hf_heating_residential environments (short EnergyPlus simulations).

Run with: uv run pytest
"""

import signal

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
from pyenergyplus import runtime as eplus_runtime

import sinergym
from sinergym.utils import evaluation
from sinergym.utils.constants import DEFAULT_HP_HF_HEATING_RESIDENTIAL_DISCRETE_FUNCTION
from sinergym.utils.controllers import RadiantRBC

ENV_ID = 'Eplus-hp_hf_heating_residential-stockholm-discrete-v1'
ZONES = ['living', 'kitchen', 'bed1', 'bed2', 'bed3']
# Same control step as the registered environment (2 steps per hour = 30 minutes)
STEPS_PER_HOUR = gym.spec(ENV_ID).kwargs['building_config']['timesteps_per_hour']
STEPS_PER_DAY = 24 * STEPS_PER_HOUR
# Three days in January: (start_day, start_month, start_year, end_day, end_month, end_year)
SHORT_RUNPERIOD = {'runperiod': [10, 1, 2023, 12, 1, 2023], 'timesteps_per_hour': STEPS_PER_HOUR}


def make_env(**kwargs):
    return gym.make(ENV_ID, building_config=SHORT_RUNPERIOD, **kwargs)


def run(env, policy):
    obs_vars = env.get_wrapper_attr('observation_variables')
    obs, _ = env.reset(seed=0)
    observations, actions, rewards, infos = [], [], [], []
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
        observations.append(dict(zip(obs_vars, obs)))
        actions.append(np.asarray(action))
        rewards.append(reward)
        infos.append(info)
    env.close()
    return observations, np.array(actions), rewards, infos


def test_only_stockholm_environments():
    ids = [i for i in sinergym.ids() if i.startswith('Eplus-hp_hf_heating_residential')]
    assert sorted(ids) == sorted(
        [
            'Eplus-hp_hf_heating_residential-stockholm-discrete-v1',
            'Eplus-hp_hf_heating_residential-stockholm-discrete-stochastic-v1',
        ]
    )


def test_discrete_mapping():
    action = np.array([1, 0, 1, 0, 1, 10])
    mapped = DEFAULT_HP_HF_HEATING_RESIDENTIAL_DISCRETE_FUNCTION(action)
    np.testing.assert_array_equal(mapped, [1, 0, 1, 0, 1, 35])
    assert mapped.dtype == np.float32
    np.testing.assert_array_equal(action, [1, 0, 1, 0, 1, 10])  # input not modified
    # also works with lists
    np.testing.assert_array_equal(DEFAULT_HP_HF_HEATING_RESIDENTIAL_DISCRETE_FUNCTION([0] * 6), [0] * 5 + [25])


def test_spaces_and_names():
    env = make_env()
    assert env.get_wrapper_attr('step_size') == 1800  # 30-minute control step
    assert env.get_wrapper_attr('action_variables') == [
        'living_valve', 'kitchen_valve', 'bed1_valve', 'bed2_valve', 'bed3_valve',
        'supply_water_setpoint',
    ]
    assert env.action_space == gym.spaces.MultiDiscrete([2, 2, 2, 2, 2, 21])
    obs_vars = env.get_wrapper_attr('observation_variables')
    for zone in ZONES:
        for var in ['air_temperature', 'operative_temperature', 'floor_temperature',
                    'slab_temperature', 'circuit_flow_rate', 'circuit_heating_rate']:
            assert f'{zone}_{var}' in obs_vars
    assert 'hvac_electricity_demand_rate' in obs_vars
    env.close()


def test_valves_and_supply_temperature():
    """Closed valves give zero flow, open valves get flow and the heat pump keeps
    the supply temperature setpoint; the energy term is the HVAC electric power."""
    env = make_env()
    # living, bed1 and bed3 open; kitchen and bed2 closed; supply 32 C
    observations, actions, rewards, infos = run(env, lambda obs: np.array([1, 0, 1, 0, 1, 7]))
    obs = {k: np.array([o[k] for o in observations]) for k in observations[0]}
    steps = slice(STEPS_PER_HOUR, None)  # skip the first hour (transient from the warmup state)
    for i, zone in enumerate(ZONES):
        flow = obs[f'{zone}_circuit_flow_rate'][steps]
        if actions[0, i] == 0:
            assert np.all(flow == 0), zone
        else:
            assert np.mean(flow > 0) > 0.95, zone
    hp_on = obs['heat_pump_part_load_ratio'][steps] > 0
    assert hp_on.mean() > 0.5
    np.testing.assert_allclose(obs['heat_pump_supply_temperature'][steps][hp_on], 32.0, atol=0.5)
    # Electric power = heat pump + circulation pump
    np.testing.assert_allclose(
        obs['hvac_electricity_demand_rate'],
        obs['heat_pump_electricity_rate'] + obs['circulation_pump_electricity_rate'],
        rtol=1e-3, atol=1e-3,
    )
    np.testing.assert_allclose(
        [info['total_power_demand'] for info in infos], obs['hvac_electricity_demand_rate']
    )
    cop = obs['heat_pump_heating_rate'][steps][hp_on] / obs['heat_pump_electricity_rate'][steps][hp_on]
    assert 1.5 < np.median(cop) < 6
    assert all(np.isfinite(rewards))


def test_all_valves_closed():
    """With every agent valve closed only the bathroom circuits heat."""
    env = make_env()
    observations, _, _, _ = run(env, lambda obs: np.array([0, 0, 0, 0, 0, 10]))
    for zone in ZONES:
        assert max(o[f'{zone}_circuit_flow_rate'] for o in observations[STEPS_PER_HOUR:]) == 0
    # bathrooms keep their local thermostat (20 C)
    bath = np.array([o['bath_air_temperature'] for o in observations])
    assert bath[-STEPS_PER_DAY:].mean() > 18.5  # last day


def test_rule_based_controller():
    env = make_env()
    rbc = RadiantRBC(env)
    observations, actions, _, _ = run(env, rbc.act)
    assert all(env.action_space.contains(a) for a in actions)
    temps = np.array([[o[f'{z}_air_temperature'] for z in ZONES] for o in observations])
    assert 18.5 < temps[-STEPS_PER_DAY:].mean() < 21.5  # last day


def test_evaluation_run_summary_and_files(tmp_path):
    env = make_env(env_name='rbc')
    data = evaluation.run_episode(env, RadiantRBC(env).act)
    steps_per_episode = env.get_wrapper_attr('timestep_per_episode')
    env.close()

    # One row per transition (the first observation comes from reset), every 30 minutes
    assert len(data) == steps_per_episode - 1
    assert (data.index.to_series().diff().dropna() == pd.Timedelta(minutes=30)).all()
    assert data.index[-1] == pd.Timestamp('2023-01-13 00:00')
    # Actions as applied to the building: valves 0/1 and supply setpoint in C
    assert set(data['living_valve'].unique()) <= {0.0, 1.0}
    assert data['supply_water_setpoint'].between(25, 45).all()
    np.testing.assert_allclose(data['total_power_demand'], data['hvac_electricity_demand_rate'])

    summary = evaluation.summarize(data)
    assert summary['steps'] == len(data)
    assert summary['start'] == '2023-01-10 00:30:00'
    hours = 0.5
    assert summary['hvac_electricity_kWh'] == pytest.approx(
        data['hvac_electricity_demand_rate'].sum() * hours / 1000, abs=0.1
    )
    assert summary['reward'] == pytest.approx(data['reward'].sum(), abs=0.01)
    assert 0 <= summary['comfort_%_all_zones'] <= summary['comfort_%_per_zone'] <= 100

    run_dir = str(tmp_path / 'out' / 'results' / 'rbc')
    evaluation.save_run(run_dir, data, summary)
    loaded, loaded_summary = evaluation.load_run(run_dir)
    assert loaded_summary == {'name': 'rbc', **summary}
    pd.testing.assert_frame_equal(loaded, data, check_freq=False, rtol=1e-6)


def test_invalid_variable_raises():
    variables = dict(gym.spec(ENV_ID).kwargs['variables'])
    variables['wrong'] = ('Zone Air Temperature', 'NonExistingZone')
    env = make_env(variables=variables)
    with pytest.raises(RuntimeError, match='NonExistingZone'):
        env.reset()
    env.close()


def test_two_environments_in_one_process():
    """Resetting an environment does not affect another one that is in the middle of an
    episode in the same process (e.g. evaluation and training environments).

    EnergyPlus keeps pointers to the Python callbacks of each simulation, so stopping one
    simulation must release only its own callbacks.
    """
    action = np.array([1, 0, 1, 0, 1, 8])

    def steps(env, n=None):
        observations = []
        while n is None or len(observations) < n:
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
            observations.append(obs)
        return observations

    signal.signal(signal.SIGALRM, lambda *_: pytest.fail('environments blocked'))
    signal.alarm(300)
    try:
        training = make_env(env_name='training')
        evaluation = make_env(env_name='evaluation')
        training.reset(seed=0)
        first = steps(training, 20)
        for _ in range(2):  # the second reset stops the previous evaluation simulation
            evaluation.reset(seed=0)
            steps(evaluation)
        registered = {id(cb) for cb in eplus_runtime.all_callbacks}
        training_callbacks = training.unwrapped.energyplus_simulator._callback_refs
        assert training_callbacks and all(id(cb) in registered for cb in training_callbacks)
        rest = steps(training)
        training.close()
        evaluation.close()

        reference = make_env(env_name='reference')
        reference.reset(seed=0)
        expected = steps(reference)
        reference.close()
    finally:
        signal.alarm(0)
    np.testing.assert_array_equal(np.array(first + rest), np.array(expected))
