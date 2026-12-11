"""Tests of the hp_hf_heating_residential environments (short EnergyPlus simulations).

Run with: uv run pytest
"""

import signal

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
from pyenergyplus import runtime as eplus_runtime

import sinergym_lite
from sinergym_lite.utils import evaluation
from sinergym_lite.utils.controllers import RadiantRBC
from sinergym_lite.utils.wrappers import (
    ContinuousHeatingActions,
    DiscreteHeatingActions,
    RandomSetpoints,
)

ENV_ID = 'Eplus-hp_hf_heating_residential-stockholm-discrete-v1'
VARIANT_ID = 'Eplus-hp_hf_heating_residential-stockholm-{}-v1'
ZONES = ['living', 'kitchen', 'bed1', 'bed2', 'bed3']
SPEC = gym.spec(ENV_ID).kwargs
# Registered steps: 2 simulation steps and 2 actions per hour (30 minutes)
SIMULATION_STEPS_PER_HOUR = SPEC['building_config']['timesteps_per_hour']
STEPS_PER_HOUR = SPEC['actions_per_hour']
STEPS_PER_DAY = 24 * STEPS_PER_HOUR
# Simulation steps per hour of the tests with several simulation steps per action
SUBSTEPS_PER_HOUR = 2 * STEPS_PER_HOUR
# (start_day, start_month, start_year, end_day, end_month, end_year)
THREE_DAYS = [10, 1, 2023, 12, 1, 2023]
ONE_DAY = [10, 1, 2023, 10, 1, 2023]


def make_env(env_id=ENV_ID, runperiod=THREE_DAYS, steps_per_hour=SIMULATION_STEPS_PER_HOUR,
             **kwargs):
    """Create a registered environment with another run period and simulation step."""
    config = {'runperiod': runperiod, 'timesteps_per_hour': steps_per_hour}
    return gym.make(env_id, building_config=config, **kwargs)


def run(env, policy, seed=0):
    """Run one episode; return the observations, actions and infos of the transitions."""
    obs_vars = env.get_wrapper_attr('observation_variables')
    obs, _ = env.reset(seed=seed)
    observations, actions, infos = [], [], []
    while True:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
        observations.append(dict(zip(obs_vars, obs)))
        actions.append(action)
        infos.append({**info, 'reward': reward})
    env.close()
    return observations, actions, infos


# ------------------------------ Registration ------------------------------ #


def test_registered_environments():
    """Both action space variants are registered, with weather noise by default."""
    ids = [i for i in sinergym_lite.ids() if i.startswith('Eplus-hp_hf_heating_residential')]
    assert sorted(ids) == sorted(VARIANT_ID.format(v) for v in ('discrete', 'continuous'))
    # Weather noise is enabled by default
    assert SPEC['weather_variability']


def test_action_wrappers():
    """The registered environments are wrapped by the action wrapper of their variant."""
    for variant, wrapper in (('discrete', DiscreteHeatingActions),
                             ('continuous', ContinuousHeatingActions)):
        env = make_env(VARIANT_ID.format(variant))
        wrappers = []
        while isinstance(env, gym.Wrapper):
            wrappers.append(type(env))
            env = env.env
        assert wrapper in wrappers, variant
        env.close()


def test_spaces_and_steps():
    """Action spaces, observation variables and control and simulation step lengths."""
    spaces = {
        'discrete': gym.spaces.MultiDiscrete([2, 2, 2, 2, 2, 21]),
        'continuous': gym.spaces.Box(
            np.array([0, 0, 0, 0, 0, 25], dtype=np.float32),
            np.array([1, 1, 1, 1, 1, 45], dtype=np.float32),
        ),
    }
    for variant, space in spaces.items():
        env = make_env(VARIANT_ID.format(variant))
        assert env.action_space == space, variant
        assert env.get_wrapper_attr('step_size') == 1800  # control step: 30 minutes
        assert env.get_wrapper_attr('simulation_step_size') == 1800  # simulation step
        assert env.get_wrapper_attr('simulation_steps_per_action') == 1
        assert env.get_wrapper_attr('timestep_per_episode') == 3 * STEPS_PER_DAY
        assert env.get_wrapper_attr('action_variables') == [
            'living_valve', 'kitchen_valve', 'bed1_valve', 'bed2_valve', 'bed3_valve',
            'supply_water_setpoint',
        ]
        env.close()

    obs_vars = make_env().get_wrapper_attr('observation_variables')
    for zone in ZONES:
        for var in ['air_temperature', 'operative_temperature', 'floor_temperature',
                    'slab_temperature', 'circuit_flow_rate', 'circuit_heating_rate']:
            assert f'{zone}_{var}' in obs_vars
    assert 'hvac_electricity_demand_rate' in obs_vars

    # Two simulation steps per action
    env = make_env(steps_per_hour=SUBSTEPS_PER_HOUR)
    assert env.get_wrapper_attr('step_size') == 1800
    assert env.get_wrapper_attr('simulation_step_size') == 900
    assert env.get_wrapper_attr('simulation_steps_per_action') == 2
    assert env.get_wrapper_attr('timestep_per_episode') == 3 * STEPS_PER_DAY
    env.close()
    # One action per simulation step of 15 minutes
    env = make_env(steps_per_hour=SUBSTEPS_PER_HOUR, actions_per_hour=SUBSTEPS_PER_HOUR)
    assert env.get_wrapper_attr('step_size') == 900
    assert env.get_wrapper_attr('timestep_per_episode') == 3 * 24 * SUBSTEPS_PER_HOUR
    env.close()
    with pytest.raises(ValueError, match='actions_per_hour'):
        make_env(steps_per_hour=SUBSTEPS_PER_HOUR, actions_per_hour=3)


# ------------------------------- Simulation ------------------------------- #


def test_control_and_simulation_steps():
    """With 4 simulation steps per hour, each action is held during 2 simulation steps; the
    observation, reward and reward terms are those of the last simulation step."""
    env = make_env(runperiod=ONE_DAY, steps_per_hour=SUBSTEPS_PER_HOUR)
    observations, _, infos = run(env, lambda obs: np.array([1, 1, 1, 1, 1, 8]))
    assert len(infos) == STEPS_PER_DAY - 1  # the first control step is simulated by reset
    expected_sim_step = 2 * np.arange(len(infos)) + 3
    for i, (obs, info) in enumerate(zip(observations, infos)):
        substeps = info['substeps']
        assert info['timestep'] == i + 1
        assert [s['simulation_timestep'] for s in substeps] == [expected_sim_step[i],
                                                                 expected_sim_step[i] + 1]
        assert info['simulation_timestep'] == expected_sim_step[i] + 1
        assert info['reward'] == substeps[-1]['reward']
        assert info['total_power_demand'] == substeps[-1]['total_power_demand']
        assert info['comfort_term'] == substeps[-1]['comfort_term']
        np.testing.assert_array_equal(np.fromiter(obs.values(), np.float32),
                                      substeps[-1]['observation'])
        assert info['comfort_ranges'] == {f'{z}_air_temperature': (19.0, 21.0) for z in ZONES}


def test_valves_and_supply_temperature():
    """Closed valves give zero flow, open valves get flow, the heat pump keeps the supply
    temperature setpoint and charges the buffer tank; the energy term is the HVAC electric
    power."""
    env = make_env()
    # living, bed1 and bed3 open; kitchen and bed2 closed; supply 32 C
    observations, actions, infos = run(env, lambda obs: np.array([1, 0, 1, 0, 1, 7]))
    obs = {k: np.array([o[k] for o in observations]) for k in observations[0]}
    steps = slice(STEPS_PER_HOUR, None)  # skip the first hour (transient from the warmup state)
    for i, zone in enumerate(ZONES):
        flow = obs[f'{zone}_circuit_flow_rate'][steps]
        if actions[0][i] == 0:
            assert np.all(flow == 0), zone
        else:
            assert np.mean(flow > 0) > 0.95, zone
    hp_on = obs['heat_pump_part_load_ratio'][steps] > 0
    assert hp_on.mean() > 0.5
    np.testing.assert_allclose(obs['heat_pump_supply_temperature'][steps][hp_on], 32.0, atol=0.5)
    # The stratified buffer tank delivers the heat pump water from its top; its mean
    # temperature is lower
    supply = obs['heat_pump_supply_temperature'][steps][hp_on]
    np.testing.assert_allclose(obs['buffer_tank_supply_temperature'][steps][hp_on], supply,
                               atol=0.5)
    assert np.all(obs['buffer_tank_temperature'][steps][hp_on] < supply + 0.1)
    assert np.all((obs['heat_pump_cycling_ratio'] >= 0) & (obs['heat_pump_cycling_ratio'] <= 1))
    # Electric power = heat pump + circulation pump + charging pump
    np.testing.assert_allclose(
        obs['hvac_electricity_demand_rate'],
        obs['heat_pump_electricity_rate'] + obs['circulation_pump_electricity_rate']
        + obs['charging_pump_electricity_rate'],
        rtol=1e-3, atol=1e-3,
    )
    variables = env.get_wrapper_attr('observation_variables')
    power = variables.index('hvac_electricity_demand_rate')
    for info in infos:
        for sub in info['substeps']:
            assert sub['total_power_demand'] == pytest.approx(sub['observation'][power])
    cop = obs['heat_pump_heating_rate'][steps][hp_on] / obs['heat_pump_electricity_rate'][steps][hp_on]
    assert 1.5 < np.median(cop) < 6
    assert all(np.isfinite([info['reward'] for info in infos]))


def test_continuous_and_discrete_actions():
    """The valve values of the continuous space are rounded (open at >= 0.5): a continuous
    action gives the same simulation as the equivalent discrete action."""
    continuous = np.array([0.7, 0.3, 0.5, 0.49, 1.0, 33.0], dtype=np.float32)
    discrete = np.array([1, 0, 1, 0, 1, 8], dtype=np.int64)  # supply 25 + 8 = 33 C
    results = {}
    for variant, action in (('continuous', continuous), ('discrete', discrete)):
        env = make_env(VARIANT_ID.format(variant), runperiod=ONE_DAY)
        observations, _, infos = run(env, lambda obs: action)
        np.testing.assert_allclose(infos[0]['action'], [1, 0, 1, 0, 1, 33], rtol=1e-6)
        for zone in ('kitchen', 'bed2'):
            assert max(o[f'{zone}_circuit_flow_rate'] for o in observations[STEPS_PER_HOUR:]) == 0
        results[variant] = [list(o.values()) for o in observations]
    np.testing.assert_array_equal(results['continuous'], results['discrete'])


def test_weather_noise_and_seeds():
    """Noise is applied by default; reset(seed) makes it reproducible and reset() continues
    the random sequence. Without noise, all episodes are equal."""
    def outdoor_temperatures(env, seeds):
        """First outdoor temperature of an episode for each seed."""
        index = env.get_wrapper_attr('observation_variables').index('outdoor_temperature')
        values = [env.reset(seed=seed)[0][index] for seed in seeds]
        env.close()
        return values

    noisy = outdoor_temperatures(make_env(runperiod=ONE_DAY), [0, 0, 1, None])
    assert noisy[0] == noisy[1]
    assert len({noisy[1], noisy[2], noisy[3]}) == 3
    plain = outdoor_temperatures(make_env(runperiod=ONE_DAY, weather_variability=None), [0, 1])
    assert plain[0] == plain[1]
    assert plain[0] not in noisy

    # Reset options replace the noise settings of one episode; the keys left out keep the
    # settings of the environment
    env = make_env(runperiod=ONE_DAY)
    index = env.get_wrapper_attr('observation_variables').index('outdoor_temperature')
    model = env.unwrapped.model
    assert env.reset(seed=0, options={'weather_variability': None})[0][index] == plain[0]
    assert model.weather_variability_config is None
    assert env.reset(seed=0, options={'initial_context': None})[0][index] == noisy[0]
    assert set(model.weather_variability_config) == set(SPEC['weather_variability'])
    assert env.reset(seed=0)[0][index] == noisy[0]
    env.close()


def test_weather_noise_in_energyplus():
    """EnergyPlus receives the default weather noise on temperature, humidity, solar
    radiation and wind, with no solar radiation where the weather file has none and the
    wind direction in [0, 360]."""
    def policy(obs):
        """All valves open."""
        return np.array([1, 1, 1, 1, 1, 10])

    plain, _, _ = run(make_env(runperiod=ONE_DAY, weather_variability=None), policy)
    noisy, _, _ = run(make_env(runperiod=ONE_DAY), policy)
    for name in ('outdoor_temperature', 'outdoor_humidity', 'wind_speed', 'wind_direction',
                 'direct_solar_radiation', 'diffuse_solar_radiation'):
        assert [o[name] for o in noisy] != [o[name] for o in plain], name
    for name in ('direct_solar_radiation', 'diffuse_solar_radiation'):
        assert all(n[name] == 0 for n, p in zip(noisy, plain) if p[name] == 0), name
    assert all(0 <= o['wind_direction'] <= 360 for o in noisy)


def test_all_valves_closed():
    """With every agent valve closed only the bathroom circuits heat."""
    env = make_env()
    observations, _, _ = run(env, lambda obs: np.array([0, 0, 0, 0, 0, 10]))
    for zone in ZONES:
        assert max(o[f'{zone}_circuit_flow_rate'] for o in observations[STEPS_PER_HOUR:]) == 0
    # bathrooms keep their local thermostat (20 C)
    bath = np.array([o['bath_air_temperature'] for o in observations])
    assert bath[-STEPS_PER_DAY:].mean() > 18.5  # last day


def test_rule_based_controller():
    """The rule-based controller returns valid actions and keeps the zones near 20 C."""
    env = make_env()
    rbc = RadiantRBC(env)
    observations, actions, _ = run(env, rbc.act)
    assert all(env.action_space.contains(a) for a in actions)
    temps = np.array([[o[f'{z}_air_temperature'] for z in ZONES] for o in observations])
    assert 18.5 < temps[-STEPS_PER_DAY:].mean() < 21.5  # last day


def test_random_setpoints():
    """Setpoints are observed, change every 12 hours and set the comfort range of the
    reward."""
    env = RandomSetpoints(make_env(), interval_hours=12, random_interval=False)
    obs_vars = env.get_wrapper_attr('observation_variables')
    setpoint_vars = [f'{z}_air_temperature_setpoint' for z in ZONES]
    assert obs_vars[-5:] == setpoint_vars
    observations, actions, infos = run(env, RadiantRBC(env))
    assert all(env.action_space.contains(a) for a in actions)

    observed = np.array([[o[v] for v in setpoint_vars] for o in observations])
    changes = np.flatnonzero(np.any(np.diff(observed, axis=0) != 0, axis=1)) + 1
    np.testing.assert_array_equal(changes % (12 * STEPS_PER_HOUR), 12 * STEPS_PER_HOUR - 1)
    assert len(changes) == 5
    for info in infos:
        expected = {f'{z}_air_temperature': (info['setpoints'][f'{z}_air_temperature'] - 1,
                                             info['setpoints'][f'{z}_air_temperature'] + 1)
                    for z in ZONES}
        assert info['comfort_ranges'] == expected
    # The observed setpoints are those of the next step
    for obs, info in zip(observations[:-1], infos[1:]):
        assert [obs[v] for v in setpoint_vars] == list(info['setpoints'].values())


# ------------------------------- Evaluation ------------------------------- #


def test_evaluation_run_summary_and_files(tmp_path):
    """Episode data, metrics of one and several episodes, and the saved results files."""
    env = evaluation.make_env(ENV_ID, 'rbc', THREE_DAYS,
                              simulation_steps_per_hour=SUBSTEPS_PER_HOUR)
    datas, summary, table = evaluation.evaluate_policy(env, RadiantRBC(env), [3, 4])
    env.close()
    data = datas[0]

    # One row per simulation step of 15 minutes (the first control step is simulated by reset)
    assert len(data) == 3 * 24 * SUBSTEPS_PER_HOUR - 2
    assert (data.index.to_series().diff().dropna() == pd.Timedelta(minutes=15)).all()
    assert data.index[0] == pd.Timestamp('2023-01-10 00:45')
    assert data.index[-1] == pd.Timestamp('2023-01-13 00:00')
    # Actions as applied to the building, constant within a control step
    assert set(data['living_valve'].unique()) <= {0.0, 1.0}
    assert data['supply_water_setpoint'].between(25, 45).all()
    assert (data['supply_water_setpoint'].iloc[0::2].to_numpy()
            == data['supply_water_setpoint'].iloc[1::2].to_numpy()).all()
    np.testing.assert_allclose(data['total_power_demand'], data['hvac_electricity_demand_rate'])
    assert (data['living_air_temperature_comfort_low'] == 19).all()

    single = evaluation.summarize(data)
    assert single['steps'] == len(data)
    assert single['start'] == '2023-01-10 00:30:00'
    assert single['hvac_electricity_kWh'] == pytest.approx(
        data['hvac_electricity_demand_rate'].sum() * 0.25 / 1000, abs=0.1
    )
    assert single['reward'] == pytest.approx(data['reward'].iloc[1::2].sum(), abs=0.01)
    assert 0 <= single['comfort_%_all_zones'] <= single['comfort_%_per_zone'] <= 100
    assert 0 <= single['heat_pump_cycling_%'] <= 100
    assert single['heat_pump_starts'] == round(evaluation.compressor_starts(data).sum())

    # Two seeds: two different noisy episodes, averaged
    assert table['seed'].tolist() == [3, 4]
    assert table['reward'].nunique() == 2
    assert summary['episodes'] == 2 and summary['seeds'] == [3, 4]
    assert summary['reward'] == pytest.approx(table['reward'].mean(), abs=0.01)
    assert summary['reward_std'] > 0

    run_dir = str(tmp_path / 'out' / 'results' / 'rbc')
    evaluation.save_run(run_dir, data, summary, table)
    loaded, loaded_summary = evaluation.load_run(run_dir)
    assert loaded_summary == {'name': 'rbc', **summary}
    pd.testing.assert_frame_equal(loaded, data, check_freq=False, rtol=1e-6)
    assert pd.read_csv(f'{run_dir}/episodes.csv')['seed'].tolist() == [3, 4]


def test_compressor_starts():
    """Starts of the on/off cycles below the minimum part-load ratio and restarts after a
    step off."""
    data = pd.DataFrame({
        'heat_pump_part_load_ratio': [0.0, 0.6, 0.25, 0.0, 0.4],
        'heat_pump_cycling_ratio': [0.0, 1.0, 0.5, 0.0, 1.0],
        'heat_pump_heating_rate': [0.0, 7000.0, 1500.0, 0.0, 4500.0],
    })
    data.attrs['step_size'] = 1800
    # Cycling at half the time: output 3000 W, heat 1500 W, 200 L heated by 5 K per cycle
    cycles = 0.5 * 0.5 * 3000 * 1800 / (4186 * 200 * 5)
    starts = evaluation.compressor_starts(data)
    np.testing.assert_allclose(starts, [0, 1, cycles, 0, 1])
    # Half the volume, twice the cycles
    np.testing.assert_allclose(evaluation.compressor_starts(data, volume=100)[2], 2 * cycles)


def test_invalid_variable_raises():
    """A variable that does not exist in the building model makes reset raise an error."""
    variables = dict(SPEC['variables'])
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
        """Step an environment n times (or until the end) and return the observations."""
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
        evaluation_env = make_env(env_name='evaluation')
        training.reset(seed=0)
        first = steps(training, 20)
        for _ in range(2):  # the second reset stops the previous evaluation simulation
            evaluation_env.reset(seed=0)
            steps(evaluation_env)
        registered = {id(cb) for cb in eplus_runtime.all_callbacks}
        training_callbacks = training.unwrapped.energyplus_simulator._callback_refs
        assert training_callbacks and all(id(cb) in registered for cb in training_callbacks)
        rest = steps(training)
        training.close()
        evaluation_env.close()

        reference = make_env(env_name='reference')
        reference.reset(seed=0)
        expected = steps(reference)
        reference.close()
    finally:
        signal.alarm(0)
    np.testing.assert_array_equal(np.array(first + rest), np.array(expected))
