"""Building model, weather and output folder management for the sinergym-lite environments.

Defines ``ModelJSON``, which prepares the epJSON model and EPW weather file of each episode.
"""

import fcntl
import json
import os
import re
from copy import deepcopy
from datetime import datetime
from shutil import rmtree
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from eppy.modeleditor import IDF
from epw.weather import Weather

from sinergym_lite.utils.common import (
    eppy_element_to_dict,
    get_delta_seconds,
    ornstein_uhlenbeck_process,
)
from sinergym_lite.utils.constants import (
    LOG_MODEL_LEVEL,
    OUTPUT_DIR,
    PKG_DATA_PATH,
    WEEKDAY_ENCODING,
    YEAR,
)
from sinergym_lite.utils.logger import TerminalLogger


class ModelJSON(object):
    """epJSON building model, weather data and output folders of an environment.

    Adapts the model to the weather location, the configured variables and meters and
    ``building_config``, and writes the model and weather files of each episode in its own folder.

    Attributes:
        building (dict): Building model loaded from the epJSON file, modified in place.
        building_config (Optional[Dict[str, Any]]): Extra model configuration (see ``__init__``).
        weather_files (List[str]): Candidate weather files; one is drawn at random per episode.
        ddy_model (IDF): eppy model of the DDY file of the current weather.
        weather_data (Weather): EPW data of the current weather.
        weather_variability_config (Optional[dict]): Noise parameters per EPW column,
            ``(sigma, mu, tau[, var_range])``, of the last episode with noise, or None.
        workspace_path (str): Output folder of the environment.
        episode_path (str): Output folder of the current episode ('' before the first one).
        max_ep_store (int): Number of episode folders kept in the workspace.
        zone_names (List[str]): Names of the zones of the building.
        schedulers (dict): Schedules of the model and the objects that use them.
        runperiod (Dict[str, int]): Run period of an episode (see ``get_eplus_runperiod``).
        episode_length (float): Episode length in seconds.
        step_size (float): Simulation time step in seconds.
        timestep_per_episode (int): Number of time steps in an episode.
        np_random (np.random.Generator): Random generator for weather selection and noise.
    """

    logger = TerminalLogger().getLogger(name='MODEL', level=LOG_MODEL_LEVEL)

    def __init__(
        self,
        env_name: str,
        json_file: str,
        weather_files: Union[str, List[str]],
        variables: Dict[str, Tuple[str, str]],
        meters: Dict[str, str],
        max_ep_store: int,
        building_config: Optional[Dict[str, Any]] = None,
        np_random: Optional[np.random.Generator] = None,
    ):
        """Load the building and weather files, create the workspace folder and adapt the model.

        Args:
            env_name (str): Environment name, used as prefix of the workspace folder.
            json_file (str): Path of the epJSON file, or file name in the package
                ``data/buildings`` folder.
            weather_files (Union[str, List[str]]): EPW file name(s) in the package ``data/weather``
                folder, or absolute paths. One is drawn at random for each episode. A DDY file
                with the same base name must exist next to each EPW file.
            variables (Dict[str, Tuple[str, str]]): Output:Variable objects to request, as
                ``{custom name: (EnergyPlus variable name, key value)}``.
            meters (Dict[str, str]): Output:Meter objects to request, as
                ``{custom name: EnergyPlus meter name}``.
            max_ep_store (int): Number of episode folders kept in the workspace.
            building_config (Optional[Dict[str, Any]]): Extra model configuration. Accepted keys:
                ``timesteps_per_hour`` (int >= 1): simulation time steps per hour.
                ``runperiod`` (tuple or list of 6 ints): `(start_day, start_month, start_year,
                end_day, end_month, end_year)`; the start weekday follows from the start date.
                Other keys are logged and ignored. Defaults to None.
            np_random (Optional[np.random.Generator]): Random generator for weather selection
                and noise. Defaults to None (a new default generator).

        Raises:
            KeyError: If the ``EPLUS_PATH`` environment variable is not set.
            FileNotFoundError: If a weather file does not exist.
            TypeError: If ``runperiod`` is not a tuple or list.
            ValueError: If ``timesteps_per_hour`` is lower than 1 or ``runperiod`` does not have
                6 elements.
        """

        self.pkg_data_path = PKG_DATA_PATH

        # Input file paths
        self._json_path = (
            json_file
            if os.path.isfile(json_file)
            else os.path.join(self.pkg_data_path, 'buildings', json_file)
        )

        self.weather_files = (
            weather_files if isinstance(weather_files, list) else [weather_files]
        )

        self._idd = os.path.join(os.environ['EPLUS_PATH'], 'Energy+.idd')

        self.np_random = np_random if np_random is not None else np.random.default_rng()

        choice = self.np_random.choice(self.weather_files)
        self._weather_path = (
            choice
            if os.path.isfile(choice)
            else os.path.join(self.pkg_data_path, 'weather', choice)
        )
        self._ddy_path = self._weather_path.split('.epw')[0] + '.ddy'

        # Building model, DDY model and EPW data
        with open(self._json_path) as json_f:
            self.building = json.load(json_f)
        self.building_config = building_config

        # eppy needs the IDD to parse the DDY file
        IDF.setiddname(self._idd)
        self.ddy_model = IDF(self._ddy_path)

        self.weather_data = Weather()
        self.weather_data.read(self._weather_path)
        self.weather_variability_config = None

        # Output folders, variables, meters, zones and schedules
        self.workspace_path = self._set_workspace_dir(env_name)
        self.episode_path: str = ''
        self.max_ep_store = max_ep_store

        self._variables = variables
        self._meters = meters

        self.zone_names = list(self.building['Zone'].keys())
        self.schedulers = self.get_schedulers()

        # Validate the configuration and adapt the model to it
        self._check_eplus_config()
        self.logger.debug('Configuration checked.')

        self.adapt_building_to_variables()
        self.adapt_building_to_meters()
        self.adapt_building_to_config()

        self.runperiod = self.get_eplus_runperiod()
        self.episode_length = self.get_runperiod_len()
        self.step_size = 3600 / self.runperiod['n_steps_per_hour']
        self.timestep_per_episode = int(self.episode_length / self.step_size)

        rp = self.runperiod
        self.logger.info(
            f'Run period {rp["start_year"]}-{rp["start_month"]:02d}-{rp["start_day"]:02d} to '
            f'{rp["end_year"]}-{rp["end_month"]:02d}-{rp["end_day"]:02d}: '
            f'{self.timestep_per_episode} simulation steps of {self.step_size:.0f} s.'
        )

    # ------------------------- Building model adaptation ------------------------- #

    def adapt_building_to_epw(
        self,
        summerday: str = 'Ann Clg .4% Condns DB=>MWB',
        winterday: str = 'Ann Htg 99.6% Condns DB',
    ) -> None:
        """Set the model location and design days from the DDY file of the current weather.

        Replaces ``Site:Location`` and ``SizingPeriod:DesignDay`` with the DDY location and the
        two selected design days.

        Args:
            summerday (str): Text contained in the name of the summer design day.
                Defaults to 'Ann Clg .4% Condns DB=>MWB'.
            winterday (str): Text contained in the name of the winter design day.
                Defaults to 'Ann Htg 99.6% Condns DB'.

        Raises:
            ValueError: If no DDY design day matches ``summerday`` or ``winterday``.
        """

        self.building['Site:Location'] = eppy_element_to_dict(
            next(location for location in self.ddy_model.idfobjects['Site:Location'])
        )

        ddy_designdays = self.ddy_model.idfobjects['SizingPeriod:DesignDay']

        try:
            summer_designday = next(dd for dd in ddy_designdays if summerday in dd.Name)
            winter_designday = next(dd for dd in ddy_designdays if winterday in dd.Name)
        except StopIteration:
            msg = f"Design day not found: Summer='{summerday}', Winter='{winterday}'"
            self.logger.error(msg)
            raise ValueError(msg)

        self.building['SizingPeriod:DesignDay'] = {
            **eppy_element_to_dict(winter_designday),
            **eppy_element_to_dict(summer_designday),
        }

        self.logger.debug('Adapting the building model to the weather file.')
        self.logger.debug(f'Weather file: {os.path.basename(self._weather_path)}.')

    def adapt_building_to_variables(self) -> None:
        """Replace the model Output:Variable objects with the configured variables.

        Every variable is reported at each simulation time step.
        """

        self.building['Output:Variable'] = {
            f'Output:Variable {i}': {
                'key_value': variable_key,
                'variable_name': variable_name,
                'reporting_frequency': 'Timestep',
            }
            for i, (variable_name, variable_key) in enumerate(
                self._variables.values(), start=1
            )
        }

        self.logger.debug('Output:Variable objects replaced with the configured variables.')

    def adapt_building_to_meters(self) -> None:
        """Replace the model Output:Meter objects with the configured meters.

        Every meter is reported at each simulation time step.
        """

        self.building['Output:Meter'] = {
            f'Output:Meter {i}': {
                'key_name': meter_name,
                'reporting_frequency': 'Timestep',
            }
            for i, meter_name in enumerate(self._meters.values(), start=1)
        }

        self.logger.debug('Output:Meter objects replaced with the configured meters.')

    def adapt_building_to_config(self) -> None:
        """Apply ``building_config`` (time steps per hour and run period) to the model.

        When ``runperiod`` is set, the start weekday of the model is derived from the start
        date and ``runperiod``, ``episode_length``, ``step_size`` and ``timestep_per_episode``
        are recomputed.
        """

        if not self.building_config:
            return

        timesteps = self.building_config.get('timesteps_per_hour')
        if timesteps:
            next(iter(self.building['Timestep'].values()), {})[
                'number_of_timesteps_per_hour'
            ] = self.building_config['timesteps_per_hour']

            self.logger.debug(
                f'Simulation steps per hour: {self.building_config["timesteps_per_hour"]}.'
            )

        runperiod = self.building_config.get('runperiod')
        if runperiod:
            next(iter(self.building['RunPeriod'].values()), {}).update(
                {
                    'begin_day_of_month': int(runperiod[0]),
                    'begin_month': int(runperiod[1]),
                    'begin_year': int(runperiod[2]),
                    'end_day_of_month': int(runperiod[3]),
                    'end_month': int(runperiod[4]),
                    'end_year': int(runperiod[5]),
                    # Keep the weekday consistent with the new start date
                    'day_of_week_for_start_day': datetime(
                        int(runperiod[2]), int(runperiod[1]), int(runperiod[0])
                    ).strftime('%A'),
                }
            )

            self.runperiod = self.get_eplus_runperiod()
            self.episode_length = self.get_runperiod_len()
            self.step_size = 3600 / self.runperiod['n_steps_per_hour']
            self.timestep_per_episode = int(self.episode_length / self.step_size)

            self.logger.debug(f'Run period set to {self.runperiod}.')

    def save_building_model(self) -> str:
        """Write the current building model as epJSON in the episode folder.

        Returns:
            str: Path of the written epJSON file.

        Raises:
            RuntimeError: If the episode folder has not been created.
            OSError: If the file cannot be written.
        """

        if not self.episode_path:
            msg = 'Episode path should be set before saving building model.'
            self.logger.error(msg)
            raise RuntimeError(msg)

        episode_json_path = os.path.join(
            self.episode_path, os.path.basename(self._json_path)
        )

        try:
            with open(episode_json_path, 'w') as outfile:
                json.dump(self.building, outfile, indent=4)
            self.logger.debug(f'Building model saved at: {episode_json_path}')

        except OSError:
            self.logger.error(f'Failed to save building model: {episode_json_path}')
            raise

        return episode_json_path

    # ---------------------------------- Weather ---------------------------------- #

    def update_weather_path(self) -> None:
        """Draw a weather file at random and load its EPW data and DDY model.

        The building model is not modified; ``adapt_building_to_epw`` applies the new location
        and design days.

        Raises:
            ValueError: If there are no weather files.
            FileNotFoundError: If the selected weather file does not exist.
        """

        if not self.weather_files:
            msg = 'No weather files available to choose from.'
            self.logger.error(msg)
            raise ValueError(msg)

        self._weather_path = os.path.join(
            self.pkg_data_path, 'weather', self.np_random.choice(self.weather_files)
        )

        if not os.path.isfile(self._weather_path):
            msg = f'Weather file {self._weather_path} does not exist.'
            self.logger.error(msg)
            raise FileNotFoundError(msg)

        self._ddy_path = os.path.splitext(self._weather_path)[0] + '.ddy'

        self.ddy_model = IDF(self._ddy_path)
        self.weather_data.read(self._weather_path)

        self.logger.debug(f'Weather file: {os.path.basename(self._weather_path)}.')

    def apply_weather_variability(
        self,
        weather_variability: Optional[
            Dict[
                str,
                Tuple[
                    Union[float, Tuple[float, float]],
                    Union[float, Tuple[float, float]],
                    Union[float, Tuple[float, float]],
                    Optional[Tuple[float, float]],
                ],
            ]
        ] = None,
    ) -> str:
        """Write the episode EPW file, adding Ornstein-Uhlenbeck noise if configured.

        ``weather_variability`` maps EPW columns (e.g. 'Dry Bulb Temperature') to
        ``(sigma, mu, tau[, var_range])`` (tuples or lists). sigma, mu and tau are numbers or
        ``(low, high)`` pairs from which a value is drawn uniformly for the episode; the
        optional ``var_range`` is a ``(min, max)`` clipping range. The resulting parameters are
        stored in ``weather_variability_config``.

        Args:
            weather_variability (Optional[Dict[str, Tuple]]): Noise parameters per EPW column.
                Defaults to None (the weather is written without noise).

        Returns:
            str: Path of the EPW file written in the episode folder, with the suffix
                '_OU_Noise' when noise is applied.

        Raises:
            ValueError: If sigma, mu or tau is neither a number nor a (low, high) pair.
        """

        base_filename, ext = os.path.splitext(os.path.basename(self._weather_path))
        assert self.weather_data.dataframe is not None
        weather_data_mod = deepcopy(self.weather_data)

        if weather_variability:

            self.weather_variability_config = {}
            for weather_var, params in weather_variability.items():
                processed_params = []
                for i, param in enumerate(params):
                    # sigma, mu and tau: draw a value when a range is given
                    if i < 3:
                        if isinstance(param, (tuple, list)):
                            processed_params.append(
                                float(self.np_random.uniform(param[0], param[1]))
                            )
                        elif isinstance(param, (float, int)):
                            processed_params.append(float(param))
                        else:
                            raise ValueError(
                                f'Invalid parameter for Ornstein-Uhlenbeck process: {param}. '
                                'It must be a (low, high) pair or a number.'
                            )
                    # var_range is passed unchanged
                    else:
                        processed_params.append(param)
                self.weather_variability_config[weather_var] = tuple(processed_params)

            weather_data_mod.dataframe = ornstein_uhlenbeck_process(
                data=self.weather_data.dataframe,
                variability_config=self.weather_variability_config,
                np_random=self.np_random,
            )  # type: ignore

            self.logger.debug(
                f'Weather noise applied to {list(self.weather_variability_config.keys())}.'
            )

            base_filename += '_OU_Noise'

        episode_weather_path = os.path.join(self.episode_path, f'{base_filename}{ext}')
        weather_data_mod.write(episode_weather_path)

        self.logger.debug(f'Saved modified weather file: {episode_weather_path}')

        return episode_weather_path

    # ----------------------------- Model information ----------------------------- #

    def get_schedulers(self) -> Dict[str, Dict[str, Union[str, Dict[str, str]]]]:
        """Collect the Schedule:Compact and Schedule:Year objects and where they are used.

        Returns:
            Dict[str, Dict[str, Union[str, Dict[str, str]]]]: For each schedule name, its
                'Type' (schedule type limits name, or None) and, for each object that
                references it, ``{object name: {'field_name': ..., 'table_name': ...}}``.
        """
        result = {}
        schedules = {}
        if 'Schedule:Compact' in self.building:
            schedules.update(self.building['Schedule:Compact'])
        if 'Schedule:Year' in self.building:
            schedules.update(self.building['Schedule:Year'])

        for sch_name, sch_info in schedules.items():
            if sch_info.get('schedule_type_limits_name'):
                result[sch_name] = {
                    'Type': sch_info['schedule_type_limits_name'],
                }
            else:
                result[sch_name] = {
                    'Type': None,
                }
            # Search every field of every other object for the schedule name
            for table, elements in self.building.items():
                if table != 'Schedule:Compact' and table != 'Schedule:Year':
                    for element_name, element_fields in elements.items():
                        for field_key, field_value in element_fields.items():
                            if field_value == sch_name:
                                result[sch_name][element_name] = {
                                    'field_name': field_key,
                                    'table_name': table,
                                }
        return result

    def get_eplus_runperiod(self) -> Dict[str, int]:
        """Read the run period and the time steps per hour from the model.

        Returns:
            Dict[str, int]: Keys 'start_day', 'start_month', 'start_year', 'end_day',
                'end_month', 'end_year', 'start_weekday' (encoded with ``WEEKDAY_ENCODING``) and
                'n_steps_per_hour'. Missing years default to ``YEAR``.
        """
        runperiod = next(iter(self.building['RunPeriod'].values()), {})

        start_month = runperiod.get('begin_month', 0)
        start_day = runperiod.get('begin_day_of_month', 0)
        start_year = runperiod.get('begin_year', YEAR)
        end_month = runperiod.get('end_month', 0)
        end_day = runperiod.get('end_day_of_month', 0)
        end_year = runperiod.get('end_year', YEAR)

        start_weekday = WEEKDAY_ENCODING[runperiod['day_of_week_for_start_day'].lower()]

        n_steps_per_hour = list(self.building['Timestep'].values())[0][
            'number_of_timesteps_per_hour'
        ]

        return {
            'start_day': start_day,
            'start_month': start_month,
            'start_year': start_year,
            'end_day': end_day,
            'end_month': end_month,
            'end_year': end_year,
            'start_weekday': start_weekday,
            'n_steps_per_hour': n_steps_per_hour,
        }

    def get_runperiod_len(self) -> float:
        """Return the length of ``runperiod``, from 00:00 of the start day to 24:00 of the end day.

        Returns:
            float: Run period length in seconds.
        """
        return get_delta_seconds(
            self.runperiod['start_year'],
            self.runperiod['start_month'],
            self.runperiod['start_day'],
            self.runperiod['end_year'],
            self.runperiod['end_month'],
            self.runperiod['end_day'],
        )

    # ------------------------------ Output folders ------------------------------- #

    def _set_workspace_dir(self, env_name: str) -> str:
        """Create the next free ``<env_name>-res<N>`` workspace folder under ``OUTPUT_DIR``.

        Args:
            env_name (str): Environment name, used as folder prefix.

        Returns:
            str: Path of the created workspace folder.
        """
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        lock_file = os.path.join(OUTPUT_DIR, '.lock')

        # File lock so that parallel processes do not pick the same folder number
        with open(lock_file, 'w') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                workspace_path = self._get_working_folder(
                    directory_path=OUTPUT_DIR, base_name=f'{env_name}-res'
                )
                os.makedirs(workspace_path)

            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

        self.workspace_path = workspace_path

        self.logger.info(f'Workspace: {workspace_path}')

        return workspace_path

    def _get_working_folder(
        self, directory_path: str, base_name: str = 'sinergym-run'
    ) -> str:
        """Return the path ``<directory_path>/<base_name><N>``, N being the highest existing + 1.

        Creates ``directory_path`` if needed; the returned folder itself is not created.

        Args:
            directory_path (str): Parent folder.
            base_name (str): Folder name prefix. Defaults to 'sinergym-run'.

        Returns:
            str: Path of the next numbered folder.
        """
        os.makedirs(directory_path, exist_ok=True)

        pattern = re.compile(rf'^{re.escape(base_name)}(\d+)$')

        existing_numbers = [
            int(match.group(1))
            for folder in os.listdir(directory_path)
            if (match := pattern.match(folder))
            and os.path.isdir(os.path.join(directory_path, folder))
        ]

        execution_id = max(existing_numbers, default=0) + 1

        working_dir = os.path.join(directory_path, f'{base_name}{execution_id}')

        return working_dir

    def set_episode_working_dir(self) -> str:
        """Create the next ``episode-<N>`` folder in the workspace and set it as ``episode_path``.

        Only the last ``max_ep_store`` episode folders are kept.

        Returns:
            str: Path of the created episode folder.
        """
        episode_path = self._get_working_folder(
            directory_path=self.workspace_path, base_name='episode-'
        )
        os.makedirs(episode_path)
        self.episode_path = episode_path

        self._rm_past_history_dir(episode_path, 'episode-')

        self.logger.debug(f'Episode directory: {episode_path}')
        return episode_path

    def _rm_past_history_dir(self, episode_path: str, base_name: str) -> None:
        """Delete the episode folder numbered ``max_ep_store`` below the current one, if any.

        With ``max_ep_store`` < 1 no folder is deleted.

        Args:
            episode_path (str): Path of the current episode folder.
            base_name (str): Episode folder prefix, followed by the episode number.

        Raises:
            ValueError: If the episode number cannot be read from ``episode_path``.
        """
        match = re.search(rf"{re.escape(base_name)}(\d+)$", episode_path)
        if not match:
            msg = f'Could not extract episode ID from: {episode_path}'
            self.logger.error(msg)
            raise ValueError(msg)

        rm_dir_id = int(match.group(1)) - self.max_ep_store
        if self.max_ep_store < 1 or rm_dir_id <= 0:
            return

        rm_dir_full_name = os.path.join(
            os.path.dirname(episode_path), f"{base_name}{rm_dir_id}"
        )

        if os.path.exists(rm_dir_full_name) and os.path.isdir(rm_dir_full_name):
            rmtree(rm_dir_full_name)
            self.logger.debug(f"Deleted old episode directory: {rm_dir_full_name}")
        else:
            self.logger.warning(
                f"No old episode directory found to delete: {rm_dir_full_name}"
            )

    # ---------------------------- Configuration check ---------------------------- #

    def _check_eplus_config(self) -> None:
        """Check that the weather files exist and that ``building_config`` values are valid.

        Unknown ``building_config`` keys are logged and ignored.

        Raises:
            FileNotFoundError: If a weather file does not exist.
            TypeError: If ``runperiod`` is not a tuple or list.
            ValueError: If ``timesteps_per_hour`` is lower than 1 or ``runperiod`` does not have
                6 elements.
        """

        for w_file in self.weather_files:
            w_path = os.path.join(self.pkg_data_path, 'weather', w_file)
            if not os.path.isfile(w_path):
                msg = f'Weather files: {w_file} is not a weather file available in sinergym-lite.'
                self.logger.critical(msg)
                raise FileNotFoundError(msg)

        if self.building_config is not None:
            for config_key in self.building_config.keys():
                if config_key == 'timesteps_per_hour':
                    if self.building_config[config_key] < 1:
                        msg = (
                            'Building configuration: timesteps_per_hour must be a positive '
                            f'int value, got {self.building_config[config_key]}.'
                        )
                        self.logger.critical(msg)
                        raise ValueError(msg)
                elif config_key == 'runperiod':
                    if not isinstance(self.building_config[config_key], (tuple, list)):
                        msg = (
                            'Building configuration: runperiod must be a tuple or list, got '
                            f'{type(self.building_config[config_key])}.'
                        )
                        self.logger.critical(msg)
                        raise TypeError(msg)
                    if len(self.building_config[config_key]) != 6:
                        msg = 'Building configuration: runperiod must have 6 elements.'
                        self.logger.critical(msg)
                        raise ValueError(msg)
                else:
                    self.logger.warning(
                        f'Unknown building configuration key {config_key!r}, ignored.'
                    )

    # -------------------------------- Properties --------------------------------- #

    @property  # pragma: no cover
    def building_path(self) -> str:
        """Path of the source epJSON building file.

        Returns:
            str: Path of the epJSON file given to the constructor (or found in the package
            ``data/buildings`` folder).
        """
        return self._json_path

    @property  # pragma: no cover
    def weather_path(self) -> str:
        """Path of the current EPW weather file.

        Returns:
            str: Path of the EPW file drawn for the current episode (without noise).
        """
        return self._weather_path

    @property  # pragma: no cover
    def ddy_path(self) -> Optional[str]:
        """Path of the DDY file of the current weather.

        Returns:
            Optional[str]: Path of the DDY file next to the current EPW file.
        """
        return self._ddy_path

    @property  # pragma: no cover
    def idd_path(self) -> Optional[str]:
        """Path of the EnergyPlus IDD file.

        Returns:
            Optional[str]: Path of ``Energy+.idd`` in the ``EPLUS_PATH`` folder.
        """
        return self._idd
