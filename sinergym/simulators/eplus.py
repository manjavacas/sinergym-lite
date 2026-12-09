"""EnergyPlus simulator that runs an episode through the pyenergyplus API in a background thread.

Observations, actions and context values are exchanged with the Gymnasium environment via queues.
"""

import sys
import threading
from ctypes import c_void_p
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Dict, List, Optional, Tuple

from pyenergyplus import runtime as eplus_runtime
from pyenergyplus.api import EnergyPlusAPI
from tqdm import tqdm

from sinergym.utils.constants import LOG_SIM_LEVEL
from sinergym.utils.logger import TerminalLogger


class EnergyPlus(object):
    """Runs EnergyPlus episodes for a Gymnasium environment.

    Each call to ``start`` runs one episode in a daemon thread. Callbacks registered on the
    EnergyPlus state exchange data with the environment through queues at every zone timestep.
    """

    logger = TerminalLogger().getLogger(name='SIMULATOR', level=LOG_SIM_LEVEL)

    def __init__(
        self,
        name: str,
        obs_queue: Queue,
        info_queue: Queue,
        act_queue: Queue,
        context_queue: Queue,
        time_variables: List[str] = [],
        variables: Dict[str, Tuple[str, str]] = {},
        meters: Dict[str, str] = {},
        actuators: Dict[str, Tuple[str, str, str]] = {},
        context: Dict[str, Tuple[str, str, str]] = {},
    ):
        """Create the simulator; no EnergyPlus run is started until ``start`` is called.

        Args:
            name (str): Name of the environment using the simulator, also used as thread name.
            obs_queue (Queue): Queue where the simulator puts one observation dict per timestep
                (time variables, variables and meters, keyed by their custom names).
            info_queue (Queue): Queue where the simulator puts one info dict per timestep.
            act_queue (Queue): Queue where the environment puts each action: a sequence with one
                value per actuator, in the order of ``actuators``.
            context_queue (Queue): Queue where the environment puts context values: a sequence
                with one value per context actuator, in the order of ``context``.
            time_variables (List[str]): Names of ``api.exchange`` methods that take only the state
                (for example ``'month'`` or ``'hour'``), read at every timestep. Defaults to [].
            variables (Dict[str, Tuple[str, str]]): Output variables to observe: custom name ->
                (variable name, key value). Defaults to {}.
            meters (Dict[str, str]): Meters to observe: custom name -> meter name. Defaults to {}.
            actuators (Dict[str, Tuple[str, str, str]]): Actuators controlled by the agent:
                custom name -> (component type, control type, actuator key). Defaults to {}.
            context (Dict[str, Tuple[str, str, str]]): Actuators used as building context
                (configuration changed during the episode rather than control), with the same
                format as ``actuators``. Defaults to {}.
        """
        self.name = name

        self.obs_queue = obs_queue
        self.info_queue = info_queue
        self.act_queue = act_queue
        self.context_queue = context_queue

        # Receives True when EnergyPlus finishes warmup (see _warmup_complete)
        self.warmup_queue = Queue()
        self.warmup_complete = False

        self.api = EnergyPlusAPI()
        self.exchange = self.api.exchange

        # EnergyPlus handles, resolved once API data is available (see _init_handlers)
        self.var_handlers: Optional[Dict[str, int]] = None
        self.meter_handlers: Optional[Dict[str, int]] = None
        self.actuator_handlers: Optional[Dict[str, int]] = None
        self.context_handlers: Optional[Dict[str, int]] = None
        self.available_data: Optional[str] = None
        # Names of variables/meters/actuators that do not exist in the model
        self.handler_errors: List[str] = []

        self.time_variables = time_variables
        self.variables = variables
        self.meters = meters
        self.actuators = actuators
        self.context = context

        self.energyplus_thread: Optional[threading.Thread] = None
        self.energyplus_state: Optional[c_void_p] = None
        self.sim_results: Dict[str, Any] = {}
        self.initialized_handlers = False
        self.system_ready = False
        self.simulation_complete = False
        self.progress_bar = None
        self.episode = None
        # Callbacks registered by this simulator (see _release_callbacks)
        self._callback_refs: List[Any] = []

        self._building_path: Optional[str] = None
        self._weather_path: Optional[str] = None
        self._output_path: Optional[str] = None

        self.logger.debug('Energyplus simulator initialized.')

    # ----------------------------- Episode control ------------------------------ #

    def start(
        self, building_path: str, weather_path: str, output_path: str, episode: int
    ) -> None:
        """Start an episode: create an EnergyPlus state, register the callbacks and run it.

        EnergyPlus runs in a daemon thread and this method returns immediately; the
        environment then waits on ``warmup_queue`` and ``obs_queue``.

        Args:
            building_path (str): Path of the building model (epJSON) to simulate.
            weather_path (str): Path of the EPW weather file.
            output_path (str): Directory where EnergyPlus writes its output files.
            episode (int): Episode number, shown in the progress bar.
        """
        self.episode = episode

        self._building_path = building_path
        self._weather_path = weather_path
        self._output_path = output_path

        self.energyplus_state = self.api.state_manager.new_state()
        self.api.runtime.set_console_output_status(self.energyplus_state, False)

        self.progress_bar = None

        # pyenergyplus appends every registered callback to the module-level list
        # all_callbacks; the snapshot identifies the ones added below as this instance's.
        known_callbacks = {id(cb) for cb in eplus_runtime.all_callbacks}

        self.api.runtime.callback_progress(
            self.energyplus_state, self._progress_update  # type: ignore
        )
        self.api.runtime.callback_after_new_environment_warmup_complete(
            self.energyplus_state, self._warmup_complete  # type: ignore
        )
        # Callbacks on the same calling point run in registration order: the observation
        # is sent first, then the action is awaited and applied, then the context.
        self.api.runtime.callback_end_zone_timestep_after_zone_reporting(
            self.energyplus_state, self._collect_obs_and_info  # type: ignore
        )
        self.api.runtime.callback_end_zone_timestep_after_zone_reporting(
            self.energyplus_state, self._process_action  # type: ignore
        )
        self.api.runtime.callback_end_zone_timestep_after_zone_reporting(
            self.energyplus_state, self._process_context  # type: ignore
        )

        self._callback_refs = [
            cb for cb in eplus_runtime.all_callbacks if id(cb) not in known_callbacks
        ]

        def _run_energyplus(runtime, cmd_args, state, results):
            """Thread target: run EnergyPlus to the end and store its exit code in results."""
            self.logger.debug(f'Running EnergyPlus with args: {cmd_args}')
            results["exit_code"] = runtime.run_energyplus(state, cmd_args)
            self.simulation_complete = True

        self.energyplus_thread = threading.Thread(
            target=_run_energyplus,
            name=self.name,
            args=(
                self.api.runtime,
                self.make_eplus_args(),
                self.energyplus_state,
                self.sim_results,
            ),
            daemon=True,
        )

        self.energyplus_thread.start()
        self.logger.debug('Energyplus thread started.')

    def stop(self) -> None:
        """Stop the running episode, if any, and reset the simulator for the next one.

        Marks the simulation as complete (the callbacks then ask EnergyPlus to stop), joins
        the thread, empties the queues, releases this instance's callbacks, deletes the
        EnergyPlus state and resets the episode flags. The resolved handles are kept and
        reused in the next episode.
        """
        if self.energyplus_thread:
            if self.progress_bar is not None:
                self.progress_bar.close()
            self.simulation_complete = True
            # _process_action may be blocked on act_queue.get(): a dummy action lets the
            # thread reach the next callback, which stops the simulation.
            if self.act_queue.empty():
                self.act_queue.put([0] * len(self.actuators))
            self.energyplus_thread.join()
            self._flush_queues()
            self.energyplus_thread = None
            self._release_callbacks()
            if self.energyplus_state:
                self.api.state_manager.delete_state(self.energyplus_state)
                self.energyplus_state = None
            self.sim_results = {}
            self.warmup_complete = False
            self.initialized_handlers = False
            self.system_ready = False
            self.simulation_complete = False

            self.logger.debug('Energyplus thread stopped.')

    def failed(self) -> bool:
        """Whether EnergyPlus finished with an error.

        Returns:
            bool: True if the exit code is positive; False while running or after success.
        """
        return self.sim_results.get("exit_code", -1) > 0

    def make_eplus_args(self) -> List[str]:
        """Build the EnergyPlus command-line arguments for the current episode.

        Returns:
            List[str]: ``['-w', weather_path, '-d', output_path, building_path]``.
        """
        return ['-w', self._weather_path, '-d', self._output_path, self._building_path]  # type: ignore

    # --------------------------- EnergyPlus callbacks --------------------------- #

    def _progress_update(self, percent: int) -> None:
        """Progress callback: update the tqdm bar with the percentage of the run completed.

        Calls before the system is ready are ignored, so the bar starts after warmup.

        Args:
            percent (int): Percentage completed, as reported by EnergyPlus.
        """
        if self.system_ready:

            if not self.progress_bar:
                self.progress_bar = tqdm(
                    total=100,
                    desc=f'Simulation Progress [Episode {self.episode}]',
                    ncols=100,
                    unit='%',
                    leave=True,
                    position=0,
                    ascii=False,
                    dynamic_ncols=True,
                    file=sys.stdout,
                )

            percent = percent + 1 if percent < 100 else percent
            self.progress_bar.update(percent - self.progress_bar.n)
            self.progress_bar.set_postfix_str(f'{percent}% completed')
            self.progress_bar.refresh()

    def _warmup_complete(self, state: Any) -> None:
        """Callback run after the warmup of each simulation environment: signal warmup_queue.

        Args:
            state (Any): EnergyPlus state (unused).
        """
        self.warmup_complete = True
        self.warmup_queue.put(True)
        self.logger.debug('Warmup process has been completed successfully.')

    def _init_system(self, state_argument: c_void_p) -> None:
        """Set ``system_ready`` once the handles are initialized and warmup is over.

        Called by the timestep callbacks until the system is ready; before that they do not
        exchange data with the environment.

        Args:
            state_argument (c_void_p): EnergyPlus state.
        """
        if not self.system_ready:
            self._init_handlers(state_argument)
            self.system_ready = (
                self.initialized_handlers
                and not self.exchange.warmup_flag(state_argument)
            )
            if self.system_ready:
                self.logger.info('System is ready.')

    def _init_handlers(self, state_argument: c_void_p) -> None:
        """Resolve the variable, meter, actuator and context handles once API data is ready.

        Handles are resolved only if they are not set yet, so later episodes reuse them. The
        list of available API data is written to ``data_available.txt`` in the environment
        workspace (two levels above the output path). If a name does not exist in the model,
        its specification is stored in ``handler_errors`` and the simulation is stopped.

        Args:
            state_argument (c_void_p): EnergyPlus state.
        """
        # Invalid names were found: the simulation is being stopped
        if self.handler_errors:
            return
        if (
            self.exchange.api_data_fully_ready(state_argument)
            and not self.initialized_handlers
        ):

            if (
                self.var_handlers is None
                or self.meter_handlers is None
                or self.actuator_handlers is None
            ):
                self.var_handlers = {
                    key: self.exchange.get_variable_handle(state_argument, *var)
                    for key, var in self.variables.items()
                }

                self.meter_handlers = {
                    key: self.exchange.get_meter_handle(state_argument, meter)
                    for key, meter in self.meters.items()
                }

                self.actuator_handlers = {
                    key: self.exchange.get_actuator_handle(state_argument, *actuator)
                    for key, actuator in self.actuators.items()
                }

                self.context_handlers = {
                    key: self.exchange.get_actuator_handle(state_argument, *context)
                    for key, context in self.context.items()
                }

                self.available_data = self.exchange.list_available_api_data_csv(
                    state_argument
                ).decode('utf-8')

                if self._output_path:
                    parent_dir = (
                        Path(self._output_path).parent.parent.absolute().__str__()
                    )
                else:
                    self.logger.error(
                        'Output path is not set, data_available.txt will not be written'
                    )
                    return
                data = self.available_data.splitlines()
                with open(parent_dir + '/data_available.txt', "w") as txt_file:
                    txt_file.writelines([line + '\n' for line in data])

                # An invalid handle (-1) would silently return zeros, so the simulation is
                # stopped and the environment raises an error (see EplusEnv._wait_simulator).
                self.handler_errors = [
                    f'{kind} {name} {spec}'
                    for kind, handlers, specs in [
                        ('variable', self.var_handlers, self.variables),
                        ('meter', self.meter_handlers, self.meters),
                        ('actuator', self.actuator_handlers, self.actuators),
                        ('context', self.context_handlers, self.context),
                    ]
                    for name, handle_value in handlers.items()
                    if handle_value < 0
                    for spec in [specs[name]]
                ]
                if self.handler_errors:
                    for error in self.handler_errors:
                        self.logger.error(
                            f'Not available in the building model: {error}. '
                            'Check the names in <env-path>/data_available.txt'
                        )
                    self.api.runtime.stop_simulation(state_argument)
                    return

                self.logger.info('handlers initialized.')

            self.logger.info('handlers are ready.')
            self.initialized_handlers = True

    def _collect_obs_and_info(self, state_argument: c_void_p) -> None:
        """Callback at the end of each zone timestep: put the observation and info dicts.

        Puts the current time variables, variables and meters in ``obs_queue`` and the date
        and elapsed time in ``info_queue``. Once the episode is marked complete it only asks
        EnergyPlus to stop, so the thread can finish without using the queues.

        Args:
            state_argument (c_void_p): EnergyPlus state.
        """
        if self.simulation_complete:
            self.api.runtime.stop_simulation(state_argument)
            return
        self._init_system(state_argument)
        if not self.system_ready:
            return

        self.next_obs = {
            # Time variables are api.exchange methods called by name with the state
            **{
                t_variable: getattr(self.exchange, t_variable)(state_argument)
                for t_variable in self.time_variables
            },
            **{
                key: self.exchange.get_variable_value(state_argument, handle)
                for key, handle in self.var_handlers.items()  # type: ignore
            },
            **{
                key: self.exchange.get_meter_value(state_argument, handle)
                for key, handle in self.meter_handlers.items()  # type: ignore
            },
        }

        self.next_info = {
            'time_elapsed(hours)': self.exchange.current_sim_time(state_argument),
            'month': self.exchange.month(state_argument),
            'day': self.exchange.day_of_month(state_argument),
            'hour': self.exchange.hour(state_argument),
            'is_raining': self.exchange.is_raining(state_argument),
        }

        self.obs_queue.put(self.next_obs)
        self.info_queue.put(self.next_info)

    def _process_action(self, state_argument: c_void_p) -> None:
        """Callback at the end of each zone timestep: wait for an action and apply it.

        Blocks the EnergyPlus thread on ``act_queue`` until the environment sends the next
        action, then writes its values to the actuators in the order of ``actuators``.

        Args:
            state_argument (c_void_p): EnergyPlus state.
        """
        if self.simulation_complete:
            self.api.runtime.stop_simulation(state_argument)
            return
        self._init_system(state_argument)
        if not self.system_ready:
            return
        next_action = self.act_queue.get()
        # The action may be the dummy one put by stop() to unblock this thread
        if not self.simulation_complete:
            for i, (_, act_handle) in enumerate(
                self.actuator_handlers.items()
            ):  # type: ignore
                self.exchange.set_actuator_value(
                    state=state_argument,
                    actuator_handle=act_handle,
                    actuator_value=next_action[i],
                )

    def _process_context(self, state_argument: c_void_p) -> None:
        """Callback at the end of each zone timestep: apply pending context values, if any.

        Reads ``context_queue`` without blocking and writes the values to the context
        actuators in the order of ``context``; nothing is written when the queue is empty.

        Args:
            state_argument (c_void_p): EnergyPlus state.
        """
        if self.simulation_complete:
            self.api.runtime.stop_simulation(state_argument)
            return
        self._init_system(state_argument)
        if not self.system_ready:
            return
        try:
            next_context = self.context_queue.get(block=False)
            if not self.simulation_complete:
                for i, (_, context_handle) in enumerate(
                    self.context_handlers.items()
                ):  # type: ignore
                    self.exchange.set_actuator_value(
                        state=state_argument,
                        actuator_handle=context_handle,
                        actuator_value=next_context[i],
                    )
        except Empty:
            pass

    # --------------------------------- Cleanup ---------------------------------- #

    def _flush_queues(self) -> None:
        """Empty the observation, action, info, context and warmup queues."""
        for q in [
            self.obs_queue,
            self.act_queue,
            self.info_queue,
            self.context_queue,
            self.warmup_queue,
        ]:
            while not q.empty():
                q.get()
        self.logger.debug('Simulator queues emptied.')

    def _release_callbacks(self) -> None:
        """Remove the callbacks registered by this instance from pyenergyplus' global list.

        pyenergyplus keeps every registered callback in a module-level list so that it is not
        garbage collected while EnergyPlus can call it. ``api.runtime.clear_callbacks()``
        empties the whole list, which also frees the callbacks of other simulations running
        in the same process (for example an evaluation environment next to the training
        one): their EnergyPlus would then call freed memory and hang or crash. Call only
        after the EnergyPlus thread of this instance has finished.
        """
        mine = {id(cb) for cb in self._callback_refs}
        eplus_runtime.all_callbacks[:] = [
            cb for cb in eplus_runtime.all_callbacks if id(cb) not in mine
        ]
        self._callback_refs = []

    # -------------------------------- Properties -------------------------------- #

    @property
    def is_running(self) -> bool:
        """Whether an episode has been started and not stopped (its thread may have ended)."""
        return self.energyplus_thread is not None

    @property
    def thread_alive(self) -> bool:
        """Whether the EnergyPlus simulation thread is still executing."""
        return self.energyplus_thread is not None and self.energyplus_thread.is_alive()
