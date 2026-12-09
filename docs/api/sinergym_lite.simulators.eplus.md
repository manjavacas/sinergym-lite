# sinergym_lite.simulators.eplus

EnergyPlus simulator that runs an episode through the pyenergyplus API in a background thread.

Observations, actions and context values are exchanged with the Gymnasium environment via queues.

Source: [sinergym_lite/simulators/eplus.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/simulators/eplus.py)

**Contents**

- [`EnergyPlus`](#energyplus)
  - [`start`](#energyplusstart)
  - [`stop`](#energyplusstop)
  - [`failed`](#energyplusfailed)
  - [`make_eplus_args`](#energyplusmake_eplus_args)
  - [`is_running`](#energyplusis_running)
  - [`thread_alive`](#energyplusthread_alive)

## Classes

### `EnergyPlus`

```python
class EnergyPlus(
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
)
```

Bases: `object`

Runs EnergyPlus episodes for a Gymnasium environment.

Each call to `start` runs one episode in a daemon thread. Callbacks registered on the
EnergyPlus state exchange data with the environment through queues at every zone timestep.

Create the simulator; no EnergyPlus run is started until `start` is called.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `name` | `str` | Name of the environment using the simulator, also used as thread name. |
| `obs_queue` | `Queue` | Queue where the simulator puts one observation dict per timestep (time variables, variables and meters, keyed by their custom names). |
| `info_queue` | `Queue` | Queue where the simulator puts one info dict per timestep. |
| `act_queue` | `Queue` | Queue where the environment puts each action: a sequence with one value per actuator, in the order of `actuators`. |
| `context_queue` | `Queue` | Queue where the environment puts context values: a sequence with one value per context actuator, in the order of `context`. |
| `time_variables` | `List[str]` | Names of `api.exchange` methods that take only the state (for example `'month'` or `'hour'`), read at every timestep. Defaults to []. |
| `variables` | `Dict[str, Tuple[str, str]]` | Output variables to observe: custom name -> (variable name, key value). Defaults to {}. |
| `meters` | `Dict[str, str]` | Meters to observe: custom name -> meter name. Defaults to {}. |
| `actuators` | `Dict[str, Tuple[str, str, str]]` | Actuators controlled by the agent: custom name -> (component type, control type, actuator key). Defaults to {}. |
| `context` | `Dict[str, Tuple[str, str, str]]` | Actuators used as building context (configuration changed during the episode rather than control), with the same format as `actuators`. Defaults to {}. |

#### `EnergyPlus.start`

```python
def start(building_path: str, weather_path: str, output_path: str) -> None
```

Start an episode: create an EnergyPlus state, register the callbacks and run it.

EnergyPlus runs in a daemon thread and this method returns immediately; the
environment then waits on `warmup_queue` and `obs_queue`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `building_path` | `str` | Path of the building model (epJSON) to simulate. |
| `weather_path` | `str` | Path of the EPW weather file. |
| `output_path` | `str` | Directory where EnergyPlus writes its output files. |

#### `EnergyPlus.stop`

```python
def stop() -> None
```

Stop the running episode, if any, and reset the simulator for the next one.

Marks the simulation as complete (the callbacks then ask EnergyPlus to stop), joins
the thread, empties the queues, releases this instance's callbacks, deletes the
EnergyPlus state and resets the episode flags. The resolved handles are kept and
reused in the next episode.

#### `EnergyPlus.failed`

```python
def failed() -> bool
```

Whether EnergyPlus finished with an error.

**Returns** `bool`: True if the exit code is positive; False while running or after success.

#### `EnergyPlus.make_eplus_args`

```python
def make_eplus_args() -> List[str]
```

Build the EnergyPlus command-line arguments for the current episode.

**Returns** `List[str]`: `['-w', weather_path, '-d', output_path, building_path]`.

#### `EnergyPlus.is_running`

```python
EnergyPlus.is_running  # property -> bool
```

Whether an episode has been started and not stopped.

**Returns** `bool`: True between `start` and `stop`, even if the EnergyPlus thread has already ended.

#### `EnergyPlus.thread_alive`

```python
EnergyPlus.thread_alive  # property -> bool
```

Whether the EnergyPlus simulation thread is still executing.

**Returns** `bool`: True if a thread was started and has not finished.
