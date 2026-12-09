# sinergym_lite.utils.logger

Terminal output: coloured log messages, progress bars and console messages.

Colours are written only to terminals. `NO_COLOR=1` disables them and `FORCE_COLOR=1`
enables them for any output (e.g. a file or a pipe).

Source: [sinergym_lite/utils/logger.py](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/utils/logger.py)

**Contents**

- [Constants](#constants)
- [`ColourFormatter`](#colourformatter)
  - [`format`](#colourformatterformat)
- [`TqdmLoggingHandler`](#tqdmlogginghandler)
  - [`emit`](#tqdmlogginghandleremit)
- [`TerminalLogger`](#terminallogger)
  - [`getLogger`](#terminalloggergetlogger)
- [`colour_enabled`](#colour_enabled)
- [`style`](#style)
- [`progress_bar`](#progress_bar)
- [`console`](#console)
- [`rule`](#rule)
- [`key_values`](#key_values)
- [`success`](#success)
- [`warning`](#warning)
- [`table`](#table)

## Constants

| Name | Value | Description |
|---|---|---|
| `LEVEL_STYLES` |  | Label and style of each logging level |
| `MESSAGE_STYLES` |  | Style of the message text of each logging level (INFO: default terminal colour) |
| `NAME_STYLES` |  | Style of the logger names of the package and the scripts (others: bold) |
| `NAME_WIDTH` | `11` | Width of the logger name column of the log messages (characters) |

## Classes

### `ColourFormatter`

```python
class ColourFormatter(stream: Optional[TextIO] = None)
```

Bases: `logging.Formatter`

Formatter `HH:MM:SS LEVEL NAME message`, coloured by level and logger name.

Create the formatter.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `stream` | `Optional[TextIO]` | Stream the messages are written to, used to decide whether to write colours. Defaults to the standard output. |

#### `ColourFormatter.format`

```python
def format(record: logging.LogRecord) -> str
```

Format a record.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `record` | `logging.LogRecord` | Log record. |

**Returns** `str`: Formatted message.

### `TqdmLoggingHandler`

```python
class TqdmLoggingHandler
```

Bases: `logging.StreamHandler`

Handler that writes through `tqdm.write`, so that progress bars are not broken.

#### `TqdmLoggingHandler.emit`

```python
def emit(record: logging.LogRecord) -> None
```

Write a record.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `record` | `logging.LogRecord` | Log record. |

### `TerminalLogger`

```python
class TerminalLogger
```

Factory of the terminal loggers of the package and the scripts.

#### `TerminalLogger.getLogger`

```python
def getLogger(
    name: str,
    level: Union[str, int],
    formatter: Optional[logging.Formatter] = None,
) -> logging.Logger
```

Create (or get) a logger that writes to the standard output.

The handler and formatter are added only the first time a name is requested; later
calls return the same logger with the new level.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `name` | `str` | Logger name, shown in each message. |
| `level` | `Union[str, int]` | Logging level. |
| `formatter` | `Optional[logging.Formatter]` | Message formatter. Defaults to `ColourFormatter`. |

**Returns** `logging.Logger`: The logger.

## Functions

### `colour_enabled`

```python
def colour_enabled(stream: Optional[TextIO] = None) -> bool
```

Whether colours are written to a stream.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `stream` | `Optional[TextIO]` | Output stream. Defaults to the standard output. |

**Returns** `bool`: False if `NO_COLOR` is set, True if `FORCE_COLOR` is set, otherwise whether the stream is a terminal.

### `style`

```python
def style(text: Any, *styles: str, stream: Optional[TextIO] = None) -> str
```

Wrap a text in ANSI styles if colours are enabled.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `text` | `Any` | Text (converted with `str`). |
| `*styles` | `str` | Style names: `bold`, `dim`, colours (`red`, `green`, `yellow`, `blue`, `magenta`, `cyan`, `white`, `grey`, `bright_blue`, `bright_magenta`, `bright_cyan`) and `on_red`. |
| `stream` | `Optional[TextIO]` | Stream the text is written to. Defaults to the standard output. |

**Returns** `str`: Styled text.

### `progress_bar`

```python
def progress_bar(
    total: float,
    description: str,
    colour: str = 'cyan',
    unit: str = '',
    leave: bool = True,
) -> tqdm
```

Progress bar `description ━━━━━━──── 60% 00:12 < 00:08` on the standard output.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `total` | `float` | Total of the progress. |
| `description` | `str` | Text before the bar. |
| `colour` | `str` | Colour of the completed part of the bar (a style name of `style`). Defaults to `cyan`. |
| `unit` | `str` | Unit of the progress; if given, `n/total unit` is shown after the percentage. Defaults to `''`. |
| `leave` | `bool` | Keep the bar after it finishes. Defaults to True. |

**Returns** `tqdm`: Progress bar, disabled if the standard output is not a terminal (unless `FORCE_COLOR` is set).

### `console`

```python
def console(text: str = '') -> None
```

Write a line to the standard output without breaking the progress bars.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `text` | `str` | Line. Defaults to an empty line. |

### `rule`

```python
def rule(title: str = '', colour: str = 'cyan') -> None
```

Write a horizontal rule with an optional title: `━━ title ━━━━━━━━`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `title` | `str` | Title. Defaults to no title. |
| `colour` | `str` | Colour of the rule. Defaults to `cyan`. |

### `key_values`

```python
def key_values(items: Mapping[str, Any], indent: int = 2) -> None
```

Write aligned `key  value` lines with dimmed keys.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `items` | `Mapping[str, Any]` | Keys and values. |
| `indent` | `int` | Indentation. Defaults to 2. |

### `success`

```python
def success(message: str) -> None
```

Write a success message: `✔ message`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `message` | `str` | Message. |

### `warning`

```python
def warning(message: str) -> None
```

Write a warning message: `! message`.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `message` | `str` | Message. |

### `table`

```python
def table(
    rows: Sequence[Sequence[Any]],
    header: Optional[Sequence[Any]] = None,
    indent: int = 2,
) -> None
```

Write a table to the standard output.

Numbers are right-aligned (thousands separated by spaces), text is left-aligned and the
first column is grey.

**Arguments**

| Name | Type | Description |
|---|---|---|
| `rows` | `Sequence[Sequence[Any]]` | Cells of each row. |
| `header` | `Optional[Sequence[Any]]` | Column titles, written in bold above a rule. Defaults to no header. |
| `indent` | `int` | Indentation. Defaults to 2. |
