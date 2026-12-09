"""Terminal output: coloured log messages, progress bars and console messages.

Colours are written only to terminals. ``NO_COLOR=1`` disables them and ``FORCE_COLOR=1``
enables them for any output (e.g. a file or a pipe).
"""

import logging
import os
import shutil
import sys
from typing import Any, Mapping, Optional, Sequence, TextIO, Union

from tqdm import tqdm

_CODES = {
    'bold': '1',
    'dim': '2',
    'red': '31',
    'green': '32',
    'yellow': '33',
    'blue': '34',
    'magenta': '35',
    'cyan': '36',
    'white': '97',
    'grey': '90',
    'bright_blue': '94',
    'bright_magenta': '95',
    'bright_cyan': '96',
    'on_red': '41',
}
_RESET = '\x1b[0m'

# Label and style of each logging level
LEVEL_STYLES = {
    logging.DEBUG: ('DEBUG', ('grey',)),
    logging.INFO: ('INFO', ('green', 'bold')),
    logging.WARNING: ('WARN', ('yellow', 'bold')),
    logging.ERROR: ('ERROR', ('red', 'bold')),
    logging.CRITICAL: ('CRIT', ('white', 'on_red', 'bold')),
}
# Style of the message text of each logging level (INFO: default terminal colour)
MESSAGE_STYLES = {
    logging.DEBUG: ('grey',),
    logging.WARNING: ('yellow',),
    logging.ERROR: ('red',),
    logging.CRITICAL: ('red', 'bold'),
}
# Style of the logger names of the package and the scripts (others: bold)
NAME_STYLES = {
    'ENVIRONMENT': ('magenta',),
    'SIMULATOR': ('cyan',),
    'MODEL': ('blue',),
    'REWARD': ('yellow',),
    'COMMON': ('grey',),
    'EVALUATION': ('green',),
    'TRAINING': ('bright_magenta',),
}
# Width of the logger name column of the log messages (characters)
NAME_WIDTH = 11


def colour_enabled(stream: Optional[TextIO] = None) -> bool:
    """Whether colours are written to a stream.

    Args:
        stream (Optional[TextIO]): Output stream. Defaults to the standard output.

    Returns:
        bool: False if ``NO_COLOR`` is set, True if ``FORCE_COLOR`` is set, otherwise whether
        the stream is a terminal.
    """
    if os.environ.get('NO_COLOR'):
        return False
    if os.environ.get('FORCE_COLOR'):
        return True
    stream = stream if stream is not None else sys.stdout
    return hasattr(stream, 'isatty') and stream.isatty()


def style(text: Any, *styles: str, stream: Optional[TextIO] = None) -> str:
    """Wrap a text in ANSI styles if colours are enabled.

    Args:
        text (Any): Text (converted with ``str``).
        *styles (str): Style names: ``bold``, ``dim``, colours (``red``, ``green``,
            ``yellow``, ``blue``, ``magenta``, ``cyan``, ``white``, ``grey``,
            ``bright_blue``, ``bright_magenta``, ``bright_cyan``) and ``on_red``.
        stream (Optional[TextIO]): Stream the text is written to. Defaults to the standard
            output.

    Returns:
        str: Styled text.
    """
    text = str(text)
    if not styles or not colour_enabled(stream):
        return text
    return f'\x1b[{";".join(_CODES[s] for s in styles)}m{text}{_RESET}'


# --------------------------------- Logging ---------------------------------- #


class ColourFormatter(logging.Formatter):
    """Formatter ``HH:MM:SS LEVEL NAME message``, coloured by level and logger name."""

    def __init__(self, stream: Optional[TextIO] = None):
        """Create the formatter.

        Args:
            stream (Optional[TextIO]): Stream the messages are written to, used to decide
                whether to write colours. Defaults to the standard output.
        """
        super().__init__()
        self.stream = stream

    def format(self, record: logging.LogRecord) -> str:
        """Format a record.

        Args:
            record (logging.LogRecord): Log record.

        Returns:
            str: Formatted message.
        """
        label, level_style = LEVEL_STYLES.get(record.levelno, (record.levelname, ()))
        message = record.getMessage()
        if record.exc_info:
            message = f'{message}\n{self.formatException(record.exc_info)}'
        return ' '.join([
            style(self.formatTime(record, '%H:%M:%S'), 'dim', stream=self.stream),
            style(f'{label:<5}', *level_style, stream=self.stream),
            style(f'{record.name:<{NAME_WIDTH}}', *NAME_STYLES.get(record.name, ('bold',)),
                  stream=self.stream),
            style(message, *MESSAGE_STYLES.get(record.levelno, ()), stream=self.stream),
        ])


class TqdmLoggingHandler(logging.StreamHandler):
    """Handler that writes through ``tqdm.write``, so that progress bars are not broken."""

    def emit(self, record: logging.LogRecord) -> None:
        """Write a record.

        Args:
            record (logging.LogRecord): Log record.
        """
        try:
            tqdm.write(self.format(record), file=self.stream)
            self.flush()
        except Exception:
            self.handleError(record)


class TerminalLogger:
    """Factory of the terminal loggers of the package and the scripts."""

    def getLogger(
        self,
        name: str,
        level: Union[str, int],
        formatter: Optional[logging.Formatter] = None,
    ) -> logging.Logger:
        """Create (or get) a logger that writes to the standard output.

        The handler and formatter are added only the first time a name is requested; later
        calls return the same logger with the new level.

        Args:
            name (str): Logger name, shown in each message.
            level (Union[str, int]): Logging level.
            formatter (Optional[logging.Formatter]): Message formatter. Defaults to
                :class:`ColourFormatter`.

        Returns:
            logging.Logger: The logger.
        """
        logger = logging.getLogger(name)
        if not logger.handlers:  # avoid duplicated messages when called several times
            handler = TqdmLoggingHandler(stream=sys.stdout)
            handler.setFormatter(formatter or ColourFormatter(sys.stdout))
            logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
        return logger


# ------------------------------- Progress bars ------------------------------- #


def progress_bar(total: float, description: str, colour: str = 'cyan', unit: str = '',
                 leave: bool = True) -> tqdm:
    """Progress bar ``description ━━━━━━──── 60% 00:12 < 00:08`` on the standard output.

    Args:
        total (float): Total of the progress.
        description (str): Text before the bar.
        colour (str): Colour of the completed part of the bar (a style name of
            :func:`style`). Defaults to ``cyan``.
        unit (str): Unit of the progress; if given, ``n/total unit`` is shown after the
            percentage. Defaults to ``''``.
        leave (bool): Keep the bar after it finishes. Defaults to True.

    Returns:
        tqdm: Progress bar, disabled if the standard output is not a terminal (unless
        ``FORCE_COLOR`` is set).
    """
    coloured = colour_enabled(sys.stdout)
    # Completed cells in colour and pending cells in grey (one escape sequence per cell)
    charset: Union[str, Sequence[str]] = (
        [f'\x1b[{_CODES["grey"]}m─', f'\x1b[{_CODES[colour]}m━'] if coloured else '─━'
    )
    count = ' ' + style('{n_fmt}/{total_fmt} ' + unit, 'dim') if unit else ''
    bar_format = (
        f'  {style("{desc}", "bold")} {{bar:36}}{_RESET if coloured else ""} '
        f'{style("{percentage:3.0f}%", "bold")}{count} '
        f'{style("{elapsed} < {remaining}", "dim")}'
    )
    return tqdm(
        total=total,
        desc=description,
        bar_format=bar_format,
        ascii=charset,  # type: ignore[arg-type]
        leave=leave,
        file=sys.stdout,
        dynamic_ncols=True,
        disable=not (sys.stdout.isatty() or os.environ.get('FORCE_COLOR')),
    )


# ------------------------------ Console messages ----------------------------- #


def console(text: str = '') -> None:
    """Write a line to the standard output without breaking the progress bars.

    Args:
        text (str): Line. Defaults to an empty line.
    """
    tqdm.write(text, file=sys.stdout)


def rule(title: str = '', colour: str = 'cyan') -> None:
    """Write a horizontal rule with an optional title: ``━━ title ━━━━━━━━``.

    Args:
        title (str): Title. Defaults to no title.
        colour (str): Colour of the rule. Defaults to ``cyan``.
    """
    width = min(shutil.get_terminal_size((100, 24)).columns, 100)
    if title:
        tail = '━' * max(3, width - len(title) - 4)
        console(f'{style("━━", colour)} {style(title, "bold")} {style(tail, colour)}')
    else:
        console(style('━' * width, colour))


def key_values(items: Mapping[str, Any], indent: int = 2) -> None:
    """Write aligned ``key  value`` lines with dimmed keys.

    Args:
        items (Mapping[str, Any]): Keys and values.
        indent (int): Indentation. Defaults to 2.
    """
    width = max((len(str(key)) for key in items), default=0)
    for key, value in items.items():
        console(f'{" " * indent}{style(f"{key:<{width}}", "dim")}  {value}')


def success(message: str) -> None:
    """Write a success message: ``✔ message``.

    Args:
        message (str): Message.
    """
    console(f'{style("✔", "green", "bold")} {message}')


def warning(message: str) -> None:
    """Write a warning message: ``! message``.

    Args:
        message (str): Message.
    """
    console(f'{style("!", "yellow", "bold")} {style(message, "yellow")}')


def table(rows: Sequence[Sequence[Any]], header: Optional[Sequence[Any]] = None,
          indent: int = 2) -> None:
    """Write a table to the standard output.

    Numbers are right-aligned (thousands separated by spaces), text is left-aligned and the
    first column is grey.

    Args:
        rows (Sequence[Sequence[Any]]): Cells of each row.
        header (Optional[Sequence[Any]]): Column titles, written in bold above a rule.
            Defaults to no header.
        indent (int): Indentation. Defaults to 2.
    """
    body = [[_cell(value) for value in row] for row in rows]
    head = [str(value) for value in header] if header is not None else None
    lines = ([head] if head else []) + body
    if not lines:
        return
    columns = max(len(line) for line in lines)
    widths = [max(len(line[j]) for line in lines if j < len(line)) for j in range(columns)]

    def render(cells: Sequence[str], styles: Sequence[Sequence[str]]) -> str:
        """Text of a row.

        Args:
            cells (Sequence[str]): Cell texts.
            styles (Sequence[Sequence[str]]): Styles of each cell (see :func:`style`).

        Returns:
            str: Padded and styled cells separated by two spaces.
        """
        parts = []
        for j, cell in enumerate(cells):
            text = cell.rjust(widths[j]) if _is_number(cell) else cell.ljust(widths[j])
            parts.append(style(text, *styles[j]) if styles[j] else text)
        return '  '.join(parts).rstrip()

    pad = ' ' * indent
    if head:
        console(pad + render(head, [('bold',)] * len(head)))
        console(pad + style('─' * (sum(widths) + 2 * (columns - 1)), 'dim'))
    for line in body:
        console(pad + render(line, [('grey',)] + [()] * (len(line) - 1)))


def _cell(value: Any) -> str:
    """Text of a table cell.

    Args:
        value (Any): Cell value.

    Returns:
        str: ``''`` for None; integers with thousands separated by spaces; floats with 3
        significant digits below 1 in absolute value, otherwise with up to 2 decimals and
        thousands separated by spaces; ``'-'`` for NaN; other values converted with ``str``.
    """
    if value is None:
        return ''
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f'{value:,}'.replace(',', ' ')
    if isinstance(value, float):
        if value != value:  # NaN
            return '-'
        if abs(value) < 1:
            return f'{value:.3g}'
        return f'{value:,.2f}'.rstrip('0').rstrip('.').replace(',', ' ')
    return str(value)


def _is_number(text: str) -> bool:
    """Whether a cell text is a number.

    Args:
        text (str): Cell text (thousands may be separated by spaces).

    Returns:
        bool: True if the text, without spaces, can be converted to ``float``.
    """
    try:
        float(text.replace(' ', ''))
        return True
    except ValueError:
        return False
