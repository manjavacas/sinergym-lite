"""Terminal logging with colours by level, compatible with tqdm progress bars."""

import logging
import sys
from typing import Union

from tqdm import tqdm

from sinergym.utils.constants import LOG_FORMAT


class CustomFormatter(logging.Formatter):
    """Formatter that colours the messages by level."""

    grey = '\x1b[38;20m'
    yellow = '\x1b[33;20m'
    red = '\x1b[31;20m'
    bold_red = '\x1b[31;1m'
    reset = '\x1b[0m'

    FORMATS = {
        logging.DEBUG: grey + LOG_FORMAT + reset,
        logging.INFO: grey + LOG_FORMAT + reset,
        logging.WARNING: yellow + LOG_FORMAT + reset,
        logging.ERROR: red + LOG_FORMAT + reset,
        logging.CRITICAL: bold_red + LOG_FORMAT + reset,
    }

    def format(self, record: logging.LogRecord) -> str:
        """Format a record with the colour of its level."""
        return logging.Formatter(self.FORMATS.get(record.levelno)).format(record)


class TqdmLoggingHandler(logging.StreamHandler):
    """Handler that writes through ``tqdm.write`` so that progress bars are not broken."""

    def emit(self, record: logging.LogRecord) -> None:
        """Write a record."""
        try:
            tqdm.write(self.format(record))
            self.flush()
        except Exception:
            self.handleError(record)


class TerminalLogger:
    """Factory of the terminal loggers used by the package."""

    def getLogger(
        self,
        name: str,
        level: Union[str, int],
        formatter: logging.Formatter = CustomFormatter(),
    ) -> logging.Logger:
        """Create (or get) a logger that writes to the standard output.

        Args:
            name (str): Logger name, shown in each message.
            level (Union[str, int]): Logging level.
            formatter (logging.Formatter): Message formatter. Defaults to CustomFormatter.

        Returns:
            logging.Logger: The logger.
        """
        logger = logging.getLogger(name)
        if not logger.handlers:  # avoid duplicated messages when called several times
            handler = TqdmLoggingHandler(stream=sys.stdout)
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
        return logger
