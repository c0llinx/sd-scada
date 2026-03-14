# Copyright 2024 SD-SCADA Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Structured JSON logging with coloured console output for SD-SCADA."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Optional


# ---------------------------------------------------------------------------
# ANSI colour codes for console output
# ---------------------------------------------------------------------------

_RESET = "\033[0m"
_COLORS = {
    "DEBUG": "\033[36m",      # cyan
    "INFO": "\033[32m",       # green
    "WARNING": "\033[33m",    # yellow
    "ERROR": "\033[31m",      # red
    "CRITICAL": "\033[1;31m", # bold red
}


# ---------------------------------------------------------------------------
# Custom formatters
# ---------------------------------------------------------------------------

class JSONFormatter(logging.Formatter):
    """Emit each log record as a single JSON line.

    Output fields: ``timestamp``, ``level``, ``module``, ``message``, and any
    extra key/value pairs attached to the record via the ``extra`` dict.
    """

    # Keys that belong to the standard LogRecord and should *not* be forwarded
    # as extra fields.
    _BUILTIN_ATTRS = frozenset({
        "args", "created", "exc_info", "exc_text", "filename", "funcName",
        "levelname", "levelno", "lineno", "message", "module", "msecs", "msg",
        "name", "pathname", "process", "processName", "relativeCreated",
        "stack_info", "thread", "threadName", "taskName",
    })

    def format(self, record: logging.LogRecord) -> str:
        """Return a JSON-encoded string for *record*."""
        # Let the base class interpolate the message string.
        record.message = record.getMessage()

        log_entry = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "module": record.module,
            "message": record.message,
        }

        # Attach extra fields (anything the caller passed via `extra={...}`).
        for key, value in record.__dict__.items():
            if key not in self._BUILTIN_ATTRS and not key.startswith("_"):
                try:
                    json.dumps(value)  # ensure serialisable
                    log_entry[key] = value
                except (TypeError, ValueError):
                    log_entry[key] = str(value)

        # Include exception info if present.
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            log_entry["exception"] = record.exc_text

        return json.dumps(log_entry, ensure_ascii=False)


class ColoredConsoleFormatter(logging.Formatter):
    """Simple single-line formatter with ANSI colours for the level name."""

    FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

    def __init__(self) -> None:
        super().__init__(fmt=self.FMT, datefmt="%Y-%m-%d %H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        color = _COLORS.get(record.levelname, _RESET)
        record.levelname = f"{color}{record.levelname}{_RESET}"
        return super().format(record)


# ---------------------------------------------------------------------------
# Component filter
# ---------------------------------------------------------------------------

class ComponentFilter(logging.Filter):
    """Allow or suppress log records based on the logger *name* prefix.

    This is useful to restrict a handler so that it only processes records
    originating from a specific subsystem (e.g. ``"scheduler"`` or
    ``"network"``).

    Parameters
    ----------
    component:
        The logger-name prefix to accept.  Records whose logger name starts
        with this string (case-sensitive) are allowed through; all others
        are filtered out.
    """

    def __init__(self, component: str) -> None:
        super().__init__()
        self.component = component

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name.startswith(self.component)


# ---------------------------------------------------------------------------
# Public setup function
# ---------------------------------------------------------------------------

def setup_logging(
    log_dir: str,
    experiment_name: str,
    level: str = "INFO",
    component: Optional[str] = None,
) -> logging.Logger:
    """Configure and return the root ``sd_scada`` logger.

    * A **JSON file handler** writes structured logs to
      ``<log_dir>/<experiment_name>.jsonl``.
    * A **coloured console handler** writes human-readable lines to *stderr*.
    * Both handlers are set to the requested *level*.

    Calling this function multiple times with the same *experiment_name* is
    safe; duplicate handlers are not added.

    Parameters
    ----------
    log_dir:
        Directory in which to store the log file.  Created if it does not
        exist.
    experiment_name:
        Base name for the log file (without extension).
    level:
        Log-level string (``"DEBUG"``, ``"INFO"``, ``"WARNING"``, etc.).
    component:
        If provided, attach a :class:`ComponentFilter` to the file handler so
        that only records from loggers whose name starts with *component* are
        written to disk.

    Returns
    -------
    logging.Logger:
        The configured ``sd_scada`` logger.  Callers should use
        ``logger.getChild("subsystem")`` to create per-module loggers that
        inherit this configuration.
    """
    logger = logging.getLogger("sd_scada")

    # Resolve the numeric level.
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # Avoid adding duplicate handlers on repeated calls.
    handler_names = {getattr(h, "_sd_scada_id", None) for h in logger.handlers}
    file_id = f"file:{experiment_name}"
    console_id = "console"

    # --- File handler (JSON lines) ----------------------------------------
    if file_id not in handler_names:
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f"{experiment_name}.jsonl")
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(JSONFormatter())
        file_handler._sd_scada_id = file_id  # type: ignore[attr-defined]

        if component is not None:
            file_handler.addFilter(ComponentFilter(component))

        logger.addHandler(file_handler)

    # --- Console handler (coloured) ----------------------------------------
    if console_id not in handler_names:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(ColoredConsoleFormatter())
        console_handler._sd_scada_id = console_id  # type: ignore[attr-defined]
        logger.addHandler(console_handler)

    # Prevent messages from propagating to the root logger (avoids duplicates
    # when other libraries configure the root).
    logger.propagate = False

    return logger
