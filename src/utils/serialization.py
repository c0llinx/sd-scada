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

"""JSON and MessagePack serialization with rich type support.

Handles NumPy scalars/arrays, dataclasses, enums, and datetime objects
transparently so that simulation results can be persisted and restored
without manual type conversion.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import os
from datetime import datetime, date
from typing import Any

import numpy as np

# MessagePack is optional; fall back to JSON-based byte encoding.
try:
    import msgpack  # type: ignore[import-untyped]
    _HAS_MSGPACK = True
except ImportError:
    _HAS_MSGPACK = False


# ---------------------------------------------------------------------------
# Custom JSON encoder
# ---------------------------------------------------------------------------

class _SDScadaEncoder(json.JSONEncoder):
    """JSON encoder that handles NumPy types, dataclasses, enums, and datetimes.

    Type dispatch order:

    1. **numpy.ndarray** -- converted to a Python list.
    2. **numpy integer types** -- converted to ``int``.
    3. **numpy floating types** -- converted to ``float``.
    4. **numpy bool\_** -- converted to ``bool``.
    5. **dataclass instances** -- converted via ``dataclasses.asdict``.
    6. **enum members** -- converted to their ``.value``.
    7. **datetime / date** -- converted to ISO-8601 string.
    8. **set / frozenset** -- converted to a sorted list.
    9. Everything else delegates to the default :class:`json.JSONEncoder`.
    """

    def default(self, obj: Any) -> Any:  # noqa: D401
        # numpy array
        if isinstance(obj, np.ndarray):
            return obj.tolist()

        # numpy scalar integers
        if isinstance(obj, (np.integer,)):
            return int(obj)

        # numpy scalar floats
        if isinstance(obj, (np.floating,)):
            return float(obj)

        # numpy bool
        if isinstance(obj, (np.bool_,)):
            return bool(obj)

        # dataclass
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return dataclasses.asdict(obj)

        # enum
        if isinstance(obj, enum.Enum):
            return obj.value

        # datetime / date
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()

        # set / frozenset
        if isinstance(obj, (set, frozenset)):
            return sorted(obj, key=str)

        return super().default(obj)


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------

def to_json(obj: Any, indent: int = 2) -> str:
    """Serialize *obj* to a JSON string.

    Uses :class:`_SDScadaEncoder` for extended type support (numpy arrays,
    dataclasses, enums, datetime objects).

    Parameters
    ----------
    obj:
        Any JSON-serializable object or one of the supported extended types.
    indent:
        Number of spaces for pretty-printing.  Set to ``None`` for compact
        output.

    Returns
    -------
    str:
        JSON string.

    Examples
    --------
    >>> to_json({"values": np.array([1, 2, 3])})
    '{\\n  "values": [\\n    1,\\n    2,\\n    3\\n  ]\\n}'
    """
    return json.dumps(obj, cls=_SDScadaEncoder, indent=indent, ensure_ascii=False)


def from_json(s: str) -> Any:
    """Deserialize a JSON string to a Python object.

    Parameters
    ----------
    s:
        JSON string.

    Returns
    -------
    Any:
        Deserialized Python object (dicts, lists, scalars).

    Examples
    --------
    >>> from_json('{"a": 1}')
    {'a': 1}
    """
    return json.loads(s)


def save_json(obj: Any, path: str, indent: int = 2) -> None:
    """Serialize *obj* and write it to a JSON file.

    Parent directories are created automatically if they do not exist.

    Parameters
    ----------
    obj:
        Object to serialize (same rules as :func:`to_json`).
    path:
        Filesystem path for the output file.
    indent:
        Number of spaces for pretty-printing.

    Examples
    --------
    >>> save_json({"key": "value"}, "/tmp/test_sd_scada.json")
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, cls=_SDScadaEncoder, indent=indent, ensure_ascii=False)
        fh.write("\n")


def load_json(path: str) -> Any:
    """Load and deserialize a JSON file.

    Parameters
    ----------
    path:
        Filesystem path to the JSON file.

    Returns
    -------
    Any:
        Deserialized Python object.

    Raises
    ------
    FileNotFoundError:
        If *path* does not exist.

    Examples
    --------
    >>> save_json({"k": 1}, "/tmp/test_sd_scada.json")
    >>> load_json("/tmp/test_sd_scada.json")
    {'k': 1}
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# MessagePack API (with JSON fallback)
# ---------------------------------------------------------------------------

def _prepare_for_msgpack(obj: Any) -> Any:
    """Recursively convert an object tree into msgpack-friendly types.

    NumPy arrays become lists, numpy scalars become Python scalars,
    dataclasses become dicts, enums become their values, and datetimes
    become ISO-format strings.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _prepare_for_msgpack(dataclasses.asdict(obj))
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    if isinstance(obj, dict):
        return {k: _prepare_for_msgpack(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_prepare_for_msgpack(item) for item in obj]
    return obj


def to_msgpack(obj: Any) -> bytes:
    """Serialize *obj* to MessagePack bytes.

    Falls back to JSON-encoded UTF-8 bytes if the ``msgpack`` package is not
    installed.

    Parameters
    ----------
    obj:
        Object to serialize.

    Returns
    -------
    bytes:
        MessagePack or JSON bytes.

    Examples
    --------
    >>> data = to_msgpack({"a": 1})
    >>> isinstance(data, bytes)
    True
    """
    prepared = _prepare_for_msgpack(obj)
    if _HAS_MSGPACK:
        return msgpack.packb(prepared, use_bin_type=True)
    # Fallback: JSON bytes
    return json.dumps(prepared, cls=_SDScadaEncoder, ensure_ascii=False).encode("utf-8")


def from_msgpack(data: bytes) -> Any:
    """Deserialize MessagePack bytes to a Python object.

    Falls back to JSON decoding if the ``msgpack`` package is not installed.

    Parameters
    ----------
    data:
        MessagePack or JSON bytes.

    Returns
    -------
    Any:
        Deserialized Python object.

    Examples
    --------
    >>> from_msgpack(to_msgpack({"b": 2}))
    {'b': 2}
    """
    if _HAS_MSGPACK:
        return msgpack.unpackb(data, raw=False)
    return json.loads(data.decode("utf-8"))
