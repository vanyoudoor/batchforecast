"""Strict local UTF-8 CSV reader for standard three-column forecast tables."""

from __future__ import annotations

import csv
from datetime import datetime
from decimal import Decimal
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

_REQUIRED_COLUMNS = ("unique_id", "ds", "y")
_REQUIRED_SET = frozenset(_REQUIRED_COLUMNS)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_MAX_EXACT_FLOAT64_INT = 1 << 53
_UNIX_EPOCH_ORDINAL = 719163

_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_NONZERO_DIGIT_RE = re.compile(r"[1-9]")
_ISO_LIKE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}(?:$|[T ])")
_TZ_SUFFIX_RE = re.compile(r"(?:[Zz]|[+-][0-9]{2}:?[0-9]{2}|(?i:\bUTC\b))$")
_ISO_DT_RE = re.compile(
    r"^([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(?:\.([0-9]+))?)?)?$"
)


def _short_token(value: str, limit: int = 48) -> str:
    cleaned = "".join(ch if 32 <= ord(ch) < 127 or ch.isprintable() else "?" for ch in value)
    cleaned = cleaned.replace("\r", " ").replace("\n", " ")
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


def _file_label(target: Path) -> str:
    name = target.name
    return _short_token(name, 60) if name else "<csv>"


def _format_list(items: list[str], limit: int = 5) -> str:
    shown = [repr(_short_token(item, 32)) for item in items[:limit]]
    if len(items) > limit:
        shown.append(f"... (+{len(items) - limit} more)")
    return "[" + ", ".join(shown) + "]"


def _row_location(record: int, position: int, line: int) -> str:
    if line != record:
        return f"record {record} (line {line}, row position {position})"
    return f"record {record} (row position {position})"


def _row_context(
    file_name: str, field: str, record: int, position: int, line: int
) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "file": file_name,
        "field": field,
        "record": record,
        "position": position,
    }
    if line != record:
        ctx["line"] = line
    return ctx


def _validate_path(path: Any) -> Path:
    if isinstance(path, (bytes, bytearray)) or not isinstance(path, (str, os.PathLike)):
        from ._forecaster import ForecastError

        raise ForecastError(
            "invalid_option",
            "options",
            {"parameter": "path"},
            "path must be a str or pathlib.Path pointing to a local UTF-8 CSV file",
        )
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        from ._forecaster import ForecastError

        raise ForecastError(
            "invalid_option",
            "options",
            {"parameter": "path"},
            "path must be a non-empty file path without NUL bytes",
        )
    try:
        return Path(raw).expanduser()
    except RuntimeError as exc:
        from ._forecaster import ForecastError

        raise ForecastError(
            "invalid_path", "input", {"file": _file_label(Path(raw))},
            "cannot expand the home directory; use an absolute path",
        ) from exc


def _parse_int_ds(
    raw: str, file_name: str, record: int, position: int, line: int
) -> int:
    from ._forecaster import ForecastError

    ctx = _row_context(file_name, "ds", record, position, line)
    loc = _row_location(record, position, line)
    if not _INT_RE.fullmatch(raw):
        if _ISO_LIKE_RE.match(raw.strip()):
            raise ForecastError(
                "invalid_data",
                "input",
                ctx,
                f"ds in {file_name} at {loc} looks like a calendar date, "
                "but freq=1 expects integer period numbers; use a calendar freq "
                "(e.g. freq='D', 'h', 'ME', or 'W-MON'..'W-SUN')",
            )
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"ds in {file_name} at {loc} must be a strict base-10 integer for freq=1 "
            "(no blanks, spaces, decimals, or underscores)",
        )
    try:
        iv = int(raw)
    except ValueError as exc:
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"ds in {file_name} at {loc} exceeds int64 range",
        ) from exc
    if iv < _INT64_MIN or iv > _INT64_MAX:
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"ds in {file_name} at {loc} is outside int64 range",
        )
    return iv


def _parse_iso_us(
    raw: str, freq: str, file_name: str, record: int, position: int, line: int
) -> int:
    from ._forecaster import ForecastError

    ctx = _row_context(file_name, "ds", record, position, line)
    loc = _row_location(record, position, line)
    if not raw:
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"ds in {file_name} at {loc} cannot be empty",
        )
    if _INT_RE.fullmatch(raw):
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"ds in {file_name} at {loc} looks like an integer period, "
            f"but freq={freq!r} expects a timezone-naive ISO date or datetime; "
            "use freq=1 (or '1') for integer periods",
        )
    if _TZ_SUFFIX_RE.search(raw):
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"ds in {file_name} at {loc} must not include a timezone offset or suffix "
            f"for freq={freq!r}",
        )
    match = _ISO_DT_RE.fullmatch(raw)
    if match is None:
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"ds in {file_name} at {loc} is not a valid timezone-naive ISO date or "
            f"datetime for freq={freq!r} (expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)",
        )
    year = int(match.group(1))
    month = int(match.group(2))
    day = int(match.group(3))
    hour = int(match.group(4)) if match.group(4) is not None else 0
    minute = int(match.group(5)) if match.group(5) is not None else 0
    second = int(match.group(6)) if match.group(6) is not None else 0
    frac = match.group(7) or ""
    if len(frac) > 6 and _NONZERO_DIGIT_RE.search(frac[6:]):
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"ds in {file_name} at {loc} has non-zero sub-microsecond digits; "
            "timestamps are not rounded silently",
        )
    micro = int(frac[:6].ljust(6, "0")) if frac else 0
    try:
        dt = datetime(year, month, day, hour, minute, second, micro)
    except ValueError as exc:
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"ds in {file_name} at {loc} is not a valid calendar date or time",
        ) from exc
    days = dt.toordinal() - _UNIX_EPOCH_ORDINAL
    return (((days * 24 + hour) * 60 + minute) * 60 + second) * 1_000_000 + micro


def _parse_y(
    raw: str, file_name: str, record: int, position: int, line: int
) -> float:
    from ._forecaster import ForecastError

    ctx = _row_context(file_name, "y", record, position, line)
    loc = _row_location(record, position, line)
    if not _FLOAT_RE.fullmatch(raw):
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"y in {file_name} at {loc} must be a finite number "
            "(no blanks, spaces, commas, NaN, inf, booleans, or text)",
        )
    if _INT_RE.fullmatch(raw):
        try:
            iv = int(raw)
        except ValueError as exc:
            raise ForecastError(
                "invalid_data",
                "input",
                ctx,
                f"y in {file_name} at {loc} exceeds exact float64 integer range (+/-2^53)",
            ) from exc
        if iv < -_MAX_EXACT_FLOAT64_INT or iv > _MAX_EXACT_FLOAT64_INT:
            raise ForecastError(
                "invalid_data",
                "input",
                ctx,
                f"y in {file_name} at {loc} exceeds exact float64 integer range (+/-2^53)",
            )
        return float(raw)
    fv = float(raw)
    if not math.isfinite(fv):
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"y in {file_name} at {loc} overflows float64",
        )
    # Decimal/exponent notation must not bypass the integer precision guard.
    if abs(fv) >= _MAX_EXACT_FLOAT64_INT:
        exact = Decimal(raw)
        if exact.copy_abs() > _MAX_EXACT_FLOAT64_INT and exact == exact.to_integral_value():
            raise ForecastError(
                "invalid_data", "input", ctx,
                f"y in {file_name} at {loc} exceeds exact float64 integer range (+/-2^53)",
            )
    if fv == 0.0:
        mantissa = raw.split("e", 1)[0].split("E", 1)[0]
        if _NONZERO_DIGIT_RE.search(mantissa):
            raise ForecastError(
                "invalid_data",
                "input",
                ctx,
                f"y in {file_name} at {loc} underflows float64 to 0.0; "
                "values are not rounded to zero silently",
            )
    return fv


def _validate_header(header: list[str], file_name: str) -> tuple[int, int, int]:
    from ._forecaster import ForecastError

    ctx = {"file": file_name, "field": "header", "record": 1}
    seen: set[str] = set()
    duplicates: list[str] = []
    for col in header:
        if col in seen and col not in duplicates:
            duplicates.append(col)
        seen.add(col)
    if duplicates:
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"CSV header in {file_name} (record 1) has duplicate columns "
            f"{_format_list(duplicates)}",
        )
    missing = [c for c in _REQUIRED_COLUMNS if c not in seen]
    extra = [c for c in header if c not in _REQUIRED_SET]
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing {_format_list(missing)}")
        if extra:
            details.append(f"unexpected {_format_list(extra)}")
        whitespace_hint = ""
        if any(col.strip() != col and col.strip() in _REQUIRED_SET for col in extra):
            whitespace_hint = "; remove spaces around header names"
        raise ForecastError(
            "invalid_data",
            "input",
            ctx,
            f"CSV header in {file_name} (record 1) must have exact columns "
            f"{list(_REQUIRED_COLUMNS)!r}: {'; '.join(details)}{whitespace_hint}",
        )
    return header.index("unique_id"), header.index("ds"), header.index("y")


def read_csv_table(path: str | os.PathLike[str], *, freq: int | str) -> pd.DataFrame:
    """Read a UTF-8 (optional BOM) three-column CSV according to normalized ``freq``.

    Validates file access, UTF-8 decoding, CSV structure, header columns,
    non-empty content, verbatim string ``unique_id``, ``ds`` parsing for
    ``freq``, and finite numeric ``y``. Does NOT check continuity, duplicates,
    roster, cutoff, history length, or model constraints; those checks run in
    ``forecast``, ``backtest``, ``select_forecast``, and ``session`` so
    isolation and roster contracts are never bypassed.
    """
    from ._forecaster import ForecastError

    target = _validate_path(path)
    try:
        return _read_table(target, freq)
    except OSError as exc:
        raise ForecastError(
            "io_error", "input", {"file": _file_label(target)},
            "could not finish reading CSV; check the file and storage device",
        ) from exc


def _is_directory_safely(target: Path) -> bool:
    try:
        return target.is_dir()
    except OSError:
        return False


def _read_table(target: Path, freq: int | str) -> pd.DataFrame:
    from ._forecaster import ForecastError

    file_name = _file_label(target)

    try:
        fh = open(target, "r", encoding="utf-8-sig", newline="")
    except FileNotFoundError as exc:
        raise ForecastError(
            "file_not_found",
            "input",
            {"file": file_name},
            f"CSV file {file_name!r} was not found",
        ) from exc
    except (IsADirectoryError, NotADirectoryError) as exc:
        raise ForecastError(
            "invalid_path",
            "input",
            {"file": file_name},
            f"path {file_name!r} is not a regular CSV file",
        ) from exc
    except PermissionError as exc:
        if _is_directory_safely(target):
            raise ForecastError(
                "invalid_path",
                "input",
                {"file": file_name},
                f"path {file_name!r} is not a regular CSV file",
            ) from exc
        raise ForecastError(
            "permission_denied",
            "input",
            {"file": file_name},
            f"permission denied reading CSV file {file_name!r}",
        ) from exc
    except OSError as exc:
        detail = exc.strerror or type(exc).__name__
        raise ForecastError(
            "io_error",
            "input",
            {"file": file_name},
            f"cannot open CSV file {file_name!r}: {detail}",
        ) from exc

    ids: list[str] = []
    ds_values: list[int] = []
    ys: list[float] = []

    with fh:
        reader = csv.reader(fh, strict=True)
        try:
            header = next(reader, None)
        except UnicodeDecodeError as exc:
            raise ForecastError(
                "encoding_error",
                "input",
                {"file": file_name},
                f"CSV file {file_name!r} is not valid UTF-8",
            ) from exc
        except csv.Error as exc:
            raise ForecastError(
                "invalid_data",
                "input",
                {"file": file_name, "field": "csv", "record": 1, "line": reader.line_num},
                f"malformed CSV header in {file_name} at line {reader.line_num}: {exc}",
            ) from exc

        if header is None:
            raise ForecastError(
                "invalid_data",
                "input",
                {"file": file_name, "field": "df"},
                f"CSV file {file_name!r} is empty; expected header 'unique_id,ds,y' and data rows",
            )
        idx_uid, idx_ds, idx_y = _validate_header(header, file_name)

        record = 1
        while True:
            try:
                row = next(reader, None)
            except UnicodeDecodeError as exc:
                raise ForecastError(
                    "encoding_error",
                    "input",
                    {"file": file_name},
                    f"CSV file {file_name!r} is not valid UTF-8",
                ) from exc
            except csv.Error as exc:
                raise ForecastError(
                    "invalid_data",
                    "input",
                    {
                        "file": file_name,
                        "field": "csv",
                        "record": record + 1,
                        "line": reader.line_num,
                    },
                    f"malformed CSV in {file_name} at record {record + 1} "
                    f"(line {reader.line_num}): {exc}",
                ) from exc

            if row is None:
                break
            record += 1
            pos = record - 2
            line = reader.line_num

            if len(row) == 0:
                raise ForecastError(
                    "invalid_data",
                    "input",
                    _row_context(file_name, "csv", record, pos, line),
                    f"blank line in {file_name} at {_row_location(record, pos, line)}; "
                    "rows are not skipped silently",
                )
            if len(row) != 3:
                extra_msg = (
                    " (do not include extra columns or unquoted commas)"
                    if len(row) > 3
                    else ""
                )
                raise ForecastError(
                    "invalid_data",
                    "input",
                    _row_context(file_name, "csv", record, pos, line),
                    f"expected 3 fields in {file_name} at {_row_location(record, pos, line)}, "
                    f"got {len(row)}{extra_msg}",
                )

            raw_uid = row[idx_uid]
            if not raw_uid:
                raise ForecastError(
                    "invalid_data",
                    "input",
                    _row_context(file_name, "unique_id", record, pos, line),
                    f"unique_id in {file_name} at {_row_location(record, pos, line)} "
                    "cannot be empty",
                )
            if freq == 1:
                parsed_ds = _parse_int_ds(row[idx_ds], file_name, record, pos, line)
            else:
                parsed_ds = _parse_iso_us(row[idx_ds], str(freq), file_name, record, pos, line)
            parsed_y = _parse_y(row[idx_y], file_name, record, pos, line)

            ids.append(raw_uid)
            ds_values.append(parsed_ds)
            ys.append(parsed_y)

    if not ids:
        raise ForecastError(
            "invalid_data",
            "input",
            {"file": file_name, "field": "df"},
            f"CSV file {file_name!r} has a header but no data rows",
        )

    if freq == 1:
        ds_array = np.asarray(ds_values, dtype=np.int64)
    else:
        ds_array = np.asarray(ds_values, dtype=np.int64).astype("datetime64[us]")

    return pd.DataFrame({
        "unique_id": pd.Series(ids, dtype="str"),
        "ds": ds_array,
        "y": np.asarray(ys, dtype=np.float64),
    })
