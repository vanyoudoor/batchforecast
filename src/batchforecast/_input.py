"""Adapt and validate pandas input before batch planning."""

from __future__ import annotations

from datetime import date
import math
from typing import Any

import numpy as np
import pandas as pd
from batchforecast_series_plan import PreparedSeries, SeriesPlanError, normalize_int_times, prepare_series

_REQUIRED_COLUMNS = ("unique_id", "ds", "y")
_REQUIRED_COLUMN_SET = frozenset(_REQUIRED_COLUMNS)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_INT64_MAX = np.uint64(_INT64_MAX)
_MAX_EXACT_FLOAT64_INT = 1 << 53
_UINT64_MAX_EXACT_FLOAT64_INT = np.uint64(_MAX_EXACT_FLOAT64_INT)


class InvalidDataError(ValueError):
    """Input table validation error with stable reason code and structured context."""

    code: str = "invalid_data"

    def __init__(
        self,
        message: str,
        *,
        field: str,
        position: int | None = None,
        operation: str | None = None,
    ) -> None:
        super().__init__(message)
        context: dict[str, Any] = {"field": field}
        if position is not None:
            context["position"] = position
        if operation is not None:
            context["operation"] = operation
        self.code = "invalid_data"
        self.context = context


def _first_true_position(mask: np.ndarray) -> int:
    return int(np.flatnonzero(mask)[0])


def _series_first_na_position(series: pd.Series) -> int | None:
    na_mask = series.isna().to_numpy(dtype=bool, na_value=True)
    if np.any(na_mask):
        return _first_true_position(na_mask)
    return None


def _validate_table_structure(df: Any, *, allow_empty: bool = False) -> None:
    if not isinstance(df, pd.DataFrame):
        raise InvalidDataError(
            f"df must be a pandas DataFrame, got {type(df).__name__}",
            field="df",
        )
    if not df.columns.is_unique:
        duplicates = df.columns[df.columns.duplicated()].unique().tolist()
        raise InvalidDataError(
            f"df contains duplicate columns: {duplicates!r}",
            field="df",
        )
    missing_cols = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in _REQUIRED_COLUMN_SET]
    if missing_cols or extra_cols:
        details: list[str] = []
        if missing_cols:
            details.append(f"missing columns {missing_cols!r}")
        if extra_cols:
            details.append(f"unexpected columns {extra_cols!r}")
        raise InvalidDataError(
            f"df must have exactly columns {list(_REQUIRED_COLUMNS)!r}: {'; '.join(details)}",
            field="df",
        )
    if len(df) == 0 and not allow_empty:
        raise InvalidDataError("df cannot be empty", field="df")


def _validate_unique_id(series: pd.Series) -> np.ndarray:
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        raise InvalidDataError(
            "unique_id cannot be categorical",
            field="unique_id",
        )
    if isinstance(dtype, pd.BooleanDtype) or pd.api.types.is_bool_dtype(dtype):
        raise InvalidDataError(
            "unique_id cannot be boolean",
            field="unique_id",
        )

    if dtype == object:
        raw = series.to_numpy(dtype=object, copy=False)
        parsed: list[str | int] = []
        kind: str | None = None
        for pos, val in enumerate(raw):
            if val is None or val is pd.NA or val is pd.NaT:
                raise InvalidDataError(
                    f"unique_id cannot be missing at position {pos}",
                    field="unique_id",
                    position=pos,
                )
            if isinstance(val, (bool, np.bool_)):
                raise InvalidDataError(
                    f"unique_id cannot be boolean at position {pos}, got {val!r}",
                    field="unique_id",
                    position=pos,
                )
            if isinstance(val, str):
                if len(val) == 0:
                    raise InvalidDataError(
                        f"unique_id cannot be an empty string at position {pos}",
                        field="unique_id",
                        position=pos,
                    )
                if kind == "int":
                    raise InvalidDataError(
                        f"unique_id cannot mix strings and integers at position {pos}",
                        field="unique_id",
                        position=pos,
                    )
                kind = "str"
                parsed.append(str(val))
            elif isinstance(val, (int, np.integer)) and not isinstance(val, np.timedelta64):
                iv = int(val)
                if iv < _INT64_MIN or iv > _INT64_MAX:
                    try:
                        detail = f", got {iv}"
                    except ValueError:  # Beyond Python's decimal digit limit.
                        detail = ""
                    raise InvalidDataError(
                        f"unique_id integer out of int64 range at position {pos}{detail}",
                        field="unique_id",
                        position=pos,
                    )
                if kind == "str":
                    raise InvalidDataError(
                        f"unique_id cannot mix strings and integers at position {pos}",
                        field="unique_id",
                        position=pos,
                    )
                kind = "int"
                parsed.append(iv)
            elif isinstance(val, (float, np.floating)) and math.isnan(float(val)):
                raise InvalidDataError(
                    f"unique_id cannot be missing at position {pos}",
                    field="unique_id",
                    position=pos,
                )
            else:
                raise InvalidDataError(
                    f"unique_id must be non-empty str or int64 integer at position {pos}, got {val!r}",
                    field="unique_id",
                    position=pos,
                )
        if kind == "int":
            return np.asarray(parsed, dtype=np.int64)
        return np.asarray(parsed, dtype=object)

    if pd.api.types.is_string_dtype(dtype):
        na_pos = _series_first_na_position(series)
        if na_pos is not None:
            raise InvalidDataError(
                f"unique_id cannot be missing at position {na_pos}",
                field="unique_id",
                position=na_pos,
            )
        raw = series.to_numpy(dtype=object, copy=False)
        parsed_strs: list[str] = []
        for pos, val in enumerate(raw):
            if not isinstance(val, str):
                raise InvalidDataError(
                    f"unique_id must be non-empty str at position {pos}, got {val!r}",
                    field="unique_id",
                    position=pos,
                )
            if len(val) == 0:
                raise InvalidDataError(
                    f"unique_id cannot be an empty string at position {pos}",
                    field="unique_id",
                    position=pos,
                )
            parsed_strs.append(str(val))
        return np.asarray(parsed_strs, dtype=object)

    if pd.api.types.is_integer_dtype(dtype):
        na_pos = _series_first_na_position(series)
        if na_pos is not None:
            raise InvalidDataError(
                f"unique_id cannot be missing at position {na_pos}",
                field="unique_id",
                position=na_pos,
            )
        raw = series.to_numpy(copy=False)
        if np.issubdtype(raw.dtype, np.unsignedinteger) and raw.dtype.itemsize >= 8:
            overflow = raw > _UINT64_INT64_MAX
            if np.any(overflow):
                pos = _first_true_position(overflow)
                raise InvalidDataError(
                    f"unique_id integer out of int64 range at position {pos}, got {int(raw[pos])}",
                    field="unique_id",
                    position=pos,
                )
        return raw.astype(np.int64, copy=False)

    raise InvalidDataError(
        f"unsupported unique_id dtype: {dtype}",
        field="unique_id",
    )


def _is_all_string_object(series: pd.Series) -> bool:
    """Return True for a non-empty object column whose entries are all strings (pandas 2.x default)."""
    if series.dtype != object or len(series) == 0:
        return False
    raw = series.to_numpy(dtype=object, copy=False)
    return all(isinstance(val, str) for val in raw)


def _validate_y(series: pd.Series) -> np.ndarray:
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        raise InvalidDataError("y cannot be categorical", field="y")
    if isinstance(dtype, pd.BooleanDtype) or pd.api.types.is_bool_dtype(dtype):
        raise InvalidDataError("y cannot be boolean", field="y")
    if _is_all_string_object(series):
        raise InvalidDataError("unsupported y dtype: str", field="y")

    if dtype == object:
        raw = series.to_numpy(dtype=object, copy=False)
        parsed: list[float] = []
        for pos, val in enumerate(raw):
            if val is None or val is pd.NA or val is pd.NaT:
                raise InvalidDataError(
                    f"y cannot be missing at position {pos}",
                    field="y",
                    position=pos,
                )
            if isinstance(val, (bool, np.bool_)):
                raise InvalidDataError(
                    f"y cannot be boolean at position {pos}, got {val!r}",
                    field="y",
                    position=pos,
                )
            if isinstance(val, (int, np.integer)) and not isinstance(val, np.timedelta64):
                iv = int(val)
                if iv < -_MAX_EXACT_FLOAT64_INT or iv > _MAX_EXACT_FLOAT64_INT:
                    raise InvalidDataError(
                        f"y integer exceeds exact float64 range (+/-2^53) at position {pos}, got {iv}",
                        field="y",
                        position=pos,
                    )
                parsed.append(float(iv))
            elif isinstance(val, (float, np.floating)):
                fv = float(val)
                if not math.isfinite(fv):
                    raise InvalidDataError(
                        f"y must be finite at position {pos}, got {val!r}",
                        field="y",
                        position=pos,
                    )
                parsed.append(fv)
            else:
                raise InvalidDataError(
                    f"y must be a finite real number at position {pos}, got {val!r}",
                    field="y",
                    position=pos,
                )
        return np.asarray(parsed, dtype=np.float64)

    if pd.api.types.is_integer_dtype(dtype):
        na_pos = _series_first_na_position(series)
        if na_pos is not None:
            raise InvalidDataError(
                f"y cannot be missing at position {na_pos}",
                field="y",
                position=na_pos,
            )
        raw = series.to_numpy(copy=False)
        if raw.dtype.itemsize >= 8:
            if np.issubdtype(raw.dtype, np.unsignedinteger):
                bad = raw > _UINT64_MAX_EXACT_FLOAT64_INT
            else:
                bad = (raw < -_MAX_EXACT_FLOAT64_INT) | (raw > _MAX_EXACT_FLOAT64_INT)
            if np.any(bad):
                pos = _first_true_position(bad)
                raise InvalidDataError(
                    f"y integer exceeds exact float64 range (+/-2^53) at position {pos}, got {int(raw[pos])}",
                    field="y",
                    position=pos,
                )
        return raw.astype(np.float64, copy=False)

    if pd.api.types.is_float_dtype(dtype):
        na_pos = _series_first_na_position(series)
        if na_pos is not None:
            raise InvalidDataError(
                f"y cannot be missing at position {na_pos}",
                field="y",
                position=na_pos,
            )
        raw = series.to_numpy(copy=False)
        non_finite = ~np.isfinite(raw)
        if np.any(non_finite):
            pos = _first_true_position(non_finite)
            raise InvalidDataError(
                f"y must be finite at position {pos}, got {raw[pos]!r}",
                field="y",
                position=pos,
            )
        out = raw.astype(np.float64, copy=False)
        if raw.dtype.itemsize > 8:
            out_non_finite = ~np.isfinite(out)
            if np.any(out_non_finite):
                pos = _first_true_position(out_non_finite)
                raise InvalidDataError(
                    f"y overflows float64 at position {pos}, got {raw[pos]!r}",
                    field="y",
                    position=pos,
                )
        return out

    raise InvalidDataError(
        f"unsupported y dtype: {dtype}",
        field="y",
    )


def _validate_ds_column(series: pd.Series, freq: int | str) -> np.ndarray:
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        raise InvalidDataError("ds cannot be categorical", field="ds")
    if isinstance(dtype, pd.BooleanDtype) or pd.api.types.is_bool_dtype(dtype):
        raise InvalidDataError("ds cannot be boolean", field="ds")

    if freq == 1:
        if _is_all_string_object(series):
            raise InvalidDataError(
                f"freq=1 is for integer periods, got string ds column ({dtype}); "
                "if ds contains dates, parse with pd.to_datetime (or pass a CSV file path directly) "
                "and use a calendar freq (e.g. freq='D', 'h', 'ME', 'QE', or 'W-MON'..'W-SUN')",
                field="ds",
            )
        if dtype == object:
            # Preserve row order across mixed failures, including missing values.
            return normalize_int_times(series.to_numpy(dtype=object, copy=False))
        if pd.api.types.is_integer_dtype(dtype):
            # Nullable integers give missingness priority over range errors.
            na_pos = _series_first_na_position(series)
            if na_pos is not None:
                raise InvalidDataError(
                    f"ds cannot be missing at position {na_pos}",
                    field="ds",
                    position=na_pos,
                )
            return normalize_int_times(series.to_numpy(copy=False))
        if isinstance(dtype, pd.DatetimeTZDtype):
            raise InvalidDataError(
                f"freq=1 is for integer periods, got timezone-aware datetime column ({dtype}); "
                "remove timezone explicitly and use a calendar freq such as 'D', 'h', 'ME', 'QE', or 'W-MON'..'W-SUN'",
                field="ds",
            )
        if pd.api.types.is_datetime64_dtype(dtype):
            raise InvalidDataError(
                f"freq=1 is for integer periods, got datetime column ({dtype}); "
                "for daily dates use freq='D' (or 'h', 'ME', 'QE', 'W-MON'..'W-SUN')",
                field="ds",
            )
        if pd.api.types.is_string_dtype(dtype):
            raise InvalidDataError(
                f"freq=1 is for integer periods, got string ds column ({dtype}); "
                "if ds contains dates, parse with pd.to_datetime (or pass a CSV file path directly) "
                "and use a calendar freq (e.g. freq='D', 'h', 'ME', 'QE', or 'W-MON'..'W-SUN')",
                field="ds",
            )

        raise InvalidDataError(
            f"freq=1 requires int64 integer period numbers in ds, got dtype {dtype}; "
            "integer periods are not floats or calendar dates",
            field="ds",
        )

    # Calendar frequencies use the original datetime64 unit.
    if isinstance(dtype, pd.DatetimeTZDtype):
        raise InvalidDataError(
            f"freq={freq!r} requires timezone-naive datetime64 ds column, got dtype {dtype}; "
            "remove or convert timezone explicitly before calling forecast",
            field="ds",
        )
    if pd.api.types.is_datetime64_dtype(dtype):
        return series.to_numpy(copy=False)
    anchor = "whole-hour" if freq == "h" else "midnight"
    if pd.api.types.is_integer_dtype(dtype):
        raise InvalidDataError(
            f"freq={freq!r} requires timezone-naive {anchor} datetime64 ds column, got integer dtype {dtype}; "
            "for integer period numbers use freq=1 (or '1'), or convert ds to datetime64",
            field="ds",
        )
    if pd.api.types.is_string_dtype(dtype):
        raise InvalidDataError(
            f"freq={freq!r} requires timezone-naive {anchor} datetime64 ds column, got string dtype {dtype}; "
            "parse dates with pd.to_datetime(..., errors='raise') or pass a CSV file path directly",
            field="ds",
        )
    if dtype == object:
        raise InvalidDataError(
            f"freq={freq!r} requires timezone-naive {anchor} datetime64 ds column, got dtype {dtype}; "
            "parse values to timezone-naive datetime64 (or pass a CSV file path directly)",
            field="ds",
        )
    raise InvalidDataError(
        f"freq={freq!r} requires timezone-naive {anchor} datetime64 ds column, got dtype {dtype}",
        field="ds",
    )


class _RosterMismatch(ValueError):
    code = "roster_mismatch"

    def __init__(self, expected, actual):
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        self.context = dict(missing=missing, extra=extra)
        super().__init__(f"missing={missing!r} extra={extra!r}")


def _table_ids(df: pd.DataFrame, expected_ids: frozenset[str | int] | None) -> np.ndarray:
    """One global roster gate, before inspecting any per-entity history."""
    _validate_table_structure(df, allow_empty=expected_ids is not None)
    if expected_ids is not None and len(df) == 0:
        raise _RosterMismatch(expected_ids, set())
    ids = _validate_unique_id(df["unique_id"])
    if expected_ids is not None:
        actual = set(ids.tolist())
        if actual != expected_ids:
            raise _RosterMismatch(expected_ids, actual)
    return ids


def _prepare_input(
    df: pd.DataFrame, *, freq: int | str, expected_ids: frozenset[str | int] | None = None,
) -> tuple[PreparedSeries, ...]:
    entity_ids = _table_ids(df, expected_ids)
    return _prepare_columns(entity_ids, df["ds"], df["y"], freq=freq)


def _prepare_columns(
    entity_ids: np.ndarray, ds: pd.Series, y: pd.Series, *, freq: int | str
) -> tuple[PreparedSeries, ...]:
    try:
        ds_values = _validate_ds_column(ds, freq)
        values = _validate_y(y)
        return prepare_series(entity_ids, ds_values, values, freq=freq)
    except SeriesPlanError as exc:
        if exc.code != "invalid_data" or exc.context.get("field") != "times":
            raise
        pos = exc.context.get("position")
        message = f"ds: {exc}"
        if freq == 1 and ds.dtype == object and pos is not None:
            # Only annotate the first failing element identified by A.
            val = ds.iloc[pos]
            if val is None or val is pd.NA or val is pd.NaT or (
                isinstance(val, (float, np.floating)) and math.isnan(float(val))
            ):
                message = f"ds cannot be missing at position {pos}"
            elif isinstance(val, str):
                message = (
                    f"ds: freq=1 is for integer periods; got str at position {pos}. "
                    "If ds contains dates, parse to datetime64 (or pass a CSV file path directly) "
                    "and use a calendar freq such as 'D'"
                )
            elif isinstance(val, (date, np.datetime64)):
                message = (
                    f"ds: freq=1 is for integer periods; got {type(val).__name__} at position {pos}. "
                    "Use a calendar freq such as 'D', 'h', 'ME', 'QE', or 'W-MON'..'W-SUN'"
                )
        raise InvalidDataError(message, field="ds", position=pos) from exc
