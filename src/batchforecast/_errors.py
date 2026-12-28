"""Explicit CLI-friendly error formatter without global exception hooks."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np


def _clean_text(value: Any, limit: int = 60) -> str:
    if isinstance(value, np.datetime64):
        text = np.datetime_as_string(value, unit="auto")
    else:
        try:
            text = str(value)
        except ValueError:
            return "<large value>"
    text = text.replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _summarize_ids(items: Any, limit: int = 5) -> str:
    if not isinstance(items, (list, tuple)):
        return _clean_text(items)
    shown = [repr(_clean_text(item, 32)) for item in items[:limit]]
    if len(items) > limit:
        shown.append(f"... (+{len(items) - limit} more)")
    return "[" + ", ".join(shown) + "]"


def _format_forecast_error(exc: Exception) -> str:
    code = getattr(exc, "code", "error")
    stage = getattr(exc, "stage", "unknown")
    ctx = getattr(exc, "context", {}) or {}
    raw_msg = str(exc)
    prefix = f"{code}: "
    detail = raw_msg[len(prefix) :] if raw_msg.startswith(prefix) else raw_msg
    detail = detail.replace("\r", " ").replace("\n", " ").strip()
    if len(detail) > 280:
        detail = detail[:277] + "..."

    hint = _build_hint(code, stage, ctx, detail)
    if code == "roster_mismatch":
        missing = ctx.get("missing", [])
        extra = ctx.get("extra", [])
        detail = (
            f"missing {len(missing)} {_summarize_ids(missing)}, "
            f"extra {len(extra)} {_summarize_ids(extra)}"
        )
    elif code == "missing_time" and "time" in ctx:
        detail = (
            f"missing time {_clean_text(ctx['time'])} "
            f"for entity {_clean_text(ctx.get('entity_id'))!r}"
        )
    elif code == "duplicate_time" and "positions" in ctx:
        positions = ctx["positions"]
        pos_text = _summarize_ids(list(positions), limit=5)
        detail = (
            f"duplicate time {_clean_text(ctx.get('time'))} "
            f"for entity {_clean_text(ctx.get('entity_id'))!r} at positions {pos_text}"
        )

    if ctx.get("file") and code == "invalid_data" and "record" in ctx:
        field = ctx.get("field")
        if field == "y":
            detail = f"{ctx['file']}, record {ctx['record']}: invalid y"
            hint = "Use a finite number without spaces or commas; check precision and range."
        elif field == "csv":
            hint = "Check CSV quoting and column count."
        elif field == "ds" and "looks like a calendar date" in detail:
            detail = f"{ctx['file']}, record {ctx['record']}: ds is a date, not an integer period"
            hint = "For daily dates use freq='D'."
    if hint:
        sep = " " if detail.endswith((".", "!", "?")) else ". "
        return f"Error [{code}/{stage}]: {detail}{sep}Hint: {hint}"
    return f"Error [{code}/{stage}]: {detail}"


def _build_hint(code: str, stage: str, ctx: dict[str, Any], detail: str) -> str:
    if code == "file_not_found":
        return "Check the file path, spelling, and working directory."
    if code == "permission_denied":
        return "Grant read permission to the CSV file and try again."
    if code == "invalid_path":
        return "Pass a path to a regular UTF-8 CSV file, not a directory."
    if code == "io_error":
        return "Check that the file exists, is readable, and is not locked."
    if code == "encoding_error":
        return "Re-save the CSV file using UTF-8 encoding (with or without BOM)."
    if code == "invalid_option":
        param = ctx.get("parameter")
        if param == "freq":
            if "integer periods are not calendar dates" in detail.lower():
                return ""
            return (
                "Use freq=1 or '1' for integer periods, or 'D', 'h', 'ME', "
                "'W-MON'..'W-SUN' for timezone-naive calendar dates."
            )
        if param == "models":
            lower = detail.lower()
            if "duplicate model name" in lower:
                return "Pass explicit unique aliases via a dict or list of (name, spec) tuples, e.g. {'m1': ..., 'm2': ...}."
            if "cannot mix" in lower:
                return "Use a single style: all built-in model instances, all (name, spec) tuples, or a dict."
            if "is a class" in lower or "expected (name, spec)" in lower or "expected non-empty dict" in lower or "unsupported model spec" in lower:
                return "Check that every spec is an instantiated built-in model and names are unique non-reserved strings."
            return (
                "Pass a non-empty dict, list of (name, spec) tuples, or list of built-in "
                "model instances (e.g. [Naive(), SeasonalNaive(7)])."
            )
        if param == "levels":
            if "model" in ctx:
                model = _clean_text(ctx["model"], 40)
                return (
                    f"Model {model!r} does not support native intervals; "
                    "omit levels or pass calibration_windows>=2."
                )
            return "Pass distinct integers in 1..99 (e.g. levels=[80, 95])."
        if param == "calibration_windows":
            return "Pass an integer >= 2 together with levels."
        if param == "backtest_h":
            return (
                "For score_unit='window_total', omit backtest_h or set backtest_h=h; "
                "otherwise pass a positive integer."
            )
        if param == "score_unit":
            return "Use score_unit='point' or 'window_total'."
        if param == "metric":
            return "Use metric='mae' or 'mse'."
        if param == "errors":
            return "Use errors='raise' or 'isolate'."
        if param == "expected_cutoff":
            return (
                "Pass an int for freq=1, or a timezone-naive pd.Timestamp matching "
                "the freq anchor for calendar frequencies."
            )
        if param == "expected_ids":
            return (
                "Pass a non-empty 1D sequence of unique non-empty strings or int64 "
                "integers (no mixed types or booleans)."
            )
        if param in ("h", "n_windows", "step_size"):
            return f"Pass a positive integer for {param}."
        if param == "path":
            return "Pass a local CSV path as str or pathlib.Path (supports '~')."
        return f"Check option {_clean_text(param, 40)!r} and retry."
    if code == "invalid_data":
        field = ctx.get("field")
        lower = detail.lower()
        if field == "ds":
            if "not a valid calendar" in lower:
                return "Check month lengths, leap years and the 24-hour clock."
            if "timezone" in lower:
                return ""
            if "calendar" in lower or "use freq=1" in lower or "fc.read_csv" in lower:
                return ""
            if "midnight" in lower or "month-end" in lower or "whole hour" in lower:
                return (
                    "Align ds to the frequency anchor (midnight for 'D'/'W-*', "
                    "month-end midnight for 'ME', whole hour for 'h')."
                )
            return (
                "Check that ds matches freq (int64 for 1/'1', or timezone-naive "
                "ISO/datetime64 anchor for 'D', 'h', 'ME', 'W-MON'..'W-SUN')."
            )
        if field == "unique_id":
            return "Use non-empty IDs with consistent type (strings in CSV; strings or int64 in DataFrames)."
        if field == "y":
            return "Use finite numbers only (no blanks, NaN, inf, text, or integers beyond +-2^53)."
        if field == "header":
            return "Ensure the first row has exact unique columns: unique_id, ds, y."
        if field == "csv":
            return "Fix malformed quoting, blank lines, or wrong column count in the CSV."
        if field == "df":
            return "Provide a non-empty table with exact unique columns: unique_id, ds, y."
        return "Check the input values and column types."
    if code == "roster_mismatch":
        return "Reconcile the source table with expected_ids; do not reuse stale rows for missing entities."
    if code == "cutoff_mismatch":
        return (
            "Provide history ending at expected_cutoff for every entity, "
            "or update expected_cutoff (create a new session if using one)."
        )
    if code == "missing_time":
        return "Restore the missing row or use select_forecast(..., errors='isolate')."
    if code == "duplicate_time":
        return (
            "Remove or fix duplicate source rows for this period (do not sum silently), "
            "or pass errors='isolate' to select_forecast."
        )
    if code == "insufficient_history":
        if "reduce n_windows" in detail.lower() or "add more history" in detail.lower():
            return ""
        req = _clean_text(ctx.get("required"))
        return (
            f"Provide at least {req} consecutive periods, or reduce h, backtest_h, "
            "n_windows, step_size, or calibration_windows."
        )
    if code == "negative_observation":
        return (
            "Check negative values in source data (do not clip to zero silently), "
            "or remove non-negative-only models (Croston*, TSB)."
        )
    if code == "time_overflow":
        return "Reduce h or use a wider datetime64 unit (e.g. datetime64[us] or [s] instead of [ns])."
    if code == "computation_failed":
        return (
            f"Inspect source data and model suitability at stage {_clean_text(stage, 32)!r}, "
            "or pass errors='isolate' to select_forecast."
        )
    return ""


@contextmanager
def friendly_errors() -> Iterator[None]:
    """Turn ``ForecastError`` into one concise, actionable non-zero ``SystemExit``.

    Use explicitly at the top level of CLI or batch scripts::

        from batchforecast import Forecaster, Naive, friendly_errors

        with friendly_errors():
            fc = Forecaster(models={"last": Naive()}, freq="D")
            df = fc.read_csv("sales.csv")
            res = fc.select_forecast(df, h=7, n_windows=4, step_size=7)

    Installs no global hooks and lets all other exceptions (including unknown
    program errors, pandas errors, and non-``ForecastError`` library exceptions)
    propagate untouched. Outside this block, ``ForecastError`` keeps its
    structured ``code``, ``stage``, ``context``, and ``__cause__``.
    """
    from ._forecaster import ForecastError

    try:
        yield
    except ForecastError as exc:
        raise SystemExit(_format_forecast_error(exc)) from None
