"""Task-oriented forecasting; only explicit sessions retain batch state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import os
import sys
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from batchforecast_series_plan import SeriesPlanError, validate_freq

from . import api
from ._batch import EntityFailure, SelectForecastBatchResult, _computation_reason, _run_batch
from ._csv import read_csv_table
from ._input import _RosterMismatch
from ._session import SelectForecastSession

_IDs = Sequence[str | int] | np.ndarray | pd.Index | pd.Series
_DEFAULT_N_WINDOWS = 4


class _UnsetType:
    def __repr__(self) -> str:
        return "<default>"


_UNSET: Any = _UnsetType()


def _resolve_windows(h, n_windows, step_size, backtest_h=None):
    """Apply onboarding defaults without hiding invalid explicit arguments.

    - Neither n_windows nor step_size passed: 4 non-overlapping windows
      (step_size = backtest_h, which defaults to h).
    - n_windows omitted, step_size passed: n_windows = 4 with caller's step_size.
    - n_windows passed, step_size omitted: keep legacy step_size = 1.
    - Explicit None/bool/non-positive values still fail validation.
    """
    if n_windows is _UNSET:
        eff_n = _DEFAULT_N_WINDOWS
        if step_size is _UNSET:
            horizon = api._validate_positive_int(h, "h")
            eff_step = horizon if backtest_h is None else api._validate_positive_int(backtest_h, "backtest_h")
        else:
            eff_step = step_size
    else:
        eff_n = n_windows
        eff_step = 1 if step_size is _UNSET else step_size
    return eff_n, eff_step


class ForecastError(Exception):
    """Expected refusal by Forecaster. Inspect code, stage, context and __cause__."""

    def __init__(self, code: str, stage: str, context: dict, message: str):
        self.code = code
        self.stage = stage
        self.context = context
        super().__init__(f"{code}: {message}")


@contextmanager
def _boundary():
    ambient = sys.exception()
    try:
        yield
    except (_RosterMismatch, api._InvalidOption, api.InvalidDataError, SeriesPlanError, api._CutoffMismatch,
            api._InsufficientHistory, api._NegativeObservation, api._ComputationFailed) as exc:
        if isinstance(exc, api._ComputationFailed):
            # The strict core chains even unexpected model errors. Apply the
            # same cause filter as isolation, not a blanket RuntimeError catch.
            _computation_reason(exc, ambient)
            stage = exc.context["stage"]
        else:
            stage = {
                "invalid_option": "options", "invalid_data": "input", "roster_mismatch": "roster",
                "cutoff_mismatch": "cutoff", "time_overflow": "future",
                "negative_observation": "history", "insufficient_history": "history",
            }.get(exc.code, "timeline")
        raise ForecastError(exc.code, stage, exc.context.copy(), str(exc)) from exc


def _score_unit(value):
    if not isinstance(value, str) or value not in ("point", "window_total"):
        raise api._InvalidOption("score_unit", "score_unit must be 'point' or 'window_total'")
    return "point" if value == "point" else "window_total"


def _models(models):
    if isinstance(models, list):
        if not models:
            raise api._InvalidOption(
                "models",
                "expected non-empty dict, list of (name, spec) tuples, or list of built-in "
                "model instances, e.g. [Naive(), SeasonalNaive(7)]",
            )
        if isinstance(models[0], tuple):
            result = {}
            for index, item in enumerate(models):
                if not isinstance(item, tuple):
                    raise api._InvalidOption(
                        "models",
                        f"cannot mix (name, spec) tuples and model instances at index {index}; "
                        "use explicit (name, spec) aliases for all entries",
                    )
                if len(item) != 2:
                    raise api._InvalidOption(
                        "models",
                        f"expected (name, spec) tuple at index {index}, e.g. [('last', Naive())]",
                    )
                name, spec = item
                if not isinstance(name, str):
                    raise api._InvalidOption("models", f"model name must be a non-empty string, got {name!r}", model=name)
                if name in result:
                    raise api._InvalidOption(
                        "models",
                        f"duplicate model name {name!r} at index {index}; use explicit unique aliases",
                        model=name,
                    )
                result[name] = spec
            models = result
        else:
            result = {}
            for index, item in enumerate(models):
                if isinstance(item, tuple):
                    raise api._InvalidOption(
                        "models",
                        f"cannot mix model instances and (name, spec) tuples at index {index}; "
                        "pass either all model instances or all (name, spec) tuples",
                    )
                if isinstance(item, type):
                    raise api._InvalidOption(
                        "models",
                        f"model spec at index {index} is a class ({item.__name__}); "
                        f"instantiate it (e.g. {item.__name__}())",
                        model=item.__name__,
                    )
                name = type(item).__name__
                candidate = api._resolve_candidate(name, item)
                if candidate is None:
                    detail = (
                        f"unsupported model spec for {name!r} at index {index}; "
                        f"{name} is not available in this release of batchforecast"
                        if name in ("AutoARIMA", "AutoETS")
                        else f"unsupported model spec for {name!r} at index {index}; "
                        "only built-in model instances are supported"
                    )
                    raise api._InvalidOption("models", detail, model=name)
                if name in result:
                    raise api._InvalidOption(
                        "models",
                        f"duplicate model name {name!r} at index {index}; "
                        f"pass explicit aliases via a dict or list of (name, spec) tuples, "
                        f"e.g. {{'m1': {name}(...), 'm2': {name}(...)}}",
                        model=name,
                    )
                result[name] = deepcopy(candidate.spec)
            return result
    if not isinstance(models, dict) or not models:
        raise api._InvalidOption(
            "models",
            "expected non-empty dict, list of (name, spec) tuples, or list of built-in "
            "model instances, e.g. {'last': Naive()}, [('last', Naive())], or [Naive()]",
        )
    candidates = api._validate_models(models)
    return {c.name: deepcopy(c.spec) for c in candidates}


def _short(value):
    if isinstance(value, np.datetime64):
        return np.datetime_as_string(value, unit="auto")
    try:
        text = str(value)
    except ValueError:  # Very large history requirement beyond decimal conversion limit.
        return "<see context>"
    return text if len(text) <= 60 else text[:57] + "..."


def _preview(frame):
    return frame.head(1).to_string(index=False, max_colwidth=32, max_cols=5)


@dataclass(frozen=True, repr=False)
class Prediction:
    """Single path or unranked candidates. Only single has points."""

    mode: str
    points: pd.DataFrame | None
    intervals: pd.DataFrame | None
    future: pd.DataFrame
    future_intervals: pd.DataFrame | None
    status: str = "ok"
    failures: tuple[EntityFailure, ...] = ()

    def __repr__(self):
        count = self.future.unique_id.nunique()
        header = f"{self.status} {count}/{count} {self.mode} h={len(self.future)//max(1,count)}"
        if self.points is None:
            return f"{header} (no selected path; points=None)\n{_preview(self.future)}\n→ future | future_intervals"
        bounds = "None" if self.intervals is None else self.intervals.level.unique().tolist()
        return f"{header} levels={_short(bounds)}\n{_preview(self.points)}\n→ points | intervals | future | future_intervals"


@dataclass(frozen=True, repr=False)
class Evaluation:
    """Expanding-window evidence; scores.selected marks the backtest winner."""

    status: str
    failures: tuple[EntityFailure, ...]
    history: pd.DataFrame
    history_intervals: pd.DataFrame | None
    scores: pd.DataFrame
    metric: str
    score_unit: str
    backtest_h: int
    n_windows: int
    step_size: int

    @property
    def overlap(self) -> bool:
        return self.n_windows > 1 and self.step_size < self.backtest_h

    def _header(self):
        count = self.scores.unique_id.nunique()
        bad = len(self.failures)
        lines = [f"{self.status} {count}/{count+bad}  {bad} failed"]
        if bad:
            e = self.failures[0]
            detail = " ".join(f"{k}={_short(v)}" for k, v in e.context.items() if k != "entity_id")
            lines.append(f"{_short(e.entity_id)} {e.code} {detail}")
            lines.append("→ check source and resubmit full batch")
        n = self.n_windows * (self.backtest_h if self.score_unit == "point" else 1)
        samples = f" n={_short(n)}" if count else ""
        lines.append(f"{self.metric.upper()} {self.score_unit}{samples} "
                     f"span={_short(self.backtest_h)} step={_short(self.step_size)} overlap={self.overlap}")
        return "\n".join(lines)

    def __repr__(self):
        return f"{self._header()}\n{_preview(self.scores)}\n→ scores | history | history_intervals"


@dataclass(frozen=True, repr=False)
class Selection(Evaluation):
    """Adopted points and intervals for successful entities only."""

    points: pd.DataFrame
    intervals: pd.DataFrame | None
    future: pd.DataFrame
    future_intervals: pd.DataFrame | None
    summary: pd.DataFrame
    mode: str = "selected"

    def __repr__(self):
        preview = "no deliverable rows" if self.points.empty else _preview(self.summary)
        intervals = "intervals=None" if self.intervals is None else "intervals"
        horizon = "" if self.points.empty else f" h={len(self.points)//self.points.unique_id.nunique()}"
        return (f"{self._header()}{horizon}\n{preview}\n→ summary | points | {intervals}\n"
                "audit → failures | scores | history | history_intervals | future | future_intervals")


def _empty_result(df, freq, models, metric, bounded):
    """Same columns as the core when isolation leaves no successful series."""
    uid = "str" if isinstance(df.unique_id.iloc[0], str) else "int64"
    time = "int64" if freq == 1 else df.ds.dtype
    types = dict(unique_id=uid, ds=time, cutoff=time, step="int64", model="str",
                 level="int64", n="int64", selected="bool")

    def table(*columns):
        return pd.DataFrame({c: pd.Series(dtype=types.get(c, "float64")) for c in columns})

    def intervals():
        if bounded:
            return table("unique_id", "cutoff", "ds", "step", "model", "level", "lower", "upper")
        return None

    # Candidate columns are always floats, even for aliases like "level".
    values = {name: pd.Series(dtype="float64") for name in models}
    return api._Summarized(
        summary=table("unique_id", "model", "total"),
        history=pd.concat([table("unique_id", "cutoff", "ds", "step", "y"), pd.DataFrame(values)], axis=1),
        scores=table("unique_id", "model", "n", metric, "selected"),
        future=pd.concat([table("unique_id", "ds"), pd.DataFrame(values)], axis=1),
        selected=table("unique_id", "ds", "model", "y_hat"),
        history_intervals=intervals(), future_intervals=intervals(), selected_intervals=intervals(),
    )


@dataclass(frozen=True, init=False, eq=False)
class Forecaster:
    """Reuse a model configuration without retaining data or fitted state.

    Parameters
    ----------
    models : dict, list of (name, spec) tuples, or list of built-in model instances
        Nonempty ordered candidates. Bare model lists are auto-named by class
        name (e.g. ``[Naive(), SeasonalNaive(7)]``); duplicate names require
        explicit aliases via a dict or ``(name, spec)`` tuples. Mixing styles,
        classes, or non-built-in objects is rejected. Exact score ties favor
        earlier entries.
    freq : 1, "1", or {"D", "h", "ME", "W-MON".."W-SUN"}
        Integer periods (1 or "1", normalized to 1) or timezone-naive calendar dates.
        Integer periods are not calendar dates; use "D" for daily CSV dates.

    Returns
    -------
    Forecaster
        Read-only configuration snapshot; every call uses a fresh complete table.

    Raises
    ------
    ForecastError
        Invalid frequency, unsupported candidate or conflicting alias.

    Methods
    -------
    read_csv
        Load a local UTF-8 (optional BOM) three-column CSV using ``self.freq``.
    forecast
        Future paths, with optional intervals.
    backtest
        Historical forecasts and scores.
    select_forecast
        One adopted future path per entity, strict by default.
    session
        Explicit serial updates of full snapshots, always with isolation.

    Examples
    --------
    >>> from batchforecast import Forecaster, Naive
    >>> import pandas as pd
    >>> df = pd.DataFrame(dict(unique_id=["A"]*4, ds=[1,2,3,4], y=[1,2,1,2]))
    >>> fc = Forecaster(models={"last": Naive()}, freq=1)
    >>> fc.forecast(df, h=2).points.y_hat.tolist()
    [2.0, 2.0]
    """

    _specs: dict[str, Any]
    freq: int | str

    def __init__(self, *, models: dict | list[tuple[str, Any]] | list[Any], freq: int | str):
        with _boundary():
            object.__setattr__(self, "_specs", _models(models))
            object.__setattr__(self, "freq", validate_freq(freq))

    @property
    def models(self) -> Mapping[str, Any]:
        """Detached read-only mapping in tie-breaking order."""
        return MappingProxyType(deepcopy(self._specs))

    def __repr__(self):
        return f"Forecaster(models={self._specs!r}, freq={self.freq!r})"

    def read_csv(self, path: str | os.PathLike[str]) -> pd.DataFrame:
        """Read a local UTF-8 (optional BOM) standard three-column CSV using ``self.freq``.

        Accepts ``str`` or ``pathlib.Path`` (including ``~``). Preserves
        ``unique_id`` verbatim as strings (e.g. ``"001"``, ``"NA"``), parses
        ``ds`` as strict ``int64`` periods for ``freq=1`` or timezone-naive
        ISO dates/datetimes (``datetime64[us]``) for calendar frequencies, and
        validates finite numeric ``y``. Rejects missing/permission/encoding
        errors, malformed rows, wrong columns, blank lines, and invalid values
        without dropping rows, filling zeros, or silently rounding.

        Timeline checks (missing/duplicate periods, cutoff, roster, history
        length, and model constraints) run later in ``forecast``, ``backtest``,
        ``select_forecast``, or ``session`` so isolation and ``expected_ids``
        contracts are not bypassed.

        Raises
        ------
        ForecastError
            File access, encoding, CSV structure, or cell validation error
            with ``code``, ``stage``, ``context`` (no raw row or private path).
        """
        return read_csv_table(path, freq=self.freq)

    def forecast(self, df: pd.DataFrame, *, h: int, levels: Sequence[int] | None = None,
                 calibration_windows: int | None = None) -> Prediction:
        """Forecast without ranking; adding intervals never changes the point access path.

        Parameters
        ----------
        df : DataFrame
            Exactly unique_id, ds, y; one row per entity and period.
        h : int
            Positive future length.
        levels : sequence of int, optional
            Distinct percentages 1..99; native unless calibrated.
        calibration_windows : int, optional
            At least two past windows; requires levels.

        Returns
        -------
        Prediction
            Single: read points and intervals (None if omitted). Multiple:
            points and intervals are None; read future and future_intervals.

        Raises
        ------
        ForecastError
            Invalid options, input or expected numerical failure, including
            unsupported native intervals for non-native baseline models.

        Examples
        --------
        >>> import pandas as pd
        >>> from batchforecast import Forecaster, Naive
        >>> df = pd.DataFrame(dict(unique_id=["A"]*3, ds=[1,2,3], y=[2,3,4]))
        >>> fc = Forecaster(models={"last": Naive()}, freq=1)
        >>> fc.forecast(df, h=1, levels=[90]).points.y_hat.tolist()
        [4.0]
        """
        with _boundary():
            result = api.forecast(df, models=self._specs, freq=self.freq, h=h,
                                  levels=levels, calibration_windows=calibration_windows)
        if isinstance(result, api.ForecastResult):
            future, bounds = result.future, result.future_intervals
        else:
            future, bounds = result, None
        if len(self._specs) > 1:
            return Prediction("candidates", None, None, future, bounds)
        name, = self._specs
        points = future.rename(columns={name: "y_hat"})
        points.insert(2, "model", name)
        return Prediction("single", points, bounds, future, bounds)

    def backtest(self, df: pd.DataFrame, *, h: int, n_windows: int = _UNSET, step_size: int = _UNSET,
                 metric: str = "mae", levels: Sequence[int] | None = None,
                 calibration_windows: int | None = None, score_unit: str = "point") -> Evaluation:
        """Score expanding-window forecasts without producing future rows.

        Parameters
        ----------
        df : DataFrame
            Complete unique_id, ds, y table.
        h : int
            Positive window length.
        n_windows : int, optional
            Number of backtest windows (default 4). Explicit None/bool is rejected.
        step_size : int, optional
            Stride between window origins. When both n_windows and step_size are
            omitted, defaults to h (non-overlapping windows). When n_windows is
            given explicitly and step_size is omitted, defaults to 1 for
            compatibility. Explicit None/bool is rejected.
        metric : {"mae", "mse"}
            Equal weight per sample, exact ties in configuration order.
        score_unit : {"point", "window_total"}
            Score h points per window (default) or one pair of sums per
            window. Overlapping origins count separately. History stays
            pointwise. Totals use math.fsum; intermediate overflow fails.
        levels, calibration_windows : optional
            As in forecast, applied at each origin.

        Returns
        -------
        Evaluation
            Read scores, history and optional history_intervals.

        Raises
        ------
        ForecastError
            Invalid request, insufficient history or expected computation failure.

        Examples
        --------
        >>> import pandas as pd
        >>> from batchforecast import Forecaster, Naive
        >>> df = pd.DataFrame(dict(unique_id=["A"]*3, ds=[1,2,3], y=[2,3,4]))
        >>> fc = Forecaster(models={"last": Naive()}, freq=1)
        >>> fc.backtest(df, h=1, n_windows=2).scores.mae.tolist()
        [1.0]
        """
        with _boundary():
            unit = _score_unit(score_unit)
            eff_n, eff_step = _resolve_windows(h, n_windows, step_size)
            result = api._backtest(
                df, models=self._specs, freq=self.freq, h=h, n_windows=eff_n,
                step_size=eff_step, metric=metric, levels=levels,
                calibration_windows=calibration_windows, score_unit=unit,
            )
        return Evaluation("ok", (), result.history, result.history_intervals, result.scores,
                          metric, unit, int(h), int(eff_n), int(eff_step))

    def select_forecast(self, df: pd.DataFrame, *, h: int, n_windows: int = _UNSET, step_size: int = _UNSET,
                        backtest_h: int | None = None, metric: str = "mae",
                        levels: Sequence[int] | None = None, calibration_windows: int | None = None,
                        expected_cutoff: int | pd.Timestamp | None = None,
                        errors: str = "raise", expected_ids: _IDs | None = None,
                        score_unit: str = "point") -> Selection:
        """Select one path per entity; any failure blocks delivery by default.

        Parameters
        ----------
        df : DataFrame
            Complete unique_id, ds, y table.
        h : int
            Positive future length.
        n_windows : int, optional
            Number of backtest windows (default 4). Explicit None/bool is rejected.
            Never shrunk silently when history is short; reduce n_windows or add data.
        step_size : int, optional
            Stride between window origins. When both n_windows and step_size are
            omitted, defaults to backtest_h (which defaults to h), giving
            non-overlapping windows. When n_windows is passed explicitly and
            step_size is omitted, defaults to 1 for compatibility. Explicit
            None/bool is rejected.
        backtest_h : int, optional
            Backtest horizon per window; defaults to h.
        metric : {"mae", "mse"}
            Minimum mean loss wins, exact ties in configuration order.
        score_unit : {"point", "window_total"}
            Score each forecast point (default) or each window's predicted
            vs observed total (requires backtest_h == h). No deduplication
            across origins. As in backtest, sums use math.fsum.
        levels, calibration_windows : optional
            As in forecast. Points and bounds come from the same winner.
        expected_cutoff : int or timezone-naive pandas.Timestamp, optional
            Require this last observation time for each present entity.
        errors : {"raise", "isolate"}
            Opt into per-entity isolation; global errors still raise.
        expected_ids : ordered sequence of str or int, optional
            Nonempty independent roster, unique nonempty strings or int64 IDs.
            Without it, absent entities cannot be detected. A mismatch always
            raises roster_mismatch with sorted missing and extra lists.

        Returns
        -------
        Selection
            Check status (ok, partial, failed) and failures before publishing
            summary (unique_id, model, total of h future points), points and
            pointwise intervals. No aggregate interval. All failed means
            empty tables. In either mode a winner total overflow fails the
            entity, even if only an intermediate sum overflows.

        Raises
        ------
        ForecastError
            Invalid request or strict failure. Inspect code, stage and context.

        Examples
        --------
        >>> import pandas as pd
        >>> from batchforecast import ForecastError, Forecaster, Naive
        >>> df = pd.DataFrame(dict(unique_id=["A"]*5, ds=[1,2,3,4,5], y=[2,3,4,5,6]))
        >>> fc = Forecaster(models=[Naive()], freq=1)
        >>> r0 = fc.select_forecast(df, h=1)
        >>> r0.n_windows, r0.step_size, r0.overlap
        (4, 1, False)
        >>> try:
        ...     fc.select_forecast(df.drop(1), h=1, n_windows=1)
        ... except ForecastError as e:
        ...     print(e.code, e.context["time"])
        missing_time 2
        >>> fc.select_forecast(df, h=1, n_windows=1).status
        'ok'
        >>> from batchforecast import SeasonalNaive
        >>> fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq=1)
        >>> x = pd.DataFrame(dict(unique_id="A", ds=range(5), y=[0,6,4,3,3]))
        >>> fc.select_forecast(x, h=2, n_windows=1).scores.mae.tolist()
        [1.0, 3.0]
        >>> r = fc.select_forecast(x, h=2, n_windows=1, score_unit="window_total")
        >>> r.scores.mae.tolist(), r.summary.model.tolist(), r.summary.total.tolist()
        ([2.0, 0.0], ['cycle'], [7.0])
        """
        with _boundary():
            if not isinstance(errors, str) or errors not in ("raise", "isolate"):
                raise api._InvalidOption("errors", "errors must be 'raise' or 'isolate'")
            eff_n, eff_step = _resolve_windows(h, n_windows, step_size, backtest_h)
            options = api._selection_options(
                models=self._specs, freq=self.freq, h=h, n_windows=eff_n,
                step_size=eff_step, metric=metric, levels=levels,
                calibration_windows=calibration_windows, backtest_h=backtest_h,
                expected_cutoff=expected_cutoff, expected_ids=expected_ids,
                score_unit=_score_unit(score_unit),
            )
            if errors == "raise":
                response = SelectForecastBatchResult(api._select_strict(df, options), ())
            else:
                response, _ = _run_batch(df, options)
        return _selection_view(df, options, response)

    def session(self, *, h: int, n_windows: int = _UNSET, step_size: int = _UNSET,
                backtest_h: int | None = None, metric: str = "mae",
                levels: Sequence[int] | None = None, calibration_windows: int | None = None,
                expected_cutoff: int | pd.Timestamp | None = None,
                expected_ids: _IDs | None = None, score_unit: str = "point") -> _ForecastSession:
        """Create a fixed, isolated session for serial full-snapshot updates.

        Parameters
        ----------
        h, n_windows, step_size, backtest_h, metric, levels, calibration_windows
            As in select_forecast (including default 4 non-overlapping windows
            when n_windows and step_size are omitted, and step_size=1 when
            n_windows is passed explicitly). Isolation is mandatory.
        expected_cutoff : int or timezone-naive pandas.Timestamp, optional
            Fixed last observation. Create a new session to advance it.
        expected_ids : ordered sequence of str or int, optional
            Fixed independent roster. If omitted, absent entities are deleted.
        score_unit : {"point", "window_total"}
            As in select_forecast. Start a new session to switch units.

        Returns
        -------
        Session
            update(df) returns Selection. Only the preceding successful
            entities can be reused. Do not share across processes or threads.

        Raises
        ------
        ForecastError
            Invalid options. On update, global failures (including roster
            mismatch) do not replace the cache. Never republish an old batch.

        Examples
        --------
        >>> import pandas as pd
        >>> from batchforecast import ForecastError, Forecaster, Naive
        >>> fc = Forecaster(models={"last": Naive()}, freq=1)
        >>> s = fc.session(h=1, n_windows=1, expected_ids=["A", "B"])
        >>> one = pd.DataFrame(dict(unique_id=["A","A"], ds=[1,2], y=[2,3]))
        >>> try:
        ...     s.update(one)
        ... except ForecastError as e:
        ...     print(e.code, e.context["missing"])
        roster_mismatch ['B']
        >>> s.update(pd.concat([one, one.assign(unique_id="B")])).status
        'ok'
        """
        with _boundary():
            eff_n, eff_step = _resolve_windows(h, n_windows, step_size, backtest_h)
            options = api._selection_options(
                models=self._specs, freq=self.freq, h=h, n_windows=eff_n,
                step_size=eff_step, metric=metric, levels=levels,
                calibration_windows=calibration_windows, backtest_h=backtest_h,
                expected_cutoff=expected_cutoff, expected_ids=expected_ids,
                score_unit=_score_unit(score_unit),
            )
            return _ForecastSession(SelectForecastSession._from_options(options))


def _selection_view(df, options, batch: SelectForecastBatchResult) -> Selection:
    r = batch.success
    status = "partial" if batch.failures else "ok"
    if r is None:
        status = "failed"
        names = [c.name for c in options.model_items]
        r = _empty_result(df, options.freq, names, options.metric, options.levels is not None)
    assert isinstance(r, api._Summarized)
    return Selection(
        summary=r.summary, score_unit=options.score_unit,
        status=status, failures=batch.failures, history=r.history, history_intervals=r.history_intervals,
        scores=r.scores, metric=options.metric, backtest_h=options.window_h,
        n_windows=options.windows_count, step_size=options.step, points=r.selected,
        intervals=r.selected_intervals, future=r.future, future_intervals=r.future_intervals,
    )


@dataclass(frozen=True, repr=False, slots=True)
class _ForecastSession:
    """Explicit session returned by Forecaster.session; options are fixed."""

    _engine: SelectForecastSession

    def __reduce__(self):
        raise TypeError("selection sessions cannot be serialized or copied")

    def update(self, df: pd.DataFrame) -> Selection:
        """Replace a full snapshot, including when all entities fail.

        Parameters
        ----------
        df : DataFrame
            Complete unique_id, ds, y table, not a patch.

        Returns
        -------
        Selection
            Check status and failures before publishing only this batch.

        Raises
        ------
        ForecastError
            Global rejection. Repair and resubmit the full snapshot.
        RuntimeError
            Process or implementation changed. Start a new session.

        Examples
        --------
        >>> import pandas as pd
        >>> from batchforecast import Forecaster, Naive
        >>> fc = Forecaster(models={"last": Naive()}, freq=1)
        >>> s = fc.session(h=1, n_windows=1, expected_ids=["A"])
        >>> df = pd.DataFrame(dict(unique_id=["A","A"], ds=[1,2], y=[2,3]))
        >>> s.update(df).points.y_hat.tolist()
        [3.0]
        """
        with _boundary():
            batch = self._engine.update(df)
        return _selection_view(df, self._engine._options, batch)
