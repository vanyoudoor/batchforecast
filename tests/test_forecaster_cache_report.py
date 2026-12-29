"""Read-only Selection.cache_report, call-count alignment, and transaction rollback tests."""

from copy import copy, deepcopy
from dataclasses import FrozenInstanceError, fields
import gc

import numpy as np
import pandas as pd
import pytest

import batchforecast._forecaster as fc_mod
from batchforecast.models import Naive, SeasonalNaive, WindowAverage
from batchforecast.pro import ForecastError, Forecaster, Selection
import batchforecast_baselines


def store(uid, y):
    return pd.DataFrame({
        "unique_id": uid,
        "ds": list(range(1, len(y) + 1)),
        "y": np.array(y, dtype=np.float64),
    })


def fc_pair():
    return Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq=1)


def call_ids(monkeypatch):
    """Track entity IDs passed to baseline forecasting routines using leading value marker."""
    seen: list[int] = []
    for name in ("forecast_series", "forecast_with_intervals"):
        orig = getattr(batchforecast_baselines, name)

        def spy(y, *args, _orig=orig, **kwargs):
            seen.append(int(y[0] // 100))
            return _orig(y, *args, **kwargs)

        monkeypatch.setattr(batchforecast_baselines, name, spy)
    return seen


def check_report(sel: Selection, *, reused=(), recomputed=(), evicted=()):
    rep = sel.cache_report
    assert rep is not None
    assert type(rep.reused) is tuple and rep.reused == reused
    assert type(rep.recomputed) is tuple and rep.recomputed == recomputed
    assert type(rep.evicted) is tuple and rep.evicted == evicted
    assert set(rep.reused).isdisjoint(rep.recomputed)
    assert sorted(rep.reused + rep.recomputed) == sel.summary["unique_id"].tolist()


def test_cache_report_lifecycle_and_actual_call_counts(monkeypatch):
    calls = call_ids(monkeypatch)
    fc = fc_pair()
    s = fc.session(h=2, windows=1, levels=[80])
    a = store("A", [100, 101, 102, 103, 104])
    b = store("B", [200, 201, 202, 203, 204])
    c = store("C", [300, 301, 302, 303, 304])

    calls.clear()
    r1 = s.update(pd.concat([b, a], ignore_index=True))
    assert r1.status == "ok" and r1.failures == ()
    check_report(r1, reused=(), recomputed=("A", "B"), evicted=())
    assert calls == [1] * 4 + [2] * 4

    calls.clear()
    reordered = pd.concat([b, a], ignore_index=True).iloc[::-1].set_axis(range(100, 110))
    r2 = s.update(reordered)
    check_report(r2, reused=("A", "B"), recomputed=(), evicted=())
    assert calls == []

    calls.clear()
    b_mod = b.copy()
    b_mod.iloc[-1, 2] = 299.0
    r3 = s.update(pd.concat([c, b_mod, a], ignore_index=True))
    check_report(r3, reused=("A",), recomputed=("B", "C"), evicted=())
    assert calls == [2] * 4 + [3] * 4

    calls.clear()
    r4 = s.update(pd.concat([a, b_mod], ignore_index=True))
    check_report(r4, reused=("A", "B"), recomputed=(), evicted=("C",))
    assert calls == []

    calls.clear()
    a_bad = a.drop(index=2)
    r5 = s.update(pd.concat([a_bad, b_mod], ignore_index=True))
    assert r5.status == "partial" and [f.entity_id for f in r5.failures] == ["A"]
    check_report(r5, reused=("B",), recomputed=(), evicted=("A",))
    assert calls == []

    calls.clear()
    r6 = s.update(pd.concat([a_bad, b_mod], ignore_index=True))
    assert r6.status == "partial" and [f.entity_id for f in r6.failures] == ["A"]
    check_report(r6, reused=("B",), recomputed=(), evicted=())
    assert calls == []

    calls.clear()
    r7 = s.update(pd.concat([a, b_mod], ignore_index=True))
    assert r7.status == "ok" and r7.failures == ()
    check_report(r7, reused=("B",), recomputed=("A",), evicted=())
    assert calls == [1] * 4

    calls.clear()
    b_bad = b_mod.drop(index=1)
    r8 = s.update(pd.concat([a_bad, b_bad], ignore_index=True))
    assert r8.status == "failed" and [f.entity_id for f in r8.failures] == ["A", "B"]
    check_report(r8, reused=(), recomputed=(), evicted=("A", "B"))
    assert calls == []

    r9 = s.update(pd.concat([a_bad, b_bad], ignore_index=True))
    assert r9.status == "failed"
    check_report(r9, reused=(), recomputed=(), evicted=())

    calls.clear()
    r10 = s.update(pd.concat([a, b_mod], ignore_index=True))
    assert r10.status == "ok"
    check_report(r10, reused=(), recomputed=("A", "B"), evicted=())
    assert calls == [1] * 4 + [2] * 4


def test_failed_fit_still_evicts_and_notes_attempt(monkeypatch):
    calls = []
    fail_b = [False]
    orig = batchforecast_baselines.forecast_series

    def maybe_fail(y, spec, h):
        calls.append(int(y[0] // 100))
        if fail_b[0] and int(y[0] // 100) == 2:
            raise RuntimeError("boom")
        return orig(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", maybe_fail)
    s = fc_pair().session(h=2, windows=1)
    df = pd.concat([store("A", [100, 101, 102, 103, 104]), store("B", [200, 201, 202, 203, 204])], ignore_index=True)

    r1 = s.update(df)
    check_report(r1, reused=(), recomputed=("A", "B"), evicted=())

    calls.clear()
    fail_b[0] = True
    df2 = df.copy()
    df2.loc[df2.unique_id == "B", "y"] += 1.0
    r2 = s.update(df2)
    assert r2.status == "partial" and [f.entity_id for f in r2.failures] == ["B"]
    assert r2.failures[0].code == "computation_failed"
    assert 2 in calls and 1 not in calls
    check_report(r2, reused=("A",), recomputed=(), evicted=("B",))


def test_transaction_rollback_on_rejections_and_build_failures(monkeypatch):
    calls = call_ids(monkeypatch)
    fail_view = [False]
    fail_report = [False]
    crash_a = [False]
    orig_view = fc_mod._selection_view
    orig_report = fc_mod.CacheReport
    orig_fs = batchforecast_baselines.forecast_series

    def guarded_view(*args, **kwargs):
        if fail_view[0]:
            raise RuntimeError("view build failed")
        return orig_view(*args, **kwargs)

    def guarded_report(*args, **kwargs):
        if fail_report[0]:
            raise RuntimeError("report build failed")
        return orig_report(*args, **kwargs)

    def guarded_fs(y, spec, h):
        if crash_a[0] and int(y[0] // 100) == 1:
            raise KeyError("unexpected bug")
        return orig_fs(y, spec, h)

    monkeypatch.setattr(fc_mod, "_selection_view", guarded_view)
    monkeypatch.setattr(fc_mod, "CacheReport", guarded_report)
    monkeypatch.setattr(batchforecast_baselines, "forecast_series", guarded_fs)

    fc = fc_pair()
    s = fc.session(h=2, windows=1, expected_ids=["A", "B"])
    a = store("A", [100, 101, 102, 103, 104])
    b = store("B", [200, 201, 202, 203, 204])
    df = pd.concat([a, b], ignore_index=True)

    r1 = s.update(df)
    check_report(r1, reused=(), recomputed=("A", "B"), evicted=())

    calls.clear()
    with pytest.raises(ForecastError) as err:
        s.update(a)
    assert err.value.code == "roster_mismatch" and calls == []

    with pytest.raises(ForecastError) as err:
        s.update(df.iloc[:0])
    assert err.value.code == "roster_mismatch"

    with pytest.raises(ForecastError) as err:
        s.update(df.astype({"ds": float}))
    assert err.value.code == "invalid_data"

    b_new = b.copy()
    b_new.iloc[-1, 2] = 299.0
    df_new = pd.concat([a, b_new], ignore_index=True)
    calls.clear()
    fail_view[0] = True
    with pytest.raises(RuntimeError, match="view build failed"):
        s.update(df_new)
    fail_view[0] = False
    assert calls == [2] * 4

    calls.clear()
    r_prev = s.update(df)
    check_report(r_prev, reused=("A", "B"), recomputed=(), evicted=())
    assert calls == []

    calls.clear()
    fail_report[0] = True
    with pytest.raises(RuntimeError, match="report build failed"):
        s.update(df_new)
    fail_report[0] = False
    assert calls == [2] * 4

    calls.clear()
    r_new = s.update(df_new)
    check_report(r_new, reused=("A",), recomputed=("B",), evicted=())
    assert calls == [2] * 4

    a_new = a.copy()
    a_new.iloc[-1, 2] = 199.0
    crash_a[0] = True
    with pytest.raises(KeyError, match="unexpected bug"):
        s.update(pd.concat([a_new, b_new], ignore_index=True))
    crash_a[0] = False

    calls.clear()
    r_after = s.update(df_new)
    check_report(r_after, reused=("A", "B"), recomputed=(), evicted=())
    assert calls == []

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(batchforecast_baselines, "forecast_series", lambda *args, **kwargs: None)
        with pytest.raises(RuntimeError, match="implementation changed"):
            s.update(df_new)
    calls.clear()
    r_after_imp = s.update(df_new)
    check_report(r_after_imp, reused=("A", "B"), recomputed=(), evicted=())
    assert calls == []


def test_readonly_no_backrefs_reselect_and_isolation(monkeypatch):
    calls = call_ids(monkeypatch)
    fc = fc_pair()
    df = pd.concat([store("A", [100, 106, 104, 103, 103]), store("B", [200, 201])], ignore_index=True)
    s = fc.session(h=2, windows=1)

    non_sess = fc.select(df, h=2, windows=1, errors="isolate")
    assert non_sess.cache_report is None
    assert non_sess.reselect(score_unit="window_total").cache_report is None
    cold_ok = fc.select(store("A", [100, 106, 104, 103, 103]), h=2, windows=1)
    assert cold_ok.cache_report is None

    r0 = s.update(df)
    check_report(r0, reused=(), recomputed=("A",), evicted=())
    assert repr(r0) == repr(non_sess)
    assert "cache_report" not in {f.name for f in fields(r0)}

    with pytest.raises(AttributeError):
        r0.cache_report = None  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del r0.cache_report  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        r0.cache_report.reused = ("Z",)  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        r0.cache_report.extra = 1  # type: ignore[attr-defined]

    referents = gc.get_referents(r0.cache_report)
    for ref in referents:
        assert not isinstance(ref, (pd.DataFrame, Selection, Forecaster))
        assert ref is not s and ref is not s._engine

    calls.clear()
    r1 = r0.reselect(score_unit="window_total", metric="mse")
    assert calls == []
    assert r1.cache_report is r0.cache_report
    assert copy(r1).cache_report is r0.cache_report
    assert deepcopy(r1).cache_report == r0.cache_report

    r0.history.iloc[0, 4] = -999.0
    r0.summary.iloc[0, 2] = -1.0
    r0.failures[0].context.clear()
    check_report(r0, reused=(), recomputed=("A",), evicted=())
    calls.clear()
    r2 = s.update(df)
    check_report(r2, reused=("A",), recomputed=(), evicted=())
    assert calls == []

    manual = Selection(
        history=r0.history, scores=r0.scores, metric="mae",
        score_unit="point", backtest_h=2, windows=1, step=1,
        status="ok", failures=(), forecast=r0.forecast,
        candidates=r0.candidates, summary=r0.summary,
    )
    assert manual.cache_report is None


def test_id_types_extremes_switch_and_signed_zero():
    low, high = -(2**63), 2**63 - 1
    s = fc_pair().session(h=2, windows=1)
    int_df = pd.concat([store(high, [1, 2, 3, 4, 5]), store(low, [2, 3, 4, 5, 6])], ignore_index=True)
    r1 = s.update(int_df)
    check_report(r1, reused=(), recomputed=(low, high), evicted=())

    str_df = pd.concat([store("NA", [1, 2, 3, 4, 5]), store("001", [2, 3, 4, 5, 6])], ignore_index=True)
    r2 = s.update(str_df)
    check_report(r2, reused=(), recomputed=("001", "NA"), evicted=(low, high))

    s_z = fc_pair().session(h=1, windows=1)
    z0 = store("A", [1.0, 2.0, 0.0])
    z1 = store("A", [1.0, 2.0, -0.0])
    check_report(s_z.update(z0), reused=(), recomputed=("A",), evicted=())
    check_report(s_z.update(z1), reused=(), recomputed=("A",), evicted=())


def test_cache_report_dual_optional_auto_ets_and_auto_arima(monkeypatch):
    ets_mod = pytest.importorskip("batchforecast_models.ets")
    arima_mod = pytest.importorskip("batchforecast_models.arima")

    calls: list[str] = []
    for label, mod in (("ets", ets_mod), ("arima", arima_mod)):
        orig = mod.forecast_series

        def spy(*args, _orig=orig, _label=label, **kwargs):
            calls.append(_label)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(mod, "forecast_series", spy)

    y = [10.0 + (i % 4) * 3.0 + 0.2 * i for i in range(28)]
    a = store("A", y)
    b = store("B", [v * 0.5 + (i % 3) for i, v in enumerate(y)])
    fc = Forecaster(models=[ets_mod.AutoETS(4), arima_mod.AutoARIMA(4), WindowAverage(4)], freq=1)
    s = fc.session(h=4, windows=2, step=4)

    calls.clear()
    r1 = s.update(pd.concat([b, a], ignore_index=True))
    check_report(r1, reused=(), recomputed=("A", "B"), evicted=())
    assert calls.count("ets") == 6 and calls.count("arima") == 6

    calls.clear()
    r2 = s.update(pd.concat([a, b], ignore_index=True))
    check_report(r2, reused=("A", "B"), recomputed=(), evicted=())
    assert calls == []

    b_mod = b.copy()
    b_mod.iloc[-1, 2] += 1.0
    calls.clear()
    r3 = s.update(pd.concat([a, b_mod], ignore_index=True))
    check_report(r3, reused=("A",), recomputed=("B",), evicted=())
    assert calls.count("ets") == 3 and calls.count("arima") == 3

    calls.clear()
    r3_tot = r3.reselect(score_unit="window_total")
    assert calls == []
    assert r3_tot.cache_report == r3.cache_report
