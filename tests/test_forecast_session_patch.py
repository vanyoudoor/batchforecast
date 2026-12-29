"""Tests for atomic transactional Forecaster.session().patch()."""

from __future__ import annotations

from dataclasses import fields
import pickle

import numpy as np
import pandas as pd
import pytest

import batchforecast_baselines
import batchforecast_eval
from batchforecast.models import CrostonClassic, Naive, SeasonalNaive
from batchforecast.pro import CacheReport, ForecastError, Forecaster, Selection, friendly_errors


def _int_store(uid: int | str, start: int = 0, n: int = 14, base: float | None = None) -> pd.DataFrame:
    if base is None:
        base = (int(uid) if isinstance(uid, int) else sum(ord(c) for c in uid)) * 100.0
    return pd.DataFrame({
        "unique_id": [uid] * n,
        "ds": np.arange(start, start + n, dtype=np.int64),
        "y": base + np.arange(start, start + n, dtype=float),
    })


def _cal_store(
    uid: int | str,
    start: str = "2020-01-01",
    n: int = 14,
    freq: str = "D",
    unit: str = "us",
    base: float = 100.0,
    offset: int = 0,
) -> pd.DataFrame:
    # Specify unit explicitly so pandas 2.2 (default ns) does not raise OutOfBoundsDatetime
    # before patch() runs for out-of-ns-range dates such as years 1600 and 2500.
    range_unit = unit if unit in ("s", "ms", "us", "ns") else "us"
    dates = pd.date_range(start, periods=n, freq=freq, unit=range_unit).to_numpy(dtype=f"datetime64[{unit}]")
    return pd.DataFrame({
        "unique_id": [uid] * n,
        "ds": dates,
        "y": base + np.arange(offset, offset + n, dtype=float),
    })


def _assert_matches_cold(fc: Forecaster, batch: Selection, full_df: pd.DataFrame, opts: dict) -> None:
    cold = fc.select(full_df, errors="isolate", **opts)
    assert batch.status == "ok"
    assert batch.failures == ()
    assert batch.status == cold.status
    assert batch.failures == cold.failures
    for field in fields(Selection):
        table = getattr(batch, field.name)
        ref = getattr(cold, field.name)
        if isinstance(ref, pd.DataFrame):
            pd.testing.assert_frame_equal(table, ref, check_exact=True)
        elif ref is None:
            assert table is None
        else:
            assert table == ref


def _apply_ref(df: pd.DataFrame, *, append=None, correct=None, add=None, remove=None) -> pd.DataFrame:
    out = df.copy()
    if remove is not None:
        out = out[~out["unique_id"].isin(list(remove))].copy()
    if correct is not None:
        corr_idx = correct.set_index(["unique_id", "ds"])["y"]
        out_idx = out.set_index(["unique_id", "ds"])
        out_idx.loc[corr_idx.index, "y"] = corr_idx.values
        out = out_idx.reset_index()
    if append is not None:
        out = pd.concat([out, append], ignore_index=True)
    if add is not None:
        out = pd.concat([out, add], ignore_index=True)
    return out


@pytest.fixture
def calls(monkeypatch):
    log: list[int] = []
    for name in ("forecast_series", "forecast_with_intervals"):
        original = getattr(batchforecast_baselines, name)

        def count(y, *args, func=original, **kwargs):
            log.append(int(round(y[0] // 100)))
            return func(y, *args, **kwargs)

        monkeypatch.setattr(batchforecast_baselines, name, count)
    return log


def test_patch_precondition_uninitialized_partial_failed_and_recovery(calls):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1)
    session = fc.session(**opts)
    df1 = _int_store(1, 0, 14)
    df2 = _int_store(2, 0, 14)
    full = pd.concat([df1, df2], ignore_index=True)

    # Uninitialized session rejects patch.
    with pytest.raises(ForecastError) as err:
        session.patch(append=_int_store(1, 14, 1))
    assert err.value.code == "session_not_ready"
    assert err.value.stage == "session"
    assert err.value.context["status"] == "uninitialized"

    # Healthy update enables patch.
    session.update(full)

    # Partial update blocks patch so failed entity 2 is never silently dropped.
    broken_partial = full.copy()
    broken_partial.loc[broken_partial["unique_id"] == 2, "y"] = np.nan
    partial = session.update(broken_partial)
    assert partial.status == "partial"
    with pytest.raises(ForecastError) as err:
        session.patch(append=_int_store(1, 14, 1))
    assert err.value.code == "session_not_ready"
    assert err.value.context["status"] == "partial"
    assert err.value.context["failure_count"] == 1
    with pytest.raises(ForecastError) as err:
        session.patch(remove=[2])
    assert err.value.code == "session_not_ready"

    # Failed update also blocks patch.
    broken_all = full.copy()
    broken_all["y"] = np.nan
    failed = session.update(broken_all)
    assert failed.status == "failed"
    with pytest.raises(ForecastError) as err:
        session.patch(add=_int_store(3, 0, 14))
    assert err.value.code == "session_not_ready"
    assert err.value.context["status"] == "failed"
    assert err.value.context["failure_count"] == 2

    # Recover with healthy update, then patch works again.
    session.update(full)
    calls.clear()
    app = _int_store(1, 14, 1)
    res = session.patch(append=app)
    assert res.cache_report == CacheReport(reused=(2,), recomputed=(1,), evicted=())
    assert calls == [1, 1]
    _assert_matches_cold(fc, res, _apply_ref(full, append=app), opts)


def test_omitted_entities_not_deleted_and_combined_transaction(calls):
    fc = Forecaster(models={"last": Naive(), "season": SeasonalNaive(2)}, freq=1)
    opts = dict(h=3, backtest_h=2, windows=2, step=2, metric="mse", levels=[80])
    session = fc.session(**opts)
    full = pd.concat([_int_store(uid, 0, 14) for uid in (1, 2, 3, 4, 5)], ignore_index=True)
    session.update(full)

    # Append only store 1; stores 2..5 stay intact and reused.
    calls.clear()
    app1 = _int_store(1, 14, 2)
    res = session.patch(append=app1.iloc[::-1])  # Shuffled tail is valid.
    assert res.cache_report == CacheReport(reused=(2, 3, 4, 5), recomputed=(1,), evicted=())
    assert calls == [1] * 6
    full = _apply_ref(full, append=app1)
    _assert_matches_cold(fc, res, full, opts)

    # Same-entity correct + append, plus another append, same-bytes correct, add, and remove in one transaction.
    corr1 = pd.DataFrame({"unique_id": [1, 1], "ds": [2, 10], "y": [155.0, 199.0]})
    app1b = _int_store(1, 16, 1)
    corr2_noop = pd.DataFrame({"unique_id": [2], "ds": [3], "y": [203.0]})  # exact same bytes
    app3 = _int_store(3, 14, 2)
    add6 = _int_store(6, 0, 14)
    calls.clear()
    res = session.patch(
        append=pd.concat([app1b, app3], ignore_index=True),
        correct=pd.concat([corr1, corr2_noop], ignore_index=True),
        add=add6,
        remove=[4],
    )
    assert res.cache_report == CacheReport(
        reused=(2, 5),
        recomputed=(1, 3, 6),
        evicted=(4,),
    )
    assert calls == [1] * 6 + [3] * 6 + [6] * 6
    full = _apply_ref(
        full,
        append=pd.concat([app1b, app3], ignore_index=True),
        correct=pd.concat([corr1, corr2_noop], ignore_index=True),
        add=add6,
        remove=[4],
    )
    _assert_matches_cold(fc, res, full, opts)

    # reselect() works cleanly on patch output and preserves cache_report.
    resel = res.reselect(metric="mae")
    assert resel.cache_report == res.cache_report
    _assert_matches_cold(fc, resel, full, {**opts, "metric": "mae"})


def test_correct_signed_zero_and_explicit_overwrite(calls):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=1, windows=1)
    session = fc.session(**opts)
    df = _int_store(1, 0, 14, base=0.0)
    df.loc[13, "y"] = 0.0
    session.update(df)

    # Flip +0.0 -> -0.0 triggers recompute and preserves sign bit.
    calls.clear()
    corr_neg_zero = pd.DataFrame({"unique_id": [1], "ds": [13], "y": [-0.0]})
    res = session.patch(correct=corr_neg_zero)
    assert res.cache_report == CacheReport(reused=(), recomputed=(1,), evicted=())
    assert calls == [0, 0]
    assert np.signbit(res.forecast["forecast"].iloc[0])

    # Explicit overwrite of the same key with exact same -0.0 hits cache.
    calls.clear()
    res2 = session.patch(correct=corr_neg_zero)
    assert res2.cache_report == CacheReport(reused=(1,), recomputed=(), evicted=())
    assert calls == []
    assert np.signbit(res2.forecast["forecast"].iloc[0])

    # Explicit overwrite with a new value succeeds (no version/stale check).
    res3 = session.patch(correct=pd.DataFrame({"unique_id": [1], "ds": [13], "y": [42.0]}))
    assert res3.forecast["forecast"].iloc[0] == 42.0


def test_all_conflicts_reject_atomically_and_next_patch_works(calls):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1)
    session = fc.session(**opts)
    full = pd.concat([_int_store(1, 0, 14), _int_store(2, 0, 14)], ignore_index=True)
    session.update(full)

    bad_cases = [
        ("invalid_option", "patch", dict()),
        ("patch_conflict", "unknown_entity", dict(append=_int_store(99, 14, 1))),
        ("patch_conflict", "unknown_entity", dict(correct=_int_store(99, 0, 1))),
        ("patch_conflict", "unknown_entity", dict(remove=[99])),
        ("patch_conflict", "entity_exists", dict(add=_int_store(1, 0, 14))),
        ("patch_conflict", "key_exists", dict(append=_int_store(1, 13, 1))),  # replay existing tail
        ("patch_conflict", "key_exists", dict(append=pd.concat([_int_store(1, 12, 1), _int_store(1, 14, 1)]))),
        ("patch_conflict", "not_after_tail", dict(append=_int_store(1, -1, 1))),
        ("missing_time", None, dict(append=_int_store(1, 15, 1))),  # gap after tail
        ("missing_time", None, dict(append=pd.DataFrame({"unique_id": [1, 1], "ds": [14, 16], "y": [1.0, 2.0]}))),
        ("duplicate_time", None, dict(append=pd.DataFrame({"unique_id": [1, 1], "ds": [14, 14], "y": [1.0, 2.0]}))),
        ("duplicate_time", None, dict(correct=pd.DataFrame({"unique_id": [1, 1], "ds": [2, 2], "y": [1.0, 2.0]}))),
        ("duplicate_time", None, dict(add=pd.DataFrame({"unique_id": [3, 3], "ds": [0, 0], "y": [1.0, 2.0]}))),
        ("missing_time", None, dict(add=pd.DataFrame({"unique_id": [3, 3], "ds": [0, 2], "y": [1.0, 2.0]}))),
        ("patch_conflict", "missing_key", dict(correct=_int_store(1, 14, 1))),
        # Cannot correct a key that is only being appended in the same patch.
        ("patch_conflict", "missing_key", dict(append=_int_store(1, 14, 1), correct=_int_store(1, 14, 1))),
        ("patch_conflict", "remove_all_entities", dict(remove=[1, 2])),
        # Cross-operation conflicts.
        ("patch_conflict", "cross_operation_conflict", dict(remove=[1], append=_int_store(1, 14, 1))),
        ("patch_conflict", "cross_operation_conflict", dict(remove=[1], correct=_int_store(1, 0, 1))),
        ("patch_conflict", "cross_operation_conflict", dict(remove=[1], add=_int_store(1, 0, 14))),
        ("patch_conflict", "cross_operation_conflict", dict(add=_int_store(3, 0, 14), append=_int_store(3, 14, 1))),
        ("patch_conflict", "cross_operation_conflict", dict(add=_int_store(3, 0, 14), correct=_int_store(3, 0, 1))),
        # Mixed valid op + conflicting op in same batch rejects entire batch.
        ("patch_conflict", "unknown_entity", dict(append=_int_store(1, 14, 1), remove=[99])),
        ("patch_conflict", "key_exists", dict(add=_int_store(3, 0, 14), append=_int_store(2, 13, 1))),
    ]
    for code, reason, kwargs in bad_cases:
        calls.clear()
        with pytest.raises(ForecastError) as err:
            session.patch(**kwargs)
        assert err.value.code == code, (kwargs, err.value)
        if reason is not None and code == "patch_conflict":
            assert err.value.context["reason"] == reason
        assert calls == []

    # Invalid remove containers.
    for bad_remove in ([], [1, 1], "1", b"1", {1}, np.array([[1]]), [True], [1.0], ["1"], [1, "2"], (i for i in [1])):
        with pytest.raises(ForecastError) as err:
            session.patch(remove=bad_remove)
        assert err.value.code == "invalid_option"
        assert err.value.context["parameter"] == "remove"

    # Next valid patch succeeds; replaying that appended key afterwards fails without changing state.
    app = _int_store(1, 14, 1)
    res = session.patch(append=app)
    full = _apply_ref(full, append=app)
    _assert_matches_cold(fc, res, full, opts)

    with pytest.raises(ForecastError) as err:
        session.patch(append=app)
    assert err.value.code == "patch_conflict"
    assert err.value.context["reason"] == "key_exists"

    app2 = _int_store(1, 15, 1)
    res2 = session.patch(append=app2)
    full = _apply_ref(full, append=app2)
    _assert_matches_cold(fc, res2, full, opts)


def test_bad_values_and_anti_coercion(calls):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1)
    session = fc.session(**opts)
    full = pd.concat([_int_store(1, 0, 14), _int_store(2, 0, 14)], ignore_index=True)
    session.update(full)

    bad_tables = [
        full.iloc[:0],
        pd.DataFrame({"unique_id": [1], "ds": [14], "y": [np.nan]}),
        pd.DataFrame({"unique_id": [1], "ds": [14], "y": [np.inf]}),
        pd.DataFrame({"unique_id": [1], "ds": [14], "y": [-np.inf]}),
        pd.DataFrame({"unique_id": [1], "ds": [14], "y": [True]}),
        pd.DataFrame({"unique_id": [1], "ds": [14], "y": ["10.0"]}),
        pd.DataFrame({"unique_id": [1], "ds": [14], "y": [(1 << 53) + 1]}),
        pd.DataFrame({"unique_id": [1], "ds": pd.Series([14], dtype=object), "y": [10.0]}).assign(ds=lambda d: d["ds"].astype(float)),
        pd.DataFrame({"unique_id": [1], "ds": [pd.Timestamp("2020-01-01")], "y": [10.0]}),
        pd.DataFrame({"unique_id": [1], "ds": [True], "y": [10.0]}),
        pd.DataFrame({"unique_id": ["1"], "ds": [14], "y": [10.0]}),  # ID type mismatch vs int64 session
        pd.DataFrame({"unique_id": [1, "2"], "ds": [14, 14], "y": [10.0, 20.0]}),  # mixed IDs
        pd.DataFrame({"unique_id": [1], "ds": [14], "y": [10.0], "extra": [1]}),  # extra col
        pd.DataFrame({"unique_id": [1], "ds": [14]}),  # missing col
        pd.DataFrame({"unique_id": [1], "ds": pd.Series([object()], dtype=object), "y": [10.0]}),
        pd.DataFrame({"unique_id": [1], "ds": [14], "y": pd.Series([False], dtype=object)}),
    ]
    for bad in bad_tables:
        calls.clear()
        with pytest.raises(ForecastError) as err:
            session.patch(append=bad)
        assert err.value.code == "invalid_data", (bad, err.value)
        assert err.value.context.get("operation") == "append"
        assert calls == []

    # Invalid container type for append.
    with pytest.raises(ForecastError) as err:
        session.patch(append=[{"unique_id": 1, "ds": 14, "y": 1.0}])
    assert err.value.code == "invalid_data"

    # Session remains healthy and patchable.
    app = _int_store(1, 14, 1)
    res = session.patch(append=app)
    _assert_matches_cold(fc, res, _apply_ref(full, append=app), opts)


def test_fixed_guards_cannot_be_bypassed():
    # expected_ids guard.
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1, expected_ids=[1, 2])
    session = fc.session(**opts)
    full = pd.concat([_int_store(1, 0, 14), _int_store(2, 0, 14)], ignore_index=True)
    session.update(full)

    with pytest.raises(ForecastError) as err:
        session.patch(remove=[2])
    assert err.value.code == "roster_mismatch"
    assert err.value.context == {"missing": [2], "extra": []}

    with pytest.raises(ForecastError) as err:
        session.patch(add=_int_store(3, 0, 14))
    assert err.value.code == "roster_mismatch"
    assert err.value.context == {"missing": [], "extra": [3]}

    with pytest.raises(ForecastError) as err:
        session.patch(remove=[2], add=_int_store(3, 0, 14))
    assert err.value.code == "roster_mismatch"
    assert err.value.context == {"missing": [2], "extra": [3]}

    # Append & correct that preserve roster still succeed.
    app = _int_store(1, 14, 1)
    res = session.patch(append=app)
    _assert_matches_cold(fc, res, _apply_ref(full, append=app), opts)

    # expected_cutoff guard.
    c_opts = dict(h=2, windows=1, expected_cutoff=13)
    c_session = fc.session(**c_opts)
    c_session.update(full)

    with pytest.raises(ForecastError) as err:
        c_session.patch(append=_int_store(1, 14, 1))
    assert err.value.code == "cutoff_mismatch"
    assert err.value.context["entity_id"] == 1

    with pytest.raises(ForecastError) as err:
        c_session.patch(add=_int_store(3, 0, 12))
    assert err.value.code == "cutoff_mismatch"
    assert err.value.context["entity_id"] == 3

    # Correct keeping cutoff=13 passes.
    corr = pd.DataFrame({"unique_id": [1], "ds": [5], "y": [999.0]})
    res_c = c_session.patch(correct=corr)
    _assert_matches_cold(fc, res_c, _apply_ref(full, correct=corr), c_opts)


def test_model_history_negative_overflow_and_unexpected_rollback(monkeypatch):
    # Negative observation on Croston rejects entire batch without changing state.
    fc_c = Forecaster(models={"croston": CrostonClassic()}, freq=1)
    s_c = fc_c.session(h=2, windows=1)
    df_c = pd.concat([_int_store(1, 0, 14, base=10.0), _int_store(2, 0, 14, base=20.0)], ignore_index=True)
    s_c.update(df_c)
    with pytest.raises(ForecastError) as err:
        s_c.patch(
            append=_int_store(1, 14, 1, base=10.0),
            correct=pd.DataFrame({"unique_id": [2], "ds": [5], "y": [-1.0]}),
        )
    assert err.value.code == "negative_observation"
    res_c = s_c.patch(append=_int_store(1, 14, 1, base=10.0))
    _assert_matches_cold(fc_c, res_c, _apply_ref(df_c, append=_int_store(1, 14, 1, base=10.0)), dict(h=2, windows=1))

    # Insufficient history on add rejects entire batch.
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1)
    s = fc.session(**opts)
    df = pd.concat([_int_store(1, 0, 14), _int_store(2, 0, 14)], ignore_index=True)
    s.update(df)
    with pytest.raises(ForecastError) as err:
        s.patch(append=_int_store(1, 14, 1), add=_int_store(3, 0, 2))
    assert err.value.code == "insufficient_history"

    # Computation failure and unexpected KeyError leave state intact.
    error_cls = None
    original = batchforecast_baselines.forecast_series

    def maybe_fail(y, *args):
        uid = int(round(y[0] // 100))
        if error_cls is not None and uid == 2:
            raise error_cls("boom")
        return original(y, *args)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", maybe_fail)
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1)
    s = fc.session(**opts)
    df = pd.concat([_int_store(1, 0, 14), _int_store(2, 0, 14)], ignore_index=True)
    s.update(df)
    with pytest.raises(ForecastError) as err:
        s.patch(append=_int_store(1, 14, 1), add=_int_store(3, 0, 2))
    assert err.value.code == "insufficient_history"

    error_cls = RuntimeError
    with pytest.raises(ForecastError) as err:
        s.patch(append=pd.concat([_int_store(1, 14, 1), _int_store(2, 14, 1)]))
    assert err.value.code == "computation_failed"

    error_cls = KeyError
    with pytest.raises(KeyError, match="boom"):
        s.patch(append=pd.concat([_int_store(1, 14, 1), _int_store(2, 14, 1)]))

    # View build failure leaves previous state intact.
    error_cls = None
    def boom_build(batch, report):
        raise ValueError("build failed")
    with pytest.raises(ValueError, match="build failed"):
        s._engine._patch_view(
            append=_int_store(1, 14, 1),
            correct=None,
            add=None,
            remove=None,
            load_table=lambda x: x,
            build=boom_build,
        )

    # Next valid patch commits cleanly against original snapshot (14 rows each).
    app = _int_store(1, 14, 1)
    res = s.patch(append=app)
    _assert_matches_cold(fc, res, _apply_ref(df, append=app), opts)


def test_patch_edge_cases_calibration_window_total_int64_max_and_csv_errors(tmp_path):
    # Global failure in update() leaves previous healthy snapshot patchable.
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=2, score_unit="window_total", levels=[80, 90], calibration_windows=2)
    s = fc.session(**opts)
    full = pd.concat([_int_store(1, 0, 14), _int_store(2, 0, 14)], ignore_index=True)
    s.update(full)
    with pytest.raises(ForecastError) as err:
        s.update(full.iloc[:0])
    assert err.value.code == "invalid_data"
    app = _int_store(1, 14, 1)
    res = s.patch(append=app)
    full = _apply_ref(full, append=app)
    _assert_matches_cold(fc, res, full, opts)
    assert res.calibration_meta is not None
    assert res.calibration_meta.calibration_windows == 2

    # update() after patch() reuses cached entities from the patch.
    res_upd = s.update(full)
    assert res_upd.cache_report == CacheReport(reused=(1, 2), recomputed=(), evicted=())
    _assert_matches_cold(fc, res_upd, full, opts)

    # Removing an entity does not keep it in snapshot state.
    res_rm = s.patch(remove=[2])
    assert list(s._engine._state.snapshot.keys()) == [1]
    assert res_rm.cache_report == CacheReport(reused=(1,), recomputed=(), evicted=(2,))

    # CSV correct and add (with UTF-8 BOM and CRLF), plus malformed CSV rollback.
    fc_s = Forecaster(models={"last": Naive()}, freq="D")
    opts_s = dict(h=2, windows=1)
    s_s = fc_s.session(**opts_s)
    df_s = _cal_store("A", "2020-01-01", 14, freq="D", unit="us", base=100.0)
    s_s.update(df_s)
    corr_csv = tmp_path / "corr.csv"
    corr_csv.write_bytes(b"\xef\xbb\xbfunique_id,ds,y\r\nA,2020-01-05,199.0\r\n")
    add_csv = tmp_path / "add.csv"
    add_rows = ["unique_id,ds,y"] + [
        f"B,2020-01-{d:02d},{200 + d - 1}.0" for d in range(1, 15)
    ]
    add_csv.write_text("\n".join(add_rows) + "\n", encoding="utf-8")
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("unique_id,ds,y\nA,2020-01-15,nan\n", encoding="utf-8")
    with pytest.raises(ForecastError) as err:
        s_s.patch(append=bad_csv, correct=corr_csv)
    assert err.value.code == "invalid_data"
    res_s = s_s.patch(correct=corr_csv, add=add_csv)
    assert res_s.cache_report == CacheReport(reused=(), recomputed=("A", "B"), evicted=())
    df_exp = _apply_ref(
        df_s,
        correct=pd.DataFrame({"unique_id": ["A"], "ds": np.array(["2020-01-05"], dtype="datetime64[us]"), "y": [199.0]}),
        add=_cal_store("B", "2020-01-01", 14, freq="D", unit="us", base=200.0),
    )
    _assert_matches_cold(fc_s, res_s, df_exp, opts_s)

    # remove accepts tuple, 1D ndarray, Index, Series, and np.int64; Int64 nullable patch IDs work.
    s_rm = Forecaster(models={"last": Naive()}, freq=1).session(h=2, windows=1)
    base_rm = pd.concat([_int_store(i, 0, 14) for i in (1, 2, 3, 4, 5)], ignore_index=True)
    s_rm.update(base_rm)
    for rm_arg in ((np.int64(5),), np.array([4], dtype=np.int64), pd.Index([3]), pd.Series([2], dtype="Int64")):
        r = s_rm.patch(remove=rm_arg)
        assert r.status == "ok"
    assert list(r.summary["unique_id"]) == [1]

    # Nullable Int64 IDs in add table match int64 session.
    add_nullable = _int_store(9, 0, 14)
    add_nullable["unique_id"] = pd.Series(add_nullable["unique_id"], dtype="Int64")
    r_add = s_rm.patch(add=add_nullable)
    assert list(r_add.summary["unique_id"]) == [1, 9]

    # Cross-unit datetime64[D] (normalized to [s] by pandas DataFrame) <-> datetime64[ns] lossless and overflow boundaries.
    fc_d = Forecaster(models={"last": Naive()}, freq="D")
    s_d = fc_d.session(h=2, windows=1)
    s_d.update(_cal_store(1, "2020-01-01", 14, freq="D", unit="ns"))
    r_day = s_d.patch(append=_cal_store(1, "2020-01-15", 1, freq="D", unit="D", base=114.0))
    assert r_day.forecast["ds"].dtype == np.dtype("datetime64[ns]")
    for bad_start in ("1600-01-01", "2500-01-01"):
        bad_df = _cal_store(2, bad_start, 14, freq="D", unit="D", base=200.0)
        assert bad_df["ds"].dtype.kind == "M" and bad_df["ds"].dtype != np.dtype("datetime64[ns]")
        with pytest.raises(ForecastError) as err:
            s_d.patch(add=bad_df)
        assert err.value.code == "invalid_data"
        assert err.value.context["field"] == "ds"
        assert "overflows" in str(err.value)

    # int64 extreme boundary: gap before int64_max raises missing_time; reaching int64_max triggers time_overflow.
    imax = (1 << 63) - 1
    s_max = Forecaster(models={"last": Naive()}, freq=1).session(h=2, windows=1)
    s_max.update(_int_store(1, imax - 15, 14, base=100.0))  # ends at imax - 2
    with pytest.raises(ForecastError) as err:
        s_max.patch(append=pd.DataFrame({"unique_id": [1], "ds": np.array([imax], dtype=np.int64), "y": [115.0]}))
    assert err.value.code == "missing_time"
    with pytest.raises(ForecastError) as err:
        s_max.patch(append=pd.DataFrame({"unique_id": [1, 1], "ds": np.array([imax - 1, imax], dtype=np.int64), "y": [114.0, 115.0]}))
    assert err.value.code == "time_overflow"
    # Reaching imax - 2 -> imax - 1 is still too close for h=2 -> time_overflow.
    with pytest.raises(ForecastError) as err:
        s_max.patch(append=pd.DataFrame({"unique_id": [1], "ds": np.array([imax - 1], dtype=np.int64), "y": [114.0]}))
    assert err.value.code == "time_overflow"


def test_alias_isolation_after_successful_patch():
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1, levels=[80])
    session = fc.session(**opts)
    df = pd.concat([_int_store(1, 0, 14), _int_store(2, 0, 14)], ignore_index=True)
    session.update(df)

    app = _int_store(1, 14, 1)
    rm = [2]
    res = session.patch(append=app)

    # Mutate caller input DataFrames and remove list.
    app.iloc[0, 2] = -999.0
    rm.append(1)

    # Mutate every returned table, column metadata, index metadata, and drop columns.
    for name in ("history", "scores", "candidates", "forecast", "summary"):
        table = getattr(res, name)
        table.iloc[:, 0] = -1
        table.columns.name = "mutated"
        table.index.name = "mutated"
        del table[table.columns[-1]]

    # Subsequent patch reusing store 2 and extending store 1 must match untouched cold run.
    expected = _apply_ref(df, append=_int_store(1, 14, 1))
    app2 = _int_store(1, 15, 1)
    res2 = session.patch(append=app2)
    assert res2.cache_report == CacheReport(reused=(2,), recomputed=(1,), evicted=())
    _assert_matches_cold(fc, res2, _apply_ref(expected, append=app2), opts)


def test_string_ids_csv_patch_and_calendar_frequencies(tmp_path):
    # String IDs including leading zeros and "NA", plus CSV patch input.
    fc_s = Forecaster(models={"last": Naive()}, freq="D")
    opts_s = dict(h=2, windows=1)
    s_s = fc_s.session(**opts_s)
    df_s = pd.concat([
        _cal_store("001", "2020-01-01", 14, freq="D", unit="us", base=100.0),
        _cal_store("NA", "2020-01-01", 14, freq="D", unit="us", base=200.0),
    ], ignore_index=True)
    s_s.update(df_s)

    csv_append = tmp_path / "append.csv"
    csv_append.write_text("unique_id,ds,y\n001,2020-01-15,114.0\n", encoding="utf-8")
    res_s = s_s.patch(append=csv_append)
    assert res_s.cache_report == CacheReport(reused=("NA",), recomputed=("001",), evicted=())
    df_s = _apply_ref(df_s, append=_cal_store("001", "2020-01-15", 1, freq="D", unit="us", base=114.0))
    _assert_matches_cold(fc_s, res_s, df_s, opts_s)

    # Mismatched CSV string IDs against int64 session are rejected.
    fc_i = Forecaster(models={"last": Naive()}, freq="D")
    s_i = fc_i.session(h=2, windows=1)
    s_i.update(_cal_store(1, "2020-01-01", 14, freq="D", unit="ns"))
    csv_int = tmp_path / "int_as_str.csv"
    csv_int.write_text("unique_id,ds,y\n1,2020-01-15,114.0\n", encoding="utf-8")
    with pytest.raises(ForecastError) as err:
        s_i.patch(append=csv_int)
    assert err.value.code == "invalid_data"
    assert err.value.context["field"] == "unique_id"

    # Lossless cross-unit datetime conversion (us -> ns) succeeds; overflowing unit conversion (us year 2500 -> ns) fails.
    app_us = _cal_store(1, "2020-01-15", 1, freq="D", unit="us", base=114.0)
    res_ns = s_i.patch(append=app_us)
    assert res_ns.forecast["ds"].dtype == np.dtype("datetime64[ns]")
    bad_us = _cal_store(2, "2500-01-01", 14, freq="D", unit="us", base=200.0)
    assert bad_us["ds"].dtype == np.dtype("datetime64[us]")
    with pytest.raises(ForecastError) as err:
        s_i.patch(add=bad_us)
    assert err.value.code == "invalid_data"
    assert err.value.context["field"] == "ds"
    assert "overflows" in str(err.value)

    # Non-midnight timestamp on daily frequency rejected.
    bad_mid = pd.DataFrame({
        "unique_id": [1],
        "ds": np.array(["2020-01-16T01:00:00"], dtype="datetime64[s]"),
        "y": [115.0],
    })
    with pytest.raises(ForecastError) as err:
        s_i.patch(append=bad_mid)
    assert err.value.code == "invalid_data"

    # Monthly (ME), hourly (h), and weekly (W-MON) patch smoke tests.
    for freq, start, next_start, unit in [
        ("h", "2020-01-01 00:00", "2020-01-01 14:00", "s"),
        ("ME", "2020-01-31", "2021-03-31", "ms"),
        ("W-MON", "2020-01-06", "2020-04-13", "us"),
    ]:
        fc_c = Forecaster(models={"last": Naive()}, freq=freq)
        opts_c = dict(h=2, windows=1)
        s_c = fc_c.session(**opts_c)
        df_c = _cal_store("s1", start, 14, freq=freq, unit=unit, base=100.0)
        s_c.update(df_c)
        app_c = _cal_store("s1", next_start, 2, freq=freq, unit=unit, base=100.0, offset=14)
        res_c = s_c.patch(append=app_c)
        assert res_c.forecast["ds"].dtype == np.dtype(f"datetime64[{unit}]")
        _assert_matches_cold(fc_c, res_c, _apply_ref(df_c, append=app_c), opts_c)


def test_patch_guards_pickle_and_friendly_errors(monkeypatch):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    session = fc.session(h=2, windows=1)
    with pytest.raises(TypeError):
        pickle.dumps(session)
    with pytest.raises(SystemExit) as exit_err:
        with friendly_errors():
            session.patch(append=_int_store(1, 14, 1))
    assert "session_not_ready" in str(exit_err.value)

    session.update(_int_store(1, 0, 14))
    with pytest.raises(SystemExit) as exit_err2:
        with friendly_errors():
            session.patch(append=_int_store(1, 13, 1))
    assert "patch_conflict" in str(exit_err2.value)

    for package, name in [(batchforecast_baselines, "forecast_series"), (batchforecast_eval, "evaluate_and_select")]:
        with monkeypatch.context() as patch:
            patch.setattr(package, name, lambda *a, **kw: None)
            with pytest.raises(RuntimeError, match="implementation changed"):
                session.patch(append=_int_store(1, 14, 1))
