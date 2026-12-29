"""Tests for per-call delivery guards (expected_ids / expected_cutoff) on session.update() and session.patch()."""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

import batchforecast_baselines
from batchforecast.models import Naive, SeasonalNaive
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
    range_unit = unit if unit in ("s", "ms", "us", "ns") else "us"
    dates = pd.date_range(start, periods=n, freq=freq, unit=range_unit).to_numpy(dtype=f"datetime64[{unit}]")
    return pd.DataFrame({
        "unique_id": [uid] * n,
        "ds": dates,
        "y": base + np.arange(offset, offset + n, dtype=float),
    })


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


def _assert_matches_cold(
    fc: Forecaster,
    batch: Selection,
    full_df: pd.DataFrame,
    opts: dict,
    *,
    expected_ids=None,
    expected_cutoff=None,
) -> None:
    cold_opts = dict(opts)
    if expected_ids is not None:
        cold_opts["expected_ids"] = expected_ids
    if expected_cutoff is not None:
        cold_opts["expected_cutoff"] = expected_cutoff
    cold = fc.select(full_df, errors="isolate", **cold_opts)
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


def test_update_per_turn_guards_cache_hit_isolation_and_no_persistence(calls):
    fc = Forecaster(models={"last": Naive(), "season": SeasonalNaive(2)}, freq=1)
    opts = dict(h=2, windows=1, levels=[80])
    session = fc.session(**opts)
    df1 = _int_store(1, 0, 14)
    df2 = _int_store(2, 0, 14)
    full = pd.concat([df1, df2], ignore_index=True)

    # Round 1: initial healthy update without guards.
    calls.clear()
    r1 = session.update(full)
    assert r1.status == "ok"
    assert calls == [1] * 4 + [2] * 4
    _assert_matches_cold(fc, r1, full, opts)

    # Round 2: unchanged data hits cache when per-turn guards match.
    calls.clear()
    r2 = session.update(full, expected_ids=[2, 1], expected_cutoff=13)
    assert r2.status == "ok"
    assert r2.cache_report == CacheReport(reused=(1, 2), recomputed=(), evicted=())
    assert calls == []
    _assert_matches_cold(fc, r2, full, opts, expected_ids=[2, 1], expected_cutoff=13)

    # Round 3: explicit None allowed when session has no fixed guard.
    calls.clear()
    r3 = session.update(full, expected_ids=None, expected_cutoff=None)
    assert r3.cache_report == CacheReport(reused=(1, 2), recomputed=(), evicted=())
    assert calls == []
    _assert_matches_cold(fc, r3, full, opts)

    # Round 4: unchanged data with mismatched expected_cutoff fails EVERY cached entity (not silently reused).
    calls.clear()
    r4 = session.update(full, expected_cutoff=12)
    assert r4.status == "failed"
    assert [f.code for f in r4.failures] == ["cutoff_mismatch", "cutoff_mismatch"]
    assert [f.entity_id for f in r4.failures] == [1, 2]
    assert r4.cache_report == CacheReport(reused=(), recomputed=(), evicted=(1, 2))
    assert calls == []
    _assert_matches_cold(fc, r4, full, opts, expected_cutoff=12)

    # Round 5: failed update blocks patch until a healthy update arrives; round 4 cutoff did not persist.
    with pytest.raises(ForecastError) as err:
        session.patch(append=_int_store(1, 14, 1))
    assert err.value.code == "session_not_ready"
    assert err.value.context["status"] == "failed"

    r5 = session.update(full)
    assert r5.status == "ok"
    assert r5.cache_report == CacheReport(reused=(), recomputed=(1, 2), evicted=())
    _assert_matches_cold(fc, r5, full, opts)

    # Round 6: roster_mismatch is global and leaves healthy snapshot intact for next call.
    calls.clear()
    with pytest.raises(ForecastError) as err:
        session.update(full, expected_ids=[1, 3])
    assert err.value.code == "roster_mismatch"
    assert err.value.stage == "roster"
    assert err.value.context == {"missing": [3], "extra": [2]}
    assert calls == []

    # Previous snapshot still healthy and reused; round 6 roster did not persist.
    r6 = session.update(full)
    assert r6.status == "ok"
    assert r6.cache_report == CacheReport(reused=(1, 2), recomputed=(), evicted=())
    assert calls == []

    # Round 7: partial cutoff_mismatch isolates only entity 2 while entity 1 is recomputed.
    df_adv = pd.concat([_int_store(1, 0, 15), df2], ignore_index=True)
    calls.clear()
    r7 = session.update(df_adv, expected_ids=[1, 2], expected_cutoff=14)
    assert r7.status == "partial"
    assert [f.entity_id for f in r7.failures] == [2]
    assert r7.failures[0].code == "cutoff_mismatch"
    assert r7.cache_report == CacheReport(reused=(), recomputed=(1,), evicted=(2,))
    assert calls == [1] * 4
    _assert_matches_cold(fc, r7, df_adv, opts, expected_ids=[1, 2], expected_cutoff=14)

    # Partial status blocks patch until healthy recovery.
    with pytest.raises(ForecastError) as err:
        session.patch(append=_int_store(1, 15, 1))
    assert err.value.code == "session_not_ready"
    assert err.value.context["status"] == "partial"

    # Unchanged entity 1 hits cache on recovery; round 7 expected_cutoff=14 did not persist.
    calls.clear()
    r8 = session.update(df_adv)
    assert r8.status == "ok"
    assert r8.cache_report == CacheReport(reused=(1,), recomputed=(2,), evicted=())
    assert calls == [2] * 4
    _assert_matches_cold(fc, r8, df_adv, opts)


def test_patch_per_turn_guards_merged_entities_atomicity_and_no_persistence(calls):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1)
    session = fc.session(**opts)
    full = pd.concat([_int_store(1, 0, 14), _int_store(2, 0, 14)], ignore_index=True)
    session.update(full)

    # No-op correct hits cache when per-turn guards match merged snapshot.
    noop_corr = pd.DataFrame({"unique_id": [1], "ds": [3], "y": [103.0]})
    calls.clear()
    r_noop = session.patch(correct=noop_corr, expected_ids=[2, 1], expected_cutoff=13)
    assert r_noop.cache_report == CacheReport(reused=(1, 2), recomputed=(), evicted=())
    assert calls == []
    _assert_matches_cold(fc, r_noop, full, opts, expected_ids=[2, 1], expected_cutoff=13)

    # No-op correct fails atomically when cutoff mismatches even though nothing changed.
    calls.clear()
    with pytest.raises(ForecastError) as err:
        session.patch(correct=noop_corr, expected_cutoff=12)
    assert err.value.code == "cutoff_mismatch"
    assert err.value.context["entity_id"] == 1
    assert calls == []

    # Appending only store 1 to 14 with expected_cutoff=14 MUST reject because untouched store 2 ends at 13.
    app1 = _int_store(1, 14, 1)
    calls.clear()
    with pytest.raises(ForecastError) as err:
        session.patch(append=app1, expected_cutoff=14)
    assert err.value.code == "cutoff_mismatch"
    assert err.value.context["entity_id"] == 2
    assert calls == []

    # Per-turn expected_ids checks merged roster (not just changed entities).
    add3 = _int_store(3, 0, 14)
    with pytest.raises(ForecastError) as err:
        session.patch(add=add3, expected_ids=[3])
    assert err.value.code == "roster_mismatch"
    assert err.value.context == {"missing": [], "extra": [1, 2]}

    with pytest.raises(ForecastError) as err:
        session.patch(add=add3, remove=[2], expected_ids=[1, 2])
    assert err.value.code == "roster_mismatch"
    assert err.value.context == {"missing": [2], "extra": [3]}

    # Retry succeeds atomically with matching merged roster and cutoff.
    calls.clear()
    merged = _apply_ref(full, append=app1, add=_int_store(3, 0, 15), remove=[2])
    r_ok = session.patch(
        append=app1,
        add=_int_store(3, 0, 15),
        remove=[2],
        expected_ids=[3, 1],
        expected_cutoff=14,
    )
    assert r_ok.cache_report == CacheReport(reused=(), recomputed=(1, 3), evicted=(2,))
    assert calls == [1, 1, 3, 3]
    _assert_matches_cold(fc, r_ok, merged, opts, expected_ids=[3, 1], expected_cutoff=14)

    # Next patch without guards does NOT inherit expected_ids=[3, 1] or expected_cutoff=14.
    calls.clear()
    add4 = _int_store(4, 0, 16)
    r_next = session.patch(add=add4)
    assert r_next.status == "ok"
    assert r_next.cache_report == CacheReport(reused=(1, 3), recomputed=(4,), evicted=())
    assert calls == [4, 4]
    _assert_matches_cold(fc, r_next, _apply_ref(merged, add=add4), opts)


def test_fixed_guards_block_explicit_none_and_conflicts_on_update_and_patch(calls):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    full = pd.concat([_int_store(1, 0, 14), _int_store(2, 0, 14)], ignore_index=True)

    # Both guards fixed.
    s_both = fc.session(h=2, windows=1, expected_ids=[1, 2], expected_cutoff=13)

    # Uninitialized: conflicting / None guards raise invalid_option before session_not_ready.
    for bad_kw in (
        dict(expected_ids=None),
        dict(expected_cutoff=None),
        dict(expected_ids=[1, 3]),
        dict(expected_ids=["1", "2"]),
        dict(expected_cutoff=14),
    ):
        with pytest.raises(ForecastError) as err:
            s_both.patch(append=_int_store(1, 14, 1), **bad_kw)
        assert err.value.code == "invalid_option"
        assert err.value.stage == "options"

    # Uninitialized: equivalent guards pass option check, then fail with session_not_ready.
    with pytest.raises(ForecastError) as err:
        s_both.patch(append=_int_store(1, 14, 1), expected_ids=[2, 1], expected_cutoff=np.int64(13))
    assert err.value.code == "session_not_ready"

    # Initialize cleanly with equivalent per-turn guards.
    r0 = s_both.update(full, expected_ids=(np.uint64(2), np.int64(1)), expected_cutoff=np.int64(13))
    assert r0.status == "ok"
    _assert_matches_cold(fc, r0, full, dict(h=2, windows=1), expected_ids=[1, 2], expected_cutoff=13)

    # Explicit None and conflicting values rejected on BOTH update() and patch() without touching state.
    for bad_kw, param in (
        (dict(expected_ids=None), "expected_ids"),
        (dict(expected_cutoff=None), "expected_cutoff"),
        (dict(expected_ids=[1]), "expected_ids"),
        (dict(expected_ids=[1, 2, 3]), "expected_ids"),
        (dict(expected_ids=["1", "2"]), "expected_ids"),
        (dict(expected_cutoff=12), "expected_cutoff"),
        (dict(expected_cutoff=14), "expected_cutoff"),
    ):
        calls.clear()
        with pytest.raises(ForecastError) as err_u:
            s_both.update(full, **bad_kw)
        assert err_u.value.code == "invalid_option"
        assert err_u.value.context["parameter"] == param
        assert calls == []

        with pytest.raises(ForecastError) as err_p:
            s_both.patch(correct=pd.DataFrame({"unique_id": [1], "ds": [0], "y": [100.0]}), **bad_kw)
        assert err_p.value.code == "invalid_option"
        assert err_p.value.context["parameter"] == param
        assert calls == []

    # friendly_errors() gives a clean tailored hint for fixed-guard conflicts.
    with pytest.raises(SystemExit) as exit_err:
        with friendly_errors():
            s_both.patch(remove=[2], expected_ids=None)
    assert "fixed" in str(exit_err.value).lower()
    assert "omit expected_ids" in str(exit_err.value).lower()

    # Equivalent per-turn guards still enforce the guard on merged snapshot (roster_mismatch / cutoff_mismatch).
    with pytest.raises(ForecastError) as err_r:
        s_both.patch(remove=[2], expected_ids=[2, 1])
    assert err_r.value.code == "roster_mismatch"

    with pytest.raises(ForecastError) as err_c:
        s_both.patch(append=_int_store(1, 14, 1), expected_cutoff=np.int64(13))
    assert err_c.value.code == "cutoff_mismatch"
    assert err_c.value.context["entity_id"] == 1

    # State remained intact; omitted args still inherit fixed guards and hit cache on unchanged update.
    calls.clear()
    r_still = s_both.update(full)
    assert r_still.cache_report == CacheReport(reused=(1, 2), recomputed=(), evicted=())
    assert calls == []

    # Independent guards: only expected_ids fixed -> expected_cutoff=None is allowed, expected_ids=None is rejected.
    s_ids_only = fc.session(h=2, windows=1, expected_ids=[1, 2])
    s_ids_only.update(full, expected_cutoff=None)
    with pytest.raises(ForecastError) as err:
        s_ids_only.update(full, expected_ids=None)
    assert err.value.code == "invalid_option"
    assert err.value.context["parameter"] == "expected_ids"
    s_ids_only.patch(correct=pd.DataFrame({"unique_id": [1], "ds": [0], "y": [100.0]}), expected_cutoff=None)

    # Independent guards: only expected_cutoff fixed -> expected_ids=None is allowed, expected_cutoff=None is rejected.
    s_cut_only = fc.session(h=2, windows=1, expected_cutoff=13)
    s_cut_only.update(full, expected_ids=None)
    with pytest.raises(ForecastError) as err:
        s_cut_only.patch(correct=pd.DataFrame({"unique_id": [1], "ds": [0], "y": [100.0]}), expected_cutoff=None)
    assert err.value.code == "invalid_option"
    assert err.value.context["parameter"] == "expected_cutoff"
    s_cut_only.patch(correct=pd.DataFrame({"unique_id": [1], "ds": [0], "y": [100.0]}), expected_ids=None)


def test_calendar_per_turn_guards_cross_unit_and_overflow(tmp_path):
    fc = Forecaster(models={"last": Naive()}, freq="D")
    opts = dict(h=2, windows=1)
    df1 = _cal_store("001", "2020-01-01", 14, freq="D", unit="ns", base=100.0)
    df2 = _cal_store("002", "2020-01-01", 14, freq="D", unit="ns", base=200.0)
    full = pd.concat([df1, df2], ignore_index=True)

    # Fixed Timestamp in us matches equivalent Timestamp in s/ns; different date conflicts.
    fixed_cut = pd.Timestamp("2020-01-14").as_unit("us")
    s_fixed = fc.session(**opts, expected_cutoff=fixed_cut)
    r0 = s_fixed.update(full, expected_cutoff=pd.Timestamp("2020-01-14").as_unit("s"))
    assert r0.status == "ok"
    _assert_matches_cold(fc, r0, full, opts, expected_cutoff=fixed_cut)

    with pytest.raises(ForecastError) as err:
        s_fixed.update(full, expected_cutoff=pd.Timestamp("2020-01-15").as_unit("ns"))
    assert err.value.code == "invalid_option"
    assert err.value.context["parameter"] == "expected_cutoff"

    # Unfixed calendar session: per-turn cutoff checked across units, unrepresentable ns cutoff rejected.
    s_free = fc.session(**opts)
    s_free.update(full)

    # Year 1600 cannot be represented in datetime64[ns] session; rejected before opening CSV.
    missing_csv = tmp_path / "does_not_exist.csv"
    with pytest.raises(ForecastError) as err:
        s_free.patch(append=missing_csv, expected_cutoff=pd.Timestamp("1600-01-01").as_unit("us"))
    assert err.value.code == "invalid_option"
    assert err.value.context["parameter"] == "expected_cutoff"

    # Invalid/conflicting option checked before opening nonexistent CSV on update() as well.
    with pytest.raises(ForecastError) as err:
        s_fixed.update(missing_csv, expected_cutoff=None)
    assert err.value.code == "invalid_option"
    with pytest.raises(ForecastError) as err:
        s_free.update(missing_csv, expected_ids=[])
    assert err.value.code == "invalid_option"
    with pytest.raises(ForecastError) as err:
        s_free.update(missing_csv, expected_cutoff="2020-01-14")
    assert err.value.code == "invalid_option"
    with pytest.raises(ForecastError) as err:
        s_free.update(missing_csv, expected_cutoff=pd.Timestamp("2020-01-14", tz="UTC"))
    assert err.value.code == "invalid_option"

    # CSV patch with per-call guards (matching and mismatching).
    app_csv = tmp_path / "app.csv"
    app_csv.write_text("unique_id,ds,y\n001,2020-01-15,114.0\n", encoding="utf-8")
    with pytest.raises(ForecastError) as err:
        s_free.patch(append=app_csv, expected_cutoff=pd.Timestamp("2020-01-15"))
    assert err.value.code == "cutoff_mismatch"
    assert err.value.context["entity_id"] == "002"

    app2_csv = tmp_path / "app2.csv"
    app2_csv.write_text(
        "unique_id,ds,y\n001,2020-01-15,114.0\n002,2020-01-15,214.0\n",
        encoding="utf-8",
    )
    r_csv = s_free.patch(
        append=app2_csv,
        expected_ids=["002", "001"],
        expected_cutoff=pd.Timestamp("2020-01-15").as_unit("s"),
    )
    assert r_csv.status == "ok"
    merged = _apply_ref(
        full,
        append=pd.concat([
            _cal_store("001", "2020-01-15", 1, freq="D", unit="ns", base=114.0),
            _cal_store("002", "2020-01-15", 1, freq="D", unit="ns", base=214.0),
        ], ignore_index=True),
    )
    _assert_matches_cold(fc, r_csv, merged, opts, expected_ids=["001", "002"], expected_cutoff=pd.Timestamp("2020-01-15"))

    # Monthly, hourly, and weekly per-turn cutoffs.
    for freq, start, cut_ok, cut_bad, unit in [
        ("h", "2020-01-01 00:00", "2020-01-01 13:00", "2020-01-01 14:00", "s"),
        ("ME", "2020-01-31", "2021-02-28", "2021-03-31", "ms"),
        ("W-MON", "2020-01-06", "2020-04-06", "2020-04-13", "us"),
    ]:
        fc_c = Forecaster(models={"last": Naive()}, freq=freq)
        s_c = fc_c.session(h=2, windows=1)
        df_c = pd.concat([
            _cal_store("a", start, 14, freq=freq, unit=unit, base=100.0),
            _cal_store("b", start, 14, freq=freq, unit=unit, base=200.0),
        ], ignore_index=True)
        r_ok = s_c.update(df_c, expected_cutoff=pd.Timestamp(cut_ok))
        assert r_ok.status == "ok"
        assert r_ok.forecast["ds"].dtype == np.dtype(f"datetime64[{unit}]")
        _assert_matches_cold(fc_c, r_ok, df_c, dict(h=2, windows=1), expected_cutoff=pd.Timestamp(cut_ok))
        # Cache hit verified against bad cutoff.
        r_bad = s_c.update(df_c, expected_cutoff=pd.Timestamp(cut_bad))
        assert r_bad.status == "failed"
        assert [f.code for f in r_bad.failures] == ["cutoff_mismatch", "cutoff_mismatch"]


def test_update_partial_cutoff_preserves_calibration_meta_and_empty_tables():
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1, levels=[80, 90], calibration_windows=2)
    session = fc.session(**opts)
    df1 = _int_store(1, 0, 14)
    df2 = _int_store(2, 0, 15)
    full = pd.concat([df1, df2], ignore_index=True)

    r_part = session.update(full, expected_ids=[1, 2], expected_cutoff=14)
    assert r_part.status == "partial"
    assert r_part.calibration_meta is not None
    assert r_part.calibration_meta.calibration_windows == 2
    _assert_matches_cold(fc, r_part, full, opts, expected_ids=[1, 2], expected_cutoff=14)

    r_fail = session.update(full, expected_cutoff=99)
    assert r_fail.status == "failed"
    assert r_fail.calibration_meta == r_part.calibration_meta
    _assert_matches_cold(fc, r_fail, full, opts, expected_cutoff=99)
